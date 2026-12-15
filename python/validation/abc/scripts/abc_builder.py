import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit
from scipy.stats import rankdata

CH1 = "/fs/ess/PAA0202/Zuppas/Dissertation/Chapter1"
BASE_RAW_FULL = f"{CH1}/preprocess/allel_stats/full_all"
BASE_RAW_SUB = f"{CH1}/preprocess/allel_stats/subsamples_all"
TRANS_PATH = f"{CH1}/Population_Genetics_CycleGAN/transformed/{{ref}}_n{{n}}_fold{{rep}}_to_{{tgt}}_rep{{rep}}.csv"
BASE_SIM = f"{CH1}/validation/abc/simulated_stats"
OUTPUT_DIR = f"{CH1}/validation/abc/abc_csvs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

pop = sys.argv[1]
assert pop in ("CEU", "YRI", "CHB")

POPULATIONS = ("CEU", "YRI", "CHB")
SIZES = (5, 10, 15, 20)
STAT_COLS = ("pi", "tajima_d", "maf", "seg_sites", "h_mean", "h_std")
REPS = range(1, 11)
MAF_COL = STAT_COLS.index("maf")
QUARTILE_PROBS = np.array([0.25, 0.50, 0.75])

N_STATS = len(STAT_COLS)
N_PER_STAT = 1 + len(QUARTILE_PROBS)
N_MARGINAL = N_STATS * N_PER_STAT
N_PAIRS = N_STATS * (N_STATS - 1) // 2
N_FEATURES = N_MARGINAL + N_PAIRS

col_headers = [f"{s}_{k}" for s in STAT_COLS for k in ("mean", "q25", "q50", "q75")]
col_headers += [f"corr_{STAT_COLS[i]}__{STAT_COLS[j]}" for i in range(N_STATS) for j in range(i + 1, N_STATS)]
assert len(col_headers) == N_FEATURES


def get_time_param(p):
    return "T_AMH" if p == "YRI" else "T_OOA"


def get_out_time_param(p):
    return "T_B" if p == "YRI" else "T_EU_AS"


def clean_windows(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != N_STATS:
        raise ValueError(f"expected (n, {N_STATS}) windows, got {arr.shape}")
    return arr[~np.isnan(arr).any(axis=1)]


def load_observed_windows(filepath):
    return clean_windows(pd.read_csv(filepath)[list(STAT_COLS)].values)


_maf_lo = {}


def maf_floor(reference):
    if reference not in _maf_lo:
        maf = pd.read_csv(os.path.join(BASE_RAW_FULL, f"{reference}.csv"))["maf"].dropna()
        _maf_lo[reference] = float(maf[maf > 0].min())
    return _maf_lo[reference]


def frac_below_maf_floor(windows, reference):
    return float(np.mean(windows[:, MAF_COL] < maf_floor(reference)))


@njit
def _compute_marginals(windows, quartile_probs):
    nrows, ncols = windows.shape
    n_q = quartile_probs.shape[0]
    per_stat = 1 + n_q
    out = np.empty(ncols * per_stat)
    for i in range(ncols):
        col = windows[:, i].copy()
        m = 0.0
        for k in range(nrows):
            m += col[k]
        m /= nrows
        base = i * per_stat
        out[base] = m
        col.sort()
        for p in range(n_q):
            frac = quartile_probs[p] * (nrows - 1)
            lo = int(frac)
            hi = lo + 1
            if hi >= nrows:
                hi = nrows - 1
            w = frac - lo
            out[base + 1 + p] = col[lo] * (1.0 - w) + col[hi] * w
    return out


def summarize(windows):
    marginal = _compute_marginals(windows, QUARTILE_PROBS)
    # Spearman: Pearson correlation of column ranks (ties get average rank)
    corr = np.corrcoef(rankdata(windows, axis=0), rowvar=False)
    corr_vec = np.array([corr[i, j] for i in range(N_STATS) for j in range(i + 1, N_STATS)])
    out = np.concatenate([marginal, corr_vec])
    assert out.shape[0] == N_FEATURES
    return out


def preload_sims(sim_dir, size_label, sim_ids):
    cache = {}
    n_dropped_rows = 0
    n_empty = 0
    for sid in sim_ids:
        sim_path = os.path.join(sim_dir, f"{size_label}_{sid}.npy")
        if not os.path.exists(sim_path):
            continue
        raw = np.load(sim_path)
        arr = clean_windows(raw)
        n_dropped_rows += raw.shape[0] - arr.shape[0]
        if arr.shape[0] == 0:
            n_empty += 1
            continue
        cache[sid] = arr
    print(f"  {size_label}: dropped {n_dropped_rows} NaN windows, {n_empty} sims fully empty", flush=True)
    return cache


def precompute_sim_summaries(sim_cache, sim_ids):
    valid_ids = [sid for sid in sim_ids if sid in sim_cache]
    arr = np.array([summarize(sim_cache[sid]) for sid in valid_ids])
    assert arr.shape == (len(valid_ids), N_FEATURES)
    return valid_ids, arr


def write_parquet(out_path, valid_ids, params_df, p, sim_summary_arr, obs_vec, extra_cols=None):
    assert len(obs_vec) == N_FEATURES
    assert sim_summary_arr.shape == (len(valid_ids), N_FEATURES)
    param_lookup = params_df.set_index("sim_id")
    assert param_lookup.index.is_unique

    n = len(valid_ids)
    arrays = [pa.array(np.array(valid_ids, dtype=np.int64)), pa.array(param_lookup.loc[valid_ids, get_time_param(p)].to_numpy()), pa.array(param_lookup.loc[valid_ids, "N0"].to_numpy())]
    names = ["sim_id", get_out_time_param(p), "N0"]

    for j, h in enumerate(col_headers):
        arrays.append(pa.array(np.full(n, obs_vec[j])))
        names.append(f"obs_{h}")
    for j, h in enumerate(col_headers):
        arrays.append(pa.array(sim_summary_arr[:, j]))
        names.append(f"sim_{h}")
    if extra_cols:
        for k, v in extra_cols.items():
            arrays.append(pa.array(np.full(n, v)))
            names.append(k)

    pq.write_table(pa.table(arrays, names=names), out_path)
    return n


sim_dir = os.path.join(BASE_SIM, pop, "merged")
params_df = pd.read_csv(os.path.join(sim_dir, "parameters.csv")).drop_duplicates("sim_id", keep="last")
params_df["sim_id"] = params_df["sim_id"].astype(int)
assert get_time_param(pop) in params_df.columns, f"{get_time_param(pop)} not in parameters.csv"
sim_ids = sorted(params_df["sim_id"].tolist())

obs_full = load_observed_windows(os.path.join(BASE_RAW_FULL, f"{pop}.csv"))

print(f"{pop}: {len(sim_ids)} sims, {obs_full.shape[0]} observed windows", flush=True)
print(f"{N_FEATURES} features per row ({N_MARGINAL} marginal + {N_PAIRS} Spearman correlations)", flush=True)

print("Warming up numba...", flush=True)
_ = _compute_marginals(np.zeros((2, N_STATS)), QUARTILE_PROBS)

print("Preloading full sims...", flush=True)
full_cache = preload_sims(sim_dir, "full", sim_ids)
print(f"  Loaded {len(full_cache)} full arrays", flush=True)
print("Precomputing full sim summaries...", flush=True)
full_valid_ids, full_sim_summaries = precompute_sim_summaries(full_cache, sim_ids)
print(f"  Computed {len(full_valid_ids)} summaries", flush=True)
del full_cache

sub_valid = {}
sub_summaries = {}
for size in SIZES:
    label = f"n{size}"
    print(f"Preloading {label} sims...", flush=True)
    sub_cache = preload_sims(sim_dir, label, sim_ids)
    print(f"  Loaded {len(sub_cache)} {label} arrays", flush=True)
    print(f"Precomputing {label} sim summaries...", flush=True)
    sub_valid[size], sub_summaries[size] = precompute_sim_summaries(sub_cache, sim_ids)
    print(f"  Computed {len(sub_valid[size])} summaries", flush=True)
    del sub_cache

out_path = os.path.join(OUTPUT_DIR, f"{pop}_full_v_sims.parquet")
if os.path.exists(out_path):
    print(f"SKIP {out_path}", flush=True)
else:
    print(f"--- {pop} full ---", flush=True)
    n = write_parquet(out_path, full_valid_ids, params_df, pop, full_sim_summaries, summarize(obs_full))
    print(f"  Wrote {n} rows", flush=True)

floor_log = []
for size in SIZES:
    for rep in REPS:
        out_path = os.path.join(OUTPUT_DIR, f"{pop}_n{size}_rep{rep}_subsample_v_sims.parquet")
        if os.path.exists(out_path):
            print(f"SKIP {out_path}", flush=True)
            continue
        obs_vec = summarize(load_observed_windows(os.path.join(BASE_RAW_SUB, f"{pop}_subsample{size}_replicate{rep}.csv")))
        print(f"--- {pop} sub n={size} rep={rep} ---", flush=True)
        n = write_parquet(out_path, sub_valid[size], params_df, pop, sub_summaries[size], obs_vec, {"replicate": rep})
        print(f"  Wrote {n} rows", flush=True)

    for reference in POPULATIONS:
        for rep in REPS:
            out_path = os.path.join(OUTPUT_DIR, f"{pop}_from_{reference}_n{size}_rep{rep}_transform_v_sims.parquet")
            if os.path.exists(out_path):
                print(f"SKIP {out_path}", flush=True)
                continue
            in_path = TRANS_PATH.format(ref=reference, n=size, rep=rep, tgt=pop)
            if not os.path.exists(in_path):
                print(f"missing, skipped: {in_path}", flush=True)
                continue
            windows = load_observed_windows(in_path)
            frac_low = frac_below_maf_floor(windows, reference)
            floor_log.append({"target": pop, "reference": reference, "n": size, "replicate": rep, "maf_floor": maf_floor(reference), "frac_below_floor": frac_low})
            print(f"--- {pop}<-{reference} n={size} rep={rep} (maf below floor: {100 * frac_low:.2f}%) ---", flush=True)
            n = write_parquet(out_path, full_valid_ids, params_df, pop, full_sim_summaries, summarize(windows), {"replicate": rep})
            print(f"  Wrote {n} rows", flush=True)

if floor_log:
    log_path = os.path.join(OUTPUT_DIR, f"{pop}_maf_floor_check.csv")
    pd.DataFrame(floor_log).to_csv(log_path, index=False)
    print(f"Wrote MAF floor check to {log_path}", flush=True)

print("Done.", flush=True)