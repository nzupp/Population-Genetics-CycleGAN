import os
import math
import msprime
import numpy as np
import pandas as pd
import stdpopsim
import sys
from abc_stat_calc import calculate_stats_from_ts

GENERATION_TIME = 25
T_OOA_TRUE = 21.2e3 / GENERATION_TIME
T_AMH_TRUE = 140e3 / GENERATION_TIME
T_ANC = 220e3 / GENERATION_TIME
R_CEU = 0.004
R_CHB = 0.0055
N_OOA = 2100
N_AFR = 12300
N_ANC = 7300
TRUE_N_CEU = 1000 / math.exp(-R_CEU * T_OOA_TRUE)
TRUE_N_CHB = 510 / math.exp(-R_CHB * T_OOA_TRUE)
M_CEU_CHB = 9.6e-5
M_YRI_CHB = 1.9e-5
M_YRI_CEU = 3e-5
M_YRI_OOA = 25e-5
MU_MODEL = 2.35e-8  # OutOfAfrica_3G09 (Gutenkunst et al. 2009) mutation rate
MU_SCALE = 0.3      # prior: U(MU_MODEL * (1 - MU_SCALE), MU_MODEL * (1 + MU_SCALE))
GENETIC_MAP = "HapMapII_GRCh38"
FLUSH_EVERY = 10

POP_PARAMS = {
    "CEU": {"TRUE_N0": TRUE_N_CEU, "TRUE_T": T_OOA_TRUE, "PARAM_NAME": "T_OOA", "N_SAMPLES": 99},
    "CHB": {"TRUE_N0": TRUE_N_CHB, "TRUE_T": T_OOA_TRUE, "PARAM_NAME": "T_OOA", "N_SAMPLES": 103},
    "YRI": {"TRUE_N0": N_AFR, "TRUE_T": T_AMH_TRUE, "PARAM_NAME": "T_AMH", "N_SAMPLES": 108},
}

STATS = ['pi', 'tajima_d', 'maf', 'seg_sites', 'h_mean', 'h_std']
N_SMALL_LIST = [5, 10, 15, 20]

POP = sys.argv[1]
assert POP in POP_PARAMS, f"POP must be one of {list(POP_PARAMS.keys())}"

TRUE_N0 = POP_PARAMS[POP]["TRUE_N0"]
TRUE_T = POP_PARAMS[POP]["TRUE_T"]
PARAM_NAME = POP_PARAMS[POP]["PARAM_NAME"]
N_SAMPLES = POP_PARAMS[POP]["N_SAMPLES"]

species = stdpopsim.get_species("HomSap")
CONTIGS = {}
for chrom in [f"chr{i}" for i in range(1, 23)]:
    c = species.get_contig(chrom, length_multiplier=0.01)
    CONTIGS[chrom] = {
        'length': float(c.length),
        'recombination_map': species.get_contig(chrom, genetic_map=GENETIC_MAP).recombination_map,
    }

def segment_recombination_map(chrom, rng):
    # random CONTIGS[chrom]['length'] segment of the real chromosome with no missing map data
    full_map = CONTIGS[chrom]['recombination_map']
    seg = CONTIGS[chrom]['length']
    for _ in range(1000):
        left = float(rng.integers(0, int(full_map.sequence_length - seg)))
        try:
            rmap = full_map.slice(left=left, right=left + seg, trim=True)
        except ValueError:  # segment entirely missing
            continue
        if not np.isnan(rmap.rate).any():
            return rmap
    raise RuntimeError(f"no fully-mapped segment found on {chrom}")

def sample_prior(scale=4):
    if POP == "YRI":
        T = np.random.uniform(TRUE_T / scale, T_ANC - 1)
    else:
        T = np.random.uniform(TRUE_T / scale, TRUE_T * scale)
    N0 = np.exp(np.random.uniform(np.log(TRUE_N0 / scale), np.log(TRUE_N0 * scale)))
    mu = np.random.uniform(MU_MODEL * (1 - MU_SCALE), MU_MODEL * (1 + MU_SCALE))
    return {PARAM_NAME: T, "N0": N0, "mu": mu}

def build_demography(params):
    N0 = params["N0"]

    if POP == "YRI":
        t_ooa = T_OOA_TRUE
        t_amh = params["T_AMH"]
        r_ceu = R_CEU
        r_chb = R_CHB
        n_ceu = 1000 / math.exp(-r_ceu * t_ooa)
        n_chb = 510 / math.exp(-r_chb * t_ooa)
        n_yri = N0
    elif POP == "CEU":
        t_ooa = params["T_OOA"]
        t_amh = T_AMH_TRUE
        n_ceu = N0
        r_ceu = math.log(N0 / 1000) / t_ooa
        r_chb = R_CHB
        n_chb = 510 / math.exp(-r_chb * t_ooa)
        n_yri = N_AFR
    else:
        t_ooa = params["T_OOA"]
        t_amh = T_AMH_TRUE
        n_chb = N0
        r_chb = math.log(N0 / 510) / t_ooa
        r_ceu = R_CEU
        n_ceu = 1000 / math.exp(-r_ceu * t_ooa)
        n_yri = N_AFR

    demography = msprime.Demography()
    demography.add_population(name="YRI", initial_size=n_yri, initially_active=True)
    demography.add_population(name="CEU", initial_size=n_ceu, growth_rate=r_ceu)
    demography.add_population(name="CHB", initial_size=n_chb, growth_rate=r_chb)
    demography.add_population(name="OOA", initial_size=N_OOA)

    demography.set_symmetric_migration_rate(["CEU", "CHB"], M_CEU_CHB)
    demography.set_symmetric_migration_rate(["YRI", "CHB"], M_YRI_CHB)
    demography.set_symmetric_migration_rate(["YRI", "CEU"], M_YRI_CEU)

    demography.add_population_split(time=t_ooa, derived=["CEU", "CHB"], ancestral="OOA")
    demography.add_symmetric_migration_rate_change(time=t_ooa, populations=["YRI", "OOA"], rate=M_YRI_OOA)
    demography.add_population_split(time=t_amh, derived=["OOA"], ancestral="YRI")
    demography.add_population_parameters_change(time=T_ANC, population="YRI", initial_size=N_ANC)

    demography.sort_events()
    return demography

def subsample_ts(ts, n_individuals):
    all_individuals = list(ts.individuals())
    chosen = np.random.choice(len(all_individuals), size=n_individuals, replace=False)
    nodes = []
    for i in chosen:
        nodes.extend(all_individuals[i].nodes)
    return ts.simplify(samples=nodes)

def get_sample_dict(pop, n_samples):
    d = {"YRI": 0, "CEU": 0, "CHB": 0}
    d[pop] = n_samples
    return d

def run_one_sim(sim_id):
    np.random.seed(sim_id)
    params = sample_prior()
    demog = build_demography(params)
    # separate RNG: calculate_maf_windowed reseeds np.random every chromosome
    seg_rng = np.random.default_rng(sim_id)

    full_stats_list = []
    small_stats_by_n = {n: [] for n in N_SMALL_LIST}

    for chrom in [f"chr{i}" for i in range(1, 23)]:
        ts = msprime.sim_ancestry(
            samples=get_sample_dict(POP, N_SAMPLES),
            demography=demog,
            recombination_rate=segment_recombination_map(chrom, seg_rng),
        )
        ts = msprime.sim_mutations(ts, rate=params["mu"])

        full_stats_list.append(calculate_stats_from_ts(ts))

        for n_small in N_SMALL_LIST:
            ts_small = subsample_ts(ts, n_small)
            small_stats_by_n[n_small].append(calculate_stats_from_ts(ts_small))

        del ts

    full_df = pd.concat(full_stats_list, ignore_index=True)
    full_array = full_df[STATS].dropna().values

    small_arrays = {}
    for n_small in N_SMALL_LIST:
        df = pd.concat(small_stats_by_n[n_small], ignore_index=True)
        small_arrays[n_small] = df[STATS].dropna().values

    return full_array, small_arrays, params

def sim_files(output_dir, sim_id):
    return [os.path.join(output_dir, f"full_{sim_id}.npy")] + \
           [os.path.join(output_dir, f"n{n}_{sim_id}.npy") for n in N_SMALL_LIST]

def write_params(params_path, df):
    tmp = params_path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, params_path)

def load_done(output_dir):
    # a sim is done only if it has a parameters row AND all of its .npy files;
    # rewrites parameters.csv without duplicate / orphaned rows
    params_path = os.path.join(output_dir, "parameters.csv")
    if not os.path.exists(params_path):
        return set()
    p = pd.read_csv(params_path).drop_duplicates("sim_id", keep="last")
    complete = p["sim_id"].apply(lambda s: all(os.path.exists(f) for f in sim_files(output_dir, int(s))))
    p = p[complete]
    write_params(params_path, p)
    return set(p["sim_id"].astype(int))

def flush(output_dir, full_arrays, small_arrays, all_params):
    # arrays first, parameters.csv last, so a sim only counts as done once everything is on disk
    for i, arr in enumerate(full_arrays):
        sim_id = all_params[i]["sim_id"]
        np.save(os.path.join(output_dir, f"full_{sim_id}.npy"), arr.astype(np.float32))

    for n in N_SMALL_LIST:
        for i, arr in enumerate(small_arrays[n]):
            sim_id = all_params[i]["sim_id"]
            np.save(os.path.join(output_dir, f"n{n}_{sim_id}.npy"), arr.astype(np.float32))

    params_path = os.path.join(output_dir, "parameters.csv")
    new_params = pd.DataFrame(all_params)
    if os.path.exists(params_path):
        new_params = pd.concat([pd.read_csv(params_path), new_params], ignore_index=True)
    write_params(params_path, new_params.drop_duplicates("sim_id", keep="last"))

if __name__ == "__main__":
    OUTPUT_DIR = sys.argv[2]
    START_ID = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    END_ID = int(sys.argv[4]) if len(sys.argv) > 4 else 10000

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    done_ids = load_done(OUTPUT_DIR)

    missing_ids = [i for i in range(START_ID, END_ID) if i not in done_ids]
    print(f"{len(done_ids)} complete, {len(missing_ids)} to run.")

    if not missing_ids:
        print("Nothing to do.")
        sys.exit(0)

    full_arrays = []
    small_arrays = {n: [] for n in N_SMALL_LIST}
    all_params = []

    for idx, sim_id in enumerate(missing_ids):
        if idx % 100 == 0:
            print(f"Running sim {idx}/{len(missing_ids)}...")

        full_array, small_arrs, params = run_one_sim(sim_id)
        full_arrays.append(full_array)
        for n in N_SMALL_LIST:
            small_arrays[n].append(small_arrs[n])
        params["sim_id"] = sim_id
        all_params.append(params)

        if (idx + 1) % FLUSH_EVERY == 0 or idx == len(missing_ids) - 1:
            flush(OUTPUT_DIR, full_arrays, small_arrays, all_params)
            full_arrays = []
            small_arrays = {n: [] for n in N_SMALL_LIST}
            all_params = []
            print(f"Flushed to disk at sim {idx + 1}.", flush=True)

    print("Done.")
