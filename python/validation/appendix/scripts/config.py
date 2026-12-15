# Shared stuff for the Appendix A scripts

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

stats = ["pi", "tajima_d", "maf", "seg_sites", "h_mean", "h_std"]
comparison = stats + ["dependence"]
pops = ["CEU", "CHB", "YRI"]
ns = [5, 10, 15, 20]
reps = range(1, 11)

# Grid of 1000 quantile levels
grid = (np.arange(1000) + 0.5) / 1000

def full_path(pop):
    return f"/fs/ess/PAA0202/Zuppas/Dissertation/Chapter1/preprocess/allel_stats/full_all/{pop}.csv"

def sub_path(pop, n, rep):
    return f"/fs/ess/PAA0202/Zuppas/Dissertation/Chapter1/preprocess/allel_stats/subsamples_all/{pop}_subsample{n}_replicate{rep}.csv"

def run_path(ref, n, rep, tgt):
    # Ref's replicate map applied to tgt's replicate rep
    return f"/fs/ess/PAA0202/Zuppas/Dissertation/Chapter1/Population_Genetics_CycleGAN/transformed/{ref}_n{n}_fold{rep}_to_{tgt}_rep{rep}.csv"

def save(df, name):
    os.makedirs("/fs/ess/PAA0202/Zuppas/Dissertation/Chapter1/validation/appendix/out", exist_ok=True)
    df.to_csv(f"/fs/ess/PAA0202/Zuppas/Dissertation/Chapter1/validation/appendix/out/{name}", index=False)

def read(name):
    return pd.read_csv(f"/fs/ess/PAA0202/Zuppas/Dissertation/Chapter1/validation/appendix/out/{name}")

def load(path):
    df = pd.read_csv(path)
    df = df[stats]
    df = df.dropna()
    return df.to_numpy()

def spearman(x):
    corr, p = spearmanr(x)
    return corr

def summarize(x):
    q25, q75 = np.quantile(x, [0.25, 0.75], axis=0)
    q = np.quantile(x, grid, axis=0)
    c = spearman(x)
    iqr = q75 - q25
    return q, c, iqr

def full_samples():
    samples = {}
    for p in pops:
        load_ = load(full_path(p))
        samples[p] = summarize(load_)
    return samples
    
def fold_mean(df, value):
    keys = []
    for col in df.columns:
        if col not in ("rep", value):
            keys.append(col)
    grouped = df.groupby(keys, as_index=False)
    return grouped[value].mean()

def marginal_dist(qa, qb, iqr):
    # Per stat mean |qa - qb| over the grid
    marg = np.abs(qa - qb)
    marg = np.mean(marg, axis=0)
    return marg / iqr # scaled by iqr of target

def dependence_dist(ca, cb):
    diff = ca - cb
    # Magnitude of difference
    return np.linalg.norm(diff)

# Helper to grab both
def distances(a, b, scale):
    marginal = marginal_dist(a[0], b[0], scale[2])
    dependence = dependence_dist(a[1], b[1])
    return np.append(marginal, dependence)

def compare_rows(base, a, b, scale):
    dists = distances(a, b, scale)
    rows = []
    for comp, d in zip(comparison, dists):
        rows.append(base + [comp, d])
    return rows

def table(rows, keys, value):
    cols = keys + [value]
    return pd.DataFrame(rows, columns=cols)





