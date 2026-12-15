# Feature leave-one-out eval

import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "/fs/ess/PAA0202/Zuppas/Dissertation/Chapter1/validation/appendix")
from config import *

n = 10
loo_dir = "/fs/ess/PAA0202/Zuppas/Dissertation/Chapter1/Population_Genetics_CycleGAN/LOO/transformed"
out = os.path.dirname(os.path.abspath(__file__))

def read_cols(path, cols):
    df = pd.read_csv(path)
    df = df[cols]
    df = df.dropna()
    return df.to_numpy()

def eps(transformed, full):
    # Mean IQR-scaled WD across stats
    q25, q75 = np.quantile(full, [0.25, 0.75], axis=0)
    iqr = q75 - q25

    q_transformed = np.quantile(transformed, grid, axis=0)
    q_full = np.quantile(full, grid, axis=0)

    marg = marginal_dist(q_transformed, q_full, iqr)
    marg = marg.mean()

    # Spearman Frob distance
    c_transformed = spearman(transformed)
    c_full = spearman(full)
    dep = dependence_dist(c_transformed, c_full)

    return marg, dep

rows = []
for pop in pops:
    full = load(full_path(pop))

    for rep in reps:
        pth = run_path(pop, n, rep, pop)
        data = read_cols(pth, stats)
        marg, dep = eps(data, full)
        rows.append(["all", pop, rep, marg, dep])

        for drop in stats:
            cols = [s for s in stats if s != drop]
            idx = [stats.index(s) for s in cols]

            pth = f"{loo_dir}/{pop}_to_{pop}_n{n}_fold{rep}_no_{drop}.csv"
            data = read_cols(pth, cols)

            marg, dep = eps(data, full[:, idx])
            rows.append([drop, pop, rep, marg, dep])

df = pd.DataFrame(rows, columns=["dropped", "pop", "rep", "marg", "dep"])
df.to_csv(f"{out}/loo.csv", index=False)