# A.6

import numpy as np
import pandas as pd
from statistics import geometric_mean
from config import *

full = full_samples()

# Subsample vs full (independent of the reference)
rows = []
for n in ns:
    for tgt in pops:
        for rep in reps:
            pth = sub_path(tgt, n, rep)
            data = load(pth)
            x = summarize(data)
            rows += compare_rows([n, tgt, rep], x, full[tgt], full[tgt])

sub = table(rows, ["n", "tgt", "rep", "comp"], "d_subsample")

# Transformed vs full: within-population from A3, cross-population from A4
within = read("A3_eps_learn_by_rep.csv")
within["tgt"] = within["ref"]
within = within.rename(columns={"eps_learn": "d_transformed"})

cross = read("A4_err_by_rep.csv")
cross = cross.rename(columns={"err": "d_transformed"})

by_rep = pd.concat([within, cross])
by_rep = by_rep.merge(sub, on=["n", "tgt", "rep", "comp"])
by_rep["ratio"] = by_rep["d_subsample"] / by_rep["d_transformed"]

# Geo mean of the six marginal ratios, per replicate
marg = by_rep[by_rep.comp != "dependence"]
marg = marg.groupby(["n", "ref", "tgt", "rep"], as_index=False)["ratio"]
marg = marg.agg(geometric_mean)
marg["comp"] = "marginal_gmean"

by_rep = pd.concat([by_rep, marg])
by_rep = by_rep.sort_values(["n", "ref", "tgt", "rep", "comp"])

# Across replicates (geo mean for ratios)
summary = by_rep.groupby(["n", "ref", "tgt", "comp"], as_index=False)["ratio"]
summary = summary.agg(geometric_mean)
summary["improved"] = summary["ratio"] > 1

save(by_rep, "A6_ratios_by_rep.csv")
save(summary, "A6_ratios.csv")

# Arithmetic mean of how bad subsamples are
raw = sub.copy()
raw["comp"] = np.where(raw.comp == "dependence", "dependence", "marginal")
raw = raw.groupby(["n", "tgt", "comp"], as_index=False)["d_subsample"]
raw = raw.mean()

save(raw, "A6_sum_stat_dists_raw.csv")


