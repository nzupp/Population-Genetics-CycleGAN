# A.4

from config import *

full = full_samples()

rows = []
for n in ns:
    for ref in pops:
        for tgt in pops:
            if ref == tgt:
                continue
            for rep in reps:
                pth = run_path(ref, n, rep, tgt)
                data = load(pth)
                x = summarize(data)
                # Transfer error across all pairs
                rows += compare_rows([n, ref, tgt, rep], x, full[tgt], full[tgt])

by_rep = table(rows, ["n", "ref", "tgt", "rep", "comp"], "err")
save(by_rep, "A4_err_by_rep.csv")

mean_err = fold_mean(by_rep, "err")
eps_learn = read("A3_eps_learn.csv")

# How much more error from transfer
transfer = mean_err.merge(eps_learn, on=["n", "ref", "comp"])
transfer["excess_err"] = transfer["err"] - transfer["eps_learn"]

save(transfer, "A4_excess_err.csv")





