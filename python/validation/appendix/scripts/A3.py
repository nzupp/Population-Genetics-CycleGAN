# A.3

from config import *

full = full_samples()

rows = []
for n in ns:
    for ref in pops:
        for rep in reps:
            pth = run_path(ref, n, rep, ref)
            data = load(pth)
            x = summarize(data)
            # Learning error
            rows += compare_rows([n, ref, rep], x, full[ref], full[ref])

by_rep = table(rows, ["n", "ref", "rep", "comp"], "eps_learn")
save(by_rep, "A3_eps_learn_by_rep.csv")

mean = fold_mean(by_rep, "eps_learn")
save(mean, "A3_eps_learn.csv")


