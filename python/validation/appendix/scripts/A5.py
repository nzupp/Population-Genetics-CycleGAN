# A.5

import pandas as pd
from config import *

full = full_samples()
pair = ["ref", "tgt", "comp"]

# Delta pop
rows = []
for ref in pops:
    for tgt in pops:
        if ref == tgt:
            continue
        rows += compare_rows([ref, tgt], full[ref], full[tgt], full[tgt])

delta_pop = table(rows, pair, "delta_pop")

# Borrowing distortion vs data
shared = read("A2_delta_bias.csv")
shared = shared.merge(delta_pop, on=pair)
shared["shared_bias_holds"] = shared["delta_bias"] < shared["delta_pop"]

# Corrected output vs the full
imp_rows = []
for n in ns:
    for ref in pops:
        for tgt in pops:
            if ref == tgt:
                continue
            for rep in reps:
                pth = run_path(ref, n, rep, tgt)
                data = load(pth)
                x = summarize(data)
                imp_rows += compare_rows([n, ref, tgt, rep], x, full[ref], full[tgt])

imposition = table(imp_rows, ["n", "ref", "tgt", "rep", "comp"], "d_corrected_to_ref")
imposition = fold_mean(imposition, "d_corrected_to_ref")

delta = delta_pop.rename(columns={"delta_pop": "d_tgt_to_ref"})
imposition = imposition.merge(delta, on=pair)

save(shared, "A5_shared_bias.csv")
save(imposition, "A5_imposition.csv")





