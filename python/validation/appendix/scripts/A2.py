# A.2

from itertools import permutations
import numpy as np
import pandas as pd
from config import *

full = full_samples()
samples = {}
expected = {}

# Expected subsample (replicate means)
for pop in pops:
    for n in ns:
        samples[pop, n] = []
        for rep in reps:
            pth = sub_path(pop, n, rep)
            data = load(pth)
            samples[pop, n].append(summarize(data))

        q = np.mean([s[0] for s in samples[pop, n]], axis=0)
        c = np.mean([s[1] for s in samples[pop, n]], axis=0)
        expected[pop, n] = q, c

def w1(qa, qb, pop):
    # Mean of the IQR scaled 1d WD for all stats
    return marginal_dist(qa, qb, full[pop][2]).mean()

print("WD (normed):")
for pop in pops:
    for n in ns:
        # How far is each sample from from the full pop
        per_rep = [w1(s[0], full[pop][0], pop) for s in samples[pop, n]]
        # How far is the expected sample from the full pop
        bias_w = w1(expected[pop, n][0], full[pop][0], pop)
        print(f"{pop} n={n}: rep_W={np.mean(per_rep):.4f} (sd {np.std(per_rep):.4f}) bias_W={bias_w:.4f}")

noise_rows = []
print("Replicate noise:")
for pop in pops:
    for n in ns:
        q, c = expected[pop, n]
        # Average sample distance from expected sample
        noise = np.mean([w1(s[0], q, pop) for s in samples[pop, n]])
        c_noise = np.mean([dependence_dist(s[1], c) for s in samples[pop, n]])
        print(f"{pop} n={n}: marginals {noise:.4f}  dependence {c_noise:.4f}")
        noise_rows.append([pop, n, noise, c_noise])

bias_rows = []
print("Replicate bias:")
for pop in pops:
    for n in ns:
        q, c = expected[pop, n]
        # How far is the expected sample from the full pop
        b = w1(q, full[pop][0], pop)
        c_b = dependence_dist(c, full[pop][1])
        print(f"{pop} n={n}: marginals {b:.4f}  dependence {c_b:.4f}")
        bias_rows.append([pop, n, b, c_b])

noise = pd.DataFrame(noise_rows, columns=["pop", "n", "marginal_noise", "dependence_noise"])
bias = pd.DataFrame(bias_rows, columns=["pop", "n", "marginal_bias", "dependence_bias"])

result = bias.merge(noise, on=["pop", "n"])
save(result, "A2_bias_noise.csv")

# Delta bias between populations
rows = []
for ref, tgt in permutations(pops, 2):
    for n in ns:
        ref_q, ref_c = expected[ref, n]
        tgt_q, tgt_c = expected[tgt, n]

        # Bias functions
        ref_q_bias = ref_q - full[ref][0]
        tgt_q_bias = tgt_q - full[tgt][0]

        ref_c_bias = ref_c - full[ref][1]
        tgt_c_bias = tgt_c - full[tgt][1]

        d = marginal_dist(tgt_q_bias, ref_q_bias, full[tgt][2]) # full[tgt][2] is iqr

        for j, stat in enumerate(stats):
            rows.append([n, ref, tgt, stat, d[j]])

        dep = dependence_dist(tgt_c_bias, ref_c_bias)
        rows.append([n, ref, tgt, "dependence", dep])

delta_bias = pd.DataFrame(rows, columns=["n", "ref", "tgt", "comp", "delta_bias"])
save(delta_bias, "A2_delta_bias.csv")


