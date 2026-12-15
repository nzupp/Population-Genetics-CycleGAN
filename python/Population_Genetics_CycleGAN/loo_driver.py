import os
import sys
import pandas as pd
import loo as pgcg
from loo import *

N = 10
LOO = f"{OUT}/LOO"

if __name__ == "__main__":
    pop = sys.argv[1]
    for d in ("transformed", "models", "logs"):
        os.makedirs(f"{LOO}/{d}", exist_ok=True)

    lut = pd.read_csv(f"{OUT}/LUTs/loss_scaling_lut_{pop}_n{N}.csv").set_index("n")
    scales = lut.loc[N, WEIGHTS].astype(float).to_dict()
    full = load_full(pop)

    for drop in pgcg.ALL_FEATURES:
        pgcg.FEATURES = [f for f in pgcg.ALL_FEATURES if f != drop]

        for k in FOLDS:
            tag = f"{pop}_n{N}_fold{k}_no_{drop}"
            f_path = f"{LOO}/models/F_{tag}_e{EPOCHS}.npz"
            if os.path.exists(f_path):
                continue
            x_full_scaled, x_subsample_scaled, scaler, maf_params, target_matrix = setup(full, pop, N, k)
            with open(f"{LOO}/logs/{tag}.txt", "w") as log:
                gen_f, _ = train(x_full_scaled, x_subsample_scaled, target_matrix, scales, EPOCHS, log)
            
            save_f(f_path, gen_f, scaler, maf_params)
            
            for target_pop in POPS:
                sub = load_sub(target_pop, N, k)
                transformed = apply_f(gen_f, scaler, maf_params, sub)
                path = f"{LOO}/transformed/{pop}_to_{target_pop}_n{N}_fold{k}_no_{drop}.csv"
                transformed.to_csv(path, index=False)