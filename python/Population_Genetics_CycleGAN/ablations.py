import os
import pandas as pd
from pgcg import *

N = 10
ABL = f"{OUT}/ablations"

if __name__ == "__main__":
    for d in ("transformed", "models", "logs"):
        os.makedirs(f"{ABL}/{d}", exist_ok=True)

    for pop in POPS:
        lut_path = f"{OUT}/LUTs/loss_scaling_lut_{pop}_n{N}.csv"
        lut = pd.read_csv(lut_path).set_index("n")
        scales = lut.loc[N, WEIGHTS].astype(float).to_dict()
        scales["spear_loss"] = 0.0
        full = load_full(pop)

        for k in FOLDS:
            tag = f"{pop}_n{N}_fold{k}"
            f_path = f"{ABL}/models/F_{tag}_e{EPOCHS}.npz"

            if os.path.exists(f_path):
                continue

            x_full_scaled, x_subsample_scaled, scaler, maf_params, target_matrix = setup(full, pop, N, k)

            with open(f"{ABL}/logs/{tag}.txt", "w") as log:
                gen_f, _ = train(x_full_scaled, x_subsample_scaled, target_matrix, scales, EPOCHS, log)

            save_f(f_path, gen_f, scaler, maf_params)

            for target_pop in POPS:
                sub = load_sub(target_pop, N, k)
                transformed = apply_f(gen_f, scaler, maf_params, sub)
                path = f"{ABL}/transformed/{pop}_to_{target_pop}_n{N}_fold{k}.csv"
                transformed.to_csv(path, index=False)