import argparse
import os
import pandas as pd
from pgcg import *

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pop", choices=POPS)
    parser.add_argument("n", type=int, choices=NS)
    args = parser.parse_args()
    POP, N = args.pop, args.n

    for d in ("transformed", "models", "checkpoints", "logs"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)

    lut_path = f"{OUT}/LUTs/loss_scaling_lut_{POP}_n{N}.csv"
    lut = pd.read_csv(lut_path).set_index("n")
    scales = lut.loc[N, WEIGHTS].astype(float).to_dict()

    full = {pop: load_full(pop) for pop in POPS}
    for k in FOLDS:
        tag = f"{POP}_n{N}_fold{k}"
        f_path = f"{OUT}/models/F_{tag}_e{EPOCHS}.npz"
        
        model_exists = os.path.exists(f_path)
        outputs_exist = all(os.path.exists(out_path(POP, N, k, target_pop)) for target_pop in POPS)
        if model_exists and outputs_exist:
            print(f"cached: {tag}", flush=True)
            continue
        
        x_full_scaled, x_subsample_scaled, scaler, maf_params, target_matrix = setup(full[POP], POP, N, k)
        
        with open(f"{OUT}/logs/{tag}.txt", "a") as log:
            log.write(f"{tag}: {len(x_subsample_scaled)} subsample windows {POP} full ({len(x_full_scaled)}); weights {scales}\n")
            ckpt_dir = f"{OUT}/checkpoints/{tag}"
            gen_f, _ = train(x_full_scaled, x_subsample_scaled, target_matrix, scales, EPOCHS, log, ckpt_dir=ckpt_dir)
        
        save_f(f_path, gen_f, scaler, maf_params)
        
        for target_pop in POPS:
            sub = load_sub(target_pop, N, k)
            transformed = apply_f(gen_f, scaler, maf_params, sub)
            path = out_path(POP, N, k, target_pop)
            transformed.to_csv(path, index=False)
                