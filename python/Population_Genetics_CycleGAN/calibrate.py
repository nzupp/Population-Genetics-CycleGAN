import os
import pandas as pd
from pgcg import *

if __name__ == "__main__":
    os.makedirs(f"{OUT}/LUTs", exist_ok=True)
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    
    for pop in POPS:
        full = load_full(pop)
        for n in NS:
            lut_path = f"{OUT}/LUTs/loss_scaling_lut_{pop}_n{n}.csv"
            if os.path.exists(lut_path):
                print(f"LUT already exists: {lut_path}", flush=True)
                continue
            
            x_full_scaled, x_subsample_scaled, _, _, target_matrix = setup(full, pop, n, 1)
            initial_weights = {loss: 1.0 for loss in WEIGHTS}
            
            with open(f"{OUT}/logs/{pop}_n{n}_calibration.txt", "w") as log:
                _, mean_losses = train(x_full_scaled, x_subsample_scaled, target_matrix, initial_weights, CAL_EPOCHS, log)
            
            w = {loss: max(round(1.0 / mean_losses[loss], 1), 0.1) for loss in WEIGHTS}
            pd.DataFrame([{"pop": pop, "n": n, **w}]).to_csv(lut_path, index=False)
            print(f"calibrated {pop} n={n}: {w}", flush=True)