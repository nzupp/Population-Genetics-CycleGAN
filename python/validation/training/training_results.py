import re
import pandas as pd
from pathlib import Path

logs = Path("/fs/ess/PAA0202/Zuppas/Dissertation/Chapter1/Population_Genetics_CycleGAN/logs")
rows = []

for file in logs.glob("*_fold*.txt"):
    pop, n, fold = file.stem.split("_")
    
    # Slice names to get numerical value
    n = int(n[1:])
    fold = int(fold[4:])

    lines = file.read_text().splitlines()
    for line in lines:
        if not line.startswith("epoch "):
            continue

        match = re.search(r"epoch (\d+)/", line)
        epoch = int(match[1])

        temp = line.split(":")[1].split()
        losses = list(zip(temp[::2], temp[1::2]))

        row = {"pop": pop, "n": n, "fold": fold, "epoch": epoch}

        for loss, value in losses:
            row[loss] = float(value)

        rows.append(row)

df = pd.DataFrame(rows)
# Only keep final experiment results
df = df.drop_duplicates(subset=["pop", "n", "fold", "epoch"], keep="first")
df = df.sort_values(["pop", "n", "fold", "epoch"])
df.to_csv("training_losses.csv", index=False)

# Expand csv
long = df.melt(
    id_vars=["pop", "n", "fold", "epoch"],
    var_name="loss",
    value_name="value"
)

keys = ["pop", "n", "epoch", "loss"]
grouped = long.groupby(keys)["value"]

# Calc quartiles
summary = grouped.agg(
    median="median",
    q25=lambda x: x.quantile(0.25),
    q75=lambda x: x.quantile(0.75)
)

summary = summary.reset_index()
summary.to_csv("training_losses_summary.csv", index=False)

# Completed run count
epoch_counts = df.groupby(["pop", "n", "fold"])["epoch"].nunique()

completed = epoch_counts[epoch_counts == 30]
incomplete = epoch_counts[epoch_counts != 30]

print("Training runs:", len(epoch_counts))
print("Completed runs:", len(completed))
print("Incomplete runs:")
print(incomplete)

# Total median losses
print("\nMedian losses across all runs:")
median = df.groupby("epoch").median(numeric_only=True)
median = median.drop(columns=["n", "fold"])
print(median.round(4))



