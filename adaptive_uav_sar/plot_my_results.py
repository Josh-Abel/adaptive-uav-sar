from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# Disable LaTeX rendering
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["text.usetex"] = False

# Paths
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = ROOT / "plots" / "my_results"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_DRONES = 1

# Load all results for the selected number of drones
dataframes = []

for file in RESULTS_DIR.glob(
    f"comparative_metrics_results_n{NUM_DRONES}_budget*.csv"
):
    match = re.search(r"budget(\d+)", file.stem)

    if match is None:
        continue

    budget = int(match.group(1))
    df = pd.read_csv(file)

    df["Budget (km)"] = budget / 1000
    dataframes.append(df)

    print(f"Loaded: {file.name}")

if not dataframes:
    raise FileNotFoundError("No matching results files found.")

results = pd.concat(dataframes, ignore_index=True)

# Metrics to visualize
metrics = {
    "Likelihood Score": "Likelihood Score",
    "Time-Discounted Score": "Time-Discounted Score",
    "Victims Found (%)": "Victims Found (%)",
    "Area Covered (km²)": "Area Covered (km²)",
    "Total Path Length (km)": "Total Path Length (km)",
}

# Automatically identify available environment sizes
# environment_sizes = results["Environment Size"].unique()
environment_sizes = ["small"]

print("Available environment sizes:", environment_sizes)

for size in environment_sizes:

    data = results[
        results["Environment Size"] == size
    ].copy()

    algorithms = sorted(data["Algorithm"].unique())
    budgets = sorted(data["Budget (km)"].unique())

    x = np.arange(len(algorithms))
    width = 0.8 / len(budgets)

    for metric, ylabel in metrics.items():

        if metric not in data.columns:
            print(f"Missing column: {metric}")
            continue

        fig, ax = plt.subplots(figsize=(10, 6))

        for i, budget in enumerate(budgets):

            subset = data[data["Budget (km)"] == budget]

            grouped = subset.groupby("Algorithm")[metric]

            means = grouped.mean().reindex(algorithms)
            sems = grouped.sem().reindex(algorithms)
            counts = grouped.count().reindex(algorithms)

            # 95% confidence interval using Student's t
            ci = sems * stats.t.ppf(0.975, counts - 1)
            ci = ci.fillna(0)

            positions = x + (i - (len(budgets) - 1) / 2) * width

            bars = ax.bar(
                positions,
                means,
                width,
                yerr=ci,
                capsize=4,
                label=f"{budget:g} km budget",
                alpha=0.85,
            )

            ax.bar_label(
                bars,
                fmt="%.3g",
                padding=4,
                fontsize=9,
            )

        ax.set_title(
            f"{metric} - {size.capitalize()} Environment"
        )

        ax.set_xticks(x)
        ax.set_xticklabels(algorithms)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Search Algorithm")
        ax.legend()
        ax.margins(y=0.15)
        ax.grid(axis="x", visible=False)

        fig.tight_layout()

        filename = re.sub(
            r"[^a-zA-Z0-9]+", "_", metric
        ).strip("_").lower()

        output = PLOTS_DIR / f"{size}_{filename}"

        fig.savefig(f"{output}.png", dpi=300)
        fig.savefig(f"{output}.pdf")

        plt.close(fig)

        print(f"Saved: {output.name}")

print(f"\nAll plots saved to: {PLOTS_DIR}")
