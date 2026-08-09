"""
Publication-quality figures from benchmark results.
Generates the plots needed for the IEEE paper.
"""

import argparse
import os

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
import seaborn as sns


# IEEE-friendly style
mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "lines.linewidth": 1.5,
    "lines.markersize": 5,
})

PRECISION_COLORS = {
    "fp64": "#2c3e50",
    "fp32": "#2980b9",
    "fp16": "#e74c3c",
}
PRECISION_ORDER = ["fp64", "fp32", "fp16"]


def load_results(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "error" in df.columns:
        df = df[df["error"].isna()].drop(columns=["error"])
    return df


def plot_quality_vs_precision(df: pd.DataFrame, output_dir: str):
    """Figure 1: NMI and ARI vs precision mode, grouped by refinement steps."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))

    for ax, metric, title in zip(
        axes, ["nmi", "ari"], ["Normalised Mutual Information", "Adjusted Rand Index"]
    ):
        # aggregate across datasets
        agg = df.groupby(["precision", "refinement_steps"])[metric].agg(["mean", "std"]).reset_index()

        for prec in PRECISION_ORDER:
            subset = agg[agg["precision"] == prec]
            ax.errorbar(
                subset["refinement_steps"],
                subset["mean"],
                yerr=subset["std"],
                label=prec.upper(),
                color=PRECISION_COLORS[prec],
                marker="o",
                capsize=3,
            )

        ax.set_xlabel("Refinement steps")
        ax.set_ylabel(title)
        ax.legend()
        ax.set_xticks([0, 1, 2, 5])
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "quality_vs_precision.pdf")
    plt.savefig(path)
    plt.savefig(path.replace(".pdf", ".png"))
    print(f"Saved {path}")
    plt.close()


def plot_time_vs_problem_size(df: pd.DataFrame, output_dir: str):
    """Figure 2: Wall-clock time vs n, by precision mode (refinement=0)."""
    fig, ax = plt.subplots(figsize=(4, 3))

    subset = df[df["refinement_steps"] == 0]
    for prec in PRECISION_ORDER:
        prec_df = subset[subset["precision"] == prec]
        agg = prec_df.groupby("n_samples")["time_total"].agg(["mean", "std"]).reset_index()
        ax.errorbar(
            agg["n_samples"],
            agg["mean"],
            yerr=agg["std"],
            label=prec.upper(),
            color=PRECISION_COLORS[prec],
            marker="o",
            capsize=3,
        )

    ax.set_xlabel("Number of samples (n)")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "time_vs_n.pdf")
    plt.savefig(path)
    plt.savefig(path.replace(".pdf", ".png"))
    print(f"Saved {path}")
    plt.close()


def plot_phase_breakdown(df: pd.DataFrame, output_dir: str):
    """Figure 3: Stacked bar chart of time per phase."""
    fig, ax = plt.subplots(figsize=(5, 3))

    phases = ["time_graph", "time_eigen", "time_refinement", "time_kmeans"]
    phase_labels = ["Graph", "Eigensolve", "Refinement", "K-means"]
    colors = ["#3498db", "#e74c3c", "#f39c12", "#2ecc71"]

    # pick one dataset size for clarity
    sizes = sorted(df["n_samples"].unique())
    target_n = sizes[len(sizes) // 2]  # middle size
    subset = df[df["n_samples"] == target_n]

    configs = []
    for prec in PRECISION_ORDER:
        for steps in sorted(subset["refinement_steps"].unique()):
            row = subset[(subset["precision"] == prec) & (subset["refinement_steps"] == steps)]
            if len(row) > 0:
                configs.append((f"{prec.upper()}\nr={steps}", row.iloc[0]))

    x = np.arange(len(configs))
    bottoms = np.zeros(len(configs))
    for phase, label, color in zip(phases, phase_labels, colors):
        values = [c[1][phase] if phase in c[1] else 0 for c in configs]
        ax.bar(x, values, bottom=bottoms, label=label, color=color, width=0.6)
        bottoms += values

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in configs], fontsize=7)
    ax.set_ylabel("Time (s)")
    ax.set_title(f"Phase breakdown (n={target_n})")
    ax.legend(fontsize=7)
    plt.tight_layout()
    path = os.path.join(output_dir, "phase_breakdown.pdf")
    plt.savefig(path)
    plt.savefig(path.replace(".pdf", ".png"))
    print(f"Saved {path}")
    plt.close()


def plot_eigenvalue_residual(df: pd.DataFrame, output_dir: str):
    """Figure 4: Eigenvalue residual vs refinement steps."""
    fig, ax = plt.subplots(figsize=(4, 3))

    for prec in ["fp32", "fp16"]:
        subset = df[df["precision"] == prec]
        agg = subset.groupby("refinement_steps")["eigenvalue_residual"].agg(["mean", "std"]).reset_index()
        ax.errorbar(
            agg["refinement_steps"],
            agg["mean"],
            yerr=agg["std"],
            label=prec.upper(),
            color=PRECISION_COLORS[prec],
            marker="o",
            capsize=3,
        )

    # FP64 baseline
    fp64_residual = df[df["precision"] == "fp64"]["eigenvalue_residual"].mean()
    ax.axhline(fp64_residual, color=PRECISION_COLORS["fp64"], linestyle="--",
               label="FP64 baseline", alpha=0.7)

    ax.set_xlabel("Refinement steps")
    ax.set_ylabel("Eigenvalue relative residual")
    ax.set_yscale("log")
    ax.set_xticks([0, 1, 2, 5])
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "eigenvalue_residual.pdf")
    plt.savefig(path)
    plt.savefig(path.replace(".pdf", ".png"))
    print(f"Saved {path}")
    plt.close()


def plot_refinement_cost(df: pd.DataFrame, output_dir: str):
    """Figure 5: Is refinement worth it? Cost ratio vs quality recovery."""
    fig, ax = plt.subplots(figsize=(4, 3))

    for prec in ["fp32", "fp16"]:
        subset = df[(df["precision"] == prec) & (df["refinement_steps"] > 0)]
        if len(subset) == 0:
            continue
        ax.scatter(
            subset["refinement_cost_ratio"],
            subset["nmi"],
            label=prec.upper(),
            color=PRECISION_COLORS[prec],
            alpha=0.6,
            s=20,
        )

    ax.axvline(1.0, color="gray", linestyle="--", alpha=0.5, label="Break-even")
    ax.set_xlabel("Refinement cost ratio (< 1 = worth it)")
    ax.set_ylabel("NMI")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "refinement_cost.pdf")
    plt.savefig(path)
    plt.savefig(path.replace(".pdf", ".png"))
    print(f"Saved {path}")
    plt.close()


def generate_all(csv_path: str, output_dir: str):
    """Generate all figures."""
    os.makedirs(output_dir, exist_ok=True)
    df = load_results(csv_path)
    print(f"Loaded {len(df)} results from {csv_path}")

    plot_quality_vs_precision(df, output_dir)
    plot_time_vs_problem_size(df, output_dir)
    plot_phase_breakdown(df, output_dir)
    plot_eigenvalue_residual(df, output_dir)
    plot_refinement_cost(df, output_dir)

    print(f"\nAll figures saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Generate publication figures")
    parser.add_argument("--input", default="results/cpu_baseline.csv")
    parser.add_argument("--output-dir", default="results/figures")
    args = parser.parse_args()
    generate_all(args.input, args.output_dir)


if __name__ == "__main__":
    main()
