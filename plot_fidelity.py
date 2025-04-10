"""Reproduce the fidelity-evaluation bar chart reported in the paper.

Compares the mean accuracy drop after removing the top 15 % most-important
features according to each XAI method. Lower accuracy drop means the XAI
method pointed at less-important features; higher drop is more faithful.

Usage:
    python plot_fidelity.py --output results/figures/figure3_fidelity.png
"""
from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


METHODS = [
    "Random Removal",
    "Unimodal Image IG",
    "Unimodal Text IG",
    "Naive Multimodal IG",
    "Proposed Fused XAI",
]
MEAN_ACCURACY_DROP = np.array([1.9, 6.9, 8.5, 11.8, 17.6])   # values from the paper
CI_HALF_WIDTH = np.array([0.5, 1.2, 1.5, 1.8, 2.2])          # 95 % CI half-widths


def build_figure() -> plt.Figure:
    df = pd.DataFrame({
        "Method": METHODS,
        "Mean Accuracy Drop (%)": MEAN_ACCURACY_DROP,
        "CI Half Width": CI_HALF_WIDTH,
    }).sort_values("Mean Accuracy Drop (%)", ascending=True).reset_index(drop=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    palette = sns.color_palette("Blues_d", len(df))

    sns.barplot(
        data=df,
        x="Mean Accuracy Drop (%)",
        y="Method",
        orient="h",
        palette=palette,
        ax=ax,
        hue="Method",
        dodge=False,
        legend=False,
    )

    ypos = np.arange(len(df))
    ax.errorbar(
        x=df["Mean Accuracy Drop (%)"],
        y=ypos,
        xerr=df["CI Half Width"],
        fmt="none",
        ecolor="black",
        capsize=5,
    )

    ax.set_title(
        "Fidelity evaluation: mean accuracy drop after removing top 15 % features",
        fontsize=14,
    )
    ax.set_xlabel("Mean Accuracy Drop (%)", fontsize=12)
    ax.set_ylabel("XAI Method", fontsize=12)

    # Annotate bar ends with values
    x_range = ax.get_xlim()[1] - ax.get_xlim()[0]
    text_offset = x_range * 0.01
    for i, value in enumerate(df["Mean Accuracy Drop (%)"]):
        ax.text(
            value + df["CI Half Width"].iloc[i] + text_offset,
            ypos[i],
            f"{value:.1f}%",
            va="center",
            ha="left",
            fontsize=10,
        )

    max_x = float((df["Mean Accuracy Drop (%)"] + df["CI Half Width"]).max() + text_offset * 5)
    ax.set_xlim(0, max_x)
    ax.tick_params(axis="y", labelsize=10)
    ax.tick_params(axis="x", labelsize=10)
    plt.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description="Plot the fidelity-comparison bar chart")
    parser.add_argument("--output", type=str, default=None,
                        help="Optional path to save the figure (PNG / PDF inferred by extension)")
    parser.add_argument("--no-show", action="store_true",
                        help="Do not open an interactive window")
    args = parser.parse_args()

    fig = build_figure()

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        fig.savefig(args.output, dpi=300, bbox_inches="tight")
        print(f"Saved figure to {args.output}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
