"""Figures: indicator boxplots, Pareto front projections, CD diagram."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp

from mosched.analysis.stats import INDICATORS, FriedmanResult

OBJECTIVE_LABELS = ["$C_{max}$", "Total tardiness", "TEC [kWh]"]


def indicator_boxplots(runs: pd.DataFrame, out_dir: Path) -> Path:
    """One panel per indicator, one box per algorithm (pooled over instances)."""
    algorithms = sorted(runs["algorithm"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, indicator in zip(axes.flat, INDICATORS, strict=True):
        ax.boxplot(
            [runs.loc[runs["algorithm"] == a, indicator] for a in algorithms],
            tick_labels=algorithms,
        )
        ax.set_title(indicator.replace("_", " "))
    fig.tight_layout()
    path = out_dir / "indicator_boxplots.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def pareto_projections(fronts: dict[str, np.ndarray], instance: str, out_dir: Path) -> Path:
    """The three 2-D projections of the final fronts of each algorithm."""
    pairs = [(0, 1), (0, 2), (1, 2)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (i, j) in zip(axes, pairs, strict=True):
        for algorithm, points in sorted(fronts.items()):
            ax.scatter(points[:, i], points[:, j], s=12, alpha=0.7, label=algorithm)
        ax.set_xlabel(OBJECTIVE_LABELS[i])
        ax.set_ylabel(OBJECTIVE_LABELS[j])
    axes[0].legend()
    fig.suptitle(f"Final Pareto front approximations: {instance}")
    fig.tight_layout()
    path = out_dir / f"pareto_{instance}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def cd_diagram(result: FriedmanResult, indicator: str, out_dir: Path) -> Path:
    """Critical-difference diagram from mean ranks + Holm-adjusted post-hoc."""
    fig, ax = plt.subplots(figsize=(7, 2.2))
    sp.critical_difference_diagram(result.mean_ranks, result.posthoc, ax=ax)
    ax.set_title(f"Mean ranks ({indicator.replace('_', ' ')})")
    fig.tight_layout()
    path = out_dir / f"cd_{indicator}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
