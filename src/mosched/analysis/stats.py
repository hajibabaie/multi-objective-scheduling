"""Non-parametric comparison methodology (Derrac et al., Swarm Evo. Comp. 1, 2011).

- Omnibus: Friedman test on per-instance mean indicator values.
- Post-hoc: Conover-Friedman with Holm correction (scikit-posthocs).
- Pairwise per instance: Mann-Whitney U over the replications, with the
  Vargha-Delaney A12 effect size and Holm correction across instances.

A12 here is P(X > Y) + 0.5 P(X = Y). For minimized indicators (IGD+,
epsilon) a value below 0.5 favors X; for hypervolume the reverse. The
`minimize` flag reorients values so that "A12 < 0.5 means X is better"
always holds in the returned tables.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy import stats

INDICATORS = {"hypervolume": False, "igd": True, "igd_plus": True, "epsilon": True}
# name -> minimized?


def a12(x: np.ndarray, y: np.ndarray) -> float:
    """Vargha-Delaney effect size: P(X > Y) + 0.5 P(X = Y)."""
    u1 = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(u1 / (len(x) * len(y)))


@dataclass
class FriedmanResult:
    statistic: float
    p_value: float
    mean_ranks: pd.Series  # lower rank = better
    posthoc: pd.DataFrame  # Holm-adjusted p-value matrix


def friedman_test(per_instance_means: pd.DataFrame, minimize: bool) -> FriedmanResult:
    """`per_instance_means`: rows = instances, columns = algorithms."""
    oriented = per_instance_means if minimize else -per_instance_means
    statistic, p_value = stats.friedmanchisquare(
        *[oriented[c].to_numpy() for c in oriented.columns]
    )
    posthoc = sp.posthoc_conover_friedman(oriented.to_numpy(), p_adjust="holm")
    posthoc.index = posthoc.columns = oriented.columns
    return FriedmanResult(
        statistic=float(statistic),
        p_value=float(p_value),
        mean_ranks=oriented.rank(axis=1).mean(),
        posthoc=posthoc,
    )


def holm_correction(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjustment."""
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * p_values[idx])
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted


def pairwise_per_instance(runs: pd.DataFrame, indicator: str) -> pd.DataFrame:
    """Per-instance Mann-Whitney + A12 for every algorithm pair, Holm-corrected.

    `runs` columns: instance, algorithm, <indicator>. Returns one row per
    (algorithm pair, instance); A12 oriented so < 0.5 means `algo_a` better.
    """
    minimize = INDICATORS[indicator]
    rows = []
    for algo_a, algo_b in combinations(sorted(runs["algorithm"].unique()), 2):
        for instance, group in runs.groupby("instance"):
            x = group.loc[group["algorithm"] == algo_a, indicator].to_numpy()
            y = group.loc[group["algorithm"] == algo_b, indicator].to_numpy()
            if not minimize:
                x, y = -x, -y
            p = float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
            rows.append(
                {
                    "indicator": indicator,
                    "algo_a": algo_a,
                    "algo_b": algo_b,
                    "instance": instance,
                    "p_value": p,
                    "a12": a12(x, y),
                }
            )
    table = pd.DataFrame(rows)
    table["p_holm"] = np.concatenate(
        [
            holm_correction(group["p_value"].to_numpy())
            for _, group in table.groupby(["algo_a", "algo_b"], sort=True)
        ]
    )
    return table
