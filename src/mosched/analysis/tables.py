"""LaTeX (booktabs) tables for the technical report."""

import pandas as pd

from mosched.analysis.stats import INDICATORS, FriedmanResult


def median_iqr_table(runs: pd.DataFrame, indicator: str) -> str:
    """Rows = instances, columns = algorithms, cells = median (IQR); best in bold."""
    minimize = INDICATORS[indicator]
    median = runs.pivot_table(
        index="instance", columns="algorithm", values=indicator, aggfunc="median"
    )
    q75 = runs.pivot_table(
        index="instance", columns="algorithm", values=indicator, aggfunc=lambda v: v.quantile(0.75)
    )
    q25 = runs.pivot_table(
        index="instance", columns="algorithm", values=indicator, aggfunc=lambda v: v.quantile(0.25)
    )
    iqr = q75 - q25
    best = median.idxmin(axis=1) if minimize else median.idxmax(axis=1)

    lines = [
        "\\begin{tabular}{l" + "c" * len(median.columns) + "}",
        "\\toprule",
        "Instance & " + " & ".join(median.columns) + " \\\\",
        "\\midrule",
    ]
    for raw_name, row in median.iterrows():
        instance = str(raw_name)
        cells = []
        for algo in median.columns:
            cell = f"{row[algo]:.4f} ({iqr.loc[instance, algo]:.4f})"
            if algo == str(best[instance]):
                cell = f"\\textbf{{{cell}}}"
            cells.append(cell)
        lines.append(f"{instance} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def friedman_table(results: dict[str, FriedmanResult]) -> str:
    """One row per indicator: Friedman statistic, p-value, mean ranks."""
    algorithms = list(next(iter(results.values())).mean_ranks.index)
    lines = [
        "\\begin{tabular}{lrr" + "r" * len(algorithms) + "}",
        "\\toprule",
        "Indicator & $\\chi^2_F$ & $p$ & " + " & ".join(f"rank({a})" for a in algorithms) + " \\\\",
        "\\midrule",
    ]
    for indicator, res in results.items():
        ranks = " & ".join(f"{res.mean_ranks[a]:.2f}" for a in algorithms)
        name = indicator.replace("_", " ")
        lines.append(f"{name} & {res.statistic:.2f} & {res.p_value:.2e} & {ranks} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)
