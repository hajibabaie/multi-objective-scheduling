import numpy as np
import pandas as pd
import pytest

from mosched.analysis.stats import (
    a12,
    friedman_test,
    holm_correction,
    pairwise_per_instance,
)
from mosched.analysis.tables import friedman_table, median_iqr_table


def synthetic_runs(rng: np.random.Generator) -> pd.DataFrame:
    """Three algorithms, ten instances, ten seeds; 'good' clearly best on igd_plus."""
    shift = {"good": 0.0, "mid": 0.5, "bad": 1.0}
    rows = [
        {
            "instance": f"i{i:02d}",
            "algorithm": algo,
            "seed": seed,
            "igd_plus": rng.random() + shift[algo],
            "hypervolume": 2.0 - shift[algo] + rng.random() * 0.1,
        }
        for i in range(10)
        for algo in shift
        for seed in range(10)
    ]
    return pd.DataFrame(rows)


def test_a12_hand_values() -> None:
    assert a12(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert a12(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert a12(np.array([1.0, 3.0]), np.array([2.0, 2.0])) == 0.5


def test_holm_correction_bounds() -> None:
    p = np.array([0.01, 0.04, 0.03])
    adjusted = holm_correction(p)
    assert (adjusted >= p).all()
    assert (adjusted <= 1.0).all()
    assert adjusted[0] == pytest.approx(0.03)  # smallest p times 3


def test_friedman_ranks_identify_best() -> None:
    runs = synthetic_runs(np.random.default_rng(0))
    means = runs.pivot_table(
        index="instance", columns="algorithm", values="igd_plus", aggfunc="mean"
    )
    result = friedman_test(means, minimize=True)
    assert result.p_value < 0.01
    assert result.mean_ranks.idxmin() == "good"
    assert result.posthoc.loc["good", "bad"] < 0.05


def test_pairwise_orientation() -> None:
    runs = synthetic_runs(np.random.default_rng(1))
    table = pairwise_per_instance(runs, "igd_plus")
    good_vs_bad = table[(table["algo_a"] == "bad") & (table["algo_b"] == "good")]
    assert (good_vs_bad["a12"] > 0.5).all()  # 'bad' has larger igd_plus
    assert (table["p_holm"] >= table["p_value"] - 1e-15).all()

    hv = pairwise_per_instance(runs, "hypervolume")
    hv_pair = hv[(hv["algo_a"] == "bad") & (hv["algo_b"] == "good")]
    assert (hv_pair["a12"] > 0.5).all()  # reoriented: > 0.5 still means worse


def test_latex_tables_render() -> None:
    runs = synthetic_runs(np.random.default_rng(2))
    table = median_iqr_table(runs, "igd_plus")
    assert "\\toprule" in table and "\\textbf{" in table and "i00" in table

    means = runs.pivot_table(
        index="instance", columns="algorithm", values="igd_plus", aggfunc="mean"
    )
    rendered = friedman_table({"igd_plus": friedman_test(means, minimize=True)})
    assert "igd plus" in rendered and "rank(good)" in rendered
