from math import comb
from pathlib import Path

import numpy as np

from mosched.algorithms.common import nondominated_mask
from mosched.algorithms.moead import Moead, MoeadConfig, das_dennis, tchebycheff
from mosched.data.parsers import parse_pair_pfsp
from mosched.problem.energy import EnergyModel
from mosched.problem.pfsp import PfspProblem

CONFIG = MoeadConfig(divisions=5, neighborhood=5)  # 21 subproblems for fast tests


def small_problem(data_dir: Path) -> PfspProblem:
    inst = parse_pair_pfsp(data_dir / "raw/pfsp/duedates/DD_Ta001.txt")
    return PfspProblem(inst, EnergyModel())


def test_das_dennis_counts_and_sums() -> None:
    for h, m in ((12, 3), (5, 3), (99, 2)):
        weights = das_dennis(h, m)
        assert len(weights) == comb(h + m - 1, m - 1)
        assert np.allclose(weights.sum(axis=1), 1.0)
        assert weights.min() >= 0


def test_tchebycheff_hand_example() -> None:
    objectives = np.array([3.0, 5.0])
    ideal = np.array([1.0, 1.0])
    span = np.array([4.0, 4.0])
    g = tchebycheff(objectives, np.array([[1.0, 0.0], [0.5, 0.5]]), ideal, span)
    assert g[0] == (3 - 1) / 4  # only first objective counts
    assert g[1] == 0.5 * (5 - 1) / 4  # second is the max


def test_run_returns_valid_front(data_dir: Path) -> None:
    problem = small_problem(data_dir)
    result = Moead(CONFIG).run(problem, np.random.default_rng(0), max_evals=2000)
    assert result.evaluations >= 2000
    assert nondominated_mask(result.objectives).all()
    for sol in result.solutions:
        assert sorted(sol.permutation.tolist()) == list(range(20))


def test_deterministic_under_seed(data_dir: Path) -> None:
    problem = small_problem(data_dir)
    r1 = Moead(CONFIG).run(problem, np.random.default_rng(3), max_evals=1000)
    r2 = Moead(CONFIG).run(problem, np.random.default_rng(3), max_evals=1000)
    assert np.array_equal(r1.objectives, r2.objectives)


def test_front_spreads_over_objectives(data_dir: Path) -> None:
    problem = small_problem(data_dir)
    result = Moead(CONFIG).run(problem, np.random.default_rng(1), max_evals=4000)
    # Decomposition should produce more than a single point and a real
    # makespan/energy trade-off.
    assert len(result.objectives) > 1
    assert result.objectives[:, 2].max() > result.objectives[:, 2].min()
