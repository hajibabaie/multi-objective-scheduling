from pathlib import Path

import numpy as np

from mosched.algorithms.common import nondominated_mask
from mosched.algorithms.nsga2 import Nsga2, Nsga2Config
from mosched.data.parsers import parse_pair_pfsp
from mosched.operators.seeding import neh
from mosched.problem.energy import EnergyModel
from mosched.problem.pfsp import PfspProblem

CONFIG = Nsga2Config(pop_size=20)


def small_problem(data_dir: Path) -> PfspProblem:
    inst = parse_pair_pfsp(data_dir / "raw/pfsp/duedates/DD_Ta001.txt")
    return PfspProblem(inst, EnergyModel())


def test_run_returns_valid_front(data_dir: Path) -> None:
    problem = small_problem(data_dir)
    result = Nsga2(CONFIG).run(problem, np.random.default_rng(0), max_evals=2000)

    assert 2000 <= result.evaluations < 2000 + CONFIG.pop_size
    assert result.generations > 0
    assert len(result.solutions) == len(result.objectives) >= 1
    assert nondominated_mask(result.objectives).all()  # mutually non-dominated
    for sol in result.solutions:
        assert sorted(sol.permutation.tolist()) == list(range(20))
        assert sol.levels.min() >= 0 and sol.levels.max() < 3


def test_deterministic_under_seed(data_dir: Path) -> None:
    problem = small_problem(data_dir)
    r1 = Nsga2(CONFIG).run(problem, np.random.default_rng(7), max_evals=1000)
    r2 = Nsga2(CONFIG).run(problem, np.random.default_rng(7), max_evals=1000)
    assert np.array_equal(r1.objectives, r2.objectives)


def test_search_improves_on_neh_seed(data_dir: Path) -> None:
    problem = small_problem(data_dir)
    levels = np.full((20, 5), problem.baseline_level, dtype=np.int64)
    neh_objs = problem.evaluate(neh(problem.proc_times), levels)

    result = Nsga2(CONFIG).run(problem, np.random.default_rng(1), max_evals=4000)
    # The NEH seed is in the initial population, so the front's best makespan
    # can never be worse; with 4000 evaluations it should strictly improve TEC.
    assert result.objectives[:, 0].min() <= neh_objs[0]
    assert result.objectives[:, 2].min() < neh_objs[2]


def test_generation_callback_invoked(data_dir: Path) -> None:
    problem = small_problem(data_dir)
    seen: list[tuple[int, int, int]] = []
    Nsga2(CONFIG).run(
        problem,
        np.random.default_rng(2),
        max_evals=500,
        on_generation=lambda gen, evals, front: seen.append((gen, evals, len(front))),
    )
    assert [g for g, _, _ in seen] == list(range(1, len(seen) + 1))
    assert all(f >= 1 for _, _, f in seen)
