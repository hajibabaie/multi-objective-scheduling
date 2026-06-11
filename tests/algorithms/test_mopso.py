from pathlib import Path

import numpy as np

from mosched.algorithms.common import nondominated_mask
from mosched.algorithms.mopso import Archive, Mopso, MopsoConfig, apply_swaps, swap_sequence
from mosched.data.parsers import parse_pair_pfsp
from mosched.problem.encoding import Solution
from mosched.problem.energy import EnergyModel
from mosched.problem.pfsp import PfspProblem

CONFIG = MopsoConfig(swarm_size=20, archive_size=30)


def small_problem(data_dir: Path) -> PfspProblem:
    inst = parse_pair_pfsp(data_dir / "raw/pfsp/duedates/DD_Ta001.txt")
    return PfspProblem(inst, EnergyModel())


def test_swap_sequence_transforms_source_into_target() -> None:
    rng = np.random.default_rng(0)
    for n in (2, 5, 20, 50):
        for _ in range(20):
            source = rng.permutation(n).astype(np.int64)
            target = rng.permutation(n).astype(np.int64)
            assert np.array_equal(apply_swaps(source, swap_sequence(source, target)), target)
    assert swap_sequence(source, source).shape == (0, 2)


def test_swap_sequence_handles_repeated_values() -> None:
    rng = np.random.default_rng(7)
    base = np.repeat(np.arange(5, dtype=np.int64), 3)
    for _ in range(20):
        source, target = base.copy(), base.copy()
        rng.shuffle(source)
        rng.shuffle(target)
        assert np.array_equal(apply_swaps(source, swap_sequence(source, target)), target)


def test_archive_keeps_nondominated_within_capacity() -> None:
    archive = Archive(capacity=5)
    rng = np.random.default_rng(1)
    for _ in range(10):
        sols = [
            Solution(rng.permutation(4).astype(np.int64), np.zeros((4, 2), dtype=np.int64))
            for _ in range(8)
        ]
        objs = rng.random((8, 3))
        archive.add(sols, objs)
        assert len(archive.solutions) <= 5
        assert nondominated_mask(archive.objectives).all()


def test_run_returns_valid_front(data_dir: Path) -> None:
    problem = small_problem(data_dir)
    result = Mopso(CONFIG).run(problem, np.random.default_rng(0), max_evals=2000)
    assert result.evaluations >= 2000
    assert nondominated_mask(result.objectives).all()
    for sol in result.solutions:
        assert sorted(sol.permutation.tolist()) == list(range(20))
        assert sol.levels.min() >= 0 and sol.levels.max() < 3


def test_deterministic_under_seed(data_dir: Path) -> None:
    problem = small_problem(data_dir)
    r1 = Mopso(CONFIG).run(problem, np.random.default_rng(5), max_evals=1000)
    r2 = Mopso(CONFIG).run(problem, np.random.default_rng(5), max_evals=1000)
    assert np.array_equal(r1.objectives, r2.objectives)


def test_archive_improves_over_initial_swarm(data_dir: Path) -> None:
    problem = small_problem(data_dir)
    rng = np.random.default_rng(2)
    result = Mopso(CONFIG).run(problem, rng, max_evals=4000)
    # The archive front must contain a strictly better makespan than a random schedule.
    random_objs = problem.evaluate(
        np.random.default_rng(99).permutation(20).astype(np.int64),
        np.full((20, 5), 1, dtype=np.int64),
    )
    assert result.objectives[:, 0].min() < random_objs[0]
