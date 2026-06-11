from pathlib import Path

import numpy as np
import pytest

from mosched.data.registry import load_jsp
from mosched.operators.crossover import REPETITION_CROSSOVERS
from mosched.operators.mutation import PERMUTATION_MUTATIONS
from mosched.operators.neighborhood import critical_block_mutation
from mosched.operators.registry import variation_operators
from mosched.problem.energy import EnergyModel
from mosched.problem.jsp import JspProblem


def random_repetition(n_jobs: int, n_machines: int, rng: np.random.Generator) -> np.ndarray:
    seq = np.repeat(np.arange(n_jobs, dtype=np.int64), n_machines)
    rng.shuffle(seq)
    return seq


def multiset_ok(seq: np.ndarray, n_jobs: int, n_machines: int) -> bool:
    return np.bincount(seq, minlength=n_jobs).tolist() == [n_machines] * n_jobs


@pytest.mark.parametrize("name", list(REPETITION_CROSSOVERS))
def test_repetition_crossovers_keep_multiset(name: str) -> None:
    rng = np.random.default_rng(0)
    for n_jobs, n_machines in ((2, 2), (5, 4), (15, 15)):
        for _ in range(20):
            p1 = random_repetition(n_jobs, n_machines, rng)
            p2 = random_repetition(n_jobs, n_machines, rng)
            child = REPETITION_CROSSOVERS[name](p1, p2, rng)
            assert multiset_ok(child, n_jobs, n_machines), name


def test_ppx_preserves_parent_precedence() -> None:
    # With identical parents, PPX must reproduce them exactly.
    rng = np.random.default_rng(1)
    p = random_repetition(6, 5, rng)
    assert np.array_equal(REPETITION_CROSSOVERS["ppx"](p, p.copy(), rng), p)


@pytest.mark.parametrize("name", list(PERMUTATION_MUTATIONS))
def test_mutations_keep_repetition_multiset(name: str) -> None:
    rng = np.random.default_rng(2)
    seq = random_repetition(5, 4, rng)
    child = PERMUTATION_MUTATIONS[name](seq, rng)
    assert multiset_ok(child, 5, 4)


def test_critical_block_mutation_valid_and_targets_critical_path(data_dir: Path) -> None:
    problem = JspProblem(load_jsp(data_dir, "ft06"), EnergyModel())
    mutate = critical_block_mutation(problem)
    rng = np.random.default_rng(3)
    changed = 0
    for _ in range(20):
        seq = problem.random_solution(rng).permutation
        child = mutate(seq, rng)
        assert multiset_ok(child, 6, 6)
        if not np.array_equal(child, seq):
            changed += 1
    assert changed >= 15  # nearly always finds a critical block to perturb


def test_variation_operators_dispatch(data_dir: Path) -> None:
    jsp = JspProblem(load_jsp(data_dir, "ft06"), EnergyModel())
    crossovers, mutations = variation_operators(jsp)
    assert len(crossovers) == 2 and len(mutations) == 4
