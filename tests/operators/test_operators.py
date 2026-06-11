import numpy as np
import pytest

from mosched.operators.aos import OperatorSelector
from mosched.operators.crossover import PERMUTATION_CROSSOVERS, cross_levels, ox, pmx, sjox
from mosched.operators.mutation import PERMUTATION_MUTATIONS, mutate_levels


class StubRng:
    """Returns predetermined values for `choice` / `integers`."""

    def __init__(self, value: list[int]) -> None:
        self.value = np.array(value, dtype=np.int64)

    def choice(self, *args: object, **kwargs: object) -> np.ndarray:
        return self.value

    def integers(self, *args: object, **kwargs: object) -> np.int64:
        return np.int64(self.value[0])


def is_permutation(arr: np.ndarray, n: int) -> bool:
    return sorted(arr.tolist()) == list(range(n))


def test_ox_textbook_example() -> None:
    p1 = np.arange(9, dtype=np.int64)
    p2 = np.array([8, 2, 6, 7, 1, 5, 4, 0, 3], dtype=np.int64)
    child = ox(p1, p2, StubRng([3, 7]))  # type: ignore[arg-type]
    assert child.tolist() == [2, 7, 1, 3, 4, 5, 6, 0, 8]


def test_pmx_textbook_example() -> None:
    p1 = np.arange(9, dtype=np.int64)
    p2 = np.array([8, 2, 6, 7, 1, 5, 4, 0, 3], dtype=np.int64)
    child = pmx(p1, p2, StubRng([3, 7]))  # type: ignore[arg-type]
    assert child.tolist() == [8, 2, 1, 3, 4, 5, 6, 0, 7]


def test_sjox_keeps_common_jobs() -> None:
    p1 = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    p2 = np.array([0, 4, 2, 1, 3, 5], dtype=np.int64)  # jobs 0, 2, 5 share positions
    child = sjox(p1, p2, StubRng([2]))  # type: ignore[arg-type]
    assert child[0] == 0 and child[2] == 2 and child[5] == 5
    assert is_permutation(child, 6)


@pytest.mark.parametrize("name", list(PERMUTATION_CROSSOVERS))
def test_crossovers_produce_valid_permutations(name: str) -> None:
    rng = np.random.default_rng(hash(name) % 2**32)
    for n in (2, 5, 20, 50):
        for _ in range(20):
            p1 = rng.permutation(n).astype(np.int64)
            p2 = rng.permutation(n).astype(np.int64)
            child = PERMUTATION_CROSSOVERS[name](p1, p2, rng)
            assert is_permutation(child, n), name


@pytest.mark.parametrize("name", list(PERMUTATION_MUTATIONS))
def test_mutations_produce_valid_permutations(name: str) -> None:
    rng = np.random.default_rng(1)
    for n in (2, 5, 20):
        for _ in range(20):
            perm = rng.permutation(n).astype(np.int64)
            child = PERMUTATION_MUTATIONS[name](perm, rng)
            assert is_permutation(child, n), name


def test_level_operators_stay_in_range() -> None:
    rng = np.random.default_rng(2)
    l1 = rng.integers(0, 3, (10, 5), dtype=np.int64)
    l2 = rng.integers(0, 3, (10, 5), dtype=np.int64)
    child = cross_levels(l1, l2, rng)
    assert ((child == l1) | (child == l2)).all()
    mutated = mutate_levels(child, prob=0.5, n_levels=3, rng=rng)
    assert mutated.min() >= 0 and mutated.max() <= 2


def test_adaptive_pursuit_concentrates_on_best_operator() -> None:
    selector = OperatorSelector(4, method="adaptive_pursuit", p_min=0.05)
    rng = np.random.default_rng(3)
    for _ in range(100):
        op = selector.select(rng)
        selector.reward(op, improvement=1.0 if op == 2 else 0.0)
    assert selector.probs.argmax() == 2
    assert selector.probs[2] > 0.7
    assert selector.probs.min() >= 0.04  # floor approximately respected
    assert selector.probs.sum() == pytest.approx(1.0)


def test_probability_matching_is_a_distribution() -> None:
    selector = OperatorSelector(3, method="probability_matching", p_min=0.1)
    rng = np.random.default_rng(4)
    for _ in range(50):
        op = selector.select(rng)
        selector.reward(op, improvement=float(op))
    assert selector.probs.sum() == pytest.approx(1.0)
    assert selector.probs.min() >= 0.1 - 1e-12
    assert selector.probs.argmax() == 2
