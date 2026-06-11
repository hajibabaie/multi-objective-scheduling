import numpy as np

from mosched.algorithms.common import (
    crowding_distance,
    dominates,
    fast_nondominated_sort,
    nondominated_front,
    nondominated_mask,
)


def test_dominates_truth_table() -> None:
    a = np.array([1.0, 2.0, 3.0])
    assert dominates(a, np.array([2.0, 2.0, 3.0]))  # better in one, equal elsewhere
    assert not dominates(a, a)  # equal does not dominate
    assert not dominates(a, np.array([0.0, 5.0, 3.0]))  # trade-off
    assert dominates(a, np.array([2.0, 3.0, 4.0]))  # better everywhere


def test_sort_hand_example() -> None:
    objectives = np.array(
        [
            [1.0, 5.0],  # front 0
            [3.0, 3.0],  # front 0
            [5.0, 1.0],  # front 0
            [3.0, 5.0],  # front 1 (dominated by [1,5] and [3,3])
            [6.0, 6.0],  # front 2
        ]
    )
    assert fast_nondominated_sort(objectives).tolist() == [0, 0, 0, 1, 2]


def test_sort_matches_pymoo_on_random_sets() -> None:
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

    rng = np.random.default_rng(0)
    for n, m in ((50, 2), (200, 3)):
        objectives = rng.random((n, m))
        ranks = fast_nondominated_sort(objectives)
        pymoo_fronts = NonDominatedSorting().do(objectives)
        for rank, front in enumerate(pymoo_fronts):
            assert (ranks[front] == rank).all()


def test_crowding_distance_hand_example() -> None:
    objectives = np.array([[1.0, 5.0], [2.0, 3.0], [4.0, 2.0], [5.0, 1.0]])
    d = crowding_distance(objectives)
    assert np.isinf(d[0]) and np.isinf(d[3])
    # Interior: normalized neighbor spans, summed over both objectives.
    assert d[1] == (4 - 1) / 4 + (5 - 2) / 4
    assert d[2] == (5 - 2) / 4 + (3 - 1) / 4


def test_crowding_distance_small_fronts_all_infinite() -> None:
    assert np.isinf(crowding_distance(np.array([[1.0, 2.0], [2.0, 1.0]]))).all()


def test_nondominated_mask_and_front() -> None:
    objectives = np.array([[1.0, 5.0], [3.0, 3.0], [3.0, 3.0], [4.0, 4.0], [0.5, 6.0]])
    mask = nondominated_mask(objectives)
    assert mask.tolist() == [True, True, True, False, True]
    front = nondominated_front(objectives)
    assert front.shape == (3, 2)  # duplicate removed


def test_nondominated_mask_chunking_consistent() -> None:
    rng = np.random.default_rng(1)
    objectives = rng.random((1000, 3))
    assert np.array_equal(
        nondominated_mask(objectives, chunk=64), nondominated_mask(objectives, chunk=2048)
    )
