import numpy as np
import pytest

from mosched.algorithms.common import nondominated_front
from mosched.indicators.quality import epsilon_additive, hypervolume, igd, igd_plus
from mosched.indicators.reference import build_reference, evaluate_front


def random_fronts(n_objectives: int, count: int = 10) -> list[np.ndarray]:
    rng = np.random.default_rng(42 + n_objectives)
    return [
        nondominated_front(rng.random((size, n_objectives)))
        for size in rng.integers(5, 80, size=count)
    ]


def test_hypervolume_single_point() -> None:
    assert hypervolume(np.array([[0.5, 0.5]]), np.array([1.0, 1.0])) == pytest.approx(0.25)
    assert hypervolume(np.array([[0.5, 0.5, 0.5]]), np.array([1.0, 1.0, 1.0])) == pytest.approx(
        0.125
    )
    # Points beyond the reference contribute nothing.
    assert hypervolume(np.array([[1.5, 0.1]]), np.array([1.0, 1.0])) == 0.0


@pytest.mark.parametrize("m", [2, 3])
def test_hypervolume_matches_pymoo(m: int) -> None:
    from pymoo.indicators.hv import HV

    ref = np.full(m, 1.1)
    for front in random_fronts(m):
        expected = float(HV(ref_point=ref)(front))
        assert hypervolume(front, ref) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("m", [2, 3])
def test_igd_variants_match_pymoo(m: int) -> None:
    from pymoo.indicators.igd import IGD
    from pymoo.indicators.igd_plus import IGDPlus

    fronts = random_fronts(m)
    reference = fronts[0]
    for front in fronts[1:]:
        assert igd(front, reference) == pytest.approx(float(IGD(reference)(front)), rel=1e-9)
        assert igd_plus(front, reference) == pytest.approx(
            float(IGDPlus(reference)(front)), rel=1e-9
        )


def test_epsilon_additive_hand_values() -> None:
    reference = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert epsilon_additive(reference, reference) == 0.0
    shifted = reference + 0.25
    assert epsilon_additive(shifted, reference) == pytest.approx(0.25)


def test_reference_front_and_normalized_evaluation() -> None:
    f1 = np.array([[1.0, 10.0], [2.0, 8.0]])  # (2,8) dominated by (1.5,7)
    f2 = np.array([[1.5, 7.0], [3.0, 12.0]])  # (3,12) dominated by both
    ref = build_reference([f1, f2])
    assert ref.points.tolist() == [[1.0, 10.0], [1.5, 7.0]]
    assert ref.ideal.tolist() == [1.0, 7.0]
    assert ref.nadir.tolist() == [1.5, 10.0]

    metrics = evaluate_front(f1, ref)
    assert set(metrics) == {"hypervolume", "igd", "igd_plus", "epsilon"}
    assert metrics["hypervolume"] > 0
    # The union front itself scores perfect IGD/epsilon.
    perfect = evaluate_front(ref.points, ref)
    assert perfect["igd"] == 0.0
    assert perfect["epsilon"] == 0.0
    assert perfect["hypervolume"] >= metrics["hypervolume"]
