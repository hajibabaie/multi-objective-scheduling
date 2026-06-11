"""Per-instance reference fronts and normalized indicator evaluation.

When the true Pareto front is unknown, the reference front is the
non-dominated subset of the union of all approximation sets from all
algorithms and runs on that instance. Objectives are normalized to [0, 1]
with the reference front's ideal/nadir, and the hypervolume reference point
is 1.1 per objective (Ishibuchi et al., Evolutionary Computation 26(3),
2018). The same normalization applies to every algorithm on the instance.
"""

from dataclasses import dataclass

import numpy as np

from mosched.algorithms.common import FloatArray, nondominated_front
from mosched.indicators.quality import epsilon_additive, hypervolume, igd, igd_plus

HV_REF = 1.1


@dataclass(frozen=True)
class ReferenceFront:
    points: FloatArray  # non-dominated union, original scale
    ideal: FloatArray
    nadir: FloatArray

    def normalize(self, objectives: FloatArray) -> FloatArray:
        span = np.maximum(self.nadir - self.ideal, 1e-12)
        return np.asarray((objectives - self.ideal) / span, dtype=np.float64)


def build_reference(fronts: list[FloatArray]) -> ReferenceFront:
    union = nondominated_front(np.vstack(fronts))
    return ReferenceFront(points=union, ideal=union.min(axis=0), nadir=union.max(axis=0))


def evaluate_front(front: FloatArray, reference: ReferenceFront) -> dict[str, float]:
    """All indicators of one approximation front, in normalized objective space."""
    approx = reference.normalize(front)
    ref_points = reference.normalize(reference.points)
    m = front.shape[1]
    return {
        "hypervolume": hypervolume(approx, np.full(m, HV_REF)),
        "igd": igd(approx, ref_points),
        "igd_plus": igd_plus(approx, ref_points),
        "epsilon": epsilon_additive(approx, ref_points),
    }
