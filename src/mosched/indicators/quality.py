"""Quality indicators, implemented from scratch (pymoo cross-validates in tests).

Orientation: hypervolume is maximized; IGD, IGD+, and additive epsilon are
minimized. All functions assume minimization of every objective.

- Hypervolume: exact dimension-sweep for m=2, slicing over the third
  objective for m=3.
- IGD: mean Euclidean distance from each reference point to its nearest
  approximation point.
- IGD+ (Ishibuchi et al., EMO 2015): one-sided dominance distance
  d+(z, a) = ||max(a - z, 0)||, weakly Pareto-compliant.
- Additive epsilon (Zitzler et al., IEEE TEC 7(2), 2003):
  max_z min_a max_k (a_k - z_k).
"""

import numpy as np

from mosched.algorithms.common import FloatArray, nondominated_front


def _hv2d(points: FloatArray, ref: FloatArray) -> float:
    """Exact 2-D hypervolume of a non-dominated set (sweep over f0)."""
    order = np.argsort(points[:, 0], kind="stable")
    volume, prev_f1 = 0.0, ref[1]
    for f0, f1 in points[order]:
        if f1 < prev_f1:
            volume += (ref[0] - f0) * (prev_f1 - f1)
            prev_f1 = f1
    return volume


def hypervolume(front: FloatArray, ref: FloatArray) -> float:
    """Exact hypervolume dominated by `front` and bounded by `ref` (m = 2 or 3)."""
    points = front[(front < ref).all(axis=1)]
    if len(points) == 0:
        return 0.0
    if front.shape[1] == 2:
        return _hv2d(nondominated_front(points), ref)
    if front.shape[1] != 3:
        raise ValueError("hypervolume supports 2 or 3 objectives")

    points = nondominated_front(points)  # sorted lexicographically; sort by z below
    order = np.argsort(points[:, 2], kind="stable")
    points = points[order]
    z_values = np.append(points[:, 2], ref[2])
    volume = 0.0
    for i in range(len(points)):
        depth = z_values[i + 1] - z_values[i]
        if depth > 0:
            slab = nondominated_front(points[: i + 1, :2])
            volume += _hv2d(slab, ref[:2]) * depth
    return volume


def igd(front: FloatArray, reference: FloatArray) -> float:
    distances = np.linalg.norm(reference[:, None, :] - front[None, :, :], axis=2)
    return float(distances.min(axis=1).mean())


def igd_plus(front: FloatArray, reference: FloatArray) -> float:
    diffs = np.maximum(front[None, :, :] - reference[:, None, :], 0.0)
    distances = np.linalg.norm(diffs, axis=2)
    return float(distances.min(axis=1).mean())


def epsilon_additive(front: FloatArray, reference: FloatArray) -> float:
    diffs = front[None, :, :] - reference[:, None, :]
    return float(diffs.max(axis=2).min(axis=1).max())
