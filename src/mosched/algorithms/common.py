"""Pareto primitives shared by all algorithms (minimization throughout)."""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def dominates(a: FloatArray, b: FloatArray) -> bool:
    """True if `a` Pareto-dominates `b`."""
    return bool((a <= b).all() and (a < b).any())


def _domination_matrix(objectives: FloatArray) -> NDArray[np.bool_]:
    """Pairwise matrix D[i, j] = solution i dominates solution j."""
    le = (objectives[:, None, :] <= objectives[None, :, :]).all(axis=2)
    lt = (objectives[:, None, :] < objectives[None, :, :]).any(axis=2)
    return np.asarray(le & lt, dtype=np.bool_)


def fast_nondominated_sort(objectives: FloatArray) -> NDArray[np.int64]:
    """Return the front rank of each solution (0 = non-dominated), Deb et al. 2002."""
    dom = _domination_matrix(objectives)
    n_dominators = dom.sum(axis=0).astype(np.int64)
    ranks = np.zeros(len(objectives), dtype=np.int64)
    rank = 0
    current = np.flatnonzero(n_dominators == 0)
    while current.size:
        ranks[current] = rank
        n_dominators[current] = -1  # processed
        n_dominators -= dom[current].sum(axis=0)
        current = np.flatnonzero(n_dominators == 0)
        rank += 1
    return ranks


def crowding_distance(objectives: FloatArray) -> FloatArray:
    """Crowding distance within one front; boundary solutions get infinity."""
    n, m = objectives.shape
    distance = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        order = np.argsort(objectives[:, k], kind="stable")
        values = objectives[order, k]
        distance[order[0]] = distance[order[-1]] = np.inf
        span = values[-1] - values[0]
        if span > 0:
            distance[order[1:-1]] += (values[2:] - values[:-2]) / span
    return distance


def nondominated_mask(objectives: FloatArray, chunk: int = 512) -> NDArray[np.bool_]:
    """Mask of solutions not dominated by any other (chunked for large unions)."""
    n = len(objectives)
    mask = np.ones(n, dtype=np.bool_)
    for start in range(0, n, chunk):
        block = objectives[start : start + chunk]
        le = (objectives[:, None, :] <= block[None, :, :]).all(axis=2)
        lt = (objectives[:, None, :] < block[None, :, :]).any(axis=2)
        mask[start : start + chunk] = ~(le & lt).any(axis=0)
    return mask


def nondominated_front(objectives: FloatArray) -> FloatArray:
    """Unique non-dominated points, sorted lexicographically."""
    front = np.unique(objectives[nondominated_mask(objectives)], axis=0)
    return front
