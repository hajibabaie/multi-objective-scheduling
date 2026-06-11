"""Permutation and speed-level mutations. All return new arrays."""

import numpy as np

from mosched.data.schemas import IntArray


def swap(perm: IntArray, rng: np.random.Generator) -> IntArray:
    i, j = rng.choice(len(perm), size=2, replace=False)
    child = perm.copy()
    child[i], child[j] = child[j], child[i]
    return child


def insertion(perm: IntArray, rng: np.random.Generator) -> IntArray:
    i, j = rng.choice(len(perm), size=2, replace=False)
    child = perm.copy()
    job = child[i]
    child = np.delete(child, i)
    return np.insert(child, j if j < i else j - 1, job)


def inversion(perm: IntArray, rng: np.random.Generator) -> IntArray:
    i, j = sorted(rng.choice(len(perm) + 1, size=2, replace=False))
    child = perm.copy()
    child[i:j] = child[i:j][::-1]
    return child


def mutate_levels(
    levels: IntArray, prob: float, n_levels: int, rng: np.random.Generator
) -> IntArray:
    """Per-gene +-1 random walk on speed levels, clipped to the valid range."""
    child = levels.copy()
    mask = rng.random(levels.shape) < prob
    steps = rng.choice(np.array([-1, 1], dtype=np.int64), size=levels.shape)
    child[mask] = np.clip(child[mask] + steps[mask], 0, n_levels - 1)
    return child


PERMUTATION_MUTATIONS = {"swap": swap, "insertion": insertion, "inversion": inversion}
