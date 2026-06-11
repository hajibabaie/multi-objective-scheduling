"""Permutation crossovers from the scheduling literature, plus the speed-level crossover.

Each crossover returns one child; call with swapped parents for the sibling.

- OX  (order crossover), Davis 1985.
- PMX (partially mapped crossover), Goldberg & Lingle 1985.
- SJOX/SBOX (similar job/block order crossover), Ruiz & Maroto 2006 — copy
  jobs (blocks) that occupy identical positions in both parents, take parent 1
  up to a random cut point, fill the rest in parent 2's relative order.
"""

import numpy as np

from mosched.data.schemas import IntArray


def ox(p1: IntArray, p2: IntArray, rng: np.random.Generator) -> IntArray:
    n = len(p1)
    c1, c2 = sorted(rng.choice(n + 1, size=2, replace=False))
    child = np.full(n, -1, dtype=np.int64)
    child[c1:c2] = p1[c1:c2]
    used = np.zeros(n, dtype=np.bool_)
    used[p1[c1:c2]] = True
    fill = [job for job in np.roll(p2, -c2) if not used[job]]
    positions = [i for i in list(range(c2, n)) + list(range(c1)) if child[i] < 0]
    child[positions] = fill
    return child


def pmx(p1: IntArray, p2: IntArray, rng: np.random.Generator) -> IntArray:
    n = len(p1)
    c1, c2 = sorted(rng.choice(n + 1, size=2, replace=False))
    child = p2.copy()
    child[c1:c2] = p1[c1:c2]
    # Resolve duplicates outside the segment through the p1 -> p2 mapping.
    pos_in_p1 = np.empty(n, dtype=np.int64)
    pos_in_p1[p1] = np.arange(n)
    in_segment = np.zeros(n, dtype=np.bool_)
    in_segment[p1[c1:c2]] = True
    for i in list(range(c1)) + list(range(c2, n)):
        job = child[i]
        while in_segment[job]:
            job = p2[pos_in_p1[job]]
        child[i] = job
    return child


def _similar_fill(
    p1: IntArray, p2: IntArray, fixed: np.ndarray, rng: np.random.Generator
) -> IntArray:
    n = len(p1)
    child = np.full(n, -1, dtype=np.int64)
    child[fixed] = p1[fixed]
    cut = int(rng.integers(1, n))
    for i in range(cut):
        if child[i] < 0:
            child[i] = p1[i]
    used = np.zeros(n, dtype=np.bool_)
    used[child[child >= 0]] = True
    fill = iter([job for job in p2 if not used[job]])
    for i in range(n):
        if child[i] < 0:
            child[i] = next(fill)
    return child


def sjox(p1: IntArray, p2: IntArray, rng: np.random.Generator) -> IntArray:
    return _similar_fill(p1, p2, p1 == p2, rng)


def sbox(p1: IntArray, p2: IntArray, rng: np.random.Generator) -> IntArray:
    same = p1 == p2
    # Keep only runs of two or more identical positions (similar blocks).
    prev = np.roll(same, 1)
    prev[0] = False
    nxt = np.roll(same, -1)
    nxt[-1] = False
    return _similar_fill(p1, p2, same & (prev | nxt), rng)


def jox(p1: IntArray, p2: IntArray, rng: np.random.Generator) -> IntArray:
    """Job-based order crossover for permutation-with-repetition sequences.

    A random job subset keeps all its operations at parent 1's positions; the
    remaining positions take parent 2's other operations in order. Always
    yields a valid repetition sequence.
    """
    jobs = np.unique(p1)
    keep = jobs[rng.random(len(jobs)) < 0.5]
    keep_mask = np.isin(p1, keep)
    child = p1.copy()
    child[~keep_mask] = p2[~np.isin(p2, keep)]
    return child


def _occurrence_indices(seq: IntArray) -> IntArray:
    counts = np.zeros(int(seq.max()) + 1, dtype=np.int64)
    occ = np.empty(len(seq), dtype=np.int64)
    for i, job in enumerate(seq):
        occ[i] = counts[job]
        counts[job] += 1
    return occ


def ppx(p1: IntArray, p2: IntArray, rng: np.random.Generator) -> IntArray:
    """Precedence-preservative crossover (Bierwirth et al. 1996).

    Scan a random parent-choice vector; take the chosen parent's first
    not-yet-consumed operation. An occurrence is consumed once that many
    operations of its job have been placed, so both parents' relative
    operation orders are preserved. Amortized O(n).
    """
    n = len(p1)
    take_first = rng.random(n) < 0.5
    occ1, occ2 = _occurrence_indices(p1), _occurrence_indices(p2)
    placed = np.zeros(int(p1.max()) + 1, dtype=np.int64)
    child = np.empty(n, dtype=np.int64)
    ptr1 = ptr2 = 0
    for pos in range(n):
        if take_first[pos]:
            while placed[p1[ptr1]] > occ1[ptr1]:
                ptr1 += 1
            job = p1[ptr1]
        else:
            while placed[p2[ptr2]] > occ2[ptr2]:
                ptr2 += 1
            job = p2[ptr2]
        child[pos] = job
        placed[job] += 1
    return child


def cross_levels(l1: IntArray, l2: IntArray, rng: np.random.Generator) -> IntArray:
    """Position-aligned uniform crossover on the speed-level matrix."""
    mask = rng.random(l1.shape) < 0.5
    return np.where(mask, l1, l2).astype(np.int64)


PERMUTATION_CROSSOVERS = {"ox": ox, "pmx": pmx, "sjox": sjox, "sbox": sbox}
REPETITION_CROSSOVERS = {"jox": jox, "ppx": ppx}
