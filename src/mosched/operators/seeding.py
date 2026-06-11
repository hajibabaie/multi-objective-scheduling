"""NEH constructive heuristic (Nawaz, Enscore & Ham 1983) for PFSP seeding.

Uses Taillard's (1990) acceleration: head, tail, and insertion-completion
matrices make trying all insertion positions of one job O(L*m), so the whole
heuristic is O(n^2 m). Operates on baseline processing times (speed 1.0);
ties are broken by the earliest insertion position.
"""

import numpy as np

from mosched.data.schemas import IntArray
from mosched.jit import njit


@njit
def _best_insertion(proc: IntArray, seq: IntArray, length: int, job: np.int64) -> int:
    m = proc.shape[1]
    e = np.zeros((length, m), dtype=np.int64)  # head completions
    q = np.zeros((length + 1, m), dtype=np.int64)  # tails; row `length` stays 0
    f = np.zeros((length + 1, m), dtype=np.int64)  # completion of inserted job

    for i in range(length):
        for k in range(m):
            left = e[i - 1, k] if i > 0 else 0
            up = e[i, k - 1] if k > 0 else 0
            e[i, k] = max(left, up) + proc[seq[i], k]
    for i in range(length - 1, -1, -1):
        for k in range(m - 1, -1, -1):
            right = q[i + 1, k]
            down = q[i, k + 1] if k < m - 1 else 0
            q[i, k] = max(right, down) + proc[seq[i], k]

    best_pos, best_val = 0, np.int64(2**62)
    for i in range(length + 1):
        cmax = np.int64(0)
        for k in range(m):
            left = e[i - 1, k] if i > 0 else 0
            up = f[i, k - 1] if k > 0 else 0
            f[i, k] = max(left, up) + proc[job, k]
            cmax = max(cmax, f[i, k] + q[i, k])
        if cmax < best_val:
            best_pos, best_val = i, cmax
    return best_pos


@njit
def _neh(proc: IntArray, order: IntArray) -> IntArray:
    n = proc.shape[0]
    seq = np.empty(n, dtype=np.int64)
    seq[0] = order[0]
    for length in range(1, n):
        job = order[length]
        pos = _best_insertion(proc, seq, length, job)
        for i in range(length, pos, -1):
            seq[i] = seq[i - 1]
        seq[pos] = job
    return seq


def neh(proc_times: IntArray) -> IntArray:
    """Return the NEH permutation for a processing-time matrix (n_jobs, n_machines)."""
    totals = proc_times.sum(axis=1)
    order = np.argsort(-totals, kind="stable").astype(np.int64)
    return _neh(proc_times, order)
