"""Seeded regeneration of benchmark data from published formulas.

Everything here is bit-exact reproducible:

- `TaillardLCG` is the portable minimal-standard generator of Taillard (1993).
- `taillard_proc_times` regenerates the original PFSP processing times.
- `sdst_matrices` regenerates the sequence-dependent setup times of Ruiz,
  Maroto & Alcaraz (2005); level L draws setups from U(1, U_L). The seed
  restarts from the instance's time seed (verified against the original
  generator source and its published output files).
- `due_dates` follows Vallada, Ruiz & Minella (2008): d_j ~ U[B(1-T-R/2),
  B(1-T+R/2)] with B a makespan lower bound.
- `release_dates` is this project's documented extension (no canonical
  benchmark exists): r_j ~ U[0, alpha * total processing time of job j].
"""

import numpy as np

from mosched.data.schemas import IntArray
from mosched.data.taillard_seeds import instance_spec

SDST_LEVELS = {10: 9, 50: 49, 100: 99, 125: 124}


class TaillardLCG:
    """Taillard's portable LCG; `unif` matches his published C implementation."""

    M, A, B, C = 2147483647, 16807, 127773, 2836

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def unif(self, low: int, high: int) -> int:
        k = self.seed // self.B
        self.seed = self.A * (self.seed % self.B) - k * self.C
        if self.seed < 0:
            self.seed += self.M
        return low + int(self.seed / self.M * (high - low + 1))


def taillard_proc_times(name: str) -> IntArray:
    """Regenerate the processing-time matrix (n_jobs, n_machines) of a Taillard instance."""
    n_jobs, n_machines, seed = instance_spec(name)
    rng = TaillardLCG(seed)
    times = np.empty((n_machines, n_jobs), dtype=np.int64)
    for machine in range(n_machines):
        for job in range(n_jobs):
            times[machine, job] = rng.unif(1, 99)
    return times.T.copy()


def sdst_matrices(name: str, level: int) -> IntArray:
    """Regenerate the SDST setup matrices (n_machines, n_jobs, n_jobs) for a level."""
    high = SDST_LEVELS[level]
    n_jobs, n_machines, seed = instance_spec(name)
    rng = TaillardLCG(seed)
    setup = np.zeros((n_machines, n_jobs, n_jobs), dtype=np.int64)
    for machine in range(n_machines):
        for i in range(n_jobs):
            for j in range(n_jobs):
                if i != j:
                    setup[machine, i, j] = rng.unif(1, high)
    return setup


def jsp_lower_bound(proc_times: IntArray, machine_order: IntArray) -> int:
    """Classic JSP makespan lower bound: max of job loads and machine loads."""
    job_bound = int(proc_times.sum(axis=1).max())
    n_machines = proc_times.shape[1]
    machine_loads = np.zeros(n_machines, dtype=np.int64)
    np.add.at(machine_loads, machine_order.ravel(), proc_times.ravel())
    return max(job_bound, int(machine_loads.max()))


def pfsp_lower_bound(proc_times: IntArray) -> int:
    """Machine-based makespan lower bound (Taillard 1993)."""
    n_jobs, n_machines = proc_times.shape
    machine_load = proc_times.sum(axis=0)
    heads = np.array([proc_times[:, :i].sum(axis=1).min() if i else 0 for i in range(n_machines)])
    tails = np.array([proc_times[:, i + 1 :].sum(axis=1).min() for i in range(n_machines)])
    machine_bound = int((heads + machine_load + tails).max())
    job_bound = int(proc_times.sum(axis=1).max())
    return max(machine_bound, job_bound)


def due_dates(bound: int, tf: float, rdd: float, n_jobs: int, rng: np.random.Generator) -> IntArray:
    """Vallada-Ruiz-Minella due dates: d_j ~ U[B(1-T-R/2), B(1-T+R/2)]."""
    low = max(0, round(bound * (1 - tf - rdd / 2)))
    high = round(bound * (1 - tf + rdd / 2))
    return rng.integers(low, high + 1, size=n_jobs, dtype=np.int64)


def release_dates(proc_times: IntArray, alpha: float, rng: np.random.Generator) -> IntArray:
    """Release dates r_j ~ U[0, alpha * sum_k p_jk] (documented project extension)."""
    highs = (alpha * proc_times.sum(axis=1)).astype(np.int64)
    releases: IntArray = rng.integers(0, highs + 1, dtype=np.int64)
    return releases
