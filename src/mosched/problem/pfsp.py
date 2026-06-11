"""Permutation flow shop: schedule decoder and objective evaluation.

Completion-time recursion with optional release dates, anticipatory
sequence-dependent setups, and speed scaling:

    start(j, k) = max(C(prev_j, k) + setup[k, prev_j, j], C(j, k-1), release_j)
    C(j, k)     = start(j, k) + ceil(p[j, k] / v)

Setups may run before the job arrives (anticipatory), the standard SDST-PFSP
convention. Machine idle time (for energy) is the gap total between a
machine's first start and last completion, minus processing.
"""

import numpy as np
from numpy.typing import NDArray

from mosched.data.schemas import Instance, IntArray
from mosched.jit import njit
from mosched.operators.seeding import neh
from mosched.problem.encoding import Solution
from mosched.problem.energy import EnergyModel


@njit
def _decode(
    perm: IntArray,
    levels: IntArray,
    proc: IntArray,
    setup: IntArray,
    release: IntArray,
    due: IntArray,
    speed_num: IntArray,
    speed_den: IntArray,
    proc_rates: NDArray[np.float64],
    idle_rate: float,
    has_setup: bool,
) -> tuple[np.int64, np.int64, np.float64]:
    n, m = proc.shape
    machine_end = np.zeros(m, dtype=np.int64)
    first_start = np.full(m, -1, dtype=np.int64)
    busy = np.zeros(m, dtype=np.int64)
    proc_energy = 0.0
    tardiness = np.int64(0)
    prev_job = -1

    for pos in range(n):
        job = perm[pos]
        job_ready = release[job]
        for k in range(m):
            level = levels[job, k]
            t = (proc[job, k] * speed_den[level] + speed_num[level] - 1) // speed_num[level]
            machine_free = machine_end[k]
            if has_setup and prev_job >= 0:
                machine_free += setup[k, prev_job, job]
            start = max(machine_free, job_ready)
            end = start + t
            machine_end[k] = end
            job_ready = end
            if first_start[k] < 0:
                first_start[k] = start
            busy[k] += t
            proc_energy += proc_rates[level] * t
        tardiness += max(np.int64(0), job_ready - due[job])
        prev_job = job

    idle = np.int64(0)
    for k in range(m):
        idle += machine_end[k] - first_start[k] - busy[k]
    cmax = machine_end[m - 1]
    tec = proc_energy + idle_rate * idle
    return cmax, tardiness, tec


class PfspProblem:
    """Evaluates (permutation, speed levels) solutions of a PFSP instance."""

    encoding = "permutation"

    def __init__(self, instance: Instance, energy: EnergyModel) -> None:
        self.name = instance.name
        self.n_jobs = instance.n_jobs
        self.n_machines = instance.n_machines
        self.n_speed_levels = energy.n_levels
        self.baseline_level = energy.baseline_level
        self.proc_times = instance.proc_times
        self._has_setup = instance.setup is not None
        self._setup = (
            instance.setup if instance.setup is not None else np.zeros((1, 1, 1), dtype=np.int64)
        )
        self._release = (
            instance.release
            if instance.release is not None
            else np.zeros(instance.n_jobs, dtype=np.int64)
        )
        # Without due dates the tardiness term is identically zero.
        self._due = (
            instance.due
            if instance.due is not None
            else np.full(instance.n_jobs, np.iinfo(np.int64).max // 2, dtype=np.int64)
        )
        self._speed_num, self._speed_den = energy.speed_fractions()
        self._proc_rates = energy.processing_rates()
        self._idle_rate = energy.idle_rate

    def random_solution(self, rng: np.random.Generator) -> Solution:
        return Solution(
            rng.permutation(self.n_jobs).astype(np.int64),
            rng.integers(0, self.n_speed_levels, (self.n_jobs, self.n_machines), dtype=np.int64),
        )

    def heuristic_solution(self) -> Solution:
        """NEH permutation at baseline speed."""
        levels = np.full((self.n_jobs, self.n_machines), self.baseline_level, dtype=np.int64)
        return Solution(neh(self.proc_times), levels)

    def evaluate(self, permutation: IntArray, levels: IntArray) -> NDArray[np.float64]:
        cmax, tardiness, tec = _decode(
            permutation,
            levels,
            self.proc_times,
            self._setup,
            self._release,
            self._due,
            self._speed_num,
            self._speed_den,
            self._proc_rates,
            self._idle_rate,
            self._has_setup,
        )
        return np.array([cmax, tardiness, tec], dtype=np.float64)
