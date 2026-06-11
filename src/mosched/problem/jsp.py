"""Job shop: operation-sequence decoder and objective evaluation.

Encoding: permutation with repetition (Bierwirth, OR Spektrum 17, 1995) —
job j appears m times; its k-th occurrence is j's k-th operation. Decoding
builds an ACTIVE schedule: each operation is placed into the earliest
feasible idle window of its machine (gap filling), respecting job precedence
and release dates. With every speed pinned to 1.0 this reduces to the
classic JSP, whose proven optima validate the decoder.
"""

import numpy as np
from numpy.typing import NDArray

from mosched.data.schemas import Instance, IntArray
from mosched.jit import njit
from mosched.problem.encoding import Solution
from mosched.problem.energy import EnergyModel


@njit
def _decode(
    sequence: IntArray,
    levels: IntArray,
    proc: IntArray,
    machine_order: IntArray,
    release: IntArray,
    due: IntArray,
    speed_num: IntArray,
    speed_den: IntArray,
    proc_rates: NDArray[np.float64],
    idle_rate: float,
    starts_out: IntArray,  # (n_jobs, n_machines) operation start times, filled
) -> tuple[np.int64, np.int64, np.float64]:
    n, m = proc.shape
    job_free = release.copy()
    op_index = np.zeros(n, dtype=np.int64)
    # Per-machine interval lists, kept sorted by start time.
    counts = np.zeros(m, dtype=np.int64)
    starts = np.empty((m, n), dtype=np.int64)
    ends = np.empty((m, n), dtype=np.int64)
    proc_energy = 0.0

    for pos in range(n * m):
        job = sequence[pos]
        k = op_index[job]
        op_index[job] += 1
        machine = machine_order[job, k]
        level = levels[job, k]
        t = (proc[job, k] * speed_den[level] + speed_num[level] - 1) // speed_num[level]
        ready = job_free[job]

        # Earliest feasible window on the machine (active schedule generation).
        c = counts[machine]
        slot = c
        start = np.int64(-1)
        previous_end = np.int64(0)
        for i in range(c):
            gap_start = max(previous_end, ready)
            if gap_start + t <= starts[machine, i]:
                slot = i
                start = gap_start
                break
            previous_end = ends[machine, i]
        if start < 0:
            start = max(previous_end, ready)
        for i in range(c, slot, -1):
            starts[machine, i] = starts[machine, i - 1]
            ends[machine, i] = ends[machine, i - 1]
        starts[machine, slot] = start
        ends[machine, slot] = start + t
        counts[machine] = c + 1

        job_free[job] = start + t
        starts_out[job, k] = start
        proc_energy += proc_rates[level] * t

    cmax = np.int64(0)
    idle = np.int64(0)
    for machine in range(m):
        c = counts[machine]
        if c == 0:
            continue
        first = starts[machine, 0]
        last = ends[machine, c - 1]
        busy = np.int64(0)
        for i in range(c):
            busy += ends[machine, i] - starts[machine, i]
        idle += last - first - busy
        cmax = max(cmax, last)

    tardiness = np.int64(0)
    for job in range(n):
        tardiness += max(np.int64(0), job_free[job] - due[job])

    tec = proc_energy + idle_rate * idle
    return cmax, tardiness, tec


class JspProblem:
    """Evaluates (operation sequence, speed levels) solutions of a JSP instance."""

    encoding = "repetition"

    def __init__(self, instance: Instance, energy: EnergyModel) -> None:
        assert instance.machine_order is not None
        self.name = instance.name
        self.n_jobs = instance.n_jobs
        self.n_machines = instance.n_machines
        self.n_speed_levels = energy.n_levels
        self.baseline_level = energy.baseline_level
        self.proc_times = instance.proc_times
        self.machine_order = instance.machine_order
        self._release = (
            instance.release
            if instance.release is not None
            else np.zeros(instance.n_jobs, dtype=np.int64)
        )
        self._due = (
            instance.due
            if instance.due is not None
            else np.full(instance.n_jobs, np.iinfo(np.int64).max // 2, dtype=np.int64)
        )
        self._speed_num, self._speed_den = energy.speed_fractions()
        self._proc_rates = energy.processing_rates()
        self._idle_rate = energy.idle_rate
        self._starts_scratch = np.empty((self.n_jobs, self.n_machines), dtype=np.int64)

    def random_solution(self, rng: np.random.Generator) -> Solution:
        sequence = np.repeat(np.arange(self.n_jobs, dtype=np.int64), self.n_machines)
        rng.shuffle(sequence)
        return Solution(
            sequence,
            rng.integers(0, self.n_speed_levels, (self.n_jobs, self.n_machines), dtype=np.int64),
        )

    def heuristic_solution(self) -> Solution | None:
        return None

    def evaluate(self, permutation: IntArray, levels: IntArray) -> NDArray[np.float64]:
        cmax, tardiness, tec = self._run(permutation, levels, self._starts_scratch)
        return np.array([cmax, tardiness, tec], dtype=np.float64)

    def evaluate_with_schedule(
        self, permutation: IntArray, levels: IntArray
    ) -> tuple[NDArray[np.float64], IntArray]:
        """Objectives plus per-operation start times (for critical-path moves)."""
        starts = np.empty((self.n_jobs, self.n_machines), dtype=np.int64)
        cmax, tardiness, tec = self._run(permutation, levels, starts)
        return np.array([cmax, tardiness, tec], dtype=np.float64), starts

    def _run(
        self, permutation: IntArray, levels: IntArray, starts: IntArray
    ) -> tuple[np.int64, np.int64, np.float64]:
        return _decode(
            permutation,
            levels,
            self.proc_times,
            self.machine_order,
            self._release,
            self._due,
            self._speed_num,
            self._speed_den,
            self._proc_rates,
            self._idle_rate,
            starts,
        )
