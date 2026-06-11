"""Problem protocol: what every algorithm needs from a scheduling problem."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from mosched.data.schemas import IntArray
from mosched.problem.encoding import Solution

N_OBJECTIVES = 3  # (makespan, total tardiness, total energy consumption)


class Problem(Protocol):
    name: str
    n_jobs: int
    n_machines: int
    n_speed_levels: int
    baseline_level: int  # speed-level index where times equal the published p_ij
    proc_times: IntArray  # (n_jobs, n_machines) baseline processing times
    encoding: str  # "permutation" (PFSP) | "repetition" (JSP operation sequence)

    def evaluate(self, permutation: IntArray, levels: IntArray) -> NDArray[np.float64]:
        """Return the objective vector (Cmax, TT, TEC) of a solution."""
        ...

    def random_solution(self, rng: np.random.Generator) -> Solution: ...

    def heuristic_solution(self) -> Solution | None:
        """A constructive seed (NEH for the PFSP); None when none exists."""
        ...
