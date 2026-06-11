"""Solution encoding shared by all algorithms.

A solution is a job sequence plus a speed-level matrix. `levels[j, k]` is the
index into the energy model's speed set for job `j`'s operation at stage `k`
— indexed by job, not by sequence position, so reordering the permutation
never detaches speeds from their operations.
"""

from dataclasses import dataclass

from mosched.data.schemas import IntArray


@dataclass
class Solution:
    permutation: IntArray  # (n_jobs,) job ids
    levels: IntArray  # (n_jobs, n_machines) speed-level indices

    def clone(self) -> "Solution":
        return Solution(self.permutation.copy(), self.levels.copy())
