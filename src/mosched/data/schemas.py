"""Canonical in-memory representation of scheduling instances."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class Instance:
    """A scheduling instance, normalized regardless of source file format.

    `proc_times[j, k]` is the processing time of job `j` at its `k`-th
    processing stage. For the PFSP the stage index equals the machine index.
    For the JSP, `machine_order[j, k]` gives the machine of job `j`'s `k`-th
    operation (0-based).

    `setup[m, i, j]` is the setup time on machine `m` when job `j` directly
    follows job `i`. Optional blocks are `None` when the instance has none.
    """

    name: str
    problem: str  # "pfsp" | "jsp"
    n_jobs: int
    n_machines: int
    proc_times: IntArray  # (n_jobs, n_machines)
    machine_order: IntArray | None = None  # (n_jobs, n_machines), JSP only
    release: IntArray | None = None  # (n_jobs,)
    due: IntArray | None = None  # (n_jobs,)
    weights: IntArray | None = None  # (n_jobs,)
    setup: IntArray | None = None  # (n_machines, n_jobs, n_jobs)
