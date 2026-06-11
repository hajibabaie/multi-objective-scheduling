"""Neighbourhood operators: scalarized insertion local search and the
critical-block move of Nowicki & Smutnicki (N5) for the job shop."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from mosched.data.schemas import IntArray
from mosched.operators.mutation import insertion, swap
from mosched.problem.base import Problem
from mosched.problem.encoding import Solution

if TYPE_CHECKING:
    from mosched.problem.jsp import JspProblem

Scalarizer = Callable[[NDArray[np.float64]], float]


def _critical_chain(
    problem: "JspProblem", starts: IntArray, machine_ops: list[IntArray]
) -> list[int]:
    """Walk the critical path backwards; returns flat operation indices head-first.

    Flat index = job * n_machines + op_index. `machine_ops[m]` lists the flat
    indices processed on machine m, so each predecessor search scans only one
    machine's operations.
    """
    m = problem.n_machines
    starts_flat = starts.ravel()
    ends_flat = starts_flat + problem.proc_times.ravel()
    flat_machines = problem.machine_order.ravel()
    chain = [int(ends_flat.argmax())]
    while True:
        idx = chain[-1]
        start = starts_flat[idx]
        if start == 0:
            break
        # Prefer the machine predecessor (it forms blocks), else the job one.
        candidates = machine_ops[flat_machines[idx]]
        hits = candidates[ends_flat[candidates] == start]
        if hits.size:
            chain.append(int(hits[0]))
        elif idx % m > 0 and ends_flat[idx - 1] == start:
            chain.append(idx - 1)
        else:
            break
    chain.reverse()
    return chain


def critical_block_mutation(
    problem: "JspProblem",
) -> Callable[[IntArray, np.random.Generator], IntArray]:
    """N5-style move: swap two adjacent critical operations on one machine.

    The schedule is decoded at baseline speed; a random critical block of
    length >= 2 is chosen and the order of two boundary operations is swapped
    in the operation sequence. Falls back to a plain swap when the critical
    path has no machine blocks.
    """
    baseline = np.full((problem.n_jobs, problem.n_machines), problem.baseline_level, dtype=np.int64)
    flat_machines = problem.machine_order.ravel()
    machine_ops = [
        np.flatnonzero(flat_machines == m).astype(np.int64) for m in range(problem.n_machines)
    ]
    n_machines = problem.n_machines

    def mutate(sequence: IntArray, rng: np.random.Generator) -> IntArray:
        _, starts = problem.evaluate_with_schedule(sequence, baseline)
        chain = _critical_chain(problem, starts, machine_ops)
        pairs = [
            (chain[i], chain[i + 1])
            for i in range(len(chain) - 1)
            if flat_machines[chain[i]] == flat_machines[chain[i + 1]]
        ]
        if not pairs:
            return swap(sequence, rng)
        first, second = pairs[rng.integers(0, len(pairs))]
        j1, k1 = divmod(first, n_machines)
        j2, k2 = divmod(second, n_machines)
        child = sequence.copy()
        pos1 = pos2 = -1
        seen1 = seen2 = 0
        for pos, job in enumerate(child):
            if job == j1:
                if seen1 == k1:
                    pos1 = pos
                seen1 += 1
            elif job == j2:
                if seen2 == k2:
                    pos2 = pos
                seen2 += 1
        child[pos1], child[pos2] = child[pos2], child[pos1]
        return child

    return mutate


def insertion_local_search(
    problem: Problem,
    solution: Solution,
    objectives: NDArray[np.float64],
    scalar: Scalarizer,
    rng: np.random.Generator,
    max_evals: int,
) -> tuple[Solution, NDArray[np.float64], int]:
    """Random insertion moves, accepting any improvement under `scalar`.

    Returns the (possibly improved) solution, its objectives, and the number
    of evaluations consumed, so callers can charge them against the budget.
    """
    best = scalar(objectives)
    evals = 0
    while evals < max_evals:
        candidate = insertion(solution.permutation, rng)
        cand_objs = problem.evaluate(candidate, solution.levels)
        evals += 1
        value = scalar(cand_objs)
        if value < best:
            solution = Solution(candidate, solution.levels)
            objectives, best = cand_objs, value
    return solution, objectives, evals
