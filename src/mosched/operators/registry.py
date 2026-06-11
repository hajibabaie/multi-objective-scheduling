"""Encoding-aware operator sets for the algorithms."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from mosched.data.schemas import IntArray
from mosched.operators.crossover import PERMUTATION_CROSSOVERS, REPETITION_CROSSOVERS
from mosched.operators.mutation import PERMUTATION_MUTATIONS, insertion, inversion, swap
from mosched.operators.neighborhood import critical_block_mutation
from mosched.problem.base import Problem

if TYPE_CHECKING:
    pass

Crossover = Callable[[IntArray, IntArray, np.random.Generator], IntArray]
Mutation = Callable[[IntArray, np.random.Generator], IntArray]


def variation_operators(problem: Problem) -> tuple[list[Crossover], list[Mutation]]:
    """Crossovers and mutations matching the problem's encoding."""
    if problem.encoding == "permutation":
        return list(PERMUTATION_CROSSOVERS.values()), list(PERMUTATION_MUTATIONS.values())
    # Repetition sequences: swap/insertion/inversion keep the multiset valid;
    # the critical-block move needs the problem to decode schedules.
    from mosched.problem.jsp import JspProblem

    assert isinstance(problem, JspProblem)
    mutations: list[Mutation] = [swap, insertion, inversion, critical_block_mutation(problem)]
    return list(REPETITION_CROSSOVERS.values()), mutations
