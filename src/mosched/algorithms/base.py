"""Common run interface and population initialization."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from mosched.algorithms.common import FloatArray, nondominated_mask
from mosched.problem.base import Problem
from mosched.problem.encoding import Solution

# Called after each generation with (generation, evaluations_used, front_objectives).
GenerationCallback = Callable[[int, int, FloatArray], None]


@dataclass
class RunResult:
    """Final non-dominated set of one run."""

    solutions: list[Solution]
    objectives: FloatArray  # (len(solutions), 3)
    evaluations: int
    generations: int


class Algorithm(Protocol):
    name: str

    def run(
        self,
        problem: Problem,
        rng: np.random.Generator,
        max_evals: int,
        on_generation: GenerationCallback | None = None,
    ) -> RunResult: ...


def initial_population(problem: Problem, size: int, rng: np.random.Generator) -> list[Solution]:
    """Random solutions; the problem's constructive heuristic seeds slot 0."""
    population = [problem.random_solution(rng) for _ in range(size)]
    seed = problem.heuristic_solution()
    if seed is not None:
        population[0] = seed
    return population


def evaluate_all(problem: Problem, population: list[Solution]) -> FloatArray:
    return np.array([problem.evaluate(s.permutation, s.levels) for s in population])


def extract_front(population: list[Solution], objectives: FloatArray) -> RunResult:
    """Build a RunResult from the non-dominated members of a population."""
    mask = nondominated_mask(objectives)
    indices = np.flatnonzero(mask)
    return RunResult(
        solutions=[population[i] for i in indices],
        objectives=objectives[indices],
        evaluations=0,
        generations=0,
    )
