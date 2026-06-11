"""NSGA-II (Deb, Pratap, Agarwal & Meyarivan, IEEE TEC 6(2), 2002).

Elitist generational loop: parents + offspring are merged, non-dominated
sorted, and truncated front-by-front with crowding distance. Variation uses
the shared permutation operator library; which crossover and mutation to
apply is chosen online by adaptive operator selection. Credit: 1.0 when the
child dominates a parent, 0.5 when it is mutually non-dominated with both.
"""

from dataclasses import dataclass

import numpy as np

from mosched.algorithms.base import (
    GenerationCallback,
    RunResult,
    evaluate_all,
    initial_population,
)
from mosched.algorithms.common import (
    FloatArray,
    crowding_distance,
    dominates,
    fast_nondominated_sort,
)
from mosched.operators.aos import OperatorSelector
from mosched.operators.crossover import cross_levels
from mosched.operators.mutation import mutate_levels
from mosched.operators.registry import variation_operators
from mosched.problem.base import Problem
from mosched.problem.encoding import Solution


@dataclass(frozen=True)
class Nsga2Config:
    pop_size: int = 100
    crossover_prob: float = 0.9
    mutation_prob: float = 0.3
    level_mutation_prob: float = 0.05
    aos_method: str = "adaptive_pursuit"


def variation_credit(child: FloatArray, p1: FloatArray, p2: FloatArray) -> float:
    """Reward for the operators that produced `child` from parents `p1`, `p2`."""
    if dominates(child, p1) or dominates(child, p2):
        return 1.0
    if dominates(p1, child) and dominates(p2, child):
        return 0.0
    return 0.5


def crowding_per_front(objectives: FloatArray, ranks: np.ndarray) -> FloatArray:
    crowding = np.zeros(len(objectives))
    for rank in range(int(ranks.max()) + 1):
        members = np.flatnonzero(ranks == rank)
        crowding[members] = crowding_distance(objectives[members])
    return crowding


def crowded_tournament(ranks: np.ndarray, crowding: np.ndarray, rng: np.random.Generator) -> int:
    """Binary tournament under the crowded-comparison operator."""
    i, j = rng.integers(0, len(ranks), size=2)
    if ranks[i] != ranks[j]:
        return int(i if ranks[i] < ranks[j] else j)
    return int(i if crowding[i] >= crowding[j] else j)


def environmental_selection(
    population: list[Solution], objectives: FloatArray, size: int
) -> tuple[list[Solution], FloatArray]:
    """Fill front-by-front; truncate the overflowing front by crowding distance."""
    ranks = fast_nondominated_sort(objectives)
    selected: list[int] = []
    for rank in range(int(ranks.max()) + 1):
        members = np.flatnonzero(ranks == rank)
        if len(selected) + len(members) <= size:
            selected.extend(members.tolist())
        else:
            distance = crowding_distance(objectives[members])
            order = np.argsort(-distance, kind="stable")
            selected.extend(members[order[: size - len(selected)]].tolist())
            break
    return [population[i] for i in selected], objectives[selected]


class Nsga2:
    name = "nsga2"

    def __init__(self, config: Nsga2Config | None = None) -> None:
        self.config = config or Nsga2Config()

    def run(
        self,
        problem: Problem,
        rng: np.random.Generator,
        max_evals: int,
        on_generation: GenerationCallback | None = None,
    ) -> RunResult:
        cfg = self.config
        crossovers, mutations = variation_operators(problem)
        xover_sel = OperatorSelector(len(crossovers), cfg.aos_method)
        mutation_sel = OperatorSelector(len(mutations), cfg.aos_method)

        population = initial_population(problem, cfg.pop_size, rng)
        objectives = evaluate_all(problem, population)
        evals = len(population)
        ranks = fast_nondominated_sort(objectives)
        crowding = crowding_per_front(objectives, ranks)
        generation = 0

        while evals < max_evals:
            offspring: list[Solution] = []
            parents: list[tuple[int, int]] = []
            applied: list[tuple[int, int]] = []
            for _ in range(cfg.pop_size):
                i = crowded_tournament(ranks, crowding, rng)
                j = crowded_tournament(ranks, crowding, rng)
                p1, p2 = population[i], population[j]

                xo = xover_sel.select(rng)
                if rng.random() < cfg.crossover_prob:
                    perm = crossovers[xo](p1.permutation, p2.permutation, rng)
                    levels = cross_levels(p1.levels, p2.levels, rng)
                else:
                    perm, levels = p1.permutation.copy(), p1.levels.copy()

                mu = mutation_sel.select(rng)
                if rng.random() < cfg.mutation_prob:
                    perm = mutations[mu](perm, rng)
                levels = mutate_levels(levels, cfg.level_mutation_prob, problem.n_speed_levels, rng)

                offspring.append(Solution(perm, levels))
                parents.append((i, j))
                applied.append((xo, mu))

            child_objs = evaluate_all(problem, offspring)
            evals += len(offspring)
            for k, (i, j) in enumerate(parents):
                credit = variation_credit(child_objs[k], objectives[i], objectives[j])
                xover_sel.reward(applied[k][0], credit)
                mutation_sel.reward(applied[k][1], credit)

            population, objectives = environmental_selection(
                population + offspring, np.vstack([objectives, child_objs]), cfg.pop_size
            )
            ranks = fast_nondominated_sort(objectives)
            crowding = crowding_per_front(objectives, ranks)
            generation += 1
            if on_generation is not None:
                on_generation(generation, evals, objectives[ranks == 0])

        front = np.flatnonzero(ranks == 0)
        return RunResult(
            solutions=[population[i] for i in front],
            objectives=objectives[front],
            evaluations=evals,
            generations=generation,
        )
