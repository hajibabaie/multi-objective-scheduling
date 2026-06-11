"""MOEA/D (Zhang & Li, IEEE TEC 11(6), 2007) with MOEA/D-DE control settings.

One scalar subproblem per Das-Dennis weight vector; each new child may
replace at most `max_replacements` neighbors (Li & Zhang 2009: T=20,
delta=0.9, n_r=2). Scalarization is the Tchebycheff function on objectives
normalized online by the population's ideal/worst points — the three
objectives differ by orders of magnitude. AOS credit is the relative
subproblem improvement.
"""

from dataclasses import dataclass

import numpy as np

from mosched.algorithms.base import (
    GenerationCallback,
    RunResult,
    evaluate_all,
    extract_front,
    initial_population,
)
from mosched.algorithms.common import FloatArray
from mosched.operators.aos import OperatorSelector
from mosched.operators.crossover import cross_levels
from mosched.operators.mutation import mutate_levels
from mosched.operators.registry import variation_operators
from mosched.problem.base import Problem
from mosched.problem.encoding import Solution

WEIGHT_FLOOR = 1e-6


@dataclass(frozen=True)
class MoeadConfig:
    divisions: int = 12  # Das-Dennis H; population = C(H+m-1, m-1) = 91 for m=3
    neighborhood: int = 20
    mating_prob: float = 0.9
    max_replacements: int = 2
    mutation_prob: float = 0.3
    level_mutation_prob: float = 0.05
    aos_method: str = "adaptive_pursuit"


def das_dennis(divisions: int, n_objectives: int) -> FloatArray:
    """Simplex-lattice weight vectors (Das & Dennis 1998)."""

    def compositions(total: int, parts: int) -> list[list[int]]:
        if parts == 1:
            return [[total]]
        return [
            [head, *rest]
            for head in range(total + 1)
            for rest in compositions(total - head, parts - 1)
        ]

    return np.array(compositions(divisions, n_objectives), dtype=np.float64) / divisions


def tchebycheff(
    objectives: FloatArray, weights: FloatArray, ideal: FloatArray, span: FloatArray
) -> FloatArray:
    """g(x | w) = max_k w_k * (f_k - z*_k) / span_k, broadcast over rows of `weights`."""
    normalized = (objectives - ideal) / span
    return np.asarray((weights * normalized).max(axis=-1), dtype=np.float64)


class Moead:
    name = "moead"

    def __init__(self, config: MoeadConfig | None = None) -> None:
        self.config = config or MoeadConfig()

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

        weights = np.maximum(das_dennis(cfg.divisions, 3), WEIGHT_FLOOR)
        n = len(weights)
        distances = np.linalg.norm(weights[:, None, :] - weights[None, :, :], axis=2)
        neighbors = np.argsort(distances, axis=1, kind="stable")[:, : cfg.neighborhood]

        population = initial_population(problem, n, rng)
        objectives = evaluate_all(problem, population)
        evals = n
        ideal = objectives.min(axis=0)
        generation = 0

        while evals < max_evals:
            span = np.maximum(objectives.max(axis=0) - ideal, 1e-12)
            for i in rng.permutation(n):
                pool = (
                    neighbors[i] if rng.random() < cfg.mating_prob else np.arange(n, dtype=np.int64)
                )
                a, b = rng.choice(pool, size=2, replace=False)

                xo = xover_sel.select(rng)
                perm = crossovers[xo](population[a].permutation, population[b].permutation, rng)
                levels = cross_levels(population[a].levels, population[b].levels, rng)
                mu = mutation_sel.select(rng)
                if rng.random() < cfg.mutation_prob:
                    perm = mutations[mu](perm, rng)
                levels = mutate_levels(levels, cfg.level_mutation_prob, problem.n_speed_levels, rng)

                child = Solution(perm, levels)
                child_objs = problem.evaluate(perm, levels)
                evals += 1
                ideal = np.minimum(ideal, child_objs)

                child_g = tchebycheff(child_objs, weights[pool], ideal, span)
                current_g = tchebycheff(objectives[pool], weights[pool], ideal, span)
                improvement = 0.0
                replaced = 0
                for idx in rng.permutation(len(pool)):
                    if replaced >= cfg.max_replacements:
                        break
                    if child_g[idx] <= current_g[idx]:
                        j = pool[idx]
                        population[j] = child
                        objectives[j] = child_objs
                        improvement = max(
                            improvement,
                            (current_g[idx] - child_g[idx]) / max(current_g[idx], 1e-12),
                        )
                        replaced += 1
                xover_sel.reward(xo, improvement)
                mutation_sel.reward(mu, improvement)

                if evals >= max_evals:
                    break

            generation += 1
            if on_generation is not None:
                front = extract_front(population, objectives)
                on_generation(generation, evals, front.objectives)

        result = extract_front(population, objectives)
        result.evaluations = evals
        result.generations = generation
        return result
