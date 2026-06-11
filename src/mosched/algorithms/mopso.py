"""MOPSO for permutation scheduling.

Combines Coello, Pulido & Lechuga (IEEE TEC 8(3), 2004) — external archive of
non-dominated solutions with a mutation/turbulence operator — with the
crowding-distance archive management and leader selection of Raquel & Naval
(GECCO 2005), and the discrete swap-sequence velocity of Clerc (2004) /
Sha & Hsu (2006):

    v(t+1) = w*v(t)  (+)  c1*(pbest - x)  (+)  c2*(gbest - x)
    x(t+1) = x(t) (+) v(t+1)

where `-` builds the swap sequence transforming one permutation into another,
scalar multiplication keeps each swap with that probability, and `(+)`
concatenates/applies. Speed levels move gene-wise toward pbest/gbest.
Turbulence applies a random insertion move with a probability that decays
linearly over the evaluation budget.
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
    nondominated_mask,
)
from mosched.data.schemas import IntArray
from mosched.jit import njit
from mosched.operators.mutation import insertion, mutate_levels
from mosched.problem.base import Problem
from mosched.problem.encoding import Solution


@dataclass(frozen=True)
class MopsoConfig:
    swarm_size: int = 100
    archive_size: int = 100
    inertia: float = 0.4
    cognitive: float = 0.7  # pull toward pbest
    social: float = 0.7  # pull toward gbest
    turbulence_start: float = 0.3
    turbulence_end: float = 0.05
    level_mutation_prob: float = 0.05


@njit
def swap_sequence(source: IntArray, target: IntArray) -> IntArray:
    """Swap list (k, 2) turning `source` into `target`, left-to-right repair.

    Handles repeated values (JSP repetition sequences) by matching the next
    occurrence to the right.
    """
    work = source.copy()
    swaps = np.empty((len(work), 2), dtype=np.int64)
    count = 0
    for i in range(len(work)):
        if work[i] != target[i]:
            j = i + 1
            while work[j] != target[i]:
                j += 1
            swaps[count, 0] = i
            swaps[count, 1] = j
            count += 1
            tmp = work[i]
            work[i] = work[j]
            work[j] = tmp
    return swaps[:count].copy()


@njit
def apply_swaps(perm: IntArray, swaps: IntArray) -> IntArray:
    out = perm.copy()
    for row in range(len(swaps)):
        i, j = swaps[row, 0], swaps[row, 1]
        tmp = out[i]
        out[i] = out[j]
        out[j] = tmp
    return out


class Archive:
    """Bounded non-dominated archive with crowding-distance truncation."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.solutions: list[Solution] = []
        self.objectives: FloatArray = np.empty((0, 3))

    def add(self, solutions: list[Solution], objectives: FloatArray) -> None:
        pool = self.solutions + [s.clone() for s in solutions]
        objs = np.vstack([self.objectives, objectives])
        # Drop dominated entries, then duplicate objective vectors.
        mask = nondominated_mask(objs)
        _, first = np.unique(objs[mask], axis=0, return_index=True)
        keep = np.flatnonzero(mask)[np.sort(first)]
        if len(keep) > self.capacity:
            crowding = crowding_distance(objs[keep])
            keep = keep[np.argsort(-crowding, kind="stable")[: self.capacity]]
        self.solutions = [pool[i] for i in keep]
        self.objectives = objs[keep]

    def sample_leader(self, rng: np.random.Generator) -> Solution:
        """Binary tournament preferring sparse (high-crowding) regions."""
        if len(self.solutions) == 1:
            return self.solutions[0]
        crowding = crowding_distance(self.objectives)
        i, j = (int(v) for v in rng.integers(0, len(self.solutions), size=2))
        return self.solutions[i if crowding[i] >= crowding[j] else j]


class Mopso:
    name = "mopso"

    def __init__(self, config: MopsoConfig | None = None) -> None:
        self.config = config or MopsoConfig()

    def run(
        self,
        problem: Problem,
        rng: np.random.Generator,
        max_evals: int,
        on_generation: GenerationCallback | None = None,
    ) -> RunResult:
        cfg = self.config
        particles = initial_population(problem, cfg.swarm_size, rng)
        objectives = evaluate_all(problem, particles)
        evals = len(particles)

        pbest = [p.clone() for p in particles]
        pbest_objs = objectives.copy()
        velocities: list[IntArray] = [np.empty((0, 2), dtype=np.int64) for _ in particles]
        archive = Archive(cfg.archive_size)
        archive.add(particles, objectives)
        generation = 0

        while evals < max_evals:
            progress = evals / max_evals
            turbulence = cfg.turbulence_start + progress * (
                cfg.turbulence_end - cfg.turbulence_start
            )
            for k, particle in enumerate(particles):
                leader = archive.sample_leader(rng)

                inertia = velocities[k][rng.random(len(velocities[k])) < cfg.inertia]
                cognitive = swap_sequence(particle.permutation, pbest[k].permutation)
                cognitive = cognitive[rng.random(len(cognitive)) < cfg.cognitive]
                social = swap_sequence(particle.permutation, leader.permutation)
                social = social[rng.random(len(social)) < cfg.social]
                swaps = np.vstack([inertia, cognitive, social])
                perm = apply_swaps(particle.permutation, swaps)

                draws = rng.random(particle.levels.shape)
                levels = particle.levels.copy()
                levels[draws < cfg.cognitive / 2] = pbest[k].levels[draws < cfg.cognitive / 2]
                social_band = (draws >= 0.5) & (draws < 0.5 + cfg.social / 2)
                levels[social_band] = leader.levels[social_band]

                if rng.random() < turbulence:
                    perm = insertion(perm, rng)
                levels = mutate_levels(levels, cfg.level_mutation_prob, problem.n_speed_levels, rng)

                particles[k] = Solution(perm, levels)
                velocities[k] = swaps

            objectives = evaluate_all(problem, particles)
            evals += len(particles)

            for k in range(len(particles)):
                if dominates(objectives[k], pbest_objs[k]) or (
                    not dominates(pbest_objs[k], objectives[k]) and rng.random() < 0.5
                ):
                    pbest[k] = particles[k].clone()
                    pbest_objs[k] = objectives[k]

            archive.add(particles, objectives)
            generation += 1
            if on_generation is not None:
                on_generation(generation, evals, archive.objectives.copy())

        return RunResult(
            solutions=archive.solutions,
            objectives=archive.objectives,
            evaluations=evals,
            generations=generation,
        )
