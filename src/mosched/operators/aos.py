"""Adaptive operator selection: probability matching and adaptive pursuit.

Credit is the (caller-normalized) fitness improvement an operator produced.
Quality estimates are exponential moving averages; selection probabilities
keep a floor p_min so no operator is ever abandoned (Thierens, GECCO 2005).
"""

import numpy as np


class OperatorSelector:
    def __init__(
        self,
        n_operators: int,
        method: str = "adaptive_pursuit",
        p_min: float = 0.1,
        adaptation: float = 0.8,
        learning: float = 0.8,
    ) -> None:
        if method not in ("probability_matching", "adaptive_pursuit"):
            raise ValueError(f"unknown AOS method: {method}")
        self.method = method
        self.p_min = p_min
        self.p_max = 1.0 - (n_operators - 1) * p_min
        self.adaptation = adaptation
        self.learning = learning
        self.quality = np.ones(n_operators)
        self.probs = np.full(n_operators, 1.0 / n_operators)

    def select(self, rng: np.random.Generator) -> int:
        return int(rng.choice(len(self.probs), p=self.probs))

    def reward(self, operator: int, improvement: float) -> None:
        self.quality[operator] += self.adaptation * (improvement - self.quality[operator])
        if self.method == "probability_matching":
            total = self.quality.sum()
            self.probs = self.p_min + (1.0 - len(self.probs) * self.p_min) * self.quality / total
        else:  # adaptive pursuit
            best = int(self.quality.argmax())
            targets = np.full(len(self.probs), self.p_min)
            targets[best] = self.p_max
            self.probs += self.learning * (targets - self.probs)
        self.probs /= self.probs.sum()
