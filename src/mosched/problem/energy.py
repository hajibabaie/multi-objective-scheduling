"""Speed-scaling energy model of Mansouri, Aktas & Besikci (EJOR 248, 2016).

Machines run each operation at a discrete speed `v`. The operation's actual
processing time is `ceil(p / v)` (integerized; exact at v = 1). Energy:

    TEC [kWh] = sum_ops  power * lambda_v * t_actual / 60
              + sum_machines  idle_factor * power * idle_time / 60

with `power` the machine's rated power in kW, `lambda_v` the per-speed energy
conversion factor, and times in minutes. Idle time counts the gaps (including
setups) between a machine's first and last operation. Defaults follow the
paper: v in {0.8, 1.0, 1.2}, lambda in {0.6, 1.0, 1.5}, power 60 kW
(Heidenhain 2011), idle factor 0.05 (Mouzon et al. 2007).
"""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class EnergyModel:
    speeds: tuple[float, ...] = (0.8, 1.0, 1.2)
    factors: tuple[float, ...] = (0.6, 1.0, 1.5)
    power_kw: float = 60.0
    idle_factor: float = 0.05

    @property
    def n_levels(self) -> int:
        return len(self.speeds)

    @property
    def baseline_level(self) -> int:
        """Index of speed 1.0, where actual times equal the published p_ij."""
        return self.speeds.index(1.0)

    def speed_fractions(self) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Speeds as exact (numerator, denominator) arrays for integer ceil division."""
        fractions = [Fraction(str(v)) for v in self.speeds]
        nums = np.array([f.numerator for f in fractions], dtype=np.int64)
        dens = np.array([f.denominator for f in fractions], dtype=np.int64)
        return nums, dens

    def processing_rates(self) -> NDArray[np.float64]:
        """Energy per minute of processing at each level: power * lambda_v / 60 [kWh/min]."""
        return self.power_kw * np.array(self.factors, dtype=np.float64) / 60.0

    @property
    def idle_rate(self) -> float:
        """Energy per minute of machine idleness [kWh/min]."""
        return self.idle_factor * self.power_kw / 60.0
