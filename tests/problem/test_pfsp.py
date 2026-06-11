from pathlib import Path

import numpy as np
import pytest

from mosched.data.parsers import parse_taillard_pfsp
from mosched.data.registry import pfsp_bounds
from mosched.data.schemas import Instance
from mosched.problem.energy import EnergyModel
from mosched.problem.pfsp import PfspProblem

ENERGY = EnergyModel()


def baseline_levels(problem: PfspProblem) -> np.ndarray:
    return np.full((problem.n_jobs, problem.n_machines), ENERGY.baseline_level, dtype=np.int64)


def tiny_instance(**extras: object) -> Instance:
    return Instance(
        name="tiny",
        problem="pfsp",
        n_jobs=2,
        n_machines=2,
        proc_times=np.array([[3, 2], [2, 4]], dtype=np.int64),
        **extras,  # type: ignore[arg-type]
    )


def test_known_optimal_schedules_decode_to_published_makespans(data_dir: Path) -> None:
    """All 120 best-known permutations must reproduce their published makespan exactly."""
    for name, bounds in pfsp_bounds(data_dir).items():
        inst = parse_taillard_pfsp(data_dir / f"raw/pfsp/taillard/{name}.txt")
        problem = PfspProblem(inst, ENERGY)
        objectives = problem.evaluate(bounds.permutation, baseline_levels(problem))
        assert objectives[0] == bounds.upper, name


def test_tiny_makespan_and_tardiness() -> None:
    inst = tiny_instance(due=np.array([4, 10], dtype=np.int64))
    problem = PfspProblem(inst, ENERGY)
    perm = np.array([0, 1], dtype=np.int64)
    cmax, tt, tec = problem.evaluate(perm, baseline_levels(problem))
    # M0: job0 [0,3], job1 [3,5]. M1: job0 [3,5], job1 [5,9].
    assert cmax == 9
    assert tt == 1  # job0 completes at 5, due 4
    assert tec == pytest.approx(11.0)  # no idle gaps; 11 minutes of processing at 1 kWh/min


def test_tiny_setup_delays_and_costs_idle_energy() -> None:
    setup = np.zeros((2, 2, 2), dtype=np.int64)
    setup[1, 0, 1] = 2  # setup on machine 1 when job1 follows job0
    problem = PfspProblem(tiny_instance(setup=setup), ENERGY)
    perm = np.array([0, 1], dtype=np.int64)
    cmax, _, tec = problem.evaluate(perm, baseline_levels(problem))
    # M1: job0 [3,5], setup [5,7], job1 [7,11].
    assert cmax == 11
    assert tec == pytest.approx(11.0 + 0.05 * 2)  # setup gap burns idle power


def test_tiny_release_dates_delay_start() -> None:
    problem = PfspProblem(tiny_instance(release=np.array([0, 4], dtype=np.int64)), ENERGY)
    perm = np.array([0, 1], dtype=np.int64)
    cmax, _, tec = problem.evaluate(perm, baseline_levels(problem))
    # M0: job0 [0,3], job1 [4,6]. M1: job0 [3,5], job1 [6,10].
    assert cmax == 10
    assert tec == pytest.approx(11.0 + 0.05 * 2)  # one gap minute per machine


def test_speed_scaling_tradeoff() -> None:
    inst = Instance(
        name="single",
        problem="pfsp",
        n_jobs=2,
        n_machines=1,
        proc_times=np.array([[6], [6]], dtype=np.int64),
    )
    problem = PfspProblem(inst, ENERGY)
    perm = np.array([0, 1], dtype=np.int64)

    def run(level: int) -> tuple[float, float]:
        objs = problem.evaluate(perm, np.full((2, 1), level, dtype=np.int64))
        return objs[0], objs[2]

    cmax_slow, tec_slow = run(0)  # v=0.8: ceil(6/0.8)=8 per job
    cmax_norm, tec_norm = run(1)
    cmax_fast, tec_fast = run(2)  # v=1.2: ceil(6/1.2)=5 per job
    assert (cmax_slow, cmax_norm, cmax_fast) == (16, 12, 10)
    assert tec_slow == pytest.approx(16 * 0.6)
    assert tec_norm == pytest.approx(12 * 1.0)
    assert tec_fast == pytest.approx(10 * 1.5)
    assert tec_slow < tec_norm < tec_fast  # the documented energy/makespan conflict


def test_exact_integer_ceil_at_speed_boundaries() -> None:
    # 4 / 0.8 = 5 exactly; float arithmetic must not round it up to 6.
    inst = Instance(
        name="exact",
        problem="pfsp",
        n_jobs=1,
        n_machines=1,
        proc_times=np.array([[4]], dtype=np.int64),
    )
    problem = PfspProblem(inst, ENERGY)
    objs = problem.evaluate(np.array([0], dtype=np.int64), np.zeros((1, 1), dtype=np.int64))
    assert objs[0] == 5
