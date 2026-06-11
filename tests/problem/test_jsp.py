from pathlib import Path

import numpy as np

from mosched.data.registry import jsp_bounds, load_jsp
from mosched.data.schemas import Instance
from mosched.problem.energy import EnergyModel
from mosched.problem.jsp import JspProblem

ENERGY = EnergyModel()


def baseline(problem: JspProblem) -> np.ndarray:
    return np.full((problem.n_jobs, problem.n_machines), ENERGY.baseline_level, dtype=np.int64)


def tiny_instance() -> Instance:
    # J0: (M1, 4) then (M0, 2); J1: (M0, 1) then (M1, 1).
    return Instance(
        name="tiny-jsp",
        problem="jsp",
        n_jobs=2,
        n_machines=2,
        proc_times=np.array([[4, 2], [1, 1]], dtype=np.int64),
        machine_order=np.array([[1, 0], [0, 1]], dtype=np.int64),
    )


def test_gap_filling_decoder_hand_example() -> None:
    problem = JspProblem(tiny_instance(), ENERGY)
    # Sequence J0,J0,J1,J1: J0 occupies M1 [0,4] and M0 [4,6]. J1's first
    # operation (M0, t=1) is ready at 0 and fits in M0's [0,4] idle window,
    # so the active decoder starts it at 0; J1's second op goes to M1 [4,5].
    seq = np.array([0, 0, 1, 1], dtype=np.int64)
    objs, starts = problem.evaluate_with_schedule(seq, baseline(problem))
    assert objs[0] == 6
    assert starts[1, 0] == 0  # gap filled (plain append would give 6)
    assert starts[1, 1] == 4


def test_schedule_feasibility_invariants(data_dir: Path) -> None:
    problem = JspProblem(load_jsp(data_dir, "ta01"), ENERGY)
    rng = np.random.default_rng(0)
    for _ in range(20):
        sol = problem.random_solution(rng)
        objs, starts = problem.evaluate_with_schedule(sol.permutation, baseline(problem))
        ends = starts + problem.proc_times
        # Job precedence: operation k+1 starts after operation k ends.
        assert (starts[:, 1:] >= ends[:, :-1]).all()
        # Machine non-overlap: sort each machine's intervals, check gaps.
        assert problem.machine_order is not None
        for machine in range(problem.n_machines):
            mask = problem.machine_order == machine
            s, e = np.sort(starts[mask]), ends[mask][np.argsort(starts[mask])]
            assert (s[1:] >= e[:-1]).all()
        assert objs[0] == ends.max()


def test_cannot_beat_proven_optimum(data_dir: Path) -> None:
    bounds = jsp_bounds(data_dir)
    problem = JspProblem(load_jsp(data_dir, "ft06"), ENERGY)
    rng = np.random.default_rng(1)
    best = min(
        problem.evaluate(problem.random_solution(rng).permutation, baseline(problem))[0]
        for _ in range(2000)
    )
    assert best >= bounds["ft06"].upper == 55  # optimum is a hard floor
    assert best <= 75  # active decoding should land close on a 6x6


def test_release_dates_respected() -> None:
    inst = tiny_instance()
    problem = JspProblem(
        Instance(**{**inst.__dict__, "release": np.array([3, 0], dtype=np.int64)}), ENERGY
    )
    seq = np.array([0, 1, 1, 0], dtype=np.int64)
    _, starts = problem.evaluate_with_schedule(seq, baseline(problem))
    assert starts[0, 0] >= 3
