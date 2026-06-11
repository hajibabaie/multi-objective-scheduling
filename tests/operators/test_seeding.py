from pathlib import Path

import numpy as np

from mosched.data.parsers import parse_taillard_pfsp
from mosched.data.registry import pfsp_bounds
from mosched.operators.neighborhood import insertion_local_search
from mosched.operators.seeding import neh
from mosched.problem.encoding import Solution
from mosched.problem.energy import EnergyModel
from mosched.problem.pfsp import PfspProblem

ENERGY = EnergyModel()


def makespan_of(problem: PfspProblem, perm: np.ndarray) -> float:
    levels = np.full((problem.n_jobs, problem.n_machines), ENERGY.baseline_level, dtype=np.int64)
    return float(problem.evaluate(perm, levels)[0])


def test_neh_reproduces_published_value_on_ta001(data_dir: Path) -> None:
    inst = parse_taillard_pfsp(data_dir / "raw/pfsp/taillard/ta001.txt")
    perm = neh(inst.proc_times)
    assert sorted(perm.tolist()) == list(range(20))
    # Published NEH makespan for ta001 (Taillard 1990 acceleration, first-best ties).
    assert makespan_of(PfspProblem(inst, ENERGY), perm) == 1286


def test_neh_close_to_best_known_across_sizes(data_dir: Path) -> None:
    bounds = pfsp_bounds(data_dir)
    for name in ("ta011", "ta031", "ta051"):
        inst = parse_taillard_pfsp(data_dir / f"raw/pfsp/taillard/{name}.txt")
        cmax = makespan_of(PfspProblem(inst, ENERGY), neh(inst.proc_times))
        assert cmax <= 1.10 * bounds[name].upper, name  # NEH is typically within a few %


def test_insertion_local_search_improves_neh(data_dir: Path) -> None:
    inst = parse_taillard_pfsp(data_dir / "raw/pfsp/taillard/ta001.txt")
    problem = PfspProblem(inst, ENERGY)
    levels = np.full((20, 5), ENERGY.baseline_level, dtype=np.int64)
    start = Solution(neh(inst.proc_times), levels)
    start_objs = problem.evaluate(start.permutation, start.levels)

    rng = np.random.default_rng(0)
    improved, objs, evals = insertion_local_search(
        problem, start, start_objs, scalar=lambda f: float(f[0]), rng=rng, max_evals=300
    )
    assert evals == 300
    assert objs[0] <= start_objs[0]
    assert sorted(improved.permutation.tolist()) == list(range(20))
