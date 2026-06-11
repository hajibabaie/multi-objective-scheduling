from pathlib import Path

from mosched.data.generators import jsp_lower_bound
from mosched.data.registry import jsp_bounds, load_jsp


def test_parse_ta01(data_dir: Path) -> None:
    inst = load_jsp(data_dir, "ta01")
    assert inst.problem == "jsp"
    assert (inst.n_jobs, inst.n_machines) == (15, 15)
    assert inst.machine_order is not None
    # First operations of job 0, read from the published file.
    assert inst.machine_order[0, :3].tolist() == [6, 12, 4]
    assert inst.proc_times[0, :3].tolist() == [94, 66, 10]
    # Every job visits every machine exactly once.
    for j in range(15):
        assert sorted(inst.machine_order[j].tolist()) == list(range(15))


def test_all_vendored_jsp_instances_parse(data_dir: Path) -> None:
    names = [p.name for p in sorted((data_dir / "raw/jsp/jsplib").glob("*"))]
    assert len(names) == 83  # ta01..ta80 + ft06/ft10/ft20
    for name in names:
        inst = load_jsp(data_dir, name)
        assert inst.machine_order is not None
        assert inst.proc_times.min() >= 0


def test_jsp_bounds(data_dir: Path) -> None:
    bounds = jsp_bounds(data_dir)
    assert bounds["ft06"].upper == 55 and bounds["ft06"].optimal
    assert bounds["ta01"].upper == 1231 and bounds["ta01"].optimal
    open_instances = [b for b in bounds.values() if not b.optimal]
    assert open_instances and all(b.lower < b.upper for b in open_instances)


def test_jsp_lower_bound_below_optimum(data_dir: Path) -> None:
    bounds = jsp_bounds(data_dir)
    for name in ("ft06", "ta01", "ta51"):
        inst = load_jsp(data_dir, name)
        assert inst.machine_order is not None
        lb = jsp_lower_bound(inst.proc_times, inst.machine_order)
        assert 0 < lb <= bounds[name].upper
