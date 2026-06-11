from pathlib import Path

from mosched.data.registry import load_pfsp, pfsp_bounds, verify_registry


def test_registry_checksums(data_dir: Path) -> None:
    assert verify_registry(data_dir) == []


def test_load_pfsp(data_dir: Path) -> None:
    inst = load_pfsp(data_dir, "ta054")
    assert (inst.n_jobs, inst.n_machines) == (50, 20)


def test_bounds(data_dir: Path) -> None:
    bounds = pfsp_bounds(data_dir)
    assert len(bounds) == 120
    ta001 = bounds["ta001"]
    assert ta001.lower == ta001.upper == 1278
    assert ta001.optimal
    assert sorted(ta001.permutation.tolist()) == list(range(20))
