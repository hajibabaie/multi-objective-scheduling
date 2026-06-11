from pathlib import Path

import numpy as np
import pytest

from mosched.data.generators import (
    due_dates,
    pfsp_lower_bound,
    release_dates,
    sdst_matrices,
    taillard_proc_times,
)
from mosched.data.parsers import parse_pair_pfsp, parse_taillard_pfsp
from mosched.data.registry import pfsp_bounds


def test_lcg_reproduces_all_120_taillard_instances(data_dir: Path) -> None:
    for path in sorted((data_dir / "raw/pfsp/taillard").glob("ta*.txt")):
        published = parse_taillard_pfsp(path)
        regenerated = taillard_proc_times(path.stem)
        assert np.array_equal(regenerated, published.proc_times), path.stem


@pytest.mark.parametrize(
    ("fixture", "name", "level"),
    [
        ("SDST10_ta001.txt", "ta001", 10),
        ("SDST50_ta001.txt", "ta001", 50),
        ("SDST125_ta001.txt", "ta001", 125),
        ("SDST100_ta054.txt", "ta054", 100),
    ],
)
def test_sdst_regeneration_matches_published_files(
    fixtures_dir: Path, fixture: str, name: str, level: int
) -> None:
    published = parse_pair_pfsp(fixtures_dir / "sdst" / fixture)
    assert published.setup is not None
    assert np.array_equal(sdst_matrices(name, level), published.setup)


def test_lower_bound_below_optimum(data_dir: Path) -> None:
    bounds = pfsp_bounds(data_dir)
    inst = parse_taillard_pfsp(data_dir / "raw/pfsp/taillard/ta001.txt")
    lb = pfsp_lower_bound(inst.proc_times)
    assert 0 < lb <= bounds["ta001"].upper


def test_due_dates_interval() -> None:
    rng = np.random.default_rng(42)
    d = due_dates(bound=1000, tf=0.4, rdd=0.6, n_jobs=500, rng=rng)
    assert d.min() >= 300 and d.max() <= 900


def test_release_dates_deterministic(data_dir: Path) -> None:
    inst = parse_taillard_pfsp(data_dir / "raw/pfsp/taillard/ta001.txt")
    r1 = release_dates(inst.proc_times, alpha=0.4, rng=np.random.default_rng(7))
    r2 = release_dates(inst.proc_times, alpha=0.4, rng=np.random.default_rng(7))
    assert np.array_equal(r1, r2)
    assert r1.min() >= 0
    assert (r1 <= 0.4 * inst.proc_times.sum(axis=1)).all()
