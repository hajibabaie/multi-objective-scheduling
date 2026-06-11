from pathlib import Path

import numpy as np

from mosched.data.parsers import parse_pair_pfsp, parse_taillard_pfsp

# ta001 processing times of job 0 on machines 0..4, read from the published file.
TA001_JOB0 = [54, 79, 16, 66, 58]


def test_taillard_native_orientation(data_dir: Path) -> None:
    inst = parse_taillard_pfsp(data_dir / "raw/pfsp/taillard/ta001.txt")
    assert (inst.n_jobs, inst.n_machines) == (20, 5)
    assert inst.proc_times.shape == (20, 5)
    assert inst.proc_times[0].tolist() == TA001_JOB0
    assert inst.due is None and inst.setup is None


def test_all_taillard_sizes(data_dir: Path) -> None:
    sizes = {}
    for path in sorted((data_dir / "raw/pfsp/taillard").glob("ta*.txt")):
        inst = parse_taillard_pfsp(path)
        sizes[(inst.n_jobs, inst.n_machines)] = sizes.get((inst.n_jobs, inst.n_machines), 0) + 1
        assert inst.proc_times.min() >= 1
        assert inst.proc_times.max() <= 99
    assert sum(sizes.values()) == 120
    assert sizes[(500, 20)] == 10


def test_duedates_pair_format(data_dir: Path) -> None:
    inst = parse_pair_pfsp(data_dir / "raw/pfsp/duedates/DD_Ta001.txt")
    assert (inst.n_jobs, inst.n_machines) == (20, 5)
    # Processing times must equal the base Taillard instance.
    base = parse_taillard_pfsp(data_dir / "raw/pfsp/taillard/ta001.txt")
    assert np.array_equal(inst.proc_times, base.proc_times)
    assert inst.due is not None and inst.weights is not None
    assert inst.due.shape == (20,)
    # Last job's line in the published file is "-1 607 -1 10".
    assert inst.due[-1] == 607
    assert inst.weights[-1] == 10


def test_sdst_block(fixtures_dir: Path) -> None:
    inst = parse_pair_pfsp(fixtures_dir / "sdst/SDST10_ta001.txt")
    assert inst.setup is not None
    assert inst.setup.shape == (5, 20, 20)
    diag = inst.setup[:, range(20), range(20)]
    assert (diag == 0).all()
    off_diag = inst.setup + 100 * np.eye(20, dtype=np.int64)
    assert off_diag.min() >= 1 and inst.setup.max() <= 9
