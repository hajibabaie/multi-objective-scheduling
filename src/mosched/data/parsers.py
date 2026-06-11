"""Parsers for the benchmark file formats, normalized to `Instance`.

Two PFSP formats exist in the vendored data:

- Taillard native (pisco mirror): ``#``-prefixed comment lines, a ``n m``
  header, then a machines-as-rows matrix (m rows of n integers).
- Pair format (Ruiz/Vallada tooling): a ``n m`` header, then one row per job
  of ``machine time`` pairs (machines 0-based), optionally followed by a
  due-date block (a ``Reldue`` line, then lines ``-1 d_j -1 w_j``) and a setup
  block (``SSD`` line, then per machine a ``M{k}`` line and an n-by-n matrix).

JSP instances use the JSPLIB specification format: ``n m`` header, then one
row per job of ``machine time`` pairs in OPERATION order (machines 0-based) —
the pair position is the operation index, not the machine.
"""

from pathlib import Path

import numpy as np

from mosched.data.schemas import Instance


def parse_taillard_pfsp(path: Path) -> Instance:
    """Parse a Taillard-native PFSP file (machines-as-rows)."""
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    n_jobs, n_machines = (int(tok) for tok in lines[0].split())
    matrix = np.array([[int(tok) for tok in ln.split()] for ln in lines[1 : 1 + n_machines]])
    if matrix.shape != (n_machines, n_jobs):
        raise ValueError(f"{path.name}: expected {n_machines}x{n_jobs} matrix, got {matrix.shape}")
    return Instance(
        name=path.stem,
        problem="pfsp",
        n_jobs=n_jobs,
        n_machines=n_machines,
        proc_times=matrix.T.astype(np.int64),
    )


def parse_jsplib(path: Path) -> Instance:
    """Parse a JSPLIB job shop file into routing + processing-time matrices."""
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    n_jobs, n_machines = (int(tok) for tok in lines[0].split())
    machine_order = np.empty((n_jobs, n_machines), dtype=np.int64)
    proc_times = np.empty((n_jobs, n_machines), dtype=np.int64)
    for j, ln in enumerate(lines[1 : 1 + n_jobs]):
        tokens = [int(tok) for tok in ln.split()]
        machine_order[j] = tokens[0::2]
        proc_times[j] = tokens[1::2]
    return Instance(
        name=path.name,
        problem="jsp",
        n_jobs=n_jobs,
        n_machines=n_machines,
        proc_times=proc_times,
        machine_order=machine_order,
    )


def parse_pair_pfsp(path: Path) -> Instance:
    """Parse a pair-format PFSP file with optional due-date and setup blocks."""
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    n_jobs, n_machines = (int(tok) for tok in lines[0].split())

    proc_times = np.zeros((n_jobs, n_machines), dtype=np.int64)
    for j, ln in enumerate(lines[1 : 1 + n_jobs]):
        tokens = [int(tok) for tok in ln.split()]
        machines, times = tokens[0::2], tokens[1::2]
        proc_times[j, machines] = times

    due: np.ndarray | None = None
    weights: np.ndarray | None = None
    setup: np.ndarray | None = None
    pos = 1 + n_jobs

    if pos < len(lines) and lines[pos].strip() == "Reldue":
        pos += 1
    if pos < len(lines) and lines[pos].split()[0] == "-1":
        block = [[int(tok) for tok in ln.split()] for ln in lines[pos : pos + n_jobs]]
        due = np.array([row[1] for row in block], dtype=np.int64)
        weights = np.array([row[3] for row in block], dtype=np.int64)
        pos += n_jobs

    if pos < len(lines) and lines[pos].strip() == "SSD":
        pos += 1
        setup = np.zeros((n_machines, n_jobs, n_jobs), dtype=np.int64)
        for m in range(n_machines):
            if lines[pos].strip() != f"M{m}":
                raise ValueError(f"{path.name}: expected 'M{m}', got {lines[pos]!r}")
            pos += 1
            for i in range(n_jobs):
                setup[m, i] = [int(tok) for tok in lines[pos + i].split()]
            pos += n_jobs

    return Instance(
        name=path.stem,
        problem="pfsp",
        n_jobs=n_jobs,
        n_machines=n_machines,
        proc_times=proc_times,
        due=due,
        weights=weights,
        setup=setup,
    )
