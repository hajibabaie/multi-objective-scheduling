"""Instance registry: file inventory, checksums, bounds, and loading."""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mosched.data.parsers import parse_jsplib, parse_pair_pfsp, parse_taillard_pfsp
from mosched.data.schemas import Instance

REGISTRY_NAME = "registry.json"

# family -> (problem, relative directory, file glob, parser)
FAMILIES = {
    "taillard": ("pfsp", "raw/pfsp/taillard", "*.txt", parse_taillard_pfsp),
    "duedates": ("pfsp", "raw/pfsp/duedates", "*.txt", parse_pair_pfsp),
    "jsplib": ("jsp", "raw/jsp/jsplib", "*", parse_jsplib),
}
PFSP_BOUNDS_CSV = "raw/pfsp/bounds/Taillard_UB_Schedules.csv"
JSP_BOUNDS_JSON = "raw/jsp/instances.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_registry(data_dir: Path) -> dict[str, dict[str, object]]:
    """Scan `data_dir` and return the registry mapping relative path -> metadata."""
    entries: dict[str, dict[str, object]] = {}
    for family, (problem, rel_dir, pattern, parser) in FAMILIES.items():
        for path in sorted((data_dir / rel_dir).glob(pattern)):
            inst = parser(path)
            entries[path.relative_to(data_dir).as_posix()] = {
                "sha256": _sha256(path),
                "problem": problem,
                "family": family,
                "name": inst.name,
                "n_jobs": inst.n_jobs,
                "n_machines": inst.n_machines,
            }
    for problem, rel_path in (("pfsp", PFSP_BOUNDS_CSV), ("jsp", JSP_BOUNDS_JSON)):
        path = data_dir / rel_path
        entries[path.relative_to(data_dir).as_posix()] = {
            "sha256": _sha256(path),
            "problem": problem,
            "family": "bounds",
            "name": path.stem,
        }
    return entries


def write_registry(data_dir: Path) -> None:
    registry = build_registry(data_dir)
    text = json.dumps(registry, indent=1) + "\n"
    (data_dir / REGISTRY_NAME).write_text(text, newline="\n")


def verify_registry(data_dir: Path) -> list[str]:
    """Return mismatch descriptions; empty list means all files check out."""
    registry = json.loads((data_dir / REGISTRY_NAME).read_text())
    problems = []
    for rel_path, meta in registry.items():
        path = data_dir / rel_path
        if not path.exists():
            problems.append(f"missing: {rel_path}")
        elif _sha256(path) != meta["sha256"]:
            problems.append(f"checksum mismatch: {rel_path}")
    return problems


def load_pfsp(data_dir: Path, name: str, family: str = "taillard") -> Instance:
    _, rel_dir, _, parser = FAMILIES[family]
    return parser(data_dir / rel_dir / f"{name}.txt")


def load_jsp(data_dir: Path, name: str) -> Instance:
    _, rel_dir, _, parser = FAMILIES["jsplib"]
    return parser(data_dir / rel_dir / name)


@dataclass(frozen=True)
class PfspBounds:
    lower: int
    upper: int
    optimal: bool
    permutation: NDArray[np.int64]  # best-known job order, 0-based


def pfsp_bounds(data_dir: Path) -> dict[str, PfspBounds]:
    """Best-known makespans and schedules (Zenodo record 4542886), keyed by name."""
    bounds: dict[str, PfspBounds] = {}
    with (data_dir / PFSP_BOUNDS_CSV).open(newline="") as f:
        for row in csv.DictReader(f):
            bounds[f"ta{int(row['Ta']):03d}"] = PfspBounds(
                lower=int(row["LB"]),
                upper=int(row["UB"]),
                optimal=row["Optimal"] == "1",
                permutation=np.array(row["Permutation"].split(), dtype=np.int64) - 1,
            )
    return bounds


@dataclass(frozen=True)
class JspBounds:
    lower: int
    upper: int
    optimal: bool


def jsp_bounds(data_dir: Path) -> dict[str, JspBounds]:
    """Best-known JSP bounds from JSPLIB's instances.json, keyed by name."""
    bounds: dict[str, JspBounds] = {}
    for entry in json.loads((data_dir / JSP_BOUNDS_JSON).read_text()):
        if entry.get("optimum") is not None:
            value = int(entry["optimum"])
            bounds[entry["name"]] = JspBounds(lower=value, upper=value, optimal=True)
        elif entry.get("bounds") is not None:
            bounds[entry["name"]] = JspBounds(
                lower=int(entry["bounds"]["lower"]),
                upper=int(entry["bounds"]["upper"]),
                optimal=False,
            )
        # ta71-ta80 carry neither field in JSPLIB; they stay out of the dict.
    return bounds
