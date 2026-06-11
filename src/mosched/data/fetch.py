"""Re-download vendored datasets from their published sources.

The repository ships all data under ``data/raw``; this module exists to
rebuild that directory from scratch. Sources:

- Taillard PFSP instances: GitHub mirror of E. Taillard's 1993 benchmark
  (arnaud-m/pisco).
- Best-known PFSP makespans and schedules: Zenodo record 4542886.
- Due-date extensions (Taillard_DueDates): Ruiz research group archive,
  via the Internet Archive Wayback Machine.

If a source is unreachable, the SDST and due-date sets can instead be
regenerated bit-exactly with `mosched.data.generators`.
"""

import tempfile
import urllib.request
from pathlib import Path

PISCO_RAW = (
    "https://raw.githubusercontent.com/arnaud-m/pisco/master/"
    "pisco-shop/src/main/benchmarks/instances/flow-shop/taillard"
)
ZENODO_BOUNDS = "https://zenodo.org/records/4542886/files/Taillard_UB_Schedules.csv?download=1"
WAYBACK_DUEDATES = (
    "https://web.archive.org/web/20091221120709id_/http://soa.iti.es/files/Taillard_DueDates.7z"
)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        dest.write_bytes(response.read())


def fetch_pfsp_taillard(data_dir: Path) -> None:
    for i in range(1, 121):
        name = f"ta{i:03d}.txt"
        _download(f"{PISCO_RAW}/{name}", data_dir / "raw/pfsp/taillard" / name)


def fetch_pfsp_bounds(data_dir: Path) -> None:
    _download(ZENODO_BOUNDS, data_dir / "raw/pfsp/bounds/Taillard_UB_Schedules.csv")


def fetch_pfsp_duedates(data_dir: Path) -> None:
    import py7zr

    dest = data_dir / "raw/pfsp/duedates"
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "Taillard_DueDates.7z"
        _download(WAYBACK_DUEDATES, archive)
        with py7zr.SevenZipFile(archive) as z:
            z.extractall(dest)


FETCHERS = {
    "taillard": fetch_pfsp_taillard,
    "bounds": fetch_pfsp_bounds,
    "duedates": fetch_pfsp_duedates,
}
