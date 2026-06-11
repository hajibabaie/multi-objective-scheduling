"""Parallel batch execution: (config x instance x seed) on a process pool."""

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from mosched.config import load_config
from mosched.experiment.db.session import make_engine, make_session_factory
from mosched.experiment.persistence import RunStore


@dataclass(frozen=True)
class Job:
    config_path: Path
    instance: str
    seed: int


@dataclass(frozen=True)
class JobOutcome:
    job: Job
    error: str = ""
    skipped: bool = False


def expand_jobs(config_paths: list[Path], seeds: list[int]) -> list[Job]:
    return [
        Job(path, instance, seed)
        for path in config_paths
        for instance in load_config(path).instances.names
        for seed in seeds
    ]


# One engine per worker process. A per-job engine leaks pooled connections
# until PostgreSQL refuses new clients.
_STORES: dict[str, RunStore] = {}


def _worker_store(db_url: str, artifact_root: Path) -> RunStore:
    store = _STORES.get(db_url)
    if store is None:
        store = RunStore(make_session_factory(make_engine(db_url)), artifact_root)
        _STORES[db_url] = store
    return store


def _execute(job: Job, data_dir: Path, artifact_root: Path, db_url: str | None) -> JobOutcome:
    from mosched.experiment.runner import run_single

    try:
        cfg = load_config(job.config_path)
        store = None
        if db_url is not None:
            store = _worker_store(db_url, artifact_root)
            if store.completed_run_exists(
                cfg.experiment, job.instance, cfg.algorithm, cfg.algorithm_params, job.seed
            ):
                return JobOutcome(job, skipped=True)
        run_single(cfg, job.instance, job.seed, data_dir, store)
        return JobOutcome(job)
    except Exception as exc:  # surface worker failures to the caller
        return JobOutcome(job, error=f"{type(exc).__name__}: {exc}")


def run_batch(
    config_paths: list[Path],
    seeds: list[int],
    data_dir: Path,
    artifact_root: Path,
    db_url: str | None,
    workers: int | None = None,
) -> list[JobOutcome]:
    jobs = expand_jobs(config_paths, seeds)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    outcomes = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_execute, job, data_dir, artifact_root, db_url): job for job in jobs}
        for done, future in enumerate(as_completed(futures), start=1):
            outcome = future.result()
            if outcome.error:
                status = f"FAILED ({outcome.error})"
            else:
                status = "skipped (already done)" if outcome.skipped else "done"
            print(
                f"[{done}/{len(jobs)}] {outcome.job.config_path.stem}"
                f" {outcome.job.instance} seed={outcome.job.seed}: {status}",
                flush=True,
            )
            outcomes.append(outcome)
    return outcomes
