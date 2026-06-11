"""Run persistence: light DB writes during runs, Parquet for per-generation fronts."""

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from mosched.algorithms.base import RunResult
from mosched.algorithms.common import FloatArray
from mosched.data import schemas
from mosched.experiment.db import models

GENERATIONS_FILE = "generations.parquet"


def params_hash(params: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()


@dataclass
class RunHandle:
    run_id: uuid.UUID
    artifact_dir: Path
    generations: list[int] = field(default_factory=list)
    eval_counts: list[int] = field(default_factory=list)
    fronts: list[FloatArray] = field(default_factory=list)

    def record_generation(self, generation: int, eval_count: int, front: FloatArray) -> None:
        self.generations.append(generation)
        self.eval_counts.append(eval_count)
        self.fronts.append(front)


class RunStore:
    def __init__(self, session_factory: sessionmaker[Session], artifact_root: Path) -> None:
        self._sessions = session_factory
        self._artifact_root = artifact_root

    def _get_or_create(
        self, model: type[Any], lookup: dict[str, Any], extra: dict[str, Any]
    ) -> int:
        # Concurrent batch workers may insert the same row; the unique
        # constraint plus retry makes this race-safe.
        with self._sessions() as session:
            row = session.query(model).filter_by(**lookup).one_or_none()
            if row is None:
                row = model(**lookup, **extra)
                session.add(row)
                try:
                    session.commit()
                except IntegrityError:
                    session.rollback()
                    row = session.query(model).filter_by(**lookup).one()
            return int(row.id)

    def ensure_experiment(self, name: str, description: str = "") -> int:
        return self._get_or_create(models.Experiment, {"name": name}, {"description": description})

    def ensure_instance(
        self, instance: schemas.Instance, family: str, params: dict[str, Any]
    ) -> int:
        return self._get_or_create(
            models.Instance,
            {"name": instance.name},
            {
                "problem": instance.problem,
                "family": family,
                "n_jobs": instance.n_jobs,
                "n_machines": instance.n_machines,
                "params": params,
            },
        )

    def ensure_config(self, algorithm: str, params: dict[str, Any]) -> int:
        return self._get_or_create(
            models.AlgorithmConfig,
            {"params_hash": params_hash({"algorithm": algorithm, **params})},
            {"algorithm": algorithm, "params": params},
        )

    def completed_run_exists(
        self, experiment: str, instance_name: str, algorithm: str, params: dict[str, Any], seed: int
    ) -> bool:
        """True if a finished run with this exact identity is already stored."""
        digest = params_hash({"algorithm": algorithm, **params})
        with self._sessions() as session:
            row = (
                session.query(models.Run.id)
                .join(models.Experiment, models.Run.experiment_id == models.Experiment.id)
                .join(models.Instance, models.Run.instance_id == models.Instance.id)
                .join(models.AlgorithmConfig, models.Run.config_id == models.AlgorithmConfig.id)
                .filter(
                    models.Experiment.name == experiment,
                    models.Instance.name == instance_name,
                    models.AlgorithmConfig.params_hash == digest,
                    models.Run.seed == seed,
                    models.Run.status == "done",
                )
                .first()
            )
            return row is not None

    def start_run(
        self,
        experiment_id: int,
        instance_id: int,
        config_id: int,
        seed: int,
        fe_budget: int,
        git_commit: str,
    ) -> RunHandle:
        run_id = uuid.uuid4()
        artifact_dir = self._artifact_root / str(run_id)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        with self._sessions() as session:
            session.add(
                models.Run(
                    id=run_id,
                    experiment_id=experiment_id,
                    instance_id=instance_id,
                    config_id=config_id,
                    seed=seed,
                    fe_budget=fe_budget,
                    git_commit=git_commit,
                    artifact_dir=str(artifact_dir),
                )
            )
            session.commit()
        return RunHandle(run_id=run_id, artifact_dir=artifact_dir)

    def finish_run(self, handle: RunHandle, result: RunResult, status: str = "done") -> None:
        self._write_generations(handle)
        with self._sessions() as session:
            for idx, (solution, objs) in enumerate(
                zip(result.solutions, result.objectives, strict=True)
            ):
                session.add(
                    models.ParetoSolution(
                        run_id=handle.run_id,
                        solution_idx=idx,
                        objectives=objs.tolist(),
                        variables={
                            "permutation": solution.permutation.tolist(),
                            "levels": solution.levels.tolist(),
                        },
                    )
                )
            run = session.get(models.Run, handle.run_id)
            assert run is not None
            run.status = status
            run.finished_at = datetime.now(UTC)
            session.commit()

    def _write_generations(self, handle: RunHandle) -> None:
        if not handle.fronts:
            return
        sizes = [len(front) for front in handle.fronts]
        stacked = np.vstack(handle.fronts)
        table = pa.table(
            {
                "generation": np.repeat(handle.generations, sizes),
                "eval_count": np.repeat(handle.eval_counts, sizes),
                "cmax": stacked[:, 0],
                "tardiness": stacked[:, 1],
                "tec": stacked[:, 2],
            }
        )
        pq.write_table(table, handle.artifact_dir / GENERATIONS_FILE)  # type: ignore[no-untyped-call]
