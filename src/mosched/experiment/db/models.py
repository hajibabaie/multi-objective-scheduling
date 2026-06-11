"""Experiment-tracking schema (SQLAlchemy 2.0 typed declarative).

Write path during a run is light: a `runs` row at start, the final front into
`pareto_solutions` at the end; per-generation fronts go to a Parquet artifact
referenced by `runs.artifact_dir`. The `analyze` step later builds
`reference_fronts` and fills `generation_metrics` and `run_summaries`.
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, ForeignKey, MetaData, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

JSONType = JSON().with_variant(JSONB(), "postgresql")

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map = {dict[str, Any]: JSONType, list[Any]: JSONType}


class Instance(Base):
    __tablename__ = "instances"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(unique=True)
    problem: Mapped[str]
    family: Mapped[str]
    n_jobs: Mapped[int]
    n_machines: Mapped[int]
    params: Mapped[dict[str, Any]]  # extensions: due-date source, SDST level, alpha, ...
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class AlgorithmConfig(Base):
    __tablename__ = "algorithm_configs"

    id: Mapped[int] = mapped_column(primary_key=True)
    algorithm: Mapped[str]
    params: Mapped[dict[str, Any]]
    params_hash: Mapped[str] = mapped_column(unique=True)


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(unique=True)
    description: Mapped[str] = mapped_column(default="")
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id"))
    instance_id: Mapped[int] = mapped_column(ForeignKey("instances.id"))
    config_id: Mapped[int] = mapped_column(ForeignKey("algorithm_configs.id"))
    seed: Mapped[int]
    status: Mapped[str] = mapped_column(default="running")
    git_commit: Mapped[str] = mapped_column(default="")
    fe_budget: Mapped[int]
    artifact_dir: Mapped[str]
    started_at: Mapped[datetime] = mapped_column(server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(default=None)

    __table_args__ = (UniqueConstraint("experiment_id", "instance_id", "config_id", "seed"),)


class ParetoSolution(Base):
    __tablename__ = "pareto_solutions"

    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    solution_idx: Mapped[int] = mapped_column(primary_key=True)
    objectives: Mapped[list[Any]]  # [cmax, total_tardiness, tec]
    variables: Mapped[dict[str, Any]]  # {"permutation": [...], "levels": [[...]]}


class ReferenceFrontRecord(Base):
    __tablename__ = "reference_fronts"

    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id"), primary_key=True)
    instance_id: Mapped[int] = mapped_column(ForeignKey("instances.id"), primary_key=True)
    points: Mapped[list[Any]]
    ideal: Mapped[list[Any]]
    nadir: Mapped[list[Any]]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class GenerationMetric(Base):
    __tablename__ = "generation_metrics"

    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    generation: Mapped[int] = mapped_column(primary_key=True)
    eval_count: Mapped[int]
    n_front: Mapped[int]
    hypervolume: Mapped[float]
    igd: Mapped[float]
    igd_plus: Mapped[float]
    epsilon: Mapped[float]


class RunSummary(Base):
    __tablename__ = "run_summaries"

    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    front_size: Mapped[int]
    hypervolume: Mapped[float]
    igd: Mapped[float]
    igd_plus: Mapped[float]
    epsilon: Mapped[float]
    best_cmax: Mapped[float]
    best_tardiness: Mapped[float]
    best_tec: Mapped[float]
