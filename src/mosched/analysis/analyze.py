"""Post-hoc evaluation of an experiment: reference fronts, indicators, metrics.

Reads final fronts from the database, builds the per-instance reference
front (non-dominated union over all algorithms and seeds), fills
`run_summaries` and `reference_fronts`, computes per-generation indicators
from the Parquet artifacts, and returns the per-run indicator table.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sqlalchemy.orm import Session, sessionmaker

from mosched.experiment.db import models
from mosched.experiment.persistence import GENERATIONS_FILE
from mosched.indicators.reference import ReferenceFront, build_reference, evaluate_front


def _load_runs(session: Session, experiment: str) -> pd.DataFrame:
    rows = (
        session.query(
            models.Run.id,
            models.Run.seed,
            models.Run.artifact_dir,
            models.Instance.id.label("instance_id"),
            models.Instance.name.label("instance"),
            models.Experiment.id.label("experiment_id"),
            models.AlgorithmConfig.algorithm,
        )
        .join(models.Experiment, models.Run.experiment_id == models.Experiment.id)
        .join(models.Instance, models.Run.instance_id == models.Instance.id)
        .join(models.AlgorithmConfig, models.Run.config_id == models.AlgorithmConfig.id)
        .filter(models.Experiment.name == experiment, models.Run.status == "done")
        .all()
    )
    if not rows:
        raise ValueError(f"no completed runs found for experiment {experiment!r}")
    return pd.DataFrame(rows, columns=rows[0]._fields)


def _final_fronts(session: Session, run_ids: list[Any]) -> dict[Any, np.ndarray]:
    fronts: dict[Any, list[list[float]]] = {run_id: [] for run_id in run_ids}
    for sol in (
        session.query(models.ParetoSolution).filter(models.ParetoSolution.run_id.in_(run_ids)).all()
    ):
        fronts[sol.run_id].append(list(sol.objectives))
    return {rid: np.array(points) for rid, points in fronts.items() if points}


def _generation_metrics(
    session: Session, run_id: Any, artifact_dir: str, ref: ReferenceFront, stride: int
) -> None:
    path = Path(artifact_dir) / GENERATIONS_FILE
    if not path.exists():
        return
    frame = pq.read_table(path).to_pandas()  # type: ignore[no-untyped-call]
    generations = sorted(frame["generation"].unique())
    sampled = set(generations[::stride]) | {generations[-1]}
    session.query(models.GenerationMetric).filter_by(run_id=run_id).delete()
    for gen in sorted(sampled):
        block = frame[frame["generation"] == gen]
        front = block[["cmax", "tardiness", "tec"]].to_numpy()
        metrics = evaluate_front(front, ref)
        session.add(
            models.GenerationMetric(
                run_id=run_id,
                generation=int(gen),
                eval_count=int(block["eval_count"].iloc[0]),
                n_front=len(front),
                **metrics,
            )
        )


def algorithm_fronts(
    session_factory: sessionmaker[Session], experiment: str, instance: str
) -> dict[str, np.ndarray]:
    """Non-dominated union of final fronts per algorithm, for plotting."""
    from mosched.algorithms.common import nondominated_front

    with session_factory() as session:
        runs = _load_runs(session, experiment)
        runs = runs[runs["instance"] == instance]
        fronts = _final_fronts(session, runs["id"].tolist())
    return {
        str(algorithm): nondominated_front(
            np.vstack([fronts[rid] for rid in group["id"] if rid in fronts])
        )
        for algorithm, group in runs.groupby("algorithm")
    }


def analyze_experiment(
    session_factory: sessionmaker[Session],
    experiment: str,
    stride: int = 10,
    with_generations: bool = True,
) -> pd.DataFrame:
    """Fill summary tables and return per-run indicators (one row per run)."""
    records = []
    with session_factory() as session:
        runs = _load_runs(session, experiment)
        fronts = _final_fronts(session, runs["id"].tolist())

        for instance, group in runs.groupby("instance"):
            run_fronts = [fronts[rid] for rid in group["id"] if rid in fronts]
            ref = build_reference(run_fronts)
            session.merge(
                models.ReferenceFrontRecord(
                    experiment_id=int(group["experiment_id"].iloc[0]),
                    instance_id=int(group["instance_id"].iloc[0]),
                    points=ref.points.tolist(),
                    ideal=ref.ideal.tolist(),
                    nadir=ref.nadir.tolist(),
                )
            )
            for row in group.itertuples():
                if row.id not in fronts:
                    continue
                front = fronts[row.id]
                metrics = evaluate_front(front, ref)
                best = front.min(axis=0)
                session.merge(
                    models.RunSummary(
                        run_id=row.id,
                        front_size=len(front),
                        best_cmax=float(best[0]),
                        best_tardiness=float(best[1]),
                        best_tec=float(best[2]),
                        **metrics,
                    )
                )
                if with_generations:
                    _generation_metrics(session, row.id, str(row.artifact_dir), ref, stride)
                records.append(
                    {
                        "experiment": experiment,
                        "instance": instance,
                        "algorithm": row.algorithm,
                        "seed": row.seed,
                        "front_size": len(front),
                        **metrics,
                    }
                )
        session.commit()
    return pd.DataFrame(records)
