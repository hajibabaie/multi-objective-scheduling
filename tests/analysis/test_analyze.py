"""End-to-end analysis test against PostgreSQL (skipped without DATABASE_URL)."""

import os
import uuid
from pathlib import Path

import pytest
import yaml

from mosched.analysis.analyze import algorithm_fronts, analyze_experiment
from mosched.analysis.plots import indicator_boxplots, pareto_projections
from mosched.config import ExperimentConfig
from mosched.experiment.db import models
from mosched.experiment.runner import run_single

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif("DATABASE_URL" not in os.environ, reason="DATABASE_URL not set"),
]

TINY = """
experiment: PLACEHOLDER
problem: pfsp
algorithm: nsga2
algorithm_params: {pop_size: 10}
instances:
  family: taillard
  names: [ta001, ta002]
  due_dates: duedates
budget: {fe_per_op: 2, max_fe_cap: 200}
"""


@pytest.fixture(scope="module")
def session_factory():  # type: ignore[no-untyped-def]
    from alembic import command
    from alembic.config import Config

    from mosched.experiment.db.session import make_engine, make_session_factory

    repo_root = Path(__file__).parent.parent.parent
    command.upgrade(Config(str(repo_root / "alembic.ini")), "head")
    return make_session_factory(make_engine())


def test_analyze_fills_summaries_and_metrics(
    session_factory, data_dir: Path, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    from mosched.experiment.persistence import RunStore

    experiment = f"an-{uuid.uuid4().hex[:8]}"
    store = RunStore(session_factory, artifact_root=tmp_path)
    for algorithm in ("nsga2", "mopso"):
        cfg = ExperimentConfig.model_validate(
            {
                **yaml.safe_load(TINY),
                "experiment": experiment,
                "algorithm": algorithm,
                "algorithm_params": {},
            }
        )
        for seed in (1, 2):
            for name in cfg.instances.names:
                run_single(cfg, name, seed, data_dir, store)

    runs = analyze_experiment(session_factory, experiment, stride=5)
    assert len(runs) == 2 * 2 * 2  # algorithms x seeds x instances
    assert {"hypervolume", "igd", "igd_plus", "epsilon"} <= set(runs.columns)
    assert (runs["hypervolume"] >= 0).all()

    with session_factory() as session:
        assert (
            session.query(models.RunSummary)
            .join(models.Run, models.RunSummary.run_id == models.Run.id)
            .join(models.Experiment, models.Run.experiment_id == models.Experiment.id)
            .filter(models.Experiment.name == experiment)
            .count()
            == 8
        )
        n_gen_rows = (
            session.query(models.GenerationMetric)
            .join(models.Run, models.GenerationMetric.run_id == models.Run.id)
            .join(models.Experiment, models.Run.experiment_id == models.Experiment.id)
            .filter(models.Experiment.name == experiment)
            .count()
        )
        assert n_gen_rows > 0

    # Re-analysis is idempotent (merge semantics).
    again = analyze_experiment(session_factory, experiment, with_generations=False)
    assert len(again) == 8

    fronts = algorithm_fronts(session_factory, experiment, "ta001")
    assert set(fronts) == {"nsga2", "mopso"}
    assert indicator_boxplots(runs, tmp_path).exists()
    assert pareto_projections(fronts, "ta001", tmp_path).exists()
