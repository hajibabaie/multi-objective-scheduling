"""End-to-end persistence test against a real PostgreSQL (skipped without DATABASE_URL)."""

import os
import uuid
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from alembic import command
from alembic.config import Config

from mosched.algorithms.nsga2 import Nsga2, Nsga2Config
from mosched.data.parsers import parse_pair_pfsp
from mosched.experiment.db import models
from mosched.experiment.persistence import GENERATIONS_FILE, RunStore
from mosched.problem.energy import EnergyModel
from mosched.problem.pfsp import PfspProblem

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif("DATABASE_URL" not in os.environ, reason="DATABASE_URL not set"),
]

REPO_ROOT = Path(__file__).parent.parent.parent


@pytest.fixture(scope="module")
def session_factory():  # type: ignore[no-untyped-def]
    from mosched.experiment.db.session import make_engine, make_session_factory

    command.upgrade(Config(str(REPO_ROOT / "alembic.ini")), "head")
    return make_session_factory(make_engine())


def test_full_run_is_persisted(session_factory, data_dir: Path, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    inst = parse_pair_pfsp(data_dir / "raw/pfsp/duedates/DD_Ta001.txt")
    problem = PfspProblem(inst, EnergyModel())
    store = RunStore(session_factory, artifact_root=tmp_path)

    experiment_id = store.ensure_experiment(f"it-{uuid.uuid4().hex[:8]}")
    instance_id = store.ensure_instance(inst, family="duedates", params={})
    config_id = store.ensure_config("nsga2", {"pop_size": 10})
    assert store.ensure_config("nsga2", {"pop_size": 10}) == config_id  # idempotent

    handle = store.start_run(
        experiment_id, instance_id, config_id, seed=1, fe_budget=200, git_commit="test"
    )
    result = Nsga2(Nsga2Config(pop_size=10)).run(
        problem,
        np.random.default_rng(1),
        max_evals=200,
        on_generation=handle.record_generation,
    )
    store.finish_run(handle, result)

    with session_factory() as session:
        run = session.get(models.Run, handle.run_id)
        assert run is not None
        assert run.status == "done"
        assert run.finished_at is not None
        n_solutions = session.query(models.ParetoSolution).filter_by(run_id=handle.run_id).count()
        assert n_solutions == len(result.objectives)
        sol = session.query(models.ParetoSolution).filter_by(run_id=handle.run_id).first()
        assert sol is not None
        assert sorted(sol.variables["permutation"]) == list(range(20))

    table = pq.read_table(handle.artifact_dir / GENERATIONS_FILE)
    assert table.num_rows >= result.generations
    assert set(table.column_names) == {"generation", "eval_count", "cmax", "tardiness", "tec"}
