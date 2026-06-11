from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from mosched.config import ExperimentConfig, load_config, load_seeds
from mosched.experiment.batch import expand_jobs
from mosched.experiment.runner import build_problem, max_evaluations, run_single

REPO_ROOT = Path(__file__).parent.parent.parent


def core_config() -> ExperimentConfig:
    return load_config(REPO_ROOT / "configs/pfsp/nsga2_core.yaml")


def test_core_configs_load_and_agree() -> None:
    configs = [load_config(p) for p in sorted((REPO_ROOT / "configs/pfsp").glob("*_core.yaml"))]
    assert {c.algorithm for c in configs} == {"moead", "mopso", "nsga2"}
    # Identical instance sets and budgets: the only difference is the algorithm.
    for cfg in configs[1:]:
        assert cfg.instances == configs[0].instances
        assert cfg.budget == configs[0].budget
        assert cfg.experiment == configs[0].experiment


def test_invalid_sdst_level_rejected() -> None:
    data = load_config(REPO_ROOT / "configs/pfsp/nsga2_core.yaml").model_dump()
    data["instances"]["sdst_level"] = 75
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(data)


def test_seeds_file() -> None:
    seeds = load_seeds(REPO_ROOT / "configs/seeds.yaml")
    assert len(seeds) == 30
    assert len(set(seeds)) == 30


def test_build_problem_applies_all_extensions(data_dir: Path) -> None:
    cfg = core_config()
    problem = build_problem(cfg, "ta001", data_dir)
    assert problem._due is not None and problem._has_setup
    assert problem._setup.shape == (5, 20, 20)
    assert problem._release.max() > 0
    # Release dates must be identical across calls (seeded by instance name).
    again = build_problem(cfg, "ta001", data_dir)
    assert np.array_equal(problem._release, again._release)
    assert max_evaluations(cfg, problem) == 200 * 20 * 5


def test_run_single_without_store(data_dir: Path) -> None:
    cfg = core_config().model_copy(deep=True)
    cfg.algorithm_params["pop_size"] = 12
    cfg.budget.max_fe_cap = 300
    result = run_single(cfg, "ta001", seed=5, data_dir=data_dir)
    assert result.evaluations >= 300
    assert len(result.objectives) >= 1


def test_expand_jobs_counts() -> None:
    paths = sorted((REPO_ROOT / "configs/pfsp").glob("*_core.yaml"))
    jobs = expand_jobs(paths, seeds=[1, 2])
    assert len(jobs) == 3 * 25 * 2
