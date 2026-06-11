from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from mosched.config import ExperimentConfig, load_config
from mosched.experiment.runner import build_problem, run_single
from mosched.problem.jsp import JspProblem

REPO_ROOT = Path(__file__).parent.parent.parent


def test_jsp_core_configs_load_and_agree() -> None:
    configs = [load_config(p) for p in sorted((REPO_ROOT / "configs/jsp").glob("*_core.yaml"))]
    assert {c.algorithm for c in configs} == {"moead", "mopso", "nsga2"}
    for cfg in configs[1:]:
        assert cfg.instances == configs[0].instances
        assert cfg.budget == configs[0].budget


def test_jsp_rejects_pfsp_only_extensions() -> None:
    data = load_config(REPO_ROOT / "configs/jsp/nsga2_core.yaml").model_dump()
    data["instances"]["sdst_level"] = 50
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(data)


def test_build_jsp_problem_with_generated_extensions(data_dir: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs/jsp/nsga2_core.yaml")
    problem = build_problem(cfg, "ta01", data_dir)
    assert isinstance(problem, JspProblem)
    assert problem._due.max() < 10**9  # generated, not the "no due dates" sentinel
    assert problem._release.max() > 0
    again = build_problem(cfg, "ta01", data_dir)
    assert np.array_equal(problem._due, again._due)
    assert np.array_equal(problem._release, again._release)


def test_jsp_run_single_smoke(data_dir: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs/jsp/nsga2_core.yaml").model_copy(deep=True)
    cfg.instances.names = ["ta01"]
    cfg.algorithm_params["pop_size"] = 12
    cfg.budget.max_fe_cap = 300
    result = run_single(cfg, "ta01", seed=3, data_dir=data_dir)
    assert result.evaluations >= 300
    assert len(result.objectives) >= 1
    seq = result.solutions[0].permutation
    assert np.bincount(seq, minlength=15).tolist() == [15] * 15
