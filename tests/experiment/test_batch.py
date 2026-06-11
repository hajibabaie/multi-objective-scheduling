from pathlib import Path

import pytest

from mosched.experiment.batch import run_batch

TINY_CONFIG = """
experiment: batch-smoke
problem: pfsp
algorithm: nsga2
algorithm_params:
  pop_size: 10
instances:
  family: taillard
  names: [ta001]
budget:
  fe_per_op: 2
  max_fe_cap: 200
"""


@pytest.mark.slow
def test_batch_runs_on_process_pool(data_dir: Path, tmp_path: Path) -> None:
    config = tmp_path / "tiny.yaml"
    config.write_text(TINY_CONFIG)
    outcomes = run_batch(
        [config],
        seeds=[1, 2],
        data_dir=data_dir,
        artifact_root=tmp_path / "artifacts",
        db_url=None,
        workers=2,
    )
    assert len(outcomes) == 2
    assert all(not o.error for o in outcomes)
