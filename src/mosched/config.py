"""Experiment configuration: one YAML file per (algorithm, instance set) pair."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, field_validator, model_validator

from mosched.data.generators import SDST_LEVELS


class InstanceSpec(BaseModel):
    family: Literal["taillard", "jsplib"] = "taillard"
    names: list[str]
    # "duedates" = published DD_Ta* files (PFSP, ta001-ta110 only);
    # "generated" = Vallada formula on the instance's makespan lower bound.
    due_dates: Literal["duedates", "generated"] | None = None
    due_tf: float = 0.4  # tardiness factor T (generated due dates)
    due_rdd: float = 0.6  # due-date range R (generated due dates)
    sdst_level: int | None = None  # regenerated from Taillard seeds (PFSP)
    release_alpha: float | None = None  # seeded per instance, identical across runs

    @field_validator("sdst_level")
    @classmethod
    def _known_level(cls, v: int | None) -> int | None:
        if v is not None and v not in SDST_LEVELS:
            raise ValueError(f"sdst_level must be one of {sorted(SDST_LEVELS)}")
        return v


class BudgetSpec(BaseModel):
    fe_per_op: int = 200  # max_fe = min(cap, fe_per_op * n_jobs * n_machines)
    max_fe_cap: int = 200_000


class EnergySpec(BaseModel):
    speeds: list[float] = [0.8, 1.0, 1.2]
    factors: list[float] = [0.6, 1.0, 1.5]
    power_kw: float = 60.0
    idle_factor: float = 0.05


class ExperimentConfig(BaseModel):
    experiment: str
    problem: Literal["pfsp", "jsp"]
    algorithm: Literal["nsga2", "moead", "mopso"]
    algorithm_params: dict[str, Any] = {}
    instances: InstanceSpec
    budget: BudgetSpec = BudgetSpec()
    energy: EnergySpec = EnergySpec()

    @model_validator(mode="after")
    def _consistent_problem(self) -> "ExperimentConfig":
        if self.problem == "jsp" and self.instances.due_dates == "duedates":
            raise ValueError("the published due-date files exist only for the PFSP")
        if self.problem == "jsp" and self.instances.sdst_level is not None:
            raise ValueError("SDST extensions exist only for the PFSP")
        return self


def load_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text()))


def load_seeds(path: Path) -> list[int]:
    seeds: list[int] = yaml.safe_load(path.read_text())["seeds"]
    return seeds
