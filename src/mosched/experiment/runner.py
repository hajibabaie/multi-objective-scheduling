"""Build problems from config and execute single tracked runs."""

import dataclasses
import subprocess
import zlib
from pathlib import Path

import numpy as np

from mosched.algorithms.base import Algorithm, RunResult
from mosched.algorithms.moead import Moead, MoeadConfig
from mosched.algorithms.mopso import Mopso, MopsoConfig
from mosched.algorithms.nsga2 import Nsga2, Nsga2Config
from mosched.config import ExperimentConfig
from mosched.data.generators import (
    due_dates,
    jsp_lower_bound,
    pfsp_lower_bound,
    release_dates,
    sdst_matrices,
)
from mosched.data.registry import load_jsp, load_pfsp
from mosched.experiment.persistence import RunStore
from mosched.problem.base import Problem
from mosched.problem.energy import EnergyModel
from mosched.problem.jsp import JspProblem
from mosched.problem.pfsp import PfspProblem

ALGORITHMS = {
    "nsga2": (Nsga2, Nsga2Config),
    "moead": (Moead, MoeadConfig),
    "mopso": (Mopso, MopsoConfig),
}


def _instance_rng(name: str, tag: str) -> np.random.Generator:
    """Seeded by instance name + parameters: every algorithm, run, and seed
    sees identical generated data."""
    return np.random.default_rng(zlib.crc32(f"{name}-{tag}".encode()))


def build_problem(cfg: ExperimentConfig, name: str, data_dir: Path) -> Problem:
    spec = cfg.instances
    instance = load_jsp(data_dir, name) if cfg.problem == "jsp" else load_pfsp(data_dir, name)

    if spec.due_dates == "duedates":
        dd = load_pfsp(data_dir, f"DD_Ta{name.removeprefix('ta')}", family="duedates")
        instance = dataclasses.replace(instance, due=dd.due, weights=dd.weights)
    elif spec.due_dates == "generated":
        bound = (
            jsp_lower_bound(instance.proc_times, instance.machine_order)
            if instance.machine_order is not None
            else pfsp_lower_bound(instance.proc_times)
        )
        rng = _instance_rng(name, f"d{spec.due_tf}-{spec.due_rdd}")
        instance = dataclasses.replace(
            instance, due=due_dates(bound, spec.due_tf, spec.due_rdd, instance.n_jobs, rng)
        )
    if spec.sdst_level is not None:
        instance = dataclasses.replace(instance, setup=sdst_matrices(name, spec.sdst_level))
    if spec.release_alpha is not None:
        rng = _instance_rng(name, f"r{spec.release_alpha}")
        instance = dataclasses.replace(
            instance, release=release_dates(instance.proc_times, spec.release_alpha, rng)
        )
    energy = EnergyModel(
        speeds=tuple(cfg.energy.speeds),
        factors=tuple(cfg.energy.factors),
        power_kw=cfg.energy.power_kw,
        idle_factor=cfg.energy.idle_factor,
    )
    if cfg.problem == "jsp":
        return JspProblem(instance, energy)
    return PfspProblem(instance, energy)


def make_algorithm(cfg: ExperimentConfig) -> Algorithm:
    algorithm_cls, config_cls = ALGORITHMS[cfg.algorithm]
    algorithm: Algorithm = algorithm_cls(config_cls(**cfg.algorithm_params))
    return algorithm


def max_evaluations(cfg: ExperimentConfig, problem: Problem) -> int:
    return min(cfg.budget.max_fe_cap, cfg.budget.fe_per_op * problem.n_jobs * problem.n_machines)


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def run_single(
    cfg: ExperimentConfig,
    instance_name: str,
    seed: int,
    data_dir: Path,
    store: RunStore | None = None,
) -> RunResult:
    """One (algorithm, instance, seed) run, optionally persisted."""
    problem = build_problem(cfg, instance_name, data_dir)
    algorithm = make_algorithm(cfg)
    budget = max_evaluations(cfg, problem)
    rng = np.random.default_rng(seed)

    if store is None:
        return algorithm.run(problem, rng, budget)

    spec = cfg.instances
    base = (
        load_jsp(data_dir, instance_name)
        if cfg.problem == "jsp"
        else load_pfsp(data_dir, instance_name)
    )
    experiment_id = store.ensure_experiment(cfg.experiment)
    instance_id = store.ensure_instance(
        base,
        family=spec.family,
        params={
            "due_dates": spec.due_dates,
            "due_tf": spec.due_tf,
            "due_rdd": spec.due_rdd,
            "sdst_level": spec.sdst_level,
            "release_alpha": spec.release_alpha,
        },
    )
    config_id = store.ensure_config(cfg.algorithm, cfg.algorithm_params)
    handle = store.start_run(experiment_id, instance_id, config_id, seed, budget, git_commit())
    try:
        result = algorithm.run(problem, rng, budget, on_generation=handle.record_generation)
    except Exception:
        store.finish_run(
            handle,
            RunResult(solutions=[], objectives=np.empty((0, 3)), evaluations=0, generations=0),
            status="failed",
        )
        raise
    store.finish_run(handle, result)
    return result
