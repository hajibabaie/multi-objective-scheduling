"""Command-line interface."""

from pathlib import Path

import numpy as np
import typer

from mosched import __version__

app = typer.Typer(
    help="Multi-objective flow-shop and job-shop scheduling experiments.",
    no_args_is_help=True,
)
db_app = typer.Typer(help="Database schema management.")
app.add_typer(db_app, name="db")

DATA_DIR_OPT = typer.Option(Path("data"), help="Repository data directory.")
ARTIFACTS_OPT = typer.Option(Path("results/artifacts"), help="Run artifact directory.")


def _store(no_db: bool, artifact_root: Path):  # type: ignore[no-untyped-def]
    if no_db:
        return None
    from mosched.experiment.db.session import make_engine, make_session_factory
    from mosched.experiment.persistence import RunStore

    return RunStore(make_session_factory(make_engine()), artifact_root)


@app.callback()
def main() -> None:
    """Multi-objective flow-shop and job-shop scheduling experiments."""


@app.command()
def version() -> None:
    """Print the mosched version."""
    typer.echo(__version__)


@app.command(name="fetch-data")
def fetch_data(
    dataset: str = typer.Option("all", help="taillard | bounds | duedates | all"),
    data_dir: Path = DATA_DIR_OPT,
) -> None:
    """Re-download vendored datasets from their published sources."""
    from mosched.data.fetch import FETCHERS
    from mosched.data.registry import write_registry

    names = list(FETCHERS) if dataset == "all" else [dataset]
    for name in names:
        typer.echo(f"fetching {name} ...")
        FETCHERS[name](data_dir)
    write_registry(data_dir)
    typer.echo("registry.json rebuilt")


@app.command(name="validate-data")
def validate_data(data_dir: Path = DATA_DIR_OPT) -> None:
    """Verify checksums and reproduce a published optimum as a decoder check."""
    from mosched.data.registry import load_pfsp, pfsp_bounds, verify_registry
    from mosched.problem.energy import EnergyModel
    from mosched.problem.pfsp import PfspProblem

    issues = verify_registry(data_dir)
    for issue in issues:
        typer.echo(f"ERROR {issue}")
    if issues:
        raise typer.Exit(1)

    bounds = pfsp_bounds(data_dir)
    problem = PfspProblem(load_pfsp(data_dir, "ta001"), EnergyModel())
    levels = np.full((20, 5), problem.baseline_level, dtype=np.int64)
    cmax = problem.evaluate(bounds["ta001"].permutation, levels)[0]
    if cmax != bounds["ta001"].upper:
        typer.echo(f"ERROR ta001 golden decode: {cmax} != {bounds['ta001'].upper}")
        raise typer.Exit(1)
    typer.echo("all checksums match; ta001 optimal schedule reproduces Cmax=1278")


@db_app.command()
def upgrade() -> None:
    """Apply Alembic migrations up to head."""
    from alembic import command
    from alembic.config import Config

    command.upgrade(Config("alembic.ini"), "head")


@app.command()
def run(
    config: Path = typer.Option(..., help="Experiment YAML."),
    seed: int = typer.Option(42),
    instance: str = typer.Option("", help="Single instance name; default: all in config."),
    no_db: bool = typer.Option(False, help="Skip database persistence."),
    data_dir: Path = DATA_DIR_OPT,
    artifact_root: Path = ARTIFACTS_OPT,
) -> None:
    """Run one seed of an experiment config."""
    from mosched.config import load_config
    from mosched.experiment.runner import run_single

    cfg = load_config(config)
    store = _store(no_db, artifact_root)
    for name in [instance] if instance else cfg.instances.names:
        result = run_single(cfg, name, seed, data_dir, store)
        best = result.objectives.min(axis=0)
        typer.echo(
            f"{cfg.algorithm} {name} seed={seed}: front={len(result.objectives)}"
            f" best Cmax={best[0]:.0f} TT={best[1]:.0f} TEC={best[2]:.1f}"
            f" ({result.evaluations} evals, {result.generations} generations)"
        )


@app.command()
def analyze(
    experiment: str = typer.Option(..., help="Experiment name to evaluate."),
    out: Path = typer.Option(Path("results/analysis"), help="Output directory."),
    stride: int = typer.Option(10, help="Sample every n-th generation for metrics."),
    no_generations: bool = typer.Option(False, help="Skip per-generation metrics."),
) -> None:
    """Build reference fronts, compute indicators, run statistics, emit tables/plots."""
    from mosched.analysis.analyze import algorithm_fronts, analyze_experiment
    from mosched.analysis.plots import cd_diagram, indicator_boxplots, pareto_projections
    from mosched.analysis.stats import INDICATORS, friedman_test, pairwise_per_instance
    from mosched.analysis.tables import friedman_table, median_iqr_table
    from mosched.experiment.db.session import make_engine, make_session_factory

    session_factory = make_session_factory(make_engine())
    runs = analyze_experiment(
        session_factory, experiment, stride=stride, with_generations=not no_generations
    )
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "indicators.csv", index=False)
    typer.echo(f"{len(runs)} runs analyzed; indicators.csv written")

    friedman_results = {}
    for indicator, minimize in INDICATORS.items():
        means = runs.pivot_table(
            index="instance", columns="algorithm", values=indicator, aggfunc="mean"
        )
        (out / f"median_{indicator}.tex").write_text(median_iqr_table(runs, indicator))
        if means.shape[1] >= 2:
            pairwise_per_instance(runs, indicator).to_csv(
                out / f"pairwise_{indicator}.csv", index=False
            )
        if means.shape[1] >= 3 and len(means) >= 3:
            result = friedman_test(means, minimize)
            friedman_results[indicator] = result
            result.posthoc.to_csv(out / f"posthoc_{indicator}.csv")
            cd_diagram(result, indicator, out)
            ranks = ", ".join(f"{a}={r:.2f}" for a, r in result.mean_ranks.items())
            typer.echo(f"{indicator}: Friedman p={result.p_value:.2e}; mean ranks {ranks}")
    if friedman_results:
        (out / "friedman.tex").write_text(friedman_table(friedman_results))

    indicator_boxplots(runs, out)
    instances = sorted(runs["instance"].unique())
    classes: dict[int, str] = {}
    for name in instances:
        classes.setdefault((int(name.removeprefix("ta")) - 1) // 10, name)
    for name in classes.values():
        pareto_projections(algorithm_fronts(session_factory, experiment, name), name, out)
    typer.echo(f"tables and figures written to {out}")


@app.command()
def batch(
    config_dir: Path = typer.Option(..., help="Directory of experiment YAMLs to run."),
    seeds_file: Path = typer.Option(Path("configs/seeds.yaml")),
    reps: int = typer.Option(0, help="Use only the first N seeds (0 = all)."),
    workers: int = typer.Option(0, help="Worker processes (0 = CPU count - 1)."),
    no_db: bool = typer.Option(False),
    data_dir: Path = DATA_DIR_OPT,
    artifact_root: Path = ARTIFACTS_OPT,
) -> None:
    """Run a full campaign: every config x instance x seed on a process pool."""
    from mosched.config import load_seeds
    from mosched.experiment.batch import run_batch
    from mosched.experiment.db.session import database_url

    seeds = load_seeds(seeds_file)
    if reps:
        seeds = seeds[:reps]
    outcomes = run_batch(
        sorted(config_dir.glob("*.yaml")),
        seeds,
        data_dir,
        artifact_root,
        db_url=None if no_db else database_url(),
        workers=workers or None,
    )
    failures = [o for o in outcomes if o.error]
    typer.echo(f"{len(outcomes) - len(failures)}/{len(outcomes)} runs completed")
    if failures:
        raise typer.Exit(1)
