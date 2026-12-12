"""Command-line interface: ``uv run expsys ...`` (run from the repository root)."""

import logging
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from experimental_system.agents.scientist import scientist_system_prompt
from experimental_system.app import knowledge_pack, run_task, scenario_task
from experimental_system.config import ConfigError, Settings
from experimental_system.devices import RegistryError, YamlDeviceRegistry
from experimental_system.devices.lab_export import (
    EXPORT_PATH,
    export_sha256,
    export_text,
    write_export,
)
from experimental_system.experiment_types import ExperimentTypeError
from experimental_system.knowledge.cards import KnowledgePackError
from experimental_system.orchestrator.report import write_final_report
from experimental_system.scenarios import ScenarioError, list_scenarios, load_scenario
from experimental_system.schemas.devices import DeviceCommand
from experimental_system.schemas.state import ExperimentState
from experimental_system.schemas.task import TaskRequest
from experimental_system.storage.run_store import RunStore, StorageError, read_jsonl

app = typer.Typer(
    help="Agentic Experimental System: autonomous experiments in simulation or on the lab.",
    no_args_is_help=True,
    add_completion=False,
)


class LLMChoice(StrEnum):
    fake = "fake"
    openrouter = "openrouter"


class BackendChoice(StrEnum):
    simulation = "simulation"
    lab = "lab"


def _settings() -> Settings:
    settings = Settings()
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s: %(message)s")
    return settings


def _fail(message: str) -> typer.Exit:
    typer.secho(f"Ошибка: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=1)


@app.command()
def knowledge(
    full: Annotated[
        bool, typer.Option("--full", help="Print the Scientist's whole system prompt")
    ] = False,
) -> None:
    """Print the knowledge pack exactly as the Scientist sees it (for human review)."""
    settings = _settings()
    try:
        pack = knowledge_pack(settings)
    except KnowledgePackError as exc:
        raise _fail(str(exc)) from exc
    # Same functions as the Scientist uses: byte-for-byte the text in its system prompt.
    typer.echo(scientist_system_prompt(pack) if full else pack.text, nl=False)


@app.command("lab-registry")
def lab_registry(
    check: Annotated[
        bool, typer.Option("--check", help="Only check that the exported file is current")
    ] = False,
) -> None:
    """Export the lab registry (lab.yaml) to the JSON file the lab executor reads."""
    settings = _settings()
    try:
        registry = YamlDeviceRegistry.from_file(settings.lab_registry_path)
    except (RegistryError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    text = export_text(registry, settings.lab_registry_path.as_posix())
    target = settings.lab_executor_dir / EXPORT_PATH
    digest = export_sha256(text)
    if check:
        current = target.read_text(encoding="utf-8") if target.is_file() else None
        if current != text:
            raise _fail(f"{target} устарел: выполните `uv run expsys lab-registry`")
        typer.echo(f"{target} актуален (sha256 {digest})")
        return
    typer.echo(f"записан {write_export(text, settings.lab_executor_dir)} (sha256 {digest})")


@app.command()
def scenarios() -> None:
    """List the available scenarios."""
    for sc in list_scenarios(_settings().scenarios_dir):
        typer.echo(f"{sc.name:26s} {sc.summary}")


def _confirm(commands: Sequence[DeviceCommand]) -> bool:
    typer.echo("\nКоманды к выполнению (уже проверены Safety Validator):")
    for i, c in enumerate(commands, 1):
        params = ", ".join(
            f"{k}={p.value}{' ' + p.unit if p.unit else ''}" for k, p in c.parameters.items()
        )
        typer.echo(f"  {i:2d}. [{c.step_id}] {c.device_id}.{c.operation}({params})")
    return typer.confirm("Выполнить?", default=False)


@app.command()
def run(
    task: Annotated[
        str | None, typer.Argument(help="Task text (default: the scenario's task)")
    ] = None,
    llm: Annotated[LLMChoice, typer.Option(help="LLM backend")] = LLMChoice.fake,
    scenario: Annotated[
        str | None, typer.Option(help="Scenario: simulated world (+ scripted answers for fake)")
    ] = None,
    max_iterations: Annotated[int | None, typer.Option(min=1, help="Iteration limit")] = None,
    model: Annotated[
        str | None,
        typer.Option(help="Model id for ALL agents in this run (overrides DEFAULT_MODEL/*_MODEL)"),
    ] = None,
    approve: Annotated[
        bool | None, typer.Option("--approve/--no-approve", help="Confirm before each execute")
    ] = None,
    backend: Annotated[
        BackendChoice | None,
        typer.Option(help="Where commands run (default: EXPSYS_BACKEND); lab: the lab executor"),
    ] = None,
) -> None:
    """Run the autonomous experiment loop (simulation, or the lab through the lab executor)."""
    settings = _settings()
    if backend is not None:
        settings = settings.model_copy(update={"backend": backend.value})
    if model is not None:
        try:
            settings = settings.with_model(model)
        except ConfigError as exc:
            raise _fail(str(exc)) from exc
    sc = None
    if scenario is not None:
        try:
            sc = load_scenario(settings.scenarios_dir, scenario)
        except ScenarioError as exc:
            raise _fail(str(exc)) from exc
    if llm is LLMChoice.fake and sc is None:
        raise _fail("--llm fake needs --scenario (scripted answers); see `expsys scenarios`")
    if task is None and sc is None:
        raise _fail("give a task text or --scenario")
    if llm is LLMChoice.fake and task is not None:
        typer.secho(
            "Внимание: FakeLLM отвечает по сценарию, текст задачи на ответы не влияет.",
            fg=typer.colors.YELLOW,
        )
    request = scenario_task(sc, task) if sc is not None else TaskRequest(description=task or "")
    need_approval = settings.require_approval if approve is None else approve
    try:
        result = run_task(
            request,
            settings=settings,
            llm_kind=llm.value,
            scenario=sc,
            max_iterations=max_iterations,
            approver=_confirm if need_approval else None,
        )
    except (ConfigError, KnowledgePackError, ExperimentTypeError) as exc:
        raise _fail(str(exc)) from exc
    _print_summary(result.state, result.store.dir)


@app.command()
def show(experiment_id: Annotated[str, typer.Argument(help="Run id (directory in runs/)")]) -> None:
    """Short summary of a finished run."""
    settings = _settings()
    run_dir = settings.runs_dir / experiment_id
    if not run_dir.is_dir():
        raise _fail(f"no run {experiment_id!r} in {settings.runs_dir}")
    try:
        state = RunStore(settings.runs_dir, experiment_id).load_state()
    except StorageError as exc:
        raise _fail(str(exc)) from exc
    _print_summary(state, run_dir)


@app.command()
def report(
    experiment_id: Annotated[str, typer.Argument(help="Run id (directory in runs/)")],
    figures: Annotated[
        bool, typer.Option("--figures/--no-figures", help="Draw figures into runs/<id>/figures")
    ] = True,
) -> None:
    """Rebuild the figures and final_report.md of a saved run (no agents, no LLM calls)."""
    settings = _settings()
    run_dir = settings.runs_dir / experiment_id
    if not run_dir.is_dir():
        raise _fail(f"no run {experiment_id!r} in {settings.runs_dir}")
    store = RunStore(settings.runs_dir, experiment_id)
    try:
        state = store.load_state()
    except StorageError as exc:
        raise _fail(str(exc)) from exc
    written = write_final_report(state, store, figures=figures)
    if written.figures is not None:
        typer.echo(f"Рисунков: {len(written.figures.figures)} ({run_dir / 'figures'})")
        for err in written.figures.errors:
            typer.secho(f"  рисунок не построен: {err}", fg=typer.colors.YELLOW)
    typer.echo(f"Отчёт: {written.path}")


def _print_summary(state: ExperimentState, run_dir: Path) -> None:
    color = typer.colors.GREEN if state.status.value == "DONE" else typer.colors.YELLOW
    typer.secho(f"\nЭксперимент {state.experiment_id}: {state.status.value}", fg=color, bold=True)
    typer.echo(f"Задача: {state.task.description}")
    typer.echo(
        f"Итераций: {len(state.history)} / {state.max_iterations}, вызовов LLM: {state.llm_calls}"
    )
    for record in state.history:
        decision = record.analysis.decision.value if record.analysis else "—"
        status = record.execution.status.value if record.execution else "не выполнялось"
        criteria = ""
        if record.metrics is not None:
            criteria = ", ".join(
                f"{c.criterion.metric}={'—' if c.observed is None else f'{c.observed:.4g}'}"
                f"{'✓' if c.passed else '✗'}"
                for c in record.metrics.criteria
            )
        typer.echo(
            f"  итерация {record.iteration}: исполнение {status}; {criteria}; решение {decision}"
        )
    for err in state.errors:
        typer.secho(f"  ошибка: {err}", fg=typer.colors.RED)
    for note in state.notes:
        typer.echo(f"  примечание: {note}")
    calls = read_jsonl(run_dir / "llm_calls.jsonl")
    if calls:
        total = sum(float(c.get("duration_s", 0.0)) for c in calls)
        typer.echo(f"Вызовы LLM: {len(calls)}, всего {total:.1f} с")
        for c in calls:
            status = "ok" if c.get("ok") else "ошибка"
            seconds = float(c.get("duration_s", 0.0))
            typer.echo(
                f"  {c.get('agent', '?'):10s} {c.get('model', '?')}  {seconds:6.1f} с  "
                f"попыток {c.get('attempts', '—')}  {status}"
            )
    typer.echo(f"Каталог прогона: {run_dir}")
    report = run_dir / "final_report.md"
    if report.is_file():
        typer.echo(f"Отчёт: {report}")


if __name__ == "__main__":  # pragma: no cover
    app()
