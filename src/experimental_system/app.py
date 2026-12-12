"""Application wiring: build every component for one run and execute it.

Used by the CLI and by the end-to-end tests, so both exercise exactly the same assembly.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from experimental_system.backends.base import ExecutionBackend
from experimental_system.backends.lab import (
    ExecutorRunner,
    LabBackend,
    QueueRunner,
    SpawnRunner,
)
from experimental_system.backends.simulation import SimulationBackend, SimulationWorld
from experimental_system.config import ConfigError, Settings
from experimental_system.devices.lab_export import LabExportStale, current_export_sha256
from experimental_system.devices.yaml_registry import YamlDeviceRegistry
from experimental_system.experiment_types import load_experiment_types
from experimental_system.knowledge.cards import (
    CardDirectorySource,
    KnowledgePack,
    load_knowledge_pack,
)
from experimental_system.llm.factory import LLMKind, build_clients, preflight
from experimental_system.llm.tracking import CallBudget
from experimental_system.orchestrator import Approver, Orchestrator, OrchestratorDeps
from experimental_system.scenarios import Scenario
from experimental_system.schemas.common import new_id, utc_now
from experimental_system.schemas.experiment_types import ExperimentTypeCatalog
from experimental_system.schemas.state import ExperimentState
from experimental_system.schemas.task import TaskRequest
from experimental_system.storage.run_store import RunStore


@dataclass(frozen=True)
class RunResult:
    state: ExperimentState
    store: RunStore


def new_experiment_id() -> str:
    return f"{utc_now():%Y%m%d-%H%M%S}-{new_id()[:6]}"


def knowledge_pack(settings: Settings) -> KnowledgePack:
    """The Scientist's knowledge pack from the configured cards directory (validated)."""
    return load_knowledge_pack(
        CardDirectorySource(settings.knowledge_cards_dir),
        max_chars=settings.knowledge_pack_max_chars,
    )


def experiment_types(settings: Settings) -> ExperimentTypeCatalog:
    """The experiment type catalog the Scientist chooses task_type from (validated)."""
    return load_experiment_types(settings.experiment_types_path)


@dataclass(frozen=True)
class LabSetup:
    """Everything the lab backend needs that can be checked before a run directory exists."""

    registry: YamlDeviceRegistry
    registry_sha256: str
    detectors: npt.NDArray[np.float64] | None


def lab_setup(settings: Settings) -> LabSetup:
    """Lab registry, the hash of the executor's copy (must be current), detector windows."""
    registry = YamlDeviceRegistry.from_file(settings.lab_registry_path)
    try:
        sha = current_export_sha256(
            registry, settings.lab_registry_path.as_posix(), settings.lab_executor_dir
        )
    except LabExportStale as exc:
        raise ConfigError(str(exc)) from exc
    detectors = None
    if settings.lab_detectors_path is not None:
        try:
            detectors = np.asarray(
                np.load(settings.lab_detectors_path, allow_pickle=False), dtype=np.float64
            )
        except (OSError, ValueError) as exc:
            raise ConfigError(f"cannot read EXPSYS_LAB_DETECTORS_PATH: {exc}") from exc
        if detectors.ndim != 2 or detectors.shape[1] != 2 or not np.isfinite(detectors).all():
            raise ConfigError(
                f"{settings.lab_detectors_path}: need a finite (K, 2) array of window centres "
                f"(x, y), got shape {detectors.shape}"
            )
    return LabSetup(registry, sha, detectors)


def lab_backend(
    settings: Settings, setup: LabSetup, store: RunStore, experiment_id: str
) -> LabBackend:
    runner: ExecutorRunner
    if settings.lab_mode == "queue":
        runner = QueueRunner(settings.lab_queue_dir, settings.lab_timeout_s)
    else:
        runner = SpawnRunner(
            settings.lab_python, settings.lab_executor_dir, store.dir / "lab", settings.lab_devices
        )
    return LabBackend(
        setup.registry,
        store,
        runner,
        run_id=experiment_id,
        registry_sha256=setup.registry_sha256,
        devices=settings.lab_devices,
        detectors=setup.detectors,
        half_window_px=settings.lab_half_window_px,
    )


def run_task(
    task: TaskRequest,
    *,
    settings: Settings,
    llm_kind: LLMKind,
    knowledge: KnowledgePack | None = None,
    scenario: Scenario | None = None,
    max_iterations: int | None = None,
    approver: Approver | None = None,
    experiment_id: str | None = None,
    runs_dir: Path | None = None,
) -> RunResult:
    preflight(llm_kind, settings)
    knowledge = knowledge or knowledge_pack(settings)  # fails before a run dir exists
    types = experiment_types(settings)  # likewise
    lab = lab_setup(settings) if settings.backend == "lab" else None  # likewise
    experiment_id = experiment_id or new_experiment_id()
    store = RunStore(runs_dir or settings.runs_dir, experiment_id)
    backend: ExecutionBackend
    if lab is not None:
        registry = lab.registry
        backend = lab_backend(settings, lab, store, experiment_id)
    else:
        registry = YamlDeviceRegistry.from_file(settings.registry_path)
        world = scenario.world if scenario is not None else SimulationWorld()
        backend = SimulationBackend(registry, world, store)
    budget = CallBudget(limit=settings.max_llm_calls)
    llms = build_clients(
        llm_kind,
        settings,
        sink=lambda entry: store.append_jsonl("llm_calls.jsonl", entry),
        budget=budget,
        fake_responses=scenario.llm if scenario is not None else None,
    )
    iterations = (
        max_iterations
        or task.max_iterations
        or (scenario.max_iterations if scenario is not None else None)
        or settings.max_iterations
    )
    orchestrator = Orchestrator(
        OrchestratorDeps(
            llms=llms,
            knowledge=knowledge,
            experiment_types=types,
            registry=registry,
            backend=backend,
            store=store,
            budget=budget,
            approver=approver,
            report_figures=settings.report_figures,
        )
    )
    state = orchestrator.run(task, max_iterations=iterations, experiment_id=experiment_id)
    return RunResult(state=state, store=store)


def scenario_task(scenario: Scenario, description: str | None = None) -> TaskRequest:
    return TaskRequest(
        description=description or scenario.task.description,
        task_type_hint=scenario.task.task_type_hint,
    )
