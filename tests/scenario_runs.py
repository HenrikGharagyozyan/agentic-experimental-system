"""Types of the session-cached scenario runs (fixture ``scenario_run`` in conftest)."""

from collections.abc import Callable
from dataclasses import dataclass

from experimental_system.schemas.state import ExperimentState
from experimental_system.storage.run_store import RunStore


@dataclass(frozen=True)
class ScenarioRun:
    state: ExperimentState
    store: RunStore


ScenarioRunner = Callable[[str], ScenarioRun]
