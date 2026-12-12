"""Shared fixtures."""

import os

# Tests run in parallel (pytest-xdist, one worker per core). A multithreaded OpenBLAS in
# every worker oversubscribes the cores and the spinning BLAS threads stall the run, so
# each worker keeps BLAS single-threaded. Must be set before numpy is first imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from experimental_system.app import knowledge_pack, run_task, scenario_task
from experimental_system.config import Settings
from experimental_system.devices import YamlDeviceRegistry
from experimental_system.scenarios import load_scenario
from scenario_runs import ScenarioRun, ScenarioRunner

REPO_ROOT = Path(__file__).resolve().parents[1]
SIM_REGISTRY_PATH = REPO_ROOT / "configs" / "devices" / "simulation.yaml"

_PROVIDER_VARS = ("OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "DEFAULT_MODEL", "EXPSYS_RUN_LIVE")


@pytest.fixture(autouse=True)
def _isolate_from_local_env(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline tests never see the developer's `.env` or provider credentials.

    Without this, a local `.env` with a real key turns tests that expect "no key" into real
    (slow, quota-consuming) OpenRouter runs. Only @pytest.mark.live tests read `.env`.
    """
    if request.node.get_closest_marker("live"):
        return
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in list(os.environ):
        if name in _PROVIDER_VARS or name.endswith("_MODEL"):
            monkeypatch.delenv(name)


@pytest.fixture
def sim_registry() -> YamlDeviceRegistry:
    return YamlDeviceRegistry.from_file(SIM_REGISTRY_PATH)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Send every test that uses ``scenario_run`` to one xdist worker (``--dist loadgroup``).

    Each xdist worker is its own session with its own ``scenario_run`` cache; spread over
    all workers, every scenario would be simulated once per worker.
    """
    for item in items:
        if "scenario_run" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.xdist_group("scenario_runs"))


@pytest.fixture(scope="session")
def scenario_run(tmp_path_factory: pytest.TempPathFactory) -> ScenarioRunner:
    """Run a scenario with FakeLLM at most once per test session (lazy, cached).

    Under pytest-xdist the cache is per worker; ``pytest_collection_modifyitems`` keeps
    all its users on one worker so each scenario still runs once.

    Figure and report tests share these runs instead of re-running the simulation.
    """
    settings = Settings(
        _env_file=None,
        registry_path=SIM_REGISTRY_PATH,
        scenarios_dir=REPO_ROOT / "configs/scenarios",
        knowledge_cards_dir=REPO_ROOT / "data/knowledge/cards",
        experiment_types_path=REPO_ROOT / "configs/experiment_types.yaml",
    )
    kb = knowledge_pack(settings)
    root = tmp_path_factory.mktemp("scenario_runs")
    cache: dict[str, ScenarioRun] = {}

    def run(name: str) -> ScenarioRun:
        if name not in cache:
            sc = load_scenario(settings.scenarios_dir, name)
            result = run_task(
                scenario_task(sc),
                settings=settings,
                llm_kind="fake",
                knowledge=kb,
                scenario=sc,
                runs_dir=root,
                experiment_id=name,
            )
            cache[name] = ScenarioRun(result.state, result.store)
        return cache[name]

    return run
