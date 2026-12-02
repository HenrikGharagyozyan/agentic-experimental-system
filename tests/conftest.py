"""Shared fixtures."""

import os
from pathlib import Path

import pytest

from experimental_system.config import Settings
from experimental_system.devices import YamlDeviceRegistry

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
