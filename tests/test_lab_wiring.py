"""Lab settings and wiring: checked before a run directory exists, runner by lab_mode."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from experimental_system.app import lab_backend, lab_setup
from experimental_system.backends.lab import QueueRunner, SpawnRunner
from experimental_system.cli import app
from experimental_system.config import ConfigError, LabMode, Settings
from experimental_system.storage.run_store import RunStore

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def at_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)  # default config paths are relative to the repository root
    for name in ("EXPSYS_BACKEND", "EXPSYS_LAB_MODE", "EXPSYS_LAB_DETECTORS_PATH"):
        monkeypatch.delenv(name, raising=False)


def test_lab_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.backend == "simulation"
    assert (settings.lab_mode, settings.lab_devices) == ("spawn", "real")
    assert settings.lab_detectors_path is None and settings.lab_half_window_px == 1.5
    assert settings.require_approval is False  # the lab executor asks before every batch


def test_an_empty_detectors_variable_means_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXPSYS_LAB_DETECTORS_PATH", "")
    assert Settings(_env_file=None).lab_detectors_path is None


def test_lab_setup_uses_the_committed_export() -> None:
    setup = lab_setup(Settings(_env_file=None))
    assert {d.device_id for d in setup.registry.list_devices()} == {
        "lab_laser",
        "lab_slm",
        "lab_camera",
        "lab_generator",
    }
    assert len(setup.registry_sha256) == 64 and setup.detectors is None


def test_a_stale_export_is_a_config_error(tmp_path: Path) -> None:
    executor = tmp_path / "executor"
    shutil.copytree(REPO / "lab_executor" / "registry", executor / "registry")
    path = executor / "registry" / "lab.json"
    path.write_text(path.read_text("utf-8").replace('"maximum": 12.0', '"maximum": 13.0'))
    with pytest.raises(ConfigError, match="expsys lab-registry"):
        lab_setup(Settings(_env_file=None, lab_executor_dir=executor))


def test_detector_windows_are_checked(tmp_path: Path) -> None:
    good, bad = tmp_path / "good.npy", tmp_path / "bad.npy"
    np.save(good, np.array([[10.0, 20.0], [30.0, 40.0]]))
    np.save(bad, np.zeros((4, 3)))
    setup = lab_setup(Settings(_env_file=None, lab_detectors_path=good))
    assert setup.detectors is not None and setup.detectors.shape == (2, 2)
    with pytest.raises(ConfigError, match=r"\(K, 2\)"):
        lab_setup(Settings(_env_file=None, lab_detectors_path=bad))
    with pytest.raises(ConfigError, match="EXPSYS_LAB_DETECTORS_PATH"):
        lab_setup(Settings(_env_file=None, lab_detectors_path=tmp_path / "missing.npy"))


@pytest.mark.parametrize(("mode", "kind"), [("spawn", SpawnRunner), ("queue", QueueRunner)])
def test_the_runner_follows_lab_mode(tmp_path: Path, mode: LabMode, kind: type) -> None:
    settings = Settings(_env_file=None, lab_mode=mode, lab_devices="fake")
    store = RunStore(tmp_path, "exp1")
    backend = lab_backend(settings, lab_setup(settings), store, "exp1")
    runner = backend._runner  # noqa: SLF001 - wiring is what this test checks
    assert isinstance(runner, kind) and backend.name == "lab-fake"
    if isinstance(runner, SpawnRunner):
        assert runner.batches_dir == store.dir / "lab"
    else:
        assert runner.batches_dir == settings.lab_queue_dir


def test_cli_lab_backend_fails_before_a_run_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = tmp_path / "executor"
    executor.mkdir()  # no registry/lab.json: as on a PC where the export was never copied
    monkeypatch.setenv("EXPSYS_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("EXPSYS_LAB_EXECUTOR_DIR", str(executor))
    result = CliRunner().invoke(
        app, ["run", "--scenario", "runner_out_of_range", "--llm", "fake", "--backend", "lab"]
    )
    assert result.exit_code == 1
    assert "expsys lab-registry" in result.output
    assert not (tmp_path / "runs").exists()
