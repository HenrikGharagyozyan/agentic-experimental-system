"""lab.yaml -> lab_executor/registry/lab.json: the executor's copy of the limits."""

import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from experimental_system.cli import app
from experimental_system.devices import YamlDeviceRegistry
from experimental_system.devices.lab_export import (
    EXPORT_FORMAT,
    EXPORT_PATH,
    export_sha256,
    export_text,
)

REPO = Path(__file__).resolve().parents[1]
LAB_YAML = REPO / "configs" / "devices" / "lab.yaml"
COMMITTED = REPO / "lab_executor" / EXPORT_PATH
runner = CliRunner()


def _export() -> str:
    return export_text(YamlDeviceRegistry.from_file(LAB_YAML), "configs/devices/lab.yaml")


def test_committed_export_matches_lab_yaml() -> None:
    """Edited lab.yaml without re-exporting: this test fails before the executor would."""
    assert COMMITTED.read_text(encoding="utf-8") == _export(), "run `uv run expsys lab-registry`"


def test_export_is_canonical_json() -> None:
    text = _export()
    assert text == _export()  # deterministic
    assert text.endswith("}\n") and "\r" not in text.replace("\\r", "")
    data = json.loads(text)
    assert (data["format"], data["format_version"]) == (EXPORT_FORMAT, 1)
    assert data["registry"]["name"] == "lab"
    assert data["registry"]["verified_by"] == "Nikita Marinin, 2026-12-15 (max 15 Vpp)"
    laser = next(d for d in data["registry"]["devices"] if d["device_id"] == "lab_laser")
    assert laser["driver"]["line_ending"] == "\r\n"  # survives the JSON round trip
    assert export_sha256(text) == hashlib.sha256(COMMITTED.read_bytes()).hexdigest()


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(REPO)
    monkeypatch.setenv("EXPSYS_LAB_EXECUTOR_DIR", str(tmp_path))
    return tmp_path


def test_cli_writes_then_checks(isolated: Path) -> None:
    stale = runner.invoke(app, ["lab-registry", "--check"])
    assert stale.exit_code == 1 and "устарел" in stale.output
    written = runner.invoke(app, ["lab-registry"])
    assert written.exit_code == 0, written.output
    assert (isolated / EXPORT_PATH).read_text(encoding="utf-8") == _export()
    fresh = runner.invoke(app, ["lab-registry", "--check"])
    assert fresh.exit_code == 0 and export_sha256(_export()) in fresh.output
