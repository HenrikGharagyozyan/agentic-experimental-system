"""CLI smoke tests (typer CliRunner) with isolated runs/ and index paths."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from experimental_system.cli import app

REPO = Path(__file__).resolve().parents[1]
runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(REPO)  # default config paths are relative to the repository root
    monkeypatch.setenv("EXPSYS_RUNS_DIR", str(tmp_path / "runs"))
    for name in ("OPENROUTER_API_KEY", "DEFAULT_MODEL", "EXPSYS_REQUIRE_APPROVAL"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def test_scenarios_lists_demos() -> None:
    result = runner.invoke(app, ["scenarios"])
    assert result.exit_code == 0
    assert "ising_ground_state" in result.output and "two_foci_coupling" in result.output


def test_run_and_show(isolated: Path) -> None:
    result = runner.invoke(app, ["run", "--scenario", "runner_out_of_range", "--llm", "fake"])
    assert result.exit_code == 0, result.output
    assert ": DONE" in result.output and "validator rejected" in result.output
    [run_dir] = list((isolated / "runs").iterdir())
    assert (run_dir / "final_report.md").is_file()
    shown = runner.invoke(app, ["show", run_dir.name])
    assert shown.exit_code == 0 and "DONE" in shown.output
    assert "Вызовы LLM: 5" in shown.output and "fake/runner" in shown.output
    assert runner.invoke(app, ["show", "missing"]).exit_code == 1


def test_run_with_approval_denied(isolated: Path) -> None:
    result = runner.invoke(
        app, ["run", "--scenario", "runner_out_of_range", "--approve"], input="n\n"
    )
    assert result.exit_code == 0, result.output
    assert "sim_laser.set_power(power=50.0 mW)" in result.output
    assert "ABORTED" in result.output


def test_config_errors_are_clean(isolated: Path) -> None:
    fake_without_scenario = runner.invoke(app, ["run", "task", "--llm", "fake"])
    assert fake_without_scenario.exit_code == 1
    assert "--scenario" in fake_without_scenario.output
    no_key = runner.invoke(app, ["run", "task", "--llm", "openrouter"])
    assert no_key.exit_code == 1 and "OPENROUTER_API_KEY" in no_key.output
    assert not (isolated / "runs").exists()  # nothing created before config is valid
    unknown = runner.invoke(app, ["run", "--scenario", "nope"])
    assert unknown.exit_code == 1 and "unknown scenario" in unknown.output


def test_knowledge_prints_exact_pack(isolated: Path) -> None:
    from experimental_system.agents import scientist_system_prompt
    from experimental_system.app import knowledge_pack
    from experimental_system.config import Settings

    pack = knowledge_pack(Settings(_env_file=None))
    result = runner.invoke(app, ["knowledge"])
    assert result.exit_code == 0
    assert result.output == pack.text  # byte-for-byte what the Scientist sees
    full = runner.invoke(app, ["knowledge", "--full"])
    assert full.exit_code == 0 and full.output == scientist_system_prompt(pack)
    assert full.output.startswith("# Role: Scientist")


def test_knowledge_errors_are_clean(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXPSYS_KNOWLEDGE_PACK_MAX_CHARS", "100")
    too_big = runner.invoke(app, ["knowledge"])
    assert too_big.exit_code == 1 and "limit is 100" in too_big.output
    run = runner.invoke(app, ["run", "--scenario", "runner_out_of_range"])
    assert run.exit_code == 1 and "limit is 100" in run.output
    assert not (isolated / "runs").exists()
    monkeypatch.setenv("EXPSYS_KNOWLEDGE_CARDS_DIR", str(isolated / "nowhere"))
    monkeypatch.delenv("EXPSYS_KNOWLEDGE_PACK_MAX_CHARS")
    missing = runner.invoke(app, ["knowledge"])
    assert missing.exit_code == 1 and "not found" in missing.output


def test_experiment_type_errors_are_clean(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXPSYS_EXPERIMENT_TYPES_PATH", str(isolated / "nowhere.yaml"))
    run = runner.invoke(app, ["run", "--scenario", "runner_out_of_range"])
    assert run.exit_code == 1 and "experiment type catalog not found" in run.output
    assert not (isolated / "runs").exists()  # fails before a run directory is created


def test_model_option_overrides_all_agents(monkeypatch: pytest.MonkeyPatch) -> None:
    import experimental_system.cli as cli
    from experimental_system.config import ConfigError, Settings

    seen: dict[str, object] = {}

    def fake_run_task(task: object, *, settings: object, **kwargs: object) -> object:
        seen["settings"] = settings
        raise ConfigError("stop here")  # do not run anything

    monkeypatch.setattr(cli, "run_task", fake_run_task)
    result = runner.invoke(app, ["run", "task", "--llm", "openrouter", "--model", "vendor/m"])
    assert result.exit_code == 1 and "stop here" in result.output
    settings = seen["settings"]
    assert isinstance(settings, Settings)
    assert settings.model_for("scientist") == settings.model_for("analyst") == "vendor/m"


def test_report_rebuilds_figures_and_report(isolated: Path) -> None:
    result = runner.invoke(app, ["run", "--scenario", "runner_out_of_range"])
    assert result.exit_code == 0, result.output
    [run_dir] = list((isolated / "runs").iterdir())
    built = sorted(p.name for p in (run_dir / "figures").glob("*.png"))
    assert built  # the run itself drew figures
    (run_dir / "final_report.md").unlink()
    (run_dir / "figures" / built[0]).unlink()
    (run_dir / "figures" / "stale.png").write_bytes(b"old")
    rebuilt = runner.invoke(app, ["report", run_dir.name])
    assert rebuilt.exit_code == 0, rebuilt.output
    assert f"Рисунков: {len(built)}" in rebuilt.output
    assert sorted(p.name for p in (run_dir / "figures").glob("*.png")) == built
    report = (run_dir / "final_report.md").read_text(encoding="utf-8")
    assert all(f"figures/{name}" in report for name in built)
    plain = runner.invoke(app, ["report", run_dir.name, "--no-figures"])
    assert plain.exit_code == 0 and "Рисунков" not in plain.output
    assert "![" not in (run_dir / "final_report.md").read_text(encoding="utf-8")
    assert runner.invoke(app, ["report", "missing"]).exit_code == 1
