"""Experiment type catalog: schema rules, YAML loader, the repository catalog."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from experimental_system.experiment_types import (
    ExperimentTypeError,
    load_experiment_types,
    parse_experiment_types,
)
from experimental_system.scenarios import load_scenario
from experimental_system.schemas import ExperimentType, ExperimentTypeCatalog


def _type(type_id: str = "toy_type", **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "type_id": type_id,
        "title": "Toy",
        "goal": "Test the schema.",
        "status": "implemented",
        "success_criteria": [{"metric": "energy_gap", "op": "<=", "target": 0.0}],
    }
    data.update(overrides)
    return data


def test_valid_type_and_catalog_lookup() -> None:
    catalog = ExperimentTypeCatalog.model_validate(
        {"types": [_type("a_type"), _type("b_type", status="planned", success_criteria=[])]}
    )
    assert catalog.ids == {"a_type", "b_type"}
    found = catalog.get("b_type")
    assert found is not None and found.status == "planned"
    assert catalog.get("missing") is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"type_id": "Bad Id"}, "type_id"),
        ({"status": "done"}, "status"),
        ({"success_criteria": []}, "needs success_criteria"),
        ({"status": "simulation_only", "success_criteria": []}, "needs success_criteria"),
        ({"owner": "me"}, "owner"),  # extra fields are rejected
        ({"priority": "high"}, "priority"),
    ],
)
def test_invalid_type_is_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ExperimentType.model_validate(_type(**overrides))


def test_out_of_scope_type_needs_no_criteria_and_priority_defaults_to_main() -> None:
    dropped = ExperimentType.model_validate(_type(status="out_of_scope", success_criteria=[]))
    assert dropped.status == "out_of_scope" and dropped.priority == "main"
    assert ExperimentType.model_validate(_type(priority="low")).priority == "low"


def test_repository_priorities_follow_the_lab() -> None:
    """Main cycle registration -> TM -> Ising; cell stability/history only when needed."""
    catalog = load_experiment_types(CATALOG)
    low = {t.type_id for t in catalog.types if t.priority == "low"}
    assert low == {"lc_cell_qualification", "voltage_history_stability"}


def test_planned_type_may_have_no_criteria() -> None:
    planned = ExperimentType.model_validate(
        _type(status="planned", success_criteria=[], lab_acceptance="blind r >= 0.90")
    )
    assert planned.success_criteria == [] and planned.lab_acceptance == "blind r >= 0.90"


def test_catalog_rejects_duplicates_and_empty() -> None:
    with pytest.raises(ValidationError, match=r"duplicate experiment type ids: \['a_type'\]"):
        ExperimentTypeCatalog.model_validate({"types": [_type("a_type"), _type("a_type")]})
    with pytest.raises(ValidationError, match="at least 1"):
        ExperimentTypeCatalog.model_validate({"types": []})


# --- loader -------------------------------------------------------------------------------

TOY_YAML = """
types:
  - type_id: toy_type
    title: Toy
    goal: Test the loader.
    status: implemented
    success_criteria:
      - {metric: energy_gap, op: "<=", target: 0.0}
  - type_id: toy_planned
    title: Toy planned
    goal: Not runnable yet.
    status: planned
    lab_acceptance: "mean blind r >= 0.90"
"""


def test_parse_valid_catalog() -> None:
    catalog = parse_experiment_types(TOY_YAML, "toy.yaml")
    assert catalog.ids == {"toy_type", "toy_planned"}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("types: [", "invalid YAML"),
        ("types: []", "at least 1"),
        (TOY_YAML.replace("status: implemented", "status: maybe"), "status"),
        (TOY_YAML.replace("metric: energy_gap", "metric: blind_r"), "toy_type: blind_r"),
    ],
)
def test_parse_invalid_catalog_fails_clearly(text: str, message: str) -> None:
    with pytest.raises(ExperimentTypeError, match=message) as info:
        parse_experiment_types(text, "toy.yaml")
    assert str(info.value).startswith("toy.yaml: ")


def test_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ExperimentTypeError, match="not found"):
        load_experiment_types(tmp_path / "missing.yaml")


def test_load_from_file(tmp_path: Path) -> None:
    path = tmp_path / "types.yaml"
    path.write_text(TOY_YAML, encoding="utf-8")
    assert load_experiment_types(path).ids == {"toy_type", "toy_planned"}


# --- the repository catalog ---------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]
CATALOG = REPO / "configs" / "experiment_types.yaml"


def test_repository_catalog_is_valid() -> None:
    catalog = load_experiment_types(CATALOG)  # schema + metrics known to scientific_core
    statuses = {t.status for t in catalog.types}
    assert statuses == {"implemented", "simulation_only", "planned", "out_of_scope"}


def test_scenario_task_types_are_in_the_catalog() -> None:
    """Every task_type a scenario hints at or scripts for the Scientist is a catalog type."""
    catalog = load_experiment_types(CATALOG)
    for path in sorted((REPO / "configs" / "scenarios").glob("*.yaml")):
        scenario = load_scenario(path.parent, path.stem)
        used: set[str] = {str(a["task_type"]) for a in scenario.llm.get("scientist", [])}
        if scenario.task.task_type_hint is not None:
            used.add(scenario.task.task_type_hint)
        assert used <= catalog.ids, f"{path.name}: {sorted(used - catalog.ids)}"


def test_lab_types_cite_lab_sources() -> None:
    """Types derived from the lab report point to it (the material itself stays local)."""
    catalog = load_experiment_types(CATALOG)
    lab_types = {
        "capture_registration_check",
        "lc_cell_qualification",
        "tm_single_point",
        "tm_voltage_sweep",
        "voltage_history_stability",
        "optical_reservoir_computing",
        "scaling_and_alternative_tasks",
    }
    assert lab_types <= catalog.ids
    for type_id in sorted(lab_types):
        found = catalog.get(type_id)
        assert found is not None
        implemented = {  # run in simulation (lab_multistart, LC cell twin)
            "tm_single_point",
            "lc_cell_qualification",
            "tm_voltage_sweep",
            "voltage_history_stability",
        }
        out_of_scope = {"optical_reservoir_computing", "scaling_and_alternative_tasks"}  # no RC
        expected = (
            "implemented"
            if type_id in implemented
            else "out_of_scope"
            if type_id in out_of_scope
            else "planned"
        )
        assert found.status == expected, type_id
        assert found.lab_acceptance, type_id
        assert any(s.startswith("docs/lab/") for s in found.sources), type_id
