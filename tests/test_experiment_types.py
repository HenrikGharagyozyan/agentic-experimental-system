"""Experiment type catalog: schema rules."""

from typing import Any

import pytest
from pydantic import ValidationError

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
    ],
)
def test_invalid_type_is_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ExperimentType.model_validate(_type(**overrides))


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
