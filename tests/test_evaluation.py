"""Criteria evaluation and catalog consistency."""

import numpy as np
import pytest

from experimental_system.schemas import (
    ExecutionResult,
    ExecutionStatus,
    Measurement,
    SuccessCriterion,
)
from experimental_system.schemas.common import utc_now
from experimental_system.scientific_core import tm_protocol
from experimental_system.scientific_core.catalog import METRICS, describe_metrics
from experimental_system.scientific_core.evaluation import compute_values, evaluate_criteria


@pytest.mark.parametrize(
    ("op", "target", "passed"),
    [("<", 1.0, True), ("<=", 0.5, True), (">", 0.5, False), (">=", 0.5, True), ("<", 0.5, False)],
)
def test_operators(op: str, target: float, passed: bool) -> None:
    criterion = SuccessCriterion.model_validate(
        {"metric": "energy_gap", "op": op, "target": target}
    )
    [result] = evaluate_criteria({"energy_gap": 0.5}, [criterion])
    assert result.passed is passed
    assert result.observed == 0.5


def test_missing_metric_fails() -> None:
    criterion = SuccessCriterion(metric="enhancement", op=">=", target=10)
    [result] = evaluate_criteria({}, [criterion])
    assert result.observed is None and not result.passed


def test_catalog_description_lists_every_metric() -> None:
    text = describe_metrics()
    assert all(f"- {name} " in text for name in METRICS)


SPLIT = tm_protocol.SplitCounts(train=80, validation=20, blind_full=24, blind_half=24)


def _lab_calibration(
    n_controls: int = 4, n_outputs: int = 4, *, shuffle_half: bool = False
) -> tuple[ExecutionResult, dict[str, np.ndarray]]:
    """A lab_multistart step whose coefficients explain the observed data exactly."""
    rng = np.random.default_rng(0)
    coefficients = rng.normal(size=(n_controls + 1, n_outputs)) + 1j * rng.normal(
        size=(n_controls + 1, n_outputs)
    )
    codes = tm_protocol.split_codes(rng, n_controls, SPLIT)
    observed = tm_protocol.predict(tm_protocol.field(codes), coefficients)
    if shuffle_half:  # destroy the half-range blind set only
        half = SPLIT.slices()["blind_half"]
        observed[half] = rng.permutation(observed[half])
    arrays = {"codes": codes, "observed": observed, "coefficients": coefficients}

    def m(name: str, value: float, ref: str | None = None) -> Measurement:
        return Measurement(
            name=name, value=value, step_id="s1", device_id="procedures", data_ref=ref
        )

    measurements = [
        m("tm_codes", float(codes.size), "codes"),
        m("tm_observed", float(observed.size), "observed"),
        m("tm_coefficients", float(coefficients.size), "coefficients"),
        m("tm_train_masks", SPLIT.train),
        m("tm_validation_masks", SPLIT.validation),
        m("tm_blind_masks", SPLIT.blind_full),
    ]
    result = ExecutionResult(
        backend="test",
        status=ExecutionStatus.SUCCESS,
        measurements=[x.model_copy(update={"command_index": 0}) for x in measurements],
        started_at=utc_now(),
        finished_at=utc_now(),
    )
    return result, arrays


def test_lab_protocol_metrics_on_an_exact_fit() -> None:
    result, arrays = _lab_calibration()
    values = compute_values(result, arrays.__getitem__)
    assert values["blind_r_mean"] == pytest.approx(1.0)
    assert values["blind_r90_fraction"] == 1.0
    assert values["correlation_gate"] == 1.0 and values["joint_gate"] == 1.0
    power = tm_protocol.coupling_power(arrays["coefficients"])
    assert values["tm_local_power"] == pytest.approx(tm_protocol.local_power(power).mean())


def test_lab_protocol_metrics_take_the_worse_blind_set() -> None:
    result, arrays = _lab_calibration(shuffle_half=True)
    values = compute_values(result, arrays.__getitem__)
    split = SPLIT.slices()
    prediction = tm_protocol.predict(tm_protocol.field(arrays["codes"]), arrays["coefficients"])
    train = arrays["observed"][split["train"]]
    full, half = (
        tm_protocol.blind_quality(arrays["observed"][split[k]], prediction[split[k]], train)
        for k in ("blind_full", "blind_half")
    )
    assert full.correlation_gate and not half.correlation_gate
    assert values["blind_r_mean"] == pytest.approx(half.mean_r)
    assert values["correlation_gate"] == 0.0 and values["joint_gate"] == 0.0


def test_local_power_needs_one_mode_per_control() -> None:
    result, arrays = _lab_calibration(n_controls=4, n_outputs=6)
    values = compute_values(result, arrays.__getitem__)
    assert "tm_local_power" not in values
    assert values["joint_gate"] == 1.0
