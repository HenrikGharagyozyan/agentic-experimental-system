"""Lab TM protocol against the lab's archived square-TM points (data/lab, local only).

data/lab is unpublished lab data kept out of git: these tests are skipped when it is
absent (other machines, CI). They only read arrays; nothing is written.

Level 1: from the stored coefficients, recompute prediction, blind r, residual flags,
gates and power and compare them with the lab's fit.npz / per_output.csv / quality.json.
Level 2: run OUR fit on the stored codes and observed intensities with the point's seed and
compare gauge-invariant quantities (each output's phase is arbitrary, so coefficients
themselves are not comparable).
"""

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experimental_system.scientific_core import tm_protocol as tp

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "lab" / "data" / "square_tm_20261112"
POINTS = ("3V_pass", "12V_fail")

pytestmark = pytest.mark.skipif(
    not DATA.is_dir(), reason="lab data (data/lab) not available on this machine"
)


@pytest.fixture(scope="module", params=POINTS)
def point(request: pytest.FixtureRequest) -> dict[str, Any]:
    folder = DATA / str(request.param)
    with np.load(folder / "fit.npz") as stored:
        fit = {key: stored[key] for key in stored.files}
    with (folder / "per_output.csv").open(newline="", encoding="utf-8") as f:
        per_output = list(csv.DictReader(f))
    return {
        "name": request.param,
        "codes": np.load(folder / "phase_codes.npy"),
        "raw": np.load(folder / "raw_pixels.npy"),
        "design": json.loads((folder / "design.json").read_text(encoding="utf-8")),
        "quality": json.loads((folder / "quality.json").read_text(encoding="utf-8")),
        "per_output": per_output,
        "fit": fit,
    }


def test_split_and_codes_match_the_design(point: dict[str, Any]) -> None:
    splits = point["design"]["splits"]
    assert tp.SplitCounts(**splits) == tp.SQUARE_COUNTS
    regenerated = tp.split_codes(
        np.random.default_rng(point["design"]["seed"]), 16, tp.SQUARE_COUNTS
    )
    np.testing.assert_array_equal(regenerated, point["codes"])


def test_observed_is_the_mean_over_repeats_and_window(point: dict[str, Any]) -> None:
    observed = point["raw"].mean(axis=(1, 3), dtype=np.float32)
    np.testing.assert_array_equal(observed, point["fit"]["observed"])


def test_level1_metrics_from_stored_coefficients(point: dict[str, Any]) -> None:
    fit = point["fit"]
    observed = fit["observed"].astype(np.float64)
    prediction = tp.predict(tp.field(point["codes"]), fit["coefficients"].astype(np.complex128))
    np.testing.assert_allclose(prediction, fit["prediction"], rtol=1e-4, atol=1e-3)

    s = tp.SQUARE_COUNTS.slices()
    rows = {(row["blind"], int(row["row"])): row for row in point["per_output"]}
    summaries = {q["blind"]: q for q in point["quality"]}
    for blind, key in (("full", "blind_full"), ("half", "blind_half")):
        q = tp.blind_quality(observed[s[key]], prediction[s[key]], observed[s["train"]])
        np.testing.assert_allclose(q.r, fit[f"r_{blind}"], atol=1e-5)
        np.testing.assert_array_equal(q.flags, fit[f"large_residuals_{blind}"])
        for j in range(q.r.size):
            row = rows[(blind, j)]
            assert q.rmse[j] == pytest.approx(float(row["rmse_gray"]), rel=1e-4)
            assert int(q.flags[:, j].sum()) == int(row["large_residuals"])
            assert bool((q.r[j] >= tp.GATE_R) and not q.flags[:, j].any()) == (
                row["joint_pass"] == "True"
            )
        summary = summaries[blind]
        assert q.mean_r == pytest.approx(summary["mean_r"], abs=1e-6)
        assert q.fraction_r90 == pytest.approx(summary["fraction_r90"])
        assert q.fraction_joint_pass == pytest.approx(summary["fraction_joint_pass"])
        assert q.flagged_outputs == summary["flagged_rows"]
        assert q.correlation_gate == summary["meets_correlation_gate"]
        assert q.joint_gate == summary["meets_joint_gate"]

    power = tp.coupling_power(fit["coefficients"])
    np.testing.assert_allclose(power, fit["power"], atol=1e-6)
    local = float(tp.local_power(power).mean())
    assert local == pytest.approx(point["quality"][0]["mean_local_power"], abs=1e-6)


def test_expected_verdicts(point: dict[str, Any]) -> None:
    """The archived verdicts we must reproduce: 3 V passes both gates, 12 V fails both."""
    passes = point["name"] == "3V_pass"
    for summary in point["quality"]:
        assert summary["meets_correlation_gate"] is passes
        assert summary["meets_joint_gate"] is passes


# Level 2 tolerances. A read-only check showed agreement to ~1e-6; these leave room for
# other BLAS builds without hiding a real algorithmic difference.
R_TOL = 1e-3
POWER_TOL = 1e-3
PREDICTION_REL_TOL = 1e-3


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_level2_our_fit_reproduces_the_lab_fit(
    point: dict[str, Any], dtype: tp.ComplexDType
) -> None:
    fit = point["fit"]
    observed = fit["observed"]
    s = tp.SQUARE_COUNTS.slices()
    x = tp.field(point["codes"], dtype)
    ours = tp.fit(
        x[s["train"]],
        observed[s["train"]],
        x[s["validation"]],
        observed[s["validation"]],
        seed=point["design"]["seed"],
        dtype=dtype,
    )
    coefficients = ours.coefficients.astype(np.complex128)
    prediction = tp.predict(tp.field(point["codes"]), coefficients)
    scale = float(fit["prediction"].max())
    assert np.abs(prediction - fit["prediction"]).max() <= PREDICTION_REL_TOL * scale
    np.testing.assert_allclose(ours.validation_mse, fit["validation_mse"], rtol=1e-3)

    obs = observed.astype(np.float64)
    for blind, key in (("full", "blind_full"), ("half", "blind_half")):
        q = tp.blind_quality(obs[s[key]], prediction[s[key]], obs[s["train"]])
        np.testing.assert_allclose(q.r, fit[f"r_{blind}"], atol=R_TOL)
        lab = next(row for row in point["quality"] if row["blind"] == blind)
        assert q.correlation_gate == lab["meets_correlation_gate"]
        assert q.joint_gate == lab["meets_joint_gate"]

    np.testing.assert_allclose(tp.coupling_power(coefficients), fit["power"], atol=POWER_TOL)
    np.testing.assert_allclose(
        np.abs(coefficients[-1]), np.abs(fit["coefficients"][-1]), rtol=1e-2, atol=1e-3
    )
