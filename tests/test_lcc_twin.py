"""LCC twin model: parameters, branches and hysteresis, relaxation, D <-> ell, speckle."""

import math
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from experimental_system.scientific_core import lcc_twin as lt
from experimental_system.scientific_core import transmission


def _params(**overrides: Any) -> lt.LccTwinParams:
    """Made-up test numbers (the fitted ones live in configs/worlds/lcc_twin.yaml)."""
    data: dict[str, Any] = {
        "source": "test",
        "up_vpp": [0.1, 1.0, 3.0, 12.0],
        "up_d": [0.07, 0.07, 0.38, 0.82],
        "down_vpp": [0.1, 8.0, 12.0],
        "down_d": [0.17, 0.19, 0.86],
        "off_d": 0.16,
        "off_coordinate": -0.5,
        "hysteresis_offset": 0.3,
        "fast_fraction": 0.4,
        "tau_fast_s": 3.0,
        "tau_slow_s": 120.0,
        "correlation_length": 0.5,
        "drift_rate": 0.005,
    }
    data.update(overrides)
    return lt.LccTwinParams.model_validate(data)


@pytest.mark.parametrize(
    "overrides",
    [
        {"up_vpp": [1.0, 0.5, 3.0, 12.0]},  # not increasing
        {"up_d": [0.07, 0.07, 0.38]},  # length mismatch
        {"down_d": [0.05, 0.19, 0.86]},  # below 1/16
        {"off_d": 0.01},
        {"fast_fraction": 1.5},
    ],
)
def test_invalid_parameters_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _params(**overrides)


def test_equilibrium_on_each_branch() -> None:
    p = _params()
    assert lt.equilibrium(p, 2.0, "up") == pytest.approx((2.0, 0.07 + 0.31 / 2))
    assert lt.equilibrium(p, 2.0, "down") == pytest.approx((2.3, 0.17 + 0.02 * 1.9 / 7.9))
    assert lt.equilibrium(p, None, "off") == (-0.5, 0.16)


def test_branch_follows_the_voltage_path() -> None:
    p = _params()
    off = lt.initial_state(p)
    up = lt.change_setpoint(p, off, 2.0, now_s=0.0)
    assert up.branch == "up"  # from OFF
    higher = lt.change_setpoint(p, up, 5.0, now_s=10.0)
    assert higher.branch == "up"
    down = lt.change_setpoint(p, higher, 2.0, now_s=20.0)
    assert down.branch == "down"
    assert lt.change_setpoint(p, down, 2.0, now_s=30.0) is down  # same setpoint: no transient
    assert lt.change_setpoint(p, down, None, now_s=40.0).branch == "off"


def test_off_is_not_the_lowest_voltage() -> None:
    p = _params()
    off = lt.state_at(p, lt.initial_state(p), 0.0)
    low = lt.equilibrium(p, 0.1, "up")
    assert off != pytest.approx(low)


def test_hysteresis_same_setpoint_two_histories() -> None:
    """2 Vpp reached from below and from above settles to different states."""
    p = _params()
    from_below = lt.change_setpoint(p, lt.initial_state(p), 2.0, now_s=0.0)
    via_peak = lt.change_setpoint(p, lt.initial_state(p), 5.0, now_s=0.0)
    from_above = lt.change_setpoint(p, via_peak, 2.0, now_s=1000.0)
    late = 1e6
    u_below, d_below = lt.state_at(p, from_below, late)
    u_above, d_above = lt.state_at(p, from_above, late)
    assert u_above - u_below == pytest.approx(0.3)
    assert d_above != pytest.approx(d_below)  # 0.17 down vs 0.225 up with these numbers


def test_relaxation_two_constants() -> None:
    p = _params()
    assert lt.relaxation(p, 0.0) == 1.0
    assert lt.relaxation(p, -5.0) == 1.0  # before the change nothing has moved
    assert lt.relaxation(p, 3.0) == pytest.approx(0.4 / math.e + 0.6 * math.exp(-3 / 120))
    single = _params(fast_fraction=1.0)
    assert lt.relaxation(single, 3.0) == pytest.approx(1 / math.e)


def test_transient_starts_from_the_current_state() -> None:
    """A change in the middle of a transient continues from where the cell is."""
    p = _params()
    first = lt.change_setpoint(p, lt.initial_state(p), 3.0, now_s=0.0)
    u_mid, d_mid = lt.state_at(p, first, 5.0)
    second = lt.change_setpoint(p, first, 1.0, now_s=5.0)
    assert lt.state_at(p, second, 5.0) == pytest.approx((u_mid, d_mid))
    assert -0.5 < u_mid < 3.0


def test_ell_for_d_inverts_the_expected_locality() -> None:
    ells = [0.3, 0.6, 1.0, 2.0, 5.0]
    ds = [lt.expected_locality(ell, 4) for ell in ells]
    assert all(b < a for a, b in zip(ds, ds[1:], strict=False))  # wider -> less local
    for ell, d in zip(ells, ds, strict=True):
        ell_back = lt.ell_for_d(d, 4)
        assert ell_back == pytest.approx(ell, rel=1e-2)  # D is flat near 1: ell is loose there
        assert lt.expected_locality(ell_back, 4) == pytest.approx(d, abs=1e-3)
    with pytest.raises(ValueError):
        lt.ell_for_d(1 / 16, 4)  # no envelope is perfectly uniform


def test_expected_locality_matches_the_measured_statistic() -> None:
    """Monte Carlo of the statistic the lab measures (TMDP on a 4x4 square grid)."""
    rng = np.random.default_rng(0)
    for ell in (0.6, 1.0, 2.0):
        values = []
        for _ in range(600):
            g = transmission.circular_gaussian((16, 16), rng)
            t = transmission.thin_scatterer_matrix(g, 4, 4, ell)
            power = np.abs(t) ** 2
            values.append(float(np.mean(np.diag(power) / power.sum(axis=1))))
        se = np.std(values) / np.sqrt(len(values))
        assert lt.expected_locality(ell, 4) == pytest.approx(np.mean(values), abs=4 * se)


def test_speckle_process_statistics() -> None:
    p = _params(n_features=256)
    process = lt.SpeckleProcess.create((40, 40), p, np.random.default_rng(0))
    g0 = process.at(1.0)
    assert np.mean(np.abs(g0) ** 2) == pytest.approx(1.0, abs=0.15)
    np.testing.assert_array_equal(process.at(1.0), g0)  # deterministic in u

    def corr(du: float) -> float:
        g1 = process.at(1.0 + du)
        return float(np.abs(np.vdot(g0, g1)) / (np.linalg.norm(g0) * np.linalg.norm(g1)))

    assert corr(0.0) == pytest.approx(1.0)
    assert corr(0.5) == pytest.approx(math.exp(-0.5), abs=0.15)  # du = lambda
    assert corr(3.0) < 0.2
    again = lt.SpeckleProcess.create((40, 40), p, np.random.default_rng(0))
    np.testing.assert_array_equal(again.at(2.0), process.at(2.0))


def test_analytic_correlations() -> None:
    p = _params()
    assert lt.intensity_correlation(0.0, p) == pytest.approx(1.0)
    assert lt.intensity_correlation(0.5, p) == pytest.approx(math.exp(-1))
    assert lt.drift_correlation(0.0, p) == pytest.approx(1.0)
    expected = 1 / math.sqrt(1 + 2 * 0.005**2 * 600 / 0.25)
    assert lt.drift_correlation(600.0, p) == pytest.approx(expected)


def test_down_gain_scales_the_descending_coordinate() -> None:
    """down_gain < 1: on the way down u (and so the speckle) moves less per volt."""
    p = _params(down_gain=0.1, hysteresis_offset=1.5)
    assert lt.equilibrium(p, 2.0, "down")[0] == pytest.approx(1.7)
    assert lt.equilibrium(p, 1.0, "down")[0] == pytest.approx(1.6)
    assert lt.equilibrium(p, 2.0, "up")[0] == 2.0  # the up branch is unchanged
    assert _params().down_gain == 1.0  # default: same slope as up
