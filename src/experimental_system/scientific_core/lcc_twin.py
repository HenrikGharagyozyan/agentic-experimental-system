"""Phenomenological digital twin of the lab's liquid-crystal cell (LCC).

SIMULATION HYPOTHESIS, not physics: a minimal model that reproduces the lab's measured
curves (cards lcc_voltage_locality, lcc_settling_and_history), fitted by
scripts/calibrate_lcc_twin.py. Nothing here explains WHY the cell behaves so.

Drive frequency: the twin has none. Its curves come from lab data whose generator
frequency is not known yet (open question; the lab's runs used 1-20 kHz). The 7 kHz
default of the generator in the registries is the lab's current working frequency, NOT
the frequency the twin was calibrated at.

State of the cell = a scalar configuration coordinate u (in Vpp-equivalent units) plus
the equilibrium locality D it relaxes to, and the branch it is on:
- branch "up" (the last setpoint change was an increase, or came from OFF):
  u* = V, D* = D_up(V);
- branch "down" (the last change was a decrease): u* = down_gain * V + hysteresis_offset,
  D* = D_down(V). down_gain < 1 means the speckle responds less to the voltage on the
  way down, as the lab's stability data show. D_down was measured only after a 12 Vpp
  excursion and is used for any reversal (open question);
- "off" (generator output disabled, NOT 0.1 Vpp): u* = off_coordinate, D* = off_d.
After a setpoint change u and D relax to (u*, D*) with
    k(t) = a exp(-t / tau_fast) + (1 - a) exp(-t / tau_slow)
(one constant when a = 1). A slow drift is a random walk added to u by the backend.

Locality D (TMDP) is defined on the lab's 4x4 square geometry. The twin maps D to the
interaction length ell of the thin-scatterer envelope whose EXPECTED MEASURED locality on
that reference grid is D (``expected_locality``), so other grid sizes use the same
physical ell. The microscopic speckle is a complex Gaussian
process in u (random Fourier features): field correlation exp(-du^2 / (2 lambda^2)), so
different voltages and different histories at one voltage give different speckle. A
change of D (envelope) decorrelates the pattern too; the calibration accounts for both.
"""

import math
from dataclasses import dataclass
from functools import cache
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from experimental_system.schemas.common import Contract
from experimental_system.scientific_core.transmission import interaction_envelope
from experimental_system.scientific_core.types import ComplexArray, FloatArray

Branch = Literal["up", "down", "off"]

_ELL_MIN, _ELL_MAX = 0.05, 100.0  # macro-pixels; range of the ell(D) table
_N_ELL = 160  # ell grid of the table (interpolation error < 1e-3 in D)
_N_S = 400  # log grid of the locality integral


class LccTwinParams(Contract):
    """Fitted parameters of the twin (configs/worlds/lcc_twin.yaml)."""

    source: str = Field(min_length=1)  # provenance of the fitted numbers
    reference_grid_side: int = Field(default=4, ge=2)  # geometry on which D is defined
    up_vpp: list[float] = Field(min_length=2)
    up_d: list[float] = Field(min_length=2)
    down_vpp: list[float] = Field(min_length=2)
    down_d: list[float] = Field(min_length=2)
    off_d: float = Field(gt=0, le=1)
    off_coordinate: float  # u of the OFF state, Vpp-equivalent
    hysteresis_offset: float  # u*(down) = down_gain * V + hysteresis_offset
    down_gain: float = Field(default=1.0, ge=0)  # d u*(down) / dV
    fast_fraction: float = Field(ge=0, le=1)
    tau_fast_s: float = Field(gt=0)
    tau_slow_s: float = Field(gt=0)
    correlation_length: float = Field(gt=0)  # lambda, Vpp-equivalent
    drift_rate: float = Field(ge=0)  # random walk of u, Vpp-equivalent / sqrt(s)
    n_features: int = Field(default=64, ge=8)

    @model_validator(mode="after")
    def _check_curves(self) -> "LccTwinParams":
        floor = 1.0 / self.reference_grid_side**2
        for name, vpp, d in (("up", self.up_vpp, self.up_d), ("down", self.down_vpp, self.down_d)):
            if len(vpp) != len(d):
                raise ValueError(f"{name}_vpp and {name}_d differ in length")
            if any(b <= a for a, b in zip(vpp, vpp[1:], strict=False)):
                raise ValueError(f"{name}_vpp must be strictly increasing")
            if any(not floor <= x <= 1.0 for x in d):
                raise ValueError(f"{name}_d values must lie in [1/N, 1] = [{floor:.4f}, 1]")
        if self.off_d < floor:
            raise ValueError(f"off_d must be >= 1/N = {floor:.4f}")
        return self


@dataclass(frozen=True)
class CellState:
    """Where the cell is heading and where it started from at the last change."""

    setpoint: float | None  # Vpp; None = generator output off
    branch: Branch
    u_from: float
    d_from: float
    u_to: float
    d_to: float
    changed_at_s: float


def equilibrium(
    params: LccTwinParams, setpoint: float | None, branch: Branch
) -> tuple[float, float]:
    """(u*, D*) for a setpoint held forever on a branch."""
    if setpoint is None or branch == "off":
        return params.off_coordinate, params.off_d
    if branch == "up":
        return setpoint, float(np.interp(setpoint, params.up_vpp, params.up_d))
    d = float(np.interp(setpoint, params.down_vpp, params.down_d))
    return params.down_gain * setpoint + params.hysteresis_offset, d


def relaxation(params: LccTwinParams, elapsed_s: float) -> float:
    """Remaining fraction k(t) of a step change, 1 at t = 0 and -> 0 when settled."""
    t = max(elapsed_s, 0.0)
    a = params.fast_fraction
    return a * math.exp(-t / params.tau_fast_s) + (1 - a) * math.exp(-t / params.tau_slow_s)


def initial_state(params: LccTwinParams) -> CellState:
    """A settled OFF cell (generator output never enabled)."""
    u, d = params.off_coordinate, params.off_d
    return CellState(None, "off", u, d, u, d, changed_at_s=-math.inf)


def state_at(params: LccTwinParams, state: CellState, now_s: float) -> tuple[float, float]:
    """(u, D) at time ``now_s`` (without drift)."""
    if math.isinf(state.changed_at_s):
        return state.u_to, state.d_to
    k = relaxation(params, now_s - state.changed_at_s)
    return (
        state.u_to + (state.u_from - state.u_to) * k,
        state.d_to + (state.d_from - state.d_to) * k,
    )


def change_setpoint(
    params: LccTwinParams, state: CellState, setpoint: float | None, now_s: float
) -> CellState:
    """New state after the generator moves to ``setpoint`` (None = output off) at now_s.

    Branch rule: off if the output is off; up when coming from OFF or increasing; down when
    decreasing; an unchanged setpoint keeps the state (no new transient).
    """
    if setpoint == state.setpoint:
        return state
    if setpoint is None:
        branch: Branch = "off"
    elif state.setpoint is None or setpoint > state.setpoint:
        branch = "up"
    else:
        branch = "down"
    u_now, d_now = state_at(params, state, now_s)
    u_to, d_to = equilibrium(params, setpoint, branch)
    return CellState(setpoint, branch, u_now, d_now, u_to, d_to, changed_at_s=now_s)


def expected_locality(ell: float, grid_side: int) -> float:
    """Expected measured locality D of a thin scatterer with interaction length ``ell`` on a
    square grid with camera = SLM grid (the lab's TMDP geometry).

    D is a statistic of one speckle realisation: mean over outputs m of
    p_m = c_m X_m / sum_i c_i X_i with c_i = w_mi^2 and i.i.d. X_i ~ Exp(1) (|g|^2).
    Its expectation is NOT the envelope ratio c_m / sum_i c_i (that overestimates D, e.g.
    0.82 instead of 0.70); it is the exact one-dimensional integral
        E[p_m] = int_0^inf c_m / (1 + s c_m)^2 * prod_{i != m} 1 / (1 + s c_i) ds,
    evaluated on a log grid in s (checked against Monte Carlo to ~1e-3).
    """
    c = interaction_envelope(grid_side, grid_side, ell) ** 2
    c = c / c.max(axis=1, keepdims=True)  # scale-free; keeps the integrand well conditioned
    own = np.diag(c)
    s = np.logspace(-8.0, 10.0, _N_S)
    log_prod = np.log1p(s[:, None, None] * c[None]).sum(axis=2)  # (S, M), all i
    # prod_{i != m} / (1 + s c_m)^2 = prod_all / (1 + s c_m); "* s" turns ds into d ln s.
    integrand = own[None] / (1.0 + s[:, None] * own[None]) * np.exp(-log_prod) * s[:, None]
    return float(np.trapezoid(integrand, np.log(s), axis=0).mean())


@cache
def _locality_table(grid_side: int) -> tuple[FloatArray, FloatArray]:
    """(log ell, expected D) on a fixed grid, D decreasing; computed once per grid."""
    log_ell = np.linspace(math.log(_ELL_MIN), math.log(_ELL_MAX), _N_ELL)
    d = np.array([expected_locality(math.exp(x), grid_side) for x in log_ell])
    return log_ell, d


def ell_for_d(d: float, grid_side: int) -> float:
    """Interaction length whose expected measured locality is ``d`` (interpolated in
    log ell; D falls with ell). Clipped to the table's ell range."""
    floor = 1.0 / grid_side**2
    if not floor < d <= 1.0:
        raise ValueError(f"D must lie in (1/N, 1] = ({floor:.4f}, 1], got {d}")
    log_ell, table = _locality_table(grid_side)
    # np.interp needs increasing x: walk the table backwards.
    return math.exp(float(np.interp(d, table[::-1], log_ell[::-1])))


def envelope_correlation(ell_a: float, ell_b: float, grid_side: int) -> float:
    """Expected r of two speckle patterns with the SAME disorder g but different envelopes.

    Per output m the field correlation is rho_m = sum_i w^a_mi w^b_mi /
    sqrt(sum_i (w^a_mi)^2 sum_i (w^b_mi)^2); the intensity correlation of a circular
    Gaussian field is |rho_m|^2, pooled over the outputs (equal mean intensity, rows are
    normalised). Square reference grid, camera = SLM grid.
    """
    wa = interaction_envelope(grid_side, grid_side, ell_a)
    wb = interaction_envelope(grid_side, grid_side, ell_b)
    rho = (wa * wb).sum(axis=1) / np.sqrt((wa**2).sum(axis=1) * (wb**2).sum(axis=1))
    return float(np.mean(rho**2))


@dataclass(frozen=True)
class LocalityCorrelation:
    """C(D_a, D_b) = envelope_correlation for two localities, fast for the calibration's
    random search. C has a ridge C = 1 on the diagonal, so it is stored as
    C = exp(-kappa * delta^2) with kappa tabulated (bilinear) over the mean
    m = (D_a + D_b) / 2 and the difference delta = |D_a - D_b|: exact 1 for equal D."""

    lo: float
    hi: float
    kappa: FloatArray  # (G, G): [mean index, delta index]

    @classmethod
    def create(cls, grid_side: int, n: int = 64) -> "LocalityCorrelation":
        lo = 1.0 / grid_side**2 + 1e-3
        hi = float(_locality_table(grid_side)[1].max())
        means = np.linspace(lo, hi, n)
        deltas = np.linspace(0.0, hi - lo, n)
        kappa = np.empty((n, n))
        for i, m in enumerate(means):
            for j, d in enumerate(deltas):
                half = max(d, 1e-3) / 2
                a, b = max(lo, m - half), min(hi, m + half)
                if b - a < 1e-4:  # the corner outside the range: shift inside
                    a, b = (hi - 1e-3, hi) if m > (lo + hi) / 2 else (lo, lo + 1e-3)
                c = envelope_correlation(
                    ell_for_d(a, grid_side), ell_for_d(b, grid_side), grid_side
                )
                kappa[i, j] = -math.log(max(c, 1e-12)) / (b - a) ** 2
        return cls(lo, hi, kappa)

    def __call__(self, d_a: npt.ArrayLike, d_b: npt.ArrayLike) -> FloatArray:
        a, b = np.broadcast_arrays(np.asarray(d_a, float), np.asarray(d_b, float))
        a, b = np.clip(a, self.lo, self.hi), np.clip(b, self.lo, self.hi)
        delta = np.abs(a - b)
        n = self.kappa.shape[0]
        step = (self.hi - self.lo) / (n - 1)
        x = np.clip(((a + b) / 2 - self.lo) / step, 0, n - 1 - 1e-9)
        y = np.clip(delta / step, 0, n - 1 - 1e-9)
        i, j = x.astype(int), y.astype(int)
        fx, fy = x - i, y - j
        k = self.kappa
        top = k[i, j] * (1 - fy) + k[i, j + 1] * fy
        bottom = k[i + 1, j] * (1 - fy) + k[i + 1, j + 1] * fy
        kappa = top * (1 - fx) + bottom * fx
        return np.asarray(np.exp(-kappa * delta**2), dtype=np.float64)


@dataclass(frozen=True)
class SpeckleProcess:
    """Microscopic disorder g(u), (M, N): complex Gaussian process in u with unit variance
    per entry and field correlation ~exp(-du^2 / (2 lambda^2))."""

    frequencies: FloatArray  # (K,), rad per Vpp-equivalent
    amplitudes: ComplexArray  # (K, M, N), i.i.d. CN(0, 1)

    @classmethod
    def create(
        cls, shape: tuple[int, int], params: LccTwinParams, rng: np.random.Generator
    ) -> "SpeckleProcess":
        k = params.n_features
        frequencies = rng.normal(0.0, 1.0 / params.correlation_length, size=k)
        real = rng.standard_normal((k, *shape))
        imag = rng.standard_normal((k, *shape))
        amplitudes = np.asarray((real + 1j * imag) / math.sqrt(2.0), dtype=np.complex128)
        return cls(np.asarray(frequencies, dtype=np.float64), amplitudes)

    def at(self, u: float) -> ComplexArray:
        phases = np.exp(1j * self.frequencies * u) / math.sqrt(len(self.frequencies))
        return np.asarray(np.tensordot(phases, self.amplitudes, axes=1), dtype=np.complex128)


def intensity_correlation(delta_u: float | FloatArray, params: LccTwinParams) -> FloatArray:
    """Expected Pearson r of two fully developed speckle patterns whose states differ by
    du at the same envelope: |field correlation|^2 = exp(-du^2 / lambda^2). A change of
    locality multiplies it by LocalityCorrelation (used by the calibration)."""
    du = np.asarray(delta_u, dtype=np.float64)
    return np.asarray(np.exp(-(du**2) / params.correlation_length**2), dtype=np.float64)


def drift_correlation(elapsed_s: float | FloatArray, params: LccTwinParams) -> FloatArray:
    """Expected r between frames ``elapsed_s`` apart under drift only: for a random walk
    du ~ N(0, s^2 t), E[exp(-du^2 / lambda^2)] = 1 / sqrt(1 + 2 s^2 t / lambda^2)."""
    t = np.asarray(elapsed_s, dtype=np.float64)
    ratio = 2.0 * params.drift_rate**2 * np.maximum(t, 0.0) / params.correlation_length**2
    return np.asarray(1.0 / np.sqrt(1.0 + ratio), dtype=np.float64)
