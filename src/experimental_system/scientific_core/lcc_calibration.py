"""Fitting the LCC twin (scientific_core.lcc_twin) to measured curves.

Pure functions; the lab files are read by scripts/calibrate_lcc_twin.py.

Two independent fits:
- Locality curves D(V) per branch: weighted least squares of a piecewise-linear curve with
  fixed knots (weights 1 / sd^2) to the per-voltage means.
- Drift: from a stage without a setpoint change (OFF baseline), r(t) = c / sqrt(1 + 2 rho t)
  with rho = drift_rate^2 / lambda^2 (1-D least squares).
- Kinetics from a fixed-mask time series along one voltage path: the twin's coordinate
  u(t) predicts the pixel correlation of every frame with the stage's first frame,
      r(t) = c * exp(-(u(t) - u(t0))^2 / lambda^2) / sqrt(1 + 2 rho (t - t0)),
  where c is the frame-to-frame ceiling of the stage (measured, not fitted).
  Correlations between two stages (same setpoint, two histories) enter the same way.
  The remaining parameters are found by a seeded random search with shrinking bounds
  (no scipy dependency), several seeds; parameters may be pinned (``fixed``).
Changes of D within a stage are ignored for the kinetics (a stated simplification).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from experimental_system.scientific_core.types import FloatArray

KINETIC_NAMES = (
    "off_coordinate",
    "hysteresis_offset",
    "down_gain",
    "fast_fraction",
    "tau_fast_s",
    "tau_slow_s",
    "correlation_length",
    "drift_ratio",
)
# (low, high, log-scale) search bounds
KINETIC_BOUNDS: dict[str, tuple[float, float, bool]] = {
    "off_coordinate": (-3.0, 3.0, False),
    "hysteresis_offset": (-2.0, 2.0, False),
    "down_gain": (0.0, 1.5, False),
    "fast_fraction": (0.0, 1.0, False),
    "tau_fast_s": (0.2, 30.0, True),
    "tau_slow_s": (10.0, 3000.0, True),
    "correlation_length": (0.02, 3.0, True),
    "drift_ratio": (1e-8, 1e-2, True),
}


def fit_branch_curve(
    vpp: Sequence[float] | FloatArray,
    mean: Sequence[float] | FloatArray,
    sd: Sequence[float] | FloatArray,
    knots: Sequence[float],
    *,
    floor: float,
    sd_floor: float = 0.01,
) -> FloatArray:
    """Knot values of the piecewise-linear D(V) closest to the data (weights 1 / sd^2),
    clipped to [floor, 1]. Outside the knots the curve is flat (np.interp)."""
    x = np.asarray(vpp, dtype=np.float64)
    k = np.asarray(knots, dtype=np.float64)
    if np.any(np.diff(k) <= 0):
        raise ValueError("knots must be strictly increasing")
    basis = np.stack([np.interp(x, k, np.eye(len(k))[j]) for j in range(len(k))], axis=1)
    weights = 1.0 / np.maximum(np.asarray(sd, dtype=np.float64), sd_floor)
    solution, *_ = np.linalg.lstsq(
        basis * weights[:, None], np.asarray(mean, dtype=np.float64) * weights, rcond=None
    )
    return np.asarray(np.clip(solution, floor, 1.0), dtype=np.float64)


@dataclass(frozen=True)
class Stage:
    """One dwell at a setpoint (None = output off) with sampled frame correlations."""

    name: str
    setpoint: float | None
    change_s: float  # absolute time of the setpoint change
    times_s: FloatArray  # absolute times of the sampled frames; [0] is the first frame
    r_to_first: FloatArray  # measured r of each sampled frame with the first frame
    ceiling: float  # frame-to-frame r ceiling of the stage (noise), measured


@dataclass(frozen=True)
class CrossStage:
    """Measured r between a frame of stage ``a`` and a frame of stage ``b``."""

    a: int
    b: int
    time_a_s: float
    time_b_s: float
    r: float


@dataclass(frozen=True)
class KineticsFit:
    values: dict[str, float]
    loss: float


def _branches(stages: Sequence[Stage]) -> list[str]:
    """Same rule as lcc_twin.change_setpoint, starting from a settled OFF cell."""
    out, previous = [], None
    for stage in stages:
        if stage.setpoint is None:
            out.append("off")
        elif previous is None or stage.setpoint > previous:
            out.append("up")
        elif stage.setpoint < previous:
            out.append("down")
        else:
            out.append(out[-1] if out else "up")
        previous = stage.setpoint
    return out


def coordinates(stages: Sequence[Stage], p: dict[str, FloatArray]) -> list[FloatArray]:
    """u at every sampled frame, (P, T_stage) per stage, for P candidate parameter sets.

    The cell is a settled OFF cell before the first stage.
    """
    u_off = p["off_coordinate"]
    tau_f, tau_s = p["tau_fast_s"][:, None], p["tau_slow_s"][:, None]

    def k(dt: FloatArray, a: FloatArray) -> FloatArray:
        dt = np.maximum(dt, 0.0)
        return np.asarray(a * np.exp(-dt / tau_f) + (1 - a) * np.exp(-dt / tau_s), dtype=np.float64)

    a = p["fast_fraction"][:, None]

    u_from, u_to = u_off.copy(), u_off.copy()
    change: float | None = None  # time of the last setpoint change; None = settled
    previous: float | None = None  # OFF
    out = []
    for stage, branch in zip(stages, _branches(stages), strict=True):
        if stage.setpoint != previous:
            if change is None:
                u_now = u_to
            else:
                u_now = u_to + (u_from - u_to) * k(np.array([stage.change_s - change]), a)[:, 0]
            if branch == "off":
                target = u_off
            elif branch == "up":
                target = np.full_like(u_off, float(stage.setpoint or 0.0))
            else:
                target = p["down_gain"] * float(stage.setpoint or 0.0) + p["hysteresis_offset"]
            u_from, u_to, change = u_now, target, stage.change_s
            previous = stage.setpoint
        if change is None:
            out.append(np.repeat(u_to[:, None], len(stage.times_s), axis=1))
        else:
            dt = stage.times_s[None, :] - change
            out.append(u_to[:, None] + (u_from - u_to)[:, None] * k(dt, a))
    return out


def predict(
    stages: Sequence[Stage], cross: Sequence[CrossStage], p: dict[str, FloatArray]
) -> tuple[list[FloatArray], FloatArray]:
    """Predicted r_to_first per stage (P, T) and cross-stage r (P, C)."""
    lam2 = p["correlation_length"][:, None] ** 2
    rho = p["drift_ratio"][:, None]
    us = coordinates(stages, p)
    per_stage = []
    for stage, u in zip(stages, us, strict=True):
        du = u - u[:, :1]
        dt = stage.times_s[None, :] - stage.times_s[0]
        per_stage.append(stage.ceiling * np.exp(-(du**2) / lam2) / np.sqrt(1 + 2 * rho * dt))
    cross_pred = []
    for c in cross:
        ua = _u_at(stages, us, c.a, c.time_a_s)
        ub = _u_at(stages, us, c.b, c.time_b_s)
        ceiling = 0.5 * (stages[c.a].ceiling + stages[c.b].ceiling)
        dt = abs(c.time_b_s - c.time_a_s)
        cross_pred.append(
            ceiling * np.exp(-((ua - ub) ** 2) / lam2[:, 0]) / np.sqrt(1 + 2 * rho[:, 0] * dt)
        )
    p_count = len(p["correlation_length"])
    cross_array = np.stack(cross_pred, axis=1) if cross_pred else np.zeros((p_count, 0))
    return per_stage, np.asarray(cross_array, dtype=np.float64)


def _u_at(stages: Sequence[Stage], us: list[FloatArray], index: int, time_s: float) -> FloatArray:
    """u of stage ``index`` at its sampled frame nearest to ``time_s``."""
    j = int(np.argmin(np.abs(stages[index].times_s - time_s)))
    return us[index][:, j]


def loss(
    stages: Sequence[Stage], cross: Sequence[CrossStage], p: dict[str, FloatArray]
) -> FloatArray:
    """Mean squared r error; every stage and every cross point weigh the same."""
    per_stage, cross_pred = predict(stages, cross, p)
    terms = [
        np.mean((pred - s.r_to_first[None, :]) ** 2, axis=1)
        for pred, s in zip(per_stage, stages, strict=True)
    ]
    terms += [(cross_pred[:, j] - c.r) ** 2 for j, c in enumerate(cross)]
    return np.asarray(np.mean(np.stack(terms, axis=1), axis=1), dtype=np.float64)


def fit_drift(stage: Stage) -> float:
    """drift_ratio rho of a stage without a setpoint change (pure drift):
    r(t) = c / sqrt(1 + 2 rho t), least squares on a log grid of rho."""
    rhos = np.geomspace(1e-9, 1e-1, 2001)
    dt = stage.times_s - stage.times_s[0]
    pred = stage.ceiling / np.sqrt(1 + 2 * rhos[:, None] * dt[None, :])
    return float(rhos[int(np.argmin(np.mean((pred - stage.r_to_first) ** 2, axis=1)))])


def fit_kinetics(
    stages: Sequence[Stage],
    cross: Sequence[CrossStage],
    *,
    fixed: dict[str, float] | None = None,
    seeds: Sequence[int] = (0, 1, 2, 3),
    samples: int = 50000,
    rounds: int = 10,
    shrink: float = 0.5,
) -> list[KineticsFit]:
    """Seeded random search with shrinking bounds, one run per seed; best first.

    ``fixed`` pins parameters. Different seeds that end with similar losses but different
    values show which parameters the data do not determine.
    """
    fits = [_search(stages, cross, fixed or {}, seed, samples, rounds, shrink) for seed in seeds]
    return sorted(fits, key=lambda f: f.loss)


def _search(
    stages: Sequence[Stage],
    cross: Sequence[CrossStage],
    fixed: dict[str, float],
    seed: int,
    samples: int,
    rounds: int,
    shrink: float,
) -> KineticsFit:
    rng = np.random.default_rng(seed)
    bounds = {
        name: (fixed[name], fixed[name], False) if name in fixed else KINETIC_BOUNDS[name]
        for name in KINETIC_NAMES
    }
    best: dict[str, float] = {}
    best_loss = math.inf
    for _ in range(rounds):
        candidates: dict[str, FloatArray] = {}
        for name, (low, high, log) in bounds.items():
            if low == high:
                values = np.full(samples, low)
            elif log:
                values = np.exp(rng.uniform(math.log(low), math.log(high), samples))
            else:
                values = rng.uniform(low, high, samples)
            if best:  # always keep the incumbent
                values[0] = best[name]
            candidates[name] = np.asarray(values, dtype=np.float64)
        losses = loss(stages, cross, candidates)
        i = int(np.argmin(losses))
        if losses[i] <= best_loss:
            best_loss = float(losses[i])
            best = {name: float(candidates[name][i]) for name in KINETIC_NAMES}
        new_bounds = {}
        for name, (low, high, log) in bounds.items():
            if low == high:
                new_bounds[name] = (low, high, log)
                continue
            lo0, hi0, _ = KINETIC_BOUNDS[name]
            centre = best[name]
            if log:
                half = shrink * (math.log(high) - math.log(low)) / 2
                lo = max(lo0, math.exp(math.log(centre) - half))
                hi = min(hi0, math.exp(math.log(centre) + half))
            else:
                half = shrink * (high - low) / 2
                lo, hi = max(lo0, centre - half), min(hi0, centre + half)
            new_bounds[name] = (lo, hi, log)
        bounds = new_bounds
    return KineticsFit(values=best, loss=best_loss)
