"""Simulation backend: simulated optical setup + deterministic high-level procedures.

The *world* (which scattering medium is installed, noise, camera size, seeds) is fixed by
the scenario / CLI, never by the agents - just like the physical medium in a lab. Agents
control only what the Device Registry exposes.

SIMULATION HYPOTHESIS (not confirmed physics): the generator amplitude sets the interaction
length ell of the thin scattering medium,
    ell = ell_min + (ell_max - ell_min) * min(amplitude / amplitude_for_ell_max, 1)
when the generator output is on, and ell = ell_min when it is off. The thick (UTC) medium
ignores the generator.

SIMULATION HYPOTHESIS: the camera also sees a static coherent background b (M,) that does
not pass through the SLM-controlled pixels (the lab fit models it as the extra "ones"
column, TM_PROTOCOL_NOTES.md section 3): E = T x + b. b = background_amplitude * CN(0, 1)
per camera mode, fixed by medium_seed and independent of the generator. The amplitude is in
units of the RMS scattered field (every mode of T x has mean intensity ~1).

SIMULATION HYPOTHESIS: the "lcc" medium is the phenomenological digital twin of the lab's
liquid-crystal cell (scientific_core/lcc_twin.py, parameters fitted to the lab's data in
configs/worlds/lcc_twin.yaml): the generator setpoint and its history (up/down branch, OFF)
set the locality D and the speckle coordinate u, which relax with two time constants and
drift slowly. T is recomputed every ``lcc_time_step_s`` of virtual time, so a long
acquisition started before the cell settled sees a changing medium. TM measurements taken
above ``validated_max_vpp`` are flagged (``outside_validated_range``): the lab's fits fail
there for an unknown reason, which the twin does not model (open question).

VIRTUAL TIME: the simulation never sleeps. The backend keeps a virtual clock
(``clock_s``); every camera frame advances it by ``frame_period_s`` and waits (dwell)
advance it directly, so hours of lab time run in milliseconds.

Procedures run the fast inner loop here (thousands of SLM masks + camera frames) and
return only scalars and data_refs. Metrics are computed later by
``scientific_core.evaluation``.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import yaml
from pydantic import Field

from experimental_system.devices.registry import DeviceRegistry, operation_defaults, parameter_spec
from experimental_system.devices.validator import SafetyValidator
from experimental_system.optimization import OptimizationResult, make_optimizer
from experimental_system.schemas.common import Contract, ScalarValue, utc_now
from experimental_system.schemas.devices import CommandParam, DeviceCommand
from experimental_system.schemas.execution import (
    DeviceStatus,
    ExecutionError,
    ExecutionResult,
    ExecutionStatus,
    Measurement,
)
from experimental_system.scientific_core import geometry, optics, slm_masks, transmission
from experimental_system.scientific_core import lcc_twin as lt
from experimental_system.scientific_core import phase_retrieval as pr
from experimental_system.scientific_core import tm_protocol as tp
from experimental_system.scientific_core.types import (
    ComplexArray,
    CountsArray,
    FloatArray,
    IntArray,
    SpinArray,
)
from experimental_system.storage.run_store import ArrayStore

BACKEND_NAME = "simulation"
_SATURATED = optics.CAMERA_MAX_COUNTS
_MIN_SIGNAL_COUNTS = 5  # below this the procedure reports "no optical signal"


class SimulationWorld(Contract):
    """Hidden ground truth of the simulated lab (chosen by the scenario, not by agents)."""

    medium: Literal["utc", "thin", "lcc"] = "utc"
    medium_seed: int = Field(default=0, ge=0)
    noise_seed: int = Field(default=1, ge=0)
    camera_grid_side: int = Field(default=8, ge=1, le=32)
    initial_slm_grid_side: int = Field(default=4, ge=2, le=16)
    camera_gain: float = Field(default=2.0, gt=0)  # counts / (mW * ms * unit intensity)
    read_noise: float = Field(default=0.5, ge=0)
    shot_noise: float = Field(default=0.5, ge=0)
    phase_levels: int = Field(default=256, ge=2)
    ell_min: float = Field(default=0.6, gt=0)
    ell_max: float = Field(default=3.0, gt=0)
    amplitude_for_ell_max: float = Field(default=10.0, gt=0)
    background_amplitude: float = Field(default=0.0, ge=0)
    # Virtual seconds per camera frame. Default: the lab's TM acquisition, 0.03 s host pause
    # after the SLM write + one 30 fps frame (data/lab .../effective_config.json; derived,
    # unconfirmed).
    frame_period_s: float = Field(default=0.065, gt=0)
    # --- medium "lcc" (digital twin of the lab's cell) ---
    # Fitted parameters: inline (tests) or read from lcc_params_path (relative to the CWD,
    # like the other config paths).
    lcc: lt.LccTwinParams | None = None
    lcc_params_path: Path = Path("configs/worlds/lcc_twin.yaml")
    lcc_time_step_s: float = Field(default=1.0, gt=0)  # T is constant within one step
    # Above this setpoint the lab's TM fits fail (cause unknown, open question); TM
    # measurements there get outside_validated_range = 1.
    validated_max_vpp: float = Field(default=10.0, gt=0)
    offline_devices: list[str] = Field(default_factory=list)


class ProcedureError(RuntimeError):
    """Expected, reportable failure of one command (becomes an ExecutionError)."""


@dataclass
class _Calibration:
    tm: ComplexArray
    grid_side: int
    setting: object  # medium setting at calibration time (see _medium_setting)
    reference: ComplexArray  # true T when the calibration was stored (end of acquisition)


@dataclass(frozen=True)
class _SpinSearch:
    """Replicas of one Ising optimisation (shared by the two Ising procedures)."""

    results: list[OptimizationResult]
    exposure: float
    saturation: float  # fraction of evaluations with a saturated target
    repeats: CountsArray  # noise frames of the best configuration
    start_frames: int


def load_lcc_params(path: Path) -> lt.LccTwinParams:
    """Fitted twin parameters from a world config (configs/worlds/lcc_twin.yaml)."""
    if not path.is_file():
        raise FileNotFoundError(f"LCC twin parameters not found: {path}")
    return lt.LccTwinParams.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass
class _LccCell:
    """Hidden state of the simulated liquid-crystal cell (medium "lcc")."""

    params: lt.LccTwinParams
    medium_seed: int
    drift_rng: np.random.Generator
    state: lt.CellState
    drift: float = 0.0  # random-walk offset of u, Vpp-equivalent
    speckle: dict[tuple[int, int], lt.SpeckleProcess] = field(default_factory=dict)

    @classmethod
    def create(cls, params: lt.LccTwinParams, medium_seed: int, noise_seed: int) -> "_LccCell":
        # Drift is temporal noise: its own stream, separate from the camera noise.
        rng = np.random.default_rng([noise_seed, 1])
        return cls(params, medium_seed, rng, lt.initial_state(params))

    def set_generator(self, setpoint: float | None, now_s: float) -> None:
        self.state = lt.change_setpoint(self.params, self.state, setpoint, now_s)

    def advance(self, seconds: float) -> None:
        if seconds > 0 and self.params.drift_rate > 0:
            step = self.params.drift_rate * math.sqrt(seconds)
            self.drift += step * float(self.drift_rng.standard_normal())

    def locality(self, now_s: float) -> float:
        """Expected measured locality D of the cell now."""
        return lt.state_at(self.params, self.state, now_s)[1]

    def interaction_length(self, now_s: float) -> float:
        return lt.ell_for_d(self.locality(now_s), self.params.reference_grid_side)

    def tm(self, grid_side: int, camera_side: int, now_s: float) -> ComplexArray:
        u, d = lt.state_at(self.params, self.state, now_s)
        shape = (camera_side**2, grid_side**2)
        if shape not in self.speckle:
            rng = np.random.default_rng([self.medium_seed, shape[1], 1])
            self.speckle[shape] = lt.SpeckleProcess.create(shape, self.params, rng)
        g = self.speckle[shape].at(u + self.drift)
        ell = lt.ell_for_d(d, self.params.reference_grid_side)
        return transmission.thin_scatterer_matrix(g, grid_side, camera_side, ell)


@dataclass
class _Output:
    measurements: list[Measurement]


@dataclass(frozen=True)
class _LabTm:
    """One TM acquired and fitted with the lab's protocol."""

    codes: npt.NDArray[np.uint8]  # (L, N) acquisition order
    phases: FloatArray  # (L, N)
    frames: CountsArray  # (L * repeats, M)
    observed: FloatArray  # (L, M) repeat-averaged counts
    coefficients: ComplexArray  # (N + 1, M), lab axes, background in row N
    counts: tp.SplitCounts
    exposure: float

    @property
    def estimate(self) -> ComplexArray:
        """Our axes: T is (M, N) without the background row."""
        n = self.codes.shape[1]
        return np.ascontiguousarray(self.coefficients[:n].T)


class SimulationBackend:
    """Implements ``ExecutionBackend`` for the simulated optical setup."""

    def __init__(self, registry: DeviceRegistry, world: SimulationWorld, store: ArrayStore) -> None:
        self._registry = registry
        self._validator = SafetyValidator(registry)
        self._world = world
        self._store = store
        self._camera = optics.CameraModel(world.camera_gain, world.read_noise, world.shot_noise)
        self._noise_rng = np.random.default_rng(world.noise_seed)
        self._random_parts: dict[int, ComplexArray] = {}
        self._cell: _LccCell | None = None
        if world.medium == "lcc":
            params = world.lcc or load_lcc_params(world.lcc_params_path)
            self._cell = _LccCell.create(params, world.medium_seed, world.noise_seed)
        # device state
        self.laser_on = False
        self.laser_power = 0.0
        self.grid_side = world.initial_slm_grid_side
        self.generator_amplitude = 0.0
        # recorded only: no simulated medium depends on the drive frequency
        frequency = parameter_spec(registry, "sim_generator", "configure", "frequency")
        default_frequency = frequency.default if frequency is not None else None
        self.generator_frequency = (
            float(default_frequency) if isinstance(default_frequency, int | float) else 7000.0
        )
        self.generator_on = False
        self.exposure = 1.0
        self._mask: FloatArray | None = None
        self._calibration: _Calibration | None = None
        self.frames = 0
        self.clock_s = 0.0  # virtual time, seconds since the backend was created
        exposure_spec = parameter_spec(registry, "sim_camera", "set_exposure", "exposure")
        self._exposure_min = (exposure_spec.minimum if exposure_spec else None) or 0.01
        self._exposure_max = (exposure_spec.maximum if exposure_spec else None) or 100.0

    # --- ExecutionBackend --------------------------------------------------------------------

    @property
    def name(self) -> str:
        return BACKEND_NAME

    def device_status(self, device_ids: Sequence[str] | None = None) -> list[DeviceStatus]:
        ids = (
            list(device_ids)
            if device_ids is not None
            else [d.device_id for d in self._registry.list_devices()]
        )
        statuses = []
        for device_id in ids:
            if self._registry.get_device(device_id) is None:
                statuses.append(
                    DeviceStatus(device_id=device_id, state="offline", message="unknown device")
                )
            elif device_id in self._world.offline_devices:
                statuses.append(
                    DeviceStatus(device_id=device_id, state="offline", message="not responding")
                )
            else:
                statuses.append(
                    DeviceStatus(device_id=device_id, state="ok", message=self._describe(device_id))
                )
        return statuses

    def execute(self, commands: Sequence[DeviceCommand]) -> ExecutionResult:
        started = utc_now()
        measurements: list[Measurement] = []
        errors: list[ExecutionError] = []
        done = 0
        for index, command in enumerate(commands):
            # Defense in depth: never trust the caller, re-validate every command.
            check = self._validator.validate(command)
            try:
                if not check.accepted:
                    reasons = "; ".join(v.message for v in check.violations)
                    raise ProcedureError(f"rejected by safety validator: {reasons}")
                if command.device_id in self._world.offline_devices:
                    raise ProcedureError(f"device {command.device_id!r} is offline")
                produced = self._dispatch(command).measurements
                measurements.extend(m.model_copy(update={"command_index": index}) for m in produced)
                done += 1
            except ProcedureError as exc:
                errors.append(
                    ExecutionError(
                        message=str(exc), step_id=command.step_id, device_id=command.device_id
                    )
                )
                break  # later commands may depend on this one
        if not errors:
            status = ExecutionStatus.SUCCESS
        elif done:
            status = ExecutionStatus.PARTIAL
        else:
            status = ExecutionStatus.FAILED
        return ExecutionResult(
            backend=self.name,
            status=status,
            measurements=measurements,
            device_statuses=self.device_status(),
            errors=errors,
            started_at=started,
            finished_at=utc_now(),
        )

    # --- dispatch ----------------------------------------------------------------------------

    def _dispatch(self, command: DeviceCommand) -> _Output:
        params = dict(operation_defaults(self._registry, command.device_id, command.operation))
        params.update({k: v.value for k, v in command.parameters.items()})
        handlers: dict[tuple[str, str], Callable[[str, dict[str, ScalarValue]], _Output]] = {
            ("sim_laser", "set_emission"): self._laser_emission,
            ("sim_laser", "set_power"): self._laser_power,
            ("sim_slm", "configure"): self._slm_configure,
            ("sim_generator", "configure"): self._generator_configure,
            ("sim_generator", "set_output"): self._generator_output,
            ("sim_generator", "set_voltage"): self._generator_set_voltage,
            ("sim_camera", "set_exposure"): self._camera_exposure,
            ("sim_camera", "capture"): self._camera_capture,
            ("procedures", "calibrate_transmission_matrix"): self._calibrate,
            ("procedures", "run_ising_optimization"): self._run_ising,
            ("procedures", "run_lab_ising"): self._run_lab_ising,
            ("procedures", "focus"): self._focus,
            ("procedures", "reset_cell"): self._reset_cell,
            ("procedures", "qualify_cell"): self._qualify_cell,
            ("procedures", "tm_voltage_sweep"): self._tm_voltage_sweep,
            ("procedures", "voltage_history"): self._voltage_history,
        }
        handler = handlers.get((command.device_id, command.operation))
        if handler is None:
            raise ProcedureError(
                f"{command.device_id}.{command.operation} is not implemented by the simulation"
            )
        return handler(command.step_id, params)

    # --- simple devices ----------------------------------------------------------------------

    def _laser_emission(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        self.laser_on = bool(p["enabled"])
        return _Output([])

    def _laser_power(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        self.laser_power = float(p["power"])
        return _Output([])

    def _slm_configure(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        side = int(p["grid_side"])
        if side != self.grid_side:
            self.grid_side = side
            self._mask = None
            self._calibration = None  # a different SLM grid invalidates the calibration
        return _Output([])

    def _generator_configure(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        self.generator_amplitude = float(p["amplitude"])
        self.generator_frequency = float(p["frequency"])
        self._generator_changed()
        return _Output([])

    def _generator_output(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        self.generator_on = bool(p["enabled"])
        self._generator_changed()
        self.advance(float(p["dwell"]))
        return _Output([])

    def _generator_set_voltage(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        self.generator_amplitude = float(p["amplitude"])
        self.generator_on = True
        self._generator_changed()
        self.advance(float(p["dwell"]))
        return _Output([])

    def _generator_changed(self) -> None:
        """The cell sees a new setpoint (None = output off) at the current virtual time."""
        if self._cell is not None:
            setpoint = self.generator_amplitude if self.generator_on else None
            self._cell.set_generator(setpoint, self.clock_s)

    def _camera_exposure(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        self.exposure = float(p["exposure"])
        return _Output([])

    def _camera_capture(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        n = self.grid_side**2
        mask = self._mask if self._mask is not None else self._rng_for(0).uniform(0, 2 * np.pi, n)
        frame = self._measure(mask[None, :], self.exposure)[0]
        ref = self._store.save_array(f"{step}_frame", frame)
        return _Output(
            [
                self._m(step, "sim_camera", "frame", float(frame.size), data_ref=ref),
                self._m(step, "sim_camera", "mean_counts", float(frame.mean()), unit="counts"),
                self._m(
                    step, "sim_camera", "saturation_fraction", optics.saturation_fraction(frame)
                ),
                self._m(step, "sim_camera", "n_frames", 1.0),
            ]
        )

    # --- physics of the simulated world ------------------------------------------------------

    @property
    def interaction_length(self) -> float | None:
        """Current ell of the thin or lcc medium (None for the UTC medium)."""
        w = self._world
        if self._cell is not None:
            return self._cell.interaction_length(self.clock_s)
        if w.medium != "thin":
            return None
        if not self.generator_on:
            return w.ell_min
        frac = min(max(self.generator_amplitude, 0.0) / w.amplitude_for_ell_max, 1.0)
        return w.ell_min + (w.ell_max - w.ell_min) * frac

    @property
    def locality(self) -> float | None:
        """Expected measured locality D of the lcc medium now (None for other media)."""
        return self._cell.locality(self.clock_s) if self._cell is not None else None

    @property
    def outside_validated_range(self) -> bool:
        """The generator is above the setpoint range where the lab's TM fits hold."""
        return self.generator_on and self.generator_amplitude > self._world.validated_max_vpp

    def _medium_setting(self) -> object:
        """What a calibration is valid for: the ell of the thin medium; for lcc the cell's
        whole state (history matters: a new setpoint invalidates T even if it comes back)."""
        if self._cell is not None:
            return self._cell.state
        return self.interaction_length

    def true_tm(self) -> ComplexArray:
        """Ground-truth T for the current SLM grid and medium setting (simulation only)."""
        if self._cell is not None:
            return self._cell.tm(self.grid_side, self._world.camera_grid_side, self.clock_s)
        n = self.grid_side**2
        m = self._world.camera_grid_side**2
        if n not in self._random_parts:
            rng = np.random.default_rng([self._world.medium_seed, n])
            self._random_parts[n] = transmission.circular_gaussian((m, n), rng)
        g = self._random_parts[n]
        ell = self.interaction_length
        if ell is None:
            return np.asarray(g / np.sqrt(n), dtype=np.complex128)
        return transmission.thin_scatterer_matrix(
            g, self.grid_side, self._world.camera_grid_side, ell
        )

    def true_background(self) -> ComplexArray:
        """Ground-truth coherent background b, shape (M,) (simulation only)."""
        m = self._world.camera_grid_side**2
        # Three-element seed: a stream separate from the (medium_seed, N) parts of T.
        rng = np.random.default_rng([self._world.medium_seed, 0, m])
        return self._world.background_amplitude * transmission.circular_gaussian((m, 1), rng)[:, 0]

    def _measure(self, phases: FloatArray, exposure: float) -> CountsArray:
        """Display masks (K, N) on the SLM, capture K frames (K, M).

        A static medium is one chunk; the lcc medium changes in time, so T is recomputed
        every lcc_time_step_s (frames within a chunk share one T)."""
        w = self._world
        shown = optics.quantize_phases(phases, w.phase_levels)
        chunk = len(shown)
        if self._cell is not None:
            chunk = max(1, int(w.lcc_time_step_s / w.frame_period_s))
        power = self.laser_power if self.laser_on else 0.0
        frames = []
        for start in range(0, len(shown), chunk):
            part = shown[start : start + chunk]
            field = optics.propagate(self.true_tm(), optics.phase_field(part))
            if w.background_amplitude > 0:
                field = field + self.true_background()[None, :]
            light = optics.intensity(field)
            frames.append(self._camera.capture(light, power, exposure, self._noise_rng))
            self.frames += len(part)
            self.advance(len(part) * w.frame_period_s)
        self._mask = shown[-1]
        return np.concatenate(frames)

    def advance(self, seconds: float) -> None:
        """Let virtual time pass (frames, dwell). Never sleeps."""
        if seconds < 0:
            raise ValueError(f"time cannot go backwards ({seconds} s)")
        self.clock_s += seconds
        if self._cell is not None:
            self._cell.advance(seconds)

    def _rng_for(self, seed: int) -> np.random.Generator:
        return np.random.default_rng([seed, self.frames])

    def _require_signal(self, frames: CountsArray) -> None:
        if int(frames.max()) < _MIN_SIGNAL_COUNTS:
            raise ProcedureError(
                "no optical signal on the camera (laser emission off or power/exposure too low)"
            )

    def _auto_exposure(self, probe_phases: FloatArray) -> float:
        """Pre-scan: scale exposure so the brightest pixel sits at 60-90% of full scale."""
        exposure = self.exposure
        for _ in range(12):
            frames = self._measure(probe_phases, exposure)
            peak = int(frames.max())
            if peak >= 0.9 * _SATURATED and exposure > self._exposure_min:
                exposure = max(self._exposure_min, exposure / 2)
            elif (
                peak < 0.6 * _SATURATED
                and exposure < self._exposure_max
                and peak >= _MIN_SIGNAL_COUNTS
            ):
                exposure = min(
                    self._exposure_max, exposure * min(2.0, 0.75 * _SATURATED / max(peak, 1))
                )
            else:
                break
        return exposure

    # --- procedures --------------------------------------------------------------------------

    def _calibrate(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        algorithm = str(p["algorithm"])
        if algorithm == "lab_multistart":
            return self._calibrate_lab(step, p)
        if algorithm not in pr.GGS_SCHEDULES:
            raise ProcedureError(f"unknown calibration algorithm {algorithm!r}")
        return self._calibrate_ggs(step, p, algorithm)

    def _calibrate_ggs(
        self, step: str, p: dict[str, ScalarValue], algorithm: pr.GGSAlgorithm
    ) -> _Output:
        n = self.grid_side**2
        n_probes = max(n, round(float(p["gamma"]) * n))
        rng = np.random.default_rng(int(p["seed"]))
        probe_phases = optics.quantize_phases(
            pr.random_phase_probes(n_probes, n, rng), self._world.phase_levels
        )
        exposure = (
            self._auto_exposure(probe_phases[:16]) if bool(p["auto_exposure"]) else self.exposure
        )
        frames = self._measure(probe_phases, exposure)
        self._require_signal(frames)
        amplitudes = np.sqrt(frames.astype(np.float64) / exposure)
        result = pr.generalized_gs(
            optics.phase_field(probe_phases),
            amplitudes,
            algorithm=algorithm,
            max_iterations=int(p["max_iterations"]),
            rng=rng,
        )
        d = "procedures"
        return self._calibration_output(
            step,
            p,
            result.tm,
            probe_phases,
            frames,
            exposure,
            [
                self._m(step, d, "calibration_iterations", float(sum(result.iterations))),
                self._m(step, d, "calibration_converged_fraction", result.converged_fraction),
            ],
        )

    def _calibrate_lab(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        """The lab's protocol (tm_protocol): coded masks, train/validation/two blind sets,
        multistart fit with a background column. Intensities stay in camera counts, the
        unit the lab fits (its flag floor of 3 counts depends on it)."""
        tm = self._lab_tm(p, int(p["seed"]))
        d = "procedures"
        save = self._store.save_array
        extra = [
            self._m(
                step,
                d,
                "tm_codes",
                float(tm.codes.size),
                data_ref=save(f"{step}_tm_codes", tm.codes),
            ),
            self._m(
                step,
                d,
                "tm_observed",
                float(tm.observed.size),
                unit="counts",
                data_ref=save(f"{step}_tm_observed", tm.observed),
            ),
            self._m(
                step,
                d,
                "tm_coefficients",
                float(tm.coefficients.size),
                data_ref=save(f"{step}_tm_coefficients", tm.coefficients),
            ),
            *self._split_measurements(step, tm.counts, int(p["repeats_per_mask"])),
            self._m(step, d, "calibration_iterations", float(tp.FIT_ITERATIONS * tp.N_STARTS)),
        ]
        return self._calibration_output(
            step, p, tm.estimate, tm.phases, tm.frames, tm.exposure, extra
        )

    def _lab_tm(self, p: dict[str, ScalarValue], seed: int) -> "_LabTm":
        """Acquire and fit one TM with the lab's protocol (shared by the procedures)."""
        n = self.grid_side**2
        n_blind = int(p["n_blind"])
        counts = tp.SplitCounts(
            train=max(n + 1, round(float(p["train_ratio"]) * n)),
            validation=int(p["n_validation"]),
            blind_full=n_blind,
            blind_half=n_blind,
        )
        codes = tp.split_codes(np.random.default_rng(seed), n, counts)
        phases = codes.astype(np.float64) * (2 * np.pi / tp.PHASE_LEVELS)
        exposure = self._auto_exposure(phases[:16]) if bool(p["auto_exposure"]) else self.exposure
        repeats = int(p["repeats_per_mask"])
        frames = self._measure(np.repeat(phases, repeats, axis=0), exposure)
        self._require_signal(frames)
        # The lab averages its repeats (raw_pixels.mean over repeats and window pixels).
        observed = frames.reshape(len(phases), repeats, -1).mean(axis=1, dtype=np.float64)
        design = tp.field(codes)
        split = counts.slices()
        train, validation = split["train"], split["validation"]
        fit = tp.fit(
            design[train],
            observed[train],
            design[validation],
            observed[validation],
            seed=seed,
        )
        return _LabTm(codes, phases, frames, observed, fit.coefficients, counts, exposure)

    def _split_measurements(
        self, step: str, counts: tp.SplitCounts, repeats: int
    ) -> list[Measurement]:
        d = "procedures"
        return [
            self._m(step, d, "tm_train_masks", float(counts.train)),
            self._m(step, d, "tm_validation_masks", float(counts.validation)),
            self._m(step, d, "tm_blind_masks", float(counts.blind_full)),
            self._m(step, d, "tm_repeats_per_mask", float(repeats)),
        ]

    def _calibration_output(
        self,
        step: str,
        p: dict[str, ScalarValue],
        estimate: ComplexArray,
        probe_phases: FloatArray,
        frames: CountsArray,
        exposure: float,
        extra: list[Measurement],
    ) -> _Output:
        """Store the calibration and report what both algorithm families share."""
        self._calibration = _Calibration(
            tm=estimate,
            grid_side=self.grid_side,
            setting=self._medium_setting(),
            reference=self.true_tm(),
        )
        if self._cell is not None:
            extra = [
                *extra,
                self._m(
                    step,
                    "procedures",
                    "outside_validated_range",
                    float(self.outside_validated_range),
                ),
            ]
        repeats = self._measure(
            np.repeat(probe_phases[:1], int(p["noise_repeats"]), axis=0), exposure
        )
        # Speckle has no target: judge the signal on the brightest 10% of modes (the grains
        # that set the dynamic range), consistently with the auto-exposure pre-scan.
        bright = np.argsort(repeats.mean(axis=0))[-max(1, repeats.shape[1] // 10) :]
        est_ref = self._store.save_array(f"{step}_tm_estimate", estimate)
        true_ref = self._store.save_array(f"{step}_tm_reference", self.true_tm())
        n_probes = len(probe_phases)  # masks; frames may hold several repeats of each
        d = "procedures"
        return _Output(
            [
                self._m(step, d, "tm_estimate", float(estimate.size), data_ref=est_ref),
                self._m(step, d, "tm_reference", float(estimate.size), data_ref=true_ref),
                *extra,
                self._m(step, d, "calibration_probes", float(n_probes)),
                self._m(step, d, "n_pixels", float(self.grid_side**2)),
                self._m(step, d, "exposure_used", exposure, unit="ms"),
                self._m(step, d, "saturation_fraction", optics.saturation_fraction(frames)),
                *self._noise_measurements(step, repeats, bright),
                self._m(step, d, "n_frames", float(len(frames) + len(repeats))),
            ]
        )

    def _targets(self, p: dict[str, ScalarValue]) -> list[int]:
        return geometry.target_modes(
            self._world.camera_grid_side,
            self.grid_side,
            int(p["n_targets"]),
            float(p["target_separation"]),
        )

    def _run_ising(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        n = self.grid_side**2
        targets = self._targets(p)
        bias = np.zeros(n)
        if str(p["bias"]) == "calibrated_tm":
            cal = self._valid_calibration()
            bias = np.asarray(-np.angle(cal.tm[targets, :].sum(axis=0)), dtype=np.float64)

        def phases_of(spins: SpinArray) -> FloatArray:
            return np.asarray(optics.spins_to_phases(spins) + bias, dtype=np.float64)

        search = self._spin_search(p, n, targets, phases_of)
        out = self._spin_search_outputs(
            step,
            search,
            targets,
            # Effective T seen by the spins (phase bias folded in): J follows from it.
            self.true_tm() * np.exp(1j * bias)[None, :],
        )
        if str(p["bias"]) == "calibrated_tm":
            stale = self._valid_calibration().setting != self._medium_setting()
            out.append(self._m(step, "procedures", "calibration_stale", float(stale)))
        return _Output(out)

    def _run_lab_ising(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        """Ising in the lab's formulation on the lab's SLM geometry (simulation).

        16 spins = the 16 zones of the lab's square-grid mask (slm_masks), spin +1 / -1 =
        code 0 / 128. Every evaluation builds the full 1152 x 1920 mask and the simulated SLM
        reads the zone codes back from it, as the bench would display it. Zone k = input k
        of T = macro-pixel k of the simulated 4 x 4 grid (geometry rows counted from the
        bottom; the media depend only on distances). E = T x (no background b in the
        model; worlds with b > 0 still add it to the light). The objective is the camera
        count in ONE target window (weight 1); the optimizer never sees T.

        Saved for the evaluation: T at the end of the optimisation (T_opt, the reference
        for "found the minimum") and, if a calibration exists, its estimate T^ and the true
        T at the end of that calibration (T_cal): fit error = T^ vs T_cal, cell drift =
        T_cal vs T_opt.
        """
        if self.grid_side != slm_masks.GRID_SIDE:
            raise ProcedureError(
                f"run_lab_ising needs the lab's {slm_masks.GRID_SIDE}x{slm_masks.GRID_SIDE} "
                f"zones: configure the SLM grid_side to {slm_masks.GRID_SIDE}"
            )
        modes = self._world.camera_grid_side**2
        window = int(p["target_window"])
        if not 0 <= window < modes:
            raise ProcedureError(f"target_window {window} outside the {modes} camera windows")

        def phases_of(spins: SpinArray) -> FloatArray:
            mask = slm_masks.encode_mask(slm_masks.spins_to_codes(spins))
            codes = slm_masks.decode_codes(mask)  # what the SLM shows, zone by zone
            return codes.astype(np.float64) * (2 * np.pi / slm_masks.PHASE_LEVELS)

        targets = [window]
        search = self._spin_search(p, slm_masks.N_ZONES, targets, phases_of)
        out = self._spin_search_outputs(step, search, targets, self.true_tm())
        d, save = "procedures", self._store.save_array
        out.append(
            self._m(
                step,
                d,
                "ising_weights",
                1.0,
                data_ref=save(f"{step}_ising_weights", np.ones(1, dtype=np.float64)),
            )
        )
        cal = self._calibration
        if cal is not None and cal.grid_side == self.grid_side:
            out += [
                self._m(
                    step,
                    d,
                    "ising_tm_estimate",
                    float(cal.tm.size),
                    data_ref=save(f"{step}_ising_tm_estimate", cal.tm),
                ),
                self._m(
                    step,
                    d,
                    "ising_tm_calibration",
                    float(cal.reference.size),
                    data_ref=save(f"{step}_ising_tm_calibration", cal.reference),
                ),
                self._m(
                    step,
                    d,
                    "calibration_stale",
                    float(cal.setting != self._medium_setting()),
                ),
            ]
        return _Output(out)

    def _spin_search(
        self,
        p: dict[str, ScalarValue],
        n: int,
        targets: list[int],
        phases_of: Callable[[SpinArray], FloatArray],
    ) -> "_SpinSearch":
        """Replicas of the inner optimizer on measured target counts (shared helper)."""
        auto = bool(p["auto_exposure"])
        state = {"exposure": self.exposure, "saturated": 0, "evaluations": 0}

        def objective(spins: SpinArray) -> float:
            """Measured target counts per ms for one spin configuration (one frame)."""
            phases = phases_of(spins)[None, :]
            while True:
                frame = self._measure(phases, state["exposure"])[0]
                hit = bool((frame[targets] >= _SATURATED).any())
                if hit and auto and state["exposure"] > self._exposure_min:
                    state["exposure"] = max(self._exposure_min, state["exposure"] / 2)
                    continue
                break
            state["evaluations"] += 1
            state["saturated"] += int(hit)
            return float(frame[targets].sum()) / state["exposure"]

        start_frames = self.frames
        optimizer = make_optimizer(
            str(p["algorithm"]),
            initial_batch_fraction=float(p["initial_batch_fraction"]),
            temperature_start=float(p["temperature_start"]),
            temperature_end=float(p["temperature_end"]),
        )
        results = [
            optimizer.run(
                objective, n, int(p["n_iterations"]), np.random.default_rng([int(p["seed"]), r])
            )
            for r in range(int(p["n_replicas"]))
        ]
        if max(float(r.trajectory.max()) for r in results) * state["exposure"] < (
            _MIN_SIGNAL_COUNTS
        ):
            raise ProcedureError(
                "no optical signal on the camera (laser emission off or power/exposure too low)"
            )
        best = max(results, key=lambda r: r.best_value).best_spins
        repeats = self._measure(
            np.repeat(phases_of(best)[None, :], int(p["noise_repeats"]), 0), state["exposure"]
        )
        return _SpinSearch(
            results=results,
            exposure=float(state["exposure"]),
            saturation=state["saturated"] / max(1, state["evaluations"]),
            repeats=repeats,
            start_frames=start_frames,
        )

    def _spin_search_outputs(
        self, step: str, search: "_SpinSearch", targets: list[int], reference: ComplexArray
    ) -> list[Measurement]:
        """Measurements both Ising procedures report; ``reference`` = the T behind J."""
        n = int(search.results[0].best_spins.size)
        d, save = "procedures", self._store.save_array
        replicas = np.stack([r.best_spins for r in search.results])
        trajectories = np.stack([r.trajectory for r in search.results])
        # every improvement of every replica: [replica, evaluation, spins...]
        improvements = np.concatenate(
            [
                np.column_stack(
                    [np.full(len(r.improved_at), i), r.improved_at, r.improved_spins]
                ).astype(np.int64)
                for i, r in enumerate(search.results)
            ]
        )
        out = [
            self._m(
                step,
                d,
                "ising_replicas",
                float(replicas.size),
                data_ref=save(f"{step}_replicas", replicas),
            ),
            self._m(
                step,
                d,
                "ising_trajectories",
                float(trajectories.size),
                data_ref=save(f"{step}_trajectories", trajectories),
            ),
            self._m(
                step,
                d,
                "ising_improvements",
                float(len(improvements)),
                data_ref=save(f"{step}_improvements", improvements),
            ),
            self._m(
                step,
                d,
                "ising_targets",
                float(len(targets)),
                data_ref=save(f"{step}_targets", np.asarray(targets, dtype=np.int64)),
            ),
            self._m(
                step,
                d,
                "tm_reference",
                float(n),
                data_ref=save(f"{step}_tm_reference", reference),
            ),
            self._m(
                step,
                d,
                "best_target_signal",
                max(float(r.trajectory[-1]) for r in search.results),
                unit="counts/ms",
            ),
            self._m(step, d, "n_pixels", float(n)),
            self._m(step, d, "exposure_used", search.exposure, unit="ms"),
            self._m(step, d, "saturation_fraction", search.saturation),
            *self._noise_measurements(step, search.repeats, targets),
            self._m(step, d, "n_frames", float(self.frames - search.start_frames)),
        ]
        ell = self.interaction_length
        if ell is not None:
            out.append(self._m(step, d, "sim_interaction_length", ell, unit="px"))
        return out

    def _focus(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        cal = self._valid_calibration()
        n = self.grid_side**2
        targets = self._targets(p)
        if str(p["method"]) == "gs_tm":
            amplitude = np.zeros(cal.tm.shape[0])
            amplitude[targets] = 1.0
            result = pr.gerchberg_saxton(
                pr.MatrixPropagator(cal.tm),
                np.ones(n),
                amplitude,
                n_iterations=100,
                rng=np.random.default_rng(int(p["seed"])),
            )
            mask = result.phases
        else:
            mask = pr.focusing_phases(cal.tm, targets)
        start_frames = self.frames
        focus_phases = np.repeat(mask[None, :], int(p["noise_repeats"]), axis=0)
        focus_exposure = self._auto_exposure(focus_phases[:1])
        focus_frames = self._measure(focus_phases, focus_exposure)
        self._require_signal(focus_frames)
        rng = np.random.default_rng(int(p["seed"]) + 1)
        ref_phases = rng.uniform(0, 2 * np.pi, size=(int(p["n_reference_masks"]), n))
        ref_exposure = self._auto_exposure(ref_phases[:16])
        ref_frames = self._measure(ref_phases, ref_exposure)
        focus_signal = float(focus_frames[:, targets].mean()) / focus_exposure
        ref_signal = float(ref_frames[:, targets].mean()) / ref_exposure
        d = "procedures"
        stale = cal.setting != self._medium_setting()
        self._mask = mask
        return _Output(
            [
                self._m(
                    step,
                    d,
                    "focus_frame",
                    float(focus_frames[0].size),
                    data_ref=self._store.save_array(f"{step}_focus_frame", focus_frames[0]),
                ),
                self._m(step, d, "focus_intensity", focus_signal, unit="counts/ms"),
                self._m(step, d, "reference_intensity", ref_signal, unit="counts/ms"),
                self._m(step, d, "n_foci", float(len(targets))),
                self._m(step, d, "n_pixels", float(n)),
                self._m(step, d, "calibration_stale", float(stale)),
                self._m(
                    step,
                    d,
                    "saturation_fraction",
                    max(
                        optics.saturation_fraction(focus_frames),
                        optics.saturation_fraction(ref_frames),
                    ),
                ),
                *self._noise_measurements(step, focus_frames, targets),
                self._m(step, d, "n_frames", float(self.frames - start_frames)),
            ]
        )

    # --- LC cell procedures (stability, voltage series) ---------------------------------------

    def _generator_command(self, step: str, operation: str, values: dict[str, ScalarValue]) -> None:
        """A procedure drives the generator: the command is validated like any other, so a
        procedure can never take the cell outside the registry's range."""
        parameters = {}
        for name, value in values.items():
            spec = parameter_spec(self._registry, "sim_generator", operation, name)
            parameters[name] = CommandParam(value=value, unit=spec.unit if spec else None)
        command = DeviceCommand(
            step_id=step, device_id="sim_generator", operation=operation, parameters=parameters
        )
        check = self._validator.validate(command)
        if not check.accepted:
            reasons = "; ".join(v.message for v in check.violations)
            raise ProcedureError(f"generator command rejected by safety validator: {reasons}")
        if "sim_generator" in self._world.offline_devices:
            raise ProcedureError("device 'sim_generator' is offline")
        self._dispatch(command)

    def _move_generator(self, step: str, vpp: float, dwell: float) -> None:
        self._generator_command(step, "set_voltage", {"amplitude": round(vpp, 3), "dwell": dwell})

    def _reset_cell(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        """The lab's reset: output OFF for off_time, then target and dwell."""
        start = self.clock_s
        self._generator_command(
            step, "set_output", {"enabled": False, "dwell": float(p["off_time"])}
        )
        self._move_generator(step, float(p["target"]), float(p["dwell"]))
        return _Output(
            [self._m(step, "procedures", "reset_duration", self.clock_s - start, unit="s")]
        )

    def _reference_mask(self, seed: int) -> FloatArray:
        rng = np.random.default_rng([seed, 7])
        mask = rng.uniform(0, 2 * np.pi, (1, self.grid_side**2))
        return optics.quantize_phases(mask, self._world.phase_levels)

    def _record(
        self, mask: FloatArray, exposure: float, duration: float, interval: float
    ) -> tuple[CountsArray, FloatArray]:
        """Frames of one fixed mask every ``interval`` s for ``duration`` s (first at t = 0).
        Returns frames (K, M) and their times (K,) since the start of the record."""
        start = self.clock_s
        frames, times = [], []
        for k in range(int(duration / interval + 1e-9) + 1):
            target = start + k * interval
            if target > self.clock_s:
                self.advance(target - self.clock_s)
            times.append(self.clock_s - start)
            frames.append(self._measure(mask, exposure)[0])
        return np.stack(frames), np.asarray(times, dtype=np.float64)

    def _qualify_cell(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        """Watch a fixed reference mask: is the speckle still moving (cell not settled)?"""
        mask = self._reference_mask(int(p["seed"]))
        exposure = self._auto_exposure(mask) if bool(p["auto_exposure"]) else self.exposure
        start_frames = self.frames
        frames, times = self._record(
            mask, exposure, float(p["duration"]), float(p["frame_interval"])
        )
        self._require_signal(frames)
        d = "procedures"
        save = self._store.save_array
        return _Output(
            [
                self._m(
                    step,
                    d,
                    "stability_frames",
                    float(frames.shape[0]),
                    unit="counts",
                    data_ref=save(f"{step}_stability_frames", frames),
                ),
                self._m(
                    step,
                    d,
                    "stability_times",
                    float(times.size),
                    unit="s",
                    data_ref=save(f"{step}_stability_times", times),
                ),
                self._m(step, d, "r_settled", float(p["r_settled"])),
                self._m(step, d, "exposure_used", exposure, unit="ms"),
                self._m(step, d, "saturation_fraction", optics.saturation_fraction(frames)),
                self._m(step, d, "n_frames", float(self.frames - start_frames)),
            ]
        )

    def _series_output(
        self,
        step: str,
        p: dict[str, ScalarValue],
        voltages: list[float],
        approach: list[int],
        outside: list[bool],
        tms: list[_LabTm],
    ) -> list[Measurement]:
        """Stacked raw TM data of a voltage series; metrics come from scientific_core."""
        d = "procedures"
        save = self._store.save_array
        stacks: dict[str, npt.NDArray[Any]] = {
            "series_tm_codes": np.stack([t.codes for t in tms]),
            "series_tm_observed": np.stack([t.observed for t in tms]),
            "series_tm_coefficients": np.stack([t.coefficients for t in tms]),
        }
        out = [
            self._m(step, d, name, float(array.size), data_ref=save(f"{step}_{name}", array))
            for name, array in stacks.items()
        ]
        self._calibration = _Calibration(
            tm=tms[-1].estimate,
            grid_side=self.grid_side,
            setting=self._medium_setting(),
            reference=self.true_tm(),
        )
        return [
            *out,
            *self._series_axes(step, voltages, approach, outside),
            *self._split_measurements(step, tms[0].counts, int(p["repeats_per_mask"])),
            self._m(
                step,
                d,
                "saturation_fraction",
                max(optics.saturation_fraction(t.frames) for t in tms),
            ),
        ]

    def _series_axes(
        self, step: str, voltages: list[float], approach: list[int], outside: list[bool]
    ) -> list[Measurement]:
        d = "procedures"
        save = self._store.save_array
        axes: dict[str, npt.NDArray[Any]] = {
            "series_voltages": np.asarray(voltages, dtype=np.float64),
            "series_approach": np.asarray(approach, dtype=np.int64),
            "series_outside": np.asarray(outside, dtype=np.float64),
        }
        return [
            self._m(
                step,
                d,
                name,
                float(array.size),
                unit="Vpp" if name == "series_voltages" else None,
                data_ref=save(f"{step}_{name}", array),
            )
            for name, array in axes.items()
        ]

    def _tm_voltage_sweep(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        """Lab TM at each voltage of a monotone series (up, down or up then down)."""
        v_min, v_max = float(p["v_min"]), float(p["v_max"])
        if v_min >= v_max:
            raise ProcedureError(f"v_min ({v_min}) must be below v_max ({v_max})")
        grid = [round(float(v), 3) for v in np.linspace(v_min, v_max, int(p["n_points"]))]
        direction = str(p["direction"])
        plan: list[tuple[float, int]] = []
        if direction in ("up", "up_down"):
            plan += [(v, 1) for v in grid]
        if direction == "down":
            plan += [(v, -1) for v in reversed(grid)]
        if direction == "up_down":  # the top point is not repeated
            plan += [(v, -1) for v in reversed(grid[:-1])]
        start_frames, start_clock = self.frames, self.clock_s
        voltages, approach, outside, tms = [], [], [], []
        for i, (vpp, sign) in enumerate(plan):
            dwell = float(p["first_dwell"]) if i == 0 else float(p["dwell"])
            self._move_generator(step, vpp, dwell)
            outside.append(self.outside_validated_range)
            tms.append(self._lab_tm(p, int(p["seed"]) + i))
            voltages.append(vpp)
            approach.append(sign)
        d = "procedures"
        return _Output(
            [
                *self._series_output(step, p, voltages, approach, outside, tms),
                self._m(step, d, "series_duration", self.clock_s - start_clock, unit="s"),
                self._m(step, d, "n_frames", float(self.frames - start_frames)),
            ]
        )

    def _voltage_history(self, step: str, p: dict[str, ScalarValue]) -> _Output:
        """Reach one voltage from below and from above; watch a fixed mask on arrival
        (that record is the dwell) and optionally take a lab TM after each approach."""
        target, low, high = float(p["target"]), float(p["low"]), float(p["high"])
        if not low < target < high:
            raise ProcedureError(f"need low < target < high, got {low}, {target}, {high}")
        mask = self._reference_mask(int(p["seed"]))
        exposure: float | None = None
        start_frames, start_clock = self.frames, self.clock_s
        records, times, outside, tms = [], None, [], []
        for i, prepare in enumerate((low, high)):
            self._move_generator(step, prepare, float(p["prepare_dwell"]))
            self._move_generator(step, target, 0.0)
            if exposure is None:  # one exposure for both records: brightness stays comparable
                auto = bool(p["auto_exposure"])
                exposure = self._auto_exposure(mask) if auto else self.exposure
            frames, times = self._record(
                mask, exposure, float(p["duration"]), float(p["frame_interval"])
            )
            self._require_signal(frames)
            records.append(frames)
            outside.append(self.outside_validated_range)
            if bool(p["measure_tm"]):
                tms.append(self._lab_tm(p, int(p["seed"]) + i))
        assert times is not None and exposure is not None
        history = np.stack(records)
        d = "procedures"
        save = self._store.save_array
        voltages, approach = [target, target], [1, -1]
        out = [
            self._m(
                step,
                d,
                "history_frames",
                float(history.shape[1]),
                unit="counts",
                data_ref=save(f"{step}_history_frames", history),
            ),
            self._m(
                step,
                d,
                "stability_times",
                float(times.size),
                unit="s",
                data_ref=save(f"{step}_stability_times", times),
            ),
            self._m(step, d, "r_settled", float(p["r_settled"])),
            self._m(step, d, "settle_window", float(p["settle_window"]), unit="s"),
            self._m(step, d, "exposure_used", exposure, unit="ms"),
        ]
        if tms:
            out += self._series_output(step, p, voltages, approach, outside, tms)
        else:
            out += self._series_axes(step, voltages, approach, outside)
            out.append(self._m(step, d, "saturation_fraction", optics.saturation_fraction(history)))
        out += [
            self._m(step, d, "series_duration", self.clock_s - start_clock, unit="s"),
            self._m(step, d, "n_frames", float(self.frames - start_frames)),
        ]
        return _Output(out)

    # --- helpers -----------------------------------------------------------------------------

    def _noise_measurements(
        self, step: str, repeats: CountsArray, modes: Sequence[int] | IntArray
    ) -> list[Measurement]:
        """Raw data for the signal/noise estimate: K repeated frames of one mask + the modes
        that carry the signal. The numbers themselves are computed by scientific_core."""
        d = "procedures"
        return [
            self._m(
                step,
                d,
                "noise_frames",
                float(repeats.shape[0]),
                data_ref=self._store.save_array(f"{step}_noise_frames", repeats),
            ),
            self._m(
                step,
                d,
                "noise_modes",
                float(len(modes)),
                data_ref=self._store.save_array(
                    f"{step}_noise_modes", np.asarray(modes, dtype=np.int64)
                ),
            ),
        ]

    def _valid_calibration(self) -> _Calibration:
        cal = self._calibration
        if cal is None or cal.grid_side != self.grid_side:
            raise ProcedureError(
                "this procedure requires calibrate_transmission_matrix for the current SLM grid"
            )
        return cal

    @staticmethod
    def _m(
        step: str,
        device: str,
        name: str,
        value: float,
        *,
        unit: str | None = None,
        data_ref: str | None = None,
    ) -> Measurement:
        return Measurement(
            name=name,
            value=float(value),
            unit=unit,
            step_id=step,
            device_id=device,
            data_ref=data_ref,
        )

    def _describe(self, device_id: str) -> str:
        if device_id == "sim_laser":
            return f"emission {'on' if self.laser_on else 'off'}, power {self.laser_power} mW"
        if device_id == "sim_slm":
            return f"grid_side {self.grid_side} (N = {self.grid_side**2})"
        if device_id == "sim_generator":
            return (
                f"output {'on' if self.generator_on else 'off'}, amplitude "
                f"{self.generator_amplitude} Vpp, frequency {self.generator_frequency} Hz, "
                f"virtual clock {self.clock_s:.1f} s"
            )
        if device_id == "sim_camera":
            return f"exposure {self.exposure} ms, mono8"
        if device_id == "procedures":
            calibrated = (
                self._calibration is not None and self._calibration.grid_side == self.grid_side
            )
            return f"transmission matrix calibrated: {'yes' if calibrated else 'no'}"
        return ""
