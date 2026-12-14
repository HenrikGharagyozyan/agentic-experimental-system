"""Catalog of metrics that scientific_core can compute.

This is the single source of truth for metric names: the Scientist may only use these in
success criteria, and the Analyst may only reference metrics that were actually computed.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MetricInfo:
    description: str
    produced_by: str  # procedure / operation that provides the inputs
    better: str  # "lower" | "higher" | "-"


METRICS: dict[str, MetricInfo] = {
    "energy": MetricInfo(
        "Ising energy H = -sum_{m in S} I_m of the best replica of the last optimization run "
        "(model units, from the reference transmission matrix).",
        "run_ising_optimization / run_lab_ising",
        "lower",
    ),
    "energy_min_exact": MetricInfo(
        "Exact ground-state energy by brute force (only for N <= 20 spins).",
        "run_ising_optimization / run_lab_ising",
        "-",
    ),
    "energy_gap": MetricInfo(
        "Relative gap (energy - energy_min_exact) / |energy_min_exact|; 0 = ground state "
        "reached (only for N <= 20).",
        "run_ising_optimization / run_lab_ising",
        "lower",
    ),
    "ground_state_overlap": MetricInfo(
        "|q| between the best replica and the exact ground state, in [0, 1] (N <= 20).",
        "run_ising_optimization / run_lab_ising",
        "higher",
    ),
    "magnetization": MetricInfo(
        "|mean spin| of the best replica, in [0, 1].", "run_ising_optimization", "-"
    ),
    "replica_overlap": MetricInfo(
        "Mean |q| = |(1/N) sum_i s_i^a s_i^b| over replica pairs, restricted to spins coupled "
        "to the targets (needs n_replicas >= 2), last optimization run.",
        "run_ising_optimization / run_lab_ising",
        "-",
    ),
    "replica_overlap_change": MetricInfo(
        "replica_overlap of the last optimization run minus that of the first run in the "
        "same iteration (needs >= 2 runs).",
        "run_ising_optimization / run_lab_ising",
        "-",
    ),
    "plateau_fraction": MetricInfo(
        "Fraction of replicas whose energy trajectory reached a plateau (converged), in [0, 1].",
        "run_ising_optimization / run_lab_ising",
        "higher",
    ),
    "target_signal": MetricInfo(
        "Best measured target intensity of the last optimization run (camera counts per ms).",
        "run_ising_optimization / run_lab_ising",
        "higher",
    ),
    "level_gap": MetricInfo(
        "Relative gap (E2 - E1) / |E1| between the exact ground level (the pair +-sigma) and "
        "the next level, by the reference T at optimisation (N <= 20). Smaller than the "
        "camera's relative noise = the two states cannot be told apart in one frame.",
        "run_ising_optimization / run_lab_ising",
        "-",
    ),
    "level_gap_estimate": MetricInfo(
        "level_gap computed from the calibrated T^ instead of the true T: the number the "
        "bench can know before the optimisation.",
        "run_lab_ising",
        "-",
    ),
    "replicas_at_minimum_fraction": MetricInfo(
        "Fraction of replicas whose final spins are the exact ground state up to +-sigma "
        "(configuration match, not an energy threshold; N <= 20).",
        "run_ising_optimization / run_lab_ising",
        "higher",
    ),
    "steps_to_minimum": MetricInfo(
        "Median, over the replicas that found the minimum, of the first camera evaluation at "
        "which the best-so-far spins were the exact ground state (0 = the random start).",
        "run_ising_optimization / run_lab_ising",
        "lower",
    ),
    "fit_ground_same": MetricInfo(
        "1 if the exact minimum by the calibrated T^ is the exact minimum by the true T at "
        "calibration (up to +-sigma), else 0: TM fit error (simulation only).",
        "run_lab_ising",
        "higher",
    ),
    "fit_ground_overlap": MetricInfo(
        "|q| between the exact minima by T^ and by the true T at calibration, in [0, 1].",
        "run_lab_ising",
        "higher",
    ),
    "fit_ground_gap": MetricInfo(
        "Relative energy gap (true T at calibration) of the exact minimum by T^; 0 = the fit "
        "finds the same minimum.",
        "run_lab_ising",
        "lower",
    ),
    "drift_ground_same": MetricInfo(
        "1 if the exact minimum by the true T at calibration is still the exact minimum by "
        "the true T at the end of the optimisation (up to +-sigma), else 0: cell drift "
        "(simulation only).",
        "run_lab_ising",
        "higher",
    ),
    "drift_ground_overlap": MetricInfo(
        "|q| between the exact minima by T at calibration and by T at optimisation, in [0, 1].",
        "run_lab_ising",
        "higher",
    ),
    "drift_ground_gap": MetricInfo(
        "Relative energy gap (T at optimisation) of the exact minimum by T at calibration; "
        "0 = the cell did not drift enough to move the minimum.",
        "run_lab_ising",
        "lower",
    ),
    "tm_correlation": MetricInfo(
        "Mean row correlation |<t_est, t_true>| / (|t_est||t_true|) of the retrieved "
        "transmission matrix, in [0, 1] (simulation only: needs the true T).",
        "calibrate_transmission_matrix",
        "higher",
    ),
    "calibration_iterations": MetricInfo(
        "Calibration iterations: GGS all stages; lab_multistart 240 x 4 starts (fixed).",
        "calibrate_transmission_matrix",
        "lower",
    ),
    "calibration_converged_fraction": MetricInfo(
        "Fraction of TM rows that met the GGS convergence tolerance.",
        "calibrate_transmission_matrix",
        "higher",
    ),
    "blind_r_mean": MetricInfo(
        "Lab TM protocol: mean over camera modes of Pearson r between measured and "
        "predicted intensity on masks never used for fitting; worst of the two blind sets "
        "(codes 0-255 and 0-127).",
        "calibrate_transmission_matrix (algorithm lab_multistart)",
        "higher",
    ),
    "blind_r90_fraction": MetricInfo(
        "Lab TM protocol: fraction of camera modes with blind r >= 0.9; worst of the two "
        "blind sets.",
        "calibrate_transmission_matrix (algorithm lab_multistart)",
        "higher",
    ),
    "correlation_gate": MetricInfo(
        "Lab TM protocol acceptance, 1 or 0: blind mean r >= 0.9 and at least 90% of modes "
        "with r >= 0.9, on BOTH blind sets.",
        "calibrate_transmission_matrix (algorithm lab_multistart)",
        "higher",
    ),
    "joint_gate": MetricInfo(
        "Lab TM protocol acceptance, 1 or 0: correlation gate plus no large-residual flags "
        "(at least 90% of modes with r >= 0.9 AND no flagged blind sample), on BOTH blind "
        "sets. Saturated or outlier frames make it fail even when r is high.",
        "calibrate_transmission_matrix (algorithm lab_multistart)",
        "higher",
    ),
    "locality_d": MetricInfo(
        "Locality D of the fitted TM (the lab's TMDP): mean over modes of the share of a "
        "mode's coupling power that comes from its own control pixel, in [1/N, 1]; 1 = purely "
        "local (weak scattering), 1/N = fully mixed. Only when camera modes = control pixels; "
        "meaningful only if the blind gates pass.",
        "calibrate_transmission_matrix (algorithm lab_multistart)",
        "-",
    ),
    "outside_validated_range": MetricInfo(
        "1 if a TM was measured with the generator above the validated range (default "
        "10 Vpp), else 0. The lab's TM fits fail there for an unknown reason (open "
        "question): such points are NOT reliable, whatever their gates say.",
        "calibrate_transmission_matrix, tm_voltage_sweep, voltage_history (LC cell)",
        "lower",
    ),
    "stability_r": MetricInfo(
        "Pearson r of the last vs the first frame of a fixed reference mask: how much the "
        "speckle moved during the record. Low after a recent voltage change (cell not "
        "settled) or with drift. voltage_history: the record starts at the voltage change, "
        "so this is all motion since then (the worse of the two approaches).",
        "qualify_cell, voltage_history",
        "higher",
    ),
    "stability_r_previous": MetricInfo(
        "Mean Pearson r of consecutive frames of the fixed mask: the repeatability ceiling "
        "set by noise; stability_r cannot exceed it.",
        "qualify_cell, voltage_history",
        "higher",
    ),
    "stability_r_tail": MetricInfo(
        "voltage_history: Pearson r of the last frame vs the frame settle_window seconds "
        "earlier - did the speckle still move at the end of the dwell? The worse of the two "
        "approaches.",
        "voltage_history",
        "higher",
    ),
    "settled": MetricInfo(
        "1 if the fixed-mask record is stable enough, else 0: qualify_cell - stability_r >= "
        "r_settled; voltage_history - stability_r_tail >= r_settled for BOTH approaches. "
        "If 0, wait longer (dwell) before measuring.",
        "qualify_cell, voltage_history",
        "higher",
    ),
    "brightness_change": MetricInfo(
        "Mean brightness of the last frame / first frame - 1 (fixed mask). A stable mean "
        "does not imply a stable speckle.",
        "qualify_cell, voltage_history",
        "-",
    ),
    "history_r_start": MetricInfo(
        "Pearson r between the first frames after reaching the same voltage from below and "
        "from above (fixed mask): low = the two histories give different speckle.",
        "voltage_history",
        "-",
    ),
    "history_r_end": MetricInfo(
        "Like history_r_start for the last frames of the two records.",
        "voltage_history",
        "-",
    ),
    "hysteresis_gap": MetricInfo(
        "Mean |locality_d(up) - locality_d(down)| over voltages measured in both directions, "
        "using only trusted points (correlation_gate = 1, outside_validated_range = 0). "
        "Absent if no voltage has a trusted point in both directions.",
        "tm_voltage_sweep (direction up_down), voltage_history",
        "-",
    ),
    "series_points": MetricInfo(
        "Number of TM points of a voltage series.", "tm_voltage_sweep, voltage_history", "-"
    ),
    "series_trusted_points": MetricInfo(
        "Points with correlation_gate = 1 and outside_validated_range = 0: only their "
        "locality_d means something.",
        "tm_voltage_sweep, voltage_history",
        "higher",
    ),
    "series_correlation_passed": MetricInfo(
        "Points of the series passing the correlation gate.",
        "tm_voltage_sweep, voltage_history",
        "higher",
    ),
    "series_joint_passed": MetricInfo(
        "Points of the series passing the joint gate (stricter: at N = 16 one flagged "
        "output is allowed).",
        "tm_voltage_sweep, voltage_history",
        "higher",
    ),
    "series_locality_d_span": MetricInfo(
        "max - min of locality_d over the trusted points of the series: how far the "
        "voltage moved the locality. Absent with fewer than two trusted points.",
        "tm_voltage_sweep",
        "-",
    ),
    "voltage": MetricInfo(
        "Per point of a series: generator setpoint in Vpp (setpoint, not the voltage on the cell).",
        "tm_voltage_sweep, voltage_history (per point)",
        "-",
    ),
    "approach": MetricInfo(
        "Per point of a series: +1 reached from below (up), -1 from above (down).",
        "tm_voltage_sweep, voltage_history (per point)",
        "-",
    ),
    "enhancement": MetricInfo(
        "Focusing enhancement eta = I_focus / <I>_random at the target mode(s).", "focus", "higher"
    ),
    "enhancement_theory": MetricInfo(
        "Theoretical eta for continuous phase-only modulation: pi/4 (N-1)/N_f + 1.",
        "focus",
        "-",
    ),
    "enhancement_ratio": MetricInfo(
        "enhancement / enhancement_theory, typically in [0, 1].", "focus", "higher"
    ),
    "n_measurements": MetricInfo(
        "Camera frames used in this iteration (experimental cost).", "any", "lower"
    ),
    "signal_level": MetricInfo(
        "Mean signal at the target modes (calibration: brightest 10% of modes) as a fraction "
        "of the 8-bit camera range, 0..1; worst procedure of the iteration. Low values mean "
        "too little light or exposure.",
        "any procedure",
        "higher",
    ),
    "snr": MetricInfo(
        "Signal-to-noise ratio: mean signal / std of repeated frames of the same mask "
        "(+ 8-bit quantization noise); worst procedure of the iteration. Below ~10 phase "
        "retrieval and intensity-feedback optimisation degrade.",
        "any procedure",
        "higher",
    ),
    "saturation_fraction": MetricInfo(
        "Worst fraction of saturated camera pixels/evaluations (8-bit ceiling).", "any", "lower"
    ),
}


def describe_metrics() -> str:
    """Bullet list for agent prompts."""
    return "\n".join(
        f"- {name} (better: {info.better}; from {info.produced_by}): {info.description}"
        for name, info in METRICS.items()
    )
