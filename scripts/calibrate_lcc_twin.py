"""Fit the LCC twin (scientific_core.lcc_twin) to the lab's archived data.

    uv run python scripts/calibrate_lcc_twin.py                 # fit + comparison tables
    uv run python scripts/calibrate_lcc_twin.py --write         # also write the world config
    uv run python scripts/calibrate_lcc_twin.py --check         # refit, compare with the config

Reads (read-only, local, unpublished; see data/lab/data/README.md):
- summary_tables/tmdp_23_voltage_six_run_summary.csv - ascending D (TMDP) per voltage;
- summary_tables/summary.json - descending D per voltage and OFF (no selection);
- voltage_history_retry02/<stage>/{frames.jsonl, correlations.csv} and analysis.json -
  fixed-mask correlations in time along OFF -> 1.0 -> 1.2 -> 1.5 -> 2.0 -> 1.75 -> 1.5 Vpp.
Prints aggregate numbers only. Writes nothing unless --write, and then only the fitted
model parameters (configs/worlds/lcc_twin.yaml), never the lab's data.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from experimental_system.scientific_core import lcc_calibration as cal
from experimental_system.scientific_core import lcc_twin as lt

REPO = Path(__file__).resolve().parents[1]
DEFAULT_LAB_DATA = REPO / "data" / "lab" / "data"
DEFAULT_CONFIG = REPO / "configs" / "worlds" / "lcc_twin.yaml"
GRID_SIDE = 4  # the lab's square 4x4 geometry, where TMDP is defined
FLOOR = 1.0 / GRID_SIDE**2 + 1e-3
UP_KNOTS = (0.1, 1.0, 1.1, 1.5, 1.8, 2.1, 2.7, 3.6, 5.0, 6.0, 8.0, 10.0, 12.0)
DOWN_KNOTS = (0.1, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)
STAGES = (
    ("baseline_off", None),
    ("ascending_1p0", 1.0),
    ("ascending_1p2", 1.2),
    ("ascending_1p5", 1.5),
    ("descending_2p0", 2.0),
    ("descending_1p75", 1.75),
    ("descending_1p5", 1.5),
)
SAMPLES_PER_STAGE = 24
SEEDS = (0, 1, 2, 3, 4, 5)
TAU_FAST_S = 0.5  # fixed: the stability frames come at 2 Hz, faster steps are unresolved
SOURCES = (
    "data/lab/data/summary_tables/tmdp_23_voltage_six_run_summary.csv (ascending, Oct 2026); "
    "data/lab/data/summary_tables/summary.json (descending + OFF, Oct 2026); "
    "data/lab/data/voltage_history_retry02 (fixed-mask stability, 26 Oct 2026)"
)


# --- reading ------------------------------------------------------------------------------


def read_ascending(root: Path) -> tuple[list[float], list[float], list[float]]:
    with (root / "summary_tables" / "tmdp_23_voltage_six_run_summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    return (
        [float(r["voltage_vpp"]) for r in rows],
        [float(r["tmdp_mean"]) for r in rows],
        [float(r["tmdp_sd"]) for r in rows],
    )


def read_descending(root: Path) -> tuple[list[float], list[float], list[float], float, float]:
    """(vpp, mean, sd) for driven levels, plus OFF mean and sd."""
    rows = json.loads((root / "summary_tables" / "summary.json").read_text())["rows"]
    driven = sorted((r for r in rows if r["voltage_vpp"] > 0), key=lambda r: r["voltage_vpp"])
    off = next(r for r in rows if r["voltage_vpp"] == 0)
    return (
        [float(r["voltage_vpp"]) for r in driven],
        [float(r["diagonal_mean"]) for r in driven],
        [float(r["diagonal_sd"]) for r in driven],
        float(off["diagonal_mean"]),
        float(off["diagonal_sd"]),
    )


def read_stability(root: Path) -> tuple[list[cal.Stage], list[cal.CrossStage]]:
    folder = root / "voltage_history_retry02"
    stages = []
    for name, setpoint in STAGES:
        frames = [json.loads(line) for line in (folder / name / "frames.jsonl").open()]
        with (folder / name / "correlations.csv").open() as f:
            corr = list(csv.DictReader(f))
        times = np.array([fr["monotonic_s"] for fr in frames], dtype=np.float64)
        change = float(frames[0]["monotonic_s"] - frames[0]["elapsed_s"])
        r_first = np.array([float(c["r_to_first"]) for c in corr], dtype=np.float64)
        r_prev = np.array([float(c["r_to_previous"]) for c in corr[1:]], dtype=np.float64)
        pick = np.unique(np.geomspace(1, len(times), SAMPLES_PER_STAGE).astype(int) - 1)
        stages.append(
            cal.Stage(
                name=name,
                setpoint=setpoint,
                change_s=change,
                times_s=times[pick],
                r_to_first=r_first[pick],
                ceiling=float(np.median(r_prev)),
            )
        )
    analysis = json.loads((folder / "analysis.json").read_text())
    up, down = 3, 6  # the two 1.5 Vpp stages
    cross = [
        cal.CrossStage(
            up,
            down,
            stages[up].times_s[0],
            stages[down].times_s[0],
            float(analysis["cross_history_first_r"]),
        ),
        cal.CrossStage(
            up,
            down,
            stages[up].times_s[-1],
            stages[down].times_s[-1],
            float(analysis["cross_history_last_r"]),
        ),
    ]
    return stages, cross


# --- fitting --------------------------------------------------------------------------------


def fit(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """(world config dict, data for the report)."""
    up_v, up_m, up_s = read_ascending(root)
    down_v, down_m, down_s, off_m, off_s = read_descending(root)
    up_d = [
        round(float(x), 3) for x in cal.fit_branch_curve(up_v, up_m, up_s, UP_KNOTS, floor=FLOOR)
    ]
    down_d = [
        round(float(x), 3)
        for x in cal.fit_branch_curve(down_v, down_m, down_s, DOWN_KNOTS, floor=FLOOR)
    ]
    # The kinetics see the same forward model as the simulation: D(t) changes the envelope.
    curves = cal.LocalityCurves(
        UP_KNOTS,
        up_d,
        DOWN_KNOTS,
        down_d,
        round(off_m, 3),
        lt.LocalityCorrelation.create(GRID_SIDE),
    )
    stages, cross = read_stability(root)
    drift_ratio = cal.fit_drift(stages[0])  # baseline OFF: no setpoint change
    fits = cal.fit_kinetics(
        stages,
        cross,
        fixed={"tau_fast_s": TAU_FAST_S, "drift_ratio": drift_ratio},
        seeds=SEEDS,
        curves=curves,
    )
    kinetics = fits[0]
    k = kinetics.values
    lam = k["correlation_length"]
    config: dict[str, Any] = {
        "source": SOURCES,
        "reference_grid_side": GRID_SIDE,
        "up_vpp": list(UP_KNOTS),
        "up_d": up_d,
        "down_vpp": list(DOWN_KNOTS),
        "down_d": down_d,
        "off_d": round(off_m, 3),
        "off_coordinate": _sig(k["off_coordinate"]),
        "hysteresis_offset": _sig(k["hysteresis_offset"]),
        "down_gain": _sig(k["down_gain"]),
        "fast_fraction": _sig(k["fast_fraction"]),
        "tau_fast_s": _sig(k["tau_fast_s"]),
        "tau_slow_s": _sig(k["tau_slow_s"]),
        "correlation_length": _sig(lam),
        "drift_rate": _sig(lam * float(np.sqrt(k["drift_ratio"]))),
    }
    report = {
        "up": (up_v, up_m, up_s),
        "down": (down_v, down_m, down_s),
        "off": (off_m, off_s),
        "stages": stages,
        "cross": cross,
        "loss": kinetics.loss,
        "fits": fits,
        "curves": curves,
    }
    return config, report


def _sig(x: float, digits: int = 3) -> float:
    return float(f"{x:.{digits}g}")


# --- report ---------------------------------------------------------------------------------


def print_report(config: dict[str, Any], report: dict[str, Any]) -> None:
    params = lt.LccTwinParams.model_validate(config)
    print("## LCC twin vs lab: locality D (TMDP) per voltage\n")
    branches: tuple[tuple[lt.Branch, str], ...] = (
        ("up", "ascending (selected runs)"),
        ("down", "descending (no selection)"),
    )
    for branch, label in branches:
        vpp, mean, sd = report[branch]
        print(f"### {label}\n")
        print("| Vpp | lab mean ± sd | twin | twin - lab | in sd |")
        print("|---|---|---|---|---|")
        for v, m, s in zip(vpp, mean, sd, strict=True):
            twin = lt.equilibrium(params, v, branch)[1]
            z = (twin - m) / max(s, 1e-9)
            print(f"| {v:g} | {m:.3f} ± {s:.3f} | {twin:.3f} | {twin - m:+.3f} | {z:+.1f} |")
        print()
    off_m, off_s = report["off"]
    print(f"OFF: lab {off_m:.3f} ± {off_s:.3f}, twin {params.off_d:.3f}\n")

    stages: list[cal.Stage] = report["stages"]
    cross: list[cal.CrossStage] = report["cross"]
    k = {name: np.array([float(config[name])]) for name in cal.KINETIC_NAMES if name in config}
    k["drift_ratio"] = np.array([(params.drift_rate / params.correlation_length) ** 2])
    per_stage, cross_pred = cal.predict(stages, cross, k, report["curves"])
    print("## LCC twin vs lab: fixed-mask r to the first frame of each stage\n")
    print("| stage | Vpp | ceiling | r @ ~5 s (lab / twin) | r @ ~60 s | r at end |")
    print("|---|---|---|---|---|---|")
    for stage, pred in zip(stages, per_stage, strict=True):
        cells = []
        for target in (5.0, 60.0, None):
            if target is None:
                j = len(stage.times_s) - 1
            else:
                j = int(np.argmin(np.abs(stage.times_s - stage.times_s[0] - target)))
            cells.append(f"{stage.r_to_first[j]:.3f} / {pred[0, j]:.3f}")
        v = "OFF" if stage.setpoint is None else f"{stage.setpoint:g}"
        print(f"| {stage.name} | {v} | {stage.ceiling:.3f} | " + " | ".join(cells) + " |")
    print()
    for label, c, j in (("first", cross[0], 0), ("last", cross[1], 1)):
        twin = cross_pred[0, j]
        print(f"1.5 Vpp from below vs above, {label} frames: lab r {c.r:.3f}, twin {twin:.3f}")
    print(f"\nkinetics loss (mean squared r error): {report['loss']:.5f}")
    print("\nSearch runs (seeds), best first - spread = what the data do not determine:\n")
    names = [n for n in cal.KINETIC_NAMES if n not in ("tau_fast_s", "drift_ratio")]
    print("| loss | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 1) + "|")
    for f in report["fits"]:
        print(f"| {f.loss:.5f} | " + " | ".join(f"{f.values[n]:.3g}" for n in names) + " |")
    print("\n## Fitted parameters\n")
    print(yaml.safe_dump({key: config[key] for key in config if key != "source"}, sort_keys=False))


def write_config(config: dict[str, Any], path: Path) -> None:
    header = (
        "# LCC digital twin parameters (scientific_core/lcc_twin.py). PHENOMENOLOGICAL model,\n"
        "# fitted by scripts/calibrate_lcc_twin.py; regenerate with --write, verify with\n"
        "# --check. Only fitted model numbers are stored here, not the lab's data.\n"
        "# D is defined on the lab's 4x4 square geometry. The descending curve was measured\n"
        "# only after a 12 Vpp excursion; the twin uses it for any reversal (open question).\n"
        "# Above ~10 Vpp the lab's TM fits are unreliable for unknown reasons (open question);\n"
        "# the twin keeps the measured D there but flags such points (validated_max_vpp).\n"
        "# The generator frequency of the fitted data is not known yet (open question); the\n"
        "# twin has no frequency dependence, and the 7 kHz registry default is not a fit.\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        header + yaml.safe_dump(config, sort_keys=False, width=100, default_flow_style=None),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lab-data", type=Path, default=DEFAULT_LAB_DATA)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write the fitted config")
    mode.add_argument("--check", action="store_true", help="refit and compare with the config")
    args = parser.parse_args()
    if not args.lab_data.is_dir():
        print(f"lab data not found at {args.lab_data}; nothing to fit")
        return 0
    config, report = fit(args.lab_data)
    if args.check:
        stored = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if stored != config:
            changed = sorted(k for k in config if stored.get(k) != config[k])
            print(f"config differs from a fresh fit: {changed}")
            return 1
        print("config matches a fresh fit")
        return 0
    print_report(config, report)
    if args.write:
        write_config(config, args.config)
        print(f"written {args.config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
