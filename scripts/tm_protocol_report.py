"""Print aggregate comparison tables for the lab TM protocol (read-only, prints only).

    uv run python scripts/tm_protocol_report.py [--lab-data PATH]

Level 2: our fit (scientific_core.tm_protocol) on the lab's archived square-TM points,
in complex128 and complex64, next to the lab's own numbers. Gauge-invariant quantities
only. The lab data (data/lab) is unpublished and local: this script only reads it and
prints aggregated numbers; it writes nothing. Without the folder, level 2 is skipped.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experimental_system.scientific_core import tm_protocol as tp

REPO = Path(__file__).resolve().parents[1]
DEFAULT_LAB_DATA = REPO / "data" / "lab" / "data" / "square_tm_20261112"
POINTS = ("3V_pass", "12V_fail")
BLINDS = (("full", "blind_full"), ("half", "blind_half"))


def _gates(quality: list[dict[str, object]]) -> str:
    return "/".join(
        f"{'P' if q['meets_correlation_gate'] else 'F'}{'P' if q['meets_joint_gate'] else 'F'}"
        for q in quality
    )


def level2(folder: Path) -> None:
    print("## Level 2: our fit on the lab's data (gauge-invariant comparison)\n")
    print(
        "| point | dtype | mean r full / half (ours) | (lab) | max |Δr| | max |Δpred| / max "
        "| max |Δpower| | D ours / lab | gates ours (full/half) | lab | time, s |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    s = tp.SQUARE_COUNTS.slices()
    for name in POINTS:
        point = folder / name
        codes = np.load(point / "phase_codes.npy")
        design = json.loads((point / "design.json").read_text(encoding="utf-8"))
        quality = json.loads((point / "quality.json").read_text(encoding="utf-8"))
        with np.load(point / "fit.npz") as stored:
            lab = {key: stored[key] for key in ("observed", "prediction", "power")}
            lab_r = {blind: stored[f"r_{blind}"] for blind, _ in BLINDS}
        observed = lab["observed"]
        obs = observed.astype(np.float64)
        for dtype in (np.complex128, np.complex64):
            x = tp.field(codes, dtype)
            start = time.perf_counter()
            result = tp.fit(
                x[s["train"]],
                observed[s["train"]],
                x[s["validation"]],
                observed[s["validation"]],
                seed=int(design["seed"]),
                dtype=dtype,
            )
            seconds = time.perf_counter() - start
            coefficients = result.coefficients.astype(np.complex128)
            prediction = tp.predict(tp.field(codes), coefficients)
            ours = {
                blind: tp.blind_quality(obs[s[key]], prediction[s[key]], obs[s["train"]])
                for blind, key in BLINDS
            }
            dr = max(float(np.abs(ours[b].r - lab_r[b]).max()) for b, _ in BLINDS)
            dpred = float(np.abs(prediction - lab["prediction"]).max() / lab["prediction"].max())
            power = tp.coupling_power(coefficients)
            dpower = float(np.abs(power - lab["power"]).max())
            d_ours = float(tp.local_power(power).mean())
            d_lab = float(tp.local_power(lab["power"]).mean())
            gates = "/".join(
                f"{'P' if q.correlation_gate else 'F'}{'P' if q.joint_gate else 'F'}"
                for q in ours.values()
            )
            print(
                f"| {name} | {dtype.__name__} "
                f"| {ours['full'].mean_r:.5f} / {ours['half'].mean_r:.5f} "
                f"| {lab_r['full'].mean():.5f} / {lab_r['half'].mean():.5f} "
                f"| {dr:.1e} | {dpred:.1e} | {dpower:.1e} | {d_ours:.4f} / {d_lab:.4f} "
                f"| {gates} | {_gates(quality)} | {seconds:.2f} |"
            )
    print("\nGates: first letter = correlation gate, second = joint gate (P pass, F fail).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lab-data", type=Path, default=DEFAULT_LAB_DATA)
    args = parser.parse_args()
    if args.lab_data.is_dir():
        level2(args.lab_data)
    else:
        print(f"Level 2 skipped: lab data not found at {args.lab_data}")


if __name__ == "__main__":
    main()
