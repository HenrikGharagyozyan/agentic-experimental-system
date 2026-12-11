"""Print aggregate comparison tables for the lab TM protocol (read-only, prints only).

    uv run python scripts/tm_protocol_report.py [--lab-data PATH]

Level 2: our fit (scientific_core.tm_protocol) on the lab's archived square-TM points,
in complex128 and complex64, next to the lab's own numbers. Gauge-invariant quantities
only. The lab data (data/lab) is unpublished and local: this script only reads it and
prints aggregated numbers; it writes nothing. Without the folder, level 2 is skipped.

Level 3: synthetic truth at lab sizes (N = M = 16, square splits), coherent background
|b| in units of the RMS of T x, noiseless or through our 8-bit camera averaged over 27
frames (as the lab averages 3 repeats x 9 pixels). Lab fit vs our GGS 2-1 on the same
train data. Mirrors tests/test_tm_protocol_level3.py.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experimental_system.scientific_core import metrics, optics, transmission
from experimental_system.scientific_core import phase_retrieval as pr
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


def _synthetic(
    amplitude: float, mean_counts: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(T (M, N), b (M,), design (L, N + 1), intensity (L, M)); None = noiseless."""
    n = m = 16
    rng = np.random.default_rng(7)
    tm = transmission.circular_gaussian((m, n), rng) / np.sqrt(n)
    background = amplitude * transmission.circular_gaussian((m, 1), rng)[:, 0]
    design = tp.field(tp.split_codes(np.random.default_rng(11), n, tp.SQUARE_COUNTS))
    light = np.abs(design[:, :n] @ tm.T + background) ** 2
    if mean_counts is not None:
        camera = optics.CameraModel()
        power = mean_counts / float(light.mean()) / camera.gain
        noise = np.random.default_rng(3)
        frames = np.stack([camera.capture(light, power, 1.0, noise) for _ in range(27)])
        light = frames.mean(axis=0, dtype=np.float64)
    return tm, background, design, light


def _summary(
    tm: np.ndarray, estimate: np.ndarray, intensity: np.ndarray, prediction: np.ndarray
) -> tuple[str, str, str]:
    """(mean row correlation with T, worst blind mean r, gate letters full/half)."""
    s = tp.SQUARE_COUNTS.slices()
    train = intensity[s["train"]]
    quality = [tp.blind_quality(intensity[s[key]], prediction[s[key]], train) for _, key in BLINDS]
    corr = float(metrics.row_correlations(estimate, tm).mean())
    worst = min(q.mean_r for q in quality)
    gates = "/".join(
        f"{'P' if q.correlation_gate else 'F'}{'P' if q.joint_gate else 'F'}" for q in quality
    )
    return f"{corr:.5f}", f"{worst:.4f}", gates


def level3() -> None:
    print("\n## Level 3: synthetic truth at lab sizes, lab fit vs GGS 2-1\n")
    print(
        "| |b| | camera | lab: corr T | corr [T b] | worst blind r | gates | time, s "
        "| GGS 2-1: corr T | worst blind r | gates | time, s |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    s = tp.SQUARE_COUNTS.slices()
    tr, va = s["train"], s["validation"]
    for amplitude in (0.0, 0.5, 1.0):
        for mean_counts in (None, 25.0, 44.0):
            tm, background, design, intensity = _synthetic(amplitude, mean_counts)
            n = tm.shape[1]
            start = time.perf_counter()
            fit = tp.fit(design[tr], intensity[tr], design[va], intensity[va], seed=5)
            lab_seconds = time.perf_counter() - start
            coefficients = fit.coefficients
            if amplitude > 0:
                truth = np.column_stack([tm, background])
                augmented = f"{metrics.row_correlations(coefficients.T, truth).mean():.5f}"
            else:
                augmented = "-"
            probes = design[:, :n]
            start = time.perf_counter()
            ggs = pr.generalized_gs(
                probes[tr], np.sqrt(intensity[tr]), rng=np.random.default_rng(5)
            )
            ggs_seconds = time.perf_counter() - start
            lab_corr, lab_r, lab_gates = _summary(
                tm, coefficients[:n].T, intensity, tp.predict(design, coefficients)
            )
            ggs_cells = " | ".join(_summary(tm, ggs.tm, intensity, np.abs(probes @ ggs.tm.T) ** 2))
            camera = "none" if mean_counts is None else f"{mean_counts:.0f} counts x27"
            print(
                f"| {amplitude} | {camera} | {lab_corr} | {augmented} | {lab_r} "
                f"| {lab_gates} | {lab_seconds:.2f} | {ggs_cells} | {ggs_seconds:.2f} |"
            )
    print(
        "\ncorr = mean row correlation with the truth (invariant to each output's phase); "
        "worst blind r = min over blind_full / blind_half; gates as in level 2."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lab-data", type=Path, default=DEFAULT_LAB_DATA)
    args = parser.parse_args()
    if args.lab_data.is_dir():
        level2(args.lab_data)
    else:
        print(f"Level 2 skipped: lab data not found at {args.lab_data}")
    level3()


if __name__ == "__main__":
    main()
