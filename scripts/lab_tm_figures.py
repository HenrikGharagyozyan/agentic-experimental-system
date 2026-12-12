"""Report figures for the lab's real TM points, drawn by our code (read-only on lab data).

    uv run python scripts/lab_tm_figures.py [--lab-data PATH] [--out PATH]

For 3V_pass and 12V_fail of the lab's square-TM archive (data/lab, unpublished, local):
our tm_protocol predicts with the lab's fitted coefficients and judges both blind sets;
the same figure functions as in run reports draw the coupling power, r per detector (lab r
from fit.npz as crosses) and predicted vs measured intensity. The registration figure puts
the lab's detector_centres.npy on the 3 V reference camera frame.

Output: PNG files and README.md (Russian captions, our-vs-lab table) in --out, by default
runs/lab_figures/ (not committed: runs/ is git-ignored). Nothing in data/lab is modified.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from experimental_system.figures import captions, plots
from experimental_system.figures.captions import FigureText
from experimental_system.figures.data import BLIND_SETS, TmData, registration_data, tm_data
from experimental_system.scientific_core import tm_protocol as tp

REPO = Path(__file__).resolve().parents[1]
DEFAULT_LAB_DATA = REPO / "data" / "lab" / "data" / "square_tm_20261112"
DEFAULT_OUT = REPO / "runs" / "lab_figures"
POINTS = ("3V_pass", "12V_fail")
LAB_CLIP_DN = 254  # the lab counts values >= 254 DN as clipped (exposure.json)
WINDOW_HALF = 1.5  # 3 x 3 pixel detector windows (raw_pixels.npy)


def _figure(lines: list[str], text: FigureText, path: Path, out: Path, number: int) -> None:
    lines += [
        f"![{text.title}]({path.relative_to(out).as_posix()})",
        "",
        f"*Рисунок {number}.* {text.caption}",
        "",
    ]


def _point(folder: Path) -> tuple[TmData, list[dict[str, Any]], dict[str, float]]:
    codes = np.load(folder / "phase_codes.npy")
    with np.load(folder / "fit.npz") as fit:
        coefficients = fit["coefficients"]
        observed = fit["observed"]
        lab_r = {"blind_full": fit["r_full"], "blind_half": fit["r_half"]}
        lab_power = fit["power"].astype(np.float64)
    quality = json.loads((folder / "quality.json").read_text(encoding="utf-8"))
    tm = tm_data(
        codes, observed, coefficients, tp.SQUARE_COUNTS.slices(), unit="DN", reference_r=lab_r
    )
    extra = {
        "max_power_delta": float(np.abs(tm.power - lab_power).max()),
        "lab_dominant_share": float(lab_power.max(axis=1).mean()),
    }
    return tm, quality, extra


def _yes(flag: object) -> str:
    return "да" if flag else "нет"


def _comparison(tm: TmData, quality: list[dict[str, Any]], extra: dict[str, float]) -> list[str]:
    lab = {str(q["blind"]): q for q in quality}
    lines = [
        "| Величина | Выборка | Наш код | Лаборатория |",
        "|---|---|---|---|",
    ]
    for blind in BLIND_SETS:
        short = blind.removeprefix("blind_")
        q = lab[short]
        corr, joint = tm.correlation_gate[blind], tm.joint_gate[blind]
        lines += [
            f"| средний r | {short} | {float(tm.r[blind].mean()):.5f} | {float(q['mean_r']):.5f} |",
            f"| доля r ≥ 0.90 | {short} | {tm.passing(blind) / tm.n_detectors:.4f} | "
            f"{float(q['fraction_r90']):.4f} |",
            f"| критерий корреляции | {short} | {_yes(corr)} | "
            f"{_yes(q['meets_correlation_gate'])} |",
            f"| совместный критерий | {short} | {_yes(joint)} | {_yes(q['meets_joint_gate'])} |",
        ]
    assert tm.reference_r is not None
    delta_r = max(float(np.abs(tm.r[b] - tm.reference_r[b]).max()) for b in BLIND_SETS)
    lab_d = float(lab["full"]["mean_local_power"])
    lines += [
        f"| D (диагональная доля мощности) | — | {tm.locality_d:.5f} | {lab_d:.5f} |",
        "| доля мощности самой сильной клетки строки (среднее по строкам) | — | "
        f"{tm.dominant_share:.5f} | {extra['lab_dominant_share']:.5f} |",
        "",
        f"Наибольшее расхождение r по детекторам: {delta_r:.1e}; "
        f"матрицы мощности: {extra['max_power_delta']:.1e}.",
        "",
    ]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lab-data", type=Path, default=DEFAULT_LAB_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    folder: Path = args.lab_data
    out: Path = args.out
    if not folder.is_dir():
        raise SystemExit(f"lab data not found: {folder} (unpublished, kept locally only)")
    out.mkdir(parents=True, exist_ok=True)
    number = 0
    lines = [
        "# Квадратная TM лаборатории: рисунки нашего кода",
        "",
        f"Данные: `{folder.relative_to(REPO) if folder.is_relative_to(REPO) else folder}` "
        "(только чтение). Предсказание, r, флаги остатков и матрицу мощности считает наш "
        "`scientific_core.tm_protocol` по коэффициентам, кодам масок и измерениям "
        "лаборатории; рисунки строят те же функции, что и в отчётах прогонов. Крестики на "
        "рисунках r — значения из `fit.npz` лаборатории. Доля самой сильной клетки строки "
        "в таблицах: 1/16 = 0.0625 при равномерной связи, 1 — вся мощность детектора из "
        "одной зоны SLM; у лаборатории она посчитана по её матрице `power` из `fit.npz`.",
        "",
        "## Регистрация: окна детекторов на кадре 3 V",
        "",
    ]
    frame = np.load(folder / "reference_3V" / "reference_before_camera.npy")
    reg = registration_data(
        frame,
        np.load(folder / "detector_centres.npy"),
        half_window=WINDOW_HALF,
        unit="DN",
        clip_level=LAB_CLIP_DN,
        crop_half=12,
    )
    text = captions.registration(reg)
    number += 1
    _figure(
        lines, text, plots.registration(reg, text.title, out / "registration_3V.png"), out, number
    )
    for name in POINTS:
        tm, quality, extra = _point(folder / name)
        lines += [f"## Точка `{name}`", "", *_comparison(tm, quality, extra)]
        for kind, text_of, plot in (
            ("tm_power", captions.tm_power, plots.tm_power),
            ("tm_blind_r", captions.tm_blind_r, plots.tm_blind_r),
            ("tm_scatter", captions.tm_scatter, plots.tm_scatter),
        ):
            text = text_of(tm)
            number += 1
            _figure(lines, text, plot(tm, text.title, out / f"{name}_{kind}.png"), out, number)
        print(f"{name}: figures written")
    readme = out / "README.md"
    readme.write_text("\n".join(lines), encoding="utf-8")
    print(f"{number} figures and {readme}")


if __name__ == "__main__":
    main()
