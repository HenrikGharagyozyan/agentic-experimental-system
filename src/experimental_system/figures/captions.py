"""Titles (English, on the figure) and captions (Russian, under it) from figure data.

Templates only: every number in a title or caption is read from the same dataclass the
figure is drawn from (figures.data), never written by an LLM. A caption has three parts:
what is shown, how to read it, and the main conclusion with numbers.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from experimental_system.figures.data import (
    CriteriaData,
    FloatArray,
    IsingData,
    LabIsingData,
    RegistrationData,
    SeriesData,
    SignalData,
    StabilityData,
    TmCorrelationData,
    TmData,
)

_BLIND_RU = {"blind_full": "полный диапазон кодов", "blind_half": "половинный диапазон"}


@dataclass(frozen=True)
class FigureText:
    title: str  # English conclusion, drawn on top of the figure
    caption: str  # Russian Markdown paragraph under the figure in the report


def num(value: float, digits: int = 3) -> str:
    """Compact number with ``digits`` significant digits (exponent only when needed)."""
    return f"{value:.{digits}g}"


def _caption(shown: str, read: str, conclusion: str) -> str:
    conclusion = conclusion[:1].upper() + conclusion[1:]
    return f"**Что показано.** {shown} **Как читать.** {read} **Вывод.** {conclusion}"


def plural(n: int, one: str, few: str, many: str) -> str:
    """Russian noun form for a count: 1 точка, 3 точки, 5 точек, 21 точка, 12 точек."""
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def _detectors(indices: Sequence[int]) -> str:
    return ", ".join(str(i) for i in indices)


# --- transmission matrix ---------------------------------------------------------------------


def tm_power(d: TmData) -> FigureText:
    m, n = d.power.shape
    uniform = 1.0 / n
    shown = (
        f"Доля мощности каждого из {m} детекторов камеры (строки), пришедшая от каждой из {n} "
        "управляющих зон SLM (столбцы), по подогнанной матрице передачи T; каждая строка "
        "нормирована на 1, когерентный фон b не учитывается."
    )
    if d.local is None:
        return FigureText(
            f"Coupling power: {m} detectors x {n} inputs",
            _caption(
                shown,
                "Тёмная клетка — сильная связь детектора с зоной.",
                f"Сетки входов и детекторов не совпадают ({n} и {m}), поэтому диагональная "
                "доля D не определена.",
            ),
        )
    lo, hi = int(np.argmin(d.local)), int(np.argmax(d.local))
    locality = d.locality_d or 0.0
    conclusion = (
        f"средняя диагональная доля D = {locality:.3f}: от {d.local[lo]:.3f} у детектора "
        f"{lo} до {d.local[hi]:.3f} у детектора {hi}, при {uniform:.3f} для равномерной "
        "связи."
    )
    title = f"Locality D = {locality:.2f} (uniform coupling would give {uniform:.2f})"
    if d.trusted is False:
        title = f"Locality D = {locality:.2f}, untrusted: the TM fails the correlation gate"
        conclusion += (
            " Модель не прошла критерий корреляции на слепых выборках, поэтому связи в этой "
            "точке физически не интерпретируем и D не доверяем; карта нарисована в оттенках "
            "серого. Средняя по строкам доля самой сильной клетки — "
            f"{d.dominant_share:.3f} (минимум {float(d.row_max.min()):.3f}), и только у "
            f"{d.dominant_on_diagonal} из {m} детекторов эта клетка на диагонали."
        )
        on_diagonal = d.dominant_on_diagonal or 0
        if float(d.row_max.min()) > 0.5 and 2 * on_diagonal < m:
            conclusion += (
                " Подгонка вырождается: у каждого детектора одна клетка несёт больше половины "
                "мощности строки, а её столбец, как правило, не совпадает с номером детектора."
            )
    return FigureText(
        title,
        _caption(
            shown,
            "Тёмная диагональ значит, что свет на детектор приходит в основном от «своей» "
            f"зоны (локальная связь); равномерная карта (около 1/N = {uniform:.2f} в каждой "
            "клетке) — полное перемешивание.",
            conclusion,
        ),
    )


def tm_blind_r(d: TmData) -> FigureText:
    m = d.n_detectors
    full, half = d.passing("blind_full"), d.passing("blind_half")
    gate = f"{d.gate_r:.2f}"
    flagged = sorted({int(i) for b in d.flagged for i in np.flatnonzero(d.flagged[b])})
    if full == m and half == m:
        # with flags the suffix names the detectors, so the count stands alone
        title = f"All {m} {'' if flagged else 'detectors '}>= {gate} on both blind sets"
    else:
        title = f"Detectors with r >= {gate}: {full}/{m} (full), {half}/{m} (half)"
    if flagged:
        who = "detector" if len(flagged) == 1 else "detectors"
        title += f"; {who} {_detectors(flagged)} flagged (large residuals)"
    means = "; ".join(f"{_BLIND_RU[b]} — {float(d.r[b].mean()):.3f}" for b in d.r)
    conclusion = (
        f"средний r: {means}. Минимальный r = {d.min_r[d.worst]:.3f} у детектора {d.worst}. "
        + (
            f"Флаг большого остатка у {len(flagged)} "
            f"{plural(len(flagged), 'детектора', 'детекторов', 'детекторов')} "
            f"(№ {_detectors(flagged)}): "
            f"{'он не проходит' if len(flagged) == 1 else 'они не проходят'} совместный критерий."
            if flagged
            else "Флагов большого остатка нет."
        )
    )
    read = (
        f"Точки выше пунктира {gate} проходят порог лаборатории; критерий корреляции требует "
        "среднего r >= 0.90 и доли таких детекторов >= 0.90 в каждой выборке. Полые маркеры "
        "— детекторы с флагом большого остатка."
    )
    if d.reference_r is not None:
        delta = max(float(np.abs(d.r[b] - d.reference_r[b]).max()) for b in d.reference_r)
        read += " Крестики — r из файлов лаборатории (`fit.npz`)."
        conclusion += f" Наш расчёт совпадает с лабораторным: max |Δr| = {num(delta, 2)}."
    return FigureText(
        title,
        _caption(
            "Pearson r между измеренной и предсказанной интенсивностью для каждого детектора "
            "на двух слепых выборках масок, не участвовавших в подгонке (полный диапазон кодов "
            "0…255 и половинный 0…127).",
            read,
            conclusion,
        ),
    )


def tm_scatter(d: TmData) -> FigureText:
    w, b = d.worst, d.best
    title = (
        f"Even the worst detector follows the model: r = {d.min_r[w]:.3f}"
        if d.min_r[w] >= d.gate_r
        else f"Worst detector {w} misses the model: r = {d.min_r[w]:.3f} < {d.gate_r:.2f}"
    )
    return FigureText(
        title,
        _caption(
            "Предсказанная моделью интенсивность против измеренной на слепых масках для "
            f"худшего (детектор {w}) и лучшего (детектор {b}) детектора; цвет — выборка, "
            f"единицы — {d.unit}.",
            "Чем ближе точки к диагонали y = x, тем лучше модель предсказывает детектор; "
            "разброс поперёк диагонали — шум и ошибка модели, систематический изгиб — "
            "нелинейность или насыщение камеры.",
            f"у худшего детектора r = {d.min_r[w]:.3f} (порог {d.gate_r:.2f}), у "
            f"лучшего — {d.min_r[b]:.3f}.",
        ),
    )


def tm_correlation(d: TmCorrelationData) -> FigureText:
    lo = int(np.argmin(d.r))
    return FigureText(
        f"Retrieved TM vs ground truth: mean row correlation {d.mean:.3f}",
        _caption(
            "Корреляция каждой строки восстановленной матрицы передачи с истинной матрицей "
            "симуляции (|⟨t̂, t⟩| / (|t̂| |t|), не зависит от фазы строки). Такая проверка "
            "возможна только в симуляции.",
            "1 — строка восстановлена точно (с точностью до фазы); пунктир — среднее.",
            f"средняя корреляция {d.mean:.3f}, минимальная {d.r[lo]:.3f} (выход {lo}) из "
            f"{d.r.size} выходов.",
        ),
    )


# --- voltage series --------------------------------------------------------------------------


def series_locality(d: SeriesData) -> FigureText:
    n = len(d.points)
    trusted = d.trusted_locality
    untrusted = [p for p in d.points if not p.trusted]
    if d.hysteresis_gap is not None:
        title = f"Hysteresis: D differs by {d.hysteresis_gap:.3f} between up and down"
    else:
        title = f"Locality D at {len(trusted)} trusted of {n} points"
    parts = [f"доверенных точек {d.trusted} из {n}"]
    if trusted:
        parts.append(f"D среди них от {min(trusted):.3f} до {max(trusted):.3f}")
    if d.hysteresis_gap is not None:
        parts.append(
            f"средняя разница D между подъёмом и спуском при одном напряжении "
            f"{d.hysteresis_gap:.3f}"
        )
    if untrusted:
        why = {True: "вне проверенного диапазона", False: "критерий корреляции не пройден"}
        listed = ", ".join(
            f"{p.voltage:g} Vpp на {'подъёме' if p.up else 'спуске'} ({why[p.outside]})"
            for p in untrusted
        )
        parts.append(f"не доверяем: {listed}")
    return FigureText(
        title,
        _caption(
            "Диагональная доля мощности D подогнанной TM в каждой точке серии по напряжению "
            "ячейки; подъём и спуск — разные цвета.",
            "Закрашенные маркеры — доверенные точки (критерий корреляции пройден и напряжение "
            "в проверенном диапазоне), только по ним D что-то значит; полые — недоверенные. "
            "Расхождение подъёма и спуска при одном напряжении — гистерезис ячейки.",
            "; ".join(parts) + ".",
        ),
    )


def series_gates(d: SeriesData) -> FigureText:
    n = len(d.points)
    rows = []
    for up, name in ((True, "подъём"), (False, "спуск")):
        c = d.counts(up)
        if c.total:
            rows.append(
                f"{name}: {c.total} {plural(c.total, 'точка', 'точки', 'точек')}, "
                f"критерий корреляции пройден в {c.correlation}, "
                f"совместный — в {c.joint}, доверенных {c.trusted}"
            )
    return FigureText(
        f"{d.trusted} of {n} points trusted",
        _caption(
            "Число точек серии: всего, с пройденным критерием корреляции, с пройденным "
            "совместным критерием и доверенных — отдельно для подъёма и спуска.",
            "Доверенная точка — пройден критерий корреляции и напряжение в проверенном "
            "диапазоне. Разница между столбцами показывает, на каком шаге точки отсеиваются.",
            "; ".join(rows) + ".",
        ),
    )


# --- stability -------------------------------------------------------------------------------


def stability(d: StabilityData) -> FigureText:
    thr = f"{d.r_settled:.2f}"
    if len(d.traces) == 1:
        t = d.traces[0]
        duration = float(t.times[-1])
        title = (
            f"Settled: r = {t.r_tail:.3f} >= {thr} after {duration:g} s"
            if t.settled
            else f"Not settled: r falls to {t.r_tail:.3f} < {thr} within {duration:g} s"
        )
        conclusion = (
            f"r последнего кадра к первому {t.r_tail:.3f} "
            f"{'не ниже' if t.settled else 'ниже'} порога {thr}: ячейка "
            f"{'стационарна' if t.settled else 'ещё не успокоилась'} на этом окне."
        )
        read = (
            "Пока ячейка движется, спекл декоррелирует и r падает; у успокоившейся ячейки r "
            f"остаётся у 1. Решает r в конце записи против порога {thr} (пунктир)."
        )
    else:
        bad = [t for t in d.traces if not t.settled]
        title = (
            f"Settled from {' and '.join(t.label.removeprefix('from ') for t in d.traces)}"
            if not bad
            else "Not settled " + ", ".join(t.label for t in bad)
        )
        conclusion = (
            "; ".join(
                f"{'снизу' if t.label == 'from below' else 'сверху'}: r = {t.r_tail:.3f}, "
                f"{'успокоилась' if t.settled else 'не успокоилась'}"
                for t in d.traces
            )
            + "."
        )
        read = (
            "Запись начинается сразу после смены напряжения, поэтому тонкая кривая (r к "
            "первому кадру записи) сначала падает: ячейка движется. Решает только конец "
            f"записи: жирная кривая в затенённом окне последних {num(d.settle_window or 0.0)} с "
            f"— r к первому кадру окна; её последнее значение сравнивается с порогом {thr} "
            "(пунктир)."
        )
    return FigureText(
        title,
        _caption(
            "Pearson r каждого кадра камеры к первому кадру записи при неизменной маске SLM, "
            "по времени от начала записи.",
            read,
            conclusion,
        ),
    )


# --- Ising -----------------------------------------------------------------------------------


def _reach_step(trajectory: FloatArray, fraction: float = 0.99) -> int:
    """First step where the best-so-far signal reaches ``fraction`` of its final value."""
    final = float(trajectory[-1])
    return int(np.argmax(trajectory >= fraction * final)) if final > 0 else 0


def ising_signal(d: IsingData) -> FigureText:
    finals = d.trajectories[:, -1]
    unit = d.signal_unit or "a.u."
    steps = d.trajectories.shape[1] - 1
    reach = _reach_step(d.trajectories[int(np.argmax(finals))])
    replicas = d.trajectories.shape[0]
    return FigureText(
        f"{replicas} replica{'s' if replicas > 1 else ''}: best signal {num(float(finals.max()))} "
        f"{unit} after {steps} steps",
        _caption(
            "Измеренный сигнал на целевых точках камеры (лучший на текущий шаг) для каждой "
            "реплики оптимизатора по шагам; энергия Изинга ≈ −сигнал, поэтому рост сигнала — "
            "спуск по энергии. Энергию на каждом шаге установка не измеряет.",
            "Кривая растёт, пока оптимизатор находит лучшие конфигурации; горизонтальный "
            "участок — плато, дальнейшие шаги ничего не дают.",
            f"итоговый сигнал реплик от {num(float(finals.min()))} до "
            f"{num(float(finals.max()))} {unit}; лучшая реплика набрала 99 % своего итога к "
            f"шагу {reach} из {steps}.",
        ),
    )


def ising_energy(d: IsingData) -> FigureText:
    r = d.energies.size
    best = float(d.energies[d.best])
    shown = (
        "Энергия Изинга H = −σᵀJσ итоговой конфигурации каждой реплики, посчитанная в коде по "
        "матрице связей J из матрицы передачи (модельные единицы)."
    )
    if d.energy_min is None:
        return FigureText(
            f"Best energy {num(best)} over {r} replicas (N = {d.n_spins}: no exact minimum)",
            _caption(
                shown,
                "Чем ниже столбец, тем лучше; разброс между репликами показывает, насколько "
                "надёжно оптимизатор находит одно решение.",
                f"лучшая энергия {num(best)} (реплика {d.best}); точный минимум перебором "
                f"доступен только до 20 спинов, здесь N = {d.n_spins}.",
            ),
        )
    gap = d.energy_gap or 0.0
    return FigureText(
        f"{d.at_minimum} of {r} replicas reach the exact minimum (gap {gap:.1%})",
        _caption(
            shown + " Пунктир — точный минимум, найденный полным перебором.",
            "Столбец, доходящий до пунктира, — реплика в основном состоянии; разрыв "
            "(E − E_min) / |E_min| показывает, насколько реплика не дошла.",
            f"лучшая энергия {num(best)} при точном минимуме {num(d.energy_min)} "
            f"(разрыв {gap:.1%}); в минимуме {d.at_minimum} из {r} реплик.",
        ),
    )


def ising_spins(d: IsingData) -> FigureText:
    up = int((d.best_spins > 0).sum())
    if d.ground_spins is None or d.overlap is None:
        return FigureText(
            f"Best spin configuration (N = {d.n_spins})",
            _caption(
                "Спины лучшей реплики на сетке макропикселей SLM: +1 и −1 (фазы 0 и π).",
                "Цвет и знак в клетке — значение спина; глобальный переворот всех спинов даёт "
                "ту же энергию.",
                f"{up} спинов +1 и {d.n_spins - up} спинов −1; точное основное состояние для "
                f"N = {d.n_spins} не вычисляется.",
            ),
        )
    differ = int((d.best_spins != d.ground_spins).sum())
    return FigureText(
        f"Best configuration vs exact ground state: |q| = {d.overlap:.2f}",
        _caption(
            "Слева — спины лучшей реплики на сетке макропикселей SLM (+1 и −1, фазы 0 и π), "
            "справа — точное основное состояние, приведённое к тому же глобальному знаку.",
            "Совпадающие сетки — найдено основное состояние; рамкой справа отмечены спины, "
            "где основное состояние отличается от лучшей реплики. |q| = 1 — полное "
            "совпадение, 0 — никакого.",
            f"|q| = {d.overlap:.2f}, различаются {differ} из {d.n_spins} спинов.",
        ),
    )


def lab_ising_mask(d: LabIsingData) -> FigureText:
    differ = int((d.best_spins != d.ground_spins).sum())
    verdict = "is" if d.found_best else "is not"
    resolved = (
        "меньше шума одного кадра: эти два состояния по одному кадру не различить"
        if d.level_gap < d.frame_noise
        else "больше шума одного кадра"
    )
    return FigureText(
        f"Best replica {verdict} the exact ground state "
        f"({d.replicas_found} of {d.n_replicas} replicas are)",
        _caption(
            "Маска SLM стенда для лучшей реплики (слева) и точного основного состояния по "
            "истинной T в момент оптимизации (справа): 16 зон на растре 1920×1152, зона 0 "
            "левая нижняя, цвет и знак — спин (код 0 или 128), вокруг зон код 0. Полосы "
            "+128 на нечётных x внутри зон на этом масштабе не видны.",
            "Совпадающие маски — реплика в точном минимуме (с точностью до общего "
            "переворота ±σ); рамкой справа отмечены зоны, где минимум отличается. Окно-цель "
            f"камеры — {d.target_window}.",
            f"Различаются {differ} из 16 зон; в точном минимуме {d.replicas_found} из "
            f"{d.n_replicas} реплик. Зазор до второго уровня (E2 − E1)/|E1| = "
            f"{d.level_gap:.2%}, шум одного кадра в окне ≈ {d.frame_noise:.0%} (1/SNR) — "
            f"зазор {resolved}.",
        ),
    )


def lab_ising_couplings(d: LabIsingData) -> FigureText:
    if d.fit is None or d.drift is None:
        raise ValueError("lab_ising_couplings needs a calibration")
    fit = "same" if d.fit.same else "different"
    drift = "same" if d.drift.same else "different"
    gap_estimate = "" if d.level_gap_estimate is None else f" (по T̂ {d.level_gap_estimate:.2%})"
    return FigureText(
        f"Exact minimum by T^ vs true T: {fit} (fit); calibration vs optimisation: {drift}",
        _caption(
            "Матрица связей J_ij = Re Σ w_k t_ki conj(t_kj) для окна "
            f"{d.target_window}: по откалиброванной T̂ (протокол лаборатории), по истинной T "
            "в конце калибровки и по истинной T в конце оптимизации. Каждая матрица "
            "поделена на свой max |J|: T̂ в единицах камеры, а положение минимума от "
            "масштаба не зависит.",
            "Ошибка подгонки — сравнение точных минимумов T̂ и T калибровки; дрейф ячейки — "
            "сравнение T калибровки и T оптимизации. «Разрыв» — насколько чужой минимум "
            "хуже по энергии эталона.",
            f"Подгонка: минимумы {'совпадают' if d.fit.same else 'различаются'}, |q| = "
            f"{d.fit.overlap:.2f}, разрыв {d.fit.gap:.1%}. Дрейф: минимумы "
            f"{'совпадают' if d.drift.same else 'различаются'}, |q| = {d.drift.overlap:.2f}, "
            f"разрыв {d.drift.gap:.1%}. Зазор до второго уровня {d.level_gap:.2%}"
            f"{gap_estimate}.",
        ),
    )


# --- signal ----------------------------------------------------------------------------------


def signal(d: SignalData) -> FigureText:
    worst = min(d.rows, key=lambda r: r.snr)
    title = f"Lowest SNR {worst.snr:.1f} in {worst.label}"
    checks = ", ".join(f"`{m}` {c.op} {num(c.target)}" for m, c in d.thresholds.items())
    rows = "; ".join(
        f"{r.label}: SNR {r.snr:.1f}, уровень {r.signal_level:.2f}"
        + (f", насыщение {r.saturation:.2%}" if r.saturation is not None else "")
        for r in d.rows
    )
    return FigureText(
        title,
        _caption(
            "Качество сигнала камеры в каждой процедуре: SNR (среднее / шум между повторами "
            "одной маски), уровень сигнала (доля 8-битного диапазона) и доля насыщенных "
            "значений.",
            "Низкий SNR и уровень — мало света или короткая экспозиция; насыщение выше нуля — "
            "клиппинг, такие кадры занижают интенсивность. "
            + (
                f"Пунктир — критерии задачи: {checks}."
                if checks
                else "Критериев на сигнал в задаче нет."
            ),
            rows + ".",
        ),
    )


# --- criteria across iterations --------------------------------------------------------------


def criteria(d: CriteriaData) -> FigureText:
    n = len(d.iterations)
    first = d.first_all_met
    title = (
        f"All criteria met at iteration {first}"
        if first is not None
        else f"Criteria not all met after {n} iteration{'s' if n > 1 else ''}"
    )
    rows = []
    for s in d.series:
        c = s.criterion
        last = s.observed[-1]
        rows.append(
            f"`{c.metric}` {c.op} {num(c.target)}: последнее значение "
            f"{'—' if last is None else num(last)} "
            f"({'выполнен' if s.passed[-1] else 'не выполнен'})"
        )
    return FigureText(
        title,
        _caption(
            "Метрики из критериев успеха по итерациям цикла агентов (одна панель на критерий).",
            "Пунктир — цель критерия; зелёный кружок — критерий выполнен в этой итерации, "
            "красный крестик — нет.",
            "; ".join(rows) + ".",
        ),
    )


# --- registration ----------------------------------------------------------------------------


def registration(d: RegistrationData) -> FigureText:
    k = d.n_windows
    inside = int(d.inside.sum())
    clipped = d.clipped_pixels
    status = "all inside" if inside == k else f"{k - inside} outside the frame"
    title = (
        f"{k} detector windows on the camera frame: {status}, "
        f"{'none clipped' if clipped == 0 else f'{clipped} clipped pixels'}"
    )
    height, width = d.image.shape
    side = 2 * d.half_window
    if d.simulated:
        shown = (
            f"Кадр симулированной камеры ({width}×{height} мод, {d.unit}) с номерами мод; "
            "окно детектора здесь — одна мода."
        )
    else:
        shown = (
            f"Кадр камеры ({width}×{height} пикселей, {d.unit}) с наложенными окнами "
            f"детекторов ({side:g}×{side:g} пикселя) и их номерами."
        )
    if d.crop_half is not None:
        shown += (
            f" Снизу — увеличенные фрагменты ±{d.crop_half} пикселей вокруг каждого окна; над "
            f"фрагментом — номер окна и средний сигнал в окне ({d.unit}). Кадр и все фрагменты "
            f"нарисованы в одной шкале яркости 0…{num(d.display_max)} {d.unit}, без "
            "отдельной нормировки фрагментов."
        )
    read = (
        "Номер окна — индекс детектора в массивах и таблицах (тот же, что на рисунках TM). "
        "Окна должны лежать целиком внутри кадра и без насыщения. Яркость в окне зависит от "
        "маски SLM (здесь одна маска), поэтому тёмное окно само по себе не ошибка "
        "регистрации."
    )
    means = d.window_means
    conclusion = f"внутри кадра {inside} из {k} окон"
    if np.isfinite(means).any():
        dark, bright = int(np.nanargmin(means)), int(np.nanargmax(means))
        conclusion += (
            f"; средний сигнал в окнах от {num(float(means[dark]))} {d.unit} (окно {dark}) "
            f"до {num(float(means[bright]))} {d.unit} (окно {bright}) при среднем по кадру "
            f"{num(float(d.image.mean()))} {d.unit}"
        )
    conclusion += (
        "; насыщенных пикселей в окнах нет."
        if clipped == 0
        else f"; насыщенных пикселей в окнах {clipped} (порог {num(d.clip_level)} {d.unit})."
    )
    if d.simulated:
        conclusion += (
            " В симуляции окно детектора — это одна мода камеры, поэтому регистрация верна по "
            "построению; рисунок показывает кадр и нумерацию мод."
        )
    return FigureText(title, _caption(shown, read, conclusion))
