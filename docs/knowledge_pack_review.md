# Knowledge pack — на проверку физику

Этот документ — **дословный** вывод `uv run expsys knowledge`: ровно тот текст, который
LLM-агент Scientist получает в системном промпте как единственный источник научных
знаний (поиска по статьям нет). Агент цитирует карточки по `card_id`; числа он не
считает — все расчёты делает детерминированный код (`scientific_core`).

- Карточек: 16; размер: 42860 символов; sha256: `77d72a9d3fc95b71ffd97154db61b1d67d8bf2dbd804cadfdce755ada258f42d`
- Источники: `data/knowledge/cards/*.md`. Первоисточники — три статьи в `data/papers/`
  (Delloye et al. 2023; Huang et al. 2021; Zhao & Chi 2020) и **неопубликованные
  материалы лаборатории** PhotonicsAI (ЕГУ): карточки с тегом `lab` и пометкой
  «unpublished lab results» в `source`. Сами материалы (`docs/lab/*.md`, `data/lab/`,
  `lab_reference/`) лежат локально и в git не попадают; в карточках только пересказ
  своими словами, короткие числа и пути к источникам.
- Перегенерировать: `uv run expsys knowledge` (тест `test_review_document_is_up_to_date`
  падает, если этот файл расходится с карточками).

**Что особенно просим проверить** (места, помеченные в тексте как *Discrepancy* / *Note*):

1. Знак и сопряжение в `J_ij = Re Σ_{m∈S} t_mi·conj(t_mj)` против напечатанного в Delloye,
   ур. 1 (`coupling_matrix_from_tm`).
2. Формула фазового bias `φ_bias,i = −Arg(Σ_{m∈S} t_mi)` — у Delloye только ссылка на
   Jacucci et al. 2022 [14], которой нет в `data/papers` (`coupling_matrix_from_tm`).
3. Определение overlap реплик: стандартный Паризи `|q|` против формулы Delloye
   (`replica_overlap`).
4. Теория enhancement для N_f фокусов: `π(N−1)/(4N_f) + 1` — у Huang дано словами
   (`focusing_enhancement`); неприменимость `π/4` к бинарной 0/π модуляции.
5. Прочтение DPR (Zhao & Chi, ур. 14): вторая маска — комплексное частное, не строго
   фазовая (`gerchberg_saxton`).
6. *Note (our simulation)* в `ggs_transmission_matrix`: модель Huang без когерентного
   фона и наш вывод, что при фоне `b` GGS 2-1 деградирует (это наша симуляция, не статья).
7. Утверждение о ранге ≤ 2 матрицы J для одной моды (`ising_energy_from_intensity`).

**Лабораторные карточки (тег `lab`): что проверить физику или руководителю лаборатории**

8. Определение локальности `D = mean_j(|T[j,j]|² / Σ_i |T[i,j]|²)` и его границы
   применимости; формулировку «согласуется с гистерезисом, но не отделено от дрейфа и
   отбора» (`lcc_voltage_locality`).
9. Числа переходных процессов и стабильности, утверждение «OFF ≠ 0,1 Vpp» и исторический
   reset; что времена выдержки — выбор протокола, а не проверенные значения
   (`lcc_settling_and_history`).
10. Описание алгоритма fit по коду `paper_tm_review.fit` (фон `b`, 240 итераций,
    4 старта, выбор по validation MSE, два gate) и шесть пунктов *Discrepancy* против
    Huang (`lab_tm_protocol`). Подробный разбор — `docs/lab/TM_PROTOCOL_NOTES.md`. Абзац
    *Our checks* — **наши** результаты (воспроизведение fit лаборатории на её данных и
    синтетика против GGS 2-1); проверить формулировку о том, что joint gate ловит
    насыщение и выбросы, которые r не видит.
11. Цепочка захвата, подбор экспозиции и регистрация по тегам; оговорка о радиусе
    speckle 9–13 px против окна 3×3 (`lab_capture_and_registration`).
12. Схема RC «по Rafayelyan 2020» — пересказ лаборатории: самой статьи у нас нет
    (*Note*). Итоги циклов 1–13 и формулировка главной открытой проблемы
    (`optical_reservoir_computing`).
13. **Наш вывод** (*Note, to be checked*): с фоном `b` энергия Изинга получает локальное
    поле `h_i = 2 Re Σ_m w_m conj(b_m) T_mi` и теряет симметрию `σ → −σ`
    (`lab_ising_plan`).
14. Общее правило в шапке пакета: числа в лабораторных карточках — история прогонов, а
    не допустимые настройки приборов (факты об устройствах — только из Device Registry).
15. **Наши** пометки к LCC-карточкам (*Note (our simulation)* в `lcc_voltage_locality`,
    *Note (our digital twin)* в `lcc_settling_and_history`): разброс D между реализациями
    спекла и смещение её среднего ниже «огибающей»; две константы установления двойника
    (0,5 с — зафиксирована, медленная ~1 мин — определена плохо). Плюс два новых факта из
    данных лаборатории: ветка спуска снята только после 12 Vpp (*Open*); шаги вверх в
    retry02 декоррелируют картину сильнее шагов вниз.
16. **Ответы руководителя (12 декабря 2026)** — наш пересказ `docs/lab/LAB_ANSWERS.md`:
    новая карточка `lab_goals_and_constraints` (основной цикл захват → TM → Изинг, RC вне
    системы, лазер 1,0–2,5 W, нет аварийного выключения камеры и SLM, сбой SDK SLM =
    перезагрузка ПК, LUT не трогаем, результат — рисунки с объяснениями); правило сброса
    «OFF 2 мин → V → 2 мин» и «OFF = выключенный CH1» в `lcc_settling_and_history`;
    приоритет «Изинг сначала без `b`» в `lab_ising_plan`; пометка *out of scope* в
    `optical_reservoir_computing`. Проверить, что пересказ точен.

Ниже, после разделителя, — дословный текст пакета.

<!-- BEGIN VERBATIM KNOWLEDGE PACK -->
# Knowledge pack

The 16 knowledge cards below are your ONLY scientific references (human-curated summaries of the papers, with equation/section references, and of unpublished results of our partner lab). Cite the cards you rely on by their `card_id` in `citations`; never cite anything else. Lines marked 'Discrepancy' or 'Note' explain where our convention differs from the printed paper or where the lab practice differs from the literature. Cards tagged `lab` report past lab runs: their numbers are historical observations, not allowed device settings or ranges (device facts come only from the device registry).

---

## Card `coupling_matrix_from_tm` — Spin couplings J from the transmission matrix; thick vs thin scattering media

Source: Delloye et al. 2023 (arXiv:2309.10764), Eq. 1, Fig. 1-2 and Methods; phase-bias technique: Jacucci et al., PRA 105, 033502 (2022) (Delloye ref. [14], not in data/papers)
Tags: ising, coupling, transmission matrix, thick medium, thin diffuser, interaction length, bias

Expanding I = sum_{m in S} |sum_i t_mi sigma_i|^2 gives the couplings
J_ij = Re sum_{m in S} t_mi * conj(t_mj)   (real, symmetric), with H = - sum J sigma sigma.

Discrepancy: the paper prints J_ij = - sum_m Re(t_im t_jm) next to H = - sum J_ij sigma_i
sigma_j = - I (Eq. 1; in the PDF text a complex-conjugate bar may also be lost). With the
minus sign the two equalities contradict each other. We use the self-consistent form
above (positive sign, complex conjugate, indices t_mi = mode m, pixel i); a unit test
checks that H computed through J equals minus the optically computed intensity.

Thick scattering medium (fully developed speckle): couplings are all-to-all, with
Gaussian-distributed J as in the Sherrington-Kirkpatrick model (Delloye, text after
Eq. 1). In simulations this corresponds to i.i.d. circular Gaussian entries of T (the UTC
model; Huang et al. 2021, Sec. 3).

Thin diffuser: light reaching a camera pixel comes only from SLM pixels inside a cone
(Delloye, Fig. 1 inset, Fig. 2). The further the camera is from the diffuser, the wider
the cone, so the interaction length grows with distance. Two limits: fully developed
speckle (all-to-all couplings) and so short a distance that each output mode sees a
single macro-pixel (N decoupled spins) (Delloye, discussion of Fig. 2).

Phase bias: knowing T, a phase pattern ("bias") is encoded on the SLM together with the
spins so that the ground states become magnetized (uniform) regions (Delloye, Fig. 2
discussion and Methods: "the spins and bias (from the TM [14]) are encoded by the SLM").
Note: the exact bias formula is in Jacucci et al. [14], which is not in data/papers; our
implementation uses phi_bias,i = -Arg(sum_{m in S} t_mi), to be confirmed by a physicist.

---

## Card `focusing_enhancement` — Focusing through a scattering medium and the enhancement factor

Source: Huang et al., Photonics Research 9(1), 34 (2021), Sec. 3 (definition and theory), Sec. 4 (experiments, multiple foci); Vellekoop & Mosk, Opt. Lett. 32, 2309 (2007) (Huang ref. [24], not in data/papers)
Tags: focusing, enhancement, phase conjugation, transmission matrix quality, theory

Sending the phase-conjugated field of one row of the retrieved TM forms a focus on that
camera mode (Huang, Sec. 3); for a phase-only SLM the mask is phi_i = -Arg(x_mi). The
quality of the focus - and thus of the retrieved TM - is quantified by the enhancement
eta = I_foc / I_avg, where I_avg is the ensemble-averaged speckle intensity for random
inputs.

Theory for (continuous) phase-only modulation (Huang, Sec. 3): eta = pi (N - 1) / 4 + 1,
N = number of independent controls (columns of the TM).

Multiple foci (Huang, Sec. 4): "the theoretical value of the enhancement should be
modified by inserting an additional N_f in the denominator", N_f = number of foci.
Note: the paper gives this only in words; we use eta_theory = pi (N - 1) / (4 N_f) + 1.

Note: this theoretical value does NOT apply to binary (0/pi) phase modulation, which gives
a lower enhancement; Huang et al. do not treat binary-phase focusing (Fig. 3d concerns
binary-AMPLITUDE probing with a DMD).

Experiments (Huang, Sec. 4-5): enhancements of 60-70% of the theory "can be routinely
achieved" (ground glass: 65.6% for 10 foci at N = 720; multimode fibre single focus:
76% with GGS 2-1). Losses come from SLM phase errors, laser intensity fluctuations,
camera noise and time variation of the medium.
Discrepancy (inside the paper): the caption of Fig. 6 lists GGS 1, GGS 2, GGS 2-1 with
82.4%, 71.5%, 4.1%, while the text reports 76% (GGS 2-1), 67% (GGS 2), 5% (GGS 1) for the
same experiment; the caption order appears reversed. Trust the text.

---

## Card `gerchberg_saxton` — Gerchberg-Saxton phase retrieval and its Fresnel-domain variants (SPR, DPR, MPR)

Source: Zhao & Chi, Modified Gerchberg-Saxton (G-S) Algorithm and Its Application, Entropy 22, 1354 (2020): GS Eqs. 1-4 (Sec. 2.1), SPR Eqs. 7-10 (Sec. 3.1), CC Eq. 11, DPR Eqs. 12-21 (Sec. 3.2), MPR Eqs. 22-25 (Sec. 3.3), convergence Sec. 4
Tags: gerchberg-saxton, phase retrieval, hologram, slm mask, fresnel, spr, dpr, mpr

Classical GS (Sec. 2.1, Eqs. 1-4): start from an initial guess, Fourier transform, replace
the amplitude by the known target amplitude F while keeping the phase, inverse transform,
impose the source-plane constraint, repeat. Convergence is controlled with the mean
squared error or the correlation coefficient CC = COV(f, f_hat) / (sigma_f sigma_f_hat)
(Eq. 11). In their example GS converges fast at first and stagnates after ~50 of 200
iterations: only an approximate solution is reached.

Fresnel-domain variants (Sec. 3), with FrT_z the Fresnel transform over distance z:
- SPR, single-phase retrieval (Eqs. 7-10): one phase mask exp(i phi), forward FrT_z1,
  replace the amplitude by the target image f, back-propagate FrT_{-z1}, keep the phase.
  Converges better than GS but still approximately (CC = 0.9988 after 200 iterations).
- DPR, double-phase retrieval (Eqs. 12-21): two masks in cascaded planes z1, z2; reaches
  CC = 1 after 15 iterations (exact recovery).
- MPR, multiple-phase retrieval (Eqs. 22-25): n cascaded masks; SPR and DPR are special
  cases. Applications in the paper: (multiple-)image encryption.
Sec. 4: GS and SPR are error-reduction (many-to-one) iterations, DPR/MPR rely on linear
operations, which is why they can reach the exact solution.

Note (our reading of Eq. 14): the second DPR mask is obtained as a complex quotient
FrT_{-z2}[f S/|S|] / FrT_z1[exp(i phi_1)] without normalising its modulus, so it is not
strictly phase-only; this extra freedom is what allows CC = 1. A physicist should confirm
before DPR/MPR is used with phase-only SLMs.

Note (our extension, not in the papers): the same GS loop works through a known
transmission matrix (forward T, backward T^+) to shape target patterns, e.g. several
foci, behind a scattering medium.

---

## Card `ggs_transmission_matrix` — Generalized Gerchberg-Saxton (GGS) retrieval of the transmission matrix

Source: Huang et al., Generalizing the Gerchberg-Saxton algorithm for retrieving complex optical transmission matrices, Photonics Research 9(1), 34 (2021), Eqs. 1-4, Sec. 2, Fig. 2
Tags: transmission matrix, calibration, phase retrieval, ggs, gerchberg-saxton, intensity only, gamma

Probe the medium with L random phase-only masks, grouped in the probing matrix P (L x N,
entries exp(i theta), theta uniform in [0, 2pi); Eq. 1). The target-plane field is
E = P X^T (Eq. 2), X being the unknown TM (M x N); the camera gives |E| (L x M).

Iteration f (Eqs. 3-4), with X~_f the estimate of X:
  E~_f = |E|^n (elementwise) * exp(i Arg(P X~_{f-1}^T)),
  X~_f = (P^+ E~_f)^T,   P^+ = pseudo-inverse of P.
Note: Eq. 3 is printed with |E|; the exponent n ("|E|^n is used to replace |E|") is
introduced in the text of Sec. 2.

Stopping (Sec. 2): a row stops when the correlation between X~_f and X~_{f-2} exceeds
99.9999% (f-2, not f-1, because of a period-2 oscillation), or after m iterations
(m = 1000 by default). Correlations are computed row by row and converged rows leave the
iteration. In GGS 2-1 at N = 1296 the two steps take ~287 and ~34 iterations (Sec. 5).

Variants (Sec. 2): GGS 1 (n = 1, the direct algorithm), GGS 2 (n = 2), GGS 2-1 (first
n = 2, then n = 1). The exponent acts like artificial "heat" in simulated annealing and
helps escape local optima. gamma = L/N: GGS 1 needs about 7N masks; GGS 2-1 works with 4N.

Numbers (noiseless UTC simulations): at N = 400, gamma = 4 the enhancement reaches 99.1%
(GGS 2-1), 87.1% (GGS 2) and 14.3% (GGS 1) of the theoretical value (Fig. 2a); the GGS 1
and GGS 2 curves cross near gamma = 6. At gamma = 4, GGS 2-1 gives 98.0-98.9% for
N = 64...1296 (Fig. 2c). GGS 1 at N = 1296: often trapped at gamma = 4; ~76% of runs near
theory at gamma = 6 and 95% at gamma = 7 (Fig. 2d).

Note (our simulation, not from the paper): the model E = P X^T has no coherent background.
If the camera also sees a constant field b per mode (the lab models it, card
lab_tm_protocol), GGS 2-1 at N = M = 16, gamma = 48 reaches blind r ~0.84 for |b| = 0.5
and ~0.57 for |b| = 1 (x RMS of P X^T), versus > 0.99 for the lab fit with a b column;
with b = 0 the two agree. Use calibration algorithm lab_multistart when a background may
be present.

---

## Card `ground_state_search` — Ground-state search by intensity feedback (batch spin flips)

Source: Delloye et al. 2023 (arXiv:2309.10764), Methods: 'Transmission matrix calculation and ground-state search' and 'Numerical methods'
Tags: ising, optimization, ground state, batch flip, feedback, iterations, plateau

Experiment (Delloye, Methods): start from a random configuration of N binary macro-pixels
(spins). At each iteration a random batch of spins is flipped, and the flip is kept if
it increases the intensity at the chosen output mode. The batch size decreases during
the optimisation, from 12% of the pixels down to a single pixel for the last ~600
iterations.

Numerical model (Delloye, Methods): constant-amplitude input with random binary phases,
Gaussian i.i.d. T; at each iteration a single randomly selected spin is flipped and kept
if the output intensity increased. With a noiseless detector ~10N iterations are
sufficient for good convergence, i.e. until the focus intensity reaches a plateau.

The setup is algorithm-agnostic: "any algorithm can be used", because the advantage lies
in the parallel optical measurement of the energy (Delloye, Methods). Too few iterations
leave the system far from the ground state; replicas (independent runs from different
random starts) show whether different runs end in the same state.

Note: the simulated-annealing (Metropolis) alternative available in our system is our
addition; Delloye et al. only use the greedy batch-flip feedback.

---

## Card `intensity_only_measurement` — The core problem - the camera measures only intensity, so T must be retrieved

Source: Huang et al., Photonics Research 9(1), 34 (2021), Sec. 1 (Introduction) and Sec. 2; Delloye et al. 2023 (arXiv:2309.10764), Methods (transmission matrix calculation)
Tags: transmission matrix, phase retrieval, intensity, camera, calibration, reference-free

Light passes the SLM (input field E_in, N controlled macro-pixels), the scattering medium
(complex transmission matrix T, M x N) and reaches the camera: E_out = T E_in. Optical
fields oscillate too fast for detectors, which record only the time-averaged intensity
I_m = |E_out,m|^2 (Huang, Sec. 1). The phase of E_out - and therefore T itself - is not
measured directly.

Two ways to obtain T:
1. Interferometric / holographic: add a known reference field and step its relative
   phase; T follows from how the intensity changes. Delloye et al. estimate T this way
   (Methods: "as in [50]" = Popoff et al., PRL 104, 100601 (2010)).
2. Reference-free phase retrieval: send L random phase-only masks P (L x N) and measure
   only the amplitudes |E| = sqrt(I) (L x M); retrieve T iteratively with the Generalized
   Gerchberg-Saxton algorithm (card ggs_transmission_matrix). GGS 2-1 needs L >= 4N
   masks (gamma = L/N >= 4) (Huang, Sec. 2-3).

Consequences for any experiment on this setup:
- Almost every task starts with a T calibration: focusing needs rows of T, the Ising
  couplings J are computed from T, and the phase bias that makes Ising ground states
  magnetized regions is computed from T.
- The Ising optimisation itself does NOT need T: it uses the measured target intensity
  directly as feedback (card ground_state_search).
- From intensities alone each row of T is known only up to a global phase factor (and an
  overall scale), so T quality must be measured with phase-invariant metrics (card
  tm_quality_metrics).
- The calibration is valid only for the medium state and SLM macro-pixel grid it was
  measured with.
- Camera limits matter: Huang's experiment used an 8-bit CCD with SNR around 25; for
  SNR < 10 all retrieval algorithms degrade (Huang, Fig. 3c).

Note: the statement about the per-row phase ambiguity is general physics of
intensity-only measurement; Huang et al. do not state it explicitly.

---

## Card `ising_energy_from_intensity` — Optical Ising machine - energy is minus the target intensity

Source: Delloye et al., An optical Ising spin glass simulator with tuneable short range couplings (arXiv:2309.10764, 2023), Eq. 1 and introduction; original scheme: Pierangeli et al., PRL 122, 213902 (2019) (Delloye ref. [15], not in data/papers)
Tags: ising, spatial photonic ising machine, energy, intensity, spins, slm

Spins sigma_i = +1/-1 are encoded as binary phases of the SLM macro-pixels: +1 -> phase 0,
-1 -> phase pi (Delloye, text after Eq. 1), i.e. the input field is
E_in,i = exp(i phi_i) = sigma_i. Light propagates through the scattering medium:
E_out = T E_in, and the camera measures I_m = |E_out,m|^2.

For a set S of target camera modes the Ising Hamiltonian is realised optically
(Delloye, Eq. 1): H(sigma) = - sum_{i,j} J_ij sigma_i sigma_j = - I, where I is the
detected intensity, here I = sum_{m in S} I_m.

Minimising H = maximising the detected intensity at the target modes. Every camera frame
measures the energy of the whole configuration at once ("parallel measurements of the
energy"; Delloye, Methods). H is invariant under the global flip sigma -> -sigma (the
field changes sign, the intensity does not), so ground states are at least doubly
degenerate.

Note (derived here, not stated in the paper): for one target mode with transmission row
t, J_ij = Re(t_i conj(t_j)) = Re(t_i)Re(t_j) + Im(t_i)Im(t_j), a coupling matrix of rank
<= 2. Without a phase bias its ground state follows the signs of the (random) phases of
t, not a uniform magnetization; with the phase bias computed from T (card
coupling_matrix_from_tm) the ground state becomes a magnetized region. Two target modes
give two regions whose overlap couples them (card replica_overlap).

---

## Card `lab_capture_and_registration` — Lab capture chain and registration: mask -> trigger -> frame accounting, phase tags, 3x3 windows, exposure in ticks, clipping

Source: PhotonicsAI lab (YSU), unpublished lab results: docs/lab/hardware_audit.md §3; docs/lab/experiments_overview.md §2.2-2.4, §2.6, §4; lab_reference/code/optical_rc/software_rig.py; lab_reference/code/optical_rc/paper_tm_acquire.py (exposure probe); data/lab/data/README.md
Tags: lab, capture, trigger, registration, phase tags, exposure, clipping, data quality

Every TM or RC sample is a triple (mask, trigger event, frame). A sample is valid only if
the frame provably belongs to that mask; the lab treats this as the first thing to
verify (automation priority 1: registration and capture check).

Capture chain. Early runs: the SLM write emits a pulse to the camera's external input,
the camera waits a programmed delay and integrates. Later runs (RC cycles, publication
TMs): the SLM write is confirmed first (pulse disabled), the host waits a short settle
(20 ms in RC, 30-60 ms in TM series), then fires a software trigger; a frame is accepted
only if the camera frame counter rose by exactly one, else the camera is re-armed (up to
3 attempts) with the same mask held. Counters, monotonic times and attempts are logged
per frame. Diagnostics (26 Oct): 908 frames, one frame per SLM write, no retries.
SLM optical settling matters: the A/B transition error fell from RMS 7.4-7.8 to 2.2-2.5
gray levels when the exposure started 6-12 ms after the write instead of 0 ms.

Exposure. The camera exposure ("shutter") is in SDK ticks; in one checked mode 2000 /
6480 / 12960 ticks measured ~2.0 / 6.5 / 13.0 ms, but tick size and quantisation depend
on the sensor mode. Note: camera gain, camera digital gain and the RC encoder gain are
three different things. Publication TMs choose exposure per point with a probe on 12
fixed masks: accept when the worst window has <= 0.2% values >= 254 DN and P99 <= 230 DN
(raise exposure while P99 < 110); e.g. 6838 ticks at 3 Vpp vs 850 at 12 Vpp. Clipping is
counted as values >= 254 DN (8-bit) and is a data-quality flag, never silently ignored.

Registration. Outputs are 3x3 camera windows (mean of 9 pixels). Square geometry:
windows at the registered geometric centres of the 16 SLM input rectangles; nested
geometry: centres of 384 inner spots. The camera image is flipped relative to the SLM.
Phase tags (add pi = +128 code to one control, compare with a baseline frame) localised
16/16 squares and 96/96 + 16/16 spots at 12 Vpp; a retag uses 3 backgrounds x 4 phases
per control. A tilt and crop error were found in nested geometry: median landmark error
16.7 -> 8.6 px after correction. Exact replay needs the saved detector centres, ROI and
phase codes. SLM carrier: alternating 0/128 columns added mod 256 on driven areas only.

Note (lab caveats): speckle correlation radius was ~9-13 px, so a 3x3 window is not
guaranteed to be one complex channel; brightness of the 16 areas differed 7.7x at
12 Vpp, and adding +64 to the whole raster changed collected light by ~32% (LUT,
polarisation, grating, diffraction orders or stray coherent light). A good tag and a bad
blind TM fit are compatible: tags check addressing, not the scalar model.
Historical values, not allowed device settings.

---

## Card `lab_goals_and_constraints` — What the lab wants from this system: main cycle capture -> TM -> Ising, no RC, bench constraints, result format

Source: PhotonicsAI lab (YSU), unpublished lab results: the lab head's answers of 12 Dec 2026 (our retelling), docs/lab/LAB_ANSWERS.md §1-7
Tags: lab, priorities, scope, constraints, laser, slm, reporting

Main cycle of this system, in order: (1) capture and registration check (card
lab_capture_and_registration), (2) transmission matrix (card lab_tm_protocol), (3) Ising
(card lab_ising_plan), started as early as possible and simply, without the background b.
Reservoir computing is NOT done in this system (card optical_reservoir_computing is
background only). Cell stability and hysteresis studies (cards lcc_settling_and_history,
lcc_voltage_locality) are low priority: outside the main cycle, only when needed, e.g.
when a TM fails its gates and the cell state is the suspect.

Cell preparation: OFF (generator output CH1 disabled) for 2 min -> target voltage ->
wait 2 min; 2 min is enough (card lcc_settling_and_history).

TM: the lab's October version is canonical (card lab_tm_protocol), but the lab wants its
parameters re-tuned and is open to another algorithm (e.g. GGS 2-1, card
ggs_transmission_matrix) if a comparison on the same blind metrics justifies it.

Bench constraints stated by the lab (they shape plans; command limits still come only
from the device registry):
- the laser is operated only at 1.0-2.5 W, never below or above;
- there is no active emergency stop for the camera or the SLM;
- an SLM SDK failure is recovered only by rebooting the PC, so plans should avoid
  needless SLM re-initialisation;
- the SLM look-up table (LUT) is the manufacturer's hardware setting and is not changed;
- runs on the bench happen only with an operator physically present, who confirms each
  run; reading device state is unrestricted.

Result format the lab wants: qualitative figures with explanations (what was measured,
what it shows, how far to trust it), not only tables of numbers.

---

## Card `lab_ising_plan` — Lab plan for an Ising proof of concept: 16 binary-phase spins, energy check against brute force, then optimisation

Source: PhotonicsAI lab (YSU), unpublished lab results (plan, no hardware result yet) and the lab head's answers of 12 Dec 2026: docs/lab/LAB_ANSWERS.md §1; docs/lab/experiments_overview.md §2.7 (Ising and object recovery), §5 (Delloye), §6.5, §7 row 6
Tags: lab, ising, plan, brute force, binary phase, bias, local field

Status: a plan only. The lab has no completed hardware Ising (or known-object recovery)
benchmark. Priority (lab head, Dec 2026; card lab_goals_and_constraints): Ising is the
third step of this system's main cycle (capture/registration check -> TM -> Ising) and
should start as early as possible and simply: first WITHOUT the background b (pure
couplings J, b = 0). The local-field note at the end is a later step, not the first.

Planned proof of concept: 16 spins as binary phases (sigma_i = +-1, i.e. codes 0 / 128 of
16 SLM control regions), camera windows and their weights w_m fixed in advance. First
check that the measured weighted intensity follows the fitted model
  I(sigma) = || A sigma + b ||^2_W = sum_m w_m | sum_i T_mi sigma_i + b_m |^2
against a full digital enumeration of all 2^16 = 65 536 configurations, and only then
evaluate an optimisation algorithm on the bench. The same "verify the energy functional
first, then optimise" order is planned for known-object recovery (compare with digital
reconstruction).

Relation to Delloye et al. 2023 (card coupling_matrix_from_tm): there the coupling is
shaped by geometry and the diffuser; the lab proposes to measure the coupling kernel of
its voltage-tunable LC cell and the energy functional separately. The voltage-dependent
locality (card lcc_voltage_locality) is the candidate knob for short- vs long-range
coupling. Note: the TM must pass the lab's blind gates (card lab_tm_protocol) in the
same prepared cell state (card lcc_settling_and_history) before its J is trusted.

Note (our derivation, to be checked): with the lab's bias b the energy H = -I(sigma) is
an Ising model WITH a local field,
  H = - sum_{i,j} J_ij sigma_i sigma_j - sum_i h_i sigma_i - const,
  J_ij = Re sum_m w_m T_mi conj(T_mj),   h_i = 2 Re sum_m w_m conj(b_m) T_mi,
  const = sum_m w_m |b_m|^2,
so a non-zero b breaks the sigma -> -sigma symmetry (the double degeneracy in card
ising_energy_from_intensity holds only for b = 0). The lab's b is a coherent background
field, not the SLM phase bias phi_bias of card coupling_matrix_from_tm. With N = 16 the exact ground state is cheap to enumerate (our brute-force
metrics cover N <= 20).

---

## Card `lab_tm_protocol` — Lab TM retrieval protocol: GGS-like fit with a coherent bias b, multistart, train/validation/blind split and blind-r acceptance gates

Source: PhotonicsAI lab (YSU), unpublished lab results: lab_reference/code/optical_rc/paper_tm_review.py (fit, artifact_flags, evaluate), lab_reference/code/optical_rc/paper_tm_acquire.py (COUNTS, code ranges), lab_reference/code/TM_Retrieval_Codex/src/tm_retrieval/retrieval.py, lab_reference/code/TM_Retrieval_Codex/retrieve_4x4_tm.py; docs/lab/experiments_overview.md §2.1, §2.6; data/lab/data/README.md
Tags: lab, transmission matrix, calibration, phase retrieval, ggs, bias, multistart, blind validation

Inputs: L masks of uint8 codes c (one per SLM control region); code c -> phasor
exp(2 pi i c / 256). Design matrix A = [X, 1] (L x (N+1)): the column of ones carries a
constant complex field b per output (coherent background, NOT the camera dark level).
Measured intensity I per output = mean over a 3x3 camera window and 3 repeated frames, in
camera gray levels (DN). Each output is fitted independently (own phase gauge).

Iteration (reference version, paper_tm_review.fit; all outputs as columns of W):
  W <- pinv(A_train) [ sqrt(I_train) * exp(i arg(A_train W)) ],   240 iterations
Prediction: I_hat = |A W|^2 (includes b). Rows 0..N-1 of W are T (axes input x output),
row N is b. Four starts per output: lift of a coarser ("grouped") solution when
available, a spectral start (25 power iterations of A^H diag(I/mean I) A), and random
complex starts; the start with the lowest VALIDATION intensity MSE wins, per output.

Split (fresh random codes per point): N = 16 or 32 controls -> 768 train / 128
validation / 192 blind_full / 192 blind_half masks; N = 400 -> 3072/256/256/256.
blind_half uses only codes 0-127 (half of the phase range) to test generalisation
outside the training distribution. Blind sets are never used for any choice.

Acceptance (per blind set, r = Pearson r of measured vs predicted intensity per output):
- correlation gate: mean r >= 0.90 AND >= 90% of outputs with r >= 0.90;
- joint gate: additionally >= 90% of outputs have r >= 0.90 AND no large residual, where
  large = |res - median(res)| > max(6 * 1.4826 * MAD, 15% of the train P95-P5 span,
  3 DN). Also stored: clipping (>= 254 DN), replay r of fixed reference masks taken
  before/after, per-output local power from |T|^2 normalised over inputs (b excluded).
Example: 12 Nov square 3 Vpp passed both gates on both blind sets; 12 Vpp failed.

Earlier versions (Oct 2026): normalised I/255; 512 fit + 128 held-out; one or three
random starts (seeds 11/23/37) x 300 iterations chosen by TRAINING amplitude residual;
acceptance (tmdp series) mean held-out r >= 0.8 (r >= 0.6 per output to "qualify").
Note: some series re-acquired a point up to 6 times and kept runs with good held-out r -
a selection bias.

Discrepancy with Huang et al. 2021 (card ggs_transmission_matrix): (1) the lab adds the
bias column b, Huang's model E = P X^T has none; (2) only |E|^1 (= GGS 1 in Huang's
terms), no GGS 2-1 exponent schedule; local optima are handled by multistart and a
spectral start instead; (3) a fixed iteration count, no X_f vs X_{f-2} stopping rule;
(4) heavily over-determined: L_train/N = 48 for N = 16 (Huang: gamma = 4-7), 7.7 for
N = 400; (5) accuracy = blind intensity prediction r (works on hardware) instead of
enhancement or row correlation with a known T; (6) axes input x output (Huang: X is
output x input). Note: phase tags in the lab only check registration; no interferometric
(Popoff-type) measurement.

Our checks (scientific_core.tm_protocol = calibration algorithm lab_multistart): on the
12 Nov square points our fit with the lab's seed reproduces its blind r, predictions and
local power to ~1e-6 and the same gate verdicts (also in complex64). Synthetic truth at lab
sizes (N = M = 16, 768 train): T and b recovered up to each output's phase (row
correlation > 0.9999). On the same data GGS 2-1 (no b) matches it when b = 0 but drops to
blind r ~0.84 / ~0.57 for |b| = 0.5 / 1 x RMS of T x and fails both gates. With few
averaged frames, shot-noise or clipped (255) samples raise residual flags: the joint gate
fails while r stays ~0.99 - it is the gate that sees saturation and outliers. Lab
questions #17/#18 on the fit are still open; the reference code is followed.

---

## Card `lcc_settling_and_history` — LC cell: settling times, history dependence, OFF vs 0.1 Vpp, the lab's reset (OFF 2 min -> V -> 2 min), drift

Source: PhotonicsAI lab (YSU), unpublished lab results and the lab head's answers of 12 Dec 2026: docs/lab/LAB_ANSWERS.md §4; docs/lab/experiments_overview.md §2.2-2.5, §3 (glossary), §4, §6.1; data/lab/data/voltage_history_retry02/analysis.json; lab_reference/code/TM_Retrieval_Codex/platform_bridge/POLICY.json; lab_reference/code/optical_rc/settling_check.py
Tags: lab, lc cell, settling, history, hysteresis, drift, stability, reset

A voltage setpoint is not a state: the optical response of the LC cell depends on how
and how long ago it got there (q in E = H(V, q) x + b). Every TM or RC measurement must
record the voltage path and the dwell times, and judge stationarity by measurement.

Transients (Oct 2026):
- Switch 12 -> 0.1 Vpp: the mean signal in two consecutive frames fell from 155.5 to
  1.03 gray, then 4.43 after 5 s and 16.38 after 300 s (first frame partly saturated, so
  no time constant can be fitted). A TM taken right after the switch was useless (mean
  r 0.014) versus r 0.758 after 300 s.
- After this history, OFF read 15.59 gray versus 10.66 for the initial OFF.
- Fixed-pattern stability (one mask, ~2 frames/s, r = pixel correlation of frames):
  OFF over 10 min r(first, last) 0.888 with mean brightness 8.02 -> 8.01; 1.5 Vpp reached
  from below r 0.751 vs from above 0.927 within the 300 s dwell; between the two
  histories at 1.5 Vpp r 0.574 at the start and 0.778 at the end. Order and time were not
  counterbalanced (one run). In the same run steps up (1.0 -> 1.2 -> 1.5 -> 2.0 Vpp)
  decorrelated the pattern much more than steps down (2.0 -> 1.75 -> 1.5 Vpp); consecutive
  frames correlated at r ~0.97-0.98 (the repeatability ceiling).
- RC cycles: 8 Vpp after a 600 s dwell gave 99.8% of late frames with r >= 0.90, while
  1 Vpp stayed unstable within 20 min; returning to 4 Vpp after 180 s gave a reference r
  of only 0.231 (cycle 6). Between preparations even the same-macro power changed.

Dwell practice that varied between campaigns: 15-30 s per ascending step (Oct),
60 s per step in descending sweeps (120 s first), 300 s before publication TMs (300 s
first / 60 s next in centred sweeps), 600-900 s in RC cycles. A lab script adds one extra
180 s dwell when the 1-min fixed-pattern r falls below 0.5 at <= 1 Vpp and keeps both
measurements. Note: these historical dwells were protocol choices, not validated settle
times; the lab's current rule is below.

OFF vs 0.1 Vpp: "CH1 OFF" (output disabled) and 0.1 Vpp are different preparations with
different responses; "no_generator" means the generator was not touched, not that the
cell was undriven. Historical downward reset: 12 Vpp -> OFF -> 0.1 Vpp -> 5 s OFF -> ON ->
60-120 s -> target. Note: in a monotone descending sweep such a reset changes the object
being compared, so descending sweeps deliberately skip it.

Lab rule (lab head, Dec 2026): OFF means the generator output CH1 is disabled. The
standard preparation (reset) is: output OFF for 2 min -> set the needed voltage -> wait
2 min; a 2 min dwell after a voltage change is enough. This replaces the historical
downward reset above as the default preparation. A reset makes the cell arrive at the
target from OFF (from below); a monotone descending sweep still skips it on purpose.

Illumination change (separate from voltage): after the light changed, the first frame
(0.05 s) had 11-12% of the original brightness, > 90% recovered after 2.5-2.6 s. With
constant light the global CV was 0.5-0.9% but 15-18% over the 16 windows: a stable mean
brightness does not imply a stable per-window response.

Note (our digital twin, not a lab result): a phenomenological model fitted to these
data (configs/worlds/lcc_twin.yaml, scripts/calibrate_lcc_twin.py) needs a fast component
(fixed at 0.5 s; most of the change) plus a slow one of about a minute (49-64 s in the
two best fits, other fits up to hundreds of seconds: one run barely determines it) and a
slow random drift. So 5-30 s dwells leave visible motion,
while after ~5 slow constants (minutes) only drift remains. After the lab's 2 min the
twin keeps a few per cent of the slow component, consistent with "2 min is enough".

Open (lab): separate electrical history, illumination and drift (repeat identical
voltage paths on different preparations/days; measure cell voltage, temperature, input
and output optical power). Historical values, not allowed device settings.

---

## Card `lcc_voltage_locality` — LC cell: voltage-controlled locality of the TM (diagonal power fraction D), hysteresis, unreliable fits above ~10 Vpp

Source: PhotonicsAI lab (YSU), unpublished lab results: docs/lab/experiments_overview.md §2.3, §2.6, §4; data/lab/data/summary_tables/ (tmdp_23_voltage_six_run_summary.csv, summary.json); data/lab/data/square_tm_20261112/*/quality.json
Tags: lab, lc cell, voltage, locality, tmdp, hysteresis, transmission matrix

Setup (lab): SLM phase masks pass through a separate liquid-crystal cell (LCC) driven by
a sine voltage (CH1, amplitude in Vpp; the drive frequency of these measurements is
not known yet - the lab's runs used 1-20 kHz, 7 kHz now) before the camera. Lab field
model: E = H(V, q) x + b, where q is the preparation/history of the cell and b a coherent
background field. The voltage changes how local the input -> output coupling is.

Locality metric (4x4 "square" geometry: 16 SLM input rectangles, 16 camera 3x3 windows
at the registered centres of the inputs; TM T with axes input x output):
  D = mean_j ( |T[j,j]|^2 / sum_i |T[i,j]|^2 )      (TMDP, "TM diagonal power fraction")
For 16 equal inputs (no locality) D = 1/16 = 0.0625; D -> 1 means each output sees only
its own input. D describes the fitted coefficients only: it says nothing about absolute
transmission, rank, memory or RC quality, and is meaningful only when the fit predicts
held-out intensities well.

Measured (Oct 2026, 4x4, 1.0 W, 512 fit + 128 held-out masks):
- Ascending, selected runs (6 per voltage, 23 voltages): D ~ 0.07 for 0.3-1.0 Vpp,
  0.15 at 1.1, rising to ~0.38 at 2.7-3.6, ~0.33 at 6, ~0.39 at 8, 0.57 at 10,
  0.82 at 12 Vpp. The dip 3.6 -> 6 Vpp appeared in all six ascending series.
- Descending, no selection (12 -> 0.3 Vpp, then OFF; 6 passes): D ~ 0.15-0.21 from OFF
  to 8 Vpp, 0.84 at 10 and 0.86 at 12 Vpp. Open: this branch was measured only after a
  12 Vpp excursion; whether a smaller reversal (e.g. 4 -> 2 Vpp) lands on it is unknown.
- So the same setpoint gives different D going up vs down (e.g. 1.0 Vpp: 0.07 up vs 0.19
  down; 2.85 Vpp: 0.38 up vs 0.21 down). Note: this is consistent with hysteresis or a
  long history dependence, but the lab has NOT separated it from drift, different
  selection rules and different masks; the two series also ran on different days.
- Nov 2026 matched square sweeps confirmed up/down differences at moderate voltages
  (e.g. 2.85/4/6 Vpp: D up 0.60/0.48/0.53 vs down 0.52/0.33/0.23, with the blind
  correlation gate passed both ways).

High voltage (>= ~10 Vpp): TM fits are not reliable. 12 Nov ascending square run:
3 Vpp passed both blind gates (mean blind r 0.965 / 0.975), 12 Vpp failed (0.299 /
0.378, no output with r >= 0.90; fitted local power 0.19, October ascending D 0.82). In the
17-18 Nov 8-12 Vpp sweeps (0.2 Vpp step) the correlation gate passed only 2/21 points up
and 7/21 down; the lab concludes estimates above ~10 Vpp are unfit for firm conclusions.
Suspected causes (open): registration, SLM LUT, grating phase-amplitude response, stray
coherent light, scalar 3x3-window model, too weak phase excitation.

Note (our simulation, to be checked): D is computed from ONE fitted TM, i.e. one speckle
realisation. For a random speckle with a given interaction length, D scatters between
realisations (about +-0.05 at D ~ 0.35 on the 4x4 grid) and its mean is below the
"envelope" value |w_jj|^2 / sum_i |w_ij|^2 (0.70 instead of 0.82). Single-run differences
of a few hundredths are therefore not evidence by themselves.

Note: voltages are generator setpoints; the voltage actually across the cell (load,
cable, DC offset) is unknown. Historical values, not allowed device ranges.

---

## Card `optical_reservoir_computing` — Optical reservoir computing on the lab bench (Kuramoto-Sivashinsky forecast): scheme, protocol, results of cycles 1-13, main open problem

Source: PhotonicsAI lab (YSU), unpublished lab results: docs/lab/experiments_overview.md §1, §2.5, §2.7, §5, §6.3; lab_reference/code/optical_rc/core.py (ridge readout, encoding). Scheme after Rafayelyan et al., PRX 10, 041037 (2020) as summarised by the lab (paper not in data/papers)
Tags: lab, reservoir computing, kuramoto-sivashinsky, forecasting, ridge, feedback, benchmark

Status in this system: OUT OF SCOPE (lab head, Dec 2026, docs/lab/LAB_ANSWERS.md §1):
the lab does not run reservoir computing through this system. The card stays only as
background on how the cell and the bench behave; do not plan RC experiments.

Main scientific question of the lab's RC programme: can the LC-cell voltage and the spatial encoding
give a reproducible optical reservoir coupling that improves forecasting of
spatio-temporal chaos? Ising is only planned (card lab_ising_plan).

Scheme (Rafayelyan et al. 2020, per the lab): the SLM phase encodes the current input
u_t and the previous reservoir state; scattering mixes the fields; intensity detection
is the nonlinearity; the PC feeds the measured state back to the SLM (digital
recurrence); a linear readout is trained. The paper used up to 50 000 optical nodes on a
KS benchmark. The lab adds the voltage-tunable LC cell. Note: we have not read the paper
ourselves; its optics and diffuser must not be assumed for this bench.

Lab protocol: KS task with 16 observations of a periodic KS field (64 grid points,
length 22, step 0.25), chronological splits. Encoding: feedback phase g * pi * I / 255,
input phase pi * u, wrapped mod 2 pi; typically 384 feedback spots + 16 input areas.
Before a run: registration, exposure probe, repeat-frame check and dwell at the voltage;
grouped TM on 32 command modes (fine TM: 400 codes). Then washout, teacher forcing,
ridge readout on train only, model choice on validation, re-drive of the recorded input,
then closed-loop autonomous forecast. Typical budget 200 washout / 3000 train / 600
validation / 1000 test steps. Metrics: one-step NRMSE (normalised by the fixed train
std), accurate prefix = steps until NRMSE first exceeds 0.4, errors over the first 43
and all 130 (or 300) steps. Baselines on the same starts: persistence, linear, ESN,
quadratic models with the same digital history.

Results (Oct-Nov 2026, single trajectories, few preparations):
- Cycle 1: best optical one-step NRMSE 0.096 vs persistence 0.052 and ESN-384 0.009.
- Cycle 3 (8 Vpp, 600 s dwell): optical + input 0.032 vs input-only 0.053; prefixes
  [23, 16, 21] vs [3, 7, 6].
- Cycle 6: best optical mean prefix [9, 14, 37] (4 Vpp) vs digital quadratic-history
  [72, 57, 104]; every forecast lost accuracy before leaving the valid range.
- Cycle 9: 3-frame averaging lowered noise but gave 9 better / 8 worse / 1 tie.
- Cycles 10-11: 2-8 Vpp gave longer mean prefixes than OFF (~18-22 vs ~13-14 steps);
  8 beat 4 Vpp in prefix on three new trajectories, but not in all-130 NRMSE, and
  digital history was stronger.
- Cycle 12: 576 vs 384 spots at equal area - no stable gain.
- Cycle 13: camera correction on top of identical digital history changed the accurate
  prefix by -1.8 / +0.2 and -0.4 / 0 steps (4 / 8 Vpp); no reproducible camera gain.
- Publication RC: monotone OFF->1->2->4->8 Vpp gave controlled 4 Vpp - OFF = +11.8 steps
  (95% CI 6.6 to 17.0, 5 pairs), but the 4 Vpp vs OFF follow-up intervals all include 0.

Main open problem: does the camera add information beyond the same digital history?
Needed: matched response, gain, SNR and rate; IID-input memory tasks; separating PC
feedback from any material memory of the cell; shorter time between training and
autonomous starts. Note: a voltage effect on locality is established (card
lcc_voltage_locality); an RC advantage over strong digital models is not.

---

## Card `replica_overlap` — Replica overlap and coupled spin clusters (two foci)

Source: Delloye et al. 2023 (arXiv:2309.10764), Fig. 3, Fig. 4 and the definition of q_alpha_beta in the text
Tags: replica, overlap, parisi, replica symmetry breaking, two foci, clusters, thin diffuser

Optimising the summed intensity of two camera pixels creates two regions of magnetized
spins (with the phase bias from T); their extent is set by the interaction length. Where
the regions overlap, the spins contribute to both foci and couple the two clusters. The
overlap can be tuned by the diffuser-camera distance or, at fixed distance, by moving the
two target pixels on the camera (Delloye, Fig. 3 and text).

Replicas alpha, beta are ground states found from different random starts. Their
correlation is evaluated in a zone of interest smaller than the full SLM mask (green
square in Fig. 4a). Delloye plots q_max = argmax_q P(q) of the distribution of q.

Discrepancy: the paper defines (as printed, for fully magnetized configurations)
q_alpha_beta = 1 - |sum_i (X_i^alpha - X_i^beta)| / N with X in {-1, 1}; the typeset
formula looks garbled. We use the standard Parisi overlap
q = (1/N) sum_i sigma_i^alpha sigma_i^beta in the zone of interest and compare |q|
(because of the global flip symmetry). Both measure how similar replica ground states
are, but their numerical values differ.

Physics (Delloye, Fig. 4 and text): uncoupled regions are magnetized independently, so
their relative orientation agrees only ~50% of the time; when the regions get closer and
overlap, their magnetizations become correlated and the replica correlation approaches
1 - replica-to-replica fluctuations vanish, in analogy with replica symmetry breaking.

---

## Card `tm_quality_metrics` — Measuring transmission-matrix accuracy invariantly

Source: Huang et al., Photonics Research 9(1), 34 (2021), Sec. 3 (enhancement as accuracy measure) and Fig. 3d (correlation coefficient between correct and retrieved TM rows)
Tags: transmission matrix, correlation, accuracy, calibration, metric

Intensity-only retrieval determines every row of T only up to an unknown global phase
(card intensity_only_measurement), so an element-wise error is meaningless. Two
phase-invariant metrics:

1. Row correlation, when the true T is known (simulation only):
   |<x_hat, x>| / (|x_hat| |x|) per row, averaged over rows; 1 = perfect up to a phase.
   Huang et al. use the absolute value of the correlation coefficient between one row of
   the correct and of the retrieved TM (Fig. 3d).
2. Focusing enhancement relative to theory, eta / eta_theory (card focusing_enhancement),
   which works on real hardware too; Huang et al. use it as their main accuracy measure.

Note: Fig. 3d specifically shows binary-amplitude probing (DMD), where all methods stay
at a correlation of about 0.6 regardless of gamma; with phase-only probing (our case)
GGS 2-1 reaches near-perfect accuracy at gamma = 4 (Fig. 2).

The calibration is valid only for the medium state it was measured in: the TM is
sensitive to translations/rotations of the medium and to the input and detection
hardware; Delloye et al. report a stability time of ~120 min (within 10%) (Methods).
Changing the medium or the SLM macro-pixel grid requires a new calibration.
<!-- END VERBATIM KNOWLEDGE PACK -->
