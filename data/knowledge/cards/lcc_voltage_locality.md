---
id: lcc_voltage_locality
title: "LC cell: voltage-controlled locality of the TM (diagonal power fraction D), hysteresis, unreliable fits above ~10 Vpp"
source: "PhotonicsAI lab (YSU), unpublished lab results: docs/lab/experiments_overview.md §2.3, §2.6, §4; data/lab/data/summary_tables/ (tmdp_23_voltage_six_run_summary.csv, summary.json); data/lab/data/square_tm_20261112/*/quality.json"
tags: [lab, lc cell, voltage, locality, tmdp, hysteresis, transmission matrix]
---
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
