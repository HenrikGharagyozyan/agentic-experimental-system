---
id: lcc_settling_and_history
title: "LC cell: settling times, history dependence, OFF vs 0.1 Vpp, the lab's reset (OFF 2 min -> V -> 2 min), drift"
source: "PhotonicsAI lab (YSU), unpublished lab results and the lab head's answers of 12 Dec 2026: docs/lab/LAB_ANSWERS.md §4; docs/lab/experiments_overview.md §2.2-2.5, §3 (glossary), §4, §6.1; data/lab/data/voltage_history_retry02/analysis.json; lab_reference/code/TM_Retrieval_Codex/platform_bridge/POLICY.json; lab_reference/code/optical_rc/settling_check.py"
tags: [lab, lc cell, settling, history, hysteresis, drift, stability, reset]
---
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
