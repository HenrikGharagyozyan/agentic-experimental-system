---
id: optical_reservoir_computing
title: "Optical reservoir computing on the lab bench (Kuramoto-Sivashinsky forecast): scheme, protocol, results of cycles 1-13, main open problem"
source: "PhotonicsAI lab (YSU), unpublished lab results: docs/lab/experiments_overview.md §1, §2.5, §2.7, §5, §6.3; lab_reference/code/optical_rc/core.py (ridge readout, encoding). Scheme after Rafayelyan et al., PRX 10, 041037 (2020) as summarised by the lab (paper not in data/papers)"
tags: [lab, reservoir computing, kuramoto-sivashinsky, forecasting, ridge, feedback, benchmark]
---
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
