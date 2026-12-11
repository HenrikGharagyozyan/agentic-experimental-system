---
id: lab_tm_protocol
title: "Lab TM retrieval protocol: GGS-like fit with a coherent bias b, multistart, train/validation/blind split and blind-r acceptance gates"
source: "PhotonicsAI lab (YSU), unpublished lab results: lab_reference/code/optical_rc/paper_tm_review.py (fit, artifact_flags, evaluate), lab_reference/code/optical_rc/paper_tm_acquire.py (COUNTS, code ranges), lab_reference/code/TM_Retrieval_Codex/src/tm_retrieval/retrieval.py, lab_reference/code/TM_Retrieval_Codex/retrieve_4x4_tm.py; docs/lab/experiments_overview.md §2.1, §2.6; data/lab/data/README.md"
tags: [lab, transmission matrix, calibration, phase retrieval, ggs, bias, multistart, blind validation]
---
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
