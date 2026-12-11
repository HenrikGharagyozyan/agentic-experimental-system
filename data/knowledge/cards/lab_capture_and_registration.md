---
id: lab_capture_and_registration
title: "Lab capture chain and registration: mask -> trigger -> frame accounting, phase tags, 3x3 windows, exposure in ticks, clipping"
source: "PhotonicsAI lab (YSU), unpublished lab results: docs/lab/hardware_audit.md §3; docs/lab/experiments_overview.md §2.2-2.4, §2.6, §4; lab_reference/code/optical_rc/software_rig.py; lab_reference/code/optical_rc/paper_tm_acquire.py (exposure probe); data/lab/data/README.md"
tags: [lab, capture, trigger, registration, phase tags, exposure, clipping, data quality]
---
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
