---
id: lab_goals_and_constraints
title: "What the lab wants from this system: main cycle capture -> TM -> Ising, no RC, bench constraints, result format"
source: "PhotonicsAI lab (YSU), unpublished lab results: the lab head's answers of 12 Dec 2026 (our retelling), docs/lab/LAB_ANSWERS.md §1-7"
tags: [lab, priorities, scope, constraints, laser, slm, reporting]
---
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
