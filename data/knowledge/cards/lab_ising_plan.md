---
id: lab_ising_plan
title: "Lab plan for an Ising proof of concept: 16 binary-phase spins, energy check against brute force, then optimisation"
source: "PhotonicsAI lab (YSU), unpublished lab results (plan, no hardware result yet) and the lab head's answers of 12 Dec 2026: docs/lab/LAB_ANSWERS.md §1; docs/lab/experiments_overview.md §2.7 (Ising and object recovery), §5 (Delloye), §6.5, §7 row 6"
tags: [lab, ising, plan, brute force, binary phase, bias, local field]
---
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
