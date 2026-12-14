"""Optical Ising model (Delloye et al. 2023; Pierangeli et al. 2019).

Spins sigma_i = ±1 are binary phases on the SLM. For target camera modes S:

    H(sigma) = - sum_{m in S} I_m = - sum_{i,j} J_ij sigma_i sigma_j,
    J_ij = Re sum_{m in S} t_mi * conj(t_mj).

With window weights w_m (the lab's formulation, no background b):
    I(sigma) = sum_{m in S} w_m |E_m|^2,  E = T sigma,  H = -I,
    J_ij = Re sum_{m in S} w_m t_mi * conj(t_mj).
Without b, H(sigma) = H(-sigma): ground states come in pairs +-sigma.

(The sign convention follows the self-consistent form; see docs/DEVLOG.md.)
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import numpy.typing as npt

from experimental_system.scientific_core.optics import intensity, propagate
from experimental_system.scientific_core.types import ComplexArray, FloatArray, SpinArray

MAX_EXACT_SPINS = 20


def _weights(targets: Sequence[int], weights: Sequence[float] | None) -> FloatArray:
    """Window weights w_m: all 1 by default; non-negative, not all zero."""
    if weights is None:
        return np.ones(len(targets), dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (len(targets),):
        raise ValueError(f"expected {len(targets)} weights, got shape {w.shape}")
    if (w < 0).any() or not w.any():
        raise ValueError("weights must be non-negative and not all zero")
    return w


def coupling_matrix(
    tm: ComplexArray, targets: Sequence[int], weights: Sequence[float] | None = None
) -> FloatArray:
    """J (N x N, symmetric, real) for the target modes, J_ij = Re sum w_m t_mi conj(t_mj).

    J does not depend on the global phase of any row of T: an intensity-only estimate T^
    (each output known up to its own phase) gives the same J as the true T would.
    """
    rows = tm[list(targets), :]
    w = _weights(targets, weights)
    return np.real(rows.T @ (w[:, None] * np.conj(rows))).astype(np.float64)


def energy_optical(
    tm: ComplexArray,
    targets: Sequence[int],
    spins: SpinArray,
    weights: Sequence[float] | None = None,
) -> FloatArray:
    """H = -(weighted intensity over target modes) for spins (N,) or a batch (K, N)."""
    field = propagate(tm, spins.astype(np.complex128))
    light = intensity(field)
    w = _weights(targets, weights)
    return np.asarray(-(light[..., list(targets)] * w).sum(axis=-1), dtype=np.float64)


def energy(coupling: FloatArray, spins: SpinArray) -> FloatArray:
    """H = -sigma^T J sigma for spins (N,) or a batch (K, N)."""
    s = spins.astype(np.float64)
    return np.asarray(-np.einsum("...i,ij,...j->...", s, coupling, s), dtype=np.float64)


def _energy_chunks(
    coupling: FloatArray, chunk: int
) -> "Iterator[tuple[FloatArray, npt.NDArray[np.int64]]]":
    """Energies of all 2^(N-1) configurations with sigma_0 = +1, in vectorised chunks."""
    n = coupling.shape[0]
    if n > MAX_EXACT_SPINS:
        raise ValueError(f"exact enumeration is limited to N <= {MAX_EXACT_SPINS}, got {n}")
    total = 1 << (n - 1)
    bits = np.arange(n - 1, dtype=np.int64)
    for start in range(0, total, chunk):
        codes = np.arange(start, min(start + chunk, total), dtype=np.int64)
        rest = 1 - 2 * ((codes[:, None] >> bits[None, :]) & 1)
        spins = np.concatenate([np.ones((len(codes), 1), dtype=np.int64), rest], axis=1)
        yield energy(coupling, spins.astype(np.int8)), spins


def exact_ground_state(coupling: FloatArray, chunk: int = 1 << 15) -> tuple[float, SpinArray]:
    """Brute-force minimum of H over all 2^N configurations (N <= 20).

    Uses the global-flip symmetry H(sigma) = H(-sigma): sigma_0 is fixed to +1, so only
    2^(N-1) configurations are evaluated, in vectorised chunks.
    """
    best_energy = np.inf
    best = np.ones(coupling.shape[0], dtype=np.int8)
    for energies, spins in _energy_chunks(coupling, chunk):
        k = int(np.argmin(energies))
        if energies[k] < best_energy:
            best_energy = float(energies[k])
            best = spins[k].astype(np.int8)
    return best_energy, best


def level_gap(coupling: FloatArray, chunk: int = 1 << 15) -> float:
    """Relative gap (E2 - E1) / |E1| between the ground level and the next one (N <= 20).

    E2 is the lowest energy of a configuration other than +-sigma_ground (the pair is one
    level without b). A small gap means a near-degenerate minimum: a measurement must
    resolve intensities that close to tell the two states apart.
    """
    lowest = np.full(2, np.inf)
    for energies, _ in _energy_chunks(coupling, chunk):
        two = np.partition(energies, 1)[:2] if len(energies) > 1 else energies
        lowest = np.sort(np.concatenate([lowest, two]))[:2]
    return relative_energy_gap(float(lowest[1]), float(lowest[0]))


def same_up_to_flip(a: SpinArray, b: SpinArray) -> bool:
    """True if a == b or a == -b (the two ground states of an Ising model without b)."""
    return bool(np.array_equal(a, b) or np.array_equal(a, -b))


@dataclass(frozen=True)
class GroundComparison:
    """The exact ground state of a model J compared with that of a reference J."""

    model_spins: SpinArray  # argmin of H_model, aligned to reference_spins by +-
    reference_spins: SpinArray  # argmin of H_reference
    same: bool  # equal up to the global flip
    overlap: float  # |q| between the two ground states
    gap: float  # (H_ref(model_spins) - min H_ref) / |min H_ref|; 0 = model finds the minimum


def compare_ground_states(model: FloatArray, reference: FloatArray) -> GroundComparison:
    """Would the model's exact minimum be the reference's? Both by full enumeration.

    Used for fit error (model T^ vs T at calibration) and for cell drift (T at calibration
    vs T at optimisation). Scale-free: only the spin configurations and the reference's
    own energies are compared, so T^ in camera units compares with T in model units.
    """
    e_ref, ref_spins = exact_ground_state(reference)
    _, model_spins = exact_ground_state(model)
    q = overlap(model_spins, ref_spins)
    if q < 0:
        model_spins = (-model_spins).astype(np.int8)
    model_energy = float(energy(reference, model_spins))
    return GroundComparison(
        model_spins=model_spins,
        reference_spins=ref_spins,
        same=same_up_to_flip(model_spins, ref_spins),
        overlap=abs(q),
        gap=relative_energy_gap(model_energy, e_ref),
    )


def relative_energy_gap(value: float, ground: float) -> float:
    """(E - E_min) / |E_min|; 0 means the ground state was reached."""
    if ground == 0:
        raise ValueError("ground-state energy is zero; relative gap undefined")
    return (value - ground) / abs(ground)


def magnetization(spins: SpinArray) -> float:
    """|mean(sigma)| (absolute because of the global-flip symmetry)."""
    return float(abs(np.mean(spins.astype(np.float64))))


def overlap(a: SpinArray, b: SpinArray, mask: np.typing.NDArray[np.bool_] | None = None) -> float:
    """Parisi overlap q = (1/N) sum_i a_i b_i over the masked spins (signed)."""
    if mask is not None:
        a, b = a[mask], b[mask]
    if a.size == 0:
        raise ValueError("overlap over an empty set of spins")
    return float(np.mean(a.astype(np.float64) * b.astype(np.float64)))


def replica_overlaps(
    replicas: SpinArray, mask: np.typing.NDArray[np.bool_] | None = None
) -> FloatArray:
    """|q| for every pair of replicas (rows of ``replicas``)."""
    pairs = combinations(range(replicas.shape[0]), 2)
    return np.array([abs(overlap(replicas[a], replicas[b], mask)) for a, b in pairs])


def region_of_interest(
    tm: ComplexArray, targets: Sequence[int], fraction: float = 0.1
) -> np.typing.NDArray[np.bool_]:
    """Spins actually coupled to the targets: sum_m |t_mi|^2 >= fraction * max.

    Like Delloye's "zone of interest": spins with negligible coupling are free (they do
    not change the energy), so including them would add pure noise to the overlap.
    """
    weight = (np.abs(tm[list(targets), :]) ** 2).sum(axis=0)
    return np.asarray(weight >= fraction * weight.max())
