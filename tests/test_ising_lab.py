"""Ising in the lab's formulation: weighted windows, no background b, ground-state checks."""

import numpy as np
import pytest

from experimental_system.scientific_core import ising, slm_masks
from experimental_system.scientific_core.types import ComplexArray, SpinArray


def _tm(seed: int, m: int = 16, n: int = 16) -> ComplexArray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(m, n)) + 1j * rng.normal(size=(m, n))


def _all_spins(n: int) -> SpinArray:
    codes = np.arange(1 << n)[:, None] >> np.arange(n)[None, :] & 1
    return (1 - 2 * codes).astype(np.int8)


def test_minus_weighted_intensity_is_minus_sigma_j_sigma() -> None:
    tm, windows, weights = _tm(0), [5, 9], [1.0, 0.25]
    spins = _all_spins(16)[::97]  # a spread of configurations
    field = spins.astype(np.complex128) @ tm.T  # E = T sigma, no background b
    intensity = 1.0 * np.abs(field[:, 5]) ** 2 + 0.25 * np.abs(field[:, 9]) ** 2
    coupling = ising.coupling_matrix(tm, windows, weights)
    assert np.allclose(ising.energy(coupling, spins), -intensity)
    assert np.allclose(ising.energy_optical(tm, windows, spins, weights), -intensity)


def test_the_field_through_the_lab_mask_is_the_same() -> None:
    """E = T x with x the zone phasors of the mask's codes: for spins, x = sigma."""
    tm = _tm(1)
    spins = np.where(np.random.default_rng(2).random(16) < 0.5, 1, -1).astype(np.int8)
    mask = slm_masks.encode_mask(slm_masks.spins_to_codes(spins))
    x = slm_masks.zone_phasors(slm_masks.decode_codes(mask))
    assert np.allclose(tm @ x, tm @ spins)


def test_default_weights_are_one_and_bad_weights_are_refused() -> None:
    tm = _tm(3)
    assert np.allclose(ising.coupling_matrix(tm, [5]), ising.coupling_matrix(tm, [5], [1.0]))
    for bad in ([1.0, 2.0], [-1.0], [0.0]):
        with pytest.raises(ValueError):
            ising.coupling_matrix(tm, [5], bad)


def test_j_ignores_the_unknown_phase_of_each_output_row() -> None:
    tm = _tm(4)
    phases = np.exp(1j * np.random.default_rng(5).uniform(0, 2 * np.pi, 16))
    estimate = phases[:, None] * tm * 3.7  # another phase per output and another scale
    assert np.allclose(
        ising.coupling_matrix(estimate, [5]), 3.7**2 * ising.coupling_matrix(tm, [5])
    )


def test_exact_minimum_has_the_pair_plus_minus_sigma() -> None:
    coupling = ising.coupling_matrix(_tm(6), [5])
    e_min, ground = ising.exact_ground_state(coupling)
    energies = ising.energy(coupling, _all_spins(16))  # all 65 536 configurations
    assert e_min == pytest.approx(energies.min())
    assert int(np.isclose(energies, e_min).sum()) == 2  # sigma and -sigma
    assert ising.same_up_to_flip(ground, (-ground).astype(np.int8))
    assert not ising.same_up_to_flip(ground, np.ones(16, dtype=np.int8))


def test_compare_ground_states_same_model() -> None:
    coupling = ising.coupling_matrix(_tm(7), [5])
    result = ising.compare_ground_states(3.0 * coupling, coupling)  # scale does not matter
    assert result.same and result.overlap == 1.0 and result.gap == pytest.approx(0.0)


def test_compare_ground_states_other_model() -> None:
    reference = ising.coupling_matrix(_tm(8), [5])
    model = ising.coupling_matrix(_tm(9), [5])
    result = ising.compare_ground_states(model, reference)
    assert not result.same and result.gap > 0
    assert result.overlap == pytest.approx(
        abs(ising.overlap(result.model_spins, result.reference_spins))
    )
    assert ising.overlap(result.model_spins, result.reference_spins) >= 0  # aligned by +-


def test_level_gap_is_the_second_level_above_the_ground_pair() -> None:
    coupling = ising.coupling_matrix(_tm(10), [5])
    energies = np.unique(np.round(ising.energy(coupling, _all_spins(16)), 9))  # levels
    expected = (energies[1] - energies[0]) / abs(energies[0])
    assert ising.level_gap(coupling) == pytest.approx(expected)
    assert ising.level_gap(coupling, chunk=1000) == pytest.approx(expected)  # across chunks
