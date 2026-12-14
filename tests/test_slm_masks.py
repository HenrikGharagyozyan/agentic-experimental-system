"""The lab's square-grid SLM mask ([platform_integration] §3): geometry, stripes, order."""

import numpy as np
import pytest

from experimental_system.scientific_core import slm_masks as sm
from experimental_system.scientific_core import tm_protocol as tp

DISTINCT = np.arange(1, 17, dtype=np.uint8)  # codes 1..16: no pixel inside a zone is 0


def test_active_pixels_are_the_16_zones() -> None:
    mask = sm.encode_mask(DISTINCT)
    assert mask.shape == (1152, 1920) and mask.dtype == np.uint8
    assert int(np.count_nonzero(mask)) == 542_720 == 16 * 320 * 106


def test_zone_bounds_from_the_audit_table() -> None:
    # [platform_integration] §3: rows y [288,394) [444,550) [600,706) [756,862) from the
    # top, columns x [319,639) [639,959) [959,1279) [1279,1599); zone 0 is bottom left.
    assert sm.zone_bounds(0) == (319, 639, 756, 862)
    assert sm.zone_bounds(3) == (1279, 1599, 756, 862)
    assert sm.zone_bounds(4) == (319, 639, 600, 706)
    assert sm.zone_bounds(12) == (319, 639, 288, 394)
    assert sm.zone_bounds(15) == (1279, 1599, 288, 394)
    with pytest.raises(ValueError):
        sm.zone_bounds(16)


def test_every_zone_holds_its_own_code_at_its_place() -> None:
    mask = sm.encode_mask(DISTINCT)
    for zone in range(16):
        x0, x1, y0, y1 = sm.zone_bounds(zone)
        block = mask[y0:y1, x0:x1]
        assert set(np.unique(block)) == {zone + 1, zone + 1 + 128}
        # just outside the zone: the next zone or code 0, never this zone's code
        if y0 > 0:
            assert mask[y0 - 1, x0] not in (zone + 1, zone + 1 + 128)
        assert mask[y1, x0] not in (zone + 1, zone + 1 + 128)


def test_plus_128_on_odd_absolute_x_mod_256() -> None:
    codes = np.zeros(16, dtype=np.uint8)
    codes[0], codes[1] = 200, 128
    mask = sm.encode_mask(codes)
    x0, x1, y0, _ = sm.zone_bounds(0)
    row = mask[y0, x0:x1].astype(int)
    assert x0 % 2 == 1 and row[0] == (200 + 128) % 256 == 72 and row[1] == 200
    assert (row[0::2] == 72).all() and (row[1::2] == 200).all()
    x0, _, y0, _ = sm.zone_bounds(1)
    assert mask[y0, x0] == 0 and mask[y0, x0 + 1] == 128  # 128 + 128 = 256 -> 0
    assert (mask[y0:, x0 + 1] == mask[y0, x0 + 1]).sum() >= 106  # vertical stripes


def test_gaps_and_margins_are_zero() -> None:
    mask = sm.encode_mask(DISTINCT)
    for y0, y1 in ((394, 444), (550, 600), (706, 756)):  # bands between the rows
        assert not mask[y0:y1].any()
    assert not mask[:288].any() and not mask[862:].any()  # top 288, bottom 290 px
    assert not mask[:, :319].any() and not mask[:, 1599:].any()  # left 319, right 321 px


def test_decode_returns_the_codes_and_refuses_other_masks() -> None:
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 256, 16, dtype=np.uint8)
    mask = sm.encode_mask(codes)
    assert np.array_equal(sm.decode_codes(mask), codes)
    mask[300, 5] = 1  # a pixel outside the zones
    with pytest.raises(ValueError, match="not a square-grid mask"):
        sm.decode_codes(mask)
    with pytest.raises(ValueError):
        sm.decode_codes(np.zeros((1152, 1920), dtype=np.int16))


def test_ising_spins_are_codes_0_and_128() -> None:
    spins = np.array([1, -1] * 8, dtype=np.int8)
    codes = sm.spins_to_codes(spins)
    assert codes.tolist() == [0, 128] * 8
    assert np.array_equal(sm.codes_to_spins(codes), spins)
    assert np.allclose(sm.zone_phasors(codes), spins)  # exp(i pi) = -1: field = spins
    with pytest.raises(ValueError):
        sm.codes_to_spins(np.full(16, 64))
    with pytest.raises(ValueError):
        sm.spins_to_codes(np.zeros(16, dtype=np.int8))


def test_zone_k_is_input_k_of_the_lab_tm() -> None:
    """encode -> decode -> phasor k multiplies column k of T, exactly as tm_protocol.field
    does for column k of the lab's phase_codes."""
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 256, 16, dtype=np.uint8)
    decoded = sm.decode_codes(sm.encode_mask(codes))
    design = tp.field(decoded[None, :])[0]
    assert np.allclose(sm.zone_phasors(decoded), design[:16])
    tm = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))  # (outputs, inputs)
    only_zone_5 = np.zeros(16, dtype=np.uint8)
    only_zone_5[5] = 128  # flip zone 5 only: the field changes by -2 * column 5 of T
    delta = tm @ sm.zone_phasors(sm.decode_codes(sm.encode_mask(only_zone_5))) - tm @ np.ones(16)
    assert np.allclose(delta, -2 * tm[:, 5])
