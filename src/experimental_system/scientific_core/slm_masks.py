"""The lab's square-grid SLM mask: 16 control zones on the 1152 x 1920 raster.

Source: docs/lab/platform_integration.md §3 (local, not in git), the audit of the lab's
square TM renderer; the geometry was checked there against the saved 14 Dec 2026 SLM
raster (542,720 active pixels, zero mismatches). Codes 0-255 are the phase 0-2 pi
(docs/lab/LAB_ANSWERS.md §8), as in ``tm_protocol`` (phase = 2 pi c / 256).

Coordinates: zero-based raster pixels, origin at the upper left, x to the right, y down.
A zone includes its start pixel and excludes its end. Zone k is input k of the lab's TM
(column k of T, column k of the lab's phase_codes.npy): k = 0 is the bottom-left zone,
then left to right within a row, rows from the bottom up:

    top row       12 13 14 15
                   8  9 10 11
                   4  5  6  7
    bottom row     0  1  2  3

Inside a zone the lab's renderer alternates the base code c and (c + 128) mod 256 in
one-pixel vertical stripes: +128 on odd absolute x. Everything outside the zones is code 0
(flat phase). The stripes are reproduced here exactly; their optical role is not modelled
anywhere in our code: a zone is one complex input exp(2 pi i c / 256), as in the lab's TM
model.

Ising encoding: spin +1 -> code 0 (phase 0), spin -1 -> code 128 (phase pi).
"""

import numpy as np
import numpy.typing as npt

from experimental_system.scientific_core.types import SpinArray

# --- geometry, [platform_integration] §3 -----------------------------------------------------
HEIGHT_PX = 1152  # SLM raster rows (y)
WIDTH_PX = 1920  # SLM raster columns (x)
GRID_SIDE = 4  # 4 x 4 zones
N_ZONES = GRID_SIDE * GRID_SIDE
ORIGIN_X_PX = 319  # left edge of the grid (rounded leading margin)
ORIGIN_Y_PX = 288  # top edge of the grid
ZONE_WIDTH_PX = 320  # no gaps between columns
ZONE_HEIGHT_PX = 106
ROW_GAP_PX = 50  # phase-0 band between rows
CARRIER_STEP = 128  # added (mod 256) on odd absolute x inside a zone
PHASE_LEVELS = 256  # codes 0..255 = phase 0..2 pi ([answers] §8)

# Ising: spin -> code ([answers] §8: 128 = pi)
SPIN_UP_CODE = 0
SPIN_DOWN_CODE = 128

Mask = npt.NDArray[np.uint8]
Codes = npt.NDArray[np.uint8]


def zone_bounds(zone: int) -> tuple[int, int, int, int]:
    """(x0, x1, y0, y1) of one zone on the raster, x1 and y1 excluded."""
    if not 0 <= zone < N_ZONES:
        raise ValueError(f"zone must be in 0..{N_ZONES - 1}, got {zone}")
    row_from_bottom, column = divmod(zone, GRID_SIDE)
    row_from_top = GRID_SIDE - 1 - row_from_bottom
    x0 = ORIGIN_X_PX + column * ZONE_WIDTH_PX
    y0 = ORIGIN_Y_PX + row_from_top * (ZONE_HEIGHT_PX + ROW_GAP_PX)
    return x0, x0 + ZONE_WIDTH_PX, y0, y0 + ZONE_HEIGHT_PX


def _check_codes(codes: npt.ArrayLike) -> Codes:
    c = np.asarray(codes)
    if c.shape != (N_ZONES,):
        raise ValueError(f"expected {N_ZONES} zone codes, got shape {c.shape}")
    if not np.issubdtype(c.dtype, np.integer) or c.min() < 0 or c.max() >= PHASE_LEVELS:
        raise ValueError("zone codes must be integers in 0..255")
    return c.astype(np.uint8)


def encode_mask(codes: npt.ArrayLike) -> Mask:
    """The full uint8 raster (1152, 1920) for 16 zone codes (zone order, see the module)."""
    c = _check_codes(codes)
    mask = np.zeros((HEIGHT_PX, WIDTH_PX), dtype=np.uint8)
    for zone in range(N_ZONES):
        x0, x1, y0, y1 = zone_bounds(zone)
        base = int(c[zone])
        stripes = np.full(x1 - x0, base, dtype=np.uint8)
        odd = (np.arange(x0, x1) % 2) == 1
        stripes[odd] = (base + CARRIER_STEP) % PHASE_LEVELS
        mask[y0:y1, x0:x1] = stripes[None, :]
    return mask


def decode_codes(mask: Mask) -> Codes:
    """Base code of every zone, read like the audit did: the first column without the
    +128 step (even absolute x). Raises if any zone is not one clean striped rectangle."""
    if mask.shape != (HEIGHT_PX, WIDTH_PX) or mask.dtype != np.uint8:
        raise ValueError(f"expected a uint8 mask {(HEIGHT_PX, WIDTH_PX)}, got {mask.shape}")
    codes = np.zeros(N_ZONES, dtype=np.uint8)
    for zone in range(N_ZONES):
        x0, x1, y0, y1 = zone_bounds(zone)
        first_even = x0 + (x0 % 2)
        codes[zone] = mask[y0, first_even]
    if not np.array_equal(encode_mask(codes), mask):
        raise ValueError("mask is not a square-grid mask of 16 striped zones on code 0")
    return codes


def spins_to_codes(spins: SpinArray) -> Codes:
    """Spin +1 -> code 0 (phase 0), spin -1 -> code 128 (phase pi), in zone order."""
    s = np.asarray(spins)
    if s.shape != (N_ZONES,) or not np.isin(s, (-1, 1)).all():
        raise ValueError(f"expected {N_ZONES} spins of +-1, got {s!r}")
    return np.where(s > 0, SPIN_UP_CODE, SPIN_DOWN_CODE).astype(np.uint8)


def codes_to_spins(codes: npt.ArrayLike) -> SpinArray:
    """Inverse of ``spins_to_codes``; any other code is an error."""
    c = _check_codes(codes)
    if not np.isin(c, (SPIN_UP_CODE, SPIN_DOWN_CODE)).all():
        raise ValueError(f"Ising zone codes must be {SPIN_UP_CODE} or {SPIN_DOWN_CODE}")
    return np.where(c == SPIN_UP_CODE, 1, -1).astype(np.int8)


def zone_phasors(codes: npt.ArrayLike) -> npt.NDArray[np.complex128]:
    """Input field of the 16 zones: exp(2 pi i c / 256), element k = input k of T."""
    c = _check_codes(codes).astype(np.float64)
    return np.exp(2j * np.pi * c / PHASE_LEVELS)
