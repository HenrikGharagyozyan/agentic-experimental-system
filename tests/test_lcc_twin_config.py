"""The committed LCC twin parameters: valid, and (with data/lab) faithful to the lab's data.

The lab-data part skips without data/lab (other developers, CI). It checks the committed
numbers against the lab's tables without refitting (the full fit takes ~30 s:
``uv run python scripts/calibrate_lcc_twin.py --check``).
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import yaml

from experimental_system.scientific_core import lcc_calibration as cal
from experimental_system.scientific_core import lcc_twin as lt

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "worlds" / "lcc_twin.yaml"
LAB = REPO / "data" / "lab" / "data"
needs_lab = pytest.mark.skipif(not LAB.is_dir(), reason="data/lab not present (local only)")


def _params() -> lt.LccTwinParams:
    return lt.LccTwinParams.model_validate(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "calibrate_lcc_twin", REPO / "scripts" / "calibrate_lcc_twin.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_config_is_valid_and_cites_its_source() -> None:
    p = _params()
    assert "data/lab" in p.source
    assert p.reference_grid_side == 4
    assert p.up_vpp[0] <= 0.1 and p.up_vpp[-1] >= 12.0  # covers the generator range
    assert p.down_vpp[0] <= 0.1 and p.down_vpp[-1] >= 12.0
    # the lab's main observations, as shape checks
    assert lt.equilibrium(p, 0.5, "up")[1] < 0.1  # nearly fully mixed at low voltage
    assert lt.equilibrium(p, 3.0, "up")[1] > 0.3
    assert lt.equilibrium(p, 1.0, "down")[1] > lt.equilibrium(p, 1.0, "up")[1]  # hysteresis
    assert lt.equilibrium(p, None, "off") != pytest.approx(lt.equilibrium(p, 0.1, "up"))


@needs_lab
def test_locality_curves_match_the_lab_tables() -> None:
    script = _script()
    p = _params()
    branches: tuple[tuple[lt.Branch, tuple[list[float], ...]], ...] = (
        ("up", script.read_ascending(LAB)),
        ("down", script.read_descending(LAB)[:3]),
    )
    for branch, (vpp, mean, sd) in branches:
        twin = np.array([lt.equilibrium(p, v, branch)[1] for v in vpp])
        z = np.abs(twin - np.array(mean)) / np.maximum(np.array(sd), 0.01)
        assert z.max() < 0.5, branch  # every voltage within half a run-to-run sd


@needs_lab
def test_kinetics_match_the_stability_run() -> None:
    script = _script()
    p = _params()
    stages, cross = script.read_stability(LAB)
    values = {name: np.array([float(getattr(p, name))]) for name in cal.KINETIC_NAMES[:-1]}
    values["drift_ratio"] = np.array([(p.drift_rate / p.correlation_length) ** 2])
    # the simulation's forward model: u and the envelope (D) both decorrelate the speckle
    per_stage, cross_r = cal.predict(stages, cross, values, cal.LocalityCurves.from_params(p))
    errors = np.concatenate(
        [pred[0] - s.r_to_first for pred, s in zip(per_stage, stages, strict=True)]
    )
    assert np.sqrt(np.mean(errors**2)) < 0.05  # r is matched to a few hundredths
    for c, twin in zip(cross, cross_r[0], strict=True):
        assert twin == pytest.approx(c.r, abs=0.06)  # 1.5 Vpp from below vs from above
