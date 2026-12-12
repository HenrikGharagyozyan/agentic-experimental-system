"""Load the experiment type catalog (``configs/experiment_types.yaml``).

File format::

    types:
      - type_id: ising_ground_state
        title: ...
        goal: ...
        status: implemented          # implemented | simulation_only | planned | out_of_scope
        priority: main               # main | low (default main)
        success_criteria:
          - {metric: energy_gap, op: "<=", target: 0.0}
        ...

Besides the schema rules, every metric in ``success_criteria`` must be one that the
scientific core can compute (``scientific_core.catalog.METRICS``): the catalog must never
suggest a criterion that cannot be evaluated.
"""

from pathlib import Path

import yaml
from pydantic import ValidationError

from experimental_system.schemas.experiment_types import ExperimentTypeCatalog
from experimental_system.scientific_core.catalog import METRICS


class ExperimentTypeError(ValueError):
    """Missing or invalid experiment type catalog."""


def parse_experiment_types(text: str, file: str = "") -> ExperimentTypeCatalog:
    where = file or "<experiment types>"
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ExperimentTypeError(f"{where}: invalid YAML: {exc}") from exc
    try:
        catalog = ExperimentTypeCatalog.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise ExperimentTypeError(f"{where}: {problems}") from exc
    unknown = [
        f"{t.type_id}: {c.metric}"
        for t in catalog.types
        for c in t.success_criteria
        if c.metric not in METRICS
    ]
    if unknown:
        raise ExperimentTypeError(
            f"{where}: success criteria use metrics the scientific core does not compute "
            f"({', '.join(unknown)}); known metrics: {sorted(METRICS)}"
        )
    return catalog


def load_experiment_types(path: Path) -> ExperimentTypeCatalog:
    if not path.is_file():
        raise ExperimentTypeError(f"experiment type catalog not found: {path}")
    return parse_experiment_types(path.read_text(encoding="utf-8"), str(path))
