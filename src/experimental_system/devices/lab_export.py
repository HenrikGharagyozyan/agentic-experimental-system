"""The lab registry as the JSON file the lab executor reads (it runs without a YAML parser).

``uv run expsys lab-registry`` writes ``lab_executor/registry/lab.json`` from
``configs/devices/lab.yaml``; the file is committed, so every change of the executor's
limits is reviewed. A plan carries the SHA-256 of this export; the executor refuses a plan
whose hash differs from its own copy, so the two lines of defence can never silently
disagree about the limits.
"""

import hashlib
import json
from pathlib import Path

from experimental_system.devices.yaml_registry import YamlDeviceRegistry

EXPORT_FORMAT = "expsys.lab_registry"
EXPORT_FORMAT_VERSION = 1
EXPORT_PATH = Path("registry") / "lab.json"  # inside the lab executor's folder


def export_text(registry: YamlDeviceRegistry, source: str) -> str:
    """Canonical JSON text (sorted keys, LF line ends): the same registry gives the same bytes."""
    payload = {
        "format": EXPORT_FORMAT,
        "format_version": EXPORT_FORMAT_VERSION,
        "source": source,
        "registry": registry.document.model_dump(mode="json"),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def export_sha256(text: str) -> str:
    """Hash the executor compares; it hashes its file the same way (CRLF read as LF)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_export(text: str, executor_dir: Path) -> Path:
    path = executor_dir / EXPORT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path
