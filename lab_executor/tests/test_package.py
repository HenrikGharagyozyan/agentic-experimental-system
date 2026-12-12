"""The executor runs on the lab's interpreter: CPython 3.9 with numpy 1.26."""

import importlib
import pkgutil
import sys

import numpy as np

import lab_executor


def test_runs_on_the_lab_python() -> None:
    assert sys.version_info[:2] == (3, 9)
    assert np.__version__.startswith("1.26.")


def test_every_module_imports_on_python_39() -> None:
    """3.10+ syntax (match, X | Y at runtime) fails here at import time."""
    names = [m.name for m in pkgutil.walk_packages(lab_executor.__path__, "lab_executor.")]
    for name in names:
        importlib.import_module(name)
    assert lab_executor.FORMAT_VERSION == 1
