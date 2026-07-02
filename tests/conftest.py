"""Pytest configuration for the DPN reproducibility test-suite.

Puts the repository root (for ``import kdm`` and ``from experiment_utils.X import ...``)
and the ``scripts/`` directory (for ``from run_X import ...`` and other driver-module
imports) on sys.path, mirroring the sys.path.insert(...) that every scripts/run_*.py
driver performs at import time. Keras is pinned to the torch backend before any
experiment_utils import, matching KERAS_BACKEND="torch" set at the top of the drivers.
"""

import os
import sys

os.environ.setdefault("KERAS_BACKEND", "torch")

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)              # bundle root (has kdm/ + experiment_utils/)
_SCRIPTS_DIR = os.path.join(_REPO_ROOT, "scripts")    # experiment drivers (run_*.py, make_repro_package.py, ...)

for _p in (_REPO_ROOT, _SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
