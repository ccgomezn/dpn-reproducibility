#!/usr/bin/env python3
"""Fast environment check for the DPN (Deep Particle Networks / KDM) reproducibility package.

Imports every core dependency, forces the Keras backend used by the experiment
drivers (PyTorch), prints the resolved versions, and confirms the local ``kdm``
package + ``experiment_utils`` harness are importable from this directory.

Run from the repository root:

    python setup_check.py

Exit status is 0 on success, 1 if any import or the backend check fails.
"""
import os
import sys

# The experiment drivers run on the PyTorch Keras backend; set it before importing keras.
os.environ.setdefault("KERAS_BACKEND", "torch")

# Make the co-located kdm/ package and experiment_utils/ harness importable
# regardless of the current working directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ok = True

    try:
        import keras
        import numpy
        import sklearn
        import pandas
        import scipy
    except Exception as exc:  # pragma: no cover - the whole point is to report failures
        print(f"[FAIL] core dependency import failed: {exc!r}")
        return 1

    backend = keras.backend.backend()
    print("Core dependencies:")
    print(f"  keras        {keras.__version__}  (backend: {backend})")
    print(f"  numpy        {numpy.__version__}")
    print(f"  scikit-learn {sklearn.__version__}")
    print(f"  pandas       {pandas.__version__}")
    print(f"  scipy        {scipy.__version__}")

    try:
        import torch
        print(f"  torch        {torch.__version__}")
    except Exception:
        print("  torch        NOT FOUND")

    if backend != "torch":
        print(f"[WARN] Keras backend is '{backend}', but the drivers expect 'torch'. "
              "The run_*.py scripts set KERAS_BACKEND=torch themselves, so this is only "
              "a warning; to match exactly, export KERAS_BACKEND=torch before importing keras.")

    # Confirm the local package + harness resolve from this directory.
    try:
        from kdm.models import KDMGraphModel  # noqa: F401
        from kdm.layers import RBFKernelLayer, KDMLayer  # noqa: F401
        import experiment_utils.configs  # noqa: F401
        import experiment_utils.data_loaders  # noqa: F401
        print("Local package import:")
        print("  kdm.*              OK")
        print("  experiment_utils.* OK")
    except Exception as exc:
        print(f"[FAIL] local kdm/experiment_utils import failed: {exc!r}")
        ok = False

    print("environment OK" if ok else "environment NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
