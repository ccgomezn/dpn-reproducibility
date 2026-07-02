"""Smoke test: the tests package can import the experiment_utils package
the same way the driver scripts do, and pytest is available."""


def test_experiment_utils_importable():
    # If conftest.py has put examples/ on sys.path, this relative-import
    # package resolves exactly as it does for the run_*.py drivers.
    from experiment_utils.data_loaders import load_dataset, split_data
    from experiment_utils.metrics import compute_all_metrics
    assert callable(load_dataset)
    assert callable(split_data)
    assert callable(compute_all_metrics)


def test_kdm_package_importable():
    from kdm.models import KDMGraphModel
    assert KDMGraphModel is not None
