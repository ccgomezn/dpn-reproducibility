"""Tests for the reproducibility bundle script (E6)."""
import os

import numpy as np
import pytest

from make_repro_package import (
    KMEANS_INIT,
    build_reproducibility_md,
    collect_manifest,
    make_repro_package,
)


@pytest.fixture
def fake_results(tmp_path):
    """A minimal results/ tree: one predictions npz + one results csv."""
    results = tmp_path / 'results'
    preds = results / 'predictions'
    preds.mkdir(parents=True)
    np.savez(preds / 'kdm_heart_disease_seed42.npz',
             y_true=np.array([0, 1]), y_pred=np.array([0, 1]),
             y_prob=np.array([0.1, 0.9]))
    (results / 'kdm_results.csv').write_text('dataset,method,accuracy\nheart_disease,KDM,0.85\n')
    return results


def test_kmeans_init_documents_n_init_and_seed():
    """The bundle records the load-bearing KMeans init exactly (n_init=10, seed)."""
    assert KMEANS_INIT['n_init'] == 10
    assert KMEANS_INIT['random_state'] == 'seed'


def test_reproducibility_md_states_grid_metric_and_leakage():
    """REPRODUCIBILITY.md states the DPN grid, selection metric, KMeans init, leak-free claim."""
    md = build_reproducibility_md()
    assert isinstance(md, str)
    # Tuning grid pulled from configs.
    assert 'heart_disease' in md
    assert 'n_comp_target' in md
    assert 'DATASET_CONFIGS' in md and 'BASELINE_GRIDS' in md
    # Selection metric.
    assert 'val_sparse_categorical_accuracy' in md
    # KMeans init details.
    assert 'n_init' in md and '10' in md and 'random_state' in md
    # Leak-free confirmation.
    assert 'train' in md.lower() and 'fold' in md.lower()
    assert 'seed' in md.lower()
    # Fixed seeds retained.
    assert '42' in md and '46' in md


def test_collect_manifest_finds_code_predictions_results(fake_results):
    """Manifest lists code, predictions, and results csvs from the given dirs."""
    manifest = collect_manifest(results_dir=str(fake_results),
                                 predictions_dir=str(fake_results / 'predictions'))
    assert set(manifest.keys()) == {'code', 'predictions', 'results_csvs', 'docs'}
    assert any(p.endswith('kdm_heart_disease_seed42.npz') for p in manifest['predictions'])
    assert any(p.endswith('kdm_results.csv') for p in manifest['results_csvs'])
    # Code manifest always includes the experiment_utils package + this driver.
    assert any(p.endswith('experiment_utils/kdm_runner.py') for p in manifest['code'])
    assert any(p.endswith('make_repro_package.py') for p in manifest['code'])
    # docs manifest lists only artifacts that exist in the repo (PINEAU checklist).
    assert any(p.endswith('docs/PINEAU_CHECKLIST.md') for p in manifest['docs'])
    # REPRODUCIBILITY.md is a bundle-output artifact, not a repo-root doc, so it
    # must NOT be listed under the repo-relative docs manifest.
    assert not any(p.endswith('REPRODUCIBILITY.md') for p in manifest['docs'])


def test_make_repro_package_produces_expected_manifest(tmp_path, fake_results):
    """The package script writes REPRODUCIBILITY.md, MANIFEST.txt, and a manifest json."""
    out = tmp_path / 'repro_out'
    result = make_repro_package(out_dir=str(out),
                                results_dir=str(fake_results),
                                with_audit=False)
    assert result['out_dir'] == str(out)
    written_names = {os.path.basename(p) for p in result['written']}
    assert {'REPRODUCIBILITY.md', 'MANIFEST.txt', 'manifest.json'} <= written_names
    for p in result['written']:
        assert os.path.exists(p), f"declared-written file missing: {p}"
    # Manifest is non-empty in every category the fixture populated.
    assert result['manifest']['predictions']
    assert result['manifest']['results_csvs']
    assert result['manifest']['code']
