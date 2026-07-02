"""Tests for the filled Pineau reproducibility checklist (E6, Task 102).

Verifies docs/PINEAU_CHECKLIST.md exists, covers the five standard ML
Reproducibility Checklist (Pineau et al., JMLR 2021) sections, is fully
resolved (no blank checkboxes), and states the same load-bearing facts as
the other E6 artifacts (make_repro_package.py, run_leakage_audit.py).
"""
import os
import re

# Repo root = one level up from this test file (tests/ -> bundle root, which has docs/).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CHECKLIST = os.path.join(_REPO_ROOT, 'docs', 'PINEAU_CHECKLIST.md')


def _read():
    with open(_CHECKLIST, 'r') as f:
        return f.read()


def test_checklist_exists():
    assert os.path.exists(_CHECKLIST), f"missing {_CHECKLIST}"


def test_checklist_covers_all_five_pineau_sections():
    """The Machine Learning Reproducibility Checklist (Pineau) has five headings."""
    text = _read().lower()
    for section in ['model', 'data', 'code', 'experimental result', 'computing infrastructure']:
        assert section in text, f"checklist missing section touching '{section}'"


def test_checklist_is_actually_filled_not_a_template():
    """Every checklist item is marked (checked or explicit N/A) — no blank boxes."""
    text = _read()
    # No unchecked empty boxes remain.
    assert '- [ ]' not in text, "found an unchecked (blank) checklist item"
    # There are checked items.
    assert text.count('- [x]') >= 10, "expected >=10 filled checklist items"


def test_checklist_matches_codebase_facts():
    """The checklist states the facts other E6 artifacts also state."""
    text = _read()
    # Leak-free preprocessing.
    assert re.search(r'train[- ]fold', text, re.IGNORECASE)
    # KMeans init details.
    assert 'n_init' in text and '10' in text
    assert re.search(r'random_state\s*=\s*seed', text) or 'seed' in text.lower()
    # Fixed seeds.
    assert '42' in text and '46' in text
    # Points reproducers at the bundle script and the leakage audit.
    assert 'make_repro_package.py' in text
    assert 'run_leakage_audit.py' in text
    # Backend.
    assert 'torch' in text.lower()


def test_checklist_honestly_scopes_the_discrete_reverse_query():
    """The discrete-feature reverse query must be scoped as p(x_f | x_rest),
    NOT presented as label-conditioned (honest scoping from Task 43)."""
    text = _read()
    assert 'label' in text.lower()
    assert re.search(r'not\s+label[- ]conditioned', text, re.IGNORECASE)


def test_checklist_does_not_overclaim_deferred_cv_results():
    """The 50-estimate repeated-CV protocol is code+tests, not fabricated
    finished result tables -- the checklist must say so honestly."""
    text = _read()
    assert re.search(r'10\s*[x×]\s*5', text) or '10x5' in text.lower()
    assert re.search(r'deferred', text, re.IGNORECASE)
