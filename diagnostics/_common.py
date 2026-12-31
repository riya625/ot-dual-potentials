"""Shared, read-only helpers for the three diagnostics scripts under
diagnostics/. Not itself one of the three "one script per diagnostic"
deliverables -- it only centralizes test-data loading and task-universe
definitions that are reused via import (not retyped) from analysis/ and
adaptive_results/, exactly the reuse convention already used throughout this
repo (e.g. eval_adaptive_sparse.py importing from eval_adaptive_logged.py).

No training, no inference, no writes outside diagnostics/."""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

DIAG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(DIAG_DIR)
os.chdir(REPO)
sys.path.insert(0, REPO)

import numpy as np

from adaptive_results.build_adaptive_tables import (
    BOOT_RESAMPLES,
    BOOT_SEED,
    bootstrap_ci,
    load_collapse_flags,
)
from adaptive_results.run_adaptive_full import K0_GRID, build_tasks, make_tag
from analysis.run_analysis import (
    DIMS,
    K_GRID,
    MAIN_TABLE,
    has_checkpoint,
    reduced_costs_path,
)
from run_loss_study import NormalizedPairDataset

_TEST_DATA_CACHE = {}


def get_test_data(dim):
    """(C_all, u_star_all, pi_star_all) for this dim's fixed test.npz,
    cached per worker process. Identical to the caching pattern in
    adaptive_results/run_adaptive_full.py and analysis/run_analysis.py."""
    if dim not in _TEST_DATA_CACHE:
        ds = NormalizedPairDataset(MAIN_TABLE[dim]["test_path"])
        _TEST_DATA_CACHE[dim] = (ds.C.numpy(), ds.u_star.numpy(), ds.pi_star)
    return _TEST_DATA_CACHE[dim]


def load_score(dim, label, checkpoint, score_source):
    """Same score-loading logic as adaptive_results/run_adaptive_full.py's
    run_one_task: score_source in {"r_hat", "r_ustar", "C"}."""
    if score_source == "C":
        return get_test_data(dim)[0]
    if score_source == "r_ustar":
        rc_path = reduced_costs_path(dim, MAIN_TABLE[dim]["baseline"][0], "last_epoch")
        return np.load(rc_path)["r_ustar"]
    rc_path = reduced_costs_path(dim, label, checkpoint)
    return np.load(rc_path)[score_source]


def unique_base_tasks():
    """The 43 unique (dim, method, label, checkpoint, score_source) combos
    underlying adaptive_results.run_adaptive_full.build_tasks()'s 129 tasks
    (that function repeats each combo once per k0 in K0_GRID; diagnostics 2
    and 3 don't depend on k0 at all, so we de-duplicate here rather than
    re-deriving the task universe by hand)."""
    seen = set()
    out = []
    for dim, method, label, checkpoint, score_source, _k0 in build_tasks():
        key = (dim, method, label, checkpoint, score_source)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out
