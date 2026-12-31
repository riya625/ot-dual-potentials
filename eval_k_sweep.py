"""Step 4: extended k-sweep screening eval for the higher-dim study.

The plan's Step 4 didn't pin down a filename (only eval_n_metrics.py and
eval_adaptive.py were pre-named for Steps 5/6), so this one is named here --
flagged to the user as a naming choice, not a deviation from the plan.

Reads ONLY from already-saved data: each variant's reduced_costs_test.npz
(this model's r_hat, and u*'s r_ustar, written by higher_dim_train.py's Step
3 run) plus the dimension's test.npz (ground truth pi_star, and C recomputed
from X/Y with the same per-instance normalization NormalizedPairDataset uses
everywhere else). No model re-inference, no retraining.

Extends run_loss_study.screening_sweep with two things the plan's Step 4
explicitly asks for that weren't in the original sweep:
  - correctness_given_feasible: correct / feasible (not correct / all),
    for comparability with Scott's numbers.
  - true_edges_retained_feasible_incorrect: among instances that are
    feasible-but-incorrect at a given k, the mean fraction of true support
    edges still present in the kept candidate graph (new).

Reuses, via import, unchanged: K_GRID, NormalizedPairDataset (run_loss_study);
build_sparse_graph, compute_k_req (screen); restricted_exact_solve,
CORRECTNESS_REL_TOL (evaluate).
"""

import json
import os

import numpy as np

from evaluate import CORRECTNESS_REL_TOL, restricted_exact_solve
from run_loss_study import K_GRID, NormalizedPairDataset
from screen import build_sparse_graph, compute_k_req

RESULTS_DIR = "higher_dim_support_results"
DATA_DIR = os.path.join(RESULTS_DIR, "data")


def k_sweep_from_saved(dim, variant_label, source="r_hat", k_grid=K_GRID, checkpoint="last_epoch"):
    """source: 'r_hat' (this variant's trained model) or 'r_ustar' (the
    exact u*-based floor, saved in the same file -- identical across
    variants of the same dim, kept per-variant just for self-containedness).
    checkpoint: 'last_epoch' (default, unchanged) reads reduced_costs_test.npz;
    'best_val' reads reduced_costs_test_bestval.npz (only present for runs
    trained with --select_best_val)."""
    test_path = os.path.join(DATA_DIR, f"dim_{dim}", "test.npz")
    rc_name = "reduced_costs_test.npz" if checkpoint == "last_epoch" else "reduced_costs_test_bestval.npz"
    rc_path = os.path.join(RESULTS_DIR, f"dim_{dim}", variant_label, rc_name)
    test_ds = NormalizedPairDataset(test_path)
    C_all = test_ds.C.numpy()
    pi_star_all = test_ds.pi_star
    score_all = np.load(rc_path)[source]

    n_instances, n_points, _ = C_all.shape
    a = b = np.ones(n_points) / n_points

    coverage_sum = {k: 0.0 for k in k_grid}
    n_correct = {k: 0 for k in k_grid}
    n_infeasible = {k: 0 for k in k_grid}
    density_sum = {k: 0.0 for k in k_grid}
    retained_sum = {k: 0.0 for k in k_grid}
    n_feasible_incorrect = {k: 0 for k in k_grid}
    k_req_list = []

    for idx in range(n_instances):
        C, pi_star, score = C_all[idx], pi_star_all[idx], score_all[idx]
        true_support = pi_star > 1e-8
        n_true_edges = int(true_support.sum())
        true_cost = float(np.sum(pi_star * C))
        k_req_list.append(compute_k_req(score, true_support))

        for k in k_grid:
            mask = build_sparse_graph(score, method="topk_bidirectional", k=k)
            coverage_sum[k] += (mask & true_support).sum() / n_true_edges
            density_sum[k] += mask.mean()
            cost, success = restricted_exact_solve(C, a, b, mask)
            if not success:
                n_infeasible[k] += 1
                continue
            is_correct = abs(cost - true_cost) / max(true_cost, 1e-12) <= CORRECTNESS_REL_TOL
            if is_correct:
                n_correct[k] += 1
            else:
                n_feasible_incorrect[k] += 1
                retained_sum[k] += (mask & true_support).sum() / n_true_edges

    sweep = {}
    for k in k_grid:
        feasible_count = n_instances - n_infeasible[k]
        sweep[k] = {
            "coverage": coverage_sum[k] / n_instances,
            "correctness": n_correct[k] / n_instances,
            "correctness_given_feasible": (n_correct[k] / feasible_count) if feasible_count > 0 else None,
            "infeasible_rate": n_infeasible[k] / n_instances,
            "density": density_sum[k] / n_instances,
            "n_feasible_incorrect": n_feasible_incorrect[k],
            "true_edges_retained_feasible_incorrect": (
                retained_sum[k] / n_feasible_incorrect[k] if n_feasible_incorrect[k] > 0 else None
            ),
        }
    k_req = np.array(k_req_list)
    k_req_stats = {"mean": float(k_req.mean()), "median": float(np.median(k_req)), "max": float(k_req.max())}
    return sweep, k_req_stats


def run_step4(variants, k_grid=K_GRID):
    """variants: list of (dim, variant_label, display_name). Computes the
    model-based sweep for each, plus the u*-floor sweep once per dim (from
    whichever variant's reduced_costs_test.npz, since r_ustar doesn't depend
    on the trained model)."""
    report = {}
    floor_done = set()
    for dim, variant_label, display_name in variants:
        sweep, k_req_stats = k_sweep_from_saved(dim, variant_label, source="r_hat", k_grid=k_grid)
        report[f"dim{dim}_{display_name}"] = {
            "dim": dim, "variant_label": variant_label, "k_req_stats": k_req_stats,
            "sweep_at_k": sweep,
        }
        if dim not in floor_done:
            floor_sweep, floor_k_req = k_sweep_from_saved(dim, variant_label, source="r_ustar", k_grid=k_grid)
            report[f"dim{dim}_ustar_floor"] = {
                "dim": dim, "k_req_stats": floor_k_req, "sweep_at_k": floor_sweep,
            }
            floor_done.add(dim)

    out_path = os.path.join(RESULTS_DIR, "step4_k_sweep.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"saved {out_path}", flush=True)
    return report


if __name__ == "__main__":
    import sys

    variants = [
        (32, "baseline_seed0", "baseline"), (32, "A1_T0.02_seed0", "ranking"),
        (64, "baseline_seed0", "baseline"), (64, "A1_T0.02_seed0", "ranking"),
        (128, "A1_T0.03_seed0", "ranking"),
    ]
    # seed0's dim=128 baseline collapsed during training (never escaped the
    # predict-the-mean plateau -- see higher_dim_support_results/logs/
    # dim128_baseline_seed0.log); seeds 1/2 were retrained and both train
    # normally (test r2=0.835/0.940), so those stand in for 128d MSE here.
    if "--with-128-baseline" in sys.argv:
        variants += [
            (128, "baseline_seed1", "baseline_seed1"),
            (128, "baseline_seed2", "baseline_seed2"),
        ]
    run_step4(variants)
