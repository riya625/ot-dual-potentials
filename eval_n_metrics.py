"""Step 5: per-edge structural metrics, reading only from saved reduced-cost
matrices (no model re-inference, no training).

For each variant (and the u*-floor, model-independent): top-1 row/col
accuracy; per-edge required-k = min(row_rank, col_rank) (median/p90/max);
instance k_req = max over edges (should match Step 4's k_req_stats);
overhead |E|/n at each k in K_GRID (size of the bidirectional-topk graph
relative to n, i.e. density * n).

Reuses, via import, unchanged: K_GRID, NormalizedPairDataset (run_loss_study);
bidirectional_ranks, compute_k_req (screen).
"""

import json
import os

import numpy as np

from run_loss_study import K_GRID, NormalizedPairDataset
from screen import bidirectional_ranks, compute_k_req

RESULTS_DIR = "higher_dim_support_results"
DATA_DIR = os.path.join(RESULTS_DIR, "data")


def n_metrics_from_saved(dim, variant_label, source="r_hat", k_grid=K_GRID, checkpoint="last_epoch"):
    """checkpoint: 'last_epoch' (default, unchanged) or 'best_val' -- see
    eval_k_sweep.k_sweep_from_saved's docstring."""
    test_path = os.path.join(DATA_DIR, f"dim_{dim}", "test.npz")
    rc_name = "reduced_costs_test.npz" if checkpoint == "last_epoch" else "reduced_costs_test_bestval.npz"
    rc_path = os.path.join(RESULTS_DIR, f"dim_{dim}", variant_label, rc_name)
    test_ds = NormalizedPairDataset(test_path)
    pi_star_all = test_ds.pi_star
    score_all = np.load(rc_path)[source]

    n_instances, n, _ = score_all.shape
    top1_row, top1_col = [], []
    per_edge_k, inst_k_req = [], []

    for idx in range(n_instances):
        support = pi_star_all[idx] > 1e-8
        score = score_all[idx]
        row_rank, col_rank, needed = bidirectional_ranks(score)
        sigma = support.argmax(axis=1)
        sigma_inv = support.argmax(axis=0)
        top1_row.append(float((row_rank[np.arange(n), sigma] == 1).mean()))
        top1_col.append(float((col_rank[sigma_inv, np.arange(n)] == 1).mean()))
        true_needed = needed[support]
        per_edge_k.append(true_needed)
        inst_k_req.append(int(true_needed.max()) if true_needed.size else 0)

    per_edge_k = np.concatenate(per_edge_k)
    inst_k_req = np.array(inst_k_req)
    # |E|/n at k = (bidirectional topk edge count) / n, computed exactly (not
    # a 2k/n approximation) by averaging actual mask sizes over instances.
    from screen import build_sparse_graph
    overhead = {}
    for k in k_grid:
        sizes = []
        for idx in range(n_instances):
            mask = build_sparse_graph(score_all[idx], method="topk_bidirectional", k=k)
            sizes.append(mask.sum())
        overhead[k] = float(np.mean(sizes)) / n

    return {
        "top1_row_accuracy": float(np.mean(top1_row)),
        "top1_col_accuracy": float(np.mean(top1_col)),
        "per_edge_k_median": float(np.median(per_edge_k)),
        "per_edge_k_p90": float(np.percentile(per_edge_k, 90)),
        "per_edge_k_max": int(per_edge_k.max()),
        "instance_k_req_mean": float(inst_k_req.mean()),
        "instance_k_req_median": float(np.median(inst_k_req)),
        "instance_k_req_max": int(inst_k_req.max()),
        "overhead_E_over_n": overhead,
    }


def run_step5(variants, k_grid=K_GRID):
    report = {}
    floor_done = set()
    for dim, variant_label, display_name in variants:
        report[f"dim{dim}_{display_name}"] = n_metrics_from_saved(dim, variant_label, source="r_hat", k_grid=k_grid)
        if dim not in floor_done:
            report[f"dim{dim}_ustar_floor"] = n_metrics_from_saved(dim, variant_label, source="r_ustar", k_grid=k_grid)
            floor_done.add(dim)
    out_path = os.path.join(RESULTS_DIR, "step5_n_metrics.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"saved {out_path}", flush=True)
    return report


if __name__ == "__main__":
    variants = [
        (32, "baseline_seed0", "baseline"), (32, "A1_T0.02_seed0", "ranking"),
        (64, "baseline_seed0", "baseline"), (64, "A1_T0.02_seed0", "ranking"),
        (128, "A1_T0.03_seed0", "ranking"),
        (128, "baseline_seed1", "baseline_seed1"), (128, "baseline_seed2", "baseline_seed2"),
    ]
    run_step5(variants)
