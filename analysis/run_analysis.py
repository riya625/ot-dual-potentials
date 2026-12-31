"""Analysis-only, read-only on existing saved outputs -- no training, no
model re-inference. Everything here is recomputed from (a) each run's saved
reduced_costs_test{,_bestval}.npz (r_hat = reduced costs at that run's
u_hat; r_ustar = reduced costs at the exact u*) and (b) the fixed test.npz
for each dimension (re-loaded via NormalizedPairDataset, which recomputes C
deterministically from X/Y -- no model involved).

u_hat itself is never saved anywhere (only r_hat is). It is recoverable from
r_hat + C up to a single per-instance additive constant (the usual dual
gauge freedom: u_hat_i -> u_hat_i + k, v_hat_j -> v_hat_j - k leaves
r_hat = C - u_hat - v_hat unchanged). That constant is exactly what
*centered* R^2/RMSE are invariant to, so those are recomputed exactly here
(see `recover_centered_u`); genuinely *not* recoverable this way:
  - the raw (uncentered) RMSE used in each final_metrics.json: reported
    for reference only, flagged as not independently re-derived.
  - the global flattened std(u_hat) used as the collapse heuristic: it
    mixes the per-instance gauge constants together, so it also can't be
    reconstructed from reduced costs alone. Collapse is redetermined here
    using the independently recomputed centered R^2 (< 0.05) only.

Reuses, via import, unchanged: K_GRID, NormalizedPairDataset (run_loss_study);
compute_k_req, bidirectional_ranks, build_sparse_graph, compute_v_hat,
compute_reduced_costs (screen); restricted_exact_solve, CORRECTNESS_REL_TOL
(evaluate).
"""
import csv
import json
import multiprocessing as mp
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ANALYSIS_DIR)
os.chdir(REPO)
sys.path.insert(0, REPO)

import numpy as np

from evaluate import CORRECTNESS_REL_TOL, restricted_exact_solve
from run_loss_study import NormalizedPairDataset
from screen import bidirectional_ranks, build_sparse_graph, compute_k_req

K_GRID = [5, 10, 15, 20, 30]
COLLAPSE_R2_THRESH = 0.05
BOOT_RESAMPLES = 10000
BOOT_SEED = 12345

MAIN_TABLE = {
    5: {
        "test_path": "data/test.npz",
        "run_dir": "results_loss_study/sep_1.0",
        "baseline": ["baseline_seed0", "baseline_seed1", "baseline_seed2"],
        "ranking": ["A1_T0.03_seed0", "A1_T0.03_seed1", "A1_T0.03_seed2"],
        "T": 0.03,
    },
    32: {
        "test_path": "higher_dim_support_results/data/dim_32/test.npz",
        "run_dir": "higher_dim_support_results/dim_32",
        "baseline": ["baseline_seed0", "baseline_seed1", "baseline_seed2"],
        "ranking": ["A1_T0.02_seed0", "A1_T0.02_seed1", "A1_T0.02_seed2"],
        "T": 0.02,
    },
    64: {
        "test_path": "higher_dim_support_results/data/dim_64/test.npz",
        "run_dir": "higher_dim_support_results/dim_64",
        "baseline": ["baseline_seed0", "baseline_seed1", "baseline_seed2"],
        "ranking": ["A1_T0.02_seed0", "A1_T0.02_seed1", "A1_T0.02_seed2"],
        "T": 0.02,
    },
    128: {
        "test_path": "higher_dim_support_results/data/dim_128/test.npz",
        "run_dir": "higher_dim_support_results/dim_128",
        "baseline": ["baseline_seed0", "baseline_seed1", "baseline_seed2"],
        "ranking": ["A1_T0.01_seed0", "A1_T0.01_seed1", "A1_T0.01_seed2"],
        "T": 0.01,
    },
}
DIMS = (5, 32, 64, 128)
SEEDS = (0, 1, 2)


# --------------------------------------------------------------------- utils

def final_metrics_path(dim, variant_dir):
    return os.path.join(MAIN_TABLE[dim]["run_dir"], variant_dir, "final_metrics.json")


def reduced_costs_path(dim, variant_dir, checkpoint):
    name = "reduced_costs_test.npz" if checkpoint == "last_epoch" else "reduced_costs_test_bestval.npz"
    return os.path.join(MAIN_TABLE[dim]["run_dir"], variant_dir, name)


def load_final_metrics(dim, variant_dir):
    p = final_metrics_path(dim, variant_dir)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def has_checkpoint(dim, variant_dir, checkpoint):
    return os.path.exists(reduced_costs_path(dim, variant_dir, checkpoint))


def recover_centered_u(r_hat, C):
    """Exact (up to float32 rounding) recovery of u_hat, v_hat up to the
    dual gauge's single additive-per-instance constant, from r_hat + C alone
    (see module docstring). Anchors u_tilde[0] = 0; derives v_tilde from row
    0's exact relation, then u_tilde from column 0's exact relation. Returns
    (centered_u, max_residual) where max_residual is the max |reconstructed
    r_hat - actual r_hat| over ALL n^2 edges -- since the reconstruction uses
    only row 0 and column 0, this is a strong self-consistency check (it
    would NOT vanish if C were wrong/stale, or if r_hat weren't exactly
    C - u_hat - v_hat for a single consistent u_hat)."""
    n = r_hat.shape[0]
    v_tilde = C[0, :] - r_hat[0, :]              # v_tilde_j, using u_tilde_0 = 0
    u_tilde = C[:, 0] - v_tilde[0] - r_hat[:, 0]  # u_tilde_i, using column 0
    recon = C - u_tilde[:, None] - v_tilde[None, :]
    residual = float(np.max(np.abs(recon - r_hat)))
    centered_u = u_tilde - u_tilde.mean()
    return centered_u, residual


def per_edge_k_stats(r_hat, pi_star):
    row_rank, col_rank, needed = bidirectional_ranks(r_hat)
    support = pi_star > 1e-8
    n = r_hat.shape[0]
    sigma = support.argmax(axis=1)
    sigma_inv = support.argmax(axis=0)
    top1_row = float((row_rank[np.arange(n), sigma] == 1).mean())
    top1_col = float((col_rank[sigma_inv, np.arange(n)] == 1).mean())
    true_needed = needed[support]
    return top1_row, top1_col, true_needed


# ----------------------------------------------------------- worker (1 run)

def compute_run_metrics(task):
    dim, label, score_source, rc_path = task
    test_ds = NormalizedPairDataset(MAIN_TABLE[dim]["test_path"])
    C_all = test_ds.C.numpy()
    u_star_all = test_ds.u_star.numpy()
    pi_star_all = test_ds.pi_star
    n_instances, n, _ = C_all.shape

    score_all = np.load(rc_path)[score_source]

    k_req_list = []
    top1_row_list, top1_col_list = [], []
    per_edge_k_all = []
    centered_hat_all, centered_star_all = [], []  # pooled across ALL instances+points,
    # to match run_loss_study.evaluate_full's R^2 formula exactly (a single global
    # np.var(centered_star) denominator, NOT an average of per-instance R^2 -- the
    # latter blows up whenever one instance's own u* has tiny variance).
    max_residual = 0.0
    sweep = {k: {"coverage": 0.0, "correctness": 0, "infeasible": 0} for k in K_GRID}
    edge_density_at_own_k = []

    for idx in range(n_instances):
        C, pi_star, score = C_all[idx], pi_star_all[idx], score_all[idx]
        u_star = u_star_all[idx]
        true_support = pi_star > 1e-8
        n_true_edges = int(true_support.sum())
        true_cost = float(np.sum(pi_star * C))

        k_req = compute_k_req(score, true_support)
        k_req_list.append(k_req)

        top1_row, top1_col, true_needed = per_edge_k_stats(score, pi_star)
        top1_row_list.append(top1_row)
        top1_col_list.append(top1_col)
        per_edge_k_all.append(true_needed)

        if score_source == "r_hat":
            centered_u, residual = recover_centered_u(score, C)
            max_residual = max(max_residual, residual)
            centered_star = u_star - u_star.mean()
            centered_hat_all.append(centered_u)
            centered_star_all.append(centered_star)

        own_k = max(1, min(n, k_req))
        mask_own = build_sparse_graph(score, method="topk_bidirectional", k=own_k)
        edge_density_at_own_k.append(mask_own.sum() / n)

        for k in K_GRID:
            mask = build_sparse_graph(score, method="topk_bidirectional", k=k)
            sweep[k]["coverage"] += (mask & true_support).sum() / n_true_edges
            cost, success = restricted_exact_solve(C, np.ones(n) / n, np.ones(n) / n, mask)
            if not success:
                sweep[k]["infeasible"] += 1
            elif abs(cost - true_cost) / max(true_cost, 1e-12) <= CORRECTNESS_REL_TOL:
                sweep[k]["correct"] = sweep[k].get("correct", 0) + 1

    per_edge_k_all = np.concatenate(per_edge_k_all)
    sweep_out = {}
    for k in K_GRID:
        sweep_out[k] = {
            "coverage": sweep[k]["coverage"] / n_instances,
            "correctness": sweep[k].get("correct", 0) / n_instances,
            "infeasible_rate": sweep[k]["infeasible"] / n_instances,
        }

    out = {
        "dim": dim, "label": label, "score_source": score_source, "n_instances": n_instances,
        "k_req_per_instance": [int(x) for x in k_req_list],
        "k_req_mean": float(np.mean(k_req_list)), "k_req_median": float(np.median(k_req_list)),
        "k_req_p90": float(np.percentile(k_req_list, 90)),
        "top1_row_accuracy": float(np.mean(top1_row_list)), "top1_col_accuracy": float(np.mean(top1_col_list)),
        "per_edge_k_median": float(np.median(per_edge_k_all)), "per_edge_k_p90": float(np.percentile(per_edge_k_all, 90)),
        "edge_density_at_own_k_mean": float(np.mean(edge_density_at_own_k)),
        "sweep_at_k": sweep_out,
        "max_gauge_residual": max_residual,
    }
    if score_source == "r_hat":
        centered_hat_all = np.concatenate(centered_hat_all)
        centered_star_all = np.concatenate(centered_star_all)
        out["centered_rmse_mean"] = float(np.sqrt(np.mean((centered_hat_all - centered_star_all) ** 2)))
        out["centered_r2_mean"] = float(
            1.0 - np.mean((centered_hat_all - centered_star_all) ** 2) / np.var(centered_star_all)
        )
    return out


def run_worker(task):
    dim, label, checkpoint, score_source = task
    rc_path = reduced_costs_path(dim, label, checkpoint)
    key = (dim, label, checkpoint, score_source)
    try:
        result = compute_run_metrics((dim, label, score_source, rc_path))
        return key, result, None
    except Exception as e:  # pragma: no cover
        return key, None, repr(e)


# ------------------------------------------------------------- step 1 check

def check_same_test_instances():
    """Within each dim: every main-table run's saved r_ustar must match the
    r_ustar freshly recomputed from the fixed test.npz's u_star + C (r_ustar
    is model-independent -- identical regardless of which run produced it,
    IF AND ONLY IF every run was evaluated against the same test file in the
    same order)."""
    from screen import compute_reduced_costs, compute_v_hat
    report = {}
    for dim in DIMS:
        cfg = MAIN_TABLE[dim]
        test_ds = NormalizedPairDataset(cfg["test_path"])
        C_all = test_ds.C.numpy()
        u_star_all = test_ds.u_star.numpy()
        fresh_r_ustar = np.empty_like(C_all)
        for idx in range(C_all.shape[0]):
            v = compute_v_hat(u_star_all[idx], C_all[idx])
            fresh_r_ustar[idx] = compute_reduced_costs(u_star_all[idx], v, C_all[idx])

        all_labels = cfg["baseline"] + cfg["ranking"]
        max_diffs = {}
        for label in all_labels:
            p = reduced_costs_path(dim, label, "last_epoch")
            if not os.path.exists(p):
                continue
            saved_r_ustar = np.load(p)["r_ustar"]
            max_diffs[label] = float(np.max(np.abs(saved_r_ustar.astype(np.float64) - fresh_r_ustar.astype(np.float64))))
        report[dim] = {"n_test": C_all.shape[0], "max_diff_per_run": max_diffs,
                        "worst": max(max_diffs.values()) if max_diffs else None}
    return report


# ------------------------------------------------------------- orchestration

def build_tasks():
    tasks = []
    for dim in DIMS:
        cfg = MAIN_TABLE[dim]
        all_labels = [("baseline", l) for l in cfg["baseline"]] + [("ranking", l) for l in cfg["ranking"]]
        for method, label in all_labels:
            for checkpoint in ("last_epoch", "best_val"):
                if has_checkpoint(dim, label, checkpoint):
                    tasks.append((dim, label, checkpoint, "r_hat"))
        # u*-floor, once per dim (r_ustar is identical across runs/checkpoints of that dim)
        floor_label = cfg["baseline"][0]
        tasks.append((dim, floor_label, "last_epoch", "r_ustar"))
    return tasks


def main():
    print("Step 1: same-test-instances check...", flush=True)
    same_test_report = check_same_test_instances()
    for dim, r in same_test_report.items():
        print(f"  dim={dim} n_test={r['n_test']} worst max|diff|={r['worst']}", flush=True)
        if r["worst"] is not None and r["worst"] > 1e-3:
            print(f"  !! dim={dim}: test-instance mismatch detected, worst diff={r['worst']}", flush=True)

    tasks = build_tasks()
    print(f"Step 2-5: recomputing metrics for {len(tasks)} (dim, label, checkpoint, source) combos...", flush=True)
    n_workers = min(8, mp.cpu_count())
    with mp.Pool(n_workers) as pool:
        results = pool.map(run_worker, tasks)

    raw = {}
    errors = []
    for key, result, err in results:
        if err is not None:
            errors.append((key, err))
            print(f"  ERROR {key}: {err}", flush=True)
            continue
        raw[key] = result
        print(f"  done {key}", flush=True)

    raw_serializable = {"|".join(map(str, k)): v for k, v in raw.items()}
    with open(os.path.join(ANALYSIS_DIR, "raw_metrics.json"), "w") as f:
        json.dump({"same_test_report": same_test_report, "errors": errors, "raw": raw_serializable}, f, indent=2)
    print(f"saved {os.path.join(ANALYSIS_DIR, 'raw_metrics.json')}", flush=True)
    return same_test_report, raw, errors


if __name__ == "__main__":
    main()
