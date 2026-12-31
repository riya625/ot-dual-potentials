"""Step 1 sanity checks (no training) for the higher-dim MSE-vs-ranking study.

1. Vectorized 5D generator vs. the old per-point 5D generator, same seed:
   check exact reproduction, and if that fails, the weaker equivalence
   (support size, oracle k_req, cost scale).
2. At each of 32/64/128d: every pi* is a clean permutation (exactly n
   entries > 1e-8, one per row/col, each ~1/n), and ot.solve_sample
   converged. Flag and exclude failures.
3. u*-screening floor: bidirectional top-k using the EXACT u*/v* (same
   per-instance cost normalization as the rest of the pipeline), at each
   dimension. Expected k_req ~2 everywhere.

Reuses (imports, does not reimplement): data_generation.sample_gmm_cloud /
generate_dataset (for the old-generator comparison), higher_dim_data's
vectorized generator + build_and_save_dataset, ot_solve.solve_instance /
normalize_potentials, screen.compute_v_hat / compute_reduced_costs /
compute_k_req / bidirectional_ranks.

Outputs go under higher_dim_support_results/ (data under data/dim_<d>/,
this step's own report under sanity_checks/).
"""

import json
import os

import numpy as np

import data_generation as dg
import ot_solve
from higher_dim_data import build_and_save_dataset, build_gmm_params
from screen import bidirectional_ranks, compute_k_req, compute_reduced_costs, compute_v_hat

RESULTS_DIR = "higher_dim_support_results"
DATA_DIR = os.path.join(RESULTS_DIR, "data")
REPORT_DIR = os.path.join(RESULTS_DIR, "sanity_checks")
N_POINTS = 100
NUM_INSTANCES = 3000
SEED = 0
DIMS = (32, 64, 128)


def normalize_instance(X, Y, u):
    """Same per-instance cost normalization used throughout the existing
    pipeline (NormalizedPairDataset): divide C, u by the instance's mean
    cost. v is not needed here -- v_hat is always recomputed via the exact
    c-transform of u, never read from the saved v_star. Returns C_norm, u_norm."""
    X2 = (X ** 2).sum(-1)
    Y2 = (Y ** 2).sum(-1)
    C = X2[:, None] + Y2[None, :] - 2 * X @ Y.T
    mean_cost = C.mean()
    return C / mean_cost, u / mean_cost


def check_reproduction_5d():
    """Vectorized generator at 5D vs. the existing per-point generator, same
    seed. Checks exact bit-reproduction first (expected to fail -- different
    RNG consumption order -- then falls back to the weaker equivalence the
    plan allows: same support size, oracle k_req, cost scale)."""
    weights, means, covs = build_gmm_params(5)
    # sanity: at dim=5, separation_scale=1.0, this must equal the original
    # hardcoded 5D geometry exactly (no tiling distortion at the native dim).
    assert np.allclose(np.asarray(means), np.asarray(dg.MEANS)), "5D means mismatch after tiling!"

    rng_old = np.random.default_rng(SEED)
    X_old, Y_old = dg.generate_instance(N_POINTS, dg.WEIGHTS, dg.MEANS, dg.COVS, rng_old)

    from higher_dim_data import generate_instance_vectorized
    rng_new = np.random.default_rng(SEED)
    X_new, Y_new = generate_instance_vectorized(N_POINTS, weights, means, covs, rng_new)

    exact_match = bool(np.array_equal(X_old, X_new) and np.array_equal(Y_old, Y_new))

    def solve_and_floor(X, Y):
        sol = ot_solve.solve_instance(X, Y)
        u_norm, v_norm = ot_solve.normalize_potentials(sol["u"], sol["v"])
        C, u = normalize_instance(X, Y, u_norm)
        true_support = sol["pi"] > 1e-8
        support_size = int(true_support.sum())
        v_hat = compute_v_hat(u, C)
        r = compute_reduced_costs(u, v_hat, C)
        k_req = compute_k_req(r, true_support)
        raw_mean_cost = float(((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1).mean())
        return {"support_size": support_size, "k_req": k_req, "status": sol["status"],
                "raw_mean_cost": raw_mean_cost}

    old_floor = solve_and_floor(X_old, Y_old)
    new_floor = solve_and_floor(X_new, Y_new)

    result = {
        "exact_bitwise_match": exact_match,
        "old": old_floor, "new": new_floor,
        "support_size_matches": old_floor["support_size"] == new_floor["support_size"],
        "k_req_matches": old_floor["k_req"] == new_floor["k_req"],
        "cost_scale_same_order": (
            0.2 < old_floor["raw_mean_cost"] / max(new_floor["raw_mean_cost"], 1e-12) < 5
        ),
    }
    return result


def check_dimension(dim):
    out_dir = os.path.join(DATA_DIR, f"dim_{dim}")
    gen = build_and_save_dataset(dim, NUM_INSTANCES, N_POINTS, SEED, out_dir)

    n = N_POINTS
    pi_all, statuses = gen["pi_star"], gen["status"]
    X_all, Y_all, u_all = gen["X"], gen["Y"], gen["u_star"]

    non_converged = [i for i, s in enumerate(statuses) if s != "Converged"]

    permutation_ok = np.zeros(NUM_INSTANCES, dtype=bool)
    bad_reasons = []
    for idx in range(NUM_INSTANCES):
        support = pi_all[idx] > 1e-8
        row_counts = support.sum(axis=1)
        col_counts = support.sum(axis=0)
        n_edges = int(support.sum())
        is_perm = (n_edges == n) and np.all(row_counts == 1) and np.all(col_counts == 1)
        if is_perm:
            masses = pi_all[idx][support]
            is_perm = np.allclose(masses, 1.0 / n, atol=1e-4)
        permutation_ok[idx] = is_perm
        if not is_perm and len(bad_reasons) < 5:
            bad_reasons.append({"idx": idx, "n_edges": n_edges,
                                  "max_row_count": int(row_counts.max()), "max_col_count": int(col_counts.max())})

    failing = sorted(set(non_converged) | set(np.where(~permutation_ok)[0].tolist()))
    good_idx = [i for i in range(NUM_INSTANCES) if i not in failing]

    # u*-screening floor on the GOOD instances only, same cost normalization
    # as the rest of the pipeline.
    k_reqs, top1_row, top1_col = [], [], []
    for idx in good_idx:
        C, u = normalize_instance(X_all[idx], Y_all[idx], u_all[idx])
        support = pi_all[idx] > 1e-8
        v_hat = compute_v_hat(u, C)
        r = compute_reduced_costs(u, v_hat, C)
        k_reqs.append(compute_k_req(r, support))
        row_rank, col_rank, _ = bidirectional_ranks(r)
        sigma = support.argmax(axis=1)
        sigma_inv = support.argmax(axis=0)
        top1_row.append(float((row_rank[np.arange(n), sigma] == 1).mean()))
        top1_col.append(float((col_rank[sigma_inv, np.arange(n)] == 1).mean()))

    k_reqs = np.array(k_reqs)
    return {
        "dim": dim,
        "num_instances": NUM_INSTANCES,
        "n_non_converged": len(non_converged),
        "non_converged_idx_sample": non_converged[:10],
        "n_non_permutation": int((~permutation_ok).sum()),
        "non_permutation_examples": bad_reasons,
        "n_excluded_total": len(failing),
        "n_good": len(good_idx),
        "k_req_floor": {"mean": float(k_reqs.mean()), "median": float(np.median(k_reqs)),
                         "max": float(k_reqs.max()), "min": float(k_reqs.min())},
        "top1_row_accuracy_mean": float(np.mean(top1_row)),
        "top1_col_accuracy_mean": float(np.mean(top1_col)),
    }


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    report = {}

    print("=== reproduction check (5D, vectorized vs. old generator) ===", flush=True)
    report["reproduction_5d"] = check_reproduction_5d()
    print(json.dumps(report["reproduction_5d"], indent=2), flush=True)

    for dim in DIMS:
        print(f"\n=== dim={dim} ===", flush=True)
        result = check_dimension(dim)
        report[f"dim_{dim}"] = result
        print(json.dumps(result, indent=2), flush=True)

    out_path = os.path.join(REPORT_DIR, "step1_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nsaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
