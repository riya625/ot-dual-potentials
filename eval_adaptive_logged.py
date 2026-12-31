"""Step 6 (logged instrumentation copy): same adaptive / column-generation
algorithm as eval_adaptive.adaptive_solve -- same M, NEG_REDUCED_COST_TOL,
ROUND_CAP, doubling-for-perfect-matching rule, and most-negative-per-row-
and-per-column addition rule (generalized to the k_step most-negative
excluded edges per row/column when k_step > 1; k_step=1, the default,
reproduces the original rule exactly, including its argmin tie-breaking --
verified below). eval_adaptive.py is not imported from or modified; this is
a standalone copy so the two can be diffed directly and so the original
stays untouched.

Adds, as pure logging (no effect on which edges get added or when the loop
terminates):
  - per solve (one entry per ot.emd call, in `rounds`): n_components of the
    candidate graph used for that solve (bipartite graph on 2n nodes,
    scipy.sparse.csgraph.connected_components), max|u|, max|v|, ot.emd's
    log['result_code']/log['warning'], min reduced cost over excluded edges
    (once available), whether this is an "M-scale round" (min reduced cost
    < -0.1*M), edges added this round, and "wasted_round" (this solve's plan
    support is identical to the previous solve's).
  - per instance: starting_n_components / starting_disconnected (of the
    graph used for the FIRST solve, i.e. after doubling-for-matching but
    before any column generation), n_m_scale_rounds, edges added in those
    rounds, n_wasted_rounds, any_solve_not_optimal (any log['warning'] is
    not None across all solves for this instance).

No training, no inference: scores are read from already-saved
reduced_costs_test{,_bestval}.npz by the caller.
"""
import numpy as np
import ot
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching

from screen import build_sparse_graph

NEG_REDUCED_COST_TOL = -1e-9
ROUND_CAP = 50
M_SCALE_FRACTION = 0.1


def _has_perfect_matching(mask):
    n = mask.shape[0]
    match = maximum_bipartite_matching(csr_matrix(mask), perm_type="column")
    return bool((match >= 0).all())


def _n_components_bipartite(mask):
    """Connected components of the bipartite graph on 2n nodes (n source
    nodes 0..n-1, n target nodes n..2n-1) induced by boolean `mask`."""
    n = mask.shape[0]
    rows, cols = np.nonzero(mask)
    data = np.ones(len(rows), dtype=np.int8)
    adj = csr_matrix((data, (rows, cols + n)), shape=(2 * n, 2 * n))
    adj = adj + adj.T
    n_components, _ = connected_components(adj, directed=False)
    return int(n_components)


def _most_negative_per_row(r_excluded, k_step, tol):
    """Mark, per row, the k_step most-negative entries of r_excluded that
    are < tol. k_step=1 uses argmin directly (matches
    eval_adaptive.adaptive_solve's original rule and its tie-breaking
    exactly); k_step>1 generalizes via argpartition."""
    n, m = r_excluded.shape
    out = np.zeros_like(r_excluded, dtype=bool)
    if k_step == 1:
        argmin = r_excluded.argmin(axis=1)
        vals = r_excluded[np.arange(n), argmin]
        keep = vals < tol
        out[np.arange(n)[keep], argmin[keep]] = True
        return out
    kk = min(k_step, m)
    part = np.argpartition(r_excluded, kk - 1, axis=1)[:, :kk]
    vals = np.take_along_axis(r_excluded, part, axis=1)
    keep = vals < tol
    rows = np.repeat(np.arange(n), kk)
    out[rows[keep.ravel()], part.ravel()[keep.ravel()]] = True
    return out


def adaptive_solve_logged(C, score, k0, k_step=1, round_cap=ROUND_CAP):
    """Same return keys as eval_adaptive.adaptive_solve (n_lp_solves,
    doubling_steps, column_rounds, final_k, final_edges, final_edges_over_n,
    edges_added_total, most_negative_r_seen, capped, plan) plus the logging
    fields described in the module docstring."""
    n = C.shape[0]
    a = b = np.ones(n) / n
    M = float(C.max()) * 1000.0 + 1000.0

    k = k0
    n_doublings = 0
    mask = build_sparse_graph(score, method="topk_bidirectional", k=k)
    while not _has_perfect_matching(mask):
        k = min(k * 2, n)
        n_doublings += 1
        if k >= n:
            mask = np.ones_like(C, dtype=bool)
            break
        mask = build_sparse_graph(score, method="topk_bidirectional", k=k)

    starting_n_components = _n_components_bipartite(mask)
    starting_disconnected = starting_n_components > 1

    n_lp_solves = 0
    column_rounds = 0
    edges_added = 0
    most_negative_r_seen = 0.0
    capped = False
    plan = None
    prev_plan_support = None
    rounds_log = []
    n_m_scale_rounds = 0
    edges_added_in_m_scale_rounds = 0
    n_wasted_rounds = 0
    any_solve_not_optimal = False

    while True:
        C_masked = np.where(mask, C, M)
        plan, log = ot.emd(a, b, C_masked, log=True)
        n_lp_solves += 1

        warning = log.get("warning")
        result_code = log.get("result_code")
        if warning is not None:
            any_solve_not_optimal = True
        u_log, v_log = log["u"], log["v"]
        max_abs_u = float(np.max(np.abs(u_log)))
        max_abs_v = float(np.max(np.abs(v_log)))

        plan_support = plan > 1e-9
        wasted = prev_plan_support is not None and bool(np.array_equal(plan_support, prev_plan_support))
        if wasted:
            n_wasted_rounds += 1
        prev_plan_support = plan_support

        round_entry = {
            "lp_solve_idx": n_lp_solves,
            "n_components": _n_components_bipartite(mask),
            "result_code": result_code,
            "warning": warning,
            "max_abs_u": max_abs_u,
            "max_abs_v": max_abs_v,
            "wasted_round": wasted,
        }

        used_excluded = (plan > 1e-9) & (~mask)
        if used_excluded.any():
            # Belt-and-suspenders per eval_adaptive.py: shouldn't happen once
            # the kept graph supports a perfect matching, since M dominates.
            round_entry["branch"] = "belt_and_suspenders_doubling"
            round_entry["min_r_excluded"] = None
            round_entry["is_m_scale_round"] = False
            round_entry["edges_added_this_round"] = 0
            rounds_log.append(round_entry)
            k = min(k * 2, n)
            n_doublings += 1
            mask = build_sparse_graph(score, method="topk_bidirectional", k=k) if k < n else np.ones_like(C, dtype=bool)
            continue

        u, v = u_log, v_log
        r_true = C - u[:, None] - v[None, :]
        r_excluded = np.where(mask, np.inf, r_true)
        min_r = float(r_excluded.min())
        most_negative_r_seen = min(most_negative_r_seen, min_r)
        is_m_scale = min_r < -M_SCALE_FRACTION * M
        round_entry["min_r_excluded"] = min_r
        round_entry["is_m_scale_round"] = is_m_scale

        if min_r >= NEG_REDUCED_COST_TOL:
            round_entry["branch"] = "certified_optimal"
            round_entry["edges_added_this_round"] = 0
            rounds_log.append(round_entry)
            break  # no excluded edge could improve the solution -- certified optimal

        if column_rounds >= round_cap:
            capped = True
            round_entry["branch"] = "capped"
            round_entry["edges_added_this_round"] = 0
            rounds_log.append(round_entry)
            break

        # Per eval_adaptive.py: add the k_step most-negative excluded edge(s)
        # per row AND per column (bounded addition rule, at most
        # 2*n*k_step new edges/round). k_step=1 is the original rule.
        to_add = (_most_negative_per_row(r_excluded, k_step, NEG_REDUCED_COST_TOL)
                  | _most_negative_per_row(r_excluded.T, k_step, NEG_REDUCED_COST_TOL).T)

        n_added_this_round = int(to_add.sum())
        edges_added += n_added_this_round
        if is_m_scale:
            n_m_scale_rounds += 1
            edges_added_in_m_scale_rounds += n_added_this_round
        round_entry["branch"] = "column_generation"
        round_entry["edges_added_this_round"] = n_added_this_round
        rounds_log.append(round_entry)

        mask = mask | to_add
        column_rounds += 1

    return {
        "n_lp_solves": n_lp_solves, "doubling_steps": n_doublings, "column_rounds": column_rounds,
        "final_k": k, "final_edges": int(mask.sum()), "final_edges_over_n": float(mask.sum()) / n,
        "edges_added_total": edges_added, "most_negative_r_seen": most_negative_r_seen,
        "capped": capped, "plan": plan,
        "starting_n_components": starting_n_components, "starting_disconnected": starting_disconnected,
        "rounds": rounds_log,
        "n_m_scale_rounds": n_m_scale_rounds, "edges_added_in_m_scale_rounds": edges_added_in_m_scale_rounds,
        "n_wasted_rounds": n_wasted_rounds, "any_solve_not_optimal": any_solve_not_optimal,
    }


if __name__ == "__main__":
    # Step 1 verification: 20 instances, 32D, one model (baseline_seed0,
    # last-epoch), k0=5, k_step=1 -- adaptive_solve_logged must return
    # exactly the same plan, n_lp_solves, column_rounds, final_edges as the
    # original eval_adaptive.adaptive_solve. Stop (nonzero exit) if not.
    import os
    import sys

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    REPO = os.path.dirname(os.path.abspath(__file__))
    os.chdir(REPO)
    sys.path.insert(0, REPO)

    from eval_adaptive import adaptive_solve
    from run_loss_study import NormalizedPairDataset

    test_ds = NormalizedPairDataset("higher_dim_support_results/data/dim_32/test.npz")
    C_all = test_ds.C.numpy()
    rc = np.load("higher_dim_support_results/dim_32/baseline_seed0/reduced_costs_test.npz")
    score_all = rc["r_hat"]

    n_check = 20
    k0 = 5
    all_match = True
    for idx in range(n_check):
        orig = adaptive_solve(C_all[idx], score_all[idx], k0)
        logged = adaptive_solve_logged(C_all[idx], score_all[idx], k0, k_step=1)
        ok = (
            np.array_equal(orig["plan"], logged["plan"])
            and orig["n_lp_solves"] == logged["n_lp_solves"]
            and orig["column_rounds"] == logged["column_rounds"]
            and orig["final_edges"] == logged["final_edges"]
        )
        print(f"instance {idx}: match={ok} "
              f"(orig: lp={orig['n_lp_solves']} rounds={orig['column_rounds']} edges={orig['final_edges']} | "
              f"logged: lp={logged['n_lp_solves']} rounds={logged['column_rounds']} edges={logged['final_edges']})")
        all_match = all_match and ok

    if not all_match:
        print("STEP 1 VERIFICATION FAILED -- adaptive_solve_logged diverges from adaptive_solve.")
        sys.exit(1)
    print(f"STEP 1 VERIFICATION PASSED: all {n_check} instances match exactly.")
