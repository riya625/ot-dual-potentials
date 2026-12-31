"""Step 6 (sparse-LP variant): same adaptive / column-generation algorithm as
eval_adaptive_logged.adaptive_solve_logged (same starting graph, doubling
rule, NEG_REDUCED_COST_TOL=-1e-9, ROUND_CAP=50, most-negative-per-row-and-
per-column addition rule, k_step generalization, same per-round/per-instance
logging) EXCEPT the restricted solve itself: instead of masking excluded
edges to a large constant M and solving the FULL n x n problem with
ot.emd, this solves a genuinely sparse LP -- variables only for edges in the
current candidate mask -- via scipy.optimize.linprog(method="highs"):

    min sum_{(i,j) in mask} C_ij x_ij
    s.t. sum_j x_ij = 1/n for every row i            (n constraints)
         sum_i x_ij = 1/n for every column j != n-1   (n-1 constraints;
                                                        the n-1'th column's
                                                        constraint is implied
                                                        by the others given a
                                                        feasible mask, so it is
                                                        dropped to keep A_eq
                                                        full rank)
         x >= 0

Duals (u for the row constraints, v for the kept column constraints, with
v[n-1] := 0 for the dropped one) come from `res.eqlin.marginals`. Verified
empirically (see `__main__`'s convention check, Step 2 of the task) that
scipy's marginals for this formulation already use the same sign convention
as ot.emd's (u, v) -- i.e. r_true = C - u[:,None] - v[None,:] is >= 0
everywhere and exactly 0 on the solution's support, with NO sign flip
needed. That check reran on every import-time invocation of this module's
`__main__` block, not assumed.

Not imported from eval_adaptive.py or eval_adaptive_logged.py's internals
except the small structural helpers that are untouched by this change
(_has_perfect_matching, _n_components_bipartite, _most_negative_per_row) --
reused via import so the doubling/addition-rule logic is guaranteed
byte-identical, not re-typed.

No training, no inference: scores are read from already-saved
reduced_costs_test{,_bestval}.npz by the caller."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse import vstack as sp_vstack

from eval_adaptive_logged import (
    M_SCALE_FRACTION,
    NEG_REDUCED_COST_TOL,
    ROUND_CAP,
    _has_perfect_matching,
    _most_negative_per_row,
    _n_components_bipartite,
)
from screen import build_sparse_graph

LINPROG_METHOD = "highs"


def _solve_restricted_lp(C, mask):
    """Solves the transportation LP restricted to `mask`'s edges only (no
    big-M, no dense n x n matrix passed to the solver -- the LP has exactly
    mask.sum() variables). Returns (plan, u, v, success, status, message).
    `plan` is an (n, n) dense array for convenience downstream (same shape
    contract as ot.emd's return) but is exactly zero off the mask by
    construction -- it is mathematically impossible for mass to land on an
    excluded edge here, unlike the big-M version where that was merely made
    very unattractive."""
    n = C.shape[0]
    edges = np.argwhere(mask)
    rows_e, cols_e = edges[:, 0], edges[:, 1]
    m = edges.shape[0]
    c = C[mask]

    edge_idx = np.arange(m)
    A_row = coo_matrix((np.ones(m), (rows_e, edge_idx)), shape=(n, m))
    keep = cols_e != (n - 1)
    A_col = coo_matrix((np.ones(int(keep.sum())), (cols_e[keep], edge_idx[keep])), shape=(n - 1, m))
    A_eq = sp_vstack([A_row, A_col]).tocsr()
    b_eq = np.concatenate([np.full(n, 1.0 / n), np.full(n - 1, 1.0 / n)])

    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method=LINPROG_METHOD)
    plan = np.zeros((n, n))
    success = bool(res.success)
    if success:
        plan[rows_e, cols_e] = res.x
        marg = np.asarray(res.eqlin.marginals)
        u = marg[:n]
        v = np.concatenate([marg[n:], [0.0]])
    else:
        u = np.zeros(n)
        v = np.zeros(n)
    return plan, u, v, success, int(res.status), str(res.message)


def adaptive_solve_sparse(C, score, k0, k_step=1, round_cap=ROUND_CAP):
    """Same return keys as adaptive_solve_logged, PLUS: n_edges_added_used_in_final_support,
    frac_added_edges_used (None if no edges were ever added by column
    generation), solver_failed (True if any linprog call returned
    success=False -- the instance is flagged and the loop stops early)."""
    n = C.shape[0]
    M = float(C.max()) * 1000.0 + 1000.0  # kept ONLY as the same scale reference used by
    # eval_adaptive_logged's M-scale-round diagnostic, for apples-to-apples comparison --
    # it plays no role in the solve itself here (no masking, no big-M penalty).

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
    solver_failed = False
    plan = None
    prev_plan_support = None
    rounds_log = []
    n_m_scale_rounds = 0
    edges_added_in_m_scale_rounds = 0
    n_wasted_rounds = 0
    any_solve_not_optimal = False
    added_edges_mask = np.zeros_like(mask, dtype=bool)

    while True:
        plan, u, v, success, status, message = _solve_restricted_lp(C, mask)
        n_lp_solves += 1

        if not success:
            any_solve_not_optimal = True
            solver_failed = True
            rounds_log.append({
                "lp_solve_idx": n_lp_solves, "n_components": _n_components_bipartite(mask),
                "result_code": status, "warning": message,
                "max_abs_u": None, "max_abs_v": None, "wasted_round": False,
                "branch": "solver_failed", "min_r_excluded": None, "is_m_scale_round": False,
                "edges_added_this_round": 0,
            })
            break

        max_abs_u = float(np.max(np.abs(u)))
        max_abs_v = float(np.max(np.abs(v)))

        plan_support = plan > 1e-9
        wasted = prev_plan_support is not None and bool(np.array_equal(plan_support, prev_plan_support))
        if wasted:
            n_wasted_rounds += 1
        prev_plan_support = plan_support

        round_entry = {
            "lp_solve_idx": n_lp_solves,
            "n_components": _n_components_bipartite(mask),
            "result_code": status,
            "warning": None,
            "max_abs_u": max_abs_u,
            "max_abs_v": max_abs_v,
            "wasted_round": wasted,
        }

        # By construction, x is only ever nonzero on mask edges (they're the
        # only variables) -- there is no "used an excluded edge" branch to
        # take here, unlike the big-M version. Kept as a defensive check.
        used_excluded = (plan > 1e-9) & (~mask)
        assert not used_excluded.any(), "sparse LP placed mass on an excluded edge -- should be impossible"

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
            break

        if column_rounds >= round_cap:
            capped = True
            round_entry["branch"] = "capped"
            round_entry["edges_added_this_round"] = 0
            rounds_log.append(round_entry)
            break

        to_add = (_most_negative_per_row(r_excluded, k_step, NEG_REDUCED_COST_TOL)
                  | _most_negative_per_row(r_excluded.T, k_step, NEG_REDUCED_COST_TOL).T)

        n_added_this_round = int(to_add.sum())
        edges_added += n_added_this_round
        added_edges_mask |= to_add
        if is_m_scale:
            n_m_scale_rounds += 1
            edges_added_in_m_scale_rounds += n_added_this_round
        round_entry["branch"] = "column_generation"
        round_entry["edges_added_this_round"] = n_added_this_round
        rounds_log.append(round_entry)

        mask = mask | to_add
        column_rounds += 1

    final_plan_support = (plan > 1e-9) if plan is not None else np.zeros_like(mask, dtype=bool)
    n_edges_added_used = int((added_edges_mask & final_plan_support).sum())
    frac_added_used = (n_edges_added_used / edges_added) if edges_added > 0 else None

    return {
        "n_lp_solves": n_lp_solves, "doubling_steps": n_doublings, "column_rounds": column_rounds,
        "final_k": k, "final_edges": int(mask.sum()), "final_edges_over_n": float(mask.sum()) / n,
        "edges_added_total": edges_added, "most_negative_r_seen": most_negative_r_seen,
        "capped": capped, "solver_failed": solver_failed, "plan": plan,
        "starting_n_components": starting_n_components, "starting_disconnected": starting_disconnected,
        "rounds": rounds_log,
        "n_m_scale_rounds": n_m_scale_rounds, "edges_added_in_m_scale_rounds": edges_added_in_m_scale_rounds,
        "n_wasted_rounds": n_wasted_rounds, "any_solve_not_optimal": any_solve_not_optimal,
        "n_edges_added_used_in_final_support": n_edges_added_used, "frac_added_edges_used": frac_added_used,
    }


if __name__ == "__main__":
    # Step 2 (sign/convention check, MUST pass before anything else): on 10
    # instances, solve the FULL graph (mask = all True) both with
    # scipy.optimize.linprog (our sparse formulation, specialized to the
    # dense case) and with ot.emd. Confirm equal optimal cost (rel 1e-8),
    # all true reduced costs from the linprog duals >= -1e-9 everywhere, and
    # complementary slackness (r == 0) on the solution's support.
    import os
    import sys

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    REPO = os.path.dirname(os.path.abspath(__file__))
    os.chdir(REPO)
    sys.path.insert(0, REPO)

    import ot

    from run_loss_study import NormalizedPairDataset

    test_ds = NormalizedPairDataset("higher_dim_support_results/data/dim_32/test.npz")
    C_all = test_ds.C.numpy()

    all_ok = True
    for idx in range(10):
        C = C_all[idx]
        n = C.shape[0]
        a = bb = np.ones(n) / n
        plan_emd, log = ot.emd(a, bb, C, log=True)
        cost_emd = float(np.sum(plan_emd * C))

        full_mask = np.ones_like(C, dtype=bool)
        plan_lp, u, v, success, status, message = _solve_restricted_lp(C, full_mask)
        cost_lp = float(np.sum(plan_lp * C))

        rel_cost_diff = abs(cost_lp - cost_emd) / max(cost_emd, 1e-12)
        r_true = C - u[:, None] - v[None, :]
        support = plan_lp > 1e-9
        dual_feasible = bool(r_true.min() >= -1e-9)
        comp_slack_maxabs = float(np.abs(r_true[support]).max()) if support.any() else 0.0
        comp_slack_ok = comp_slack_maxabs < 1e-6

        ok = success and rel_cost_diff <= 1e-8 and dual_feasible and comp_slack_ok
        all_ok = all_ok and ok
        print(f"idx={idx} success={success} rel_cost_diff={rel_cost_diff:.2e} "
              f"dual_feasible(min_r={r_true.min():.3e})={dual_feasible} "
              f"comp_slackness(maxabs_r_on_support={comp_slack_maxabs:.3e})={comp_slack_ok} "
              f"-> {'OK' if ok else 'FAIL'}")

    if not all_ok:
        print("STEP 2 CONVENTION CHECK FAILED -- stopping.")
        sys.exit(1)
    print("STEP 2 CONVENTION CHECK PASSED: cost matches ot.emd (rel <= 1e-8), "
          "duals are feasible (r >= -1e-9 everywhere), complementary slackness holds on support.")
