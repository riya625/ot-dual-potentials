"""Local feasibility repair, two variants, in place of eval_adaptive_sparse's
global k-doubling. Starting graph: bidirectional top-k0 (screen.build_sparse_graph),
exactly as before, but NEVER doubled. Instead, while the graph lacks a
perfect matching, one of two *local* repair strategies adds a small number
of targeted edges per repair step:

  unmatched_growth: compute a maximum matching. For each unmatched source,
      add its next-best (smallest-score) target not already in the graph;
      for each unmatched target, add its next-best source likewise. One new
      edge per unmatched vertex per step (fewer if none is available for
      some vertex -- see "safety" below).

  hall_set_growth: compute a maximum matching; find the Hall-violating set
      S (sources alternating-reachable from the unmatched sources) and N(S)
      (targets reached); for every source in S, add its next-best target
      that is NOT in N(S) -- this directly grows N(S), the quantity whose
      smallness (relative to |S|) is exactly what certifies infeasibility
      (Hall's deficiency theorem). Symmetric: T (targets reachable from
      unmatched targets) and M = N(T) (sources reached); for every target in
      T, add its next-best source not in M. (The alternating-BFS
      construction and the |S|-|N(S)|==deficiency identity are the same as
      diagnostics/hall_deficiency/run_hall_deficiency.py; re-implemented
      here, not imported, since that script is a read-only diagnostic, not
      meant to be a dependency of production solver code.)

Safety: if a repair step would add zero new edges (every eligible vertex
already has no uncovered candidate), fall back to the full n x n graph (which
always admits a perfect matching, since pi* exists) and flag the instance
via `repair_fallback_full_graph`. Repair steps are capped at 200
(`repair_capped` flag) as an independent safety net; if the cap is hit
before feasibility, the restricted LP below will typically come back
infeasible, which is already handled as `solver_failed`.

Everything after feasibility is reused via import from eval_adaptive_sparse
(_solve_restricted_lp) and eval_adaptive_logged (M_SCALE_FRACTION,
NEG_REDUCED_COST_TOL, ROUND_CAP, _most_negative_per_row,
_n_components_bipartite) -- identical sparse-LP restricted solve, duals,
true-C pricing, tolerance -1e-9, most-negative-per-row-and-column addition
(k_step generalization), round cap 50, and logging fields, not retyped.

No training, no inference: scores are read from already-saved
reduced_costs_test{,_bestval}.npz by the caller."""
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from eval_adaptive_logged import (
    M_SCALE_FRACTION,
    NEG_REDUCED_COST_TOL,
    ROUND_CAP,
    _most_negative_per_row,
    _n_components_bipartite,
)
from eval_adaptive_sparse import _solve_restricted_lp
from screen import build_sparse_graph

REPAIR_CAP = 200
VARIANTS = ("unmatched_growth", "hall_set_growth")


def _col_to_row(match_row_to_col, n):
    col_to_row = -np.ones(n, dtype=int)
    valid = match_row_to_col >= 0
    col_to_row[match_row_to_col[valid]] = np.nonzero(valid)[0]
    return col_to_row


def _alternating_reachable_sources(mask, match_row_to_col):
    """S (sources alternating-reachable from the unmatched sources), N_S
    (targets reached). |S| - |N_S| == deficiency (Hall's deficiency
    theorem); not re-asserted here (asserted and verified in
    diagnostics/hall_deficiency on the same construction)."""
    n = mask.shape[0]
    col_to_row = _col_to_row(match_row_to_col, n)
    S = match_row_to_col < 0
    N_S = np.zeros(n, dtype=bool)
    frontier = S.copy()
    while frontier.any():
        new_targets = mask[frontier].any(axis=0) & ~N_S
        if not new_targets.any():
            break
        N_S |= new_targets
        matched_new_targets = new_targets & (col_to_row >= 0)
        new_sources = np.zeros(n, dtype=bool)
        new_sources[col_to_row[matched_new_targets]] = True
        new_sources &= ~S
        S |= new_sources
        frontier = new_sources
    return S, N_S


def _alternating_reachable_targets(mask, match_row_to_col):
    """Symmetric: T (targets reachable from the unmatched targets), M
    (sources reached)."""
    n = mask.shape[0]
    col_to_row = _col_to_row(match_row_to_col, n)
    maskT = mask.T
    T = col_to_row < 0
    M = np.zeros(n, dtype=bool)
    frontier = T.copy()
    while frontier.any():
        new_rows = maskT[frontier].any(axis=0) & ~M
        if not new_rows.any():
            break
        M |= new_rows
        matched_new_rows = new_rows & (match_row_to_col >= 0)
        new_targets = np.zeros(n, dtype=bool)
        new_targets[match_row_to_col[matched_new_rows]] = True
        new_targets &= ~T
        T |= new_targets
        frontier = new_targets
    return T, M


def _next_best_edges(score_for_pick, eligible_rows):
    """One new edge per row in `eligible_rows`: argmin over columns of
    `score_for_pick` (caller has already set np.inf on ineligible columns),
    skipped (no edge added) if no finite candidate exists for that row.
    Returns a boolean (n, n) mask of edges to add."""
    n, m = score_for_pick.shape
    out = np.zeros((n, m), dtype=bool)
    if not eligible_rows.any():
        return out
    argmin = score_for_pick.argmin(axis=1)
    vals = score_for_pick[np.arange(n), argmin]
    valid = eligible_rows & np.isfinite(vals)
    out[np.arange(n)[valid], argmin[valid]] = True
    return out


def _repair_step_unmatched_growth(mask, score, match_row_to_col):
    n = mask.shape[0]
    unmatched_rows = match_row_to_col < 0
    col_to_row = _col_to_row(match_row_to_col, n)
    unmatched_cols = col_to_row < 0

    row_candidates = np.where(mask, np.inf, score)
    to_add_rows = _next_best_edges(row_candidates, unmatched_rows)

    col_candidates = np.where(mask.T, np.inf, score.T)
    to_add_cols = _next_best_edges(col_candidates, unmatched_cols).T

    return to_add_rows | to_add_cols


def _repair_step_hall_set_growth(mask, score, match_row_to_col):
    S, N_S = _alternating_reachable_sources(mask, match_row_to_col)
    T, M = _alternating_reachable_targets(mask, match_row_to_col)

    row_candidates = np.where(N_S[None, :], np.inf, score)
    to_add_rows = _next_best_edges(row_candidates, S)

    col_candidates = np.where(M[None, :], np.inf, score.T)
    to_add_cols = _next_best_edges(col_candidates, T).T

    return to_add_rows | to_add_cols


def adaptive_solve_local(C, score, k0, variant, k_step=1, round_cap=ROUND_CAP, repair_cap=REPAIR_CAP):
    """Same return keys as eval_adaptive_sparse.adaptive_solve_sparse
    (n_lp_solves, column_rounds, final_edges, final_edges_over_n,
    edges_added_total, most_negative_r_seen, capped, solver_failed, plan,
    starting_n_components, starting_disconnected, rounds, n_m_scale_rounds,
    edges_added_in_m_scale_rounds, n_wasted_rounds, any_solve_not_optimal,
    n_edges_added_used_in_final_support, frac_added_edges_used) MINUS
    doubling_steps/final_k (no doubling here -- k stays at k0 throughout;
    graph growth is local repair, tracked separately below) PLUS:
    repair_steps, edges_added_repair, n_matching_calls, repair_capped,
    repair_fallback_full_graph, edges_after_repair, edges_after_repair_over_n,
    wall_time_sec (time.perf_counter, start to return, informational only)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")
    n = C.shape[0]
    M = float(C.max()) * 1000.0 + 1000.0  # same scale reference as eval_adaptive_sparse's
    # M-scale diagnostic, for apples-to-apples comparison; plays no role in the solve itself.

    t0 = time.perf_counter()

    mask = build_sparse_graph(score, method="topk_bidirectional", k=k0)
    starting_n_components = _n_components_bipartite(mask)
    starting_disconnected = starting_n_components > 1

    repair_steps = 0
    edges_added_repair = 0
    n_matching_calls = 0
    repair_capped = False
    repair_fallback_full_graph = False

    while True:
        match_row_to_col = maximum_bipartite_matching(csr_matrix(mask), perm_type="column")
        n_matching_calls += 1
        if (match_row_to_col >= 0).all():
            break
        if repair_steps >= repair_cap:
            repair_capped = True
            break

        if variant == "unmatched_growth":
            to_add = _repair_step_unmatched_growth(mask, score, match_row_to_col)
        else:
            to_add = _repair_step_hall_set_growth(mask, score, match_row_to_col)

        n_added = int((to_add & ~mask).sum())
        repair_steps += 1
        if n_added == 0:
            mask = np.ones_like(C, dtype=bool)
            repair_fallback_full_graph = True
            continue

        mask = mask | to_add
        edges_added_repair += n_added

    edges_after_repair = int(mask.sum())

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

    wall_time_sec = time.perf_counter() - t0

    final_plan_support = (plan > 1e-9) if plan is not None else np.zeros_like(mask, dtype=bool)
    n_edges_added_used = int((added_edges_mask & final_plan_support).sum())
    frac_added_used = (n_edges_added_used / edges_added) if edges_added > 0 else None

    return {
        "variant": variant,
        "n_lp_solves": n_lp_solves, "column_rounds": column_rounds,
        "final_edges": int(mask.sum()), "final_edges_over_n": float(mask.sum()) / n,
        "edges_added_total": edges_added, "most_negative_r_seen": most_negative_r_seen,
        "capped": capped, "solver_failed": solver_failed, "plan": plan,
        "starting_n_components": starting_n_components, "starting_disconnected": starting_disconnected,
        "rounds": rounds_log,
        "n_m_scale_rounds": n_m_scale_rounds, "edges_added_in_m_scale_rounds": edges_added_in_m_scale_rounds,
        "n_wasted_rounds": n_wasted_rounds, "any_solve_not_optimal": any_solve_not_optimal,
        "n_edges_added_used_in_final_support": n_edges_added_used, "frac_added_edges_used": frac_added_used,
        "repair_steps": repair_steps, "edges_added_repair": edges_added_repair,
        "n_matching_calls": n_matching_calls, "repair_capped": repair_capped,
        "repair_fallback_full_graph": repair_fallback_full_graph,
        "edges_after_repair": edges_after_repair, "edges_after_repair_over_n": edges_after_repair / n,
        "wall_time_sec": wall_time_sec,
    }


if __name__ == "__main__":
    # Step 2 check: 20 instances, 32D, ranking_seed0, k0=5, for EACH variant:
    # 100% certified, matching pi* by cost, no solver failures. Stop (nonzero
    # exit) if not.
    import os
    import sys

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    REPO = os.path.dirname(os.path.abspath(__file__))
    os.chdir(REPO)
    sys.path.insert(0, REPO)

    from run_loss_study import NormalizedPairDataset

    test_ds = NormalizedPairDataset("higher_dim_support_results/data/dim_32/test.npz")
    C_all = test_ds.C.numpy()
    pi_star_all = test_ds.pi_star
    rc = np.load("higher_dim_support_results/dim_32/A1_T0.02_seed0/reduced_costs_test.npz")
    score_all = rc["r_hat"]

    CORRECTNESS_REL_TOL = 1e-6
    N_CHECK = 20
    K0 = 5

    all_ok = True
    for variant in VARIANTS:
        n_cert = n_cost_match = n_failed = 0
        for idx in range(N_CHECK):
            C = C_all[idx]
            pi_star = pi_star_all[idx]
            cost_star = float(np.sum(pi_star * C))

            res = adaptive_solve_local(C, score_all[idx], K0, variant, k_step=1)
            if res["solver_failed"]:
                n_failed += 1
            if not res["capped"] and not res["solver_failed"]:
                n_cert += 1
            cost_plan = float(np.sum(res["plan"] * C)) if res["plan"] is not None else None
            if cost_plan is not None and abs(cost_plan - cost_star) / max(cost_star, 1e-12) <= CORRECTNESS_REL_TOL:
                n_cost_match += 1

        ok = (n_cert == N_CHECK) and (n_cost_match == N_CHECK) and (n_failed == 0)
        all_ok = all_ok and ok
        print(f"variant={variant}: certified={n_cert}/{N_CHECK} cost_match={n_cost_match}/{N_CHECK} "
              f"solver_failed={n_failed} -> {'OK' if ok else 'FAIL'}")

    if not all_ok:
        print("STEP 2 CHECK FAILED -- stopping.")
        sys.exit(1)
    print("STEP 2 CHECK PASSED: both variants 100% certified and cost-matched, zero solver failures.")
