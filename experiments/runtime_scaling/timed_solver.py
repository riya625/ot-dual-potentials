"""Our adaptive solver (Hall-set local repair, hall_set_growth variant),
UNCHANGED algorithm, with per-phase wall-clock timing added. This is a COPY
of eval_adaptive_local.adaptive_solve_local's hall_set_growth path -- the
pricing RULE is byte-identical (no smoothing, unlike the earlier
stabilization_smoothing experiment); the only new code is timing
instrumentation and an optional overall time budget (checked between
rounds, using scipy's HiGHS `time_limit` option for the LP itself and a
wall-clock deadline check between repair/pricing steps) plus an
initial-coverage computation (fraction of the true support already present
right after screen+repair, before any pricing).

Everything reused via import, never edited:
  - screen.build_sparse_graph, screen.compute_v_hat, screen.compute_reduced_costs
  - eval_adaptive_local._alternating_reachable_{sources,targets}, _next_best_edges,
    _repair_step_hall_set_growth, _col_to_row
  - eval_adaptive_logged._most_negative_per_row, _n_components_bipartite, NEG_REDUCED_COST_TOL
  - eval_adaptive_sparse._solve_restricted_lp (with a time_limit option added
    at the call site here, not inside the reused function itself)
"""
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse import vstack as sp_vstack
from scipy.sparse.csgraph import maximum_bipartite_matching

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(EXP_DIR))
sys.path.insert(0, REPO)

from eval_adaptive_local import (  # noqa: E402
    REPAIR_CAP,
    _alternating_reachable_sources,  # noqa: F401 (imported for parity/documentation; used indirectly via _repair_step_hall_set_growth)
    _alternating_reachable_targets,  # noqa: F401
    _col_to_row,  # noqa: F401
    _next_best_edges,  # noqa: F401
    _repair_step_hall_set_growth,
)
from eval_adaptive_logged import (  # noqa: E402
    NEG_REDUCED_COST_TOL,
    ROUND_CAP,
    _most_negative_per_row,
    _n_components_bipartite,
)
from screen import build_sparse_graph  # noqa: E402

LINPROG_METHOD = "highs"


def _solve_restricted_lp_timed(C, mask, time_limit=None):
    """Same formulation/duals as eval_adaptive_sparse._solve_restricted_lp
    (reused logic, re-typed here only to add the `time_limit` HiGHS option
    at the call site -- the original function doesn't expose that option).
    Returns (plan, u, v, success, status, message, timed_out)."""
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

    options = {}
    if time_limit is not None and time_limit > 0:
        options["time_limit"] = time_limit
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method=LINPROG_METHOD, options=options)
    plan = np.zeros((n, n))
    success = bool(res.success)
    timed_out = (not success) and ("time limit" in str(res.message).lower())
    if success:
        plan[rows_e, cols_e] = res.x
        marg = np.asarray(res.eqlin.marginals)
        u = marg[:n]
        v = np.concatenate([marg[n:], [0.0]])
    else:
        u = np.zeros(n)
        v = np.zeros(n)
    return plan, u, v, success, int(res.status), str(res.message), timed_out


def solve_timed(C, score, k0, true_support=None, variant="hall_set_growth",
                 k_step=1, round_cap=ROUND_CAP, repair_cap=REPAIR_CAP,
                 overall_deadline_sec=None):
    """`score`: the model's (or oracle's) r_hat, used for screen+repair only,
    exactly as the unmodified solver. `true_support`: optional (n,n) bool
    array (pi_star > 1e-8) -- if given, initial coverage (fraction of true
    support present after screen+repair, before pricing) is computed and
    returned. `overall_deadline_sec`: if given, a wall-clock budget checked
    between repair steps and between pricing rounds; if exceeded, the
    function stops early and returns `timed_out=True` (the caller treats
    this exactly like the task's "per-instance time limit per method").

    Returns a dict with the same core fields as
    eval_adaptive_local.adaptive_solve_local, PLUS: time_screen_sec
    (c-transform + build_sparse_graph), time_repair_sec, time_lp_solve_sec,
    time_pricing_sec (pricing-logic only, excludes the LP solve itself),
    time_total_sec, initial_coverage (None if true_support not given),
    timed_out."""
    if variant != "hall_set_growth":
        raise ValueError("timed_solver.py only implements hall_set_growth (per the task scope)")
    n = C.shape[0]
    t_start = time.perf_counter()

    def remaining_budget():
        if overall_deadline_sec is None:
            return None
        used = time.perf_counter() - t_start
        return max(0.0, overall_deadline_sec - used)

    def deadline_hit():
        if overall_deadline_sec is None:
            return False
        return (time.perf_counter() - t_start) >= overall_deadline_sec

    # ---- Phase 1: c-transform + initial screen (score is already r_hat/r_ustar) ----
    t0 = time.perf_counter()
    mask = build_sparse_graph(score, method="topk_bidirectional", k=k0)
    starting_n_components = _n_components_bipartite(mask)
    starting_disconnected = starting_n_components > 1
    time_screen_sec = time.perf_counter() - t0

    # ---- Phase 2: Hall-set repair (UNCHANGED logic) ----
    t0 = time.perf_counter()
    repair_steps = 0
    edges_added_repair = 0
    n_matching_calls = 0
    repair_capped = False
    repair_fallback_full_graph = False
    timed_out = False

    while True:
        if deadline_hit():
            timed_out = True
            break
        match_row_to_col = maximum_bipartite_matching(csr_matrix(mask), perm_type="column")
        n_matching_calls += 1
        if (match_row_to_col >= 0).all():
            break
        if repair_steps >= repair_cap:
            repair_capped = True
            break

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
    time_repair_sec = time.perf_counter() - t0

    initial_coverage = None
    if true_support is not None:
        n_true_edges = int(true_support.sum())
        initial_coverage = float((mask & true_support).sum() / n_true_edges) if n_true_edges > 0 else None

    # ---- Phase 3: pricing column generation (UNCHANGED rule, no smoothing) ----
    n_lp_solves = 0
    column_rounds = 0
    edges_added_total = 0
    most_negative_r_seen = 0.0
    capped = False
    solver_failed = False
    plan = None
    prev_plan_support = None
    n_wasted_rounds = 0
    any_solve_not_optimal = False
    added_edges_mask = np.zeros_like(mask, dtype=bool)
    time_lp_solve_sec = 0.0
    time_pricing_sec = 0.0

    if not timed_out:
        while True:
            if deadline_hit():
                timed_out = True
                break
            budget = remaining_budget()
            t_lp0 = time.perf_counter()
            plan, u, v, success, status, message, lp_timed_out = _solve_restricted_lp_timed(C, mask, time_limit=budget)
            time_lp_solve_sec += time.perf_counter() - t_lp0
            n_lp_solves += 1

            if lp_timed_out:
                timed_out = True
                break
            if not success:
                any_solve_not_optimal = True
                solver_failed = True
                break

            t_pr0 = time.perf_counter()
            plan_support = plan > 1e-9
            wasted = prev_plan_support is not None and bool(np.array_equal(plan_support, prev_plan_support))
            if wasted:
                n_wasted_rounds += 1
            prev_plan_support = plan_support

            r_true = C - u[:, None] - v[None, :]
            r_excluded = np.where(mask, np.inf, r_true)
            min_r = float(r_excluded.min())
            most_negative_r_seen = min(most_negative_r_seen, min_r)

            if min_r >= NEG_REDUCED_COST_TOL:
                time_pricing_sec += time.perf_counter() - t_pr0
                break
            if column_rounds >= round_cap:
                capped = True
                time_pricing_sec += time.perf_counter() - t_pr0
                break

            to_add = (_most_negative_per_row(r_excluded, k_step, NEG_REDUCED_COST_TOL)
                      | _most_negative_per_row(r_excluded.T, k_step, NEG_REDUCED_COST_TOL).T)
            n_added_this_round = int(to_add.sum())
            edges_added_total += n_added_this_round
            added_edges_mask |= to_add
            mask = mask | to_add
            column_rounds += 1
            time_pricing_sec += time.perf_counter() - t_pr0

    time_total_sec = time.perf_counter() - t_start

    final_plan_support = (plan > 1e-9) if plan is not None else np.zeros_like(mask, dtype=bool)
    n_edges_added_used = int((added_edges_mask & final_plan_support).sum())
    frac_added_used = (n_edges_added_used / edges_added_total) if edges_added_total > 0 else None
    n_wasted_pricing_edges = edges_added_total - n_edges_added_used

    return {
        "variant": variant, "n_lp_solves": n_lp_solves, "column_rounds": column_rounds,
        "final_edges": int(mask.sum()), "final_edges_over_n": float(mask.sum()) / n,
        "edges_added_total": edges_added_total, "most_negative_r_seen": most_negative_r_seen,
        "capped": capped, "solver_failed": solver_failed, "timed_out": timed_out, "plan": plan,
        "starting_n_components": starting_n_components, "starting_disconnected": starting_disconnected,
        "n_wasted_rounds": n_wasted_rounds, "any_solve_not_optimal": any_solve_not_optimal,
        "n_edges_added_used_in_final_support": n_edges_added_used, "frac_added_edges_used": frac_added_used,
        "n_wasted_pricing_edges": n_wasted_pricing_edges, "n_wasted_pricing_edges_over_n": n_wasted_pricing_edges / n,
        "initial_coverage": initial_coverage,
        "repair_steps": repair_steps, "edges_added_repair": edges_added_repair,
        "n_matching_calls": n_matching_calls, "repair_capped": repair_capped,
        "repair_fallback_full_graph": repair_fallback_full_graph,
        "edges_after_repair": edges_after_repair, "edges_after_repair_over_n": edges_after_repair / n,
        "time_screen_sec": time_screen_sec, "time_repair_sec": time_repair_sec,
        "time_lp_solve_sec": time_lp_solve_sec, "time_pricing_sec": time_pricing_sec,
        "time_total_sec": time_total_sec,
    }
