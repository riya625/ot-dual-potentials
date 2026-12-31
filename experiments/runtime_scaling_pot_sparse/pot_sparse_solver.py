"""Our adaptive solver (Hall-set local repair, hall_set_growth variant),
with the restricted-problem backend replaced: POT's sparse ot.emd instead of
scipy/HiGHS linprog. Screen, repair, and the pricing RULE (most-negative
reduced cost per row/col, NEG_REDUCED_COST_TOL, ROUND_CAP) are byte-identical
to experiments/runtime_scaling/timed_solver.py -- reused via import, never
edited. Only the restricted-solve call itself changes.

POT sparse-ot.emd behavior this module depends on (verified empirically,
see CHECKS.md): on an infeasible sparse graph it does NOT raise -- it
returns cost 0.0, result_code 0, and a "Problem infeasible" warning.
result_code == 1 means optimal; anything else is treated as a failed
solve and its cost is never used. Centering the dual (POT's default,
center_dual=True) changes u and v but leaves r = C - u[:,None] - v[None,:]
exactly unchanged (shifting u by +c and v by -c cancels in that
difference), so it has no effect on pricing decisions or on
NEG_REDUCED_COST_TOL comparisons.

Everything reused via import, never edited:
  - screen.build_sparse_graph
  - eval_adaptive_local._alternating_reachable_{sources,targets}, _next_best_edges,
    _repair_step_hall_set_growth, _col_to_row, REPAIR_CAP
  - eval_adaptive_logged._most_negative_per_row, _n_components_bipartite,
    NEG_REDUCED_COST_TOL, ROUND_CAP
  - the SIGALRM wall-clock timeout wrapper from
    experiments/runtime_scaling/baselines.py (_with_alarm_timeout) --
    needed because ot.emd has no native time_limit option, unlike HiGHS.
"""
import os
import sys
import time

import numpy as np
import ot
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(EXP_DIR))
sys.path.insert(0, REPO)

OLD_EXP_DIR = os.path.join(REPO, "experiments", "runtime_scaling")
sys.path.append(OLD_EXP_DIR)  # append, not insert(0) -- so this repo's own `config` always wins name lookups;
                               # only names absent here (timed_solver, baselines) fall through to the old folder

from eval_adaptive_local import (  # noqa: E402
    REPAIR_CAP,
    _alternating_reachable_sources,  # noqa: F401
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
from baselines import _with_alarm_timeout  # noqa: E402  (reused from experiments/runtime_scaling/, unedited)


def _solve_restricted_pot_sparse(C, mask):
    """Builds the sparse COO cost matrix for the candidate graph and solves
    with POT's sparse ot.emd. Returns
    (plan, u, v, success, result_code, warning, time_construct_sec, time_solve_sec).
    `plan` is a dense (n, n) array (zeros where success is False) -- built
    from the sparse result's (row, col, data) triplets directly, not via a
    dense round-trip through ot.emd itself."""
    n = C.shape[0]
    t0 = time.perf_counter()
    edges = np.argwhere(mask)
    rows_e, cols_e = edges[:, 0], edges[:, 1]
    vals = C[mask]
    M_sparse = coo_matrix((vals, (rows_e, cols_e)), shape=(n, n))
    a = np.full(n, 1.0 / n)
    b = np.full(n, 1.0 / n)
    time_construct_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    G, log = ot.emd(a, b, M_sparse, log=True)
    time_solve_sec = time.perf_counter() - t0

    result_code = int(log.get("result_code", -1))
    success = result_code == 1
    warning = log.get("warning")
    plan = np.zeros((n, n))
    if success:
        G = G.tocoo()
        keep = G.data > 1e-12
        plan[G.row[keep], G.col[keep]] = G.data[keep]
        u = np.asarray(log["u"], dtype=np.float64)
        v = np.asarray(log["v"], dtype=np.float64)
    else:
        u = np.zeros(n)
        v = np.zeros(n)
    return plan, u, v, success, result_code, warning, time_construct_sec, time_solve_sec


def solve_pot_sparse(C, score, k0, true_support=None, variant="hall_set_growth",
                      k_step=1, round_cap=ROUND_CAP, repair_cap=REPAIR_CAP,
                      overall_deadline_sec=None):
    """Same contract as experiments/runtime_scaling/timed_solver.solve_timed,
    except the restricted solve uses POT sparse ot.emd instead of HiGHS, and
    the time spent building the sparse matrix is reported separately
    (`time_sparse_construct_sec`) from the solve itself
    (`time_restricted_solve_sec`). Also returns `n_restricted_solves`
    (renamed from `n_lp_solves` since it's not an LP solver call) and
    `n_non_optimal_result_code` (count of result_code != 1 across all
    rounds -- expected to be 0 always, since the repair loop already
    guarantees a feasible matching exists before the first solve and the
    graph only grows thereafter; see CHECKS.md)."""
    if variant != "hall_set_growth":
        raise ValueError("pot_sparse_solver.py only implements hall_set_growth (per the task scope)")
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

    # ---- Phase 1: c-transform + initial screen (UNCHANGED) ----
    t0 = time.perf_counter()
    mask = build_sparse_graph(score, method="topk_bidirectional", k=k0)
    starting_n_components = _n_components_bipartite(mask)
    starting_disconnected = starting_n_components > 1
    time_screen_sec = time.perf_counter() - t0

    # ---- Phase 2: Hall-set repair (UNCHANGED) ----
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

    # ---- Phase 3: pricing column generation, POT sparse backend ----
    n_restricted_solves = 0
    column_rounds = 0
    edges_added_total = 0
    most_negative_r_seen = 0.0
    capped = False
    solver_failed = False
    plan = None
    prev_plan_support = None
    n_wasted_rounds = 0
    any_solve_not_optimal = False
    n_non_optimal_result_code = 0
    added_edges_mask = np.zeros_like(mask, dtype=bool)
    time_sparse_construct_sec = 0.0
    time_restricted_solve_sec = 0.0
    time_pricing_sec = 0.0

    if not timed_out:
        while True:
            if deadline_hit():
                timed_out = True
                break
            budget = remaining_budget()

            def _call():
                return _solve_restricted_pot_sparse(C, mask)

            if budget is not None:
                result, alarm_timed_out = _with_alarm_timeout(budget, _call)
            else:
                result, alarm_timed_out = _call(), False

            if alarm_timed_out:
                timed_out = True
                break

            plan, u, v, success, result_code, warning, t_construct, t_solve = result
            time_sparse_construct_sec += t_construct
            time_restricted_solve_sec += t_solve
            n_restricted_solves += 1

            if result_code != 1:
                n_non_optimal_result_code += 1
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
        "variant": variant, "n_restricted_solves": n_restricted_solves, "column_rounds": column_rounds,
        "final_edges": int(mask.sum()), "final_edges_over_n": float(mask.sum()) / n,
        "edges_added_total": edges_added_total, "most_negative_r_seen": most_negative_r_seen,
        "capped": capped, "solver_failed": solver_failed, "timed_out": timed_out, "plan": plan,
        "starting_n_components": starting_n_components, "starting_disconnected": starting_disconnected,
        "n_wasted_rounds": n_wasted_rounds, "any_solve_not_optimal": any_solve_not_optimal,
        "n_non_optimal_result_code": n_non_optimal_result_code,
        "n_edges_added_used_in_final_support": n_edges_added_used, "frac_added_edges_used": frac_added_used,
        "n_wasted_pricing_edges": n_wasted_pricing_edges, "n_wasted_pricing_edges_over_n": n_wasted_pricing_edges / n,
        "initial_coverage": initial_coverage,
        "repair_steps": repair_steps, "edges_added_repair": edges_added_repair,
        "n_matching_calls": n_matching_calls, "repair_capped": repair_capped,
        "repair_fallback_full_graph": repair_fallback_full_graph,
        "edges_after_repair": edges_after_repair, "edges_after_repair_over_n": edges_after_repair / n,
        "time_screen_sec": time_screen_sec, "time_repair_sec": time_repair_sec,
        "time_sparse_construct_sec": time_sparse_construct_sec,
        "time_restricted_solve_sec": time_restricted_solve_sec, "time_pricing_sec": time_pricing_sec,
        "time_total_sec": time_total_sec,
    }
