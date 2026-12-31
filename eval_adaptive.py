"""Step 6: adaptive / column-generation solver.

Starting from a small bidirectional top-k0 candidate graph, solves the
restricted transportation problem (via POT's ot.emd on a cost matrix with
excluded edges masked to a large constant M -- this is a different use case
from Step 4's correctness check, which deliberately avoids that trick to not
inflate correctness numbers; here we WANT the fast full solve, and rely on
M being large enough that the LP will never prefer an M-edge over an
all-kept-edge feasible solution when one exists). If the kept-edge graph
can't support a perfect matching at all (checked via
scipy.sparse.csgraph.maximum_bipartite_matching), k is doubled and the graph
rebuilt before solving. After solving, the exact dual potentials (from
ot.emd's log) give reduced costs for EVERY edge (using the true C, not the
masked one); any excluded edge with reduced cost < -1e-9 is added (column
generation) and the problem re-solved, repeating until no such edge remains
(certified global optimum by LP duality) or a 50-round cap is hit.

Reuses, via import, unchanged: build_sparse_graph (screen).
"""

import numpy as np
import ot
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from screen import build_sparse_graph

NEG_REDUCED_COST_TOL = -1e-9
ROUND_CAP = 50


def _has_perfect_matching(mask):
    n = mask.shape[0]
    match = maximum_bipartite_matching(csr_matrix(mask), perm_type="column")
    return bool((match >= 0).all())


def adaptive_solve(C, score, k0, round_cap=ROUND_CAP):
    """score: the warm-start candidate ranking (model r_hat, or C itself for
    a model-free baseline) used ONLY to build the initial top-k0 graph.
    Every solve and reduced-cost check afterward uses the true C. Returns a
    dict with the certified-optimal plan and the bookkeeping the plan asks
    for (n_lp_solves, doubling_steps, column_rounds, final_k, final_edges,
    edges_added, most_negative_r_seen, capped)."""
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

    n_lp_solves = 0
    column_rounds = 0
    edges_added = 0
    most_negative_r_seen = 0.0
    capped = False
    plan = None

    while True:
        C_masked = np.where(mask, C, M)
        plan, log = ot.emd(a, b, C_masked, log=True)
        n_lp_solves += 1

        used_excluded = (plan > 1e-9) & (~mask)
        if used_excluded.any():
            # Belt-and-suspenders per the plan: shouldn't happen once the
            # kept graph supports a perfect matching, since M dominates.
            k = min(k * 2, n)
            n_doublings += 1
            mask = build_sparse_graph(score, method="topk_bidirectional", k=k) if k < n else np.ones_like(C, dtype=bool)
            continue

        u, v = log["u"], log["v"]
        r_true = C - u[:, None] - v[None, :]
        r_excluded = np.where(mask, np.inf, r_true)
        min_r = float(r_excluded.min())
        most_negative_r_seen = min(most_negative_r_seen, min_r)

        if min_r >= NEG_REDUCED_COST_TOL:
            break  # no excluded edge could improve the solution -- certified optimal

        if column_rounds >= round_cap:
            capped = True
            break

        # Per the plan: add only the single most-negative excluded edge per
        # row AND per column (not every edge below threshold) -- a bounded,
        # "most-violated-column" addition rule, at most 2n new edges/round.
        to_add = np.zeros_like(mask)
        row_argmin = r_excluded.argmin(axis=1)
        row_min = r_excluded[np.arange(n), row_argmin]
        rows_to_add = row_min < NEG_REDUCED_COST_TOL
        to_add[np.arange(n)[rows_to_add], row_argmin[rows_to_add]] = True
        col_argmin = r_excluded.argmin(axis=0)
        col_min = r_excluded[col_argmin, np.arange(n)]
        cols_to_add = col_min < NEG_REDUCED_COST_TOL
        to_add[col_argmin[cols_to_add], np.arange(n)[cols_to_add]] = True

        edges_added += int(to_add.sum())
        mask = mask | to_add
        column_rounds += 1

    return {
        "n_lp_solves": n_lp_solves, "doubling_steps": n_doublings, "column_rounds": column_rounds,
        "final_k": k, "final_edges": int(mask.sum()), "final_edges_over_n": float(mask.sum()) / n,
        "edges_added_total": edges_added, "most_negative_r_seen": most_negative_r_seen,
        "capped": capped, "plan": plan,
    }


def run_adaptive_eval(dim, variant_label, test_path, reduced_costs_path, k0=5, max_instances=None,
                       score_source="r_hat"):
    """Runs adaptive_solve on every (or the first max_instances) test
    instance for this dim, warm-starting each instance's candidate graph
    from that variant's saved r_hat (score_source='r_hat') or the exact
    u*-based floor (score_source='r_ustar'), both read from
    reduced_costs_path (written by higher_dim_train.py's Step 3 save).
    Recomputes C from X/Y the same way NormalizedPairDataset does, and
    checks the returned plan against pi_star."""
    from run_loss_study import NormalizedPairDataset

    test_ds = NormalizedPairDataset(test_path)
    C_all = test_ds.C.numpy()
    pi_star_all = test_ds.pi_star
    score_all = np.load(reduced_costs_path)[score_source]
    n_instances = C_all.shape[0] if max_instances is None else min(max_instances, C_all.shape[0])

    records = []
    n_exact_match = 0
    for idx in range(n_instances):
        res = adaptive_solve(C_all[idx], score_all[idx], k0)
        plan = res.pop("plan")
        true_support = pi_star_all[idx] > 1e-8
        plan_support = plan > 1e-9
        matches = bool(np.array_equal(plan_support, true_support))
        n_exact_match += int(matches)
        res["matches_pi_star"] = matches
        records.append(res)

    def agg(key):
        vals = [r[key] for r in records]
        return {"mean": float(np.mean(vals)), "max": float(np.max(vals)), "min": float(np.min(vals))}

    return {
        "dim": dim, "variant_label": variant_label, "k0": k0, "n_instances": n_instances,
        "frac_matches_pi_star": n_exact_match / n_instances,
        "n_lp_solves": agg("n_lp_solves"), "doubling_steps": agg("doubling_steps"),
        "column_rounds": agg("column_rounds"), "final_k": agg("final_k"),
        "final_edges_over_n": agg("final_edges_over_n"), "edges_added_total": agg("edges_added_total"),
        "most_negative_r_seen": agg("most_negative_r_seen"),
        "n_capped": int(sum(r["capped"] for r in records)),
    }
