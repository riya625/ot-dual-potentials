"""Diagnostic 2: hall_deficiency.

For every main-table run (both checkpoint types where available, u*-oracle
and cost-only per dimension -- the 43 unique (dim, label, checkpoint,
score_source) combos underlying adaptive_results' task universe, read via
diagnostics._common.unique_base_tasks) and every k in {2, 5, 10, 20}: builds
the bidirectional top-k candidate graph (screen.build_sparse_graph, same
construction the adaptive solver uses) and checks whether it admits a
perfect matching (scipy.sparse.csgraph.maximum_bipartite_matching). When it
doesn't, finds a Hall-violating set via the standard alternating-BFS
construction from the unmatched vertices (fully vectorized with numpy
boolean arrays, not python-level set loops, to stay fast up to n=128):

  S  = sources reachable from an unmatched source by alternating
       (source -> any mask-neighbor target) / (target -> its matched source)
       steps.
  N(S) = targets reached by S via any mask edge (not just matched ones).
  Symmetric: T (unmatched-target side) and N(T) (= M below), by transposing
  the roles of rows/columns.

By construction (standard deficiency version of Hall's theorem / Konig's
theorem), |S| - |N(S)| = deficiency = n - (max matching size), and this is
re-verified below, not assumed.

No training, no inference: scores are read from already-saved
reduced_costs_test{,_bestval}.npz / r_ustar / C. Read-only on those and on
analysis/raw_metrics.json (collapse flags); writes only under
diagnostics/hall_deficiency/.

Outputs:
  per_instance/<tag>_k<k>.csv
  summary_table.csv
  HALL_DEFICIENCY.md
"""
import csv
import multiprocessing as mp
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, _REPO)

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from diagnostics import _common as common
from screen import build_sparse_graph

REPO = common.REPO
DIAG_DIR = _THIS_DIR
PER_INSTANCE_DIR = os.path.join(DIAG_DIR, "per_instance")
os.makedirs(PER_INSTANCE_DIR, exist_ok=True)

K_GRID = [2, 5, 10, 20]
METHOD_DISPLAY = {"baseline": "baseline", "ranking": "ranking", "oracle": "u*_oracle", "cost_only": "cost_only"}


def tag_base(dim, label, checkpoint):
    return f"{dim}_{label}_{checkpoint.replace('/', '-')}"


def _alternating_reachable_sources(mask, match_row_to_col):
    """S (reachable source set), N(S) (reachable target set), fully
    vectorized over numpy boolean arrays."""
    n = mask.shape[0]
    col_to_row = -np.ones(n, dtype=int)
    valid = match_row_to_col >= 0
    col_to_row[match_row_to_col[valid]] = np.nonzero(valid)[0]

    S = (match_row_to_col < 0)
    N = np.zeros(n, dtype=bool)
    frontier = S.copy()
    while frontier.any():
        new_targets = mask[frontier].any(axis=0) & ~N
        if not new_targets.any():
            break
        N |= new_targets
        matched_new_targets = new_targets & (col_to_row >= 0)
        new_sources = np.zeros(n, dtype=bool)
        idx = col_to_row[matched_new_targets]
        new_sources[idx] = True
        new_sources &= ~S
        S |= new_sources
        frontier = new_sources
    return S, N


def _alternating_reachable_targets(mask, match_row_to_col):
    """Symmetric: T (reachable target set, from unmatched targets), M
    (reachable source set) -- transposes the roles of rows/columns."""
    n = mask.shape[0]
    col_to_row = -np.ones(n, dtype=int)
    valid = match_row_to_col >= 0
    col_to_row[match_row_to_col[valid]] = np.nonzero(valid)[0]
    maskT = mask.T

    T = (col_to_row < 0)
    M = np.zeros(n, dtype=bool)
    frontier = T.copy()
    while frontier.any():
        new_rows = maskT[frontier].any(axis=0) & ~M
        if not new_rows.any():
            break
        M |= new_rows
        matched_new_rows = new_rows & (match_row_to_col >= 0)
        new_targets = np.zeros(n, dtype=bool)
        idx = match_row_to_col[matched_new_rows]
        new_targets[idx] = True
        new_targets &= ~T
        T |= new_targets
        frontier = new_targets
    return T, M


def process_task(task):
    dim, method, label, checkpoint, score_source = task
    C_all, u_star_all, pi_star_all = common.get_test_data(dim)
    score_all = common.load_score(dim, label, checkpoint, score_source)
    n_instances, n, _ = C_all.shape
    tag = tag_base(dim, label, checkpoint)

    for k in K_GRID:
        kk = min(k, n)
        out_rows = []
        for idx in range(n_instances):
            score = score_all[idx]
            true_support = pi_star_all[idx] > 1e-8
            sigma = true_support.argmax(axis=1)
            sigma_inv = true_support.argmax(axis=0)

            mask = build_sparse_graph(score, method="topk_bidirectional", k=kk)
            match_row_to_col = maximum_bipartite_matching(csr_matrix(mask), perm_type="column")
            matching_size = int((match_row_to_col >= 0).sum())
            deficiency = n - matching_size
            infeasible = deficiency > 0
            n_missing_true_edges = int((~mask & true_support).sum())

            if infeasible:
                S, N_S = _alternating_reachable_sources(mask, match_row_to_col)
                T, M_T = _alternating_reachable_targets(mask, match_row_to_col)
                assert int(S.sum()) - int(N_S.sum()) == deficiency, (
                    f"Hall-set deficiency mismatch (source side): |S|={S.sum()} |N(S)|={N_S.sum()} "
                    f"deficiency={deficiency} dim={dim} label={label} checkpoint={checkpoint} k={k} idx={idx}")
                assert int(T.sum()) - int(M_T.sum()) == deficiency, (
                    f"Hall-set deficiency mismatch (target side): |T|={T.sum()} |N(T)|={M_T.sum()} "
                    f"deficiency={deficiency} dim={dim} label={label} checkpoint={checkpoint} k={k} idx={idx}")
                s_idx = np.nonzero(S)[0]
                s_missing = int((~mask[s_idx, sigma[s_idx]]).sum())
                t_idx = np.nonzero(T)[0]
                t_missing = int((~mask[sigma_inv[t_idx], t_idx]).sum())
                size_S, size_NS = int(S.sum()), int(N_S.sum())
                size_T, size_NT = int(T.sum()), int(M_T.sum())
            else:
                s_missing = t_missing = 0
                size_S = size_NS = size_T = size_NT = 0

            out_rows.append({
                "idx": idx, "k": k, "n": n,
                "matching_size": matching_size, "deficiency": deficiency, "infeasible": infeasible,
                "size_S": size_S, "size_N_S": size_NS, "size_S_over_n": size_S / n,
                "frac_S_missing_true_edge": (s_missing / size_S) if size_S > 0 else None,
                "size_T": size_T, "size_N_T": size_NT, "size_T_over_n": size_T / n,
                "frac_T_missing_true_edge": (t_missing / size_T) if size_T > 0 else None,
                "n_missing_true_edges": n_missing_true_edges,
            })

        out_path = os.path.join(PER_INSTANCE_DIR, f"{tag}_k{k}.csv")
        fields = list(out_rows[0].keys())
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in out_rows:
                w.writerow(r)
    return tag, None


def run_step_a():
    tasks = common.unique_base_tasks()
    print(f"step A: {len(tasks)} base tasks x {len(K_GRID)} k values", flush=True)
    n_workers = min(8, mp.cpu_count())
    errors = []
    with mp.Pool(n_workers) as pool:
        for tag, err in pool.imap_unordered(process_task, tasks):
            print(f"  done {tag}", flush=True)
            if err:
                errors.append((tag, err))
    if errors:
        raise RuntimeError(f"step A had {len(errors)} errors: {errors}")


def load_instance_csv(dim, label, checkpoint, k):
    tag = tag_base(dim, label, checkpoint)
    path = os.path.join(PER_INSTANCE_DIR, f"{tag}_k{k}.csv")
    if not os.path.exists(path):
        return None
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    rows.sort(key=lambda r: int(r["idx"]))
    return rows


def _safe_float(x):
    return float("nan") if x == "" else float(x)


def col(rows, field, cast=float):
    return np.array([cast(r[field]) for r in rows])


def _stats(vals):
    vals = np.asarray(vals, dtype=float)
    if vals.size == 0:
        return None, None, None, None
    return float(vals.mean()), float(np.median(vals)), float(np.percentile(vals, 90)), float(vals.max())


def build_summary(collapse):
    rows = []
    for dim in common.DIMS:
        for checkpoint in ("last_epoch", "best_val"):
            for method in ("baseline", "ranking"):
                labels = common.MAIN_TABLE[dim][method]
                available = [l for l in labels if load_instance_csv(dim, l, checkpoint, K_GRID[0]) is not None]
                if not available:
                    continue
                collapsed_labels = [l for l in available if collapse.get((dim, l, checkpoint)) is True]
                non_collapsed = [l for l in available if collapse.get((dim, l, checkpoint)) is False]
                for k in K_GRID:
                    data = [load_instance_csv(dim, l, checkpoint, k) for l in non_collapsed]
                    data = [d for d in data if d is not None]
                    if not data:
                        continue
                    infeasible_all = np.concatenate([col(d, "infeasible", lambda x: x == "True") for d in data])
                    frac_infeasible = float(infeasible_all.mean())
                    deficiency_all = np.concatenate([col(d, "deficiency") for d in data])
                    size_S_all = np.concatenate([col(d, "size_S") for d in data])
                    size_S_over_n_all = np.concatenate([col(d, "size_S_over_n") for d in data])
                    frac_S_missing_all = np.concatenate([
                        col(d, "frac_S_missing_true_edge", _safe_float) for d in data
                    ])
                    inf_mask = infeasible_all
                    def inf_stats(arr):
                        return _stats(arr[inf_mask])
                    def_mean, def_med, def_p90, def_max = inf_stats(deficiency_all)
                    S_mean, S_med, S_p90, S_max = inf_stats(size_S_all)
                    Sn_mean, Sn_med, Sn_p90, Sn_max = inf_stats(size_S_over_n_all)
                    frac_missing_vals = frac_S_missing_all[inf_mask]
                    frac_missing_vals = frac_missing_vals[~np.isnan(frac_missing_vals)] if frac_missing_vals.size else frac_missing_vals
                    mean_frac_missing = float(np.mean(frac_missing_vals)) if frac_missing_vals.size else None
                    rows.append({
                        "dim": dim, "method": method, "checkpoint": checkpoint, "k": k,
                        "n_used": len(non_collapsed), "n_collapsed": len(collapsed_labels),
                        "frac_infeasible": frac_infeasible,
                        "deficiency_mean": def_mean, "deficiency_median": def_med, "deficiency_p90": def_p90, "deficiency_max": def_max,
                        "size_S_mean": S_mean, "size_S_median": S_med, "size_S_p90": S_p90, "size_S_max": S_max,
                        "size_S_over_n_mean": Sn_mean, "size_S_over_n_median": Sn_med, "size_S_over_n_p90": Sn_p90, "size_S_over_n_max": Sn_max,
                        "mean_frac_S_missing_true_edge": mean_frac_missing,
                    })
        for method, label in (("u*_oracle", "u_star_oracle"), ("cost_only", "cost_only")):
            for k in K_GRID:
                d = load_instance_csv(dim, label, "n/a", k)
                if d is None:
                    continue
                infeasible_all = col(d, "infeasible", lambda x: x == "True")
                frac_infeasible = float(infeasible_all.mean())
                deficiency_all = col(d, "deficiency")
                size_S_all = col(d, "size_S")
                size_S_over_n_all = col(d, "size_S_over_n")
                frac_S_missing_all = col(d, "frac_S_missing_true_edge", _safe_float)
                inf_mask = infeasible_all.astype(bool)
                def_mean, def_med, def_p90, def_max = _stats(deficiency_all[inf_mask])
                S_mean, S_med, S_p90, S_max = _stats(size_S_all[inf_mask])
                Sn_mean, Sn_med, Sn_p90, Sn_max = _stats(size_S_over_n_all[inf_mask])
                frac_missing_vals = frac_S_missing_all[inf_mask]
                mean_frac_missing = float(np.nanmean(frac_missing_vals)) if frac_missing_vals.size else None
                rows.append({
                    "dim": dim, "method": method, "checkpoint": "n/a", "k": k,
                    "n_used": 1, "n_collapsed": 0,
                    "frac_infeasible": frac_infeasible,
                    "deficiency_mean": def_mean, "deficiency_median": def_med, "deficiency_p90": def_p90, "deficiency_max": def_max,
                    "size_S_mean": S_mean, "size_S_median": S_med, "size_S_p90": S_p90, "size_S_max": S_max,
                    "size_S_over_n_mean": Sn_mean, "size_S_over_n_median": Sn_med, "size_S_over_n_p90": Sn_p90, "size_S_over_n_max": Sn_max,
                    "mean_frac_S_missing_true_edge": mean_frac_missing,
                })
    return rows


def write_summary(rows):
    fields = list(rows[0].keys())
    with open(os.path.join(DIAG_DIR, "summary_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_report(rows):
    lines = ["# Diagnostic 2: Hall deficiency of the bidirectional top-k screen", ""]
    lines.append(
        "For k in {2, 5, 10, 20}: builds the bidirectional top-k candidate graph "
        "(`screen.build_sparse_graph`) and checks for a perfect matching "
        "(`scipy.sparse.csgraph.maximum_bipartite_matching`). When infeasible, finds "
        "a Hall-violating set S (sources) via alternating BFS from the unmatched "
        "sources, and the symmetric T (targets) from the unmatched targets. "
        "`|S| - |N(S)| == deficiency` and `|T| - |N(T)| == deficiency` are asserted "
        "(re-verified) for every infeasible instance, not assumed."
    )
    lines.append("")
    lines.append("## Summary table (summary_table.csv)")
    lines.append("")
    lines.append(
        "All stats below (deficiency, |S|, |S|/n, frac of S missing its true edge) "
        "are computed over the infeasible instances only, within each "
        "dim/method/checkpoint/k group (`n_used` non-collapsed seeds, pooled "
        "over seeds and all 600 test instances). `frac_infeasible` is over ALL "
        "instances (including feasible ones)."
    )
    lines.append("")
    lines.append("| dim | method | ckpt | k | n_used | frac infeasible | deficiency mean/med/p90/max | |S| mean/med/p90/max | |S|/n mean/med/p90/max | frac S missing true edge |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    def f1(v):
        return f"{v:.3f}" if v is not None else "--"
    def f0(v):
        return f"{v:.1f}" if v is not None else "--"
    for r in rows:
        lines.append(
            f"| {r['dim']} | {r['method']} | {r['checkpoint']} | {r['k']} | {r['n_used']} | "
            f"{f1(r['frac_infeasible'])} | "
            f"{f0(r['deficiency_mean'])}/{f0(r['deficiency_median'])}/{f0(r['deficiency_p90'])}/{f0(r['deficiency_max'])} | "
            f"{f0(r['size_S_mean'])}/{f0(r['size_S_median'])}/{f0(r['size_S_p90'])}/{f0(r['size_S_max'])} | "
            f"{f1(r['size_S_over_n_mean'])}/{f1(r['size_S_over_n_median'])}/{f1(r['size_S_over_n_p90'])}/{f1(r['size_S_over_n_max'])} | "
            f"{f1(r['mean_frac_S_missing_true_edge'])} |"
        )
    lines.append("")
    lines.append("## Known limitations")
    lines.append("")
    lines.append(
        "- Rows where `frac_infeasible == 0.0` have all deficiency/|S|/frac-missing "
        "columns as `--` (undefined: there are no infeasible instances to average "
        "over in that group), not zero.\n"
        "- The target-side (T, N(T)) numbers are computed and asserted per-instance "
        "(per_instance CSVs) but not separately tabulated in summary_table.csv, since "
        "by Konig's theorem |T| and |S| both satisfy the same deficiency identity and "
        "the task's headline asks (P3) are phrased in terms of S; per-instance T-side "
        "numbers are available in per_instance/*.csv for anyone who wants them.\n"
        "- `n_missing_true_edges` (total true edges absent from the graph, not "
        "restricted to S) is recorded per-instance but not aggregated into "
        "summary_table.csv."
    )
    with open(os.path.join(DIAG_DIR, "HALL_DEFICIENCY.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {os.path.join(DIAG_DIR, 'HALL_DEFICIENCY.md')}", flush=True)


def main():
    run_step_a()
    collapse = common.load_collapse_flags()
    rows = build_summary(collapse)
    write_summary(rows)
    write_report(rows)


if __name__ == "__main__":
    main()
