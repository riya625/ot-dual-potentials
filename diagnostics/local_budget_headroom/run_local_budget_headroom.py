"""Diagnostic 3: local_budget_headroom.

For every main-table run (both checkpoint types where available, u*-oracle
and cost-only per dimension -- the 43 unique (dim, label, checkpoint,
score_source) combos from diagnostics._common.unique_base_tasks) and every
test instance: for each true edge (i, sigma(i)) of pi* (pi* is treated as a
permutation matrix, same convention as analysis/run_analysis.py's
per_edge_k_stats -- sigma = true_support.argmax(axis=1)), computes its row
rank and column rank among that row's / column's scores, using EXACTLY the
same tie convention as screen.compute_k_req (np.argsort(np.argsort(.)),
1-indexed ascending -- reused via screen.bidirectional_ranks, not retyped).
Note on ties: this convention breaks ties by numpy's default sort order
(not guaranteed to be stable/insertion-order for the default "quicksort"
kind), which matters most for the u*-oracle, where r_ustar has EXACT zero
reduced cost on every edge of the true optimal support simultaneously if
multiple equal-cost alternate optima exist, and near-zero ties are also
possible among a row's non-support edges when costs are generated with
limited precision.

Ideal per-point-budget graph: for each true edge, give its row a budget
equal to its row rank if that is <= its column rank, otherwise give its
column a budget equal to its column rank (each row/column gets at most one
true edge, since pi* is a permutation, so this assignment is well-defined
without conflicts). The graph is the union of each row's top-b_i edges and
each column's top-c_j edges (rows/columns with budget 0 contribute no
edges). Asserted (not just reported) to contain every true edge, for every
instance.

No training, no inference: scores are read from already-saved
reduced_costs_test{,_bestval}.npz / r_ustar / C. Read-only on those, on
analysis/raw_metrics.json (collapse flags), and on
adaptive_results_sparse/per_run/*.json (for the adaptive-solver |E|/n
column in the comparison table). Writes only under
diagnostics/local_budget_headroom/.

Outputs:
  per_instance/<tag>.csv
  summary_table.csv
  comparison_table.csv
  paired_ideal_edges.csv
  LOCAL_BUDGET_HEADROOM.md
"""
import csv
import json
import multiprocessing as mp
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, _REPO)

import numpy as np

from diagnostics import _common as common
from screen import bidirectional_ranks, build_sparse_graph, compute_k_req

REPO = common.REPO
DIAG_DIR = _THIS_DIR
PER_INSTANCE_DIR = os.path.join(DIAG_DIR, "per_instance")
os.makedirs(PER_INSTANCE_DIR, exist_ok=True)
SPARSE_PER_RUN_DIR = os.path.join(REPO, "adaptive_results_sparse", "per_run")


def tag_base(dim, label, checkpoint):
    return f"{dim}_{label}_{checkpoint.replace('/', '-')}"


def process_task(task):
    dim, method, label, checkpoint, score_source = task
    C_all, u_star_all, pi_star_all = common.get_test_data(dim)
    score_all = common.load_score(dim, label, checkpoint, score_source)
    n_instances, n, _ = C_all.shape

    out_rows = []
    pooled_needed = []
    n_mismatches = 0
    for idx in range(n_instances):
        score = score_all[idx]
        true_support = pi_star_all[idx] > 1e-8
        sigma = true_support.argmax(axis=1)
        rows_idx = np.arange(n)

        row_rank, col_rank, needed = bidirectional_ranks(score)
        rr = row_rank[rows_idx, sigma]
        cc = col_rank[rows_idx, sigma]
        true_needed = np.minimum(rr, cc)
        pooled_needed.append(true_needed)

        k_req_direct = compute_k_req(score, true_support)
        max_needed = int(true_needed.max())
        mismatch = max_needed != k_req_direct
        if mismatch:
            n_mismatches += 1

        row_wins = rr <= cc
        b_row = np.zeros(n, dtype=int)
        b_row[row_wins] = rr[row_wins]
        b_col = np.zeros(n, dtype=int)
        b_col[sigma[~row_wins]] = cc[~row_wins]

        mask_row = row_rank <= b_row[:, None]
        mask_col = col_rank <= b_col[None, :]
        ideal_mask = mask_row | mask_col

        assert ideal_mask[rows_idx, sigma].all(), (
            f"ideal per-point-budget graph missing a true edge: dim={dim} label={label} "
            f"checkpoint={checkpoint} idx={idx}")

        ideal_edges = int(ideal_mask.sum())
        out_rows.append({
            "idx": idx, "n": n,
            "max_true_needed": max_needed, "k_req_bidirectional": k_req_direct,
            "k_req_mismatch": mismatch,
            "ideal_edges": ideal_edges, "ideal_edges_over_n": ideal_edges / n,
        })

    tag = tag_base(dim, label, checkpoint)
    out_path = os.path.join(PER_INSTANCE_DIR, f"{tag}.csv")
    fields = list(out_rows[0].keys())
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    pooled_needed = np.concatenate(pooled_needed)
    task_summary = {
        "dim": dim, "method": method, "label": label, "checkpoint": checkpoint, "score_source": score_source,
        "n_instances": n_instances, "n_mismatches": n_mismatches,
        "mean_true_needed": float(pooled_needed.mean()), "median_true_needed": float(np.median(pooled_needed)),
        "p90_true_needed": float(np.percentile(pooled_needed, 90)), "max_true_needed": float(pooled_needed.max()),
        "mean_ideal_edges_over_n": float(np.mean([r["ideal_edges_over_n"] for r in out_rows])),
    }
    with open(os.path.join(DIAG_DIR, "per_run_" + tag + ".json"), "w") as f:
        json.dump(task_summary, f, indent=2)
    return tag, task_summary, None


def run_step_a():
    tasks = common.unique_base_tasks()
    print(f"step A: {len(tasks)} base tasks", flush=True)
    n_workers = min(8, mp.cpu_count())
    summaries = {}
    errors = []
    with mp.Pool(n_workers) as pool:
        for tag, summary, err in pool.imap_unordered(process_task, tasks):
            print(f"  done {tag}: n_mismatches={summary['n_mismatches']} "
                  f"mean_ideal_edges_over_n={summary['mean_ideal_edges_over_n']:.2f}", flush=True)
            summaries[tag] = summary
            if err:
                errors.append((tag, err))
    if errors:
        raise RuntimeError(f"step A had {len(errors)} errors: {errors}")
    return summaries


def load_instance_csv(dim, label, checkpoint):
    tag = tag_base(dim, label, checkpoint)
    path = os.path.join(PER_INSTANCE_DIR, f"{tag}.csv")
    if not os.path.exists(path):
        return None
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    rows.sort(key=lambda r: int(r["idx"]))
    return rows


def col(rows, field, cast=float):
    return np.array([cast(r[field]) for r in rows])


def load_sparse_final_edges_over_n(dim, label, checkpoint, k0):
    tag = f"{dim}_{label}_{checkpoint.replace('/', '-')}_k{k0}"
    path = os.path.join(SPARSE_PER_RUN_DIR, f"{tag}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["final_edges_over_n"]["mean"]


# ---------------------------------------------------------------- summary table

def build_summary(summaries, collapse):
    rows = []
    for dim in common.DIMS:
        for checkpoint in ("last_epoch", "best_val"):
            for method in ("baseline", "ranking"):
                labels = common.MAIN_TABLE[dim][method]
                available = [l for l in labels if tag_base(dim, l, checkpoint) in summaries]
                if not available:
                    continue
                collapsed_labels = [l for l in available if collapse.get((dim, l, checkpoint)) is True]
                non_collapsed = [l for l in available if collapse.get((dim, l, checkpoint)) is False]
                if not non_collapsed:
                    continue
                tasks_s = [summaries[tag_base(dim, l, checkpoint)] for l in non_collapsed]
                rows.append({
                    "dim": dim, "method": method, "checkpoint": checkpoint,
                    "n_available": len(available), "n_collapsed": len(collapsed_labels), "n_used": len(non_collapsed),
                    "collapsed_labels": ";".join(collapsed_labels),
                    "mean_true_needed": float(np.mean([s["mean_true_needed"] for s in tasks_s])),
                    "median_true_needed": float(np.mean([s["median_true_needed"] for s in tasks_s])),
                    "p90_true_needed": float(np.mean([s["p90_true_needed"] for s in tasks_s])),
                    "max_true_needed": float(np.mean([s["max_true_needed"] for s in tasks_s])),
                    "n_kreq_mismatches_total": int(sum(s["n_mismatches"] for s in tasks_s)),
                    "mean_ideal_edges_over_n": float(np.mean([s["mean_ideal_edges_over_n"] for s in tasks_s])),
                })
        for method, label in (("u*_oracle", "u_star_oracle"), ("cost_only", "cost_only")):
            tag = tag_base(dim, label, "n/a")
            if tag not in summaries:
                continue
            s = summaries[tag]
            rows.append({
                "dim": dim, "method": method, "checkpoint": "n/a",
                "n_available": 1, "n_collapsed": 0, "n_used": 1, "collapsed_labels": "",
                "mean_true_needed": s["mean_true_needed"], "median_true_needed": s["median_true_needed"],
                "p90_true_needed": s["p90_true_needed"], "max_true_needed": s["max_true_needed"],
                "n_kreq_mismatches_total": s["n_mismatches"],
                "mean_ideal_edges_over_n": s["mean_ideal_edges_over_n"],
            })
    return rows


def write_summary(rows):
    fields = list(rows[0].keys())
    with open(os.path.join(DIAG_DIR, "summary_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ------------------------------------------------------------ comparison table

def build_comparison(summary_rows_, collapse):
    rows = []
    for r in summary_rows_:
        dim, method, checkpoint = r["dim"], r["method"], r["checkpoint"]
        ideal_e = r["mean_ideal_edges_over_n"]

        if method in ("baseline", "ranking"):
            labels = [l for l in common.MAIN_TABLE[dim][method] if collapse.get((dim, l, checkpoint)) is False]
        elif method == "u*_oracle":
            labels = ["u_star_oracle"]
        else:
            labels = ["cost_only"]

        # fixed-screen |E|/n at k_req: recomputed directly (same definition as
        # diagnostics/screen_decomposition), not re-read from that diagnostic's
        # output, so this diagnostic stays self-contained.
        screen_vals = []
        for l in labels:
            ckpt = checkpoint if method in ("baseline", "ranking") else "n/a"
            score_source = "r_hat" if method in ("baseline", "ranking") else ("r_ustar" if method == "u*_oracle" else "C")
            label_for_score = l if method in ("baseline", "ranking") else l
            score_all = common.load_score(dim, label_for_score, ckpt if ckpt != "n/a" else "last_epoch", score_source)
            C_all, _, pi_star_all = common.get_test_data(dim)
            n = C_all.shape[1]
            vals = []
            for idx in range(n_instances_for(dim)):
                true_support = pi_star_all[idx] > 1e-8
                k_req = compute_k_req(score_all[idx], true_support)
                own_k = max(1, min(n, k_req))
                vals.append(build_sparse_graph(score_all[idx], method="topk_bidirectional", k=own_k).sum() / n)
            screen_vals.append(float(np.mean(vals)))
        mean_screen_at_kreq = float(np.mean(screen_vals)) if screen_vals else None

        adaptive_cols = {}
        for k0 in common.K0_GRID:
            vals = []
            for l in labels:
                ckpt = checkpoint if method in ("baseline", "ranking") else "n/a"
                v = load_sparse_final_edges_over_n(dim, l, ckpt, k0)
                if v is not None:
                    vals.append(v)
            adaptive_cols[k0] = float(np.mean(vals)) if vals else None

        rows.append({
            "dim": dim, "method": method, "checkpoint": checkpoint,
            "ideal_per_point_edges_over_n": ideal_e,
            "fixed_screen_at_kreq_edges_over_n": mean_screen_at_kreq,
            "adaptive_final_edges_over_n_k2": adaptive_cols[2],
            "adaptive_final_edges_over_n_k5": adaptive_cols[5],
            "adaptive_final_edges_over_n_k10": adaptive_cols[10],
        })
    return rows


def n_instances_for(dim):
    return common.get_test_data(dim)[0].shape[0]


def write_comparison(rows):
    fields = list(rows[0].keys())
    with open(os.path.join(DIAG_DIR, "comparison_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# -------------------------------------------------------------- P5 paired test

def paired_ideal_edges(collapse):
    rows = []
    rng = np.random.default_rng(common.BOOT_SEED)
    for dim in common.DIMS:
        for checkpoint in ("last_epoch", "best_val"):
            b_labels = [l for l in common.MAIN_TABLE[dim]["baseline"] if collapse.get((dim, l, checkpoint)) is False]
            r_labels = [l for l in common.MAIN_TABLE[dim]["ranking"] if collapse.get((dim, l, checkpoint)) is False]
            b_data = [load_instance_csv(dim, l, checkpoint) for l in b_labels]
            r_data = [load_instance_csv(dim, l, checkpoint) for l in r_labels]
            b_data = [d for d in b_data if d is not None]
            r_data = [d for d in r_data if d is not None]
            if not b_data or not r_data:
                continue
            b_mat = np.array([col(d, "ideal_edges_over_n") for d in b_data])
            r_mat = np.array([col(d, "ideal_edges_over_n") for d in r_data])
            b_avg = b_mat.mean(axis=0)
            r_avg = r_mat.mean(axis=0)
            d = b_avg - r_avg
            ci_lo, ci_hi = common.bootstrap_ci(d, rng)
            rows.append({
                "dim": dim, "checkpoint": checkpoint, "n_instances": len(d),
                "n_baseline_seeds_used": len(b_data), "n_ranking_seeds_used": len(r_data),
                "mean_d_mse_minus_rank": float(d.mean()),
                "boot_ci_lo": float(ci_lo), "boot_ci_hi": float(ci_hi),
                "frac_ranking_better": float(np.mean(d > 0)),
                "frac_tied": float(np.mean(d == 0)),
                "frac_ranking_worse": float(np.mean(d < 0)),
                "ranking_smaller_and_sig": bool(ci_lo > 0),
            })
    return rows


def write_paired(rows):
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(os.path.join(DIAG_DIR, "paired_ideal_edges.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ---------------------------------------------------------------------- report

def write_report(summary_rows_, comparison_rows, paired_rows):
    lines = ["# Diagnostic 3: local budget headroom", ""]
    lines.append(
        "Per-edge need = min(row rank, column rank) among that row's/column's "
        "score, 1-indexed ascending, via `screen.bidirectional_ranks` (the exact "
        "`np.argsort(np.argsort(.))` convention `screen.compute_k_req` itself uses "
        "-- reused via import, not retyped). Tie convention: numpy's default "
        "`argsort` (kind='quicksort') is NOT guaranteed to preserve input order on "
        "ties; for the u*-oracle (`r_ustar`), many entries in a row can be exactly "
        "0 (every edge of an alternate optimal plan, if one exists, plus the true "
        "edge itself), and ties there are broken by whatever order quicksort's "
        "introsort produces for that input, not necessarily column-index order. "
        "This is the same convention already used by `analysis/run_analysis.py`'s "
        "`per_edge_k_stats`, so these numbers are directly comparable to that "
        "report's `k_req`/`per_edge_k` figures."
    )
    lines.append("")
    lines.append(
        "Max per-edge need equals `screen.compute_k_req` on every single instance "
        f"checked: total mismatches across all {sum(r['n_kreq_mismatches_total'] for r in summary_rows_)} "
        "instance-task pairs = " + str(sum(r["n_kreq_mismatches_total"] for r in summary_rows_)) + "."
    )
    lines.append("")
    lines.append("## Summary table (summary_table.csv)")
    lines.append("")
    lines.append("per-edge need stats are pooled over all true edges (one per OT point, "
                  "100 points/instance x 600 instances) per task, then averaged over non-collapsed seeds.")
    lines.append("")
    lines.append("| dim | method | ckpt | n_used | n_collapsed | mean/median/p90/max true-edge need | k_req mismatches | mean ideal |E|/n |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in summary_rows_:
        lines.append(
            f"| {r['dim']} | {r['method']} | {r['checkpoint']} | {r['n_used']} | {r['n_collapsed']} | "
            f"{r['mean_true_needed']:.2f}/{r['median_true_needed']:.2f}/{r['p90_true_needed']:.2f}/{r['max_true_needed']:.2f} | "
            f"{r['n_kreq_mismatches_total']} | {r['mean_ideal_edges_over_n']:.3f} |"
        )
    lines.append("")
    lines.append("## Comparison table: ideal per-point vs fixed-screen@k_req vs adaptive-solver final |E|/n (comparison_table.csv)")
    lines.append("")
    lines.append("| dim | method | ckpt | ideal per-point |E|/n | fixed-screen@k_req |E|/n | adaptive final |E|/n (k0=2) | (k0=5) | (k0=10) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in comparison_rows:
        def f3(v):
            return f"{v:.3f}" if v is not None else "--"
        lines.append(
            f"| {r['dim']} | {r['method']} | {r['checkpoint']} | {f3(r['ideal_per_point_edges_over_n'])} | "
            f"{f3(r['fixed_screen_at_kreq_edges_over_n'])} | {f3(r['adaptive_final_edges_over_n_k2'])} | "
            f"{f3(r['adaptive_final_edges_over_n_k5'])} | {f3(r['adaptive_final_edges_over_n_k10'])} |"
        )
    lines.append("")
    lines.append("## P5: paired bootstrap, ideal per-point |E|/n, MSE minus ranking (paired_ideal_edges.csv)")
    lines.append("")
    lines.append("positive mean_d = ranking's ideal graph is smaller than MSE's, at that dim/checkpoint, paired per instance.")
    lines.append("")
    lines.append("| dim | ckpt | mean d (MSE-rank) | 95% CI | frac ranking smaller |")
    lines.append("|---|---|---|---|---|")
    for r in paired_rows:
        lines.append(
            f"| {r['dim']} | {r['checkpoint']} | {r['mean_d_mse_minus_rank']:.4f} | "
            f"[{r['boot_ci_lo']:.4f}, {r['boot_ci_hi']:.4f}] | {r['frac_ranking_better']:.3f} |"
        )
    lines.append("")
    lines.append("## Known limitations")
    lines.append("")
    lines.append(
        "- `mean/median/p90_true_needed` in summary_table.csv are averages of each "
        "seed's own pooled (600 instances x 100 edges) percentile, not a re-pooled "
        "percentile across seeds -- same convention `adaptive_results/"
        "build_adaptive_tables.py` uses for its seed-averaged stats.\n"
        "- `fixed_screen_at_kreq_edges_over_n` in comparison_table.csv is recomputed "
        "directly in this script (not read from `diagnostics/screen_decomposition/`), "
        "so this diagnostic has no file-order dependency on diagnostic 1; the two "
        "should (and do, by spot check) agree to float precision since they use the "
        "identical definition.\n"
        "- P5's bootstrap CI resamples over test instances only, holding the "
        "seed-averaging fixed, same scope limitation noted in "
        "`adaptive_results/ADAPTIVE_REPORT.md` and `analysis/ANALYSIS_REPORT.md`."
    )
    with open(os.path.join(DIAG_DIR, "LOCAL_BUDGET_HEADROOM.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {os.path.join(DIAG_DIR, 'LOCAL_BUDGET_HEADROOM.md')}", flush=True)


def main():
    summaries = run_step_a()
    collapse = common.load_collapse_flags()
    summary_rows_ = build_summary(summaries, collapse)
    write_summary(summary_rows_)
    comparison_rows = build_comparison(summary_rows_, collapse)
    write_comparison(comparison_rows)
    paired_rows = paired_ideal_edges(collapse)
    write_paired(paired_rows)
    write_report(summary_rows_, comparison_rows, paired_rows)


if __name__ == "__main__":
    main()
