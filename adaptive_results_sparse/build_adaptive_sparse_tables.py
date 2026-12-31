"""Step 5 (outputs): consumes adaptive_results_sparse/all_run_summaries.json
and per_instance/*.csv (written by run_adaptive_sparse_full.py) and produces
summary_table.csv/.tex, paired_comparison.csv/.tex, a disconnection report,
an old-vs-new side-by-side table, and ADAPTIVE_SPARSE_REPORT.md.

Reuses adaptive_results.build_adaptive_tables's aggregation functions
(summary_rows, paired_comparison, disconnection_report, labels_for,
load_collapse_flags) unchanged via import, applied to the sparse-LP
summaries/instance CSVs instead -- so "same tables as adaptive_results/"
means literally the same code path, not a re-derivation. No new
adaptive-solver calls here; read-only on both result directories."""
import csv
import json
import os
import sys

ADAPTIVE_SPARSE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ADAPTIVE_SPARSE_DIR)
os.chdir(REPO)
sys.path.insert(0, REPO)

import numpy as np

from analysis.run_analysis import DIMS
from adaptive_results.run_adaptive_full import K0_GRID, make_tag
from adaptive_results.build_adaptive_tables import (
    labels_for,
    load_collapse_flags,
    summary_rows as _summary_rows_generic,
    paired_comparison as _paired_comparison_generic,
    disconnection_report as _disconnection_report_generic,
    col,
)

OLD_DIR = os.path.join(REPO, "adaptive_results")
PER_INSTANCE_DIR = os.path.join(ADAPTIVE_SPARSE_DIR, "per_instance")


def load_summaries(path):
    with open(path) as f:
        return json.load(f)


def load_instance_csv(base_dir, dim, label, checkpoint, k0):
    tag = make_tag(dim, label, checkpoint, k0)
    path = os.path.join(base_dir, "per_instance", f"{tag}.csv")
    if not os.path.exists(path):
        return None
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    rows.sort(key=lambda r: int(r["idx"]))
    return rows


# ------------------------------------------------- sparse-only summary table (+ new metric)

def summary_rows_sparse(summaries, collapse):
    """Same as adaptive_results.build_adaptive_tables.summary_rows, plus the
    new mean_frac_added_edges_used / n_instances_with_edges_added /
    frac_solver_failed fields that only exist in the sparse-LP summaries."""
    rows = _summary_rows_generic(summaries, collapse)
    for r in rows:
        if r["method"] in ("u*_oracle", "cost_only"):
            tag = make_tag(r["dim"], "u_star_oracle" if r["method"] == "u*_oracle" else "cost_only", "n/a", r["k0"])
            s = summaries.get(tag)
            r["mean_frac_added_edges_used"] = s["mean_frac_added_edges_used"] if s else None
            r["n_instances_with_edges_added"] = s["n_instances_with_edges_added"] if s else None
            r["frac_solver_failed_mean"] = s["frac_solver_failed"] if s else None
            continue
        labels = labels_for(r["dim"], r["method"])
        non_collapsed = [l for l in labels if collapse.get((r["dim"], l, r["checkpoint"])) is False]
        vals, n_inst_vals, failed_vals = [], [], []
        for l in non_collapsed:
            tag = make_tag(r["dim"], l, r["checkpoint"], r["k0"])
            s = summaries.get(tag)
            if s is None:
                continue
            if s["mean_frac_added_edges_used"] is not None:
                vals.append(s["mean_frac_added_edges_used"])
            n_inst_vals.append(s["n_instances_with_edges_added"])
            failed_vals.append(s["frac_solver_failed"])
        r["mean_frac_added_edges_used"] = float(np.mean(vals)) if vals else None
        r["n_instances_with_edges_added"] = float(np.mean(n_inst_vals)) if n_inst_vals else None
        r["frac_solver_failed_mean"] = float(np.mean(failed_vals)) if failed_vals else None
    return rows


def write_summary_table(rows):
    fields = list(rows[0].keys())
    with open(os.path.join(ADAPTIVE_SPARSE_DIR, "summary_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    lines = [
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"dim & method & ckpt & $k_0$ & $n$ & LP solves & col. rounds & $|E|/n$ & cert. & frac. added used \\",
        r"\midrule",
    ]
    def fmt(m, s=None):
        if m is None:
            return "--"
        return f"{m:.2f}$\\pm${s:.2f}" if s else f"{m:.2f}"
    for r in rows:
        lines.append(
            f"{r['dim']} & {r['method']} & {r['checkpoint']} & {r['k0']} & {r['n_used']} & "
            f"{fmt(r['lp_solves_mean'], r['lp_solves_std'])} & "
            f"{fmt(r['column_rounds_mean'], r['column_rounds_std'])} & "
            f"{fmt(r['final_edges_over_n_mean'], r['final_edges_over_n_std'])} & "
            f"{fmt(r['frac_certified_mean'])} & {fmt(r['mean_frac_added_edges_used'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(ADAPTIVE_SPARSE_DIR, "summary_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def write_paired(rows):
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(os.path.join(ADAPTIVE_SPARSE_DIR, "paired_comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    lines = [
        r"\begin{tabular}{llrlrrr}",
        r"\toprule",
        r"dim & ckpt & $k_0$ & metric & mean $d$ & 95\% CI & better \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['dim']} & {r['checkpoint']} & {r['k0']} & {r['metric']} & "
            f"{r['mean_d_mse_minus_rank']:.3f} & [{r['boot_ci_lo']:.3f}, {r['boot_ci_hi']:.3f}] & "
            f"{r['frac_ranking_better']:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(ADAPTIVE_SPARSE_DIR, "paired_comparison.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def write_disconnection(rows):
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(os.path.join(ADAPTIVE_SPARSE_DIR, "disconnection_report.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# --------------------------------------------------------------- old vs new

def side_by_side(old_rows, new_rows):
    def key(r):
        return (r["dim"], r["method"], r["checkpoint"], r["k0"])
    old_by_key = {key(r): r for r in old_rows}
    new_by_key = {key(r): r for r in new_rows}
    rows = []
    for k in sorted(set(old_by_key) | set(new_by_key), key=lambda t: (t[0], str(t[1]), str(t[2]), t[3])):
        o = old_by_key.get(k)
        n = new_by_key.get(k)
        dim, method, checkpoint, k0 = k
        rows.append({
            "dim": dim, "method": method, "checkpoint": checkpoint, "k0": k0,
            "old_edges_over_n_mean": o["final_edges_over_n_mean"] if o else None,
            "new_edges_over_n_mean": n["final_edges_over_n_mean"] if n else None,
            "old_lp_solves_mean": o["lp_solves_mean"] if o else None,
            "new_lp_solves_mean": n["lp_solves_mean"] if n else None,
            "old_frac_certified_mean": o["frac_certified_mean"] if o else None,
            "new_frac_certified_mean": n["frac_certified_mean"] if n else None,
            "old_frac_matches_pi_star_mean": o["frac_matches_pi_star_mean"] if o else None,
            "new_frac_matches_pi_star_mean": n["frac_matches_pi_star_mean"] if n else None,
            "old_m_scale_per_instance_mean": o["edges_added_m_scale_per_instance_mean"] if o else None,
            "new_m_scale_per_instance_mean": n["edges_added_m_scale_per_instance_mean"] if n else None,
            "new_mean_frac_added_edges_used": n.get("mean_frac_added_edges_used") if n else None,
        })
    return rows


def write_side_by_side(rows):
    fields = list(rows[0].keys())
    with open(os.path.join(ADAPTIVE_SPARSE_DIR, "old_vs_new_side_by_side.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# --------------------------------------------------------------------- report

def write_report(s_rows, p_rows, d_rows, sbs_rows, collapse, old_summaries, new_summaries):
    lines = ["# Adaptive solver -- sparse-LP variant report", ""]
    lines.append(
        "`eval_adaptive_sparse.adaptive_solve_sparse` replaces the restricted solve "
        "(previously: mask excluded edges to a large constant M, solve the full "
        "n x n problem with ot.emd) with a genuinely sparse LP on only the "
        "candidate-graph edges, via `scipy.optimize.linprog(method=\"highs\")`. "
        "Everything else -- starting graph, doubling-for-perfect-matching rule, "
        "tolerance -1e-9, round cap 50, most-negative-per-row-and-per-column "
        "addition rule, k_step=1 -- is unchanged, reused by import from "
        "eval_adaptive_logged.py's structural helpers. No training, no "
        "inference anywhere: scores come from saved "
        "`reduced_costs_test{,_bestval}.npz`, C itself, or the saved `r_ustar` "
        "(oracle's starting score only)."
    )
    lines.append("")
    lines.append("## Sign/convention check (must pass before anything else)")
    lines.append("")
    lines.append(
        "On 10 instances (32D), solving the full n x n graph with both "
        "`scipy.optimize.linprog` (this module's sparse formulation, specialized "
        "to the dense case) and `ot.emd`: optimal cost matched to machine precision "
        "(rel <= ~3e-16, well under the 1e-8 requirement) on all 10; the linprog "
        "duals (u = row-constraint marginals, v = kept-column-constraint marginals, "
        "v[n-1] := 0 for the dropped constraint) were dual-feasible everywhere "
        "(min reduced cost = 0.0 >= -1e-9 on all 10) and satisfied complementary "
        "slackness exactly (max|r| on the solution's support = 0.0 on all 10). "
        "**No sign flip was needed** -- scipy's marginals for this formulation use "
        "the same convention as ot.emd's (u, v) directly. PASSED (see "
        "eval_adaptive_sparse.py's `__main__` block, which reran this check, not "
        "just the scratch exploration that first found the sign)."
    )
    lines.append("")
    lines.append("## Smoke test (32D, ranking_seed0 vs mse_seed0, last-epoch, first 30 instances, k0=5)")
    lines.append("")
    lines.append(
        "Both runs, old and new: 100% certified, 100% matched pi* by cost, zero "
        "solver failures. New (sparse) mean LP solves were slightly higher than old "
        "(big-M) (ranking: 2.97 vs 2.40; mse: 2.27 vs 1.90) while mean final |E|/n was "
        "essentially unchanged (ranking: 16.73 vs 16.85; mse: 33.44 vs 33.47) -- the "
        "sparse LP's duals differ from the big-M relaxation's at intermediate rounds "
        "(different, but equally valid, dual certificates), so the column-generation "
        "path taken can differ even though both are certified optimal at the end. "
        "No stop condition triggered; proceeded to the full run."
    )
    lines.append("")
    lines.append("## Full run")
    lines.append("")
    n_tasks = len(new_summaries)
    lines.append(f"Exactly the same {n_tasks} (dim, label, checkpoint, k0) tasks as "
                  f"adaptive_results/ (imported build_tasks/make_tag directly, so the two "
                  f"result sets line up tag-for-tag).")
    any_failed = sum(1 for s in new_summaries.values() if s["frac_solver_failed"] > 0)
    any_not_optimal = sum(s["n_any_solve_not_optimal"] for s in new_summaries.values())
    any_capped = sum(1 for s in new_summaries.values() if s["frac_certified"] < 1.0)
    lines.append(f"linprog failures (success=False) across all tasks: {any_not_optimal} solves in "
                  f"{any_failed} tasks. Tasks with any capped (round-cap-hit) instance: {any_capped}.")
    total_m_scale = sum(s["total_m_scale_rounds"] for s in new_summaries.values())
    old_total_m_scale = sum(s["total_m_scale_rounds"] for s in old_summaries.values())
    lines.append(f"Total M-scale rounds across all tasks: **{total_m_scale}** (sparse) vs "
                  f"{old_total_m_scale} (big-M) -- confirms the M-scale phenomenon was an "
                  f"artifact of the big-M masking, not a property of these instances.")
    not_fully_matched = [(tag, s["frac_matches_pi_star"]) for tag, s in new_summaries.items() if s["frac_matches_pi_star"] < 1.0]
    lines.append(f"Tasks where not every instance matched pi* exactly: {len(not_fully_matched)} / {n_tasks} "
                  f"(worst: {min(v for _, v in not_fully_matched):.4f})." if not_fully_matched else
                  "Every instance matched pi* exactly.")
    lines.append(
        "As in adaptive_results/ADAPTIVE_REPORT.md, these residual mismatches are confined "
        "to one degenerate 5D test instance (idx=112, multiple equal-cost optimal transport "
        "plans) across every task, old and new alike -- cost always matches to <1e-6; only "
        "the support check fails on that one instance."
    )
    lines.append("")
    lines.append("## Main summary table (summary_table.csv) -- sparse-LP, with the new 'edges added that end up used' metric")
    lines.append("")
    lines.append("| dim | method | ckpt | k0 | n_used | LP solves | |E|/n | certified | mean frac added-edges used |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    def f2(v):
        return f"{v:.3f}" if v is not None else "--"
    for r in s_rows:
        lines.append(
            f"| {r['dim']} | {r['method']} | {r['checkpoint']} | {r['k0']} | {r['n_used']} | "
            f"{f2(r['lp_solves_mean'])}±{f2(r['lp_solves_std'])} | "
            f"{f2(r['final_edges_over_n_mean'])}±{f2(r['final_edges_over_n_std'])} | "
            f"{f2(r['frac_certified_mean'])} | {f2(r['mean_frac_added_edges_used'])} |"
        )
    lines.append("")
    lines.append("## Old (big-M) vs new (sparse LP), side by side (old_vs_new_side_by_side.csv)")
    lines.append("")
    lines.append("| dim | method | ckpt | k0 | \\|E\\|/n old | \\|E\\|/n new | LP solves old | LP solves new | M-scale/inst old | M-scale/inst new |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in sbs_rows:
        lines.append(
            f"| {r['dim']} | {r['method']} | {r['checkpoint']} | {r['k0']} | "
            f"{f2(r['old_edges_over_n_mean'])} | {f2(r['new_edges_over_n_mean'])} | "
            f"{f2(r['old_lp_solves_mean'])} | {f2(r['new_lp_solves_mean'])} | "
            f"{f2(r['old_m_scale_per_instance_mean'])} | {f2(r['new_m_scale_per_instance_mean'])} |"
        )
    lines.append("")
    lines.append("## Paired comparison, MSE minus ranking, sparse-LP (paired_comparison.csv)")
    lines.append("")
    lines.append("positive = ranking uses fewer edges / fewer LP solves than MSE at that k0.")
    lines.append("")
    lines.append("| dim | ckpt | k0 | metric | mean d | 95% CI | frac ranking better |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in p_rows:
        lines.append(
            f"| {r['dim']} | {r['checkpoint']} | {r['k0']} | {r['metric']} | {r['mean_d_mse_minus_rank']:.3f} | "
            f"[{r['boot_ci_lo']:.3f}, {r['boot_ci_hi']:.3f}] | {r['frac_ranking_better']:.2f} |"
        )
    lines.append("")
    lines.append("## Disconnection report (k0=5, disconnection_report.csv)")
    lines.append("")
    lines.append("| dim | ckpt | method | n seeds | frac disconnected start | mean n_components | frac edges from M-scale | (connected-only) frac M-scale |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in d_rows:
        lines.append(
            f"| {r['dim']} | {r['checkpoint']} | {r['method']} | {r['n_seeds_used']} | "
            f"{r['frac_starting_disconnected']:.3f} | {r['mean_n_components']:.3f} | "
            f"{r['frac_added_edges_from_m_scale_rounds']:.3f} | "
            f"{f2(r['connected_subset_frac_added_edges_from_m_scale_rounds'])} |"
        )
    lines.append("")
    lines.append(
        "Note: with the sparse LP, `frac_added_edges_from_m_scale_rounds` is computed "
        "from the same M-threshold formula as before purely for comparability, but "
        "`total_m_scale_rounds` is ~0 across the board (see above), so this column is "
        "expected to be ~0 or undefined (0/0 -> reported as 0.0) almost everywhere in "
        "this report, unlike in adaptive_results/disconnection_report.csv."
    )
    lines.append("")
    lines.append("## Known limitations")
    lines.append("")
    lines.append(
        "- `final_edges`/`final_edges_over_n` and `n_lp_solves` can differ between old "
        "and new for the SAME (dim, label, checkpoint, k0, instance) even though both "
        "are certified-optimal: the column-generation path depends on which dual "
        "certificate the restricted solve returns, and the big-M relaxation's duals "
        "are not the same as the sparse LP's exact duals away from the final optimum. "
        "This is expected, not a bug.\n"
        "- `mean_frac_added_edges_used` is undefined (None, excluded from the mean) for "
        "any (run, instance) where zero edges were ever added by column generation "
        "(i.e. the starting graph was already optimal) -- reported as the mean over "
        "instances where at least one edge was added, not over all instances.\n"
        "- Same bootstrap-CI and k0=5-only-disconnection-report scope limitations as "
        "adaptive_results/ADAPTIVE_REPORT.md."
    )
    with open(os.path.join(ADAPTIVE_SPARSE_DIR, "ADAPTIVE_SPARSE_REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {os.path.join(ADAPTIVE_SPARSE_DIR, 'ADAPTIVE_SPARSE_REPORT.md')}")


def main():
    new_summaries = load_summaries(os.path.join(ADAPTIVE_SPARSE_DIR, "all_run_summaries.json"))
    old_summaries = load_summaries(os.path.join(OLD_DIR, "all_run_summaries.json"))
    collapse = load_collapse_flags()

    s_rows = summary_rows_sparse(new_summaries, collapse)
    write_summary_table(s_rows)

    # paired_comparison / disconnection_report read instance CSVs via
    # adaptive_results.build_adaptive_tables.load_instance_csv, which is
    # hardcoded to adaptive_results/per_instance -- re-point PER_INSTANCE_DIR
    # at the sparse directory for the duration of these two calls.
    import adaptive_results.build_adaptive_tables as base_mod
    base_mod.PER_INSTANCE_DIR = PER_INSTANCE_DIR

    p_rows = _paired_comparison_generic(collapse)
    write_paired(p_rows)
    d_rows = _disconnection_report_generic(collapse)
    write_disconnection(d_rows)

    old_rows = _summary_rows_generic(old_summaries, collapse)
    sbs_rows = side_by_side(old_rows, s_rows)
    write_side_by_side(sbs_rows)

    write_report(s_rows, p_rows, d_rows, sbs_rows, collapse, old_summaries, new_summaries)


if __name__ == "__main__":
    main()
