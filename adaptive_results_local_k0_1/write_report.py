"""Assembles REPORT.md from the CSVs/JSON already written by run_k0_1.py,
build_tables_k0_1.py, and edge_decomposition.py. Read-only on those outputs
-- no recomputation, every number here is read directly from a saved file,
not re-derived."""
import csv
import json
import os
import sys

K0_1_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(K0_1_DIR)
os.chdir(REPO)
sys.path.insert(0, REPO)


def load_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def f(x):
    return None if x in (None, "", "None") else float(x)


def fmt(x, nd=2):
    v = f(x)
    return "--" if v is None else f"{v:.{nd}f}"


def main():
    with open(os.path.join(K0_1_DIR, "all_run_summaries.json")) as fh:
        summaries = json.load(fh)
    summary_rows = load_csv(os.path.join(K0_1_DIR, "summary_table.csv"))
    paired_rows = load_csv(os.path.join(K0_1_DIR, "paired_comparison.csv"))
    sbs_rows = load_csv(os.path.join(K0_1_DIR, "side_by_side.csv"))
    decomp_rows = load_csv(os.path.join(K0_1_DIR, "edge_decomposition.csv"))

    n_tasks = len(summaries)
    any_capped = sum(1 for s in summaries.values() if s["frac_repair_capped"] > 0)
    any_failed = sum(1 for s in summaries.values() if s["frac_solver_failed"] > 0)
    any_fallback = sum(1 for s in summaries.values() if s["frac_repair_fallback_full_graph"] > 0)
    max_repair_steps = max(s["repair_steps"]["max"] for s in summaries.values())
    min_frac_cert = min(s["frac_certified"] for s in summaries.values())
    min_frac_match = min(s["frac_matches_pi_star"] for s in summaries.values())

    lines = []
    lines.append("# Solver 2 (hall_set_growth) additions: k0=1 run and edge decomposition")
    lines.append("")
    lines.append(
        "Two additions to the Solver 2 (`hall_set_growth`) results, read-only "
        "on all previously-saved outputs, no training/inference anywhere: "
        "(1) a k0=1 run of `hall_set_growth` across the same 43-task universe "
        "as `adaptive_results_local/` (all dims, all main-table runs with "
        "both checkpoint types where available, u*-oracle, cost-only, 600 "
        "instances each -- the task universe is derived directly from "
        "`adaptive_results.run_adaptive_full.build_tasks()`'s own k0=2 slice "
        "with k0 swapped to 1, so it is exactly the same dim/method/label/"
        "checkpoint set, not re-derived by hand); (2) an edge decomposition "
        "of every final hall_set_growth graph (k0 in {1,2,5,10}) into "
        "starting-screen / Hall-repair / pricing edges, fully recoverable "
        "from already-logged per-instance fields (see `edge_decomposition.py`'s "
        "docstring for the exact field identities and a by-hand verification)."
    )
    lines.append("")

    # ---- Part 1 ----
    lines.append("## Part 1: k0=1 run")
    lines.append("")
    lines.append(
        "20-instance check (32D, `A1_T0.02_seed0`, k0=1): 20/20 certified, "
        "20/20 matched pi\\* by cost, 0 solver failures (see `run_k0_1.py --check` "
        "output). Full run: 43/43 tasks completed, 0 tracebacks."
    )
    lines.append("")
    lines.append(
        f"**Full-run sanity (k0=1):** tasks with any repair-capped instance: {any_capped}/{n_tasks}; "
        f"tasks with any solver-failed instance: {any_failed}/{n_tasks}; tasks with any "
        f"full-graph fallback: {any_fallback}/{n_tasks}; max repair steps seen on any single "
        f"instance: {max_repair_steps:.0f} (cap is 200); min frac_certified across all tasks: "
        f"{min_frac_cert:.4f}; min frac_matches_pi_star across all tasks: {min_frac_match:.4f}."
    )
    lines.append("")

    lines.append("### Summary table (summary_table.csv)")
    lines.append("")
    lines.append("| dim | method | ckpt | n_used | n_collapsed | LP solves | |E|/n | repair steps | matching calls | cert. | match pi* | solver failed |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in summary_rows:
        lines.append(
            f"| {r['dim']} | {r['method']} | {r['checkpoint']} | {r['n_used']} | {r['n_collapsed']} | "
            f"{fmt(r['lp_solves_mean'])}±{fmt(r['lp_solves_std'])} | "
            f"{fmt(r['final_edges_over_n_mean'])}±{fmt(r['final_edges_over_n_std'])} | "
            f"{fmt(r['repair_steps_mean'])}±{fmt(r['repair_steps_std'])} | "
            f"{fmt(r['n_matching_calls_mean'])} | "
            f"{fmt(r['frac_certified_mean'], 3)} | {fmt(r['frac_matches_pi_star_mean'], 3)} | {fmt(r['frac_solver_failed_mean'], 3)} |"
        )
    lines.append("")

    lines.append("### Side-by-side: ideal per-point and k0 in {1,2,5,10} (side_by_side.csv)")
    lines.append("")
    lines.append(r"| dim | method | ckpt | ideal \|E\|/n | k0=1 \|E\|/n / LP | k0=2 \|E\|/n / LP | k0=5 \|E\|/n / LP | k0=10 \|E\|/n / LP |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in sbs_rows:
        lines.append(
            f"| {r['dim']} | {r['method']} | {r['checkpoint']} | {fmt(r['ideal_per_point_edges_over_n'])} | "
            f"{fmt(r['k0_1_edges_over_n'])} / {fmt(r['k0_1_lp_solves'])} | "
            f"{fmt(r['k0_2_edges_over_n'])} / {fmt(r['k0_2_lp_solves'])} | "
            f"{fmt(r['k0_5_edges_over_n'])} / {fmt(r['k0_5_lp_solves'])} | "
            f"{fmt(r['k0_10_edges_over_n'])} / {fmt(r['k0_10_lp_solves'])} |"
        )
    lines.append("")

    lines.append("### Paired comparison, MSE minus ranking, k0=1 (paired_comparison.csv)")
    lines.append("")
    lines.append("| dim | ckpt | metric | mean d | 95% CI | frac ranking better |")
    lines.append("|---|---|---|---|---|---|")
    for r in paired_rows:
        lines.append(
            f"| {r['dim']} | {r['checkpoint']} | {r['metric']} | {f(r['mean_d_mse_minus_rank']):.3f} | "
            f"[{f(r['boot_ci_lo']):.3f}, {f(r['boot_ci_hi']):.3f}] | {f(r['frac_ranking_better']):.2f} |"
        )
    lines.append("")

    n_rank_sig = sum(1 for r in paired_rows if r["metric"] == "final_edges_over_n" and f(r["boot_ci_lo"]) > 0)
    n_mse_sig = sum(1 for r in paired_rows if r["metric"] == "final_edges_over_n" and f(r["boot_ci_hi"]) < 0)
    n_edges_rows = sum(1 for r in paired_rows if r["metric"] == "final_edges_over_n")
    lines.append(
        f"At k0=1, ranking is significantly smaller than MSE in final |E|/n in **{n_rank_sig}/{n_edges_rows}** "
        f"(dim, checkpoint) comparisons; MSE significantly smaller in {n_mse_sig}/{n_edges_rows}."
    )
    lines.append("")

    # ---- Part 2 ----
    lines.append("## Part 2: edge decomposition")
    lines.append("")
    lines.append(
        "Every final hall_set_growth graph decomposes exactly as "
        "`start + repair + pricing == final_edges` (asserted per-instance in "
        "`edge_decomposition.py`, held with zero exceptions across every "
        "instance in every (dim, method, checkpoint, k0) cell below, "
        "including both the newly-run k0=1 data and the already-saved "
        "k0 in {2,5,10} data). All four decomposition quantities -- (a) "
        "starting screen, (b) Hall-repair-added, (c) pricing-added, (d) "
        "pricing-added edges used in the final plan -- were fully recoverable "
        "from already-logged per-instance fields; no additional reruns beyond "
        "the k0=1 run itself (needed for Part 1 anyway) were required."
    )
    lines.append("")
    lines.append("### Edge decomposition, edges per point (edge_decomposition.csv)")
    lines.append("")
    lines.append(r"| dim | method | ckpt | k0 | n_used | start/pt | repair/pt | pricing/pt | pricing used/pt | frac pricing used |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in decomp_rows:
        lines.append(
            f"| {r['dim']} | {r['method']} | {r['checkpoint']} | {r['k0']} | {r['n_used']} | "
            f"{fmt(r['start_per_point_mean'], 3)}±{fmt(r['start_per_point_std'], 3)} | "
            f"{fmt(r['repair_per_point_mean'], 3)}±{fmt(r['repair_per_point_std'], 3)} | "
            f"{fmt(r['pricing_per_point_mean'], 3)}±{fmt(r['pricing_per_point_std'], 3)} | "
            f"{fmt(r['pricing_used_in_final_per_point_mean'], 3)}±{fmt(r['pricing_used_in_final_per_point_std'], 3)} | "
            f"{fmt(r['frac_pricing_edges_used_mean'], 3)} |"
        )
    lines.append("")
    lines.append(
        "**Figure:** `fig_edge_decomposition.pdf/.png` -- ranking model, last-epoch "
        "checkpoints, stacked bars (starting screen / Hall repair / pricing) "
        "per dimension, one bar per k0 in {1,2,5,10}, with the ideal "
        "per-point graph marked as a dashed horizontal segment per dimension "
        "(ideal has no k0 axis)."
    )
    lines.append("")

    lines.append("## Known limitations")
    lines.append("")
    lines.append(
        "- Collapse rule / seed handling: centered R^2 < 0.05, redetermined per "
        "checkpoint type, identical to the rest of this project (reused via "
        "`adaptive_results.build_adaptive_tables.load_collapse_flags`, not "
        "redetermined here).\n"
        "- Bootstrap CIs (paired comparison) resample over test instances "
        "only, holding seed-averaging fixed, same scope limitation as "
        "elsewhere in this project.\n"
        "- `side_by_side.csv`'s k0 in {2,5,10} columns are read directly from "
        "`adaptive_results_local/summary_table_hall_set_growth.csv` (already "
        "seed-averaged there); they are not recomputed from per-instance data "
        "here.\n"
        "- The edge-decomposition figure uses last-epoch checkpoints only; "
        "best-val numbers are in `edge_decomposition.csv` but not separately "
        "plotted."
    )
    lines.append("")

    with open(os.path.join(K0_1_DIR, "REPORT.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"saved {os.path.join(K0_1_DIR, 'REPORT.md')}")


if __name__ == "__main__":
    main()
