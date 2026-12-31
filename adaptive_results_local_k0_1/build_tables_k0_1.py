"""Part 1 outputs: consumes adaptive_results_local_k0_1/all_run_summaries.json
and per_instance/*.csv (written by run_k0_1.py, hall_set_growth variant,
k0=1 only) and produces summary_table.csv/.tex, paired_comparison.csv/.tex,
and side_by_side.csv (k0=1 joined, read-only, against
adaptive_results_local/summary_table_hall_set_growth.csv's existing k0 in
{2,5,10} rows and diagnostics/local_budget_headroom/comparison_table.csv's
ideal per-point rows). No new adaptive-solver calls here -- aggregation
only, same collapse rule as the rest of this project (centered R^2 < 0.05,
redetermined per checkpoint type), reused via import."""
import csv
import json
import os
import sys

K0_1_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(K0_1_DIR)
os.chdir(REPO)
sys.path.insert(0, REPO)

import numpy as np

from adaptive_results.build_adaptive_tables import (
    BOOT_SEED,
    bootstrap_ci,
    load_collapse_flags,
)
from adaptive_results.run_adaptive_full import make_tag
from analysis.run_analysis import DIMS, MAIN_TABLE

VARIANT = "hall_set_growth"
K0 = 1
K0_GRID_EXISTING = (2, 5, 10)  # already run, in adaptive_results_local/

PER_INSTANCE_DIR = os.path.join(K0_1_DIR, "per_instance")
EXISTING_SUMMARY_CSV = os.path.join(REPO, "adaptive_results_local", "summary_table_hall_set_growth.csv")
IDEAL_TABLE_CSV = os.path.join(REPO, "diagnostics", "local_budget_headroom", "comparison_table.csv")


def load_summaries():
    with open(os.path.join(K0_1_DIR, "all_run_summaries.json")) as f:
        return json.load(f)


def labels_for(dim, method):
    return MAIN_TABLE[dim][method]


def load_instance_csv(dim, label, checkpoint, k0):
    tag = make_tag(dim, label, checkpoint, k0)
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


def load_existing_summary_table():
    """Read-only: adaptive_results_local/summary_table_hall_set_growth.csv,
    keyed by (dim, method, checkpoint, k0)."""
    rows = {}
    with open(EXISTING_SUMMARY_CSV) as f:
        for r in csv.DictReader(f):
            key = (int(r["dim"]), r["method"], r["checkpoint"], int(r["k0"]))
            rows[key] = r
    return rows


def load_ideal_table():
    rows = {}
    with open(IDEAL_TABLE_CSV) as f:
        for r in csv.DictReader(f):
            key = (int(r["dim"]), r["method"], r["checkpoint"])
            rows[key] = r
    return rows


# --------------------------------------------------------------- summary table

def summary_rows(summaries, collapse):
    rows = []
    for dim in DIMS:
        for checkpoint in ("last_epoch", "best_val"):
            for method in ("baseline", "ranking"):
                labels = labels_for(dim, method)
                available = [l for l in labels if make_tag(dim, l, checkpoint, K0) in summaries]
                if not available:
                    continue
                collapsed_labels = [l for l in available if collapse.get((dim, l, checkpoint)) is True]
                non_collapsed = [l for l in available if collapse.get((dim, l, checkpoint)) is False]

                def seed_stat(field_path):
                    vals = []
                    for l in non_collapsed:
                        tag = make_tag(dim, l, checkpoint, K0)
                        s = summaries.get(tag)
                        if s is None:
                            continue
                        v = s
                        for key in field_path:
                            v = v[key]
                        vals.append(v)
                    return (float(np.mean(vals)), float(np.std(vals))) if vals else (None, None)

                lp_m, lp_s = seed_stat(["n_lp_solves", "mean"])
                cr_m, cr_s = seed_stat(["column_rounds", "mean"])
                ed_m, ed_s = seed_stat(["final_edges_over_n", "mean"])
                cert_m, cert_s = seed_stat(["frac_certified"])
                match_m, match_s = seed_stat(["frac_matches_pi_star"])
                failed_m, failed_s = seed_stat(["frac_solver_failed"])
                rs_m, rs_s = seed_stat(["repair_steps", "mean"])
                ar_m, ar_s = seed_stat(["edges_added_repair", "mean"])
                mc_m, mc_s = seed_stat(["n_matching_calls", "mean"])
                cap_m, cap_s = seed_stat(["frac_repair_capped"])
                fb_m, fb_s = seed_stat(["frac_repair_fallback_full_graph"])
                wt_m, wt_s = seed_stat(["wall_time_sec", "mean"])

                rows.append({
                    "variant": VARIANT, "dim": dim, "method": method, "checkpoint": checkpoint, "k0": K0,
                    "n_available": len(available), "n_collapsed": len(collapsed_labels), "n_used": len(non_collapsed),
                    "collapsed_labels": ";".join(collapsed_labels),
                    "lp_solves_mean": lp_m, "lp_solves_std": lp_s,
                    "column_rounds_mean": cr_m, "column_rounds_std": cr_s,
                    "final_edges_over_n_mean": ed_m, "final_edges_over_n_std": ed_s,
                    "frac_certified_mean": cert_m, "frac_certified_std": cert_s,
                    "frac_matches_pi_star_mean": match_m, "frac_matches_pi_star_std": match_s,
                    "frac_solver_failed_mean": failed_m, "frac_solver_failed_std": failed_s,
                    "repair_steps_mean": rs_m, "repair_steps_std": rs_s,
                    "edges_added_repair_mean": ar_m, "edges_added_repair_std": ar_s,
                    "n_matching_calls_mean": mc_m, "n_matching_calls_std": mc_s,
                    "frac_repair_capped_mean": cap_m, "frac_repair_fallback_full_graph_mean": fb_m,
                    "wall_time_sec_mean": wt_m, "wall_time_sec_std": wt_s,
                })
        for method, label in (("u*_oracle", "u_star_oracle"), ("cost_only", "cost_only")):
            tag = make_tag(dim, label, "n/a", K0)
            s = summaries.get(tag)
            if s is None:
                continue
            rows.append({
                "variant": VARIANT, "dim": dim, "method": method, "checkpoint": "n/a", "k0": K0,
                "n_available": 1, "n_collapsed": 0, "n_used": 1, "collapsed_labels": "",
                "lp_solves_mean": s["n_lp_solves"]["mean"], "lp_solves_std": 0.0,
                "column_rounds_mean": s["column_rounds"]["mean"], "column_rounds_std": 0.0,
                "final_edges_over_n_mean": s["final_edges_over_n"]["mean"], "final_edges_over_n_std": 0.0,
                "frac_certified_mean": s["frac_certified"], "frac_certified_std": 0.0,
                "frac_matches_pi_star_mean": s["frac_matches_pi_star"], "frac_matches_pi_star_std": 0.0,
                "frac_solver_failed_mean": s["frac_solver_failed"], "frac_solver_failed_std": 0.0,
                "repair_steps_mean": s["repair_steps"]["mean"], "repair_steps_std": 0.0,
                "edges_added_repair_mean": s["edges_added_repair"]["mean"], "edges_added_repair_std": 0.0,
                "n_matching_calls_mean": s["n_matching_calls"]["mean"], "n_matching_calls_std": 0.0,
                "frac_repair_capped_mean": s["frac_repair_capped"], "frac_repair_fallback_full_graph_mean": s["frac_repair_fallback_full_graph"],
                "wall_time_sec_mean": s["wall_time_sec"]["mean"], "wall_time_sec_std": 0.0,
            })
    return rows


def write_summary(rows):
    fields = list(rows[0].keys())
    csv_path = os.path.join(K0_1_DIR, "summary_table.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    def fmt(m, s=None):
        if m is None:
            return "--"
        return f"{m:.2f}$\\pm${s:.2f}" if s else f"{m:.2f}"

    lines = [
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"dim & method & ckpt & $n$ & LP solves & col. rounds & $|E|/n$ & repair steps & matching calls \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['dim']} & {r['method']} & {r['checkpoint']} & {r['n_used']} & "
            f"{fmt(r['lp_solves_mean'], r['lp_solves_std'])} & "
            f"{fmt(r['column_rounds_mean'], r['column_rounds_std'])} & "
            f"{fmt(r['final_edges_over_n_mean'], r['final_edges_over_n_std'])} & "
            f"{fmt(r['repair_steps_mean'], r['repair_steps_std'])} & "
            f"{fmt(r['n_matching_calls_mean'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(K0_1_DIR, "summary_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ------------------------------------------------------------- paired comparison

def paired_comparison(collapse):
    rows = []
    rng = np.random.default_rng(BOOT_SEED)
    for dim in DIMS:
        for checkpoint in ("last_epoch", "best_val"):
            b_labels = [l for l in labels_for(dim, "baseline") if collapse.get((dim, l, checkpoint)) is False]
            r_labels = [l for l in labels_for(dim, "ranking") if collapse.get((dim, l, checkpoint)) is False]
            b_data = [load_instance_csv(dim, l, checkpoint, K0) for l in b_labels]
            r_data = [load_instance_csv(dim, l, checkpoint, K0) for l in r_labels]
            b_data = [d for d in b_data if d is not None]
            r_data = [d for d in r_data if d is not None]
            if not b_data or not r_data:
                continue
            for metric in ("final_edges_over_n", "n_lp_solves"):
                b_mat = np.array([col(d, metric) for d in b_data])
                r_mat = np.array([col(d, metric) for d in r_data])
                b_avg = b_mat.mean(axis=0)
                r_avg = r_mat.mean(axis=0)
                d = b_avg - r_avg
                ci_lo, ci_hi = bootstrap_ci(d, rng)
                rows.append({
                    "variant": VARIANT, "dim": dim, "checkpoint": checkpoint, "k0": K0, "metric": metric,
                    "n_instances": len(d), "n_baseline_seeds_used": len(b_data), "n_ranking_seeds_used": len(r_data),
                    "mean_d_mse_minus_rank": float(d.mean()),
                    "boot_ci_lo": float(ci_lo), "boot_ci_hi": float(ci_hi),
                    "frac_ranking_better": float(np.mean(d > 0)),
                    "frac_tied": float(np.mean(d == 0)),
                    "frac_ranking_worse": float(np.mean(d < 0)),
                })
    return rows


def write_paired(rows):
    fields = list(rows[0].keys())
    with open(os.path.join(K0_1_DIR, "paired_comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    lines = [
        r"\begin{tabular}{llrlrrr}",
        r"\toprule",
        r"dim & ckpt & metric & mean $d$ & 95\% CI & frac. ranking better \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['dim']} & {r['checkpoint']} & {r['metric']} & {r['mean_d_mse_minus_rank']:.3f} & "
            f"[{r['boot_ci_lo']:.3f}, {r['boot_ci_hi']:.3f}] & {r['frac_ranking_better']:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(K0_1_DIR, "paired_comparison.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------- side-by-side

def side_by_side(collapse, existing_summary, ideal_table):
    rows = []
    for dim in DIMS:
        for checkpoint in ("last_epoch", "best_val"):
            for method in ("baseline", "ranking", "u*_oracle", "cost_only"):
                if method in ("baseline", "ranking"):
                    labels = [l for l in labels_for(dim, method) if collapse.get((dim, l, checkpoint)) is False]
                    ckpt_for_ideal = checkpoint
                    ckpt_for_k0_1_tag = checkpoint
                else:
                    if checkpoint != "last_epoch":
                        continue  # oracle/cost_only have no checkpoint axis -- report once
                    labels = ["u_star_oracle"] if method == "u*_oracle" else ["cost_only"]
                    ckpt_for_ideal = "n/a"
                    ckpt_for_k0_1_tag = "n/a"
                if not labels:
                    continue

                ideal_row = ideal_table.get((dim, method, ckpt_for_ideal))
                ideal_e = float(ideal_row["ideal_per_point_edges_over_n"]) if ideal_row else None

                def mean_over_labels_k0_1(field):
                    vals = []
                    for l in labels:
                        d = load_instance_csv(dim, l, ckpt_for_k0_1_tag, K0)
                        if d is not None:
                            vals.append(float(col(d, field).mean()))
                    return float(np.mean(vals)) if vals else None

                row = {
                    "dim": dim, "method": method, "checkpoint": checkpoint,
                    "ideal_per_point_edges_over_n": ideal_e,
                    "k0_1_edges_over_n": mean_over_labels_k0_1("final_edges_over_n"),
                    "k0_1_lp_solves": mean_over_labels_k0_1("n_lp_solves"),
                }
                for k0 in K0_GRID_EXISTING:
                    existing_ckpt = checkpoint if method in ("baseline", "ranking") else "n/a"
                    r = existing_summary.get((dim, method, existing_ckpt, k0))
                    row[f"k0_{k0}_edges_over_n"] = float(r["final_edges_over_n_mean"]) if (r and r["final_edges_over_n_mean"] not in (None, "")) else None
                    row[f"k0_{k0}_lp_solves"] = float(r["lp_solves_mean"]) if (r and r["lp_solves_mean"] not in (None, "")) else None
                rows.append(row)
    return rows


def write_side_by_side(rows):
    fields = list(rows[0].keys())
    with open(os.path.join(K0_1_DIR, "side_by_side.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    summaries = load_summaries()
    collapse = load_collapse_flags()
    existing_summary = load_existing_summary_table()
    ideal_table = load_ideal_table()

    rows = summary_rows(summaries, collapse)
    write_summary(rows)

    paired_rows = paired_comparison(collapse)
    write_paired(paired_rows)

    sbs_rows = side_by_side(collapse, existing_summary, ideal_table)
    write_side_by_side(sbs_rows)

    print(f"saved {os.path.join(K0_1_DIR, 'summary_table.csv')}")
    print(f"saved {os.path.join(K0_1_DIR, 'paired_comparison.csv')}")
    print(f"saved {os.path.join(K0_1_DIR, 'side_by_side.csv')}")


if __name__ == "__main__":
    main()
