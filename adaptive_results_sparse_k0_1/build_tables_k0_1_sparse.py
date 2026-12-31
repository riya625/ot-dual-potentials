"""Builds summary_table.csv/.tex and paired_comparison.csv/.tex for the
Solver 1 (sparse global doubling) k0=1 run, same table formats as
adaptive_results_sparse/ (reusing the same aggregation pattern, adapted for
a single fixed k0 instead of K0_GRID=[2,5,10]). No new solver calls --
aggregation only. Collapse rule: centered R^2 < 0.05, redetermined per
checkpoint type, reused via import (same as everywhere else in this
project)."""
import csv
import json
import os
import sys

K0_1_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(K0_1_DIR)
os.chdir(REPO)
sys.path.insert(0, REPO)

import numpy as np

from adaptive_results.build_adaptive_tables import BOOT_SEED, bootstrap_ci, load_collapse_flags
from adaptive_results.run_adaptive_full import make_tag
from analysis.run_analysis import DIMS, MAIN_TABLE

K0 = 1
PER_INSTANCE_DIR = os.path.join(K0_1_DIR, "per_instance")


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
                        s = summaries.get(make_tag(dim, l, checkpoint, K0))
                        if s is None:
                            continue
                        v = s
                        for key in field_path:
                            v = v[key]
                        vals.append(v)
                    return (float(np.mean(vals)), float(np.std(vals))) if vals else (None, None)

                lp_m, lp_s = seed_stat(["n_lp_solves", "mean"])
                db_m, db_s = seed_stat(["doubling_steps", "mean"])
                cr_m, cr_s = seed_stat(["column_rounds", "mean"])
                ed_m, ed_s = seed_stat(["final_edges_over_n", "mean"])
                cert_m, cert_s = seed_stat(["frac_certified"])
                match_m, match_s = seed_stat(["frac_matches_pi_star"])
                failed_m, failed_s = seed_stat(["frac_solver_failed"])

                n_inst_vals, failed_vals, frac_vals = [], [], []
                for l in non_collapsed:
                    s = summaries.get(make_tag(dim, l, checkpoint, K0))
                    if s is None:
                        continue
                    if s["mean_frac_added_edges_used"] is not None:
                        frac_vals.append(s["mean_frac_added_edges_used"])
                    n_inst_vals.append(s["n_instances_with_edges_added"])

                rows.append({
                    "dim": dim, "method": method, "checkpoint": checkpoint, "k0": K0,
                    "n_available": len(available), "n_collapsed": len(collapsed_labels), "n_used": len(non_collapsed),
                    "collapsed_labels": ";".join(collapsed_labels),
                    "lp_solves_mean": lp_m, "lp_solves_std": lp_s,
                    "doubling_steps_mean": db_m, "doubling_steps_std": db_s,
                    "column_rounds_mean": cr_m, "column_rounds_std": cr_s,
                    "final_edges_over_n_mean": ed_m, "final_edges_over_n_std": ed_s,
                    "frac_certified_mean": cert_m, "frac_certified_std": cert_s,
                    "frac_matches_pi_star_mean": match_m, "frac_matches_pi_star_std": match_s,
                    "frac_solver_failed_mean": failed_m, "frac_solver_failed_std": failed_s,
                    "mean_frac_added_edges_used": float(np.mean(frac_vals)) if frac_vals else None,
                    "n_instances_with_edges_added": float(np.mean(n_inst_vals)) if n_inst_vals else None,
                })
        for method, label in (("u*_oracle", "u_star_oracle"), ("cost_only", "cost_only")):
            tag = make_tag(dim, label, "n/a", K0)
            s = summaries.get(tag)
            if s is None:
                continue
            rows.append({
                "dim": dim, "method": method, "checkpoint": "n/a", "k0": K0,
                "n_available": 1, "n_collapsed": 0, "n_used": 1, "collapsed_labels": "",
                "lp_solves_mean": s["n_lp_solves"]["mean"], "lp_solves_std": 0.0,
                "doubling_steps_mean": s["doubling_steps"]["mean"], "doubling_steps_std": 0.0,
                "column_rounds_mean": s["column_rounds"]["mean"], "column_rounds_std": 0.0,
                "final_edges_over_n_mean": s["final_edges_over_n"]["mean"], "final_edges_over_n_std": 0.0,
                "frac_certified_mean": s["frac_certified"], "frac_certified_std": 0.0,
                "frac_matches_pi_star_mean": s["frac_matches_pi_star"], "frac_matches_pi_star_std": 0.0,
                "frac_solver_failed_mean": s["frac_solver_failed"], "frac_solver_failed_std": 0.0,
                "mean_frac_added_edges_used": s["mean_frac_added_edges_used"],
                "n_instances_with_edges_added": s["n_instances_with_edges_added"],
            })
    return rows


def write_summary(rows):
    fields = list(rows[0].keys())
    with open(os.path.join(K0_1_DIR, "summary_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    def fmt(m, s=None):
        if m is None:
            return "--"
        return f"{m:.2f}$\\pm${s:.2f}" if s else f"{m:.2f}"

    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"dim & method & ckpt & $n$ & LP solves & col. rounds & $|E|/n$ \\", r"\midrule"]
    for r in rows:
        lines.append(
            f"{r['dim']} & {r['method']} & {r['checkpoint']} & {r['n_used']} & "
            f"{fmt(r['lp_solves_mean'], r['lp_solves_std'])} & "
            f"{fmt(r['column_rounds_mean'], r['column_rounds_std'])} & "
            f"{fmt(r['final_edges_over_n_mean'], r['final_edges_over_n_std'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(K0_1_DIR, "summary_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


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
                    "dim": dim, "checkpoint": checkpoint, "k0": K0, "metric": metric,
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
    lines = [r"\begin{tabular}{llrlrrr}", r"\toprule",
             r"dim & ckpt & metric & mean $d$ & 95\% CI & frac. ranking better \\", r"\midrule"]
    for r in rows:
        lines.append(
            f"{r['dim']} & {r['checkpoint']} & {r['metric']} & {r['mean_d_mse_minus_rank']:.3f} & "
            f"[{r['boot_ci_lo']:.3f}, {r['boot_ci_hi']:.3f}] & {r['frac_ranking_better']:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(K0_1_DIR, "paired_comparison.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    summaries = load_summaries()
    collapse = load_collapse_flags()
    rows = summary_rows(summaries, collapse)
    write_summary(rows)
    paired_rows = paired_comparison(collapse)
    write_paired(paired_rows)
    print(f"saved {os.path.join(K0_1_DIR, 'summary_table.csv')}")
    print(f"saved {os.path.join(K0_1_DIR, 'paired_comparison.csv')}")


if __name__ == "__main__":
    main()
