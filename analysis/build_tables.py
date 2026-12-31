"""Consumes analysis/raw_metrics.json (written by run_analysis.py) and
produces: main_table.csv/.tex, paired_comparison.csv/.tex, figures, and
ANALYSIS_REPORT.md. No new recomputation of reduced-cost-level quantities
here -- this stage only aggregates/aligns/bootstraps what run_analysis.py
already computed, plus a handful of cross-checks against each run's
existing final_metrics.json (read, never trusted blindly)."""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ANALYSIS_DIR)
os.chdir(REPO)
sys.path.insert(0, REPO)

from analysis.run_analysis import MAIN_TABLE, DIMS, SEEDS, final_metrics_path  # noqa: E402

COLLAPSE_R2_THRESH = 0.05
BOOT_RESAMPLES = 10000
BOOT_SEED = 12345
K_GRID = [5, 10, 15, 20, 30]


def load_raw():
    with open(os.path.join(ANALYSIS_DIR, "raw_metrics.json")) as f:
        blob = json.load(f)
    raw = {}
    for k, v in blob["raw"].items():
        dim_s, label, checkpoint, source = k.split("|")
        raw[(int(dim_s), label, checkpoint, source)] = v
    return blob["same_test_report"], blob["errors"], raw


def get_fm(dim, label):
    p = final_metrics_path(dim, label)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def labels_for(dim, method):
    return MAIN_TABLE[dim][method]


def collapsed_seeds(dim, method, raw, checkpoint="last_epoch"):
    """Returns {label: (collapsed_bool, recomputed_r2, fm_r2, fm_std)}, collapse
    determined independently per checkpoint type (a run's best-val checkpoint
    can be healthy even when its last-epoch checkpoint collapsed, or vice
    versa -- e.g. dim32 A1_T0.02_seed1: last-epoch R2~0 (collapsed) but
    best-val R2=0.28 (not collapsed) -- so this must never default to
    last-epoch's status for a best-val lookup."""
    out = {}
    for label in labels_for(dim, method):
        r = raw.get((dim, label, checkpoint, "r_hat"))
        fm = get_fm(dim, label) if checkpoint == "last_epoch" else None
        fm_bv = None
        if checkpoint == "best_val":
            bv_path = os.path.join(MAIN_TABLE[dim]["run_dir"], label, "final_metrics_bestval.json")
            if os.path.exists(bv_path):
                with open(bv_path) as f:
                    fm_bv = json.load(f)
        fm_r2 = (fm["test"]["centered_r2"] if fm else (fm_bv["test"]["centered_r2"] if fm_bv else None))
        fm_std = (fm.get("std_u_hat_test") if fm else (fm_bv.get("std_u_hat_test") if fm_bv else None))
        if r is None:
            out[label] = (None, None, fm_r2, fm_std)
            continue
        recomputed_r2 = r["centered_r2_mean"]
        out[label] = (recomputed_r2 < COLLAPSE_R2_THRESH, recomputed_r2, fm_r2, fm_std)
    return out


def sanity_mismatches(raw):
    """Compare recomputed k_req_mean / centered_r2_mean against each run's
    existing final_metrics.json (last-epoch only -- that's what
    final_metrics.json reflects)."""
    rows = []
    for dim in DIMS:
        for method in ("baseline", "ranking"):
            for label in labels_for(dim, method):
                r = raw.get((dim, label, "last_epoch", "r_hat"))
                fm = get_fm(dim, label)
                if r is None or fm is None:
                    continue
                fm_k = fm["test"]["k_req_stats"]["mean"]
                fm_r2 = fm["test"]["centered_r2"]
                rows.append({
                    "dim": dim, "label": label,
                    "recomputed_k_req_mean": r["k_req_mean"], "fm_k_req_mean": fm_k,
                    "k_req_diff": r["k_req_mean"] - fm_k,
                    "recomputed_r2": r["centered_r2_mean"], "fm_r2": fm_r2,
                    "r2_diff": r["centered_r2_mean"] - fm_r2,
                    "max_gauge_residual": r["max_gauge_residual"],
                })
    return rows


def main_table_rows(raw):
    rows = []
    for dim in DIMS:
        for checkpoint in ("last_epoch", "best_val"):
            for method in ("baseline", "ranking"):
                labels = labels_for(dim, method)
                coll = collapsed_seeds(dim, method, raw, checkpoint)
                available = [l for l in labels if raw.get((dim, l, checkpoint, "r_hat")) is not None]
                non_collapsed = [l for l in available if coll[l][0] is False]
                n_collapsed = sum(1 for l in available if coll[l][0] is True)
                if not available:
                    continue

                def agg(field):
                    vals = [raw[(dim, l, checkpoint, "r_hat")][field] for l in non_collapsed]
                    return (float(np.mean(vals)), float(np.std(vals))) if vals else (None, None)

                k_req_m, k_req_s = agg("k_req_mean")
                top1r_m, top1r_s = agg("top1_row_accuracy")
                top1c_m, top1c_s = agg("top1_col_accuracy")
                pek_med_m, pek_med_s = agg("per_edge_k_median")
                pek_p90_m, pek_p90_s = agg("per_edge_k_p90")
                crmse_m, crmse_s = agg("centered_rmse_mean")
                cr2_m, cr2_s = agg("centered_r2_mean")
                row = {
                    "dim": dim, "method": method, "checkpoint": checkpoint,
                    "n_available": len(available), "n_collapsed": n_collapsed, "n_used": len(non_collapsed),
                    "k_req_mean": k_req_m, "k_req_std": k_req_s,
                    "top1_row_acc_mean": top1r_m, "top1_row_acc_std": top1r_s,
                    "top1_col_acc_mean": top1c_m, "top1_col_acc_std": top1c_s,
                    "per_edge_k_median_mean": pek_med_m, "per_edge_k_median_std": pek_med_s,
                    "per_edge_k_p90_mean": pek_p90_m, "per_edge_k_p90_std": pek_p90_s,
                    "centered_rmse_mean": crmse_m, "centered_rmse_std": crmse_s,
                    "centered_r2_mean": cr2_m, "centered_r2_std": cr2_s,
                }
                for k in K_GRID:
                    for field in ("correctness", "coverage", "infeasible_rate"):
                        vals = [raw[(dim, l, checkpoint, "r_hat")]["sweep_at_k"][str(k)][field] for l in non_collapsed]
                        row[f"{field}@{k}_mean"] = float(np.mean(vals)) if vals else None
                        row[f"{field}@{k}_std"] = float(np.std(vals)) if vals else None
                rows.append(row)

        # u*-floor row (model-independent, last_epoch slot used arbitrarily since r_ustar is shared)
        floor_label = MAIN_TABLE[dim]["baseline"][0]
        floor = raw.get((dim, floor_label, "last_epoch", "r_ustar"))
        if floor is not None:
            row = {
                "dim": dim, "method": "u*_floor", "checkpoint": "n/a",
                "n_available": 1, "n_collapsed": 0, "n_used": 1,
                "k_req_mean": floor["k_req_mean"], "k_req_std": 0.0,
                "top1_row_acc_mean": floor["top1_row_accuracy"], "top1_row_acc_std": 0.0,
                "top1_col_acc_mean": floor["top1_col_accuracy"], "top1_col_acc_std": 0.0,
                "per_edge_k_median_mean": floor["per_edge_k_median"], "per_edge_k_median_std": 0.0,
                "per_edge_k_p90_mean": floor["per_edge_k_p90"], "per_edge_k_p90_std": 0.0,
                "centered_rmse_mean": 0.0, "centered_rmse_std": 0.0,
                "centered_r2_mean": 1.0, "centered_r2_std": 0.0,
            }
            for k in K_GRID:
                for field in ("correctness", "coverage", "infeasible_rate"):
                    row[f"{field}@{k}_mean"] = floor["sweep_at_k"][str(k)][field]
                    row[f"{field}@{k}_std"] = 0.0
            rows.append(row)
    return rows


def write_main_table(rows):
    fields = list(rows[0].keys())
    with open(os.path.join(ANALYSIS_DIR, "main_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # condensed LaTeX (booktabs), last_epoch only, for readability
    lines = [
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"dim & method & $n$ & $k_{req}$ & correct@20 & infeas@20 & top1-row & centered $R^2$ \\",
        r"\midrule",
    ]
    for r in rows:
        if r["checkpoint"] not in ("last_epoch", "n/a"):
            continue
        def fmt(m, s=None):
            if m is None:
                return "--"
            return f"{m:.2f}$\\pm${s:.2f}" if s is not None else f"{m:.2f}"
        lines.append(
            f"{r['dim']} & {r['method']} & {r['n_used']} & "
            f"{fmt(r['k_req_mean'], r['k_req_std'])} & "
            f"{fmt(r['correctness@20_mean'], r['correctness@20_std'])} & "
            f"{fmt(r['infeasible_rate@20_mean'], r['infeasible_rate@20_std'])} & "
            f"{fmt(r['top1_row_acc_mean'], r['top1_row_acc_std'])} & "
            f"{fmt(r['centered_r2_mean'], r['centered_r2_std'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(ANALYSIS_DIR, "main_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def paired_comparison(raw):
    rows = []
    per_dim_detail = {}
    rng = np.random.default_rng(BOOT_SEED)
    for dim in DIMS:
        for checkpoint in ("last_epoch", "best_val"):
            coll_b = collapsed_seeds(dim, "baseline", raw, checkpoint)
            coll_r = collapsed_seeds(dim, "ranking", raw, checkpoint)
            b_labels = [l for l in labels_for(dim, "baseline")
                        if raw.get((dim, l, checkpoint, "r_hat")) is not None and coll_b[l][0] is False]
            r_labels = [l for l in labels_for(dim, "ranking")
                        if raw.get((dim, l, checkpoint, "r_hat")) is not None and coll_r[l][0] is False]
            if not b_labels or not r_labels:
                continue
            k_mse = np.mean([raw[(dim, l, checkpoint, "r_hat")]["k_req_per_instance"] for l in b_labels], axis=0)
            k_rank = np.mean([raw[(dim, l, checkpoint, "r_hat")]["k_req_per_instance"] for l in r_labels], axis=0)
            d = k_mse - k_rank
            n = len(d)
            boot_means = np.empty(BOOT_RESAMPLES)
            for i in range(BOOT_RESAMPLES):
                idx = rng.integers(0, n, n)
                boot_means[i] = d[idx].mean()
            ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
            frac_better = float(np.mean(d > 0))
            frac_tied = float(np.mean(d == 0))
            frac_worse = float(np.mean(d < 0))
            row = {
                "dim": dim, "checkpoint": checkpoint,
                "n_instances": n, "n_baseline_seeds_used": len(b_labels), "n_ranking_seeds_used": len(r_labels),
                "mean_d_k_mse_minus_k_rank": float(d.mean()),
                "boot_ci_lo": float(ci_lo), "boot_ci_hi": float(ci_hi),
                "frac_ranking_better": frac_better, "frac_tied": frac_tied, "frac_ranking_worse": frac_worse,
            }
            rows.append(row)
            per_dim_detail[(dim, checkpoint)] = d
    return rows, per_dim_detail


def write_paired(rows):
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(os.path.join(ANALYSIS_DIR, "paired_comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"dim & checkpoint & mean $d$ & 95\% CI & better & worse \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['dim']} & {r['checkpoint']} & {r['mean_d_k_mse_minus_k_rank']:.2f} & "
            f"[{r['boot_ci_lo']:.2f}, {r['boot_ci_hi']:.2f}] & "
            f"{r['frac_ranking_better']:.2f} & {r['frac_ranking_worse']:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(ANALYSIS_DIR, "paired_comparison.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def plot_k_req_vs_dim(main_rows):
    fig_dir = os.path.join(ANALYSIS_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    colors = {"baseline": "tab:blue", "ranking": "tab:orange"}

    def panel(ax, checkpoint, dims, title):
        for method in ("baseline", "ranking"):
            xs, ys, yerrs, ns = [], [], [], []
            for dim in dims:
                r = next((rr for rr in main_rows if rr["dim"] == dim and rr["method"] == method
                           and rr["checkpoint"] == checkpoint), None)
                if r is None or r["k_req_mean"] is None:
                    continue
                xs.append(dim); ys.append(r["k_req_mean"]); yerrs.append(r["k_req_std"] or 0.0); ns.append(r["n_used"])
            if xs:
                ax.errorbar(xs, ys, yerr=yerrs, fmt="o-", label=method, color=colors[method], capsize=4)
                for x, y, n in zip(xs, ys, ns):
                    ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(6, 6),
                                fontsize=7, color=colors[method])
        floor_xs, floor_ys = [], []
        for dim in dims:
            r = next((rr for rr in main_rows if rr["dim"] == dim and rr["method"] == "u*_floor"), None)
            if r is not None:
                floor_xs.append(dim); floor_ys.append(r["k_req_mean"])
        if floor_xs:
            ax.plot(floor_xs, floor_ys, "k--", linewidth=1, label="u* floor")
        ax.set_xlabel("dimension"); ax.set_ylabel("k_req (mean +/- std over non-collapsed seeds)")
        ax.set_title(title); ax.set_xticks(dims); ax.set_xticklabels([str(d) for d in dims])
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    panel(ax1, "last_epoch", [5, 32, 64, 128], "(a) last-epoch checkpoint")
    panel(ax2, "best_val", [32, 64], "(b) best-validation checkpoint (32, 64 only)")
    fig.suptitle("k_req vs. dimension -- independently recomputed from saved reduced costs")
    plt.tight_layout()
    out = os.path.join(fig_dir, "k_req_vs_dimension.png")
    plt.savefig(out); plt.close()
    print(f"saved {out}")


def plot_sweeps(raw):
    fig_dir = os.path.join(ANALYSIS_DIR, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    for dim in DIMS:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        metric_names = ["correctness", "coverage", "infeasible_rate"]
        for ax, metric in zip(axes, metric_names):
            for method, color in (("baseline", "tab:blue"), ("ranking", "tab:orange")):
                coll = collapsed_seeds(dim, method, raw)
                labels = [l for l in labels_for(dim, method)
                          if raw.get((dim, l, "last_epoch", "r_hat")) is not None and coll[l][0] is False]
                if not labels:
                    continue
                series = np.array([[raw[(dim, l, "last_epoch", "r_hat")]["sweep_at_k"][str(k)][metric]
                                     for k in K_GRID] for l in labels])
                mean = series.mean(axis=0)
                lo, hi = series.min(axis=0), series.max(axis=0)
                ax.plot(K_GRID, mean, "o-", color=color, label=f"{method} (n={len(labels)})")
                ax.fill_between(K_GRID, lo, hi, color=color, alpha=0.2)
            ax.set_xlabel("k"); ax.set_ylabel(metric); ax.set_title(metric)
            ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
        dim_label = "5D" if dim == 5 else f"{dim}D"
        fig.suptitle(f"{dim_label}: correctness / coverage / infeasible rate vs k (last-epoch, mean with seed min-max band)")
        plt.tight_layout()
        out = os.path.join(fig_dir, f"sweep_{dim_label}.png")
        plt.savefig(out); plt.close()
        print(f"saved {out}")


def main():
    same_test_report, errors, raw = load_raw()
    main_rows = main_table_rows(raw)
    write_main_table(main_rows)
    paired_rows, paired_detail = paired_comparison(raw)
    write_paired(paired_rows)
    plot_k_req_vs_dim(main_rows)
    plot_sweeps(raw)
    mismatches = sanity_mismatches(raw)

    with open(os.path.join(ANALYSIS_DIR, "_intermediate.json"), "w") as f:
        json.dump({
            "same_test_report": same_test_report, "errors": errors,
            "main_rows": main_rows, "paired_rows": paired_rows, "mismatches": mismatches,
            "collapse": {
                f"{dim}_{method}_{checkpoint}": {l: v[:2] for l, v in collapsed_seeds(dim, method, raw, checkpoint).items()}
                for dim in DIMS for method in ("baseline", "ranking") for checkpoint in ("last_epoch", "best_val")
            },
        }, f, indent=2)
    print("saved analysis/_intermediate.json")


if __name__ == "__main__":
    main()
