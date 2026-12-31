"""Part 2: edge decomposition for hall_set_growth at every k0 in
{1, 2, 5, 10}. Read-only on already-saved per-instance CSVs -- no new
solver calls, no recomputation of the solve itself. Four of the logged
per-instance fields, used exactly as logged (verified by hand against one
row: edges_after_repair=470, edges_added_repair=180 => starting=290;
final_edges=630, edges_after_repair=470 => pricing-added=160, which equals
the logged edges_added_total=160 exactly; n_edges_added_used_in_final_support
is already restricted to the pricing phase -- added_edges_mask in
eval_adaptive_local.adaptive_solve_local is populated ONLY inside the
pricing while-loop, never during repair -- so it already answers exactly
"how many of the pricing-added edges end up in the final plan" with no
further derivation needed):

  (a) starting screen edges   = edges_after_repair - edges_added_repair
  (b) repair-added edges       = edges_added_repair                      (logged directly)
  (c) pricing-added edges      = edges_added_total                       (logged directly)
  (d) of (c), used in final plan = n_edges_added_used_in_final_support   (logged directly)
                                   frac = frac_added_edges_used

All four are therefore fully recoverable from existing logs for every
k0 -- nothing here required a rerun beyond the k0=1 run itself (run_k0_1.py),
which was needed anyway for Part 1.

n = 100 support points for every instance in this project (verified here:
row idx=0, dim=5, k0=2: final_edges=630, final_edges_over_n=6.3 =>
630/6.3=100); "per point" below means each raw edge count divided by 100.

Reads:
  - k0=1: adaptive_results_local_k0_1/per_instance/<tag>.csv   (just written by run_k0_1.py)
  - k0 in {2,5,10}: adaptive_results_local/per_instance/hall_set_growth/<tag>.csv  (read-only,
    already-saved from the earlier local-feasibility-repair task)
Writes: edge_decomposition.csv, edge_decomposition.tex, fig_edge_decomposition.pdf/.png."""
import csv
import os
import sys

K0_1_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(K0_1_DIR)
os.chdir(REPO)
sys.path.insert(0, REPO)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adaptive_results.build_adaptive_tables import load_collapse_flags
from adaptive_results.run_adaptive_full import make_tag
from analysis.run_analysis import DIMS, MAIN_TABLE

N_POINTS = 100
K0_ALL = (1, 2, 5, 10)
K0_1_INSTANCE_DIR = os.path.join(K0_1_DIR, "per_instance")
K0_EXISTING_INSTANCE_DIR = os.path.join(REPO, "adaptive_results_local", "per_instance", "hall_set_growth")
IDEAL_TABLE_CSV = os.path.join(REPO, "diagnostics", "local_budget_headroom", "comparison_table.csv")


def labels_for(dim, method):
    return MAIN_TABLE[dim][method]


def instance_dir_for(k0):
    return K0_1_INSTANCE_DIR if k0 == 1 else K0_EXISTING_INSTANCE_DIR


def load_instance_csv(dim, label, checkpoint, k0):
    tag = make_tag(dim, label, checkpoint, k0)
    path = os.path.join(instance_dir_for(k0), f"{tag}.csv")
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


def load_ideal_table():
    rows = {}
    with open(IDEAL_TABLE_CSV) as f:
        for r in csv.DictReader(f):
            key = (int(r["dim"]), r["method"], r["checkpoint"])
            rows[key] = r
    return rows


def per_instance_decomposition(rows):
    """rows: one label's per-instance CSV rows (600 of them). Returns
    per-instance arrays (length 600) for start/repair/pricing/pricing_used,
    all as raw edge counts (not yet divided by N_POINTS, not yet averaged
    across seeds)."""
    edges_after_repair = col(rows, "edges_after_repair")
    edges_added_repair = col(rows, "edges_added_repair")
    edges_added_total = col(rows, "edges_added_total")
    pricing_used = col(rows, "n_edges_added_used_in_final_support")
    final_edges = col(rows, "final_edges")
    start = edges_after_repair - edges_added_repair
    # sanity: start + repair + pricing == final_edges, exactly, every instance
    assert np.array_equal(start + edges_added_repair + edges_added_total, final_edges), \
        "edge decomposition does not sum to final_edges -- logged fields are inconsistent"
    return start, edges_added_repair, edges_added_total, pricing_used


def decomposition_rows(collapse):
    rows = []
    for dim in DIMS:
        for checkpoint in ("last_epoch", "best_val"):
            for method in ("baseline", "ranking"):
                labels = labels_for(dim, method)
                for k0 in K0_ALL:
                    available = [l for l in labels if load_instance_csv(dim, l, checkpoint, k0) is not None]
                    if not available:
                        continue
                    collapsed_labels = [l for l in available if collapse.get((dim, l, checkpoint)) is True]
                    non_collapsed = [l for l in available if collapse.get((dim, l, checkpoint)) is False]
                    if not non_collapsed:
                        continue

                    start_means, repair_means, pricing_means, used_means, frac_used_means = [], [], [], [], []
                    for l in non_collapsed:
                        inst = load_instance_csv(dim, l, checkpoint, k0)
                        start, repair, pricing, used = per_instance_decomposition(inst)
                        start_means.append(float(start.mean()) / N_POINTS)
                        repair_means.append(float(repair.mean()) / N_POINTS)
                        pricing_means.append(float(pricing.mean()) / N_POINTS)
                        used_means.append(float(used.mean()) / N_POINTS)
                        frac_vals = [float(r["frac_added_edges_used"]) for r in inst if r["frac_added_edges_used"] not in (None, "", "None")]
                        if frac_vals:
                            frac_used_means.append(float(np.mean(frac_vals)))

                    rows.append({
                        "dim": dim, "method": method, "checkpoint": checkpoint, "k0": k0,
                        "n_available": len(available), "n_collapsed": len(collapsed_labels), "n_used": len(non_collapsed),
                        "start_per_point_mean": float(np.mean(start_means)), "start_per_point_std": float(np.std(start_means)),
                        "repair_per_point_mean": float(np.mean(repair_means)), "repair_per_point_std": float(np.std(repair_means)),
                        "pricing_per_point_mean": float(np.mean(pricing_means)), "pricing_per_point_std": float(np.std(pricing_means)),
                        "pricing_used_in_final_per_point_mean": float(np.mean(used_means)), "pricing_used_in_final_per_point_std": float(np.std(used_means)),
                        "frac_pricing_edges_used_mean": float(np.mean(frac_used_means)) if frac_used_means else None,
                        "total_per_point_mean": float(np.mean(start_means) + np.mean(repair_means) + np.mean(pricing_means)),
                    })
        for method, label in (("u*_oracle", "u_star_oracle"), ("cost_only", "cost_only")):
            checkpoint = "n/a"
            for k0 in K0_ALL:
                inst = load_instance_csv(dim, label, checkpoint, k0)
                if inst is None:
                    continue
                start, repair, pricing, used = per_instance_decomposition(inst)
                frac_vals = [float(r["frac_added_edges_used"]) for r in inst if r["frac_added_edges_used"] not in (None, "", "None")]
                rows.append({
                    "dim": dim, "method": method, "checkpoint": checkpoint, "k0": k0,
                    "n_available": 1, "n_collapsed": 0, "n_used": 1,
                    "start_per_point_mean": float(start.mean()) / N_POINTS, "start_per_point_std": 0.0,
                    "repair_per_point_mean": float(repair.mean()) / N_POINTS, "repair_per_point_std": 0.0,
                    "pricing_per_point_mean": float(pricing.mean()) / N_POINTS, "pricing_per_point_std": 0.0,
                    "pricing_used_in_final_per_point_mean": float(used.mean()) / N_POINTS, "pricing_used_in_final_per_point_std": 0.0,
                    "frac_pricing_edges_used_mean": float(np.mean(frac_vals)) if frac_vals else None,
                    "total_per_point_mean": float(start.mean() + repair.mean() + pricing.mean()) / N_POINTS,
                })
    return rows


def write_csv_tex(rows):
    fields = list(rows[0].keys())
    with open(os.path.join(K0_1_DIR, "edge_decomposition.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    def fmt(m, s=None):
        if m is None:
            return "--"
        return f"{m:.3f}$\\pm${s:.3f}" if s else f"{m:.3f}"

    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"dim & method & ckpt & $k_0$ & start/pt & repair/pt & pricing/pt & pricing used/pt \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['dim']} & {r['method']} & {r['checkpoint']} & {r['k0']} & "
            f"{fmt(r['start_per_point_mean'], r['start_per_point_std'])} & "
            f"{fmt(r['repair_per_point_mean'], r['repair_per_point_std'])} & "
            f"{fmt(r['pricing_per_point_mean'], r['pricing_per_point_std'])} & "
            f"{fmt(r['pricing_used_in_final_per_point_mean'], r['pricing_used_in_final_per_point_std'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(K0_1_DIR, "edge_decomposition.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------- figure (figures_paper style)

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "grid.linewidth": 0.5, "grid.alpha": 0.35,
    "axes.spines.top": False, "axes.spines.right": False,
})
COL_START = "#2a78d6"    # blue
COL_REPAIR = "#eb6834"   # orange
COL_PRICING = "#1baf7a"  # aqua
COL_IDEAL = "#6250d6"    # violet


def plot_stacked(rows, ideal_table, outbase, method="ranking", checkpoint="last_epoch"):
    by_dim_k0 = {(r["dim"], r["k0"]): r for r in rows if r["method"] == method and r["checkpoint"] == checkpoint}
    fig, ax = plt.subplots(figsize=(7.0, 3.2), layout="constrained")
    n_dims = len(DIMS)
    n_k0 = len(K0_ALL)
    group_width = 0.8
    bar_width = group_width / n_k0
    x_base = np.arange(n_dims)

    for ki, k0 in enumerate(K0_ALL):
        starts = np.array([by_dim_k0.get((dim, k0), {}).get("start_per_point_mean", np.nan) for dim in DIMS])
        repairs = np.array([by_dim_k0.get((dim, k0), {}).get("repair_per_point_mean", np.nan) for dim in DIMS])
        pricings = np.array([by_dim_k0.get((dim, k0), {}).get("pricing_per_point_mean", np.nan) for dim in DIMS])
        x = x_base - group_width / 2 + bar_width * (ki + 0.5)
        ax.bar(x, starts, width=bar_width * 0.92, color=COL_START, label="starting screen" if ki == 0 else None, zorder=3)
        ax.bar(x, repairs, width=bar_width * 0.92, bottom=starts, color=COL_REPAIR, label="Hall repair" if ki == 0 else None, zorder=3)
        ax.bar(x, pricings, width=bar_width * 0.92, bottom=starts + repairs, color=COL_PRICING, label="pricing" if ki == 0 else None, zorder=3)
        for xi, dim in zip(x, DIMS):
            total = by_dim_k0.get((dim, k0), {}).get("total_per_point_mean", np.nan)
            if not np.isnan(total):
                ax.annotate(f"$k_0$={k0}", (xi, total), textcoords="offset points", xytext=(0, 2),
                            fontsize=5.3, ha="center", rotation=90, va="bottom")

    for di, dim in enumerate(DIMS):
        ideal_row = ideal_table.get((dim, method, checkpoint))
        if ideal_row is None:
            continue
        ideal_e = float(ideal_row["ideal_per_point_edges_over_n"])
        ax.plot([x_base[di] - group_width / 2, x_base[di] + group_width / 2], [ideal_e, ideal_e],
                color=COL_IDEAL, linestyle="--", linewidth=1.4, zorder=4,
                label="ideal per-point" if di == 0 else None)

    ax.set_xticks(x_base)
    ax.set_xticklabels([str(d) for d in DIMS])
    ax.set_xlabel("dimension")
    ax.set_ylabel(r"edges per point ($|E|/n$)")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside right upper")
    fig.savefig(os.path.join(K0_1_DIR, outbase + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(K0_1_DIR, outbase + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    collapse = load_collapse_flags()
    ideal_table = load_ideal_table()
    rows = decomposition_rows(collapse)
    write_csv_tex(rows)
    plot_stacked(rows, ideal_table, "fig_edge_decomposition", method="ranking", checkpoint="last_epoch")
    print(f"saved {os.path.join(K0_1_DIR, 'edge_decomposition.csv')}")
    print(f"saved {os.path.join(K0_1_DIR, 'fig_edge_decomposition.pdf')}")
    return rows


if __name__ == "__main__":
    main()
