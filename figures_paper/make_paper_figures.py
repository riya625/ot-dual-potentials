"""Paper figures for the adaptive-solver results. Reads already-saved,
already-verified outputs only -- NO reruns, NO training, NO new solver
calls anywhere in this file. Additions only: everything this script
writes lives under figures_paper/.

Data sources (read-only):
  - Solver 2 ("local Hall repair")  = adaptive_results_local/summary_table_hall_set_growth.csv,
                                       adaptive_results_local/side_by_side.csv
  - Solver 1 ("global doubling")    = adaptive_results_sparse/summary_table.csv
  - Ideal per-point graph            = diagnostics/local_budget_headroom/comparison_table.csv
  - Collapse rule / seed handling    = same rule already applied when these
                                        three CSVs were built (centered R^2 < 0.05,
                                        redetermined per checkpoint type -- see
                                        analysis/ANALYSIS_REPORT.md); this script
                                        does not redetermine collapse, it reads the
                                        n_used/n_collapsed/collapsed_labels columns
                                        the source tables already recorded.

Every number plotted is read directly from one of the four CSVs above (never
recomputed from per-instance data), and is cross-checked against a second,
independently-built copy of the same number where one exists (side_by_side.csv
vs. the two summary tables, and vs. comparison_table.csv) before any plotting
happens. If a cross-check mismatches beyond 1e-9 relative tolerance, this
script raises and plots nothing. Figure-build functions also assert there are
no missing (dim, method) cells for any last-epoch / all-k0 figure before
plotting it (best-val is the only setting in this project with known gaps,
handled explicitly for Figure A1).

Seed counts (n_used) are not annotated on the plots (that produced
overlapping "n=2" labels in an earlier version of this script) -- they are
reported in FIGURES.md's plotted-numbers tables and captions instead.

Run: python3 figures_paper/make_paper_figures.py
"""
import csv
import os
from matplotlib.lines import Line2D

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

FIG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(FIG_DIR)
os.chdir(REPO)
import sys
sys.path.insert(0, REPO)

from adaptive_results.build_adaptive_tables import load_collapse_flags
from analysis.run_analysis import MAIN_TABLE

LOCAL_SUMMARY_PATH = "adaptive_results_local/summary_table_hall_set_growth.csv"
SIDE_BY_SIDE_PATH = "adaptive_results_local/side_by_side.csv"
SPARSE_SUMMARY_PATH = "adaptive_results_sparse/summary_table.csv"
IDEAL_TABLE_PATH = "diagnostics/local_budget_headroom/comparison_table.csv"

# k0=1 additions (Solver 2: run separately in adaptive_results_local_k0_1/;
# Solver 1: run separately in adaptive_results_sparse_k0_1/, step 0 of the
# k0=1 figures task -- same 43-task universe as adaptive_results_sparse/,
# derived the same way as adaptive_results_local_k0_1/ was).
LOCAL_K0_1_SUMMARY_PATH = "adaptive_results_local_k0_1/summary_table.csv"
LOCAL_K0_1_SBS_PATH = "adaptive_results_local_k0_1/side_by_side.csv"
SPARSE_K0_1_SUMMARY_PATH = "adaptive_results_sparse_k0_1/summary_table.csv"
SPARSE_K0_1_PER_RUN_DIR = "adaptive_results_sparse_k0_1/per_run"

DIMS = [5, 32, 64, 128]
K0_GRID = [2, 5, 10]       # original figures -- unchanged, still cross-checked against side_by_side.csv
K0_ALL = [1, 2, 5, 10]     # k0=1-inclusive figures
MAIN_K0 = 5
MAIN_CHECKPOINT = "last_epoch"

# ----------------------------------------------------------------- style

plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.grid": True,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COL_BLUE = "#2a78d6"
COL_ORANGE = "#eb6834"
COL_AQUA = "#1baf7a"
COL_RED = "#e34948"
COL_VIOLET = "#6250d6"
COL_GREEN = "#008300"
COL_GRAY = "#8a8a86"

METHOD_STYLE = {
    "ranking": dict(color=COL_BLUE, marker="o", label="ranking model", zorder=5),
    "baseline": dict(color=COL_ORANGE, marker="s", label="MSE model", zorder=4),
    "cost_only": dict(color=COL_AQUA, marker="^", label="cost-only screen", zorder=3),
    "u*_oracle": dict(color=COL_RED, marker="D", label=r"$u^\star$ oracle", zorder=3),
}
IDEAL_STYLE = dict(color=COL_VIOLET, marker="v", linestyle="--", label="ideal per-point (ranking)", zorder=2)

SOLVER_STYLE = {
    "solver1": dict(marker="o", label="Solver 1: global doubling"),
    "solver2": dict(marker="s", label="Solver 2: local Hall repair"),
    "ideal": dict(marker="v", label="ideal per-point"),
}

DIM_COLOR = {5: COL_BLUE, 32: COL_ORANGE, 64: COL_GREEN, 128: COL_VIOLET}
K0_MARKERSIZE = {1: 3.0, 2: 4.2, 5: 5.8, 10: 8.0}   # for the all-k0 trade-off scatter (fig2_repair_allk0)
K0_SCATTER_S = {1: 12, 2: 22, 5: 42, 10: 80}          # matplotlib scatter 's' (area) equivalents of the above

FULL_GRAPH_N = 100.0  # n=100 support points in every OT instance in this project


# ----------------------------------------------------------------- loading

def load_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def f(x):
    return None if x in (None, "") else float(x)


def i(x):
    return None if x in (None, "") else int(x)


def index_local(rows):
    return {(i(r["dim"]), r["method"], r["checkpoint"], i(r["k0"])): r for r in rows}


def index_sparse(rows):
    return {(i(r["dim"]), r["method"], r["checkpoint"], i(r["k0"])): r for r in rows}


def index_side_by_side(rows):
    return {(i(r["dim"]), r["method"], r["checkpoint"], i(r["k0"])): r for r in rows}


def index_ideal(rows):
    return {(i(r["dim"]), r["method"], r["checkpoint"]): r for r in rows}


def index_sbs_k0_1(rows):
    """adaptive_results_local_k0_1/side_by_side.csv is wide-format (one row
    per dim/method/checkpoint, columns k0_1_edges_over_n etc.), unlike the
    main side_by_side.csv (one row per dim/method/checkpoint/k0)."""
    return {(i(r["dim"]), r["method"], r["checkpoint"]): r for r in rows}


local_rows = load_csv(LOCAL_SUMMARY_PATH)
sparse_rows = load_csv(SPARSE_SUMMARY_PATH)
sbs_rows = load_csv(SIDE_BY_SIDE_PATH)
ideal_rows = load_csv(IDEAL_TABLE_PATH)
local_k0_1_rows = load_csv(LOCAL_K0_1_SUMMARY_PATH)
sparse_k0_1_rows = load_csv(SPARSE_K0_1_SUMMARY_PATH)
sbs_k0_1_rows = load_csv(LOCAL_K0_1_SBS_PATH)

LOCAL = index_local(local_rows)
SPARSE = index_sparse(sparse_rows)
SBS = index_side_by_side(sbs_rows)
IDEAL = index_ideal(ideal_rows)
LOCAL.update(index_local(local_k0_1_rows))
SPARSE.update(index_sparse(sparse_k0_1_rows))
SBS_K0_1 = index_sbs_k0_1(sbs_k0_1_rows)

COLLAPSE = load_collapse_flags()


def ckpt_key(method):
    return "n/a" if method in ("u*_oracle", "cost_only") else MAIN_CHECKPOINT


# ----------------------------------------------------------------- cross-checks

CHECK_LOG = []


def check_close(name, a, b, tol=1e-9):
    if a is None or b is None:
        CHECK_LOG.append((name, a, b, "SKIP (missing)"))
        return
    ok = abs(a - b) <= tol * max(1.0, abs(b))
    CHECK_LOG.append((name, a, b, "OK" if ok else "MISMATCH"))
    if not ok:
        raise AssertionError(f"Cross-check failed for {name}: {a!r} vs {b!r}")


def run_cross_checks():
    for dim in DIMS:
        for method in ("baseline", "ranking", "u*_oracle", "cost_only"):
            ck = ckpt_key(method)
            for k0 in K0_GRID:
                row_local = LOCAL.get((dim, method, ck, k0))
                row_sbs = SBS.get((dim, method, "last_epoch", k0))
                if row_local is None or row_sbs is None:
                    continue
                check_close(
                    f"local[{dim},{method},{ck},k0={k0}].final_edges_over_n_mean vs side_by_side.hall_set_growth_edges_over_n",
                    f(row_local["final_edges_over_n_mean"]), f(row_sbs["hall_set_growth_edges_over_n"]),
                )
                check_close(
                    f"local[{dim},{method},{ck},k0={k0}].lp_solves_mean vs side_by_side.hall_set_growth_lp_solves",
                    f(row_local["lp_solves_mean"]), f(row_sbs["hall_set_growth_lp_solves"]),
                )
    for dim in DIMS:
        for method in ("baseline", "ranking", "u*_oracle", "cost_only"):
            ck = ckpt_key(method)
            for k0 in K0_GRID:
                row_sparse = SPARSE.get((dim, method, ck, k0))
                row_sbs = SBS.get((dim, method, "last_epoch", k0))
                if row_sparse is None or row_sbs is None:
                    continue
                check_close(
                    f"sparse[{dim},{method},{ck},k0={k0}].final_edges_over_n_mean vs side_by_side.sparse_doubling_edges_over_n",
                    f(row_sparse["final_edges_over_n_mean"]), f(row_sbs["sparse_doubling_edges_over_n"]),
                )
                check_close(
                    f"sparse[{dim},{method},{ck},k0={k0}].lp_solves_mean vs side_by_side.sparse_doubling_lp_solves",
                    f(row_sparse["lp_solves_mean"]), f(row_sbs["sparse_doubling_lp_solves"]),
                )
    for dim in DIMS:
        for method in ("baseline", "ranking"):
            for checkpoint in ("last_epoch", "best_val"):
                row_ideal = IDEAL.get((dim, method, checkpoint))
                row_sbs = SBS.get((dim, method, checkpoint, MAIN_K0))
                if row_ideal is None or row_sbs is None:
                    continue
                check_close(
                    f"ideal[{dim},{method},{checkpoint}].ideal_per_point_edges_over_n vs side_by_side.ideal_per_point_edges_over_n",
                    f(row_ideal["ideal_per_point_edges_over_n"]), f(row_sbs["ideal_per_point_edges_over_n"]),
                )
    for dim in DIMS:
        for method in ("u*_oracle", "cost_only"):
            row_ideal = IDEAL.get((dim, method, "n/a"))
            row_sbs = SBS.get((dim, method, "last_epoch", MAIN_K0))
            if row_ideal is None or row_sbs is None:
                continue
            check_close(
                f"ideal[{dim},{method},n/a].ideal_per_point_edges_over_n vs side_by_side",
                f(row_ideal["ideal_per_point_edges_over_n"]), f(row_sbs["ideal_per_point_edges_over_n"]),
            )

    # k0=1 additions: LOCAL (Solver 2) k0=1 vs its own independently-built
    # side_by_side.csv (adaptive_results_local_k0_1/, built by a different
    # script than the one that wrote summary_table.csv).
    for dim in DIMS:
        for method in ("baseline", "ranking", "u*_oracle", "cost_only"):
            ck = ckpt_key(method)
            row_local = LOCAL.get((dim, method, ck, 1))
            row_sbs = SBS_K0_1.get((dim, method, "last_epoch"))
            if row_local is None or row_sbs is None:
                continue
            check_close(
                f"local[{dim},{method},{ck},k0=1].final_edges_over_n_mean vs local_k0_1_side_by_side.k0_1_edges_over_n",
                f(row_local["final_edges_over_n_mean"]), f(row_sbs["k0_1_edges_over_n"]),
            )
            check_close(
                f"local[{dim},{method},{ck},k0=1].lp_solves_mean vs local_k0_1_side_by_side.k0_1_lp_solves",
                f(row_local["lp_solves_mean"]), f(row_sbs["k0_1_lp_solves"]),
            )

    # k0=1 additions: SPARSE (Solver 1) k0=1 vs a from-scratch recomputation
    # of the same seed-averaged numbers directly from per_run/*.json (an
    # independent code path from the one that wrote summary_table.csv).
    for dim in DIMS:
        for method in ("baseline", "ranking", "u*_oracle", "cost_only"):
            ck = ckpt_key(method)
            row_sparse = SPARSE.get((dim, method, ck, 1))
            if row_sparse is None:
                continue
            recomputed_lp = recompute_sparse_k0_1(dim, method, ck, ["n_lp_solves", "mean"])
            recomputed_edges = recompute_sparse_k0_1(dim, method, ck, ["final_edges_over_n", "mean"])
            check_close(
                f"sparse[{dim},{method},{ck},k0=1].lp_solves_mean vs from-scratch per_run recomputation",
                f(row_sparse["lp_solves_mean"]), recomputed_lp,
            )
            check_close(
                f"sparse[{dim},{method},{ck},k0=1].final_edges_over_n_mean vs from-scratch per_run recomputation",
                f(row_sparse["final_edges_over_n_mean"]), recomputed_edges,
            )


def recompute_sparse_k0_1(dim, method, checkpoint, field_path):
    """Independent recomputation (reading adaptive_results_sparse_k0_1/
    per_run/*.json directly, bypassing build_tables_k0_1_sparse.py's own
    aggregation code) of the same non-collapsed-seed-averaged number that
    ends up in SPARSE[(dim, method, checkpoint, 1)] -- the cross-check copy
    for Solver 1's k0=1 data, since (unlike Solver 2's) it has no separate
    side_by_side.csv of its own."""
    import json as _json
    if method in ("u*_oracle", "cost_only"):
        label = "u_star_oracle" if method == "u*_oracle" else "cost_only"
        path = os.path.join(SPARSE_K0_1_PER_RUN_DIR, f"{dim}_{label}_n-a_k1.json")
        if not os.path.exists(path):
            return None
        with open(path) as fh:
            s = _json.load(fh)
        v = s
        for key in field_path:
            v = v[key]
        return float(v)
    labels = [l for l in MAIN_TABLE[dim][method] if COLLAPSE.get((dim, l, checkpoint)) is False]
    vals = []
    for l in labels:
        path = os.path.join(SPARSE_K0_1_PER_RUN_DIR, f"{dim}_{l}_{checkpoint}_k1.json")
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            s = _json.load(fh)
        v = s
        for key in field_path:
            v = v[key]
        vals.append(v)
    return float(np.mean(vals)) if vals else None


run_cross_checks()
n_ok = sum(1 for _, _, _, s in CHECK_LOG if s == "OK")
n_skip = sum(1 for _, _, _, s in CHECK_LOG if s.startswith("SKIP"))
print(f"[cross-check] {n_ok} values matched across independent source files, {n_skip} skipped (cell not present in one source), 0 mismatches.")


# ----------------------------------------------------------------- figure 1 data

def get_local_point(dim, method, checkpoint, k0):
    ck = "n/a" if method in ("u*_oracle", "cost_only") else checkpoint
    row = LOCAL.get((dim, method, ck, k0))
    if row is None:
        return None
    return dict(
        mean=f(row["final_edges_over_n_mean"]),
        std=f(row["final_edges_over_n_std"]),
        lp_mean=f(row["lp_solves_mean"]),
        n_used=i(row["n_used"]),
        n_available=i(row["n_available"]),
    )


def get_ideal_point(dim, method, checkpoint):
    row = IDEAL.get((dim, method, checkpoint))
    if row is None:
        return None
    return f(row["ideal_per_point_edges_over_n"])


def build_fig1_table(checkpoint, k0=MAIN_K0):
    """Returns (series_dict, ideal_array, missing_cells) for the requested checkpoint/k0."""
    series = {}
    for method in ("ranking", "baseline", "cost_only", "u*_oracle"):
        means, stds, n_used = [], [], []
        for dim in DIMS:
            pt = get_local_point(dim, method, checkpoint, k0)
            means.append(pt["mean"] if pt else np.nan)
            stds.append(pt["std"] if pt else np.nan)
            n_used.append(pt["n_used"] if pt else None)
        series[method] = dict(mean=np.array(means), std=np.array(stds), n_used=n_used)
    ideal = np.array([get_ideal_point(dim, "ranking", checkpoint) or np.nan for dim in DIMS])
    missing = []
    for method in ("ranking", "baseline"):
        for dim_idx, dim in enumerate(DIMS):
            if np.isnan(series[method]["mean"][dim_idx]):
                missing.append((dim, method, checkpoint, k0))
    for dim_idx, dim in enumerate(DIMS):
        if np.isnan(ideal[dim_idx]):
            missing.append((dim, "ideal_per_point(ranking)", checkpoint, k0))
    return series, ideal, missing


def print_numbers_table(title, series, ideal, checkpoint, k0=MAIN_K0):
    print(f"\n=== {title} (checkpoint={checkpoint}, k0={k0}) ===")
    header = f"{'dim':>5} {'ranking':>10} {'MSE':>10} {'cost_only':>10} {'oracle':>10} {'ideal(rank)':>12}"
    print(header)
    for idx, dim in enumerate(DIMS):
        def fmt(v):
            return "   --   " if (v is None or np.isnan(v)) else f"{v:10.4f}"
        print(f"{dim:>5} {fmt(series['ranking']['mean'][idx])} {fmt(series['baseline']['mean'][idx])} "
              f"{fmt(series['cost_only']['mean'][idx])} {fmt(series['u*_oracle']['mean'][idx])} {fmt(ideal[idx])}")


def decide_yscale(values):
    vals = [v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v)) and v > 0]
    if not vals:
        return "linear"
    return "log" if (max(vals) / min(vals)) > 10 else "linear"


# ----------------------------------------------------------------- figure 1 drawing (shared by single + combined)

def draw_fig1_panel(ax, series, ideal, show_full_graph=True):
    """Draws one Figure-1-style panel onto ax. Returns an ordered dict of
    label -> artist handle (for building a shared legend)."""
    x = np.arange(len(DIMS))
    handles = {}
    for method in ("cost_only", "baseline", "ranking", "u*_oracle"):
        st = METHOD_STYLE[method]
        mean, std = series[method]["mean"], series[method]["std"]
        mask = ~np.isnan(mean)
        h = ax.errorbar(x[mask], mean[mask], yerr=std[mask], color=st["color"], marker=st["marker"],
                         linestyle="-", linewidth=1.3, markersize=4.5, capsize=2, label=st["label"], zorder=st["zorder"])
        handles[st["label"]] = h
    mask = ~np.isnan(ideal)
    h_ideal, = ax.plot(x[mask], ideal[mask], color=IDEAL_STYLE["color"], marker=IDEAL_STYLE["marker"],
                        linestyle=IDEAL_STYLE["linestyle"], linewidth=1.1, markersize=3.5,
                        label=IDEAL_STYLE["label"], zorder=IDEAL_STYLE["zorder"])
    handles[IDEAL_STYLE["label"]] = h_ideal
    if show_full_graph:
        h_fg = ax.axhline(FULL_GRAPH_N, color=COL_GRAY, linestyle=":", linewidth=1.0, zorder=1, label="full graph")
        handles["full graph"] = h_fg
    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in DIMS])
    ax.set_xlabel("dimension")
    return handles


def plot_fig1(series, ideal, checkpoint, outbase, k0=MAIN_K0):
    fig = plt.figure(figsize=(3.5, 2.7), layout="constrained")
    ax = fig.add_subplot(111)
    draw_fig1_panel(ax, series, ideal)
    all_vals = (list(series["ranking"]["mean"]) + list(series["baseline"]["mean"]) +
                list(series["cost_only"]["mean"]) + list(series["u*_oracle"]["mean"]) +
                list(ideal) + [FULL_GRAPH_N])
    yscale = decide_yscale(all_vals)
    ax.set_ylabel(r"final $|E| / n$")
    if yscale == "log":
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside right upper")
    fig.savefig(os.path.join(FIG_DIR, outbase + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, outbase + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return yscale


def plot_fig1_allk0(per_k0, checkpoint, outbase, k0_list=None):
    """per_k0: {k0: (series, ideal)}. One panel per k0 in k0_list, shared
    y-axis, one legend."""
    k0_list = list(k0_list) if k0_list is not None else list(K0_GRID)
    n_panels = len(k0_list)
    fig, axes = plt.subplots(1, n_panels, figsize=(1.9 * n_panels + 1.0, 2.9), layout="constrained", sharey=True)
    if n_panels == 1:
        axes = [axes]
    all_vals = [FULL_GRAPH_N]
    for k0 in k0_list:
        series, ideal = per_k0[k0]
        all_vals += (list(series["ranking"]["mean"]) + list(series["baseline"]["mean"]) +
                     list(series["cost_only"]["mean"]) + list(series["u*_oracle"]["mean"]) + list(ideal))
    yscale = decide_yscale(all_vals)
    handles_ref = None
    for ax, k0 in zip(axes, k0_list):
        series, ideal = per_k0[k0]
        h = draw_fig1_panel(ax, series, ideal)
        ax.set_title(rf"$k_0={k0}$", fontsize=8, pad=3)
        if handles_ref is None:
            handles_ref = h
    axes[0].set_ylabel(r"final $|E| / n$")
    if yscale == "log":
        axes[0].set_yscale("log")
        axes[0].yaxis.set_major_formatter(mticker.ScalarFormatter())
        axes[0].yaxis.set_minor_formatter(mticker.NullFormatter())
    fig.legend(list(handles_ref.values()), list(handles_ref.keys()), loc="outside right upper")
    fig.savefig(os.path.join(FIG_DIR, outbase + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, outbase + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return yscale


# ----------------------------------------------------------------- figure 2 data

def build_fig2_data(method, checkpoint=MAIN_CHECKPOINT, k0=MAIN_K0):
    rows = []
    for dim in DIMS:
        s1 = SPARSE.get((dim, method, checkpoint, k0))
        s2 = LOCAL.get((dim, method, checkpoint, k0))
        ideal_row = IDEAL.get((dim, method, checkpoint))
        rows.append(dict(
            dim=dim,
            solver1_mean=f(s1["final_edges_over_n_mean"]) if s1 else None,
            solver1_std=f(s1["final_edges_over_n_std"]) if s1 else None,
            solver1_lp_mean=f(s1["lp_solves_mean"]) if s1 else None,
            solver2_mean=f(s2["final_edges_over_n_mean"]) if s2 else None,
            solver2_std=f(s2["final_edges_over_n_std"]) if s2 else None,
            solver2_lp_mean=f(s2["lp_solves_mean"]) if s2 else None,
            ideal=f(ideal_row["ideal_per_point_edges_over_n"]) if ideal_row else None,
            n_used_s1=i(s1["n_used"]) if s1 else None,
            n_used_s2=i(s2["n_used"]) if s2 else None,
        ))
    missing = [r["dim"] for r in rows if r["solver1_mean"] is None or r["solver2_mean"] is None or r["ideal"] is None]
    return rows, missing


def print_fig2_table(title, rows, k0=MAIN_K0):
    print(f"\n=== {title} (checkpoint={MAIN_CHECKPOINT}, k0={k0}) ===")
    print(f"{'dim':>5} {'solver1_|E|/n':>14} {'solver2_|E|/n':>14} {'ideal':>10} {'solver1_LP':>11} {'solver2_LP':>11}")
    for r in rows:
        def fmt(v):
            return "   --   " if v is None else f"{v:10.4f}"
        print(f"{r['dim']:>5} {fmt(r['solver1_mean'])} {fmt(r['solver2_mean'])} {fmt(r['ideal'])} "
              f"{fmt(r['solver1_lp_mean'])} {fmt(r['solver2_lp_mean'])}")


# ----------------------------------------------------------------- figure 2 drawing (shared)

def draw_fig2_bar_panel(ax, rows):
    x = np.arange(len(rows))
    width = 0.26
    s1_mean = np.array([r["solver1_mean"] if r["solver1_mean"] is not None else np.nan for r in rows])
    s1_std = np.array([r["solver1_std"] if r["solver1_std"] is not None else np.nan for r in rows])
    s2_mean = np.array([r["solver2_mean"] if r["solver2_mean"] is not None else np.nan for r in rows])
    s2_std = np.array([r["solver2_std"] if r["solver2_std"] is not None else np.nan for r in rows])
    ideal = np.array([r["ideal"] if r["ideal"] is not None else np.nan for r in rows])

    ax.bar(x - width, s1_mean, width=width, yerr=s1_std, color=COL_ORANGE, capsize=2, label=SOLVER_STYLE["solver1"]["label"])
    ax.bar(x, s2_mean, width=width, yerr=s2_std, color=COL_BLUE, capsize=2, label=SOLVER_STYLE["solver2"]["label"])
    ax.bar(x + width, ideal, width=width, color=COL_VIOLET, alpha=0.85, label=SOLVER_STYLE["ideal"]["label"])
    ax.set_xticks(x)
    ax.set_xticklabels([str(r["dim"]) for r in rows])
    ax.set_xlabel("dimension")
    return np.nanmax(np.concatenate([s1_mean + np.nan_to_num(s1_std), s2_mean + np.nan_to_num(s2_std), ideal]))


def _declutter_y_offsets(items, y_range, min_gap_frac=0.05, step_points=7, base_points=3):
    """items: list of (key, y). y_range is the *full axis* data range (not
    just this series' own span) so closeness is judged on-screen, not
    relative to a possibly-tiny subset range. Returns {key: y_offset_in_points}
    so that labels within min_gap_frac of that range get progressively larger
    vertical offsets instead of overlapping."""
    if not items:
        return {}
    y_range = y_range or 1.0
    order = sorted(items, key=lambda kv: kv[1])
    offsets, last_y, push = {}, None, base_points
    for key, y in order:
        if last_y is not None and (y - last_y) < min_gap_frac * y_range:
            push += step_points
        else:
            push = base_points
        offsets[key] = push
        last_y = y
    return offsets


def draw_fig2_scatter_panel(ax, rows, label_points=True):
    s1_items = [(r["dim"], r["solver1_mean"]) for r in rows if r["solver1_mean"] is not None]
    s2_items = [(r["dim"], r["solver2_mean"]) for r in rows if r["solver2_mean"] is not None]
    all_ys = [y for _, y in s1_items] + [y for _, y in s2_items]
    full_y_range = (max(all_ys) - min(all_ys)) if all_ys else 1.0
    s1_off = _declutter_y_offsets(s1_items, full_y_range)
    s2_off = _declutter_y_offsets(s2_items, full_y_range)

    for r in rows:
        lp1, lp2 = r["solver1_lp_mean"], r["solver2_lp_mean"]
        e1, e2 = r["solver1_mean"], r["solver2_mean"]
        color = DIM_COLOR[r["dim"]]
        if lp1 is not None and e1 is not None:
            ax.scatter([lp1], [e1], color=color, marker="o", s=26, zorder=3)
            if label_points:
                ax.annotate(str(r["dim"]), (lp1, e1), textcoords="offset points",
                            xytext=(4, s1_off.get(r["dim"], 3)), fontsize=6, color=color)
        if lp2 is not None and e2 is not None:
            ax.scatter([lp2], [e2], color=color, marker="s", s=26, zorder=3)
            if label_points:
                ax.annotate(str(r["dim"]), (lp2, e2), textcoords="offset points",
                            xytext=(4, s2_off.get(r["dim"], 3)), fontsize=6, color=color)
        if None not in (lp1, lp2, e1, e2):
            ax.plot([lp1, lp2], [e1, e2], color=color, linewidth=0.7, linestyle="-", alpha=0.5, zorder=2)
    ax.set_xlabel("mean LP solves / instance")
    return [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="dimgray", markeredgecolor="dimgray", label="Solver 1", markersize=5),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="dimgray", markeredgecolor="dimgray", label="Solver 2", markersize=5),
    ]


def plot_fig2(rows, outbase, method_label, k0=MAIN_K0):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
    ax_a, ax_b = axes
    draw_fig2_bar_panel(ax_a, rows)
    ax_a.set_ylabel(r"final $|E| / n$")
    marker_legend = draw_fig2_scatter_panel(ax_b, rows, label_points=True)
    ax_b.set_ylabel(r"final $|E| / n$")

    h_bar, l_bar = ax_a.get_legend_handles_labels()
    fig.legend(h_bar, l_bar, loc="outside upper left")
    fig.legend(handles=marker_legend, loc="outside upper right")
    fig.savefig(os.path.join(FIG_DIR, outbase + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, outbase + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_allk0(per_k0_rows, outbase, method_label, k0_list=None):
    """per_k0_rows: {k0: rows}. Top row: one bar panel per k0 (shared y).
    Bottom: one wide trade-off scatter with all k0/solver/dim points
    (marker shape = solver, color = dimension, marker size = k0)."""
    k0_list = list(k0_list) if k0_list is not None else list(K0_GRID)
    n_panels = len(k0_list)
    fig = plt.figure(figsize=(1.9 * n_panels + 1.5, 5.6), layout="constrained")
    gs = fig.add_gridspec(2, n_panels, height_ratios=[1.0, 1.25])
    bar_axes = [fig.add_subplot(gs[0, j]) for j in range(n_panels)]

    bar_tops = []
    for ax, k0 in zip(bar_axes, k0_list):
        top = draw_fig2_bar_panel(ax, per_k0_rows[k0])
        bar_tops.append(top)
        ax.set_title(rf"$k_0={k0}$", fontsize=8, pad=3)
    bar_axes[0].set_ylabel(r"final $|E| / n$")
    ymax = float(np.nanmax(bar_tops)) * 1.12
    for ax in bar_axes:
        ax.set_ylim(0, ymax)
    h_bar, l_bar = bar_axes[0].get_legend_handles_labels()
    fig.legend(h_bar, l_bar, loc="outside upper left")

    ax_scatter = fig.add_subplot(gs[1, :])
    for k0 in k0_list:
        for r in per_k0_rows[k0]:
            color = DIM_COLOR[r["dim"]]
            s = K0_SCATTER_S[k0]
            if r["solver1_lp_mean"] is not None and r["solver1_mean"] is not None:
                ax_scatter.scatter([r["solver1_lp_mean"]], [r["solver1_mean"]], color=color, marker="o", s=s, zorder=3, edgecolor="white", linewidth=0.3)
            if r["solver2_lp_mean"] is not None and r["solver2_mean"] is not None:
                ax_scatter.scatter([r["solver2_lp_mean"]], [r["solver2_mean"]], color=color, marker="s", s=s, zorder=3, edgecolor="white", linewidth=0.3)
    ax_scatter.set_xlabel("mean LP solves / instance")
    ax_scatter.set_ylabel(r"final $|E| / n$")

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="dimgray", markeredgecolor="dimgray", label="Solver 1", markersize=5.5),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="dimgray", markeredgecolor="dimgray", label="Solver 2", markersize=5.5),
    ]
    for k0 in k0_list:
        legend_handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="dimgray",
                                      markeredgecolor="dimgray", label=rf"$k_0={k0}$", markersize=K0_MARKERSIZE[k0]))
    for dim in DIMS:
        legend_handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=DIM_COLOR[dim],
                                      markeredgecolor=DIM_COLOR[dim], label=f"dim={dim}", markersize=5.5))
    fig.legend(handles=legend_handles, loc="outside upper right", ncol=3, columnspacing=1.0, handletextpad=0.4)

    fig.savefig(os.path.join(FIG_DIR, outbase + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, outbase + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- figure A3 (k0 sweep)

def build_figA3_data(k0_list=None):
    k0_list = list(k0_list) if k0_list is not None else list(K0_GRID)
    data = {}
    for dim in DIMS:
        edges, lps = [], []
        oracle_edges, oracle_lps = [], []
        for k0 in k0_list:
            r = LOCAL.get((dim, "ranking", MAIN_CHECKPOINT, k0))
            o = LOCAL.get((dim, "u*_oracle", "n/a", k0))
            edges.append(f(r["final_edges_over_n_mean"]) if r else np.nan)
            lps.append(f(r["lp_solves_mean"]) if r else np.nan)
            oracle_edges.append(f(o["final_edges_over_n_mean"]) if o else np.nan)
            oracle_lps.append(f(o["lp_solves_mean"]) if o else np.nan)
        data[dim] = dict(edges=np.array(edges), lps=np.array(lps),
                          oracle_edges=np.array(oracle_edges), oracle_lps=np.array(oracle_lps))
    return data


def print_figA3_table(data, k0_list=None):
    k0_list = list(k0_list) if k0_list is not None else list(K0_GRID)
    print(f"\n=== Figure A3 (ranking, Solver 2, checkpoint={MAIN_CHECKPOINT}) ===")
    print(f"{'dim':>5} {'k0':>4} {'|E|/n':>10} {'LP solves':>10} {'oracle |E|/n':>13} {'oracle LP':>10}")
    for dim in DIMS:
        d = data[dim]
        for ki, k0 in enumerate(k0_list):
            print(f"{dim:>5} {k0:>4} {d['edges'][ki]:10.4f} {d['lps'][ki]:10.4f} {d['oracle_edges'][ki]:13.4f} {d['oracle_lps'][ki]:10.4f}")


def plot_figA3(data, outbase, k0_list=None):
    k0_list = list(k0_list) if k0_list is not None else list(K0_GRID)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
    ax_a, ax_b = axes
    x = np.arange(len(k0_list))
    for dim in DIMS:
        d = data[dim]
        color = DIM_COLOR[dim]
        ax_a.plot(x, d["edges"], color=color, marker="o", markersize=4, linewidth=1.3, label=f"dim={dim}")
        ax_a.plot(x, d["oracle_edges"], color=color, marker="D", markersize=3, linewidth=0.9, linestyle="--")
        ax_b.plot(x, d["lps"], color=color, marker="o", markersize=4, linewidth=1.3)
        ax_b.plot(x, d["oracle_lps"], color=color, marker="D", markersize=3, linewidth=0.9, linestyle="--")
    for ax in (ax_a, ax_b):
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in k0_list])
        ax.set_xlabel(r"$k_0$")
    ax_a.set_ylabel(r"final $|E| / n$")
    ax_b.set_ylabel("mean LP solves / instance")

    dim_handles = [Line2D([0], [0], color=DIM_COLOR[d], marker="o", linewidth=1.3, label=f"dim={d}") for d in DIMS]
    style_handles = [
        Line2D([0], [0], color="black", marker="o", linewidth=1.3, label="ranking (Solver 2)"),
        Line2D([0], [0], color="black", marker="D", linewidth=0.9, linestyle="--", label=r"$u^\star$ oracle (Solver 2)"),
    ]
    fig.legend(handles=dim_handles + style_handles, loc="outside right upper")

    fig.savefig(os.path.join(FIG_DIR, outbase + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, outbase + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- main

def main():
    report = {}

    # Figure 1 (main text, k0=5)
    series1, ideal1, missing1 = build_fig1_table(MAIN_CHECKPOINT, MAIN_K0)
    print_numbers_table("Figure 1: sparsity by dimension", series1, ideal1, MAIN_CHECKPOINT, MAIN_K0)
    assert not missing1, f"Figure 1 (main text) has unexpected missing cells: {missing1}"
    yscale1 = plot_fig1(series1, ideal1, MAIN_CHECKPOINT, "fig1_sparsity", MAIN_K0)
    report["fig1"] = dict(series=series1, ideal=ideal1, missing=missing1, checkpoint=MAIN_CHECKPOINT, k0=MAIN_K0, yscale=yscale1)

    # Figure A1 (best-val, k0=5)
    seriesA1, idealA1, missingA1 = build_fig1_table("best_val", MAIN_K0)
    print_numbers_table("Figure A1: sparsity by dimension (best-val)", seriesA1, idealA1, "best_val", MAIN_K0)
    print(f"Missing cells (best-val checkpoint not available / not in main table): {missingA1}")
    yscaleA1 = plot_fig1(seriesA1, idealA1, "best_val", "figA1_sparsity_bestval", MAIN_K0)
    report["figA1"] = dict(series=seriesA1, ideal=idealA1, missing=missingA1, checkpoint="best_val", k0=MAIN_K0, yscale=yscaleA1)

    # Figure 2 (ranking, k0=5)
    rows2, missing2 = build_fig2_data("ranking", MAIN_CHECKPOINT, MAIN_K0)
    print_fig2_table("Figure 2: repair comparison (ranking)", rows2, MAIN_K0)
    assert not missing2, f"Figure 2 (main text) has unexpected missing cells for dims: {missing2}"
    plot_fig2(rows2, "fig2_repair", "ranking", MAIN_K0)
    report["fig2"] = rows2

    # Figure A2 (MSE / baseline, k0=5)
    rowsA2, missingA2 = build_fig2_data("baseline", MAIN_CHECKPOINT, MAIN_K0)
    print_fig2_table("Figure A2: repair comparison (MSE)", rowsA2, MAIN_K0)
    assert not missingA2, f"Figure A2 has unexpected missing cells for dims: {missingA2}"
    plot_fig2(rowsA2, "figA2_repair_mse", "baseline (MSE)", MAIN_K0)
    report["figA2"] = rowsA2

    # Figure A3 (k0 sweep, ranking + oracle)
    dataA3 = build_figA3_data()
    print_figA3_table(dataA3)
    plot_figA3(dataA3, "figA3_k0")
    report["figA3"] = dataA3

    # ---- NEW: per-k0 Figure 1 / Figure 2 ----
    report["fig1_per_k0"] = {}
    report["fig2_per_k0"] = {}
    per_k0_fig1 = {}
    per_k0_fig2_rows = {}
    for k0 in K0_GRID:
        series_k, ideal_k, missing_k = build_fig1_table(MAIN_CHECKPOINT, k0)
        print_numbers_table(f"Figure 1 (k0={k0}): sparsity by dimension", series_k, ideal_k, MAIN_CHECKPOINT, k0)
        assert not missing_k, f"fig1_sparsity_k0{k0} has unexpected missing cells: {missing_k}"
        yscale_k = plot_fig1(series_k, ideal_k, MAIN_CHECKPOINT, f"fig1_sparsity_k0{k0}", k0)
        report["fig1_per_k0"][k0] = dict(series=series_k, ideal=ideal_k, yscale=yscale_k)
        per_k0_fig1[k0] = (series_k, ideal_k)

        rows_k, missing_rows_k = build_fig2_data("ranking", MAIN_CHECKPOINT, k0)
        print_fig2_table(f"Figure 2 (k0={k0}): repair comparison (ranking)", rows_k, k0)
        assert not missing_rows_k, f"fig2_repair_k0{k0} has unexpected missing cells for dims: {missing_rows_k}"
        plot_fig2(rows_k, f"fig2_repair_k0{k0}", "ranking", k0)
        report["fig2_per_k0"][k0] = rows_k
        per_k0_fig2_rows[k0] = rows_k

    # ---- NEW: combined all-k0 Figure 1 / Figure 2 (unchanged, k0 in {2,5,10}) ----
    yscale1_all = plot_fig1_allk0(per_k0_fig1, MAIN_CHECKPOINT, "fig1_sparsity_allk0")
    report["fig1_allk0_yscale"] = yscale1_all

    plot_fig2_allk0(per_k0_fig2_rows, "fig2_repair_allk0", "ranking")

    # ======================================================================
    # k0=1 additions (this task): fig1_sparsity_k01, fig1_sparsity_allk0_withk01,
    # figA3_k0_withk01, fig2_repair_k01, fig2_repair_allk0_withk01. Old files
    # above are untouched (same calls, same K0_GRID=[2,5,10] as before).
    # ======================================================================

    # fig1_sparsity_k01 (new filename -- Figure 1 didn't have a k0=1 panel before)
    series_k1, ideal_k1, missing_k1 = build_fig1_table(MAIN_CHECKPOINT, 1)
    print_numbers_table("Figure 1 (k0=1): sparsity by dimension", series_k1, ideal_k1, MAIN_CHECKPOINT, 1)
    assert not missing_k1, f"fig1_sparsity_k01 has unexpected missing cells: {missing_k1}"
    yscale_k1 = plot_fig1(series_k1, ideal_k1, MAIN_CHECKPOINT, "fig1_sparsity_k01", 1)
    report["fig1_per_k0"][1] = dict(series=series_k1, ideal=ideal_k1, yscale=yscale_k1)
    per_k0_fig1[1] = (series_k1, ideal_k1)

    # fig2_repair_k01 (new filename)
    rows_k1, missing_rows_k1 = build_fig2_data("ranking", MAIN_CHECKPOINT, 1)
    print_fig2_table("Figure 2 (k0=1): repair comparison (ranking)", rows_k1, 1)
    assert not missing_rows_k1, f"fig2_repair_k01 has unexpected missing cells for dims: {missing_rows_k1}"
    plot_fig2(rows_k1, "fig2_repair_k01", "ranking", 1)
    report["fig2_per_k0"][1] = rows_k1
    per_k0_fig2_rows[1] = rows_k1

    # fig1_sparsity_allk0_withk01 -- four panels, k0 in {1,2,5,10}
    yscale1_all_k01 = plot_fig1_allk0(per_k0_fig1, MAIN_CHECKPOINT, "fig1_sparsity_allk0_withk01", k0_list=K0_ALL)
    report["fig1_allk0_withk01_yscale"] = yscale1_all_k01

    # figA3_k0_withk01 -- x-axis k0 in {1,2,5,10}
    dataA3_k01 = build_figA3_data(k0_list=K0_ALL)
    print_figA3_table(dataA3_k01, k0_list=K0_ALL)
    plot_figA3(dataA3_k01, "figA3_k0_withk01", k0_list=K0_ALL)
    report["figA3_withk01"] = dataA3_k01

    # fig2_repair_allk0_withk01 -- four bar panels (k0=1..10) + combined scatter
    # (Solver 1's k0=1 panel is present -- step 0 (adaptive_results_sparse_k0_1/)
    # was run, not skipped; see FIGURES.md for the identity this revealed.)
    plot_fig2_allk0(per_k0_fig2_rows, "fig2_repair_allk0_withk01", "ranking", k0_list=K0_ALL)

    write_figures_md(report)
    print("\nAll figures written to figures_paper/. FIGURES.md written.")


def write_figures_md(report):
    def fmt(v):
        return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"

    def fig1_table_block(series, ideal):
        lines = ["| dim | ranking (mean±std, n) | MSE (mean±std, n) | cost-only | u*-oracle | ideal per-point (ranking) |",
                 "|---|---|---|---|---|---|"]
        for idx, dim in enumerate(DIMS):
            rk, rn = series["ranking"]["mean"][idx], series["ranking"]["n_used"][idx]
            mk, mn = series["baseline"]["mean"][idx], series["baseline"]["n_used"][idx]
            rk_std, mk_std = series["ranking"]["std"][idx], series["baseline"]["std"][idx]
            lines.append(f"| {dim} | {fmt(rk)}±{fmt(rk_std)} (n={rn}) | {fmt(mk)}±{fmt(mk_std)} (n={mn}) | "
                         f"{fmt(series['cost_only']['mean'][idx])} | {fmt(series['u*_oracle']['mean'][idx])} | {fmt(ideal[idx])} |")
        return lines

    def fig2_table_block(rows):
        lines = [r"| dim | Solver 1 \|E\|/n (mean±std, n) | Solver 2 \|E\|/n (mean±std, n) | ideal | Solver 1 LP solves | Solver 2 LP solves |",
                 "|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['dim']} | {fmt(r['solver1_mean'])}±{fmt(r['solver1_std'])} (n={r['n_used_s1']}) | "
                         f"{fmt(r['solver2_mean'])}±{fmt(r['solver2_std'])} (n={r['n_used_s2']}) | {fmt(r['ideal'])} | "
                         f"{fmt(r['solver1_lp_mean'])} | {fmt(r['solver2_lp_mean'])} |")
        return lines

    lines = []
    lines.append("# Paper figures: adaptive solver, local Hall repair")
    lines.append("")
    lines.append(
        "All figures in this folder are built by `make_paper_figures.py` from "
        "already-saved outputs only -- no reruns, no training, no new solver "
        "calls. Every plotted number is read directly from one of the four "
        "source CSVs below and cross-checked (exact match, 1e-9 relative "
        "tolerance) against a second, independently-built copy of the same "
        "number before any plotting happens; the script raises if any "
        "cross-check fails, and raises if any last-epoch figure (all of "
        "them except Figure A1) would have a missing (dim, method) cell. "
        "\"Solver 1\" = global sparse doubling (`adaptive_results_sparse/`); "
        "\"Solver 2\" = local Hall-set repair (`adaptive_results_local/`, "
        "`hall_set_growth` variant). Seed counts (`n_used`) are reported in "
        "the tables and captions below, not annotated on the plots -- an "
        "earlier version of this script drew \"n=2\" labels directly on the "
        "markers, which overlapped neighboring series; that annotation was "
        "removed project-wide in this revision."
    )
    lines.append("")
    lines.append("## Data sources")
    lines.append("")
    lines.append(f"- Solver 2 (local Hall repair): `{LOCAL_SUMMARY_PATH}`, `{SIDE_BY_SIDE_PATH}`")
    lines.append(f"- Solver 1 (global doubling): `{SPARSE_SUMMARY_PATH}`")
    lines.append(f"- Ideal per-point graph: `{IDEAL_TABLE_PATH}`")
    lines.append(f"- Solver 2, k0=1: `{LOCAL_K0_1_SUMMARY_PATH}`, `{LOCAL_K0_1_SBS_PATH}` (`adaptive_results_local_k0_1/`, "
                 "built in an earlier task, read-only here)")
    lines.append(f"- Solver 1, k0=1: `{SPARSE_K0_1_SUMMARY_PATH}` (`adaptive_results_sparse_k0_1/`, step 0 of this "
                 "task -- same 43-task universe as `adaptive_results_sparse/`, 20-instance check passed before the "
                 "full run, full run: 43/43 tasks, 0 solver failures, 0 capped)")
    lines.append(
        "- Collapse rule / seed handling: centered R^2 < 0.05, redetermined per "
        "checkpoint type, exactly as already applied when the three tables "
        "above were built (see `analysis/ANALYSIS_REPORT.md`). This script "
        "reads each table's own `n_used`/`n_collapsed`/`collapsed_labels` "
        "columns rather than redetermining collapse."
    )
    lines.append("")

    # Figure 1
    lines.append("## Figure 1 -- fig1_sparsity.pdf / .png")
    lines.append("")
    lines.append(f"Settings: k0={MAIN_K0}, checkpoint={MAIN_CHECKPOINT}, dims={DIMS}, ranking/MSE error "
                 "bars = std over non-collapsed seeds (n used per cell in the table below).")
    lines.append(f"y-axis: {report['fig1']['yscale']}-scaled "
                 f"({'values span more than 10x across series' if report['fig1']['yscale']=='log' else 'values span less than 10x across series'}, "
                 "including the full-graph reference at 100).")
    lines.append("")
    lines += fig1_table_block(report["fig1"]["series"], report["fig1"]["ideal"])
    lines.append("")
    lines.append("**Caption draft:** Final adaptive-solver graph size (|E|/n) by feature "
                 "dimension under Solver 2 (local Hall repair, k0=5, last-epoch checkpoints): both "
                 "learned models stay well under the full graph (|E|/n=100) and close to the ideal "
                 "per-point budget, while the cost-only screen needs visibly more edges.")
    lines.append("")

    # Figure A1
    lines.append("## Figure A1 -- figA1_sparsity_bestval.pdf / .png")
    lines.append("")
    lines.append("Same as Figure 1, with ranking/MSE/ideal-per-point(ranking) read from best-validation "
                 "checkpoints where available (u*-oracle and cost-only have no checkpoint concept and "
                 "are repeated unchanged from Figure 1).")
    missingA1 = report["figA1"]["missing"]
    lines.append(f"**Missing cells:** {missingA1 if missingA1 else 'none'} -- dim=5 has no best-val "
                 "checkpoint in the main table at all (only last-epoch runs exist for dim=5), and "
                 "dim=128's baseline (MSE) model has no best-val checkpoint in the main table "
                 "(only its ranking counterpart does); see `analysis/ANALYSIS_REPORT.md` step 4 for "
                 "the same two gaps noted independently there.")
    lines.append("")
    lines += fig1_table_block(report["figA1"]["series"], report["figA1"]["ideal"])
    lines.append("")
    lines.append("**Caption draft:** Figure 1 repeated with best-validation checkpoints where they "
                 "exist (dim=5 and dim=128-MSE have none); results are consistent with the "
                 "last-epoch picture.")
    lines.append("")

    # Figure 2
    lines.append("## Figure 2 -- fig2_repair.pdf / .png")
    lines.append("")
    lines.append(f"Settings: ranking model only, k0={MAIN_K0}, checkpoint={MAIN_CHECKPOINT}. Panel (a) "
                 "error bars = std over non-collapsed seeds for Solver 1 and Solver 2 (ideal per-point "
                 "has no seed variation -- same ideal budget regardless of which run produced the "
                 "score). Panel (b): one point per (solver, dimension), marker = solver, color = "
                 "dimension (also direct-labeled by dimension number next to each point).")
    lines.append("")
    lines += fig2_table_block(report["fig2"])
    lines.append("")
    lines.append("**Caption draft:** Local Hall-set repair (Solver 2) cuts the ranking model's final "
                 "graph substantially versus global doubling (Solver 1) in every dimension while "
                 "using more LP solves per instance, landing roughly between global doubling and the "
                 "ideal per-point budget on both axes.")
    lines.append("")

    # Figure A2
    lines.append("## Figure A2 -- figA2_repair_mse.pdf / .png")
    lines.append("")
    lines.append("Same as Figure 2, for the MSE (baseline) model instead of ranking.")
    lines.append("")
    lines += fig2_table_block(report["figA2"])
    lines.append("")
    lines.append("**Caption draft:** The same repair comparison for the MSE model shows the same "
                 "qualitative pattern as the ranking model (Figure 2), with uniformly larger graphs "
                 "at every dimension, consistent with the rest of this project's ranking-vs-MSE "
                 "sparsity findings.")
    lines.append("")

    # Figure A3
    lines.append("## Figure A3 -- figA3_k0.pdf / .png")
    lines.append("")
    lines.append(f"Settings: ranking model, Solver 2, checkpoint={MAIN_CHECKPOINT}, k0 in {K0_GRID}, "
                 "one line per dimension (solid), plus the u*-oracle under the same solver and k0 "
                 "grid (dashed, same color per dimension).")
    lines.append("")
    lines.append(r"| dim | k0 | final \|E\|/n (ranking) | LP solves (ranking) | final \|E\|/n (oracle) | LP solves (oracle) |")
    lines.append("|---|---|---|---|---|---|")
    for dim in DIMS:
        d = report["figA3"][dim]
        for ki, k0 in enumerate(K0_GRID):
            lines.append(f"| {dim} | {k0} | {fmt(d['edges'][ki])} | {fmt(d['lps'][ki])} | "
                         f"{fmt(d['oracle_edges'][ki])} | {fmt(d['oracle_lps'][ki])} |")
    lines.append("")
    lines.append("**Caption draft:** Under local Hall repair, increasing k0 trades more starting "
                 "edges for fewer LP solves for the ranking model at every dimension, while the "
                 "u*-oracle's graph is essentially unaffected by k0 (its starting screen is already "
                 "matching-feasible).")
    lines.append("")

    # NEW: per-k0 Figure 1
    lines.append("## Per-k0 Figure 1 -- fig1_sparsity_k0{2,5,10}.pdf / .png")
    lines.append("")
    lines.append("Figure 1 repeated at each k0 individually (same settings/style/data sources as "
                 "Figure 1, varying only k0). `fig1_sparsity_k05` is the same content as the main-text "
                 "`fig1_sparsity` under a systematic filename.")
    lines.append("")
    for k0 in K0_GRID:
        d = report["fig1_per_k0"][k0]
        lines.append(f"### k0={k0} (`fig1_sparsity_k0{k0}.pdf/.png`, y-axis {d['yscale']}-scaled)")
        lines.append("")
        lines += fig1_table_block(d["series"], d["ideal"])
        lines.append("")
    lines.append("**Caption draft (each panel):** Final adaptive-solver graph size (|E|/n) by "
                 "dimension under Solver 2 at the labeled k0; larger k0 gives every method a bigger "
                 "starting screen and a correspondingly bigger final graph (see Figure A3 for the "
                 "accompanying LP-solves trend).")
    lines.append("")

    # NEW: per-k0 Figure 2
    lines.append("## Per-k0 Figure 2 -- fig2_repair_k0{2,5,10}.pdf / .png")
    lines.append("")
    lines.append("Figure 2 repeated at each k0 individually, ranking model only (same settings/style/"
                 "data sources as Figure 2, varying only k0).")
    lines.append("")
    for k0 in K0_GRID:
        lines.append(f"### k0={k0} (`fig2_repair_k0{k0}.pdf/.png`)")
        lines.append("")
        lines += fig2_table_block(report["fig2_per_k0"][k0])
        lines.append("")
    lines.append("**Caption draft (each panel):** At the labeled k0, Solver 2 (local Hall repair) "
                 "produces a substantially smaller final graph than Solver 1 (global doubling) for "
                 "every dimension, at the cost of more LP solves per instance.")
    lines.append("")

    # NEW: combined Figure 1
    lines.append("## Combined Figure 1 -- fig1_sparsity_allk0.pdf / .png")
    lines.append("")
    lines.append(f"Three panels side by side (k0 = {K0_GRID}), ranking/MSE/cost-only/oracle/ideal "
                 "under Solver 2, shared y-axis "
                 f"({report['fig1_allk0_yscale']}-scaled, same scale and limits across panels), one "
                 "shared legend. Data and numbers are identical to the three per-k0 Figure 1 tables "
                 "above -- this figure only changes the layout (one combined panel row instead of "
                 "three separate files).")
    lines.append("")
    lines.append("**Caption draft:** Final adaptive-solver graph size by dimension under Solver 2, "
                 "side by side across k0 = 2, 5, 10 on a shared scale: the ordering of methods "
                 "(ideal < oracle < ranking < MSE <~ cost-only) is stable across k0, while the "
                 "absolute graph size grows with k0 for every method except the oracle.")
    lines.append("")

    # NEW: combined Figure 2
    lines.append("## Combined Figure 2 -- fig2_repair_allk0.pdf / .png")
    lines.append("")
    lines.append("Top row: Figure 2 panel (a) (grouped bars, Solver 1 / Solver 2 / ideal, ranking "
                 "model, shared y-axis across k0 panels) for each k0 in "
                 f"{K0_GRID}. Bottom: one trade-off scatter (final |E|/n vs. mean LP solves/instance) "
                 "with every (solver, dimension, k0) point from the three per-k0 Figure 2 tables "
                 "above -- marker shape = solver (circle = Solver 1, square = Solver 2), color = "
                 "dimension, marker size = k0 (larger marker = larger k0; see legend). Data and "
                 "numbers are identical to the three per-k0 Figure 2 tables above.")
    lines.append("")
    lines.append("**Caption draft:** Across every k0 tested, local Hall repair (Solver 2) gives the "
                 "ranking model a substantially smaller final graph than global doubling (Solver 1) "
                 "for more LP solves per instance; the trade-off scatter shows this pattern holding "
                 "at every dimension and shrinking in absolute terms as k0 decreases.")
    lines.append("")

    # ================= k0=1 additions =================

    k1 = report["fig1_per_k0"][1]
    lines.append("## k0=1 addition: fig1_sparsity_k01.pdf / .png")
    lines.append("")
    lines.append("Figure 1 at k0=1 (new -- Figure 1 previously only had k0 in {2,5,10}). Same settings/style/"
                 "data sources as the other per-k0 Figure 1 files, reading Solver 2's k0=1 run "
                 "(`adaptive_results_local_k0_1/`).")
    lines.append("")
    lines += fig1_table_block(k1["series"], k1["ideal"])
    lines.append("")
    lines.append("**Caption draft:** Final adaptive-solver graph size (|E|/n) by dimension under Solver 2 at "
                 "k0=1, the sparsest starting screen tested: both learned models stay well under the full "
                 "graph, though -- counter-intuitively -- k0=1 is *not* the closest any k0 gets to the ideal "
                 "per-point budget; k0=2 is uniformly closer across all four dimensions (ranking/ideal ratio "
                 "e.g. dim=5: 3.26x at k0=1 vs 3.03x at k0=2), because the extra repair+pricing edges k0=1 "
                 "needs to reach feasibility outweigh its smaller starting screen (see "
                 "`fig1_sparsity_allk0_withk01.pdf/.png` and `figA3_k0_withk01.pdf/.png`).")
    lines.append("")

    r1 = report["fig2_per_k0"][1]
    lines.append("## k0=1 addition: fig2_repair_k01.pdf / .png")
    lines.append("")
    lines.append("Figure 2 at k0=1 (new), ranking model only. Solver 1's k0=1 numbers come from "
                 "`adaptive_results_sparse_k0_1/` (step 0 of this task, run and verified before plotting).")
    lines.append("")
    lines += fig2_table_block(r1)
    lines.append("")
    lines.append(
        "**Notable (Solver 1 only):** at k0=1, every Solver-1 (global-doubling) number in this table is "
        "**numerically identical** to its k0=2 counterpart in `fig2_repair_k02.pdf/.png`'s table -- this is "
        "an exact, expected property of `eval_adaptive_sparse.adaptive_solve_sparse`'s doubling rule "
        "(`k = min(k*2, n)`), not a coincidence of this data: starting from k0=1, if the bidirectional "
        "top-1 screen lacks a perfect matching (true for every instance checked here, learned models and "
        "oracle alike), the solver immediately re-derives the bidirectional top-2 screen and proceeds "
        "exactly as if it had started at k0=2, so k0=1 and k0=2 give byte-identical Solver-1 results "
        "whenever k0=1 alone is infeasible. Solver 2 (local Hall repair) has no such skip -- it repairs "
        "the k0=1 screen directly -- so its k0=1 numbers in this table are genuinely new."
    )
    lines.append("")

    lines.append("## k0=1 addition: fig1_sparsity_allk0_withk01.pdf / .png")
    lines.append("")
    lines.append(f"`fig1_sparsity_allk0.pdf/.png` extended from 3 panels (k0 in {K0_GRID}) to 4 panels "
                 f"(k0 in {K0_ALL}), shared y-axis "
                 f"({report['fig1_allk0_withk01_yscale']}-scaled, same scale and limits across all four panels), "
                 "one shared legend. The old 3-panel file is unchanged; this is a separate file. Per-panel "
                 "numbers are identical to the four per-k0 Figure 1 tables (main `fig1_sparsity` table for "
                 "k0=5, the two other per-k0 tables above, and the k0=1 table just above).")
    lines.append("")
    lines.append("**Caption draft:** Final adaptive-solver graph size by dimension under Solver 2, side by "
                 "side across k0 = 1, 2, 5, 10 on a shared scale: the method ordering (ideal < oracle < "
                 "ranking < MSE <~ cost-only) is stable across all four k0, graph size is non-monotonic in "
                 "k0 (the k0=2 panel is visibly sparser than k0=1 for ranking/MSE/cost-only, before growing "
                 "again at k0=5 and k0=10), and k0=2 -- not k0=1 -- sits closest to the ideal per-point "
                 "budget of the four k0 tested.")
    lines.append("")

    lines.append("## k0=1 addition: figA3_k0_withk01.pdf / .png")
    lines.append("")
    lines.append(f"`figA3_k0.pdf/.png` extended from k0 in {K0_GRID} to k0 in {K0_ALL} on the x-axis. Same "
                 "ranking-model-under-Solver-2 and u*-oracle-under-Solver-2 series as the original figure. "
                 "The old 3-point-x-axis file is unchanged; this is a separate file.")
    lines.append("")
    lines.append(r"| dim | k0 | final \|E\|/n (ranking) | LP solves (ranking) | final \|E\|/n (oracle) | LP solves (oracle) |")
    lines.append("|---|---|---|---|---|---|")
    for dim in DIMS:
        d = report["figA3_withk01"][dim]
        for ki, k0 in enumerate(K0_ALL):
            lines.append(f"| {dim} | {k0} | {fmt(d['edges'][ki])} | {fmt(d['lps'][ki])} | "
                         f"{fmt(d['oracle_edges'][ki])} | {fmt(d['oracle_lps'][ki])} |")
    lines.append("")
    lines.append("**Caption draft:** Extending the k0 sweep down to k0=1: LP solves increase monotonically "
                 "as k0 decreases for both series, as before, but final |E|/n does *not* decrease "
                 "monotonically -- it dips to its minimum at k0=2 and is actually *higher* at k0=1, for both "
                 "the ranking model and the u*-oracle, at every dimension. This matches the edge-decomposition "
                 "finding in `adaptive_results_local_k0_1/REPORT.md`: the oracle's top-1 screen is the one "
                 "k0 value where even the oracle needs Hall repair (0 repair edges at k0 >= 2, ~0.8 edges/"
                 "point at k0=1), and that extra repair+pricing more than offsets k0=1's smaller starting "
                 "screen.")
    lines.append("")

    lines.append("## k0=1 addition: fig2_repair_allk0_withk01.pdf / .png")
    lines.append("")
    lines.append(f"`fig2_repair_allk0.pdf/.png` extended from 3 bar panels (k0 in {K0_GRID}) to 4 bar panels "
                 f"(k0 in {K0_ALL}), shared y-axis across all four; the bottom trade-off scatter now includes "
                 "every (solver, dimension, k0=1) point as well (same marker/color/size encoding -- k0=1 "
                 "gets the smallest marker size). The old 3-panel file is unchanged; this is a separate file. "
                 "Per-panel numbers are identical to the four per-k0 Figure 2 tables above.")
    lines.append("")
    lines.append("**Caption draft:** Across k0 = 1, 2, 5, 10, local Hall repair (Solver 2) gives the ranking "
                 "model a substantially smaller final graph than global doubling (Solver 1) for more LP "
                 "solves per instance at every k0; the k0=1 bar panel is the one exception to Solver 1's "
                 "usual pattern being visibly different from k0=2's -- as noted above, Solver 1's k0=1 and "
                 "k0=2 bars are numerically identical by construction (the doubling rule skips k=1 whenever "
                 "it is infeasible, which it always is here), so Solver 2 is the only series that actually "
                 "moves between the k0=1 and k0=2 panels.")
    lines.append("")

    lines.append("## Known limitations")
    lines.append("")
    lines.append(
        "- Solver 1's k0=1 numbers equal its k0=2 numbers everywhere in this project's data (see the "
        "`fig2_repair_k01` note above) -- this is a real, verified property of the doubling rule, not a "
        "data-loading bug; it was checked directly against `adaptive_results_sparse/summary_table.csv`'s "
        "k0=2 rows for several (dim, method) cells before being written up here."
    )
    lines.append(
        "- Solver 1's k0=1 run (`adaptive_results_sparse_k0_1/`) has no independent second copy of its own "
        "numbers the way Solver 2's k0=1 run does (`adaptive_results_local_k0_1/side_by_side.csv`); instead "
        "its cross-check recomputes each seed-averaged number directly from `adaptive_results_sparse_k0_1/"
        "per_run/*.json` via a separate code path in `make_paper_figures.py` (not by re-running "
        "`build_tables_k0_1_sparse.py`'s own aggregation)."
    )
    lines.append(
        "- Error bars (Figures 1, A1, 2, A2, and all per-k0/combined variants) resample nothing -- "
        "they are the plain std over the non-collapsed seed-level means already computed in the "
        "source summary tables, per `analysis/ANALYSIS_REPORT.md`'s convention; they are not "
        "bootstrap confidence intervals."
    )
    lines.append(
        "- Seed counts (`n_used`) are given in the tables above (and the `(n=...)` annotations in "
        "each row), not drawn on the plots, to avoid label overlap; cells with n<3 indicate a "
        "collapsed seed was excluded (see `analysis/ANALYSIS_REPORT.md`)."
    )
    lines.append(
        "- Figure 2b / A2b / per-k0 panel-b's dimension palette uses 4 colors in one scatter; since "
        "the dataviz skill's palette validator could not be run in this environment (no `node` "
        "available), each point is also direct-labeled by dimension number so identity never depends "
        "on color alone. The combined `fig2_repair_allk0` scatter (24 points) drops the per-point "
        "labels for legibility and relies on its legend (shape/color/size) instead."
    )
    lines.append(
        "- Oracle and cost-only rows have no checkpoint or seed concept (one fixed score per "
        "dimension, though it does vary with k0); their std is always 0 and `n_used` is always 1, "
        "by construction."
    )
    lines.append(
        "- Figure A3's oracle lines are nearly flat because, per "
        "`adaptive_results_local/ADAPTIVE_LOCAL_REPORT.md` (L3), the oracle's bidirectional top-k0 "
        "starting graph is already matching-feasible at k0 in {2,5,10}, so Solver 1 and Solver 2 "
        "produce byte-identical oracle results at these k0 values; this figure shows Solver 2's "
        "numbers only, which are identical to Solver 1's for the oracle series."
    )
    lines.append("")

    with open(os.path.join(FIG_DIR, "FIGURES.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
