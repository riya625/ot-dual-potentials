"""Diagnostic 1: screen_decomposition.

Decomposes the sparse adaptive solver's final candidate graph
(adaptive_results_sparse/, k0 in {2, 5, 10} -- read-only, no new solver
calls here) into "edges present right after doubling-for-a-perfect-matching"
(= final_edges - edges_added_total, since eval_adaptive_sparse.py's mask is
built once by doubling and then only ever grows via OR'd column-generation
additions, with no rebuild-from-scratch branch -- unlike the big-M version,
the sparse solver has no belt-and-suspenders doubling mid-loop, so this
subtraction is exact) vs "edges added later by column-generation pricing".
Compares the final adaptive graph size to the fixed bidirectional top-k
screen's size at k = k_req (screen.compute_k_req, same convention as
analysis/run_analysis.py), and fits |E|/n ~ c*k for the bidirectional screen
itself (independent of the adaptive solver) per dimension and method.

No training, no inference, no new adaptive-solver calls: this script only
recomputes screen.compute_k_req / screen.build_sparse_graph (cheap,
vectorized numpy) against the already-saved scores and reads the
already-computed adaptive_results_sparse/per_instance/*.csv files.

Outputs (all under diagnostics/screen_decomposition/, additions only):
  per_instance/<tag>.csv          -- per-instance decomposition + k_req
  summary_table.csv               -- aggregated per dim/method/checkpoint/k0
  screen_fit.csv                  -- c (|E|/n ~ c*k) per dim/method
  scatter_dim<d>_k5.csv           -- raw points backing each scatter figure
  scatter_dim<d>_k5.png           -- final |E|/n vs |E|/n at k_req (k0=5, last_epoch)
  SCREEN_DECOMPOSITION.md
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from diagnostics import _common as common
from screen import build_sparse_graph, compute_k_req

REPO = common.REPO
DIAG_DIR = _THIS_DIR
SPARSE_PER_INSTANCE_DIR = os.path.join(REPO, "adaptive_results_sparse", "per_instance")
PER_INSTANCE_DIR = os.path.join(DIAG_DIR, "per_instance")
os.makedirs(PER_INSTANCE_DIR, exist_ok=True)

FIT_K_GRID = common.K_GRID  # [5, 10, 15, 20, 30], reused from analysis/run_analysis.py
METHOD_DISPLAY = {"baseline": "baseline", "ranking": "ranking", "oracle": "u*_oracle", "cost_only": "cost_only"}


# --------------------------------------------------------- step A: per-instance

def process_task(task):
    dim, method, label, checkpoint, score_source, k0 = task
    tag = common.make_tag(dim, label, checkpoint, k0)
    sparse_csv = os.path.join(SPARSE_PER_INSTANCE_DIR, f"{tag}.csv")
    if not os.path.exists(sparse_csv):
        return tag, f"missing sparse csv: {sparse_csv}"

    sparse_rows = {}
    with open(sparse_csv) as f:
        for r in csv.DictReader(f):
            sparse_rows[int(r["idx"])] = r

    C_all, u_star_all, pi_star_all = common.get_test_data(dim)
    score_all = common.load_score(dim, label, checkpoint, score_source)
    n_instances, n, _ = C_all.shape

    out_rows = []
    for idx in range(n_instances):
        true_support = pi_star_all[idx] > 1e-8
        k_req = compute_k_req(score_all[idx], true_support)
        own_k = max(1, min(n, k_req))
        edges_at_kreq = int(build_sparse_graph(score_all[idx], method="topk_bidirectional", k=own_k).sum())

        srow = sparse_rows[idx]
        final_edges = int(srow["final_edges"])
        edges_added_total = int(srow["edges_added_total"])
        starting_edges = final_edges - edges_added_total
        frac_starting = (starting_edges / final_edges) if final_edges > 0 else None

        out_rows.append({
            "idx": idx, "k0": k0, "n": n,
            "final_edges": final_edges,
            "edges_added_total": edges_added_total,
            "starting_edges": starting_edges,
            "frac_starting_screen": frac_starting,
            "final_k": int(srow["final_k"]),
            "doubling_steps": int(srow["doubling_steps"]),
            "final_edges_over_n": float(srow["final_edges_over_n"]),
            "k_req": k_req,
            "edges_at_kreq": edges_at_kreq,
            "edges_at_kreq_over_n": edges_at_kreq / n,
        })

    out_path = os.path.join(PER_INSTANCE_DIR, f"{tag}.csv")
    fields = list(out_rows[0].keys())
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    return tag, None


def run_step_a():
    tasks = common.build_tasks()
    print(f"step A: {len(tasks)} tasks", flush=True)
    n_workers = min(8, mp.cpu_count())
    errors = []
    with mp.Pool(n_workers) as pool:
        for tag, err in pool.imap_unordered(process_task, tasks):
            if err:
                errors.append((tag, err))
                print(f"  ERROR {tag}: {err}", flush=True)
    if errors:
        raise RuntimeError(f"step A had {len(errors)} errors: {errors}")
    print("step A done", flush=True)


# --------------------------------------------------------- step B: aggregation

def load_instance_csv(dim, label, checkpoint, k0):
    tag = common.make_tag(dim, label, checkpoint, k0)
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


def build_summary(collapse):
    rows = []
    for dim in common.DIMS:
        for checkpoint in ("last_epoch", "best_val"):
            for method in ("baseline", "ranking"):
                labels = common.MAIN_TABLE[dim][method]
                available = [l for l in labels if load_instance_csv(dim, l, checkpoint, common.K0_GRID[0]) is not None]
                if not available:
                    continue
                collapsed_labels = [l for l in available if collapse.get((dim, l, checkpoint)) is True]
                non_collapsed = [l for l in available if collapse.get((dim, l, checkpoint)) is False]
                for k0 in common.K0_GRID:
                    data = [load_instance_csv(dim, l, checkpoint, k0) for l in non_collapsed]
                    data = [d for d in data if d is not None]
                    if not data:
                        continue
                    frac_starting_all = np.concatenate([col(d, "frac_starting_screen") for d in data])
                    final_k_all = np.concatenate([col(d, "final_k") for d in data])
                    final_edges_over_n_all = np.concatenate([col(d, "final_edges_over_n") for d in data])
                    edges_at_kreq_over_n_all = np.concatenate([col(d, "edges_at_kreq_over_n") for d in data])
                    rows.append({
                        "dim": dim, "method": method, "checkpoint": checkpoint, "k0": k0,
                        "n_available": len(available), "n_collapsed": len(collapsed_labels), "n_used": len(non_collapsed),
                        "collapsed_labels": ";".join(collapsed_labels),
                        "mean_frac_starting_screen": float(frac_starting_all.mean()),
                        "std_frac_starting_screen": float(frac_starting_all.std()),
                        "final_k_median": float(np.median(final_k_all)),
                        "final_k_p90": float(np.percentile(final_k_all, 90)),
                        "final_k_max": float(final_k_all.max()),
                        "mean_final_edges_over_n": float(final_edges_over_n_all.mean()),
                        "mean_edges_at_kreq_over_n": float(edges_at_kreq_over_n_all.mean()),
                    })
        for method, label in (("u*_oracle", "u_star_oracle"), ("cost_only", "cost_only")):
            for k0 in common.K0_GRID:
                d = load_instance_csv(dim, label, "n/a", k0)
                if d is None:
                    continue
                frac_starting_all = col(d, "frac_starting_screen")
                final_k_all = col(d, "final_k")
                final_edges_over_n_all = col(d, "final_edges_over_n")
                edges_at_kreq_over_n_all = col(d, "edges_at_kreq_over_n")
                rows.append({
                    "dim": dim, "method": method, "checkpoint": "n/a", "k0": k0,
                    "n_available": 1, "n_collapsed": 0, "n_used": 1, "collapsed_labels": "",
                    "mean_frac_starting_screen": float(frac_starting_all.mean()),
                    "std_frac_starting_screen": float(frac_starting_all.std()),
                    "final_k_median": float(np.median(final_k_all)),
                    "final_k_p90": float(np.percentile(final_k_all, 90)),
                    "final_k_max": float(final_k_all.max()),
                    "mean_final_edges_over_n": float(final_edges_over_n_all.mean()),
                    "mean_edges_at_kreq_over_n": float(edges_at_kreq_over_n_all.mean()),
                })
    return rows


def write_summary(rows):
    fields = list(rows[0].keys())
    with open(os.path.join(DIAG_DIR, "summary_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# --------------------------------------------------------- step C: screen fit

def density_at_k_grid(score_all, n):
    out = np.zeros((score_all.shape[0], len(FIT_K_GRID)))
    for j, k in enumerate(FIT_K_GRID):
        kk = max(1, min(n, k))
        for idx in range(score_all.shape[0]):
            out[idx, j] = build_sparse_graph(score_all[idx], method="topk_bidirectional", k=kk).sum() / n
    return out


def compute_screen_fit(collapse):
    base_tasks = common.unique_base_tasks()
    per_label_data = {}  # (dim, label, checkpoint, score_source) -> (method, density matrix)
    for dim, method, label, checkpoint, score_source in base_tasks:
        score_all = common.load_score(dim, label, checkpoint, score_source)
        C_all, _, _ = common.get_test_data(dim)
        n = C_all.shape[1]
        dens = density_at_k_grid(score_all, n)
        per_label_data[(dim, label, checkpoint, score_source)] = (method, dens)

    def fit_c(k_arr, d_arr):
        c = float(np.sum(k_arr * d_arr) / np.sum(k_arr ** 2))
        resid = d_arr - c * k_arr
        return c, float(np.sqrt(np.mean(resid ** 2)))

    fit_rows = []
    for dim in common.DIMS:
        for method in ("baseline", "ranking"):
            labels = common.MAIN_TABLE[dim][method]
            pooled_k, pooled_d, used = [], [], []
            for label in labels:
                for checkpoint in ("last_epoch", "best_val"):
                    key = (dim, label, checkpoint, "r_hat")
                    if key not in per_label_data:
                        continue
                    if collapse.get((dim, label, checkpoint)) is True:
                        continue
                    _m, dens = per_label_data[key]
                    pooled_k.append(np.tile(np.array(FIT_K_GRID, dtype=float), dens.shape[0]))
                    pooled_d.append(dens.ravel())
                    used.append(f"{label}/{checkpoint}")
            if not pooled_k:
                continue
            k_arr = np.concatenate(pooled_k)
            d_arr = np.concatenate(pooled_d)
            c, rmse = fit_c(k_arr, d_arr)
            fit_rows.append({"dim": dim, "method": method, "c": c, "resid_rmse": rmse,
                              "n_points": len(k_arr), "labels_used": ";".join(used)})
        for method_key, label, score_source in (("oracle", "u_star_oracle", "r_ustar"), ("cost_only", "cost_only", "C")):
            key = None
            for chk in ("last_epoch", "best_val", "n/a"):
                k2 = (dim, label, chk, score_source)
                if k2 in per_label_data:
                    key = k2
                    break
            if key is None:
                continue
            _m, dens = per_label_data[key]
            k_arr = np.tile(np.array(FIT_K_GRID, dtype=float), dens.shape[0])
            d_arr = dens.ravel()
            c, rmse = fit_c(k_arr, d_arr)
            fit_rows.append({"dim": dim, "method": METHOD_DISPLAY[method_key], "c": c, "resid_rmse": rmse,
                              "n_points": len(k_arr), "labels_used": label})
    return fit_rows


def write_screen_fit(rows):
    fields = list(rows[0].keys())
    with open(os.path.join(DIAG_DIR, "screen_fit.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# --------------------------------------------------------- step D: scatter plots

def make_scatters(collapse):
    for dim in common.DIMS:
        checkpoint = "last_epoch"
        fig, ax = plt.subplots(figsize=(5, 5))
        pts_rows = []
        for method, color in (("baseline", "tab:orange"), ("ranking", "tab:blue")):
            labels = [l for l in common.MAIN_TABLE[dim][method] if collapse.get((dim, l, checkpoint)) is False]
            xs, ys = [], []
            for label in labels:
                d = load_instance_csv(dim, label, checkpoint, 5)
                if d is None:
                    continue
                xs.append(col(d, "edges_at_kreq_over_n"))
                ys.append(col(d, "final_edges_over_n"))
                for xv, yv in zip(xs[-1], ys[-1]):
                    pts_rows.append({"dim": dim, "method": method, "label": label,
                                      "edges_at_kreq_over_n": xv, "final_edges_over_n": yv})
            if xs:
                ax.scatter(np.concatenate(xs), np.concatenate(ys), s=4, alpha=0.3, color=color, label=method)
        for method_key, label, color, marker in (("oracle", "u_star_oracle", "tab:green", "x"),
                                                   ("cost_only", "cost_only", "tab:red", "+")):
            d = load_instance_csv(dim, label, "n/a", 5)
            if d is None:
                continue
            xv = col(d, "edges_at_kreq_over_n")
            yv = col(d, "final_edges_over_n")
            ax.scatter(xv, yv, s=4, alpha=0.3, color=color, marker=marker, label=METHOD_DISPLAY[method_key])
            for a, b in zip(xv, yv):
                pts_rows.append({"dim": dim, "method": METHOD_DISPLAY[method_key], "label": label,
                                  "edges_at_kreq_over_n": a, "final_edges_over_n": b})

        lims = ax.get_xlim()
        lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.8, label="y=x")
        ax.set_xlabel("fixed bidirectional screen |E|/n at k_req")
        ax.set_ylabel("adaptive solver final |E|/n (k0=5, sparse LP)")
        ax.set_title(f"dim={dim}, last_epoch, k0=5")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(DIAG_DIR, f"scatter_dim{dim}_k5.png"), dpi=150)
        plt.close(fig)

        if pts_rows:
            fields = list(pts_rows[0].keys())
            with open(os.path.join(DIAG_DIR, f"scatter_dim{dim}_k5.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for r in pts_rows:
                    w.writerow(r)


# --------------------------------------------------------- step E: report

def write_report(summary_rows_, fit_rows):
    lines = ["# Diagnostic 1: screen decomposition", ""]
    lines.append(
        "Source: `adaptive_results_sparse/per_instance/*.csv` (read-only; no new "
        "adaptive-solver calls here). `starting_edges = final_edges - edges_added_total` "
        "is exact for the sparse-LP solver (unlike the big-M version, it has no "
        "belt-and-suspenders doubling mid-loop that would rebuild the mask from "
        "scratch after column generation has started -- see eval_adaptive_sparse.py). "
        "`k_req` is `screen.compute_k_req` recomputed from the same saved score "
        "used to seed that task, same convention as `analysis/run_analysis.py`."
    )
    lines.append("")
    lines.append("## Summary table (summary_table.csv)")
    lines.append("")
    lines.append("| dim | method | ckpt | k0 | n_used | n_collapsed | mean frac from starting screen | final k median/p90/max | mean final |E|/n | mean |E|/n at k_req |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in summary_rows_:
        lines.append(
            f"| {r['dim']} | {r['method']} | {r['checkpoint']} | {r['k0']} | {r['n_used']} | {r['n_collapsed']} | "
            f"{r['mean_frac_starting_screen']:.4f}±{r['std_frac_starting_screen']:.4f} | "
            f"{r['final_k_median']:.1f}/{r['final_k_p90']:.1f}/{r['final_k_max']:.0f} | "
            f"{r['mean_final_edges_over_n']:.3f} | {r['mean_edges_at_kreq_over_n']:.3f} |"
        )
    lines.append("")
    lines.append(f"## Bidirectional screen density fit, |E|/n ~ c*k (least squares through the origin, pooled over k in {FIT_K_GRID}, all non-collapsed instances/checkpoints/seeds per dim+method; screen_fit.csv)")
    lines.append("")
    lines.append("| dim | method | c | residual RMSE | n points | labels used |")
    lines.append("|---|---|---|---|---|---|")
    for r in fit_rows:
        lines.append(f"| {r['dim']} | {r['method']} | {r['c']:.4f} | {r['resid_rmse']:.4f} | {r['n_points']} | {r['labels_used']} |")
    lines.append("")
    lines.append("## Scatter plots")
    lines.append("")
    lines.append(
        "`scatter_dim<D>_k5.png` (+ backing `.csv`): final adaptive |E|/n (sparse LP, "
        "k0=5, last-epoch) vs the fixed bidirectional screen's |E|/n at k_req, one point "
        "per (non-collapsed seed, test instance), colored by method; u*-oracle and "
        "cost-only shown too. Dashed line is y=x."
    )
    lines.append("")
    lines.append("## Known limitations")
    lines.append("")
    lines.append(
        "- Scatter plots use last-epoch checkpoint and k0=5 only (best-val and other k0 "
        "values are in summary_table.csv but not plotted).\n"
        "- The screen-density fit pools across both checkpoint types for a given "
        "dim/method (not split by checkpoint), per the task's request to report c "
        "\"per dim and method\".\n"
        "- `final_k_median/p90/max` is pooled over all non-collapsed seeds and all 600 "
        "instances for that (dim, method, checkpoint, k0) -- not averaged per-seed first."
    )
    with open(os.path.join(DIAG_DIR, "SCREEN_DECOMPOSITION.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {os.path.join(DIAG_DIR, 'SCREEN_DECOMPOSITION.md')}", flush=True)


def main():
    run_step_a()
    collapse = common.load_collapse_flags()
    summary_rows_ = build_summary(collapse)
    write_summary(summary_rows_)
    fit_rows = compute_screen_fit(collapse)
    write_screen_fit(fit_rows)
    make_scatters(collapse)
    write_report(summary_rows_, fit_rows)


if __name__ == "__main__":
    main()
