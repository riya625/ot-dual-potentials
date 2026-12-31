"""Quick plots from already-saved results -- no new training.

1. k_req vs dimension (5D, 32, 64, 128), MSE vs ranking (each dim's selected
   T), mean +/- std over non-collapsed seeds, u* floor=2 as a reference
   line. Per (dim, method) point: uses the best-validation checkpoint if at
   least one seed has one (tonight's runs), else last-epoch (5D and any
   pre-overnight run never had a best-val checkpoint) -- each point is
   labeled with which type and how many seeds it's averaged over.

2. k-sweep curves (coverage/correctness/infeasible_rate/density vs k),
   baseline vs ranking overlaid, one figure per dimension -- same style as
   plot_topk_sweeps.py's single-run charts (log-x, o-/o-/o--/o: linestyles),
   extended here to show both methods on one axes (color = method, line
   style = metric). Uses each dim's single representative seed (seed0,
   or the first non-collapsed seed where seed0 collapsed), last-epoch
   checkpoint throughout for a consistent, single-checkpoint-type comparison.

Reuses, via import, unchanged: eval_k_sweep.k_sweep_from_saved is NOT needed
here (CSV sweeps are already saved per-run by evaluate_full); only stdlib
csv/matplotlib and already-written final_metrics.json files are read.
"""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HIGH_DIR = "higher_dim_support_results"
OLD_DIR = "results_loss_study/sep_1.0"
FIG_DIR = os.path.join(HIGH_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

SELECTED_T = {32: 0.02, 64: 0.02, 128: 0.01}  # tonight's final selection
U_STAR_FLOOR = 2.0


def variant_label(run_label, seed, T):
    return f"baseline_seed{seed}" if run_label == "baseline" else f"A1_T{T}_seed{seed}"


def load_final_metrics(dim, label):
    path = os.path.join(HIGH_DIR, f"dim_{dim}", label, "final_metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def is_collapsed(fm, std_thresh=1e-4, r2_thresh=0.05):
    return fm["std_u_hat_test"] < std_thresh or fm["test"]["centered_r2"] < r2_thresh


def k_req_point(dim, run_label, T, checkpoint, seeds=(0, 1, 2)):
    """mean/std k_req over non-collapsed seeds for (dim, run_label, T),
    using EXACTLY the given checkpoint type (no fallback -- caller decides
    per-panel, so panels never mix checkpoint types). Returns
    (mean, std, n, checkpoint) or None if no seed has that checkpoint type
    (non-collapsed)."""
    import numpy as np
    vals = []
    for seed in seeds:
        label = variant_label(run_label, seed, T)
        fm = load_final_metrics(dim, label)
        if fm is None or is_collapsed(fm):
            continue
        if checkpoint == "last_epoch":
            vals.append(fm["test"]["k_req_stats"]["mean"])
        else:
            bv_path = os.path.join(HIGH_DIR, f"dim_{dim}", label, "final_metrics_bestval.json")
            if os.path.exists(bv_path):
                with open(bv_path) as f:
                    bv = json.load(f)
                vals.append(bv["test"]["k_req_stats"]["mean"])
    if not vals:
        return None
    return float(np.mean(vals)), float(np.std(vals)), len(vals), checkpoint


def k_req_5d(run_dirs):
    """5D final_metrics.json comes in two formats depending on when the run
    was made: flat top-level k_req_stats (original run_loss_study.py CLI
    runs: 'baseline', 'A1_fixedT_T03') or nested under 'test' (the later
    seed-robustness runs: '..._seed1/2'). Handle both."""
    import numpy as np
    vals = []
    for d in run_dirs:
        path = os.path.join(OLD_DIR, d, "final_metrics.json")
        with open(path) as f:
            fm = json.load(f)
        stats = fm["k_req_stats"] if "k_req_stats" in fm else fm["test"]["k_req_stats"]
        vals.append(stats["mean"])
    return float(np.mean(vals)), float(np.std(vals)), len(vals), "last_epoch"


def plot_k_req_vs_dimension():
    # Panel (a): last-epoch, every dimension, both methods.
    last_epoch = {
        "baseline": {5: k_req_5d(["baseline", "baseline_seed1", "baseline_seed2"])},
        "ranking": {5: k_req_5d(["A1_fixedT_T03", "A1_T0.03_seed1", "A1_T0.03_seed2"])},
    }
    for dim in (32, 64, 128):
        last_epoch["baseline"][dim] = k_req_point(dim, "baseline", None, "last_epoch")
        last_epoch["ranking"][dim] = k_req_point(dim, "A1", SELECTED_T[dim], "last_epoch")

    # Panel (b): best-val, only where BOTH methods have it (32, 64 -- 128
    # baseline never got a best-val checkpoint, so 128 is left out entirely
    # here rather than mixing checkpoint types).
    best_val = {"baseline": {}, "ranking": {}}
    for dim in (32, 64):
        b = k_req_point(dim, "baseline", None, "best_val")
        r = k_req_point(dim, "A1", SELECTED_T[dim], "best_val")
        if b is not None and r is not None:
            best_val["baseline"][dim] = b
            best_val["ranking"][dim] = r

    colors = {"baseline": "tab:blue", "ranking": "tab:orange"}

    def draw_panel(ax, points, dims, title):
        for method in ("baseline", "ranking"):
            xs, ys, yerrs = [], [], []
            for dim in dims:
                p = points[method].get(dim)
                if p is None:
                    continue
                mean, std, n, ckpt = p
                xs.append(dim)
                ys.append(mean)
                yerrs.append(std)
                ax.annotate(f"n={n}", (dim, mean), textcoords="offset points",
                            xytext=(6, 6), fontsize=7, color=colors[method])
            if xs:
                ax.errorbar(xs, ys, yerr=yerrs, fmt="o-", label=method, color=colors[method], capsize=4)
        ax.axhline(U_STAR_FLOOR, color="gray", linestyle="--", linewidth=1, label="u* floor (=2)")
        ax.set_xlabel("dimension")
        ax.set_ylabel("k_req (mean +/- std, non-collapsed seeds)")
        ax.set_title(title)
        ax.set_xticks(dims)
        ax.set_xticklabels([str(d) for d in dims])
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    draw_panel(ax1, last_epoch, [5, 32, 64, 128], "(a) last-epoch checkpoint")
    draw_panel(ax2, best_val, [32, 64], "(b) best-validation checkpoint (32, 64 only)")
    fig.suptitle("k_req vs. dimension: MSE vs. ranking (each dim's selected T)")
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "k_req_vs_dimension.png")
    plt.savefig(out_path)
    plt.close()
    print(f"saved {out_path}")

    table_path = os.path.join(FIG_DIR, "k_req_vs_dimension.json")
    with open(table_path, "w") as f:
        json.dump({"last_epoch_panel": last_epoch, "best_val_panel": best_val}, f, indent=2)
    print(f"saved {table_path}")


def load_sweep_csv(path):
    ks, coverage, correctness, infeasible, density = [], [], [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            ks.append(int(row["k"]))
            coverage.append(float(row["coverage"]))
            correctness.append(float(row["correctness"]))
            infeasible.append(float(row["infeasible_rate"]))
            density.append(float(row["density"]))
    return ks, coverage, correctness, infeasible, density


def plot_sweep_overlay(dim, baseline_path, ranking_path, ranking_T):
    ks_b, cov_b, cor_b, inf_b, den_b = load_sweep_csv(baseline_path)
    ks_r, cov_r, cor_r, inf_r, den_r = load_sweep_csv(ranking_path)

    plt.figure(figsize=(8, 6))
    plt.plot(ks_b, cov_b, "o-", color="tab:blue", label="baseline: coverage")
    plt.plot(ks_b, cor_b, "o-", color="tab:blue", alpha=0.6, label="baseline: correctness")
    plt.plot(ks_b, inf_b, "o--", color="tab:blue", label="baseline: infeasible rate")
    plt.plot(ks_b, den_b, "o:", color="tab:blue", alpha=0.6, label="baseline: density")

    plt.plot(ks_r, cov_r, "s-", color="tab:orange", label=f"ranking (T={ranking_T}): coverage")
    plt.plot(ks_r, cor_r, "s-", color="tab:orange", alpha=0.6, label=f"ranking (T={ranking_T}): correctness")
    plt.plot(ks_r, inf_r, "s--", color="tab:orange", label=f"ranking (T={ranking_T}): infeasible rate")
    plt.plot(ks_r, den_r, "s:", color="tab:orange", alpha=0.6, label=f"ranking (T={ranking_T}): density")

    plt.xscale("log")
    all_ks = sorted(set(ks_b) | set(ks_r))
    plt.xticks(all_ks, [str(k) for k in all_ks], rotation=45)
    plt.xlabel("k (bidirectional topk)")
    plt.ylabel("rate / density")
    plt.ylim(-0.05, 1.05)
    dim_label = "5D" if dim == 5 else f"{dim}D"
    plt.title(f"k-sweep, {dim_label}: baseline vs. ranking (last-epoch checkpoint)")
    plt.legend(fontsize=7, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, f"k_sweep_{dim_label}.png")
    plt.savefig(out_path)
    plt.close()
    print(f"saved {out_path}")


def plot_all_sweeps():
    plot_sweep_overlay(5, os.path.join(OLD_DIR, "baseline", "sweep.csv"),
                        os.path.join(OLD_DIR, "A1_fixedT_T03", "sweep.csv"), 0.03)
    plot_sweep_overlay(32, os.path.join(HIGH_DIR, "dim_32", "baseline_seed0", "test_sweep.csv"),
                        os.path.join(HIGH_DIR, "dim_32", "A1_T0.02_seed0", "test_sweep.csv"), 0.02)
    plot_sweep_overlay(64, os.path.join(HIGH_DIR, "dim_64", "baseline_seed0", "test_sweep.csv"),
                        os.path.join(HIGH_DIR, "dim_64", "A1_T0.02_seed0", "test_sweep.csv"), 0.02)
    plot_sweep_overlay(128, os.path.join(HIGH_DIR, "dim_128", "baseline_seed1", "test_sweep.csv"),
                        os.path.join(HIGH_DIR, "dim_128", "A1_T0.01_seed0", "test_sweep.csv"), 0.01)


if __name__ == "__main__":
    plot_k_req_vs_dimension()
    plot_all_sweeps()
