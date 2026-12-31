"""Reads results/per_instance.csv (no recomputation) and writes:
  results/summary.csv, results/summary.json  -- median + IQR per n per method
  plots/*.{pdf,png}  -- the 4 requested figures

Run after run_benchmark.py (or partway through -- safe to run on a partial
CSV, the summary just reflects whatever's recorded so far)."""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(EXP_DIR))
sys.path.insert(0, REPO)

import config  # noqa: E402

COLOR = {"our_solver": "#2a78d6", "ot_emd": "#eb6834", "full_lp": "#e34948"}
LABEL = {"our_solver": "our solver (Hall-set repair)", "ot_emd": "POT ot.emd (dense)", "full_lp": "full LP (HiGHS, dense)"}

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "grid.linewidth": 0.5, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load_rows():
    if not os.path.exists(config.PER_INSTANCE_CSV):
        return []
    with open(config.PER_INSTANCE_CSV) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["n"] = int(r["n"])
        r["idx"] = int(r["idx"])
        for k, v in list(r.items()):
            if k in ("n", "idx", "seed"):
                continue
            if v in (None, "", "None"):
                r[k] = None
            elif v in ("True", "False"):
                r[k] = v == "True"
            else:
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    return rows


def iqr(vals):
    if len(vals) == 0:
        return (None, None, None)
    return (float(np.median(vals)), float(np.percentile(vals, 25)), float(np.percentile(vals, 75)))


def method_time_field(method):
    return {"our_solver": "our_time_total_with_inference_sec", "ot_emd": "ot_emd_time_sec", "full_lp": "full_lp_time_sec"}[method]


def method_timedout_field(method):
    return {"our_solver": "our_timed_out", "ot_emd": "ot_emd_timed_out", "full_lp": "full_lp_timed_out"}[method]


def method_exact_field(method):
    return {"our_solver": "our_exact_ok", "ot_emd": "ot_emd_exact_ok", "full_lp": "full_lp_exact_ok"}[method]


def build_summary(rows):
    summary = []
    for n in config.N_VALUES:
        sub = [r for r in rows if r["n"] == n]
        if not sub:
            continue
        entry = {"n": n, "n_instances_recorded": len(sub)}
        for method in config.METHODS:
            tf = method_time_field(method)
            vals = [r[tf] for r in sub if r[tf] is not None and not r.get(method_timedout_field(method))]
            n_timedout = sum(1 for r in sub if r.get(method_timedout_field(method)))
            n_exact = sum(1 for r in sub if r.get(method_exact_field(method)))
            n_error = sum(1 for r in sub if r.get(f"{method.split('_')[0] if method!='our_solver' else 'our'}_error"))
            med, q1, q3 = iqr(vals)
            entry[f"{method}_time_median"] = med
            entry[f"{method}_time_q1"] = q1
            entry[f"{method}_time_q3"] = q3
            entry[f"{method}_n_timed_out"] = n_timedout
            entry[f"{method}_n_exact_ok"] = n_exact
            entry[f"{method}_n_total"] = len(sub)
        # our-solver-specific breakdown medians
        for field in ("our_time_inference_sec", "our_time_screen_sec", "our_time_repair_sec",
                      "our_time_lp_solve_sec", "our_time_pricing_sec",
                      "our_n_lp_solves", "our_final_edges_over_n", "our_initial_coverage",
                      "our_n_wasted_pricing_edges_over_n", "our_frac_added_edges_used"):
            vals = [r[field] for r in sub if r.get(field) is not None]
            med, q1, q3 = iqr(vals)
            entry[f"{field}_median"] = med
            entry[f"{field}_q1"] = q1
            entry[f"{field}_q3"] = q3
        summary.append(entry)
    return summary


def write_summary(summary):
    if not summary:
        print("No data yet -- summary not written.")
        return
    fields = list(summary[0].keys())
    with open(config.SUMMARY_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in summary:
            w.writerow(r)
    with open(config.SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved {config.SUMMARY_CSV}")
    print(f"saved {config.SUMMARY_JSON}")


def save(fig, name):
    fig.savefig(os.path.join(config.PLOTS_DIR, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(config.PLOTS_DIR, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {os.path.join(config.PLOTS_DIR, name)}.{{pdf,png}}")


def plot_runtime_vs_n(summary):
    fig, ax = plt.subplots(figsize=(4.5, 3.5), layout="constrained")
    ns = [e["n"] for e in summary]
    for method in config.METHODS:
        meds = [e[f"{method}_time_median"] for e in summary]
        q1s = [e[f"{method}_time_q1"] for e in summary]
        q3s = [e[f"{method}_time_q3"] for e in summary]
        valid = [(n, m, q1, q3) for n, m, q1, q3 in zip(ns, meds, q1s, q3s) if m is not None]
        if not valid:
            continue
        vn, vm, vq1, vq3 = zip(*valid)
        yerr = [[m - q1 for m, q1 in zip(vm, vq1)], [q3 - m for m, q3 in zip(vm, vq3)]]
        ax.errorbar(vn, vm, yerr=yerr, marker="o", color=COLOR[method], label=LABEL[method], capsize=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("n (points per cloud)")
    ax.set_ylabel("wall-clock time / instance (s), median + IQR")
    ax.legend(loc="upper left")
    save(fig, "runtime_vs_n")


def plot_breakdown(summary):
    fig, ax = plt.subplots(figsize=(5.0, 3.5), layout="constrained")
    ns = [e["n"] for e in summary]
    phases = ["our_time_inference_sec", "our_time_screen_sec", "our_time_repair_sec",
              "our_time_lp_solve_sec", "our_time_pricing_sec"]
    phase_labels = ["model inference", "c-transform + screen", "Hall repair", "LP solves", "pricing"]
    phase_colors = ["#8a8a86", "#1baf7a", "#eda100", "#2a78d6", "#6250d6"]
    x = np.arange(len(ns))
    bottoms = np.zeros(len(ns))
    for field, lab, col in zip(phases, phase_labels, phase_colors):
        vals = np.array([e.get(f"{field}_median") or 0.0 for e in summary])
        ax.bar(x, vals, bottom=bottoms, color=col, label=lab)
        bottoms += vals
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("n (points per cloud)")
    ax.set_ylabel("median wall-clock time / instance (s)")
    ax.legend(loc="upper left", fontsize=7)
    save(fig, "our_solver_time_breakdown")


def plot_speedup(summary):
    fig, ax = plt.subplots(figsize=(4.5, 3.5), layout="constrained")
    ns = [e["n"] for e in summary]
    our_meds = {e["n"]: e["our_solver_time_median"] for e in summary}
    for method in ("ot_emd", "full_lp"):
        speedups = []
        valid_ns = []
        for e in summary:
            n = e["n"]
            base = e[f"{method}_time_median"]
            ours = our_meds.get(n)
            if base is not None and ours is not None and ours > 0:
                speedups.append(base / ours)
                valid_ns.append(n)
        if valid_ns:
            ax.plot(valid_ns, speedups, marker="o", color=COLOR[method], label=f"{LABEL[method]} / ours")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("n (points per cloud)")
    ax.set_ylabel("speedup (baseline median / our median)")
    ax.legend(loc="upper left")
    save(fig, "speedup_vs_n")


def plot_coverage_and_lp_solves(summary):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), layout="constrained")
    ns = [e["n"] for e in summary]
    cov = [e.get("our_initial_coverage_median") for e in summary]
    lp = [e.get("our_n_lp_solves_median") for e in summary]
    axes[0].plot(ns, cov, marker="o", color=COLOR["our_solver"])
    axes[0].set_xscale("log")
    axes[0].set_xlabel("n (points per cloud)")
    axes[0].set_ylabel("initial coverage (screen+repair), median")
    axes[1].plot(ns, lp, marker="o", color=COLOR["our_solver"])
    axes[1].set_xscale("log")
    axes[1].set_xlabel("n (points per cloud)")
    axes[1].set_ylabel("number of LP solves, median")
    save(fig, "coverage_and_lp_solves_vs_n")


def main():
    rows = load_rows()
    print(f"Loaded {len(rows)} per-instance rows.")
    summary = build_summary(rows)
    write_summary(summary)
    if not summary:
        return
    plot_runtime_vs_n(summary)
    plot_breakdown(summary)
    plot_speedup(summary)
    plot_coverage_and_lp_solves(summary)
    print("All plots written.")


if __name__ == "__main__":
    main()
