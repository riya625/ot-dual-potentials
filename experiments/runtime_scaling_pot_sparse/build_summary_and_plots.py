"""Reads results/per_instance.csv (no recomputation) and writes:
  results/summary.csv, results/summary.json  -- median + IQR per n per method
  plots/*.{pdf,png}  -- the 4 requested figures:
    - total runtime vs n, all four methods, log-log
    - stacked time breakdown at each n, POT-backend vs HiGHS-backend side by side
    - speedup vs dense ot.emd at each n, for both backends
    - LP/restricted-solve count vs n, both backends
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP_DIR)
import config  # noqa: E402

COLOR = {
    "our_pot": "#2a78d6", "our_highs": "#1baf7a", "ot_emd": "#eb6834", "full_lp_highs": "#e34948",
}
LABEL = {
    "our_pot": "our solver (POT sparse backend)", "our_highs": "our solver (HiGHS backend, reused)",
    "ot_emd": "POT ot.emd (dense)", "full_lp_highs": "full LP (HiGHS, dense, reused)",
}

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
    vals = [v for v in vals if v is not None]
    if len(vals) == 0:
        return (None, None, None)
    return (float(np.median(vals)), float(np.percentile(vals, 25)), float(np.percentile(vals, 75)))


def build_summary(rows):
    summary = []
    for n in config.N_VALUES:
        sub = [r for r in rows if r["n"] == n]
        if not sub:
            continue
        entry = {"n": n, "n_instances_recorded": len(sub),
                  "n_reused_row_found": sum(1 for r in sub if r.get("reused_row_found"))}

        def add(prefix, time_field, exact_field):
            vals = [r[time_field] for r in sub if r.get(time_field) is not None]
            med, q1, q3 = iqr(vals)
            entry[f"{prefix}_time_median"] = med
            entry[f"{prefix}_time_q1"] = q1
            entry[f"{prefix}_time_q3"] = q3
            entry[f"{prefix}_n_exact_ok"] = sum(1 for r in sub if r.get(exact_field))
            entry[f"{prefix}_n_total"] = len(sub)

        add("our_pot", "our_pot_time_total_with_inference_sec", "our_pot_exact_ok")
        add("our_highs", "our_highs_time_total_with_inference_sec", "our_highs_exact_ok")
        add("ot_emd", "ot_emd_time_sec", "ot_emd_exact_ok")
        add("full_lp_highs", "full_lp_highs_time_sec", "full_lp_highs_exact_ok")

        for field in ("our_pot_time_inference_sec", "our_pot_time_screen_sec", "our_pot_time_repair_sec",
                      "our_pot_time_sparse_construct_sec", "our_pot_time_restricted_solve_sec",
                      "our_pot_time_pricing_sec", "our_pot_n_restricted_solves", "our_pot_final_edges_over_n",
                      "our_pot_initial_coverage", "our_pot_n_wasted_pricing_edges_over_n",
                      "our_pot_frac_added_edges_used", "our_pot_n_non_optimal_result_code",
                      "our_highs_n_lp_solves", "our_highs_final_edges_over_n", "our_highs_initial_coverage",
                      "our_highs_n_wasted_pricing_edges_over_n", "our_highs_frac_added_edges_used"):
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
    fig, ax = plt.subplots(figsize=(4.8, 3.6), layout="constrained")
    ns = [e["n"] for e in summary]
    for method in ("our_pot", "our_highs", "ot_emd", "full_lp_highs"):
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
    ax.legend(loc="upper left", fontsize=7)
    save(fig, "runtime_vs_n")


def plot_breakdown(summary):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6), layout="constrained", sharey=False)
    ns = [e["n"] for e in summary]
    x = np.arange(len(ns))

    pot_phases = ["our_pot_time_inference_sec_median", "our_pot_time_screen_sec_median",
                  "our_pot_time_repair_sec_median", "our_pot_time_sparse_construct_sec_median",
                  "our_pot_time_restricted_solve_sec_median", "our_pot_time_pricing_sec_median"]
    pot_labels = ["inference", "screen", "repair", "sparse construct", "ot.emd solve", "pricing"]
    pot_colors = ["#8a8a86", "#1baf7a", "#eda100", "#9b59b6", "#2a78d6", "#6250d6"]

    bottoms = np.zeros(len(ns))
    for field, lab, col in zip(pot_phases, pot_labels, pot_colors):
        vals = np.array([e.get(field) or 0.0 for e in summary])
        axes[0].bar(x, vals, bottom=bottoms, color=col, label=lab)
        bottoms += vals
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(n) for n in ns])
    axes[0].set_xlabel("n (points per cloud)")
    axes[0].set_ylabel("median wall-clock time / instance (s)")
    axes[0].set_title("POT sparse backend")
    axes[0].legend(loc="upper left", fontsize=6)

    highs_phases_from_old = ["our_highs_time_inference_sec", "our_highs_time_screen_sec",
                              "our_highs_time_repair_sec", "our_highs_time_lp_solve_sec",
                              "our_highs_time_pricing_sec"]
    # per_instance.csv reused fields don't carry the HiGHS phase breakdown (only total) --
    # that breakdown lives in experiments/runtime_scaling/results/summary.csv, read directly here (read-only reuse).
    old_summary_path = os.path.join(config.OLD_EXP_DIR, "results", "summary.json")
    with open(old_summary_path) as f:
        old_summary = json.load(f)
    old_by_n = {e["n"]: e for e in old_summary}
    highs_phase_fields = ["our_time_inference_sec_median", "our_time_screen_sec_median",
                           "our_time_repair_sec_median", "our_time_lp_solve_sec_median",
                           "our_time_pricing_sec_median"]
    highs_labels = ["inference", "screen", "repair", "LP solve", "pricing"]
    highs_colors = ["#8a8a86", "#1baf7a", "#eda100", "#e34948", "#6250d6"]
    bottoms = np.zeros(len(ns))
    for field, lab, col in zip(highs_phase_fields, highs_labels, highs_colors):
        vals = np.array([old_by_n.get(n, {}).get(field) or 0.0 for n in ns])
        axes[1].bar(x, vals, bottom=bottoms, color=col, label=lab)
        bottoms += vals
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(n) for n in ns])
    axes[1].set_xlabel("n (points per cloud)")
    axes[1].set_title("HiGHS backend (reused from experiments/runtime_scaling/)")
    axes[1].legend(loc="upper left", fontsize=6)
    save(fig, "time_breakdown_pot_vs_highs")


def plot_speedup(summary):
    fig, ax = plt.subplots(figsize=(4.8, 3.6), layout="constrained")
    ns = [e["n"] for e in summary]
    emd_meds = {e["n"]: e["ot_emd_time_median"] for e in summary}
    for method, style in (("our_pot", "-o"), ("our_highs", "-s")):
        speedups, valid_ns = [], []
        for e in summary:
            n = e["n"]
            ours = e[f"{method}_time_median"]
            base = emd_meds.get(n)
            if base is not None and ours is not None and ours > 0:
                speedups.append(base / ours)
                valid_ns.append(n)
        if valid_ns:
            ax.plot(valid_ns, speedups, style, color=COLOR[method], label=f"ot.emd / {LABEL[method]}")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("n (points per cloud)")
    ax.set_ylabel("speedup vs. dense ot.emd (ot.emd median / ours median)")
    ax.legend(loc="lower right", fontsize=7)
    save(fig, "speedup_vs_dense_emd")


def plot_solves_vs_n(summary):
    fig, ax = plt.subplots(figsize=(4.8, 3.6), layout="constrained")
    ns = [e["n"] for e in summary]
    pot = [e.get("our_pot_n_restricted_solves_median") for e in summary]
    highs = [e.get("our_highs_n_lp_solves_median") for e in summary]
    ax.plot(ns, pot, marker="o", color=COLOR["our_pot"], label="POT sparse backend (restricted solves)")
    ax.plot(ns, highs, marker="s", color=COLOR["our_highs"], label="HiGHS backend (LP solves, reused)")
    ax.set_xscale("log")
    ax.set_xlabel("n (points per cloud)")
    ax.set_ylabel("number of restricted solves, median")
    ax.legend(loc="upper left", fontsize=7)
    save(fig, "solves_vs_n")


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
    plot_solves_vs_n(summary)
    print("All plots written.")


if __name__ == "__main__":
    main()
