"""Per-run topk-sweep charts for the A1 loss study (results_loss_study/).

For every run with a saved sweep CSV (coverage/correctness/infeasible_rate/
density vs k), draws one chart: all four metrics vs k (log-x), so you can see
how that run's screening behaved across the topk sweep at its particular T.

Reads existing sweep.csv / test_sweep.csv files only -- no retraining, no
model loading. Pure plotting utility; doesn't touch run_loss_study.py or any
other existing file.

Usage: python plot_topk_sweeps.py
Output: results_loss_study/sep_1.0/topk_charts/<run>_topk_sweep.png
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEP_DIR = "results_loss_study/sep_1.0"
OUT_DIR = os.path.join(SEP_DIR, "topk_charts")

# (run directory, display label, T description)
RUNS = [
    ("baseline", "baseline", "MSE, full train set"),
    ("baseline_seed1", "baseline (seed 1)", "MSE, 80% split"),
    ("baseline_seed2", "baseline (seed 2)", "MSE, 80% split"),
    ("A1", "A1 (original)", "learnable T, collapsed to ≈0"),
    ("A1_finetune", "A1 fine-tuned from baseline", "learnable T, final T≈0.184"),
    ("A1_fixedT", "A1 fixed T=0.0105", "T=0.0105, full train set"),
    ("A1_fixedT_T003", "A1 fixed T=0.003", "T=0.003, full train set"),
    ("A1_fixedT_T03", "A1 fixed T=0.03 (seed 0)", "T=0.03, full train set"),
    ("A1_T0.03_seed1", "A1 fixed T=0.03 (seed 1)", "T=0.03, 80% split"),
    ("A1_T0.03_seed2", "A1 fixed T=0.03 (seed 2)", "T=0.03, 80% split"),
    ("A1_T0.01_seed0", "A1 fixed T=0.01", "T=0.01, 80% split"),
    ("A1_T0.02_seed0", "A1 fixed T=0.02", "T=0.02, 80% split"),
    ("A1_T0.05_seed0", "A1 fixed T=0.05", "T=0.05, 80% split"),
    ("A1_T0.1_seed0", "A1 fixed T=0.1", "T=0.1, 80% split"),
]


def find_sweep_csv(run_dir):
    for name in ("test_sweep.csv", "sweep.csv"):
        path = os.path.join(SEP_DIR, run_dir, name)
        if os.path.exists(path):
            return path
    return None


def load_sweep(path):
    ks, coverage, correctness, infeasible, density = [], [], [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            ks.append(int(row["k"]))
            coverage.append(float(row["coverage"]))
            correctness.append(float(row["correctness"]))
            infeasible.append(float(row["infeasible_rate"]))
            density.append(float(row["density"]))
    return ks, coverage, correctness, infeasible, density


def plot_one(run_dir, label, t_desc):
    path = find_sweep_csv(run_dir)
    if path is None:
        print(f"skip {run_dir}: no sweep CSV found")
        return None
    ks, coverage, correctness, infeasible, density = load_sweep(path)

    plt.figure()
    plt.plot(ks, coverage, "o-", label="coverage")
    plt.plot(ks, correctness, "o-", label="correctness")
    plt.plot(ks, infeasible, "o--", color="gray", label="infeasible rate")
    plt.plot(ks, density, "o:", color="green", label="graph density")
    plt.xscale("log")
    plt.xticks(ks, [str(k) for k in ks], rotation=45)
    plt.xlabel("k (bidirectional topk)")
    plt.ylabel("rate / density")
    plt.ylim(-0.05, 1.05)
    plt.title(f"{label}\n({t_desc}) -- {os.path.basename(path)}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{run_dir}_topk_sweep.png")
    plt.savefig(out_path)
    plt.close()
    print(f"saved {out_path}")
    return out_path


def main():
    saved = []
    for run_dir, label, t_desc in RUNS:
        out_path = plot_one(run_dir, label, t_desc)
        if out_path:
            saved.append(out_path)
    print(f"\n{len(saved)} charts saved to {OUT_DIR}/")
    return saved


if __name__ == "__main__":
    main()
