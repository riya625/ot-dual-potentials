"""Overnight driver for the A1-fixed-T robustness/sweep study.

Runs, unattended:
  Priority 1 (no training): rank/error comparison of baseline vs. the earlier
    fixed-T checkpoints (0.0105, 0.03), on saved checkpoints.
  Priority 2 (training): a validation split (fixed, 20% of train instances)
    used for T/model selection; robustness seeds for T=0.03 and baseline;
    a T sweep {0.01, 0.02, 0.05, 0.1}. All at 30 epochs, run_loss_study.py's
    --tonight_run mode (trains on the 80% split, evals on val+test). Up to 2
    jobs in parallel, each capped to 2 threads.
  Priority 3 (no training, after Priority 2): mechanism check (effective
    competitors vs. T, worst-case rank vs. T) across every fixed-T run.
  Then: T selection by validation k_req (tonight's eligible runs only), and
  a final markdown summary.

Does not change any existing file's behavior -- only calls run_loss_study.py
(itself additive-only this session) via subprocess (Priority 2) or direct
import (Priority 1/3). All new outputs under results_loss_study/sep_1.0/.

Usage: caffeinate -i python run_overnight.py
"""

import json
import os
import subprocess
import sys
import time

REPO = "/Users/riyamehta/ot-dual-potentials"
PYTHON = sys.executable
SEP = "sep_1.0"
RESULTS_DIR = os.path.join(REPO, "results_loss_study", SEP)
PROGRESS_PATH = os.path.join(RESULTS_DIR, "progress.md")
NUM_EPOCHS = 30

os.makedirs(RESULTS_DIR, exist_ok=True)

# --- Priority 2 run plan: (run_label, seed, fixed_T, eligible_for_selection) -----
ROBUSTNESS_RUNS = [
    ("A1", 1, 0.03, True),
    ("A1", 2, 0.03, True),
    ("baseline", 1, None, True),
    ("baseline", 2, None, True),
]
SWEEP_RUNS = [
    ("A1", 0, 0.01, True),
    ("A1", 0, 0.02, True),
    ("A1", 0, 0.05, True),
    ("A1", 0, 0.1, True),
]
# Pairs of 2, run sequentially, each pair in parallel.
PAIRS = [ROBUSTNESS_RUNS[0:2], ROBUSTNESS_RUNS[2:4], SWEEP_RUNS[0:2], SWEEP_RUNS[2:4]]

# Earlier runs (full 2400-instance train set, before tonight's val split
# existed) -- kept in the comparison tables but flagged ineligible for
# validation-based selection, per the clarification.
EARLIER_RUNS_NOT_ELIGIBLE = [
    {"name": "A1_fixedT", "T": 0.0105, "seed": 0, "train_set": "full"},
    {"name": "A1_fixedT_T003", "T": 0.003, "seed": 0, "train_set": "full"},
    {"name": "A1_fixedT_T03", "T": 0.03, "seed": 0, "train_set": "full"},
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def append_progress(lines):
    with open(PROGRESS_PATH, "a") as f:
        for line in lines:
            f.write(line + "\n")


def variant_label_for(run_label, seed, fixed_T):
    return f"baseline_seed{seed}" if run_label == "baseline" else f"A1_T{fixed_T}_seed{seed}"


def launch_run(run_label, seed, fixed_T, log_path):
    cmd = [
        PYTHON, "run_loss_study.py",
        "--tonight_run", f"{SEP},{run_label}",
        "--seed", str(seed),
        "--variant_epochs", str(NUM_EPOCHS),
    ]
    if fixed_T is not None:
        cmd += ["--fixed_t", str(fixed_T)]
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    f = open(log_path, "w")
    f.write(f"CMD: {' '.join(cmd)}\n\n")
    f.flush()
    return subprocess.Popen(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env), f


def run_pair(pair, pair_index, total_pairs, timing_record):
    log_dir = os.path.join(RESULTS_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    procs = []
    for run_label, seed, fixed_T, eligible in pair:
        label = variant_label_for(run_label, seed, fixed_T)
        log_path = os.path.join(log_dir, f"{label}.log")
        log(f"pair {pair_index + 1}/{total_pairs}: starting {label}")
        proc, fh = launch_run(run_label, seed, fixed_T, log_path)
        procs.append((label, proc, fh, time.time()))

    append_progress([
        f"\n## Pair {pair_index + 1}/{total_pairs} started {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Runs: {', '.join(p[0] for p in procs)}",
    ])

    results = []
    for label, proc, fh, t0 in procs:
        ret = proc.wait()
        fh.close()
        elapsed = time.time() - t0
        ok = ret == 0
        results.append((label, ok, elapsed))
        timing_record.append(elapsed)
        log(f"pair {pair_index + 1}/{total_pairs}: {label} {'OK' if ok else 'FAILED'} in {elapsed:.1f}s")

    lines = [f"Pair {pair_index + 1}/{total_pairs} finished {time.strftime('%Y-%m-%d %H:%M:%S')}:"]
    for label, ok, elapsed in results:
        lines.append(f"- {label}: {'OK' if ok else 'FAILED'} in {elapsed / 60:.1f} min")
    if pair_index == 0:
        mean_t = sum(timing_record) / len(timing_record)
        remaining_runs = sum(len(p) for p in PAIRS[1:])
        remaining_pairs = len(PAIRS) - 1
        est_remaining = remaining_pairs * mean_t  # 2 parallel per pair -> wall time ~= per-run time
        lines.append(f"\n**Observed per-run time (pair 1): {mean_t / 60:.1f} min each.**")
        lines.append(f"Revised estimate for remaining {remaining_runs} runs ({remaining_pairs} more pairs, "
                      f"2 parallel each): ~{est_remaining / 60:.1f} min (~{est_remaining / 3600:.1f} h) more, "
                      f"finishing around {time.strftime('%H:%M', time.localtime(time.time() + est_remaining))}.")
    append_progress(lines)
    return results


def select_best_T(eligible_T_results):
    """eligible_T_results: {T: [val_k_req_mean, ...]} across seeds. Picks the
    T with the lowest mean (across its available seeds) validation k_req."""
    best_T, best_score = None, float("inf")
    scored = {}
    for T, vals in eligible_T_results.items():
        score = sum(vals) / len(vals)
        scored[T] = score
        if score < best_score:
            best_T, best_score = T, score
    return best_T, best_score, scored


def write_final_summary(all_final_metrics, priority1, priority3, selection):
    path = os.path.join(RESULTS_DIR, "overnight_summary.md")
    lines = []
    lines.append(f"# Overnight A1 fixed-T study -- {time.strftime('%Y-%m-%d')}")
    lines.append("")
    lines.append("Unattended run. Reasonable choices made along the way are noted inline.")
    lines.append("")
    lines.append("## Priority 1: rank/error comparison (saved checkpoints, no training)")
    lines.append("")
    lines.append("| run | median rank (mean) | max rank=k_req (mean) | mean \\|r̂-r*\\| | max \\|r̂-r*\\| |")
    lines.append("|---|---|---|---|---|")
    for name, stats in priority1.items():
        lines.append(
            f"| {name} | {stats['median_rank']['mean']:.2f} | {stats['max_rank']['mean']:.2f} | "
            f"{stats['mean_abs_err']['mean']:.4f} | {stats['max_abs_err']['mean']:.4f} |"
        )
    lines.append("")

    lines.append("## Priority 2: robustness + T sweep (validation-selected)")
    lines.append("")
    lines.append("| run | eligible | val k_req mean/med/max | test k_req mean/med/max | "
                  "test correctness@20 | test correctness@30 | test RMSE | test R² |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for fm in all_final_metrics:
        v, t = fm["val"]["k_req_stats"], fm["test"]["k_req_stats"]
        c20 = fm["test"]["sweep_at_k"].get(20, fm["test"]["sweep_at_k"].get("20", {})).get("correctness", float("nan"))
        c30 = fm["test"]["sweep_at_k"].get(30, fm["test"]["sweep_at_k"].get("30", {})).get("correctness", float("nan"))
        elig = "yes" if fm.get("eligible_for_selection", True) else "no"
        lines.append(
            f"| {fm['run']} | {elig} | {v['mean']:.1f}/{v['median']:.1f}/{v['max']:.1f} | "
            f"{t['mean']:.1f}/{t['median']:.1f}/{t['max']:.1f} | {c20:.3f} | {c30:.3f} | "
            f"{fm['test']['rmse']:.3f} | {fm['test']['centered_r2']:.3f} |"
        )
    lines.append("")
    lines.append(f"**T selected by validation k_req (tonight's eligible runs only): T = {selection['best_T']} "
                  f"(mean val k_req = {selection['best_score']:.2f})**")
    lines.append("")
    lines.append("Per-T validation k_req (mean across available eligible seeds):")
    for T, score in sorted(selection["scored"].items()):
        lines.append(f"- T={T}: {score:.2f}")
    lines.append("")
    lines.append("### T=0.03 vs. baseline seed variance (tonight's eligible seeds)")
    t03 = [fm for fm in all_final_metrics if fm.get("fixed_T") == 0.03 and fm.get("eligible_for_selection")]
    base = [fm for fm in all_final_metrics if fm["run_label"] == "baseline" and fm.get("eligible_for_selection")]
    import statistics
    if len(t03) >= 2:
        t03_k = [fm["test"]["k_req_stats"]["mean"] for fm in t03]
        lines.append(f"- T=0.03 test k_req across seeds {[fm['seed'] for fm in t03]}: "
                      f"{statistics.mean(t03_k):.2f} +/- {statistics.pstdev(t03_k):.2f} "
                      f"(values: {[round(v, 2) for v in t03_k]})")
    if len(base) >= 2:
        base_k = [fm["test"]["k_req_stats"]["mean"] for fm in base]
        lines.append(f"- baseline test k_req across seeds {[fm['seed'] for fm in base]}: "
                      f"{statistics.mean(base_k):.2f} +/- {statistics.pstdev(base_k):.2f} "
                      f"(values: {[round(v, 2) for v in base_k]})")
    lines.append("")

    lines.append("## Priority 3: mechanism check (worst-case rank & effective competitors vs. T)")
    lines.append("")
    lines.append("![mechanism check](mechanism_check_vs_T.png)")
    lines.append("")
    lines.append("| run | T | train set | k_req mean | eff. competitors/row mean | eff. competitors/col mean |")
    lines.append("|---|---|---|---|---|---|")
    for name, entry in priority3.items():
        lines.append(
            f"| {name} | {entry['T']} | {entry['train_set']} | {entry['worst_case_rank_k_req']['mean']:.2f} | "
            f"{entry['effective_competitors_row']['mean']:.2f} | {entry['effective_competitors_col']['mean']:.2f} |"
        )
    lines.append("")

    lines.append("## Plain-language takeaway")
    lines.append("")
    lines.append("(Filled in programmatically below based on the numbers above; "
                  "treat as a first-pass read, not a final interpretation.)")
    t03_mean = statistics.mean(t03_k) if len(t03) >= 2 else None
    base_mean = statistics.mean(base_k) if len(base) >= 2 else None
    if t03_mean is not None and base_mean is not None:
        holds = t03_mean < base_mean
        lines.append(f"- T=0.03's screening advantage {'HOLDS' if holds else 'DOES NOT clearly hold'} across "
                      f"seeds tonight: mean test k_req {t03_mean:.2f} (T=0.03) vs {base_mean:.2f} (baseline).")
    Ts_sorted = sorted(priority3.items(), key=lambda kv: kv[1]["T"])
    ranks_seq = [e["worst_case_rank_k_req"]["mean"] for _, e in Ts_sorted]
    eff_seq = [e["effective_competitors_row"]["mean"] for _, e in Ts_sorted]
    monotonic_rank_down_then_up = len(ranks_seq) >= 3  # descriptive only; see plot
    lines.append(f"- Across T={[e['T'] for _, e in Ts_sorted]}: worst-case rank (k_req) = "
                  f"{[round(r, 1) for r in ranks_seq]}, effective competitors/row = "
                  f"{[round(e, 2) for e in eff_seq]}. See mechanism_check_vs_T.png for the shape "
                  f"(hypothesis: rank improves with T up to a point, then worsens as the softmax over-flattens).")

    with open(path, "w") as f:
        f.write("\n".join(lines))
    log(f"wrote {path}")
    return path


def main():
    t_start = time.time()
    append_progress([f"# Overnight run started {time.strftime('%Y-%m-%d %H:%M:%S')}"])

    sys.path.insert(0, REPO)
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Priority 1 ---
    log("Priority 1: rank/error comparison (no training)")
    try:
        from run_loss_study import compare_rank_and_error

        priority1 = compare_rank_and_error(
            SEP, device, compare_specs=[("A1_fixedT", 0.0105), ("A1_fixedT_T03", 0.03)]
        )
        append_progress(["\n## Priority 1 done", "See priority1_rank_and_error_comparison.json"])
    except Exception as e:
        log(f"Priority 1 FAILED: {e}")
        import traceback
        traceback.print_exc()
        priority1 = {}
        append_progress([f"\n## Priority 1 FAILED: {e}"])

    # --- Priority 2 ---
    log("Priority 2: robustness + T sweep training (4 pairs, 2 parallel each)")
    timing_record = []
    for i, pair in enumerate(PAIRS):
        try:
            run_pair(pair, i, len(PAIRS), timing_record)
        except Exception as e:
            log(f"pair {i + 1} FAILED: {e}")
            append_progress([f"\nPair {i + 1} FAILED: {e}"])

    # collect all tonight's final_metrics.json + the (ineligible) earlier ones
    all_final_metrics = []
    for run_label, seed, fixed_T, eligible in ROBUSTNESS_RUNS + SWEEP_RUNS:
        label = variant_label_for(run_label, seed, fixed_T)
        fm_path = os.path.join(RESULTS_DIR, label, "final_metrics.json")
        if os.path.exists(fm_path):
            with open(fm_path) as f:
                all_final_metrics.append(json.load(f))
        else:
            log(f"missing final_metrics.json for {label} -- it may have failed")

    # T selection: validation k_req, tonight's eligible A1 runs only
    val_by_T = {}
    for fm in all_final_metrics:
        if fm["run_label"] == "A1" and fm.get("eligible_for_selection"):
            val_by_T.setdefault(fm["fixed_T"], []).append(fm["val"]["k_req_stats"]["mean"])
    best_T, best_score, scored = select_best_T(val_by_T) if val_by_T else (None, None, {})
    selection = {"best_T": best_T, "best_score": best_score, "scored": scored}
    append_progress([f"\n## T selection (validation k_req, eligible runs only): T={best_T} (score={best_score})"])
    with open(os.path.join(RESULTS_DIR, "t_selection.json"), "w") as f:
        json.dump(selection, f, indent=2)

    # --- Priority 3 ---
    log("Priority 3: mechanism check (no training)")
    try:
        run_specs = [{"name": r["name"], "T": r["T"], "train_set": r["train_set"]} for r in EARLIER_RUNS_NOT_ELIGIBLE]
        for run_label, seed, fixed_T, eligible in ROBUSTNESS_RUNS + SWEEP_RUNS:
            if run_label != "A1":
                continue
            run_specs.append({"name": variant_label_for(run_label, seed, fixed_T), "T": fixed_T, "train_set": "split"})
        from run_loss_study import mechanism_check
        priority3 = mechanism_check(SEP, device, run_specs)
        append_progress(["\n## Priority 3 done", "See priority3_mechanism_check.json and mechanism_check_vs_T.png"])
    except Exception as e:
        log(f"Priority 3 FAILED: {e}")
        import traceback
        traceback.print_exc()
        priority3 = {}
        append_progress([f"\n## Priority 3 FAILED: {e}"])

    # --- Final summary ---
    try:
        write_final_summary(all_final_metrics, priority1, priority3, selection)
    except Exception as e:
        log(f"final summary FAILED: {e}")
        import traceback
        traceback.print_exc()
        append_progress([f"\n## Final summary FAILED: {e}"])

    total = time.time() - t_start
    log(f"overnight run finished in {total / 3600:.2f} h")
    append_progress([f"\n# Overnight run finished {time.strftime('%Y-%m-%d %H:%M:%S')} "
                      f"(total {total / 3600:.2f} h)"])


if __name__ == "__main__":
    main()
