"""Main benchmark runner. For each n in config.N_VALUES, for each instance,
runs: our solver (timed_solver.solve_timed), POT ot.emd (baselines.run_ot_emd),
full LP (baselines.run_full_lp) -- all on the SAME cost matrix for that
instance. Writes results/per_instance.csv, one row per instance, appended
immediately after each instance finishes (so a crash loses at most one
instance's work). Resumable: on start, reads whatever rows already exist and
skips those (n, idx) pairs.

Usage:
    python3 run_benchmark.py --smoke   # 5 instances per n, all methods
    python3 run_benchmark.py --full    # the real sweep, n=100 upward, resumable

No training. One model forward pass per instance (timed individually, not
batched/amortized -- see INVENTORY.md judgment call #4)."""
import argparse
import csv
import os
import sys
import time
import traceback

import numpy as np
import torch

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(EXP_DIR))
sys.path.insert(0, REPO)

import config  # noqa: E402
from baselines import run_full_lp, run_ot_emd  # noqa: E402
from generate_instances import data_path  # noqa: E402
from run_loss_study import load_run_checkpoint  # noqa: E402
from screen import compute_reduced_costs, compute_v_hat  # noqa: E402
from timed_solver import solve_timed  # noqa: E402

torch.set_num_threads(1)

FIELDNAMES = [
    "n", "idx", "seed",
    "cost_matrix_construction_sec",
    "true_cost",
    # our solver
    "our_time_inference_sec", "our_time_screen_sec", "our_time_repair_sec",
    "our_time_lp_solve_sec", "our_time_pricing_sec", "our_time_total_sec",
    "our_time_total_with_inference_sec",
    "our_n_lp_solves", "our_final_edges", "our_final_edges_over_n",
    "our_edges_added_total", "our_edges_added_total_over_n",
    "our_n_wasted_pricing_edges", "our_n_wasted_pricing_edges_over_n",
    "our_frac_added_edges_used", "our_initial_coverage",
    "our_cost", "our_rel_cost_diff", "our_exact_ok",
    "our_timed_out", "our_solver_failed", "our_capped", "our_error",
    # ot.emd baseline
    "ot_emd_time_sec", "ot_emd_cost", "ot_emd_rel_cost_diff", "ot_emd_exact_ok",
    "ot_emd_timed_out", "ot_emd_success", "ot_emd_error",
    # full LP baseline
    "full_lp_time_sec", "full_lp_cost", "full_lp_rel_cost_diff", "full_lp_exact_ok",
    "full_lp_timed_out", "full_lp_success", "full_lp_error",
]


def log(msg):
    line = f"[run_benchmark] {msg}"
    print(line, flush=True)
    with open(config.PROGRESS_LOG, "a") as f:
        f.write(line + "\n")


def load_size_data(n):
    if n == 100:
        with np.load(config.EXISTING_TEST_PATH) as d:
            return d["X"].astype(np.float32), d["Y"].astype(np.float32), d["pi_star"]
    p = data_path(n)
    with np.load(p) as d:
        return d["X"].astype(np.float32), d["Y"].astype(np.float32), d["pi_star"]


def already_done_keys():
    done = set()
    if not os.path.exists(config.PER_INSTANCE_CSV):
        return done
    with open(config.PER_INSTANCE_CSV) as f:
        for r in csv.DictReader(f):
            done.add((int(r["n"]), int(r["idx"])))
    return done


def ensure_csv_header():
    if not os.path.exists(config.PER_INSTANCE_CSV):
        with open(config.PER_INSTANCE_CSV, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDNAMES).writeheader()


def append_row(row):
    with open(config.PER_INSTANCE_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writerow(row)


def run_one_instance(n, idx, X, Y, pi_star, model, log_T, device, timeout_sec, seed):
    row = {k: None for k in FIELDNAMES}
    row["n"] = n
    row["idx"] = idx
    row["seed"] = seed

    true_support = pi_star > 1e-8
    true_cost_matrix_free = None  # computed below once C exists

    t0 = time.perf_counter()
    C = ((X.astype(np.float64) ** 2).sum(-1)[:, None]
         + (Y.astype(np.float64) ** 2).sum(-1)[None, :]
         - 2 * X.astype(np.float64) @ Y.astype(np.float64).T)
    mean_cost = C.mean()
    C_norm = (C / mean_cost).astype(np.float64)
    row["cost_matrix_construction_sec"] = time.perf_counter() - t0

    true_cost = float(np.sum(pi_star * C_norm))
    row["true_cost"] = true_cost

    # ---- our solver: inference, then screen+repair+pricing (all timed) ----
    try:
        Xt = torch.from_numpy(X).unsqueeze(0)
        Yt = torch.from_numpy(Y).unsqueeze(0)
        t0 = time.perf_counter()
        with torch.no_grad():
            u_hat = model(Xt, Yt).squeeze(0).numpy().astype(np.float64)
        t_inference = time.perf_counter() - t0

        v_hat = compute_v_hat(u_hat, C_norm)
        r_hat = compute_reduced_costs(u_hat, v_hat, C_norm)

        res = solve_timed(C_norm, r_hat, config.K0, true_support=true_support,
                           variant=config.SOLVER_VARIANT, overall_deadline_sec=timeout_sec)
        row["our_time_inference_sec"] = t_inference
        row["our_time_screen_sec"] = res["time_screen_sec"]
        row["our_time_repair_sec"] = res["time_repair_sec"]
        row["our_time_lp_solve_sec"] = res["time_lp_solve_sec"]
        row["our_time_pricing_sec"] = res["time_pricing_sec"]
        row["our_time_total_sec"] = res["time_total_sec"]
        row["our_time_total_with_inference_sec"] = res["time_total_sec"] + t_inference
        row["our_n_lp_solves"] = res["n_lp_solves"]
        row["our_final_edges"] = res["final_edges"]
        row["our_final_edges_over_n"] = res["final_edges_over_n"]
        row["our_edges_added_total"] = res["edges_added_total"]
        row["our_edges_added_total_over_n"] = res["edges_added_total"] / n
        row["our_n_wasted_pricing_edges"] = res["n_wasted_pricing_edges"]
        row["our_n_wasted_pricing_edges_over_n"] = res["n_wasted_pricing_edges_over_n"]
        row["our_frac_added_edges_used"] = res["frac_added_edges_used"]
        row["our_initial_coverage"] = res["initial_coverage"]
        row["our_timed_out"] = res["timed_out"]
        row["our_solver_failed"] = res["solver_failed"]
        row["our_capped"] = res["capped"]
        if res["plan"] is not None and not res["timed_out"] and not res["solver_failed"]:
            our_cost = float(np.sum(res["plan"] * C_norm))
            row["our_cost"] = our_cost
            rel = abs(our_cost - true_cost) / max(true_cost, 1e-12)
            row["our_rel_cost_diff"] = rel
            row["our_exact_ok"] = rel <= config.CORRECTNESS_REL_TOL
        else:
            row["our_exact_ok"] = False
    except Exception as e:
        row["our_error"] = f"{type(e).__name__}: {e}"
        log(f"ERROR our_solver n={n} idx={idx}: {row['our_error']}\n{traceback.format_exc()}")

    # ---- ot.emd baseline ----
    try:
        r = run_ot_emd(C_norm, timeout_sec)
        row["ot_emd_time_sec"] = r["time_sec"]
        row["ot_emd_timed_out"] = r["timed_out"]
        row["ot_emd_success"] = r["success"]
        if r["cost"] is not None:
            row["ot_emd_cost"] = r["cost"]
            rel = abs(r["cost"] - true_cost) / max(true_cost, 1e-12)
            row["ot_emd_rel_cost_diff"] = rel
            row["ot_emd_exact_ok"] = rel <= config.CORRECTNESS_REL_TOL
        else:
            row["ot_emd_exact_ok"] = False
    except Exception as e:
        row["ot_emd_error"] = f"{type(e).__name__}: {e}"
        log(f"ERROR ot_emd n={n} idx={idx}: {row['ot_emd_error']}\n{traceback.format_exc()}")

    # ---- full LP baseline ----
    try:
        r = run_full_lp(C_norm, timeout_sec)
        row["full_lp_time_sec"] = r["time_sec"]
        row["full_lp_timed_out"] = r["timed_out"]
        row["full_lp_success"] = r["success"]
        if r["cost"] is not None:
            row["full_lp_cost"] = r["cost"]
            rel = abs(r["cost"] - true_cost) / max(true_cost, 1e-12)
            row["full_lp_rel_cost_diff"] = rel
            row["full_lp_exact_ok"] = rel <= config.CORRECTNESS_REL_TOL
        else:
            row["full_lp_exact_ok"] = False
    except Exception as e:
        row["full_lp_error"] = f"{type(e).__name__}: {e}"
        log(f"ERROR full_lp n={n} idx={idx}: {row['full_lp_error']}\n{traceback.format_exc()}")

    return row


def main(smoke=False):
    ensure_csv_header()
    done = already_done_keys()
    log(f"{'SMOKE TEST' if smoke else 'FULL SWEEP'} starting. {len(done)} instances already recorded, will be skipped.")

    device = "cpu"
    model, log_T, pairwise_head = load_run_checkpoint(
        config.RANKING_SEPARATION_LABEL, config.RANKING_RUN_LABEL, device,
        fixed_T=config.RANKING_T, dispatch_label=config.RANKING_DISPATCH_LABEL,
    )
    model.eval()

    # warm-up (excluded from all timings): one forward pass + one tiny LP solve
    _ = model(torch.randn(1, 10, 5), torch.randn(1, 10, 5))
    _ = run_full_lp(np.random.rand(5, 5), 10.0)
    _ = run_ot_emd(np.random.rand(5, 5), 10.0)
    log("warm-up complete (model forward pass, full LP, ot.emd) -- excluded from timings.")

    for n in config.N_VALUES:
        X_all, Y_all, pi_star_all = load_size_data(n)
        n_instances = config.SMOKE_N_INSTANCES if smoke else config.N_INSTANCES[n]
        n_instances = min(n_instances, X_all.shape[0])
        seed = config.NEW_INSTANCE_SEED.get(n, 0)
        log(f"n={n}: running {n_instances} instances (timeout={config.PER_METHOD_TIMEOUT_SEC}s/method)")

        for idx in range(n_instances):
            if (n, idx) in done:
                continue
            t0 = time.perf_counter()
            row = run_one_instance(n, idx, X_all[idx], Y_all[idx], pi_star_all[idx],
                                    model, log_T, device, config.PER_METHOD_TIMEOUT_SEC, seed)
            append_row(row)
            elapsed = time.perf_counter() - t0
            log(f"n={n} idx={idx}/{n_instances - 1}: our={row['our_time_total_with_inference_sec']} "
                f"ot_emd={row['ot_emd_time_sec']} full_lp={row['full_lp_time_sec']} "
                f"exact[our={row['our_exact_ok']},emd={row['ot_emd_exact_ok']},lp={row['full_lp_exact_ok']}] "
                f"({elapsed:.1f}s wall)")

    log("ALL DONE.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if not (args.smoke or args.full):
        parser.error("pass --smoke or --full")
    main(smoke=args.smoke)
