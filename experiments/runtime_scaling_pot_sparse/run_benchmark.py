"""Main sweep. For each n in config.N_VALUES, for each instance:
  - our solver, POT sparse ot.emd backend (pot_sparse_solver.solve_pot_sparse) -- run fresh.
  - dense POT ot.emd (baselines.run_ot_emd, imported unedited from
    experiments/runtime_scaling/) -- run fresh, in this same session, for
    fair timing against the POT-sparse-backend solver above.
  - our solver, HiGHS backend, and full LP (HiGHS) -- REUSED from
    experiments/runtime_scaling/results/per_instance.csv by (n, idx) key,
    never rerun.

Writes results/per_instance.csv, one row per instance, appended immediately
(resumable: skips (n, idx) pairs already present on restart).

Usage:
    python3 run_benchmark.py --smoke   # first 3 instances per n
    python3 run_benchmark.py --full    # the real sweep, resumable
"""
import argparse
import csv
import os
import sys
import time
import traceback

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP_DIR)

import numpy as np
import torch

import config
sys.path.append(config.OLD_EXP_DIR)

from run_loss_study import load_run_checkpoint  # noqa: E402
from screen import compute_v_hat, compute_reduced_costs  # noqa: E402
from pot_sparse_solver import solve_pot_sparse  # noqa: E402
from baselines import run_ot_emd  # noqa: E402  (reused unedited from experiments/runtime_scaling/)

torch.set_num_threads(1)

FIELDNAMES = [
    "n", "idx", "seed",
    "cost_matrix_construction_sec", "true_cost",
    # our solver, POT sparse backend (new, run fresh this session)
    "our_pot_time_inference_sec", "our_pot_time_screen_sec", "our_pot_time_repair_sec",
    "our_pot_time_sparse_construct_sec", "our_pot_time_restricted_solve_sec", "our_pot_time_pricing_sec",
    "our_pot_time_total_sec", "our_pot_time_total_with_inference_sec",
    "our_pot_n_restricted_solves", "our_pot_final_edges_over_n",
    "our_pot_edges_added_total_over_n", "our_pot_n_wasted_pricing_edges_over_n",
    "our_pot_frac_added_edges_used", "our_pot_initial_coverage",
    "our_pot_cost", "our_pot_rel_cost_diff", "our_pot_exact_ok",
    "our_pot_timed_out", "our_pot_solver_failed", "our_pot_capped",
    "our_pot_n_non_optimal_result_code", "our_pot_error",
    # dense ot.emd (new, run fresh this session, for fair timing vs the above)
    "ot_emd_time_sec", "ot_emd_cost", "ot_emd_rel_cost_diff", "ot_emd_exact_ok",
    "ot_emd_timed_out", "ot_emd_success", "ot_emd_error",
    # REUSED from experiments/runtime_scaling/ -- not rerun
    "our_highs_time_total_with_inference_sec", "our_highs_n_lp_solves",
    "our_highs_final_edges_over_n", "our_highs_edges_added_total_over_n",
    "our_highs_n_wasted_pricing_edges_over_n", "our_highs_frac_added_edges_used",
    "our_highs_initial_coverage", "our_highs_cost", "our_highs_exact_ok",
    "full_lp_highs_time_sec", "full_lp_highs_cost", "full_lp_highs_exact_ok",
    "reused_row_found",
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
    p = os.path.join(config.OLD_DATA_DIR, f"n{n}.npz")
    with np.load(p) as d:
        return d["X"].astype(np.float32), d["Y"].astype(np.float32), d["pi_star"]


def load_old_results():
    """(n, idx) -> dict of the HiGHS-backend fields we reuse."""
    lookup = {}
    with open(config.OLD_PER_INSTANCE_CSV) as f:
        for r in csv.DictReader(f):
            lookup[(int(r["n"]), int(r["idx"]))] = r
    return lookup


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


def run_one_instance(n, idx, X, Y, pi_star, model, old_lookup, timeout_sec, seed):
    row = {k: None for k in FIELDNAMES}
    row["n"] = n
    row["idx"] = idx
    row["seed"] = seed

    true_support = pi_star > 1e-8

    t0 = time.perf_counter()
    C = ((X.astype(np.float64) ** 2).sum(-1)[:, None]
         + (Y.astype(np.float64) ** 2).sum(-1)[None, :]
         - 2 * X.astype(np.float64) @ Y.astype(np.float64).T)
    mean_cost = C.mean()
    C_norm = (C / mean_cost).astype(np.float64)
    row["cost_matrix_construction_sec"] = time.perf_counter() - t0

    true_cost = float(np.sum(pi_star * C_norm))
    row["true_cost"] = true_cost

    # ---- our solver, POT sparse backend ----
    try:
        Xt = torch.from_numpy(X).unsqueeze(0)
        Yt = torch.from_numpy(Y).unsqueeze(0)
        t0 = time.perf_counter()
        with torch.no_grad():
            u_hat = model(Xt, Yt).squeeze(0).numpy().astype(np.float64)
        t_inference = time.perf_counter() - t0

        v_hat = compute_v_hat(u_hat, C_norm)
        r_hat = compute_reduced_costs(u_hat, v_hat, C_norm)

        res = solve_pot_sparse(C_norm, r_hat, config.K0, true_support=true_support,
                                variant=config.SOLVER_VARIANT, overall_deadline_sec=timeout_sec)
        row["our_pot_time_inference_sec"] = t_inference
        row["our_pot_time_screen_sec"] = res["time_screen_sec"]
        row["our_pot_time_repair_sec"] = res["time_repair_sec"]
        row["our_pot_time_sparse_construct_sec"] = res["time_sparse_construct_sec"]
        row["our_pot_time_restricted_solve_sec"] = res["time_restricted_solve_sec"]
        row["our_pot_time_pricing_sec"] = res["time_pricing_sec"]
        row["our_pot_time_total_sec"] = res["time_total_sec"]
        row["our_pot_time_total_with_inference_sec"] = res["time_total_sec"] + t_inference
        row["our_pot_n_restricted_solves"] = res["n_restricted_solves"]
        row["our_pot_final_edges_over_n"] = res["final_edges_over_n"]
        row["our_pot_edges_added_total_over_n"] = res["edges_added_total"] / n
        row["our_pot_n_wasted_pricing_edges_over_n"] = res["n_wasted_pricing_edges_over_n"]
        row["our_pot_frac_added_edges_used"] = res["frac_added_edges_used"]
        row["our_pot_initial_coverage"] = res["initial_coverage"]
        row["our_pot_timed_out"] = res["timed_out"]
        row["our_pot_solver_failed"] = res["solver_failed"]
        row["our_pot_capped"] = res["capped"]
        row["our_pot_n_non_optimal_result_code"] = res["n_non_optimal_result_code"]
        if res["plan"] is not None and not res["timed_out"] and not res["solver_failed"]:
            our_cost = float(np.sum(res["plan"] * C_norm))
            row["our_pot_cost"] = our_cost
            rel = abs(our_cost - true_cost) / max(true_cost, 1e-12)
            row["our_pot_rel_cost_diff"] = rel
            row["our_pot_exact_ok"] = rel <= config.CORRECTNESS_REL_TOL
        else:
            row["our_pot_exact_ok"] = False
    except Exception as e:
        row["our_pot_error"] = f"{type(e).__name__}: {e}"
        log(f"ERROR our_pot_sparse n={n} idx={idx}: {row['our_pot_error']}\n{traceback.format_exc()}")

    # ---- dense ot.emd, fresh rerun this session ----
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

    # ---- reused HiGHS-backend results (not rerun) ----
    old_row = old_lookup.get((n, idx))
    row["reused_row_found"] = old_row is not None
    if old_row is not None:
        def f(key):
            v = old_row.get(key)
            return None if v in (None, "", "None") else v
        row["our_highs_time_total_with_inference_sec"] = f("our_time_total_with_inference_sec")
        row["our_highs_n_lp_solves"] = f("our_n_lp_solves")
        row["our_highs_final_edges_over_n"] = f("our_final_edges_over_n")
        row["our_highs_edges_added_total_over_n"] = f("our_edges_added_total_over_n")
        row["our_highs_n_wasted_pricing_edges_over_n"] = f("our_n_wasted_pricing_edges_over_n")
        row["our_highs_frac_added_edges_used"] = f("our_frac_added_edges_used")
        row["our_highs_initial_coverage"] = f("our_initial_coverage")
        row["our_highs_cost"] = f("our_cost")
        row["our_highs_exact_ok"] = f("our_exact_ok")
        row["full_lp_highs_time_sec"] = f("full_lp_time_sec")
        row["full_lp_highs_cost"] = f("full_lp_cost")
        row["full_lp_highs_exact_ok"] = f("full_lp_exact_ok")
    else:
        log(f"WARNING: no reused HiGHS-backend row found for n={n} idx={idx} in {config.OLD_PER_INSTANCE_CSV}")

    return row


def main(smoke=False):
    ensure_csv_header()
    done = already_done_keys()
    old_lookup = load_old_results()
    log(f"{'SMOKE TEST' if smoke else 'FULL SWEEP'} starting. {len(done)} instances already recorded, will be skipped. "
        f"{len(old_lookup)} reused HiGHS-backend rows loaded from {config.OLD_PER_INSTANCE_CSV}.")

    device = "cpu"
    model, log_T, pairwise_head = load_run_checkpoint(
        config.RANKING_SEPARATION_LABEL, config.RANKING_RUN_LABEL, device,
        fixed_T=config.RANKING_T, dispatch_label=config.RANKING_DISPATCH_LABEL,
    )
    model.eval()

    # warm-up (excluded from all timings)
    _ = model(torch.randn(1, 10, 5), torch.randn(1, 10, 5))
    _ = run_ot_emd(np.random.rand(5, 5), 10.0)
    log("warm-up complete (model forward pass, ot.emd) -- excluded from timings.")

    for n in config.N_VALUES:
        X_all, Y_all, pi_star_all = load_size_data(n)
        n_instances = 3 if smoke else config.N_INSTANCES[n]
        n_instances = min(n_instances, X_all.shape[0])
        seed = config.NEW_INSTANCE_SEED.get(n, 0)
        log(f"n={n}: running {n_instances} instances (timeout={config.PER_METHOD_TIMEOUT_SEC}s/method)")

        for idx in range(n_instances):
            if (n, idx) in done:
                continue
            t0 = time.perf_counter()
            row = run_one_instance(n, idx, X_all[idx], Y_all[idx], pi_star_all[idx],
                                    model, old_lookup, config.PER_METHOD_TIMEOUT_SEC, seed)
            append_row(row)
            elapsed = time.perf_counter() - t0
            log(f"n={n} idx={idx}/{n_instances - 1}: our_pot={row['our_pot_time_total_with_inference_sec']} "
                f"ot_emd={row['ot_emd_time_sec']} "
                f"exact[pot={row['our_pot_exact_ok']},emd={row['ot_emd_exact_ok']}] "
                f"reused_found={row['reused_row_found']} ({elapsed:.1f}s wall)")

    log("ALL DONE.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if not (args.smoke or args.full):
        parser.error("pass --smoke or --full")
    main(smoke=args.smoke)
