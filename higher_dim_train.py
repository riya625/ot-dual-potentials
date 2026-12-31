"""Training for the higher-dim MSE-vs-ranking study (Steps 2, 3, 7).

Reuses, via import, nearly all of run_loss_study.py's machinery UNCHANGED:
NormalizedPairDataset, SlicedDataset, get_train_val_indices, ensure_train_support,
build_model_and_extras, train_one_run, predict_scores, evaluate_full,
screening_sweep, K_GRID, _stats, and the BATCH_SIZE/LEARNING_RATE/etc constants
(via train.py, imported inside run_loss_study.py already). Only the
output-directory wiring is new here, since outputs must go under
higher_dim_support_results/ (not results_loss_study/) per the plan. No
existing file's behavior changes -- run_loss_study.py's own CLI/outputs are
untouched; this file just calls its functions with different paths.

CLI:
    python higher_dim_train.py --dim 32 --run_label A1 --fixed_t 0.03 --seed 0
    python higher_dim_train.py --step2   # temperature selection, 3 dims x 3 T's
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

from run_loss_study import (
    K_GRID,
    NormalizedPairDataset,
    SlicedDataset,
    _stats,
    build_model_and_extras,
    ensure_train_support,
    evaluate_full,
    get_train_val_indices,
    predict_scores,
    train_one_run,
)
from screen import compute_reduced_costs, compute_v_hat

RESULTS_DIR = "higher_dim_support_results"
DATA_DIR = os.path.join(RESULTS_DIR, "data")
NUM_EPOCHS = 30
STEP2_T_GRID = [0.02, 0.03, 0.05]  # per the plan -- do not widen without go-ahead
PYTHON = sys.executable


def load_train_val_test(dim):
    train_path = os.path.join(DATA_DIR, f"dim_{dim}", "train.npz")
    test_path = os.path.join(DATA_DIR, f"dim_{dim}", "test.npz")
    cache_path = os.path.join(RESULTS_DIR, f"dim_{dim}", "train_support_cache.npz")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    train_sigma = ensure_train_support(train_path, cache_path)
    full_train_ds = NormalizedPairDataset(train_path, sigma_override=train_sigma)
    test_ds = NormalizedPairDataset(test_path)
    train_idx, val_idx = get_train_val_indices(len(full_train_ds))
    return SlicedDataset(full_train_ds, train_idx), SlicedDataset(full_train_ds, val_idx), test_ds


def variant_label_for(run_label, seed, fixed_T):
    return f"baseline_seed{seed}" if run_label == "baseline" else f"A1_T{fixed_T}_seed{seed}"


def save_test_reduced_costs(out_dir, test_ds, r_hat_all):
    """Step 3 requirement: for every test instance, save this model's
    reduced-cost matrix AND u*'s reduced costs (from the exact dual, same
    per-instance normalization as everything else), so Steps 4-6 can read
    both from disk instead of recomputing/retraining. u*'s reduced costs
    don't depend on run_label/seed, but are cheap to recompute and saving
    them alongside keeps each variant's npz self-contained."""
    C_all = test_ds.C.numpy()
    u_star_all = test_ds.u_star.numpy()
    n_instances = C_all.shape[0]
    r_ustar_all = np.empty_like(C_all)
    for idx in range(n_instances):
        v_star_hat = compute_v_hat(u_star_all[idx], C_all[idx])
        r_ustar_all[idx] = compute_reduced_costs(u_star_all[idx], v_star_hat, C_all[idx])
    out_path = os.path.join(out_dir, "reduced_costs_test.npz")
    np.savez_compressed(out_path, r_hat=r_hat_all.astype(np.float32), r_ustar=r_ustar_all.astype(np.float32))
    print(f"  saved {out_path}", flush=True)


def _evaluate_checkpoint(run_label, dim, fixed_T, device, out_dir, val_ds, test_ds,
                          checkpoint_path, suffix, save_reduced_costs):
    """Loads a standalone checkpoint (fresh model instance, not the one still
    in memory from training) and runs the same val/test evaluation + optional
    reduced-cost save as the main last-epoch path, writing outputs under a
    `suffix` so they never collide with the unchanged last-epoch files."""
    input_dim = test_ds.X.shape[-1]
    model, log_T, pairwise_head, _ = build_model_and_extras(run_label, input_dim, device, fixed_T=fixed_T)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    if log_T is not None and fixed_T is None and "log_T" in ckpt:
        with torch.no_grad():
            log_T.copy_(ckpt["log_T"].to(device))
    if pairwise_head is not None and "pairwise_head" in ckpt:
        pairwise_head.load_state_dict(ckpt["pairwise_head"])

    val_metrics = evaluate_full(run_label, model, log_T, pairwise_head, val_ds, device,
                                 out_dir=out_dir, prefix=f"val_{suffix}_")
    test_metrics = evaluate_full(run_label, model, log_T, pairwise_head, test_ds, device,
                                  out_dir=out_dir, prefix=f"test_{suffix}_")
    u_hat_all, r_hat_all, _ = predict_scores(run_label, model, log_T, pairwise_head, test_ds, device)
    std_u_hat = float(u_hat_all.std())
    if save_reduced_costs:
        out_path = os.path.join(out_dir, f"reduced_costs_test_{suffix}.npz")
        C_all = test_ds.C.numpy()
        u_star_all = test_ds.u_star.numpy()
        r_ustar_all = np.empty_like(C_all)
        for idx in range(C_all.shape[0]):
            v_star_hat = compute_v_hat(u_star_all[idx], C_all[idx])
            r_ustar_all[idx] = compute_reduced_costs(u_star_all[idx], v_star_hat, C_all[idx])
        np.savez_compressed(out_path, r_hat=r_hat_all.astype(np.float32), r_ustar=r_ustar_all.astype(np.float32))
    return {"val": val_metrics, "test": test_metrics, "std_u_hat_test": std_u_hat}


def run_one(dim, run_label, device, seed, fixed_T=None, num_epochs=NUM_EPOCHS, variant_label=None,
            save_reduced_costs=False, select_best_val=False):
    variant_label = variant_label or variant_label_for(run_label, seed, fixed_T)
    out_dir = os.path.join(RESULTS_DIR, f"dim_{dim}", variant_label)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    train_ds, val_ds, test_ds = load_train_val_test(dim)
    model, log_T, pairwise_head, train_time = train_one_run(
        f"dim_{dim}", run_label, train_ds, test_ds, device, out_dir,
        num_epochs=num_epochs, fixed_T=fixed_T, log_label=variant_label, seed=seed,
        val_ds_for_checkpoint=val_ds if select_best_val else None,
    )

    val_metrics = evaluate_full(run_label, model, log_T, pairwise_head, val_ds, device, out_dir=out_dir, prefix="val_")
    test_metrics = evaluate_full(run_label, model, log_T, pairwise_head, test_ds, device, out_dir=out_dir, prefix="test_")

    u_hat_all, r_hat_all, _ = predict_scores(run_label, model, log_T, pairwise_head, test_ds, device)
    std_u_hat = float(u_hat_all.std())

    if save_reduced_costs:
        save_test_reduced_costs(out_dir, test_ds, r_hat_all)

    final = {
        "dim": dim, "run": variant_label, "run_label": run_label, "seed": seed, "fixed_T": fixed_T,
        "num_epochs": num_epochs, "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds),
        "train_time_seconds": train_time, "total_time_seconds": time.time() - t_start,
        "val": val_metrics, "test": test_metrics, "std_u_hat_test": std_u_hat,
        "final_T": float(torch.exp(torch.as_tensor(log_T)).item()) if log_T is not None else None,
        "checkpoint": "last_epoch",
    }
    with open(os.path.join(out_dir, "final_metrics.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(
        f"[dim={dim}/{variant_label}] DONE total={final['total_time_seconds']:.1f}s "
        f"val_k_req={val_metrics['k_req_stats']['mean']:.2f} test_k_req={test_metrics['k_req_stats']['mean']:.2f} "
        f"test_rmse={test_metrics['rmse']:.3f} test_r2={test_metrics['centered_r2']:.3f} std_u_hat={std_u_hat:.5f}",
        flush=True,
    )

    best_val_info_path = os.path.join(out_dir, "best_val_info.json")
    best_val_ckpt_path = os.path.join(out_dir, "checkpoint_best_val.pth")
    if select_best_val and os.path.exists(best_val_ckpt_path):
        with open(best_val_info_path) as f:
            best_val_info = json.load(f)
        bv = _evaluate_checkpoint(run_label, dim, fixed_T, device, out_dir, val_ds, test_ds,
                                   best_val_ckpt_path, "bestval", save_reduced_costs)
        final_bestval = {
            **{k: final[k] for k in ("dim", "run", "run_label", "seed", "fixed_T", "num_epochs",
                                      "n_train", "n_val", "n_test")},
            "checkpoint": "best_val", "best_val_epoch": best_val_info["best_val_epoch"],
            "best_val_k_req_at_selection": best_val_info["best_val_k_req"],
            **bv,
        }
        with open(os.path.join(out_dir, "final_metrics_bestval.json"), "w") as f:
            json.dump(final_bestval, f, indent=2)
        print(
            f"[dim={dim}/{variant_label}] BESTVAL(epoch {best_val_info['best_val_epoch']}) "
            f"val_k_req={bv['val']['k_req_stats']['mean']:.2f} test_k_req={bv['test']['k_req_stats']['mean']:.2f}",
            flush=True,
        )
    return final


def _launch(dim, run_label, seed, fixed_T, log_path, save_reduced_costs=False, select_best_val=False):
    cmd = [PYTHON, "higher_dim_train.py", "--dim", str(dim), "--run_label", run_label, "--seed", str(seed)]
    if fixed_T is not None:
        cmd += ["--fixed_t", str(fixed_T)]
    if save_reduced_costs:
        cmd += ["--save_reduced_costs"]
    if select_best_val:
        cmd += ["--select_best_val"]
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    f = open(log_path, "w")
    f.write(f"CMD: {' '.join(cmd)}\n\n")
    f.flush()
    return subprocess.Popen(cmd, cwd=os.path.dirname(os.path.abspath(__file__)) or ".",
                             stdout=f, stderr=subprocess.STDOUT, env=env), f


def run_pairs_and_wait(jobs, save_reduced_costs=False, select_best_val=False, n_parallel=2):
    """jobs: list of (dim, run_label, seed, fixed_T). Runs n_parallel at a
    time (default 2, unchanged from before n_parallel existed)."""
    log_dir = os.path.join(RESULTS_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    results = {}
    for i in range(0, len(jobs), n_parallel):
        batch = jobs[i:i + n_parallel]
        procs = []
        for dim, run_label, seed, fixed_T in batch:
            label = variant_label_for(run_label, seed, fixed_T)
            log_path = os.path.join(log_dir, f"dim{dim}_{label}.log")
            print(f"starting dim={dim} {label}", flush=True)
            proc, fh = _launch(dim, run_label, seed, fixed_T, log_path,
                                save_reduced_costs=save_reduced_costs, select_best_val=select_best_val)
            procs.append((dim, run_label, seed, fixed_T, proc, fh))
        for dim, run_label, seed, fixed_T, proc, fh in procs:
            ret = proc.wait()
            fh.close()
            label = variant_label_for(run_label, seed, fixed_T)
            print(f"dim={dim} {label}: {'OK' if ret == 0 else 'FAILED'}", flush=True)
            if ret == 0:
                out_dir = os.path.join(RESULTS_DIR, f"dim_{dim}", label)
                with open(os.path.join(out_dir, "final_metrics.json")) as f:
                    results[(dim, label)] = json.load(f)
            else:
                results[(dim, label)] = None
    return results


def step2_temperature_selection():
    """Ranking only, 1 seed, T in STEP2_T_GRID, at each dim. Selects T by
    validation k_req per dimension, and checks the temperature red flags."""
    dims = (32, 64, 128)
    jobs = [(dim, "A1", 0, T) for dim in dims for T in STEP2_T_GRID]
    results = run_pairs_and_wait(jobs)

    report = {"t_grid": STEP2_T_GRID, "per_dim": {}, "red_flags": []}
    for dim in dims:
        by_T = {}
        for T in STEP2_T_GRID:
            label = variant_label_for("A1", 0, T)
            fm = results.get((dim, label))
            if fm is None:
                report["red_flags"].append(f"dim={dim} T={T}: run FAILED, no result")
                continue
            by_T[T] = fm

        if not by_T:
            report["per_dim"][dim] = {"error": "all runs failed"}
            continue

        best_T = min(by_T, key=lambda T: by_T[T]["val"]["k_req_stats"]["mean"])
        report["per_dim"][dim] = {
            "selected_T": best_T,
            "val_k_req_by_T": {T: by_T[T]["val"]["k_req_stats"]["mean"] for T in by_T},
            "test_k_req_by_T": {T: by_T[T]["test"]["k_req_stats"]["mean"] for T in by_T},
            "std_u_hat_by_T": {T: by_T[T]["std_u_hat_test"] for T in by_T},
            "final_metrics_by_T": by_T,
        }

        if best_T == min(STEP2_T_GRID) or best_T == max(STEP2_T_GRID):
            report["red_flags"].append(
                f"dim={dim}: best T={best_T} is at the EDGE of the grid {STEP2_T_GRID} -- "
                f"may need a wider grid (not changing it automatically)."
            )
        for T, fm in by_T.items():
            if fm["std_u_hat_test"] < 1e-4:
                report["red_flags"].append(
                    f"dim={dim} T={T}: std(u_hat)={fm['std_u_hat_test']:.2e} looks collapsed."
                )

    out_path = os.path.join(RESULTS_DIR, "step2_temperature_selection.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nsaved {out_path}", flush=True)
    print(json.dumps(report, indent=2))
    return report


def step2_widen(extra_t_by_dim):
    """Additive follow-up to step2_temperature_selection: trains only the
    NEW (dim, T) pairs given, then re-selects best T per dim across the
    UNION of new + already-on-disk results for that dim (existing runs are
    not retrained). extra_t_by_dim: {dim: [new T values]}. dims not present
    are left untouched (e.g. dim=128, already resolved, not re-examined)."""
    jobs = [(dim, "A1", 0, T) for dim, Ts in extra_t_by_dim.items() for T in Ts]
    new_results = run_pairs_and_wait(jobs)

    report = {"widened_t_by_dim": extra_t_by_dim, "per_dim": {}, "red_flags": []}
    for dim, new_Ts in extra_t_by_dim.items():
        full_grid = sorted(set(STEP2_T_GRID) | set(new_Ts))
        by_T = {}
        for T in full_grid:
            label = variant_label_for("A1", 0, T)
            out_dir = os.path.join(RESULTS_DIR, f"dim_{dim}", label)
            fm_path = os.path.join(out_dir, "final_metrics.json")
            if (dim, label) in new_results and new_results[(dim, label)] is not None:
                by_T[T] = new_results[(dim, label)]
            elif os.path.exists(fm_path):
                with open(fm_path) as f:
                    by_T[T] = json.load(f)
            else:
                report["red_flags"].append(f"dim={dim} T={T}: no result (new run failed or old run missing)")

        if not by_T:
            report["per_dim"][dim] = {"error": "all runs failed"}
            continue

        best_T = min(by_T, key=lambda T: by_T[T]["val"]["k_req_stats"]["mean"])
        report["per_dim"][dim] = {
            "full_grid": full_grid,
            "selected_T": best_T,
            "val_k_req_by_T": {T: by_T[T]["val"]["k_req_stats"]["mean"] for T in by_T},
            "test_k_req_by_T": {T: by_T[T]["test"]["k_req_stats"]["mean"] for T in by_T},
            "std_u_hat_by_T": {T: by_T[T]["std_u_hat_test"] for T in by_T},
        }
        if best_T == min(full_grid) or best_T == max(full_grid):
            report["red_flags"].append(
                f"dim={dim}: best T={best_T} is STILL at the edge of the widened grid {full_grid}."
            )
        for T, fm in by_T.items():
            if fm["std_u_hat_test"] < 1e-4:
                report["red_flags"].append(f"dim={dim} T={T}: std(u_hat)={fm['std_u_hat_test']:.2e} looks collapsed.")

    out_path = os.path.join(RESULTS_DIR, "step2_widened_temperature_selection.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nsaved {out_path}", flush=True)
    print(json.dumps(report, indent=2))
    return report


# Finalized per the Step 2 (+ widening) temperature selection: dim=32/64
# both resolved to an INTERIOR optimum at T=0.02 after widening down to
# {0.005, 0.01}; dim=128 was already interior at T=0.03 on the original
# grid. See step2_temperature_selection.json / step2_widened_temperature_selection.json.
STEP3_SELECTED_T = {32: 0.02, 64: 0.02, 128: 0.03}


def step3_main_training():
    """MSE (baseline) and ranking (A1, at each dim's finalized selected T),
    1 seed each, 32/64/128 -- 6 runs. Saves each model's per-test-instance
    reduced-cost matrix (and u*'s) to disk, per the plan's Step 3 requirement."""
    dims = (32, 64, 128)
    jobs = []
    for dim in dims:
        jobs.append((dim, "baseline", 0, None))
        jobs.append((dim, "A1", 0, STEP3_SELECTED_T[dim]))
    results = run_pairs_and_wait(jobs, save_reduced_costs=True)

    report = {"selected_T": STEP3_SELECTED_T, "per_dim": {}, "red_flags": []}
    for dim in dims:
        base_label = variant_label_for("baseline", 0, None)
        a1_label = variant_label_for("A1", 0, STEP3_SELECTED_T[dim])
        base_fm = results.get((dim, base_label))
        a1_fm = results.get((dim, a1_label))
        if base_fm is None:
            report["red_flags"].append(f"dim={dim} baseline: run FAILED, no result")
        if a1_fm is None:
            report["red_flags"].append(f"dim={dim} A1: run FAILED, no result")
        report["per_dim"][dim] = {"baseline": base_fm, "A1": a1_fm}

    out_path = os.path.join(RESULTS_DIR, "step3_main_training.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nsaved {out_path}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int)
    parser.add_argument("--run_label", type=str)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fixed_t", type=float, default=None)
    parser.add_argument("--num_epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--variant_label", type=str, default=None)
    parser.add_argument("--save_reduced_costs", action="store_true")
    parser.add_argument("--select_best_val", action="store_true")
    parser.add_argument("--step2", action="store_true")
    parser.add_argument("--step2_widen", action="store_true")
    parser.add_argument("--step3", action="store_true")
    args = parser.parse_args()

    if args.step2:
        step2_temperature_selection()
    elif args.step2_widen:
        step2_widen({32: [0.005, 0.01], 64: [0.005, 0.01]})
    elif args.step3:
        step3_main_training()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        run_one(args.dim, args.run_label, device, seed=args.seed, fixed_T=args.fixed_t,
                num_epochs=args.num_epochs, variant_label=args.variant_label,
                save_reduced_costs=args.save_reduced_costs, select_best_val=args.select_best_val)
