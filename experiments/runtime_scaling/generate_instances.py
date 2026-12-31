"""Generates the n=500/1000/2000 instance sets (100 instances each), same
GMM generator/settings as the dim-5 test set, fixed recorded seeds (see
config.NEW_INSTANCE_SEED). Reuses data_generation.py / ot_solve.py's core
functions UNCHANGED via import -- this file only adds a thin "don't do an
80/20 split, just save everything as one block" wrapper (ot_solve.py's own
build_and_save_dataset always splits 80/20, which isn't what a pure
benchmark instance set needs).

n=100 needs no generation -- it reuses the existing 600-instance
data/test.npz directly (read-only).

Resumable: skips any n whose data file already exists and has the expected
instance count."""
import json
import os
import sys
import time

import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(EXP_DIR))
sys.path.insert(0, REPO)

import config  # noqa: E402
from data_generation import COVS, WEIGHTS, compute_means, generate_dataset  # noqa: E402
from ot_solve import normalize_potentials, solve_instance  # noqa: E402


def data_path(n):
    return os.path.join(config.DATA_DIR, f"n{n}.npz")


def meta_path(n):
    return os.path.join(config.DATA_DIR, f"n{n}_meta.json")


def already_done(n):
    p = data_path(n)
    if not os.path.exists(p):
        return False
    try:
        with np.load(p) as d:
            return d["X"].shape[0] == config.N_INSTANCES[n]
    except Exception:
        return False


def generate_one_size(n):
    seed = config.NEW_INSTANCE_SEED[n]
    num_instances = config.N_INSTANCES[n]
    means = compute_means(config.SEPARATION_SCALE)

    print(f"[generate_instances] n={n}: generating {num_instances} instances, seed={seed} ...", flush=True)
    t0 = time.perf_counter()
    instances = generate_dataset(num_instances, n, WEIGHTS, means, COVS, seed)
    t_gen = time.perf_counter() - t0

    X_all = np.empty((num_instances, n, 5), dtype=np.float32)
    Y_all = np.empty((num_instances, n, 5), dtype=np.float32)
    u_all = np.empty((num_instances, n), dtype=np.float32)
    v_all = np.empty((num_instances, n), dtype=np.float32)
    pi_all = np.empty((num_instances, n, n), dtype=np.float32)
    solve_times = np.empty(num_instances, dtype=np.float64)

    t0 = time.perf_counter()
    for k, (X, Y) in enumerate(instances):
        ts = time.perf_counter()
        sol = solve_instance(X, Y)
        solve_times[k] = time.perf_counter() - ts
        u_norm, v_norm = normalize_potentials(sol["u"], sol["v"])
        X_all[k] = X
        Y_all[k] = Y
        u_all[k] = u_norm
        v_all[k] = v_norm
        pi_all[k] = sol["pi"]
        if (k + 1) % 20 == 0 or (k + 1) == num_instances:
            elapsed = time.perf_counter() - t0
            print(f"  [generate_instances] n={n}: solved {k + 1}/{num_instances} "
                  f"({elapsed:.1f}s, {elapsed / (k + 1):.3f}s/inst avg)", flush=True)
    t_solve_total = time.perf_counter() - t0

    np.savez_compressed(data_path(n), X=X_all, Y=Y_all, u_star=u_all, v_star=v_all, pi_star=pi_all)
    meta = {
        "n": n, "num_instances": num_instances, "seed": seed,
        "separation_scale": config.SEPARATION_SCALE,
        "generation_time_sec": t_gen, "ground_truth_solve_total_sec": t_solve_total,
        "ground_truth_solve_mean_sec": float(solve_times.mean()),
        "ground_truth_solve_median_sec": float(np.median(solve_times)),
    }
    with open(meta_path(n), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[generate_instances] n={n}: saved {data_path(n)} "
          f"(gen={t_gen:.1f}s, ground-truth solve total={t_solve_total:.1f}s, "
          f"mean/instance={solve_times.mean():.3f}s)", flush=True)


def main():
    for n in config.N_VALUES:
        if n == 100:
            print(f"[generate_instances] n=100: reusing existing {config.EXISTING_TEST_PATH} (read-only), skipping generation.", flush=True)
            continue
        if already_done(n):
            print(f"[generate_instances] n={n}: already generated ({data_path(n)}), skipping.", flush=True)
            continue
        generate_one_size(n)
    print("[generate_instances] done.", flush=True)


if __name__ == "__main__":
    main()
