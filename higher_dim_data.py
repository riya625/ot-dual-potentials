"""Vectorized higher-dimensional data generation for the MSE-vs-ranking study.

Reuses existing pieces by import rather than reimplementing them:
  - data_generation._BASE_MEANS / WEIGHTS / compute_means / compute_centroid
    for the separation-scale mechanism (unchanged, just given a higher-dim
    base_means argument -- compute_means already accepts that override).
  - ot_solve.solve_instance / normalize_potentials / TRAIN_FRAC for the
    exact-solve + gauge-fixing + split, unchanged.

The only genuinely new piece is the SAMPLING step: the existing
data_generation.sample_gmm_cloud draws one point at a time (a Python loop
calling rng.multivariate_normal per point), which redoes an O(dim^3)
covariance decomposition on every single call -- fine at dim=5, but ~21
minutes for N=3000 at dim=128 (measured). sample_gmm_cloud_vectorized here
draws component assignments once, then one rng.multivariate_normal(...,
size=count) call per component -- same distribution, ~40x faster at dim=128,
but a DIFFERENT RNG consumption order, so it will not reproduce the old
generator bit-for-bit at the same seed (see sanity_checks.py's Step 1 check).

data_generation.py and ot_solve.py themselves are not modified by the
sampling change -- this file is purely additive.
"""

import json
import os
import time

import numpy as np
import ot

from data_generation import _BASE_MEANS, WEIGHTS, compute_means
from ot_solve import TRAIN_FRAC, normalize_potentials, solve_instance

SEPARATION_SCALE = 1.0  # "Separation 1.0" per the plan; same convention as the 5D runs


def extend_means_to_dim(target_dim, base_means=_BASE_MEANS):
    """Tile the fixed 5-coordinate base pattern out to `target_dim` columns,
    cycling it. Preserves per-coordinate mean VALUES exactly -- this is the
    "per-coordinate" convention: separation and spread both grow as
    sqrt(target_dim/5) together if covariance is extended the same way
    (see build_gmm_params), so their ratio stays fixed and only dimension
    changes, rather than overlap growing or shrinking with dimension.
    """
    base = np.asarray(base_means, dtype=float)  # (K, 5)
    reps = int(np.ceil(target_dim / base.shape[1]))
    return np.tile(base, (1, reps))[:, :target_dim]


def build_gmm_params(target_dim, separation_scale=SEPARATION_SCALE):
    """weights, means, covs at `target_dim`, same per-coordinate convention
    as the 5D generator (same WEIGHTS; COVS = same isotropic scales 1.0/1.5/0.7
    extended to target_dim via eye(target_dim), which is already per-coordinate
    since eye's diagonal doesn't change with dimension; means tiled from the
    same 5-coordinate base pattern, then passed through the EXISTING
    compute_means() for the separation scaling -- reused, not reimplemented).
    """
    base_means_d = extend_means_to_dim(target_dim)
    means = compute_means(separation_scale=separation_scale, base_means=base_means_d, weights=WEIGHTS)
    covs = [
        (1.0 * np.eye(target_dim)).tolist(),
        (1.5 * np.eye(target_dim)).tolist(),
        (0.7 * np.eye(target_dim)).tolist(),
    ]
    return WEIGHTS, means, covs


def sample_gmm_cloud_vectorized(n_points, weights, means, covs, rng):
    """Same distribution as data_generation.sample_gmm_cloud (each point
    independently drawn from the full mixture), but draws all component
    assignments at once and then one multivariate_normal(..., size=count)
    call per component, instead of one call per point. NOT bit-reproducible
    against the per-point loop at the same seed (different RNG consumption
    order) -- see Step 1's reproduction check for what DOES still match.
    """
    weights = np.asarray(weights, dtype=float)
    means = np.asarray(means, dtype=float)
    covs = np.asarray(covs, dtype=float)
    dim = means.shape[1]

    comps = rng.choice(len(weights), size=n_points, p=weights)
    points = np.empty((n_points, dim), dtype=float)
    for c in range(len(weights)):
        mask = comps == c
        count = int(mask.sum())
        if count:
            points[mask] = rng.multivariate_normal(means[c], covs[c], size=count)
    return points


def generate_instance_vectorized(n_points, weights, means, covs, rng):
    X = sample_gmm_cloud_vectorized(n_points, weights, means, covs, rng)
    Y = sample_gmm_cloud_vectorized(n_points, weights, means, covs, rng)
    return X, Y


def generate_dataset_vectorized(num_instances, n_points, weights, means, covs, seed):
    rng = np.random.default_rng(seed)
    return [
        generate_instance_vectorized(n_points, weights, means, covs, rng)
        for _ in range(num_instances)
    ]


def build_and_save_dataset(dim, num_instances, n_points, seed, out_dir,
                            separation_scale=SEPARATION_SCALE, check_every=50):
    """Same save format/conventions as ot_solve.build_and_save_dataset
    (train.npz: X,Y,u_star; test.npz: +v_star,pi_star; TRAIN_FRAC split),
    but using the vectorized higher-dim generator. Returns the list of
    per-instance solve results too (status, etc.) for the sanity checks,
    since Step 1 needs those and re-solving would be wasteful.
    """
    os.makedirs(out_dir, exist_ok=True)
    weights, means, covs = build_gmm_params(dim, separation_scale)

    with open(os.path.join(out_dir, "gmm_params.json"), "w") as f:
        json.dump({"dim": dim, "weights": weights, "means": means, "covs": covs,
                    "separation_scale": separation_scale}, f, indent=2)

    print(f"[dim={dim}] generating {num_instances} instances (n_points={n_points}, seed={seed})...", flush=True)
    t0 = time.time()
    instances = generate_dataset_vectorized(num_instances, n_points, weights, means, covs, seed)
    print(f"  generation done in {time.time() - t0:.2f}s", flush=True)

    X_all = np.empty((num_instances, n_points, dim), dtype=np.float32)
    Y_all = np.empty((num_instances, n_points, dim), dtype=np.float32)
    u_all = np.empty((num_instances, n_points), dtype=np.float32)
    v_all = np.empty((num_instances, n_points), dtype=np.float32)
    pi_all = np.empty((num_instances, n_points, n_points), dtype=np.float32)
    statuses = []

    t0 = time.time()
    for k, (X, Y) in enumerate(instances):
        sol = solve_instance(X, Y)
        u_norm, v_norm = normalize_potentials(sol["u"], sol["v"])
        X_all[k], Y_all[k] = X, Y
        u_all[k], v_all[k], pi_all[k] = u_norm, v_norm, sol["pi"]
        statuses.append(sol["status"])
        if (k + 1) % check_every == 0 or (k + 1) == num_instances:
            print(f"  solved {k + 1}/{num_instances}  ({time.time() - t0:.1f}s)", flush=True)

    n_train = int(round(num_instances * TRAIN_FRAC))
    train_path = os.path.join(out_dir, "train.npz")
    test_path = os.path.join(out_dir, "test.npz")
    np.savez_compressed(train_path, X=X_all[:n_train], Y=Y_all[:n_train], u_star=u_all[:n_train])
    np.savez_compressed(
        test_path, X=X_all[n_train:], Y=Y_all[n_train:], u_star=u_all[n_train:],
        v_star=v_all[n_train:], pi_star=pi_all[n_train:],
    )
    print(f"[dim={dim}] wrote {train_path} ({n_train}) and {test_path} ({num_instances - n_train})", flush=True)
    return {"X": X_all, "Y": Y_all, "u_star": u_all, "v_star": v_all, "pi_star": pi_all,
            "status": statuses, "n_train": n_train}
