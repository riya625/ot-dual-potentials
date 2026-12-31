"""Loss-function comparison study for DualPotentialTransformer.

Compares 4 training losses (baseline MSE, A1 row+col cross-entropy on r_hat,
A2 = A1 + 0.1*MSE, B = A1 + a learned pairwise correction head) at two
existing separation levels (well-mixed / well-separated), bidirectional
screening only throughout. See the ground rules in the originating request:
this file is a separate entry point from run_separation_sweep.py / train.py
/ evaluate.py, and none of those are modified in ways that change their
existing behavior -- only additive functions/methods were added to
screen.py and model.py.

All outputs (checkpoints, logs, metrics, plots) go under results_loss_study/.

Usage:
    python run_loss_study.py --smoke_test             # tiny settings, all runs
    python run_loss_study.py --only sep_0.15,baseline  # one run
    python run_loss_study.py                            # full priority-ordered sweep
    python run_loss_study.py --summarize_only            # just rebuild plots/tables
"""

import argparse
import csv
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from evaluate import CORRECTNESS_REL_TOL, restricted_exact_solve
from model import DualPotentialTransformer
from screen import (
    build_sparse_graph,
    compute_k_req,
    compute_reduced_costs_torch,
    compute_v_hat_torch,
)
from train import BATCH_SIZE, GRAD_CLIP_NORM, LEARNING_RATE, NUM_EPOCHS, SEED, compute_norm_stats

# --- Config ------------------------------------------------------------------
RESULTS_DIR = "results_loss_study"
LOG_DIR = os.path.join(RESULTS_DIR, "logs")

# Two existing separation levels: one well-mixed, one well-separated. Reuses
# the datasets exactly as already generated (data/sep_*/train.npz, test.npz)
# -- same instances, same seed, nothing regenerated.
SEPARATIONS = {
    "sep_0.15": {"train_path": "data/sep_0.15/train.npz", "test_path": "data/sep_0.15/test.npz",
                 "description": "well-mixed"},
    "sep_2.0": {"train_path": "data/sep_2.0/train.npz", "test_path": "data/sep_2.0/test.npz",
                "description": "well-separated"},
    # the original baseline dataset at the repo root IS separation_scale=1.0;
    # reused as-is, never touched/regenerated.
    "sep_1.0": {"train_path": "data/train.npz", "test_path": "data/test.npz",
                "description": "baseline (separation_scale=1.0)"},
}

RUN_LABELS = ["baseline", "A1", "A2", "B"]
# Priority order: Baseline and A1 at both separations, then B, then A2.
RUN_ORDER = [
    ("sep_0.15", "baseline"), ("sep_2.0", "baseline"),
    ("sep_0.15", "A1"), ("sep_2.0", "A1"),
    ("sep_0.15", "B"), ("sep_2.0", "B"),
    ("sep_0.15", "A2"), ("sep_2.0", "A2"),
]

# k-grid for coverage/correctness/density sweeps (bidirectional topk only).
K_GRID = [3, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 100]
# Smaller grid + test-instance subsample for the timing comparison (solver
# calls are the expensive part; full K_GRID x full test set would be slow
# for no extra statistical value here).
TIMING_K_GRID = [5, 10, 20, 30, 50, 75, 100]
TIMING_N_INSTANCES = 100

A2_MSE_WEIGHT = 0.1


# ==============================================================================
# Data: per-instance cost-normalized dataset, with support permutation sigma
# ==============================================================================

def ensure_train_support(train_path, cache_path):
    """train.npz deliberately excludes pi_star (see data_generation_spec /
    CLAUDE (OT).md). The new losses need the support permutation sigma as a
    training label, so recompute pi_star for the TRAIN split by re-solving
    OT exactly on the already-saved X, Y (same instances, no new sampling --
    just recomputing a value we chose not to persist). Cached so this runs
    once per separation, not once per run."""
    if os.path.exists(cache_path):
        return np.load(cache_path)["sigma"]

    data = np.load(train_path)
    X_all, Y_all = data["X"], data["Y"]
    N, n, _ = X_all.shape
    sigma = np.empty((N, n), dtype=np.int64)
    a = b = np.ones(n) / n
    t0 = time.time()
    for idx in range(N):
        res = ot.solve_sample(X_all[idx], Y_all[idx], a, b, metric="sqeuclidean")
        sigma[idx] = np.asarray(res.plan).argmax(axis=1)
        if (idx + 1) % 500 == 0:
            print(f"  [train support cache] {idx + 1}/{N}  ({time.time() - t0:.1f}s)", flush=True)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, sigma=sigma)
    print(f"  [train support cache] saved {cache_path} ({time.time() - t0:.1f}s total)", flush=True)
    return sigma


class NormalizedPairDataset(Dataset):
    """Wraps an existing train/test npz. Computes the per-instance cost
    matrix C from X, Y (via the ||x||^2+||y||^2-2x.y expansion, to avoid
    materializing an (N,n,n,dim) intermediate), then divides C, u_star, and
    v_star (if present) by that instance's mean cost -- the normalization
    this whole study is run under.

    sigma/sigma_inv (support permutation and its inverse) come from pi_star
    when present (test split), or from `sigma_override` (train split, via
    ensure_train_support).
    """

    def __init__(self, npz_path, sigma_override=None):
        data = np.load(npz_path)
        X = data["X"].astype(np.float32)
        Y = data["Y"].astype(np.float32)
        u_star = data["u_star"].astype(np.float32)
        v_star = data["v_star"].astype(np.float32) if "v_star" in data.files else None
        pi_star = data["pi_star"] if "pi_star" in data.files else None

        X2 = (X ** 2).sum(-1)  # (N, n)
        Y2 = (Y ** 2).sum(-1)  # (N, n)
        XY = np.einsum("bid,bjd->bij", X, Y)  # (N, n, n)
        C = X2[:, :, None] + Y2[:, None, :] - 2 * XY
        mean_cost = C.mean(axis=(1, 2))  # (N,)

        self.X = torch.from_numpy(X)
        self.Y = torch.from_numpy(Y)
        self.C = torch.from_numpy((C / mean_cost[:, None, None]).astype(np.float32))
        self.u_star = torch.from_numpy((u_star / mean_cost[:, None]).astype(np.float32))
        self.mean_cost = torch.from_numpy(mean_cost)
        self.v_star = (
            torch.from_numpy((v_star / mean_cost[:, None]).astype(np.float32))
            if v_star is not None else None
        )
        self.C_raw_mean_cost = mean_cost  # kept for un-normalizing if ever needed

        if pi_star is not None:
            sigma = pi_star.argmax(axis=2)
        elif sigma_override is not None:
            sigma = sigma_override
        else:
            sigma = None
        self.sigma = torch.from_numpy(sigma).long() if sigma is not None else None
        self.sigma_inv = (
            torch.from_numpy(np.argsort(sigma, axis=1)).long() if sigma is not None else None
        )

        if pi_star is not None:
            self.pi_star = pi_star  # raw (a probability mass, not a cost -- no scaling needed)
        elif sigma is not None:
            # train split: no pi_star saved (by design -- see
            # data_generation_spec_OT_solve.md). Build a proxy plan that
            # carries the true-support edges from sigma, so any code that
            # only ever thresholds pi_star > 1e-8 (every use in this file)
            # still works. Same construction SlicedDataset uses.
            n = X.shape[1]
            pi = np.zeros((X.shape[0], n, n), dtype=np.float32)
            for k in range(X.shape[0]):
                pi[k, np.arange(n), sigma[k]] = 1.0
            self.pi_star = pi
        else:
            self.pi_star = None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.sigma is not None:
            return self.X[idx], self.Y[idx], self.C[idx], self.u_star[idx], self.sigma[idx], self.sigma_inv[idx]
        return self.X[idx], self.Y[idx], self.C[idx], self.u_star[idx]


def load_test_dataset(separation_label):
    return NormalizedPairDataset(SEPARATIONS[separation_label]["test_path"])


def load_datasets(separation_label):
    cfg = SEPARATIONS[separation_label]
    sep_dir = os.path.join(RESULTS_DIR, separation_label)
    cache_path = os.path.join(sep_dir, "train_support_cache.npz")
    train_sigma = ensure_train_support(cfg["train_path"], cache_path)
    train_ds = NormalizedPairDataset(cfg["train_path"], sigma_override=train_sigma)
    test_ds = load_test_dataset(separation_label)
    return train_ds, test_ds


# Fixed validation split (independent of any run's training seed) so every
# run trained with it is comparable. 20% of the training instances held out
# for model/T selection; the test set is untouched and separate as always.
VAL_FRAC = 0.2
VAL_SPLIT_SEED = 12345


def get_train_val_indices(n_total, val_frac=VAL_FRAC, split_seed=VAL_SPLIT_SEED):
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(n_total)
    n_val = int(round(n_total * val_frac))
    return perm[n_val:], perm[:n_val]  # train_idx, val_idx


class SlicedDataset(Dataset):
    """A read-only view into a NormalizedPairDataset's already-computed
    tensors, restricted to `indices` -- exposes the same public attributes
    (.X, .Y, .C, .u_star, .sigma, .sigma_inv, .pi_star) so it's a drop-in for
    train_one_run/predict_scores/screening_sweep/eval_epoch, which all read
    those as whole arrays. Used for the train/validation split.

    If the base dataset has no real pi_star (the train split, which doesn't
    save one), a proxy plan is built from sigma: it carries a 1 at exactly
    the true-support position per row, 0 elsewhere -- sufficient for every
    downstream use, which only ever thresholds pi_star > 1e-8 to recover the
    support mask.
    """

    def __init__(self, base, indices):
        self.indices = np.asarray(indices)
        self.X = base.X[self.indices]
        self.Y = base.Y[self.indices]
        self.C = base.C[self.indices]
        self.u_star = base.u_star[self.indices]
        self.sigma = base.sigma[self.indices] if base.sigma is not None else None
        self.sigma_inv = base.sigma_inv[self.indices] if base.sigma_inv is not None else None
        if base.pi_star is not None:
            self.pi_star = base.pi_star[self.indices]
        elif self.sigma is not None:
            n = self.X.shape[1]
            sigma_np = self.sigma.numpy()
            pi = np.zeros((len(self.indices), n, n), dtype=np.float32)
            for k in range(len(self.indices)):
                pi[k, np.arange(n), sigma_np[k]] = 1.0
            self.pi_star = pi
        else:
            self.pi_star = None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.sigma is not None:
            return self.X[idx], self.Y[idx], self.C[idx], self.u_star[idx], self.sigma[idx], self.sigma_inv[idx]
        return self.X[idx], self.Y[idx], self.C[idx], self.u_star[idx]


def load_train_val_test(separation_label):
    """Full train/val/test triple using the fixed 80/20 split of the
    training instances. train/val are SlicedDataset views sharing the same
    underlying NormalizedPairDataset (so, e.g., compute_norm_stats(train)
    only ever sees the 80% train portion -- no leakage from val)."""
    full_train_ds, test_ds = load_datasets(separation_label)
    train_idx, val_idx = get_train_val_indices(len(full_train_ds))
    train_ds = SlicedDataset(full_train_ds, train_idx)
    val_ds = SlicedDataset(full_train_ds, val_idx)
    return train_ds, val_ds, test_ds


# ==============================================================================
# Losses
# ==============================================================================

def centered_mse(u_hat, u_star):
    """MSE on instance-mean-centered u_hat/u_star -- gauge-invariant (an
    additive constant shift is not a real error for a dual potential)."""
    u_hat_c = u_hat - u_hat.mean(dim=1, keepdim=True)
    u_star_c = u_star - u_star.mean(dim=1, keepdim=True)
    return F.mse_loss(u_hat_c, u_star_c)


def cross_entropy_rows_cols(scores, sigma, sigma_inv, T):
    """Row CE (logits -scores/T over targets, label sigma) averaged with
    column CE (logits -scores/T over sources, label sigma_inv). scores,
    sigma, sigma_inv: (B, n, n) / (B, n) / (B, n)."""
    n = scores.shape[1]
    row_logits = (-scores / T).reshape(-1, n)
    row_ce = F.cross_entropy(row_logits, sigma.reshape(-1))
    col_logits = (-scores.transpose(-1, -2) / T).reshape(-1, n)
    col_ce = F.cross_entropy(col_logits, sigma_inv.reshape(-1))
    return (row_ce + col_ce) / 2


class PairwiseHead(nn.Module):
    """g_ij = MLP([h_i, h'_j, c_ij, r_ij]). Last layer zero-initialized so
    g=0 everywhere at init -- run B starts out identical to A1."""

    def __init__(self, d_model, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d_model + 2, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, src_hidden, tgt_hidden, C, r_hat):
        B, n, d = src_hidden.shape
        m = tgt_hidden.shape[1]
        h_i = src_hidden.unsqueeze(2).expand(B, n, m, d)
        h_j = tgt_hidden.unsqueeze(1).expand(B, n, m, d)
        feat = torch.cat([h_i, h_j, C.unsqueeze(-1), r_hat.unsqueeze(-1)], dim=-1)
        return self.net(feat).squeeze(-1)


def compute_loss(run_label, model, log_T, pairwise_head, X, Y, C, u_star, sigma, sigma_inv):
    """Dispatches to the right loss for `run_label`. Always returns
    (loss, u_hat, diag_dict) -- diag_dict has per-run diagnostic scalars
    (python floats) for logging."""
    if run_label == "baseline":
        u_hat = model(X, Y)
        loss = centered_mse(u_hat, u_star)
        return loss, u_hat, {"mse": loss.item()}

    if run_label == "B":
        u_hat, src_h, tgt_h = model.forward_with_hidden(X, Y)
    else:
        u_hat = model(X, Y)
        src_h = tgt_h = None

    v_hat = compute_v_hat_torch(u_hat, C)
    r_hat = compute_reduced_costs_torch(u_hat, v_hat, C)
    T = torch.exp(log_T)
    ce_r = cross_entropy_rows_cols(r_hat, sigma, sigma_inv, T)

    if run_label == "A1":
        return ce_r, u_hat, {"ce_r": ce_r.item(), "T": T.item()}

    if run_label == "A2":
        mse = centered_mse(u_hat, u_star)
        loss = ce_r + A2_MSE_WEIGHT * mse
        return loss, u_hat, {"ce_r": ce_r.item(), "mse": mse.item(), "T": T.item()}

    if run_label == "B":
        g = pairwise_head(src_h, tgt_h, C, r_hat)
        s = r_hat + g
        ce_s = cross_entropy_rows_cols(s, sigma, sigma_inv, T)
        loss = ce_s + ce_r
        diag = {
            "ce_r": ce_r.item(), "ce_s": ce_s.item(), "T": T.item(),
            "mean_abs_g": g.detach().abs().mean().item(),
            "mean_abs_r": r_hat.detach().abs().mean().item(),
        }
        return loss, u_hat, diag

    raise ValueError(f"unknown run_label {run_label!r}")


# ==============================================================================
# Training
# ==============================================================================

def build_model_and_extras(run_label, input_dim, device, fixed_T=None):
    """fixed_T: if given (A1/A2/B only), log_T is a constant (not in `params`,
    never updated by the optimizer) set to log(fixed_T), instead of a
    learnable nn.Parameter starting at log_T=0 (T=1)."""
    model = DualPotentialTransformer(input_dim=input_dim).to(device)
    params = list(model.parameters())
    log_T = pairwise_head = None
    if run_label in ("A1", "A2", "B"):
        if fixed_T is not None:
            log_T = torch.tensor(float(np.log(fixed_T)), device=device)  # not a Parameter: fixed
        else:
            log_T = nn.Parameter(torch.zeros((), device=device))
            params.append(log_T)
    if run_label == "B":
        d_model = model.embed.out_features
        pairwise_head = PairwiseHead(d_model).to(device)
        params += list(pairwise_head.parameters())
    return model, log_T, pairwise_head, params


def load_run_checkpoint(separation_label, run_label, device, fixed_T=None, dispatch_label=None):
    """Loads an already-trained model/log_T/pairwise_head from its saved
    checkpoint (no training). `run_label` here names the checkpoint
    DIRECTORY (results_loss_study/<sep>/<run_label>/). dispatch_label is the
    loss-dispatch key ("baseline"/"A1"/"A2"/"B") passed to
    build_model_and_extras -- defaults to run_label, which is correct when
    the directory name IS the dispatch key (the canonical "baseline"/"A1"
    runs); pass it explicitly for custom-named directories (e.g.
    "A1_fixedT", "A1_T0.03_seed1") that aren't themselves a dispatch key.
    """
    dispatch_label = dispatch_label or run_label
    out_dir = os.path.join(RESULTS_DIR, separation_label, run_label)
    test_ds_input_dim = NormalizedPairDataset(SEPARATIONS[separation_label]["test_path"]).X.shape[-1]
    model, log_T, pairwise_head, _ = build_model_and_extras(dispatch_label, test_ds_input_dim, device, fixed_T=fixed_T)
    ckpt = torch.load(os.path.join(out_dir, "checkpoint.pth"), map_location=device)
    model.load_state_dict(ckpt["model"])
    if log_T is not None and fixed_T is None and "log_T" in ckpt:
        with torch.no_grad():
            log_T.copy_(ckpt["log_T"].to(device))
    if pairwise_head is not None and "pairwise_head" in ckpt:
        pairwise_head.load_state_dict(ckpt["pairwise_head"])
    return model, log_T, pairwise_head


def _unpack_batch(batch, device):
    if len(batch) == 6:
        X, Y, C, u_star, sigma, sigma_inv = batch
        sigma, sigma_inv = sigma.to(device), sigma_inv.to(device)
    else:
        X, Y, C, u_star = batch
        sigma = sigma_inv = None
    return X.to(device), Y.to(device), C.to(device), u_star.to(device), sigma, sigma_inv


@torch.no_grad()
def eval_epoch(run_label, model, log_T, pairwise_head, loader, device):
    """One clean pass: centered MSE/R^2 (comparable across every run type)
    plus the run's own native loss value, pooled over the whole split."""
    model.eval()
    if pairwise_head is not None:
        pairwise_head.eval()
    total_se = total_u = total_u2 = 0.0
    count = 0
    loss_sum, n_batches = 0.0, 0
    for batch in loader:
        X, Y, C, u_star, sigma, sigma_inv = _unpack_batch(batch, device)
        loss, u_hat, _ = compute_loss(run_label, model, log_T, pairwise_head, X, Y, C, u_star, sigma, sigma_inv)
        loss_sum += loss.item()
        n_batches += 1
        u_hat_c = u_hat - u_hat.mean(dim=1, keepdim=True)
        u_star_c = u_star - u_star.mean(dim=1, keepdim=True)
        total_se += ((u_hat_c - u_star_c) ** 2).sum().item()
        total_u += u_star_c.sum().item()
        total_u2 += (u_star_c ** 2).sum().item()
        count += u_star_c.numel()
    mse = total_se / count
    ss_tot = total_u2 - total_u ** 2 / count  # sum-level, like total_se -- NOT divided by count
    r2 = 1.0 - total_se / ss_tot if ss_tot > 0 else float("nan")
    return {"loss": loss_sum / n_batches, "centered_mse": mse, "centered_r2": r2}


def train_one_run(separation_label, run_label, train_ds, test_ds, device, out_dir, num_epochs=NUM_EPOCHS,
                   init_checkpoint=None, fixed_T=None, train_subset=None, log_label=None, seed=SEED,
                   val_ds_for_checkpoint=None):
    """init_checkpoint: path to a checkpoint.pth to warm-start model weights
    from (e.g. fine-tuning A1's loss starting from the baseline's weights).
    fixed_T: see build_model_and_extras. train_subset: if given, only the
    first `train_subset` training instances are used (for an overfit check).
    seed: torch/numpy seed for model init + batch shuffling (robustness runs
    use different seeds; everything else about training is unchanged).

    val_ds_for_checkpoint: if given, after every epoch also computes this
    dataset's mean bidirectional-topk k_req (via predict_scores +
    screen.compute_k_req -- a rank computation, no LP solve, cheap) and
    tracks whichever epoch had the lowest value. At the end, IN ADDITION to
    the existing (unchanged) last-epoch checkpoint.pth, saves that best
    epoch's weights to checkpoint_best_val.pth and its (epoch, k_req) to
    best_val_info.json in out_dir. Return signature is unchanged either way
    -- callers that want this info read best_val_info.json themselves.
    Left as None (default), nothing here runs and behavior is identical to
    before this parameter existed."""
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    log_label = log_label or run_label

    if train_subset is not None:
        from torch.utils.data import Subset
        train_ds_for_loader = Subset(train_ds, range(train_subset))
    else:
        train_ds_for_loader = train_ds
    train_loader = DataLoader(train_ds_for_loader, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    input_dim = train_ds.X.shape[-1]

    model, log_T, pairwise_head, params = build_model_and_extras(run_label, input_dim, device, fixed_T=fixed_T)
    coord_mean, coord_std, u_std = compute_norm_stats(train_ds)
    model.set_normalization(coord_mean, coord_std, u_std)
    if init_checkpoint is not None:
        init_ckpt = torch.load(init_checkpoint, map_location=device)
        model.load_state_dict(init_ckpt["model"])
    optimizer = torch.optim.Adam(params, lr=LEARNING_RATE)

    history = []
    best_val_k_req, best_val_epoch, best_val_state = None, None, None
    t0 = time.time()
    for epoch in range(num_epochs):
        model.train()
        if pairwise_head is not None:
            pairwise_head.train()
        for batch in train_loader:
            X, Y, C, u_star, sigma, sigma_inv = _unpack_batch(batch, device)
            optimizer.zero_grad()
            loss, _, _ = compute_loss(run_label, model, log_T, pairwise_head, X, Y, C, u_star, sigma, sigma_inv)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP_NORM)
            optimizer.step()

        train_diag = eval_epoch(run_label, model, log_T, pairwise_head, train_loader, device)
        test_diag = eval_epoch(run_label, model, log_T, pairwise_head, test_loader, device)
        row = {"epoch": epoch + 1}
        row.update({f"train_{k}": v for k, v in train_diag.items()})
        row.update({f"test_{k}": v for k, v in test_diag.items()})
        history.append(row)
        print(
            f"[{separation_label}/{log_label}] epoch {epoch + 1}/{num_epochs}  "
            f"train_loss={train_diag['loss']:.4f} test_loss={test_diag['loss']:.4f}  "
            f"train_r2={train_diag['centered_r2']:.4f} test_r2={test_diag['centered_r2']:.4f}",
            flush=True,
        )

        if val_ds_for_checkpoint is not None:
            _, r_hat_val, _ = predict_scores(run_label, model, log_T, pairwise_head, val_ds_for_checkpoint, device)
            pi_star_val = val_ds_for_checkpoint.pi_star
            val_k_req = float(np.mean([
                compute_k_req(r_hat_val[i], pi_star_val[i] > 1e-8) for i in range(len(r_hat_val))
            ]))
            if best_val_k_req is None or val_k_req < best_val_k_req:
                best_val_k_req, best_val_epoch = val_k_req, epoch + 1
                best_val_state = {"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                if log_T is not None:
                    best_val_state["log_T"] = log_T.detach().cpu().clone()
                if pairwise_head is not None:
                    best_val_state["pairwise_head"] = {
                        k: v.detach().cpu().clone() for k, v in pairwise_head.state_dict().items()
                    }
    elapsed = time.time() - t0
    print(f"[{separation_label}/{log_label}] training done in {elapsed:.1f}s", flush=True)

    # --- save checkpoint + per-epoch metrics ---
    ckpt = {"model": model.state_dict()}
    if log_T is not None:
        ckpt["log_T"] = log_T.detach().cpu()
    if pairwise_head is not None:
        ckpt["pairwise_head"] = pairwise_head.state_dict()
    torch.save(ckpt, os.path.join(out_dir, "checkpoint.pth"))

    if val_ds_for_checkpoint is not None and best_val_state is not None:
        torch.save(best_val_state, os.path.join(out_dir, "checkpoint_best_val.pth"))
        with open(os.path.join(out_dir, "best_val_info.json"), "w") as f:
            json.dump({"best_val_epoch": best_val_epoch, "best_val_k_req": best_val_k_req}, f, indent=2)
        print(
            f"[{separation_label}/{log_label}] best val k_req={best_val_k_req:.3f} at epoch {best_val_epoch}",
            flush=True,
        )

    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    plt.figure()
    plt.plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="train")
    plt.plot([r["epoch"] for r in history], [r["test_loss"] for r in history], label="test")
    plt.xlabel("epoch")
    plt.ylabel(f"{run_label} loss")
    plt.legend()
    plt.savefig(os.path.join(out_dir, "loss_curve.png"))
    plt.close()

    plt.figure()
    plt.plot([r["epoch"] for r in history], [r["train_centered_r2"] for r in history], label="train")
    plt.plot([r["epoch"] for r in history], [r["test_centered_r2"] for r in history], label="test")
    plt.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
    plt.xlabel("epoch")
    plt.ylabel(r"centered $R^2$")
    plt.ylim(top=1.0)
    plt.legend()
    plt.savefig(os.path.join(out_dir, "r2_curve.png"))
    plt.close()

    return model, log_T, pairwise_head, elapsed


# ==============================================================================
# Screening metrics: coverage / correctness / density / k_req (bidirectional only)
# ==============================================================================

@torch.no_grad()
def predict_scores(run_label, model, log_T, pairwise_head, dataset, device):
    """Runs the trained model over the whole dataset; returns numpy arrays
    (u_hat, r_hat, s_or_None) each (N, n) / (N, n, n)."""
    model.eval()
    if pairwise_head is not None:
        pairwise_head.eval()
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    u_hats, r_hats, scores = [], [], []
    for batch in loader:
        X, Y, C, u_star, sigma, sigma_inv = _unpack_batch(batch, device)
        if run_label == "B":
            u_hat, src_h, tgt_h = model.forward_with_hidden(X, Y)
        else:
            u_hat = model(X, Y)
        v_hat = compute_v_hat_torch(u_hat, C)
        r_hat = compute_reduced_costs_torch(u_hat, v_hat, C)
        u_hats.append(u_hat.cpu().numpy())
        r_hats.append(r_hat.cpu().numpy())
        if run_label == "B":
            g = pairwise_head(src_h, tgt_h, C, r_hat)
            scores.append((r_hat + g).cpu().numpy())
    u_hat_all = np.concatenate(u_hats, axis=0)
    r_hat_all = np.concatenate(r_hats, axis=0)
    s_all = np.concatenate(scores, axis=0) if scores else None
    return u_hat_all, r_hat_all, s_all


def screening_sweep(score_all, C_all, pi_star_all, k_grid):
    """Bidirectional-topk-only coverage/correctness/density sweep, plus
    per-instance k_req. score_all is r_hat (or s for run B's primary
    screening) -- whatever the candidate graph should be built from."""
    n_instances, n_points, _ = C_all.shape
    a = b = np.ones(n_points) / n_points
    coverage_sum = {k: 0.0 for k in k_grid}
    n_correct = {k: 0 for k in k_grid}
    n_infeasible = {k: 0 for k in k_grid}
    density_sum = {k: 0.0 for k in k_grid}
    k_req_list = []

    for idx in range(n_instances):
        C, pi_star, score = C_all[idx], pi_star_all[idx], score_all[idx]
        true_support = pi_star > 1e-8
        n_true_edges = int(true_support.sum())
        true_cost = float(np.sum(pi_star * C))
        k_req_list.append(compute_k_req(score, true_support))

        for k in k_grid:
            mask = build_sparse_graph(score, method="topk_bidirectional", k=k)
            coverage_sum[k] += (mask & true_support).sum() / n_true_edges
            density_sum[k] += mask.mean()
            cost, success = restricted_exact_solve(C, a, b, mask)
            if not success:
                n_infeasible[k] += 1
                continue
            if abs(cost - true_cost) / max(true_cost, 1e-12) <= CORRECTNESS_REL_TOL:
                n_correct[k] += 1

    results = {
        k: {
            "coverage": coverage_sum[k] / n_instances,
            "correctness": n_correct[k] / n_instances,
            "infeasible_rate": n_infeasible[k] / n_instances,
            "density": density_sum[k] / n_instances,
        }
        for k in k_grid
    }
    return results, np.array(k_req_list)


def recompute_C(X_all, Y_all):
    X2 = (X_all ** 2).sum(-1)
    Y2 = (Y_all ** 2).sum(-1)
    XY = np.einsum("bid,bjd->bij", X_all, Y_all)
    return X2[:, :, None] + Y2[:, None, :] - 2 * XY


# ==============================================================================
# Timing: full OT solve vs. solve on the screened graph
# ==============================================================================

def time_matching(C, mask=None):
    """scipy sparse min-weight full bipartite matching. mask=None -> full
    (dense) graph. Returns (elapsed_seconds, cost, success). +1 shift on all
    costs so no stored edge weight is exactly 0 (which sparse matrices treat
    as "no edge")."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching

    shifted = C + 1.0
    if mask is not None:
        shifted = np.where(mask, shifted, 0.0)
    biadj = sp.csr_matrix(shifted)
    t0 = time.time()
    try:
        row_ind, col_ind = min_weight_full_bipartite_matching(biadj)
        elapsed = time.time() - t0
        cost = float(C[row_ind, col_ind].sum())  # unshifted true cost of the found matching
        return elapsed, cost, True
    except ValueError:
        return time.time() - t0, float("inf"), False


def timing_comparison(score_all, C_all, pi_star_all, X_all, Y_all, k_grid, n_instances):
    n_instances = min(n_instances, C_all.shape[0])
    full_times, pot_times = [], []
    screened_times = {k: [] for k in k_grid}
    screened_correct = {k: 0 for k in k_grid}
    ctransform_times = []

    a = b = np.ones(C_all.shape[1]) / C_all.shape[1]
    for idx in range(n_instances):
        C, pi_star, score = C_all[idx], pi_star_all[idx], score_all[idx]
        true_cost = float(np.sum(pi_star * C))

        t_full, cost_full, ok = time_matching(C, mask=None)
        full_times.append(t_full)

        t0 = time.time()
        res = ot.solve_sample(X_all[idx], Y_all[idx], a, b, metric="sqeuclidean")
        pot_times.append(time.time() - t0)

        t0 = time.time()
        # r_hat/v_hat already computed upstream; this just re-times the
        # (cheap) screening-graph construction step for reference.
        _ = build_sparse_graph(score, method="topk_bidirectional", k=k_grid[len(k_grid) // 2])
        ctransform_times.append(time.time() - t0)

        for k in k_grid:
            mask = build_sparse_graph(score, method="topk_bidirectional", k=k)
            t_s, cost_s, ok_s = time_matching(C, mask=mask)
            screened_times[k].append(t_s)
            if ok_s and abs(cost_s - true_cost) / max(true_cost, 1e-12) <= CORRECTNESS_REL_TOL:
                screened_correct[k] += 1

    summary = {
        "n_instances": n_instances,
        "full_time_mean": float(np.mean(full_times)), "full_time_std": float(np.std(full_times)),
        "pot_emd_time_mean": float(np.mean(pot_times)), "pot_emd_time_std": float(np.std(pot_times)),
        "screening_overhead_time_mean": float(np.mean(ctransform_times)),
        "per_k": {
            k: {
                "screened_time_mean": float(np.mean(screened_times[k])),
                "screened_time_std": float(np.std(screened_times[k])),
                "speedup_ratio": float(np.mean(full_times)) / max(float(np.mean(screened_times[k])), 1e-12),
                "correctness_rate": screened_correct[k] / n_instances,
            }
            for k in k_grid
        },
    }
    return summary


# ==============================================================================
# Orchestration
# ==============================================================================

def run_one(separation_label, run_label, device, num_epochs=NUM_EPOCHS, timing_n=TIMING_N_INSTANCES):
    out_dir = os.path.join(RESULTS_DIR, separation_label, run_label)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    train_ds, test_ds = load_datasets(separation_label)
    model, log_T, pairwise_head, train_time = train_one_run(
        separation_label, run_label, train_ds, test_ds, device, out_dir, num_epochs=num_epochs
    )

    u_hat_all, r_hat_all, s_all = predict_scores(run_label, model, log_T, pairwise_head, test_ds, device)
    u_star_all = test_ds.u_star.numpy()
    rmse = float(np.sqrt(np.mean((u_hat_all - u_star_all) ** 2)))
    centered_hat = u_hat_all - u_hat_all.mean(axis=1, keepdims=True)
    centered_star = u_star_all - u_star_all.mean(axis=1, keepdims=True)
    r2 = float(1.0 - np.mean((centered_hat - centered_star) ** 2) / np.var(centered_star))

    C_all = test_ds.C.numpy()
    pi_star_all = test_ds.pi_star
    primary_score = s_all if s_all is not None else r_hat_all

    sweep_results, k_req = screening_sweep(primary_score, C_all, pi_star_all, K_GRID)
    with open(os.path.join(out_dir, "sweep.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "coverage", "correctness", "infeasible_rate", "density"])
        for k in K_GRID:
            r = sweep_results[k]
            writer.writerow([k, r["coverage"], r["correctness"], r["infeasible_rate"], r["density"]])
    np.save(os.path.join(out_dir, "k_req.npy"), k_req)

    secondary = None
    if run_label == "B":
        sweep_r, k_req_r = screening_sweep(r_hat_all, C_all, pi_star_all, K_GRID)
        with open(os.path.join(out_dir, "sweep_on_r_hat.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["k", "coverage", "correctness", "infeasible_rate", "density"])
            for k in K_GRID:
                r = sweep_r[k]
                writer.writerow([k, r["coverage"], r["correctness"], r["infeasible_rate"], r["density"]])
        np.save(os.path.join(out_dir, "k_req_on_r_hat.npy"), k_req_r)
        mean_abs_g = float(np.mean(np.abs(s_all - r_hat_all)))
        mean_abs_r = float(np.mean(np.abs(r_hat_all)))
        secondary = {"sweep_on_r_hat": sweep_r, "k_req_on_r_hat_stats": _stats(k_req_r),
                      "mean_abs_g": mean_abs_g, "mean_abs_r": mean_abs_r,
                      "mean_abs_g_over_r": mean_abs_g / mean_abs_r}

    X_all, Y_all = test_ds.X.numpy(), test_ds.Y.numpy()
    timing = timing_comparison(primary_score, C_all, pi_star_all, X_all, Y_all, TIMING_K_GRID, timing_n)

    final = {
        "separation": separation_label, "run": run_label,
        "train_time_seconds": train_time, "total_time_seconds": time.time() - t_start,
        "rmse": rmse, "centered_r2": r2,
        "k_req_stats": _stats(k_req),
        "sweep_at_k": {k: sweep_results[k] for k in (10, 20, 30, 50)} if all(k in sweep_results for k in (10, 20, 30, 50)) else sweep_results,
        "timing": timing,
    }
    if secondary is not None:
        final["secondary_on_r_hat"] = secondary
    with open(os.path.join(out_dir, "final_metrics.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(f"[{separation_label}/{run_label}] DONE total={final['total_time_seconds']:.1f}s "
          f"rmse={rmse:.4f} r2={r2:.4f} k_req_mean={final['k_req_stats']['mean']:.1f}", flush=True)
    return final


def _stats(arr):
    return {"mean": float(np.mean(arr)), "median": float(np.median(arr)),
            "max": float(np.max(arr)), "min": float(np.min(arr))}


def summarize(separations=tuple(SEPARATIONS)):
    """Reads every completed run's final_metrics.json / sweep.csv / k_req.npy
    and produces the cross-run summary table + per-separation overlay plots."""
    rows = []
    for sep in separations:
        sweep_by_run, k_req_by_run, timing_by_run = {}, {}, {}
        for run_label in RUN_LABELS:
            out_dir = os.path.join(RESULTS_DIR, sep, run_label)
            fm_path = os.path.join(out_dir, "final_metrics.json")
            if not os.path.exists(fm_path):
                continue
            with open(fm_path) as f:
                fm = json.load(f)
            rows.append(fm)

            sweep = {}
            with open(os.path.join(out_dir, "sweep.csv")) as f:
                for r in csv.DictReader(f):
                    sweep[int(r["k"])] = {k2: float(v) for k2, v in r.items() if k2 != "k"}
            sweep_by_run[run_label] = sweep
            k_req_by_run[run_label] = np.load(os.path.join(out_dir, "k_req.npy"))
            timing_by_run[run_label] = fm["timing"]

        if not sweep_by_run:
            continue
        _plot_overlay(sep, sweep_by_run, k_req_by_run, timing_by_run)

    summary_path = os.path.join(RESULTS_DIR, "summary.csv")
    if rows:
        fieldnames = ["separation", "run", "rmse", "centered_r2",
                      "k_req_mean", "k_req_median", "k_req_max",
                      "train_time_seconds", "total_time_seconds"]
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for fm in rows:
                writer.writerow({
                    "separation": fm["separation"], "run": fm["run"],
                    "rmse": fm["rmse"], "centered_r2": fm["centered_r2"],
                    "k_req_mean": fm["k_req_stats"]["mean"],
                    "k_req_median": fm["k_req_stats"]["median"],
                    "k_req_max": fm["k_req_stats"]["max"],
                    "train_time_seconds": fm["train_time_seconds"],
                    "total_time_seconds": fm["total_time_seconds"],
                })
        print(f"saved {summary_path}")
        print("\n=== summary ===")
        for fm in rows:
            print(f"{fm['separation']:>10} {fm['run']:>10}  RMSE={fm['rmse']:.4f}  "
                  f"R2={fm['centered_r2']:.4f}  k_req(mean/med/max)="
                  f"{fm['k_req_stats']['mean']:.1f}/{fm['k_req_stats']['median']:.1f}/{fm['k_req_stats']['max']:.1f}  "
                  f"train_time={fm['train_time_seconds']:.0f}s")


def _plot_overlay(sep, sweep_by_run, k_req_by_run, timing_by_run):
    out_dir = os.path.join(RESULTS_DIR, sep)

    plt.figure()
    for run_label, sweep in sweep_by_run.items():
        ks = sorted(sweep)
        plt.plot(ks, [sweep[k]["correctness"] for k in ks], "o-", label=run_label)
    plt.xscale("log")
    plt.xlabel("k"); plt.ylabel("correctness rate"); plt.ylim(-0.05, 1.05)
    plt.title(f"Correctness vs k ({sep}, bidirectional topk)")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, "correctness_vs_k_overlay.png")); plt.close()

    plt.figure()
    for run_label, k_req in k_req_by_run.items():
        plt.hist(k_req, bins=30, alpha=0.5, label=run_label)
    plt.xlabel("k_req"); plt.ylabel("count")
    plt.title(f"k_req distribution ({sep})")
    plt.legend()
    plt.savefig(os.path.join(out_dir, "k_req_histogram_overlay.png")); plt.close()

    plt.figure()
    any_timing = next(iter(timing_by_run.values()))
    full_mean = any_timing["full_time_mean"]
    for run_label, timing in timing_by_run.items():
        # json round-trip turns int dict keys into strings
        ks = sorted(int(k) for k in timing["per_k"])
        plt.plot(ks, [timing["per_k"][str(k)]["screened_time_mean"] for k in ks], "o-", label=run_label)
    plt.axhline(full_mean, color="black", linestyle="--", label="full graph")
    plt.xscale("log")
    plt.xlabel("k"); plt.ylabel("mean matching solve time (s)")
    plt.title(f"Screened vs full solve time ({sep})")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, "solve_time_vs_k_overlay.png")); plt.close()


def retime_saved_model(separation_label, run_label, device, timing_n=TIMING_N_INSTANCES):
    """Re-run ONLY the timing benchmark (full solve vs. screened solve, plus
    the c-transform/screening overhead) for an already-trained, already-saved
    model, from its checkpoint -- no retraining. Meant to be called with
    nothing else running, for clean (not under-load) timing numbers.

    The model's normalization buffers are already baked into the checkpoint
    (set_normalization was called once at training time and saved in
    state_dict), so this doesn't need the training set or compute_norm_stats
    at all -- only the test set, to predict scores and time against.

    Overwrites final_metrics.json's "timing" with the new clean numbers,
    preserving whatever was there before under "timing_under_load" (only on
    the first call -- a second re-time won't clobber the original under-load
    numbers with a previous clean run's numbers).
    """
    out_dir = os.path.join(RESULTS_DIR, separation_label, run_label)
    fm_path = os.path.join(out_dir, "final_metrics.json")
    with open(fm_path) as f:
        final = json.load(f)
    if "timing_under_load" not in final:
        final["timing_under_load"] = final["timing"]

    test_ds = load_test_dataset(separation_label)
    input_dim = test_ds.X.shape[-1]
    model, log_T, pairwise_head, _ = build_model_and_extras(run_label, input_dim, device)
    ckpt = torch.load(os.path.join(out_dir, "checkpoint.pth"), map_location=device)
    model.load_state_dict(ckpt["model"])
    if log_T is not None and "log_T" in ckpt:
        with torch.no_grad():
            log_T.copy_(ckpt["log_T"].to(device))
    if pairwise_head is not None and "pairwise_head" in ckpt:
        pairwise_head.load_state_dict(ckpt["pairwise_head"])

    u_hat_all, r_hat_all, s_all = predict_scores(run_label, model, log_T, pairwise_head, test_ds, device)
    primary_score = s_all if s_all is not None else r_hat_all
    C_all = test_ds.C.numpy()
    pi_star_all = test_ds.pi_star
    X_all, Y_all = test_ds.X.numpy(), test_ds.Y.numpy()

    timing = timing_comparison(primary_score, C_all, pi_star_all, X_all, Y_all, TIMING_K_GRID, timing_n)
    final["timing"] = timing
    with open(fm_path, "w") as f:
        json.dump(final, f, indent=2)
    print(
        f"[{separation_label}/{run_label}] re-timed (clean): full={timing['full_time_mean']:.6f}s  "
        f"(was, under load: {final['timing_under_load']['full_time_mean']:.6f}s)",
        flush=True,
    )
    return timing


def diagnose_a1(separation_label, device):
    """Offline diagnostics for the A1 run (no training) -- see conversation
    for the specific checks. Uses only saved checkpoints + the test set."""
    from screen import compute_reduced_costs, compute_v_hat

    test_ds = load_test_dataset(separation_label)
    n_test, n_points, _ = test_ds.C.shape
    C_all = test_ds.C.numpy()
    u_star_all = test_ds.u_star.numpy()
    sigma_all = test_ds.sigma.numpy()
    sigma_inv_all = test_ds.sigma_inv.numpy()

    model_b, _, _ = load_run_checkpoint(separation_label, "baseline", device)
    model_a1, log_T_a1, _ = load_run_checkpoint(separation_label, "A1", device)

    u_hat_b, r_hat_b, _ = predict_scores("baseline", model_b, None, None, test_ds, device)
    u_hat_a1, r_hat_a1, _ = predict_scores("A1", model_a1, log_T_a1, None, test_ds, device)

    r_hat_true = np.empty_like(C_all)
    for idx in range(n_test):
        v = compute_v_hat(u_star_all[idx], C_all[idx])
        r_hat_true[idx] = compute_reduced_costs(u_star_all[idx], v, C_all[idx])

    report = {}

    def row_gap_stats(r_hat_all):
        gaps = []
        for idx in range(n_test):
            r = r_hat_all[idx]
            sig = sigma_all[idx]
            for i in range(n_points):
                true_j = sig[i]
                row = r[i].copy()
                r_true = row[true_j]
                row[true_j] = np.inf
                gaps.append(row.min() - r_true)
        gaps = np.array(gaps)
        return {"p10": float(np.percentile(gaps, 10)), "p50": float(np.percentile(gaps, 50)),
                "p90": float(np.percentile(gaps, 90))}

    # --- 1: T, LR, steps, gap percentiles ---
    T_final = float(torch.exp(torch.as_tensor(log_T_a1)).item())
    n_train = NormalizedPairDataset(SEPARATIONS[separation_label]["train_path"]).X.shape[0]
    steps_per_epoch = n_train // BATCH_SIZE
    gap_true = row_gap_stats(r_hat_true)
    gap_baseline = row_gap_stats(r_hat_b)
    report["1_T_and_gaps"] = {
        "T_final_A1": T_final,
        "learning_rate": LEARNING_RATE,
        "train_instances": int(n_train),
        "steps_per_epoch": int(steps_per_epoch),
        "total_optimizer_steps": int(steps_per_epoch * NUM_EPOCHS),
        "gap_stats_using_true_u_star": gap_true,
        "gap_stats_using_baseline_u_hat": gap_baseline,
    }

    # --- 2: CE at u_hat = u_star with various T ---
    r_true_t = torch.from_numpy(r_hat_true).float()
    sigma_t = torch.from_numpy(sigma_all).long()
    sigma_inv_t = torch.from_numpy(sigma_inv_all).long()
    ce_at_T = {}
    for label, T in [("A1_learned_T", T_final), ("T=0.1", 0.1), ("T=0.01", 0.01), ("T=0.001", 0.001)]:
        ce_at_T[label] = cross_entropy_rows_cols(r_true_t, sigma_t, sigma_inv_t, T).item()
    report["2_ce_at_u_star_various_T"] = ce_at_T

    # --- 3: k_req with u_hat = 0 (pure cost-based screening) ---
    k_req_zero = []
    for idx in range(n_test):
        zero_u = np.zeros(n_points)
        v0 = compute_v_hat(zero_u, C_all[idx])
        r0 = compute_reduced_costs(zero_u, v0, C_all[idx])
        true_support = test_ds.pi_star[idx] > 1e-8
        k_req_zero.append(compute_k_req(r0, true_support))
    report["3_k_req_with_u_hat_zero"] = _stats(np.array(k_req_zero))

    # --- 4: std comparison ---
    report["4_std_comparison"] = {
        "std_u_hat_A1": float(u_hat_a1.std()),
        "std_u_star": float(u_star_all.std()),
    }

    # --- 5: argmin sanity check (row logits -r/T label sigma(i); col labels sigma_inv(j)) ---
    def argmin_match_fraction(r_hat_all):
        row_correct = col_correct = 0
        for idx in range(n_test):
            r = r_hat_all[idx]
            row_correct += int((r.argmin(axis=1) == sigma_all[idx]).sum())
            col_correct += int((r.argmin(axis=0) == sigma_inv_all[idx]).sum())
        total = n_test * n_points
        return {"row_fraction": row_correct / total, "col_fraction": col_correct / total}

    report["5_argmin_sanity"] = {
        "using_true_u_star": argmin_match_fraction(r_hat_true),
        "using_baseline": argmin_match_fraction(r_hat_b),
        "using_A1": argmin_match_fraction(r_hat_a1),
    }

    out_path = os.path.join(RESULTS_DIR, separation_label, "A1_diagnostics.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"saved {out_path}", flush=True)
    return report


def diagnose_a1_followup(separation_label, device, compare_run="A1_fixedT", compare_fixed_T=0.0105,
                          rank_threshold=5, tie_eps=1e-9):
    """Checks 1-4 from the follow-up request: baseline vs. `compare_run` on
    saved checkpoints, no training. Uses screen.py's bidirectional_ranks
    (row_rank, col_rank, min-of-the-two) throughout."""
    from screen import bidirectional_ranks, compute_reduced_costs, compute_v_hat

    test_ds = load_test_dataset(separation_label)
    n_test, n_points, _ = test_ds.C.shape
    C_all = test_ds.C.numpy()
    u_star_all = test_ds.u_star.numpy()
    sigma_all = test_ds.sigma.numpy()
    pi_star_all = test_ds.pi_star

    model_b, _, _ = load_run_checkpoint(separation_label, "baseline", device)
    model_c, log_T_c, _ = load_run_checkpoint(separation_label, compare_run, device, fixed_T=compare_fixed_T, dispatch_label="A1")
    u_hat_b, r_hat_b, _ = predict_scores("baseline", model_b, None, None, test_ds, device)
    u_hat_c, r_hat_c, _ = predict_scores("A1", model_c, log_T_c, None, test_ds, device)

    r_hat_true = np.empty_like(C_all)
    for idx in range(n_test):
        v = compute_v_hat(u_star_all[idx], C_all[idx])
        r_hat_true[idx] = compute_reduced_costs(u_star_all[idx], v, C_all[idx])

    report = {"compare_run": compare_run, "compare_fixed_T": compare_fixed_T}

    # --- 1: per-instance median/max bidirectional rank of support edges ---
    def per_instance_rank_stats(r_hat_all):
        medians, maxes = [], []
        for idx in range(n_test):
            _, _, needed = bidirectional_ranks(r_hat_all[idx])
            ranks = needed[pi_star_all[idx] > 1e-8]
            medians.append(np.median(ranks))
            maxes.append(ranks.max())
        return np.array(medians), np.array(maxes)

    med_b, max_b = per_instance_rank_stats(r_hat_b)
    med_c, max_c = per_instance_rank_stats(r_hat_c)
    report["1_bidirectional_rank"] = {
        "baseline": {"median_rank": _stats(med_b), "max_rank": _stats(max_b)},
        compare_run: {"median_rank": _stats(med_c), "max_rank": _stats(max_c)},
    }
    for label, (med, mx) in (("baseline", (med_b, max_b)), (compare_run, (med_c, max_c))):
        plt.figure()
        plt.hist(med, bins=30, alpha=0.6, label="per-instance median rank")
        plt.hist(mx, bins=30, alpha=0.6, label="per-instance max rank (=k_req)")
        plt.xlabel("bidirectional rank"); plt.ylabel("count")
        plt.title(f"Support-edge rank distribution: {label}")
        plt.legend()
        plt.savefig(os.path.join(RESULTS_DIR, separation_label, f"rank_histogram_{label}.png"))
        plt.close()

    # --- 2: per-instance mean/max |r_hat - r_true| ---
    def per_instance_abs_err(r_hat_all):
        means, maxes = [], []
        for idx in range(n_test):
            diff = np.abs(r_hat_all[idx] - r_hat_true[idx])
            means.append(diff.mean())
            maxes.append(diff.max())
        return np.array(means), np.array(maxes)

    mean_b, maxerr_b = per_instance_abs_err(r_hat_b)
    mean_c, maxerr_c = per_instance_abs_err(r_hat_c)
    report["2_abs_error_vs_r_true"] = {
        "baseline": {"mean_abs_err": _stats(mean_b), "max_abs_err": _stats(maxerr_b)},
        compare_run: {"mean_abs_err": _stats(mean_c), "max_abs_err": _stats(maxerr_c)},
    }

    # --- 3: for support edges ranked worse than `rank_threshold`, fraction of
    # edges ranked above them (in whichever dimension -- row or column --
    # achieved the bidirectional rank) that are themselves tied (r_true <= tie_eps) ---
    def tied_fraction_above(r_hat_all):
        fracs = []
        for idx in range(n_test):
            row_rank, col_rank, needed = bidirectional_ranks(r_hat_all[idx])
            r_true = r_hat_true[idx]
            for i in range(n_points):
                j = sigma_all[idx][i]
                R = needed[i, j]
                if R <= rank_threshold:
                    continue
                if row_rank[i, j] <= col_rank[i, j]:
                    above = row_rank[i, :] < row_rank[i, j]
                    cand = r_true[i, :][above]
                else:
                    above = col_rank[:, j] < col_rank[i, j]
                    cand = r_true[:, j][above]
                if cand.size:
                    fracs.append(float((cand <= tie_eps).mean()))
        return np.array(fracs)

    frac_b = tied_fraction_above(r_hat_b)
    frac_c = tied_fraction_above(r_hat_c)
    report["3_tied_fraction_above_rank5"] = {
        "baseline": {"n_edges_checked": int(frac_b.size), **_stats(frac_b)} if frac_b.size else "no edges ranked worse than threshold",
        compare_run: {"n_edges_checked": int(frac_c.size), **_stats(frac_c)} if frac_c.size else "no edges ranked worse than threshold",
    }

    # --- 4: k_req with u_hat = u_star (the ceiling given ground-truth ties) ---
    k_req_true = np.array([
        compute_k_req(r_hat_true[idx], pi_star_all[idx] > 1e-8) for idx in range(n_test)
    ])
    report["4_k_req_with_u_hat_true"] = _stats(k_req_true)

    out_path = os.path.join(RESULTS_DIR, separation_label, f"A1_followup_vs_{compare_run}.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"saved {out_path}", flush=True)
    return report


def evaluate_full(run_label, model, log_T, pairwise_head, dataset, device, k_grid=K_GRID,
                   out_dir=None, prefix=""):
    """RMSE, centered R^2, and the bidirectional screening sweep + k_req, on
    any dataset (test OR validation -- both expose the same attributes via
    NormalizedPairDataset/SlicedDataset). Factored out of run_one/run_variant
    so tonight's runs can call it twice (val, then test) without duplicating
    logic. If out_dir is given, saves `{prefix}sweep.csv` and
    `{prefix}k_req.npy` there."""
    u_hat_all, r_hat_all, s_all = predict_scores(run_label, model, log_T, pairwise_head, dataset, device)
    u_star_all = dataset.u_star.numpy()
    rmse = float(np.sqrt(np.mean((u_hat_all - u_star_all) ** 2)))
    centered_hat = u_hat_all - u_hat_all.mean(axis=1, keepdims=True)
    centered_star = u_star_all - u_star_all.mean(axis=1, keepdims=True)
    r2 = float(1.0 - np.mean((centered_hat - centered_star) ** 2) / np.var(centered_star))

    primary_score = s_all if s_all is not None else r_hat_all
    C_all = dataset.C.numpy()
    pi_star_all = dataset.pi_star
    sweep_results, k_req = screening_sweep(primary_score, C_all, pi_star_all, k_grid)

    if out_dir is not None:
        with open(os.path.join(out_dir, f"{prefix}sweep.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["k", "coverage", "correctness", "infeasible_rate", "density"])
            for k in k_grid:
                r = sweep_results[k]
                writer.writerow([k, r["coverage"], r["correctness"], r["infeasible_rate"], r["density"]])
        np.save(os.path.join(out_dir, f"{prefix}k_req.npy"), k_req)

    return {
        "rmse": rmse, "centered_r2": r2, "k_req_stats": _stats(k_req),
        "sweep_at_k": {k: sweep_results[k] for k in k_grid},
    }


def run_tonight_variant(separation_label, run_label, device, seed, fixed_T=None, num_epochs=30,
                         eligible_for_selection=True):
    """A run for tonight's overnight study: trains on the FIXED 80% train
    split (never the full training set), evaluates on both the held-out 20%
    validation split (for T/model selection) and the test set (for
    reporting). run_label dispatches the loss (pass "baseline" or "A1";
    fixed_T=None + run_label="baseline" for the baseline, fixed_T=<value> +
    run_label="A1" for a fixed-T A1 run). Saved under
    results_loss_study/<sep>/<variant_label>/, variant_label built from
    run_label/T/seed so nothing collides with earlier (full-train-set) runs.
    """
    if run_label == "baseline":
        variant_label = f"baseline_seed{seed}"
    else:
        variant_label = f"A1_T{fixed_T}_seed{seed}"
    out_dir = os.path.join(RESULTS_DIR, separation_label, variant_label)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    train_ds, val_ds, test_ds = load_train_val_test(separation_label)
    model, log_T, pairwise_head, train_time = train_one_run(
        separation_label, run_label, train_ds, test_ds, device, out_dir, num_epochs=num_epochs,
        fixed_T=fixed_T, log_label=variant_label, seed=seed,
    )

    val_metrics = evaluate_full(run_label, model, log_T, pairwise_head, val_ds, device,
                                 out_dir=out_dir, prefix="val_")
    test_metrics = evaluate_full(run_label, model, log_T, pairwise_head, test_ds, device,
                                  out_dir=out_dir, prefix="test_")

    final = {
        "separation": separation_label, "run": variant_label, "run_label": run_label,
        "seed": seed, "fixed_T": fixed_T, "num_epochs": num_epochs,
        "eligible_for_selection": eligible_for_selection,
        "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds),
        "train_time_seconds": train_time, "total_time_seconds": time.time() - t_start,
        "val": val_metrics, "test": test_metrics,
        "final_T": float(torch.exp(torch.as_tensor(log_T)).item()) if log_T is not None else None,
    }
    with open(os.path.join(out_dir, "final_metrics.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(
        f"[{separation_label}/{variant_label}] DONE total={final['total_time_seconds']:.1f}s  "
        f"val_k_req={val_metrics['k_req_stats']['mean']:.1f}  test_k_req={test_metrics['k_req_stats']['mean']:.1f}  "
        f"test_rmse={test_metrics['rmse']:.4f} test_r2={test_metrics['centered_r2']:.4f}",
        flush=True,
    )
    return final


def compare_rank_and_error(separation_label, device, compare_specs):
    """Overnight Priority 1: checks 1 & 2 (median/max bidirectional rank of
    support edges; mean/max |r_hat - r_true|) across baseline + however many
    compare runs are given, on saved checkpoints, no training. compare_specs:
    list of (checkpoint_dir_name, fixed_T) tuples, e.g.
    [("A1_fixedT", 0.0105), ("A1_fixedT_T03", 0.03)]."""
    from screen import bidirectional_ranks, compute_reduced_costs, compute_v_hat

    test_ds = load_test_dataset(separation_label)
    n_test = test_ds.C.shape[0]
    C_all = test_ds.C.numpy()
    u_star_all = test_ds.u_star.numpy()
    pi_star_all = test_ds.pi_star

    r_hat_true = np.empty_like(C_all)
    for idx in range(n_test):
        v = compute_v_hat(u_star_all[idx], C_all[idx])
        r_hat_true[idx] = compute_reduced_costs(u_star_all[idx], v, C_all[idx])

    def rank_and_error_stats(r_hat_all):
        med_ranks, max_ranks, mean_errs, max_errs = [], [], [], []
        for idx in range(n_test):
            _, _, needed = bidirectional_ranks(r_hat_all[idx])
            ranks = needed[pi_star_all[idx] > 1e-8]
            med_ranks.append(np.median(ranks)); max_ranks.append(ranks.max())
            diff = np.abs(r_hat_all[idx] - r_hat_true[idx])
            mean_errs.append(diff.mean()); max_errs.append(diff.max())
        return {
            "median_rank": _stats(np.array(med_ranks)), "max_rank": _stats(np.array(max_ranks)),
            "mean_abs_err": _stats(np.array(mean_errs)), "max_abs_err": _stats(np.array(max_errs)),
        }

    report = {}
    model_b, _, _ = load_run_checkpoint(separation_label, "baseline", device)
    _, r_hat_b, _ = predict_scores("baseline", model_b, None, None, test_ds, device)
    report["baseline"] = rank_and_error_stats(r_hat_b)

    for run_dir, fixed_T in compare_specs:
        model_c, log_T_c, _ = load_run_checkpoint(separation_label, run_dir, device, fixed_T=fixed_T, dispatch_label="A1")
        _, r_hat_c, _ = predict_scores("A1", model_c, log_T_c, None, test_ds, device)
        report[run_dir] = rank_and_error_stats(r_hat_c)

    out_path = os.path.join(RESULTS_DIR, separation_label, "priority1_rank_and_error_comparison.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"saved {out_path}", flush=True)
    return report


def mechanism_check(separation_label, device, run_specs):
    """Overnight Priority 3: for every given fixed-T A1 run, on ITS OWN
    training instances (at that run's own T): the effective number of
    competitors per row/column (exp(entropy(softmax(-r_hat/T)))), and the
    per-instance worst-case support-edge rank (= k_req). Plots both against
    T on one figure.

    run_specs: list of dicts, each {"name", "T", "train_set": "full" (the
    0.003/0.0105/0.03-original runs, trained on the full 2400) or "split"
    (tonight's runs, trained on the fixed 80% split)}.
    """
    report = {}
    xs_T, ys_rank, ys_eff_row, labels = [], [], [], []

    for spec in run_specs:
        name, T, which_train = spec["name"], spec["T"], spec["train_set"]
        if which_train == "full":
            train_ds, _ = load_datasets(separation_label)
        else:
            train_ds, _, _ = load_train_val_test(separation_label)

        model, log_T, _ = load_run_checkpoint(separation_label, name, device, fixed_T=T, dispatch_label="A1")
        _, r_hat_all, _ = predict_scores("A1", model, log_T, None, train_ds, device)
        pi_star_all = train_ds.pi_star
        n_train = r_hat_all.shape[0]

        k_reqs = np.array([compute_k_req(r_hat_all[idx], pi_star_all[idx] > 1e-8) for idx in range(n_train)])

        def softmax_entropy_perplexity(logits_axis_last):
            m = logits_axis_last.max(axis=-1, keepdims=True)
            ex = np.exp(logits_axis_last - m)
            p = ex / ex.sum(axis=-1, keepdims=True)
            ent = -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=-1)
            return np.exp(ent)  # perplexity = effective number of competitors

        row_logits = -r_hat_all / T  # (N, n, n): softmax over columns (last axis) per row
        row_perplexity = softmax_entropy_perplexity(row_logits)
        col_logits = -np.transpose(r_hat_all, (0, 2, 1)) / T  # softmax over rows per column
        col_perplexity = softmax_entropy_perplexity(col_logits)

        entry = {
            "T": T, "train_set": which_train, "n_instances": int(n_train),
            "worst_case_rank_k_req": _stats(k_reqs),
            "effective_competitors_row": {"mean": float(row_perplexity.mean()), "median": float(np.median(row_perplexity))},
            "effective_competitors_col": {"mean": float(col_perplexity.mean()), "median": float(np.median(col_perplexity))},
        }
        report[name] = entry
        xs_T.append(T); ys_rank.append(entry["worst_case_rank_k_req"]["mean"])
        ys_eff_row.append(entry["effective_competitors_row"]["mean"]); labels.append(name)
        print(f"[mechanism_check] {name} (T={T}, {which_train}): "
              f"k_req_mean={entry['worst_case_rank_k_req']['mean']:.1f}  "
              f"eff_competitors_row_mean={entry['effective_competitors_row']['mean']:.2f}", flush=True)

    order = np.argsort(xs_T)
    xs_sorted = np.array(xs_T)[order]
    fig, ax1 = plt.subplots()
    ax1.plot(xs_sorted, np.array(ys_rank)[order], "o-", color="tab:blue", label="worst-case rank (k_req)")
    ax1.set_xscale("log")
    ax1.set_xlabel("T (fixed)")
    ax1.set_ylabel("mean worst-case support-edge rank (k_req)", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(xs_sorted, np.array(ys_eff_row)[order], "s--", color="tab:red", label="effective competitors (row)")
    ax2.set_ylabel("mean effective competitors per row (exp(entropy))", color="tab:red")
    fig.suptitle(f"Worst-case rank & effective competitors vs. T ({separation_label})")
    fig.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, separation_label, "mechanism_check_vs_T.png")
    fig.savefig(plot_path)
    plt.close(fig)

    out_path = os.path.join(RESULTS_DIR, separation_label, "priority3_mechanism_check.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"saved {out_path} and {plot_path}", flush=True)
    return report


def run_variant(separation_label, variant_label, device, num_epochs=25,
                 init_checkpoint=None, fixed_T=None, train_subset=None, skip_eval=False):
    """Trains a one-off A1-loss variant (fine-tune from baseline, fixed-T
    from-scratch, or an overfit check on a tiny subset) and saves it under
    results_loss_study/<sep>/<variant_label>/ -- separate from the canonical
    "A1" run so nothing there is overwritten."""
    out_dir = os.path.join(RESULTS_DIR, separation_label, variant_label)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    train_ds, test_ds = load_datasets(separation_label)
    model, log_T, pairwise_head, train_time = train_one_run(
        separation_label, "A1", train_ds, test_ds, device, out_dir, num_epochs=num_epochs,
        init_checkpoint=init_checkpoint, fixed_T=fixed_T, train_subset=train_subset,
        log_label=variant_label,
    )

    if skip_eval:
        print(f"[{separation_label}/{variant_label}] DONE (training only, skip_eval) total="
              f"{time.time() - t_start:.1f}s", flush=True)
        return

    u_hat_all, r_hat_all, s_all = predict_scores("A1", model, log_T, pairwise_head, test_ds, device)
    u_star_all = test_ds.u_star.numpy()
    rmse = float(np.sqrt(np.mean((u_hat_all - u_star_all) ** 2)))
    centered_hat = u_hat_all - u_hat_all.mean(axis=1, keepdims=True)
    centered_star = u_star_all - u_star_all.mean(axis=1, keepdims=True)
    r2 = float(1.0 - np.mean((centered_hat - centered_star) ** 2) / np.var(centered_star))

    C_all = test_ds.C.numpy()
    pi_star_all = test_ds.pi_star
    sweep_results, k_req = screening_sweep(r_hat_all, C_all, pi_star_all, K_GRID)
    with open(os.path.join(out_dir, "sweep.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "coverage", "correctness", "infeasible_rate", "density"])
        for k in K_GRID:
            r = sweep_results[k]
            writer.writerow([k, r["coverage"], r["correctness"], r["infeasible_rate"], r["density"]])
    np.save(os.path.join(out_dir, "k_req.npy"), k_req)

    final = {
        "separation": separation_label, "run": variant_label,
        "train_time_seconds": train_time, "total_time_seconds": time.time() - t_start,
        "rmse": rmse, "centered_r2": r2, "k_req_stats": _stats(k_req),
        "final_T": float(torch.exp(torch.as_tensor(log_T)).item()) if log_T is not None else None,
    }
    with open(os.path.join(out_dir, "final_metrics.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(f"[{separation_label}/{variant_label}] DONE total={final['total_time_seconds']:.1f}s "
          f"rmse={rmse:.4f} r2={r2:.4f} k_req_mean={final['k_req_stats']['mean']:.1f} "
          f"T={final['final_T']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--only", type=str, default=None, help="e.g. sep_0.15,baseline")
    parser.add_argument("--summarize_only", action="store_true")
    parser.add_argument("--retime_all", type=str, default=None,
                         help="separation label; re-run ONLY the timing benchmark for all 4 "
                              "run labels' saved checkpoints, sequentially, for clean numbers")
    parser.add_argument("--diagnose_a1", type=str, default=None, help="separation label")
    parser.add_argument("--diagnose_a1_followup", type=str, default=None,
                         help="separation label; checks 1-4 vs. compare_run (--compare_run)")
    parser.add_argument("--compare_run", type=str, default="A1_fixedT")
    parser.add_argument("--compare_fixed_t", type=float, default=0.0105)
    parser.add_argument("--variant", type=str, default=None,
                         help="separation,variant_label -- trains a one-off A1-loss variant")
    parser.add_argument("--variant_epochs", type=int, default=25)
    parser.add_argument("--init_checkpoint", type=str, default=None)
    parser.add_argument("--fixed_t", type=float, default=None)
    parser.add_argument("--train_subset", type=int, default=None)
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--tonight_run", type=str, default=None,
                         help="separation,run_label -- trains on the fixed 80%% split, evals "
                              "on val+test (run_label 'baseline' or 'A1')")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--not_eligible", action="store_true",
                         help="mark this tonight_run as ineligible for T-selection")
    args = parser.parse_args()

    if args.retime_all:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for run_label in RUN_LABELS:
            retime_saved_model(args.retime_all, run_label, device)
        summarize(separations=(args.retime_all,))
        return

    if args.diagnose_a1:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        diagnose_a1(args.diagnose_a1, device)
        return

    if args.tonight_run:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sep, run_label = args.tonight_run.split(",")
        run_tonight_variant(
            sep, run_label, device, seed=args.seed, fixed_T=args.fixed_t,
            num_epochs=args.variant_epochs, eligible_for_selection=not args.not_eligible,
        )
        return

    if args.diagnose_a1_followup:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        diagnose_a1_followup(args.diagnose_a1_followup, device,
                              compare_run=args.compare_run, compare_fixed_T=args.compare_fixed_t)
        return

    if args.variant:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sep, variant_label = args.variant.split(",")
        run_variant(
            sep, variant_label, device, num_epochs=args.variant_epochs,
            init_checkpoint=args.init_checkpoint, fixed_T=args.fixed_t,
            train_subset=args.train_subset, skip_eval=args.skip_eval,
        )
        return

    os.makedirs(LOG_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.summarize_only:
        summarize()
        return

    num_epochs = 2 if args.smoke_test else NUM_EPOCHS
    timing_n = 5 if args.smoke_test else TIMING_N_INSTANCES

    if args.only:
        sep, run_label = args.only.split(",")
        run_one(sep, run_label, device, num_epochs=num_epochs, timing_n=timing_n)
        return

    order = RUN_ORDER if not args.smoke_test else [(s, r) for s in SEPARATIONS for r in RUN_LABELS]
    for sep, run_label in order:
        try:
            run_one(sep, run_label, device, num_epochs=num_epochs, timing_n=timing_n)
        except Exception as e:
            print(f"[{sep}/{run_label}] FAILED: {e}", flush=True)
            import traceback
            traceback.print_exc()

    summarize()


if __name__ == "__main__":
    main()
