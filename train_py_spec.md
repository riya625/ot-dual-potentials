# train.py — Implementation Spec

## Goal

Load the saved train/test data, train `DualPotentialTransformer` (from
`model.py`) to regress `û` against `u_star`, track train/test loss **and R²**
over epochs, save the trained model plus a loss-curve and an R²-curve plot.

## Config

Put these as named constants at the top of the file (not scattered through
the code) so they're easy to find and change in one place as the dataset
size grows:

```python
SEED = 0                # fix torch + numpy RNG so runs are reproducible
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
GRAD_CLIP_NORM = 1.0    # clip_grad_norm_ each step; None to disable
NUM_EPOCHS = 100        # sanity-check value for the current 300-instance
                         # dataset — increase once data is regenerated with
                         # more instances (more data usually tolerates /
                         # benefits from more epochs before overfitting)
TRAIN_PATH = "data/train.npz"
TEST_PATH = "data/test.npz"
CHECKPOINT_PATH = "checkpoints/model.pth"
LOSS_PLOT_PATH = "results/loss_curve.png"
R2_PLOT_PATH = "results/r2_curve.png"
METRICS_PATH = "results/metrics.csv"
```

None of these should be hardcoded inline in the training loop or dataset
loading code below — reference these constants instead, so bumping
`NUM_EPOCHS` or pointing at a regenerated dataset is a one-line change here,
not a search through the file.

## Data loading

```python
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class PointCloudDataset(Dataset):
    def __init__(self, npz_path):
        data = np.load(npz_path)
        self.X = torch.from_numpy(data["X"]).float()
        self.Y = torch.from_numpy(data["Y"]).float()
        self.u_star = torch.from_numpy(data["u_star"]).float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx], self.u_star[idx]
```

Instantiate one for `TRAIN_PATH` and one for `TEST_PATH` (the test file also
has `v_star`/`pi_star`, but `train.py` only needs `X`, `Y`, `u_star` — those
extra fields are for `evaluate.py`, ignore them here).

No padding/masking logic is needed anywhere in this file — every cloud has
exactly `n_points=100` points, so `X`, `Y`, `u_star` all stack cleanly into
regular tensors and batch normally through `DataLoader`.

## Setup

```python
torch.manual_seed(SEED); np.random.seed(SEED)   # first thing in main()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

input_dim = train_ds.X.shape[-1]                 # 2 or 5, from the data
model = DualPotentialTransformer(input_dim=input_dim).to(device)

# Normalization: compute per-axis coordinate mean/std (over the pooled
# source+target points) and the u_star std FROM THE TRAINING SET ONLY, and
# hand them to the model. The model then standardizes its inputs and
# de-standardizes its output internally, so training/eval code still works in
# raw u_star units and inference code just needs load_state_dict.
coord_mean, coord_std, u_std = compute_norm_stats(train_ds)
model.set_normalization(coord_mean, coord_std, u_std)

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = torch.nn.MSELoss()
```

**Stability**: at 5D the transformer training diverges on some seeds without
gradient clipping — the output collapses to a constant (R² → 0) partway
through. `train_one_epoch` calls
`torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)` between
`loss.backward()` and `optimizer.step()`. With the seed fixed and clipping on,
the run is reproducible and stable.

`compute_norm_stats(dataset)` pools `dataset.X` and `dataset.Y` to
`(-1, 2)`, returns `coords.mean(0)`, `coords.std(0)`, and
`dataset.u_star.std()`. Use the **train** dataset only — never fit
normalization stats on test data.

This step was added after the first sanity run: with raw coordinates
(range ≈ ±8) and the raw target scale (`std(u_star) ≈ 24`), the model sat
exactly on the predict-the-mean baseline (train/test MSE ≈ per-instance
variance ≈ 588 / 637) and never learned. Standardizing inputs and target
fixes the conditioning.

`DataLoader` settings: `batch_size=BATCH_SIZE`, `shuffle=True` for train,
`shuffle=False` for test.

**Epochs**: `NUM_EPOCHS` is set for the current 300-instance sanity dataset —
small, should train fast. Expect to revisit this value once you see the loss
curve (too few epochs and it won't have converged; watch for test loss
flattening or climbing back up as a sign not to increase it further). When
`data_generation_spec.md`'s instance count is scaled up (e.g. to 3000), come
back to this constant rather than assuming the same value still applies —
more data changes how many epochs are useful.

## Training loop

`train_one_epoch` just runs the optimization (no return). A single
`evaluate_metrics` function does a clean (`model.eval()`) pass over a split
and returns **both** MSE and R², so the two curves are always computed from
the same forward pass. It's called on the train loader and the test loader
each epoch.

```python
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    for X, Y, u_star in loader:
        X, Y, u_star = X.to(device), Y.to(device), u_star.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X, Y), u_star)
        loss.backward()
        optimizer.step()


def evaluate_metrics(model, loader, device):
    model.eval()  # disable dropout for stable, comparable numbers
    total_se = total_u = total_u2 = 0.0   # Σ(û-u*)², Σu*, Σu*²
    count = 0
    with torch.no_grad():
        for X, Y, u_star in loader:
            X, Y, u_star = X.to(device), Y.to(device), u_star.to(device)
            u_hat = model(X, Y)
            total_se += ((u_hat - u_star) ** 2).sum().item()
            total_u  += u_star.sum().item()
            total_u2 += (u_star ** 2).sum().item()
            count    += u_star.numel()
    mse = total_se / count
    ss_tot = total_u2 - total_u ** 2 / count       # = count * Var(u_star)
    r2 = 1.0 - total_se / ss_tot                     # = 1 - MSE / Var(u_star)
    return mse, r2
```

**R²** is exactly MSE normalized by the target variance: `R² = 1 -
MSE / Var(u_star)`, with the variance measured against the split's own
`u_star` mean (≈ 0 after gauge-fixing, but computed explicitly). `R²=0` means
"no better than predicting the mean", `R²=1` means "perfect". Sums are pooled
over every `(instance, point)` pair, so the uneven last batch (240/32 doesn't
divide evenly) doesn't bias either metric — no need for the `* len(X)`
weighting trick.

## Main loop

```python
train_losses, test_losses, train_r2s, test_r2s = [], [], [], []
for epoch in range(NUM_EPOCHS):
    train_one_epoch(model, train_loader, optimizer, criterion, device)
    train_loss, train_r2 = evaluate_metrics(model, train_loader, device)
    test_loss, test_r2 = evaluate_metrics(model, test_loader, device)
    train_losses.append(train_loss); test_losses.append(test_loss)
    train_r2s.append(train_r2); test_r2s.append(test_r2)
    print(f"Epoch {epoch+1}/{NUM_EPOCHS}  "
          f"train_mse={train_loss:.4f} test_mse={test_loss:.4f}  "
          f"train_r2={train_r2:.4f} test_r2={test_r2:.4f}")
```

Print every epoch (dataset is small, this won't be noisy) so you can watch
all four numbers live during the sanity run.

## Saving outputs

- **Model checkpoint**: `torch.save(model.state_dict(), CHECKPOINT_PATH)`
  (already covered by `.gitignore`'s `*.pth` rule — this is expected/correct
  to not be committed). The `state_dict` includes the normalization buffers
  (`coord_mean`, `coord_std`, `u_std`), so `screen.py`/`evaluate.py` recover
  the exact preprocessing by `load_state_dict` alone.
- **Loss curve plot**: matplotlib, both `train_losses` and `test_losses`
  against epoch number on the same axes, saved to `LOSS_PLOT_PATH`.
- **R² curve plot**: same idea, `train_r2s` / `test_r2s` against epoch, saved
  to `R2_PLOT_PATH`. `ylim(top=1.0)` and a dashed line at `R²=0` for
  reference. This is the scale-free companion to the loss curve — MSE
  magnitude depends on the data (it jumped ~10× going from 2D to 5D just
  because `Var(u_star)` grew), whereas R² is comparable across dimensions.

Together these are the first of the "results and graphs" the professor asked
for — the regression-quality half of evaluation. The downstream
coverage/sparsity/speed graphs come from `evaluate.py` separately (see
below).

```python
import matplotlib.pyplot as plt
plt.figure()
plt.plot(train_losses, label="train"); plt.plot(test_losses, label="test")
plt.xlabel("epoch"); plt.ylabel("MSE loss"); plt.legend()
plt.savefig(LOSS_PLOT_PATH)

plt.figure()
plt.plot(train_r2s, label="train"); plt.plot(test_r2s, label="test")
plt.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
plt.xlabel("epoch"); plt.ylabel(r"$R^2$"); plt.ylim(top=1.0); plt.legend()
plt.savefig(R2_PLOT_PATH)
```

- **Metrics CSV**: the raw numbers each plot is drawn from — one row per
  epoch, columns `epoch, train_mse, test_mse, train_r2, test_r2` — written to
  `METRICS_PATH` via `csv.writer`. This is what lets you regenerate the plots
  later, compare runs numerically, or hand the numbers to someone without
  re-running training.

## What NOT to do here

- Don't call anything from `screen.py` or touch `pi_star`/`v_star` in this
  file — sparsity graph construction and coverage evaluation are separate
  concerns, handled in `screen.py`/`evaluate.py` after a model checkpoint
  exists.
- Don't re-run the exact solver anywhere in this file — all the labels
  (`u_star`) are already precomputed and saved; training only ever reads
  them.
