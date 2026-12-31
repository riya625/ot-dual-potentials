# model.py — Implementation Spec

## Goal

Implement `DualPotentialTransformer`: given a source point cloud `X` and target
point cloud `Y`, predict the dual potential `û_i` at each source point.

## Architecture (decided, do not deviate without discussion)

- **Encoder-only** transformer (no decoder, no causal masking) — there is no
  sequential/causal structure here, every point should be able to attend to
  every other point.
- **No positional encoding** — this is deliberate, not an oversight. The model
  must be permutation-equivariant in source-point order and
  permutation-invariant in target-point order, and omitting positional
  encoding is what makes that hold.
- **Joint token sequence**: source and target points are concatenated into one
  sequence of length `2n` and run through the same self-attention stack. This
  gives source↔source, target↔target, AND source↔target interactions
  automatically, in one mechanism — do not implement separate self-attention
  and cross-attention blocks; that's a more complex, unnecessary alternative
  to this design.
  - Source-source interactions matter because `u_i` reflects competition
    among nearby source points for the same target mass, not just `x_i`'s own
    distances to target points.
  - Target-target interactions let target tokens encode their availability
    relative to the rest of the target distribution before being read by
    cross-attention.
- **Type embedding**: since the same linear layer embeds both source and
  target coordinates, a learned 2-row embedding table (source tag / target
  tag) is added so the model can tell which cloud each token came from.
- **Read-out**: only the source-token outputs (first `n` of the `2n` tokens)
  are passed through the head — target tokens exist only to inform source
  tokens via attention, they are never predicted at.
- **Normalization** (added after the first training run showed the model
  stuck at the predict-the-mean baseline): the model carries three
  non-trainable buffers — `coord_mean`, `coord_std` (per-axis, shape `(2,)`)
  and `u_std` (scalar) — set from the *training set* via
  `set_normalization(...)`. In `forward`, `X` and `Y` are standardized
  (`(P - coord_mean) / coord_std`) before embedding, and the head output is
  multiplied by `u_std` so `forward` still returns `û` in the original (raw)
  units of `u_star`. Raw coordinates (range ≈ ±8) and the raw target scale
  (`std(u_star) ≈ 24`) made the problem badly conditioned; standardizing both
  is what lets it train. The buffers default to mean 0 / std 1 (identity), so
  an un-configured model behaves exactly as before — the sanity checks below
  are unaffected. Because the stats live in the `state_dict`, inference code
  (`screen.py`, `evaluate.py`) just calls `load_state_dict` and gets raw-unit
  predictions with no separate preprocessing step.

## Library

PyTorch (`torch`, `torch.nn`). Use `nn.TransformerEncoderLayer` /
`nn.TransformerEncoder` — do not hand-roll attention.

## Interface

```python
class DualPotentialTransformer(nn.Module):
    def __init__(self, input_dim=5, d_model=64, nhead=4, num_layers=4, dim_ff=256, dropout=0.1):
        ...

    def set_normalization(self, coord_mean, coord_std, u_std):
        """Set input/target normalization stats, computed from the training set.
        coord_mean, coord_std: (input_dim,) per-axis stats over pooled
            source+target pts.
        u_std: scalar std of the gauge-fixed u_star targets.
        Stored as buffers, so they travel with the state_dict."""
        ...

    def forward(self, X, Y):
        """
        X: (batch_size, n, input_dim) source point coordinates
        Y: (batch_size, n, input_dim) target point coordinates
        returns: (batch_size, n) predicted u_hat, one scalar per source point,
                 in the same (raw) units as u_star
        """
        ...
```

`input_dim` is the coordinate dimension of the point clouds (`2` for the
original 2D data, `5` for the current 5D GMM). `train.py` passes it from the
loaded data's last axis; it also sizes the `coord_mean` / `coord_std` buffers.
The other default hyperparameters are the starting point for `n=100` — small
input space, don't over-parameterize. Expose them all as constructor args so
they're easy to sweep later without editing the class body.

## Reference implementation

```python
import torch
import torch.nn as nn

class DualPotentialTransformer(nn.Module):
    def __init__(self, input_dim=5, d_model=64, nhead=4, num_layers=4, dim_ff=256, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.embed = nn.Linear(input_dim, d_model)
        self.type_embed = nn.Embedding(2, d_model)  # 0 = source, 1 = target
                                                    # (2 rows: source/target tag, NOT input_dim)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1)
        )

        self.register_buffer("coord_mean", torch.zeros(input_dim))
        self.register_buffer("coord_std", torch.ones(input_dim))
        self.register_buffer("u_std", torch.ones(()))

    def set_normalization(self, coord_mean, coord_std, u_std):
        self.coord_mean.copy_(torch.as_tensor(coord_mean).reshape(self.input_dim))
        self.coord_std.copy_(torch.as_tensor(coord_std).reshape(self.input_dim))
        self.u_std.copy_(torch.as_tensor(u_std).reshape(()))

    def forward(self, X, Y):
        n = X.shape[1]
        X = (X - self.coord_mean) / self.coord_std
        Y = (Y - self.coord_mean) / self.coord_std
        src = self.embed(X) + self.type_embed.weight[0]
        tgt = self.embed(Y) + self.type_embed.weight[1]
        tokens = torch.cat([src, tgt], dim=1)          # (B, 2n, d_model)
        out = self.encoder(tokens)                       # (B, 2n, d_model)
        u_std_hat = self.head(out[:, :n, :]).squeeze(-1)  # (B, n), standardized
        return u_std_hat * self.u_std                     # (B, n), raw units
```

## Sanity checks to include (e.g. in `if __name__ == "__main__":` or a small
test block at the bottom of the file)

1. **Shape check**: forward pass on random dummy tensors
   `X = torch.randn(8, 100, input_dim)`, `Y = torch.randn(8, 100, input_dim)`
   should return shape `(8, 100)`. (Currently `input_dim=5`; run this after
   any dimensionality change to catch spots that quietly assumed 2D.)
2. **Gradient flow check**: `loss = u_hat.sum(); loss.backward()` should run
   without error, and every parameter in the model should have a non-`None`
   `.grad` afterward — catches any part of the model that's accidentally
   detached from the computation graph.
3. **Permutation-equivariance check (source)**: permute the point order in
   `X` (and apply the same permutation to `u_star` if comparing against
   labels), run the model, and confirm the output is the *same permutation*
   of the un-permuted output (within floating-point tolerance, e.g.
   `torch.allclose(..., atol=1e-5)`).
4. **Permutation-invariance check (target)**: permute the point order in `Y`
   only, leave `X` unchanged, run the model, and confirm the output for the
   source points is (numerically) unchanged.

Checks 3 and 4 are the most important ones to actually run before moving on —
they're the direct code-level verification of the symmetry property the whole
architecture is built around, and a bug here (e.g. accidentally including
positional encoding, or reading out target tokens by index in a way that
implicitly depends on order) would silently break the model's core assumption
without necessarily showing up as an obviously bad training loss.

## File location

`model.py` at the repo root. Should be importable elsewhere as:
```python
from model import DualPotentialTransformer
```
