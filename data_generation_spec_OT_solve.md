# data_generation.py + ot_solve.py — Implementation Spec

These two files are covered together because they share one data contract:
`data_generation.py` produces raw point clouds, `ot_solve.py` consumes them,
solves each instance exactly, and writes the final dataset files that
`train.py` and `evaluate.py` will read.

## GMM parameters (fixed, from CLAUDE.md)

```python
DIM = 5
weights = [0.3, 0.4, 0.3]
means = [
    [-4, -4, -4, -4, -4],
    [ 0,  5,  0,  5,  0],
    [ 5, -3,  5, -3,  5],
]
covs = [
    1.0 * np.eye(DIM),
    1.5 * np.eye(DIM),
    0.7 * np.eye(DIM),
]
```
Same mixture for both source and target. Store these in a small
`gmm_params.json` alongside the data files for reproducibility (so anyone
reading the saved dataset later knows exactly what generated it).

## data_generation.py

### `sample_gmm_cloud(n_points, weights, means, covs, rng) -> np.ndarray`
Draws `n_points` points **independently** from the full mixture: for each
point, pick a component index via `rng.choice(len(weights), p=weights)`, then
draw one sample from `rng.multivariate_normal(means[c], covs[c])`. Returns
shape `(n_points, d)`, where `d` is the coordinate dimension inferred from
`means` (currently `DIM = 5`).

This is the standard-mixture-sampling scheme we decided on — every point
independently gets its own component draw, as opposed to assigning an entire
cloud to one component.

### `generate_instance(n_points, weights, means, covs, rng) -> (X, Y)`
Calls `sample_gmm_cloud` twice, independently, for `X` (source) and `Y`
(target). Both use the same `weights/means/covs`.

### `generate_dataset(num_instances, n_points, weights, means, covs, seed) -> list[(X, Y)]`
Loops `generate_instance` `num_instances` times using a seeded
`np.random.default_rng(seed)` (pass the same `rng` through, don't reseed
per-instance) so the whole dataset is reproducible from one seed.

Make `n_points` and `num_instances` command-line/config arguments rather than
hardcoded — this lets you run a small batch first and scale up without
editing code. Defaults:
```python
n_points = 100
num_instances = 300  # NOTE: sanity-check value — increase (e.g. to 3000)
                      # once the pipeline is confirmed working end-to-end
```

**Start with `num_instances=300`** (will split 240 train / 60 test) as a
sanity-check run — enough to confirm the whole pipeline (generation → exact
solve → save → load in train.py) works end-to-end quickly. Time this run
(wrap the loop in `time.time()` calls, print total elapsed at the end).
Solve time scales ~linearly with instance count (each instance is
independent), so once you have the 300-instance wall-clock time, multiply by
10 to estimate the full `num_instances=3000` run before committing to it.

## ot_solve.py

### `solve_instance(X, Y) -> dict`
```python
a = np.ones(len(X)) / len(X)
b = np.ones(len(Y)) / len(Y)
res = ot.solve_sample(X, Y, a, b, metric='sqeuclidean', method='emd') # no emd specified in code, unspecified method solved exact EMD to return duals
u, v = res.potentials
return {"u": u, "v": v, "pi": res.plan, "cost": res.value}
```

### `normalize_potentials(u, v) -> (u_norm, v_norm)`
```python
c = u.mean()
return u - c, v + c
```
This is the gauge-fixing step — dual potentials are only defined up to a
shared additive constant, and shifting `u` by `-c` and `v` by `+c` leaves
`u_i + v_j` exactly unchanged (so feasibility/optimality are untouched), while
making `mean(u_norm) == 0` for every instance. **Do this before saving** — it
must be applied consistently across every instance, or the regression target
`train.py` uses will be inconsistent between instances for reasons unrelated
to model quality.

**Sanity check to include**: after normalizing, verify
`np.allclose(u_norm.mean(), 0.0)` and spot-check that `u_norm[i] + v_norm[j]
<= cost_matrix[i,j] + 1e-6` still holds for a few random `(i,j)` pairs — this
confirms the shift didn't silently break dual feasibility (it shouldn't, this
is just checking the implementation didn't introduce a sign error).

### `build_and_save_dataset(...)`
Loop over all `(X, Y)` pairs from `generate_dataset`, call `solve_instance`
and `normalize_potentials` on each, aggregate into arrays, split, and save.
Print periodic progress (instance count + elapsed time, as in Scott's
original loop) since a few thousand exact solves will take a while.

**Split**: 80/20 train/test, taken as a fixed slice of the generated list (not
re-randomized at save time — the seed in `generate_dataset` already
determines this). At `num_instances=300` this is 240/60; scale proportionally
when `num_instances` is increased.

**Save as two files, `data/train.npz` and `data/test.npz`:**

| Array | Shape | Dtype | In train.npz | In test.npz |
|---|---|---|---|---|
| `X` | `(N, n, d)` | float32 | yes | yes |
| `Y` | `(N, n, d)` | float32 | yes | yes |
| `u_star` | `(N, n)` | float32 | yes | yes |
| `v_star` | `(N, n)` | float32 | no | yes |
| `pi_star` | `(N, n, n)` | float32 | **no** | yes |

`pi_star` is deliberately **excluded from the train file**: training only
ever needs `u_star` as a regression target, and at `n=100`, `N=2400`, a full
`(N, n, n)` array of transport plans is ~96MB in float32 — no reason to carry
that around for the split that doesn't use it. The test file keeps `pi_star`
and `v_star` because `evaluate.py` needs the true optimal support (from
`pi_star`) for the coverage metric, and `v_star` for constructing true
reduced costs to compare against.

Use `np.savez_compressed` rather than `np.savez` — these arrays have a lot of
structure (many near-zero entries in `pi_star` especially) and compress well.

## Running it # two separate files that are run

```
python data_generation_and_solve.py --num_instances 300   # sanity-check run first
```
Check the printed elapsed time, confirm `data/train.npz` and `data/test.npz`
were written with the expected shapes (e.g. via a quick
`np.load(...).files` and `.shape` check), then re-run with
`--num_instances 3000` once you're confident the pipeline is correct.
