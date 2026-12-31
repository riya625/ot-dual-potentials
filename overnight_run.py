"""One-shot overnight orchestrator for tonight's priority list (T-grid
re-search, MSE/ranking reseeds, Step 4/5 eval on every finished model, Step 6
adaptive eval if time remains). Not one of the plan's 5 pre-named files --
an ad hoc, disposable script for tonight's specific run; kept here, with a
clear name, so it's easy to see exactly what it did.

Runs under caffeinate -i; writes higher_dim_support_results/overnight_raw.json
(machine-readable) and overnight_report.md (the morning report) progressively
after each phase, so partial results are usable if time runs out or
something crashes. Every phase is wrapped so a single failure is logged and
does not take down later phases.
"""

import json
import os
import time
import traceback
from datetime import datetime

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import multiprocessing as mp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from higher_dim_train import RESULTS_DIR, run_pairs_and_wait, variant_label_for
from eval_k_sweep import k_sweep_from_saved
from eval_n_metrics import n_metrics_from_saved
from eval_adaptive import run_adaptive_eval
from run_loss_study import NormalizedPairDataset

START = time.time()
BUDGET_SECONDS = 5 * 3600
SAFETY_MARGIN_SECONDS = 20 * 60
STOP_STARTING_NEW_PHASES_AFTER = BUDGET_SECONDS - SAFETY_MARGIN_SECONDS

LOG_PATH = os.path.join(RESULTS_DIR, "overnight_log.txt")
RAW_PATH = os.path.join(RESULTS_DIR, "overnight_raw.json")
REPORT_PATH = os.path.join(RESULTS_DIR, "overnight_report.md")
MARGIN_PLOT_PATH = os.path.join(RESULTS_DIR, "overnight_T_vs_margin.png")

OLD_T_GRID = [0.02, 0.03, 0.05]
NEW_T_GRID = {32: [0.01, 0.015], 64: [0.005, 0.0075, 0.01, 0.015], 128: [0.005, 0.0075, 0.01, 0.015]}
DIMS = (32, 64, 128)
N_PARALLEL = 4
COLLAPSE_STD_THRESHOLD = 1e-4
COLLAPSE_R2_THRESHOLD = 0.05

raw = {
    "started_at": datetime.now().isoformat(),
    "dropped": [],
    "flags": [],
    "timings": {},
}


def log(msg):
    line = f"[{time.time() - START:7.1f}s] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def elapsed():
    return time.time() - START


def save_raw():
    with open(RAW_PATH, "w") as f:
        json.dump(raw, f, indent=2, default=str)


def budget_exceeded():
    return elapsed() > STOP_STARTING_NEW_PHASES_AFTER


# ==============================================================================
# Phase 1+2: T-grid re-search (ranking) + MSE reseeds, run together in parallel
# ==============================================================================

def phase_1_and_2():
    log("PHASE 1+2: launching T-grid (ranking, new T's) + MSE reseed jobs, n_parallel=4")
    jobs = []
    for dim, Ts in NEW_T_GRID.items():
        for T in Ts:
            jobs.append((dim, "A1", 0, T))
    for dim in (32, 64):
        for seed in (1, 2):
            jobs.append((dim, "baseline", seed, None))

    t0 = time.time()
    try:
        results = run_pairs_and_wait(jobs, save_reduced_costs=True, select_best_val=True, n_parallel=N_PARALLEL)
    except Exception as e:
        log(f"PHASE 1+2 CRASHED: {e}\n{traceback.format_exc()}")
        raw["flags"].append(f"Phase1+2 crashed: {e}")
        results = {}
    raw["timings"]["phase1_2_seconds"] = time.time() - t0
    raw["priority1_t_grid_raw"] = {
        f"dim{dim}_T{T}": results.get((dim, variant_label_for("A1", 0, T)))
        for dim, Ts in NEW_T_GRID.items() for T in Ts
    }
    raw["priority2_mse_seeds_raw"] = {
        f"dim{dim}_seed{seed}": results.get((dim, variant_label_for("baseline", seed, None)))
        for dim in (32, 64) for seed in (1, 2)
    }
    save_raw()
    log(f"PHASE 1+2 done in {time.time() - t0:.1f}s")
    return results


def reselect_T(phase12_results):
    log("Re-selecting T per dim over the union grid (old + new), by LAST-EPOCH validation k_req")
    selection = {}
    for dim in DIMS:
        full_grid = sorted(set(OLD_T_GRID) | set(NEW_T_GRID.get(dim, [])))
        by_T = {}
        for T in full_grid:
            label = variant_label_for("A1", 0, T)
            key = (dim, label)
            if key in phase12_results and phase12_results[key] is not None:
                by_T[T] = phase12_results[key]
            else:
                fm_path = os.path.join(RESULTS_DIR, f"dim_{dim}", label, "final_metrics.json")
                if os.path.exists(fm_path):
                    with open(fm_path) as f:
                        by_T[T] = json.load(f)
                else:
                    raw["flags"].append(f"dim={dim} T={T}: no result available for T reselection (skipped)")
        if not by_T:
            selection[dim] = {"error": "no valid T results"}
            continue
        best_T = min(by_T, key=lambda T: by_T[T]["val"]["k_req_stats"]["mean"])
        selection[dim] = {
            "full_grid": full_grid, "selected_T": best_T,
            "val_k_req_by_T": {str(T): by_T[T]["val"]["k_req_stats"]["mean"] for T in by_T},
        }
        new_lo = min(NEW_T_GRID.get(dim, [best_T]))
        if best_T == new_lo:
            raw["flags"].append(
                f"dim={dim}: best T={best_T} is at the NEW LOWER EDGE of tonight's grid {full_grid} -- "
                f"not extending further tonight, per instruction."
            )
    raw["t_reselection"] = selection
    save_raw()
    log(f"T reselection: " + ", ".join(
        f"dim{dim}={selection[dim].get('selected_T')}" for dim in DIMS if "selected_T" in selection.get(dim, {})
    ))
    return {dim: selection[dim]["selected_T"] for dim in DIMS if "selected_T" in selection.get(dim, {})}


# ==============================================================================
# Phase 3: ranking seeds 1,2 at the newly-selected T
# ==============================================================================

def phase_3(selected_T):
    if budget_exceeded():
        raw["dropped"].append("Priority 3 (ranking seeds 1,2) skipped -- time budget exceeded before starting")
        log("PHASE 3 SKIPPED: time budget exceeded")
        return {}
    log(f"PHASE 3: ranking seeds 1,2 at selected T={selected_T}")
    jobs = [(dim, "A1", seed, selected_T[dim]) for dim in DIMS for seed in (1, 2) if dim in selected_T]
    t0 = time.time()
    try:
        results = run_pairs_and_wait(jobs, save_reduced_costs=True, select_best_val=True, n_parallel=N_PARALLEL)
    except Exception as e:
        log(f"PHASE 3 CRASHED: {e}\n{traceback.format_exc()}")
        raw["flags"].append(f"Phase3 crashed: {e}")
        results = {}
    raw["timings"]["phase3_seconds"] = time.time() - t0
    raw["priority3_ranking_seeds_raw"] = {
        f"dim{dim}_seed{seed}": results.get((dim, variant_label_for("A1", seed, selected_T[dim])))
        for dim in DIMS for seed in (1, 2) if dim in selected_T
    }
    save_raw()
    log(f"PHASE 3 done in {time.time() - t0:.1f}s")
    return results


# ==============================================================================
# Phase 4: Step 4 + Step 5 eval on every finished model, both checkpoints
# ==============================================================================

def discover_variants():
    variants = []
    for dim in DIMS:
        dim_dir = os.path.join(RESULTS_DIR, f"dim_{dim}")
        if not os.path.isdir(dim_dir):
            continue
        for name in sorted(os.listdir(dim_dir)):
            variant_dir = os.path.join(dim_dir, name)
            fm_path = os.path.join(variant_dir, "final_metrics.json")
            rc_path = os.path.join(variant_dir, "reduced_costs_test.npz")
            if not (os.path.isfile(fm_path) and os.path.isfile(rc_path)):
                continue
            with open(fm_path) as f:
                fm = json.load(f)
            has_bestval = os.path.isfile(os.path.join(variant_dir, "reduced_costs_test_bestval.npz"))
            collapsed = (fm["std_u_hat_test"] < COLLAPSE_STD_THRESHOLD
                         or fm["test"]["centered_r2"] < COLLAPSE_R2_THRESHOLD)
            variants.append({
                "dim": dim, "variant_label": name, "run_label": fm["run_label"], "seed": fm["seed"],
                "fixed_T": fm["fixed_T"], "has_bestval": has_bestval, "collapsed": collapsed,
                "std_u_hat_test": fm["std_u_hat_test"], "test_r2": fm["test"]["centered_r2"],
            })
    return variants


def _eval_one(task):
    dim, variant_label, checkpoint, source = task
    try:
        sweep, k_req_stats = k_sweep_from_saved(dim, variant_label, source=source, checkpoint=checkpoint)
        nmetrics = n_metrics_from_saved(dim, variant_label, source=source, checkpoint=checkpoint)
        return (dim, variant_label, checkpoint, source), {
            "step4": {"sweep_at_k": sweep, "k_req_stats": k_req_stats}, "step5": nmetrics,
        }
    except Exception as e:
        return (dim, variant_label, checkpoint, source), {"error": str(e)}


def phase_4(variants):
    if budget_exceeded():
        raw["dropped"].append("Priority 4 (Step 4/5 eval) skipped entirely -- time budget exceeded")
        log("PHASE 4 SKIPPED: time budget exceeded")
        return {}
    log(f"PHASE 4: evaluating {len(variants)} variants (both checkpoints where available)")
    tasks = []
    floor_done = set()
    for v in variants:
        tasks.append((v["dim"], v["variant_label"], "last_epoch", "r_hat"))
        if v["has_bestval"]:
            tasks.append((v["dim"], v["variant_label"], "best_val", "r_hat"))
        if v["dim"] not in floor_done:
            tasks.append((v["dim"], v["variant_label"], "last_epoch", "r_ustar"))
            floor_done.add(v["dim"])

    t0 = time.time()
    eval_results = {}
    n_workers = min(N_PARALLEL, mp.cpu_count())
    try:
        with mp.Pool(n_workers) as pool:
            for key, res in pool.imap_unordered(_eval_one, tasks):
                eval_results[key] = res
    except Exception as e:
        log(f"PHASE 4 POOL CRASHED: {e}\n{traceback.format_exc()}")
        raw["flags"].append(f"Phase4 pool crashed: {e}")

    raw["timings"]["phase4_seconds"] = time.time() - t0
    raw["priority4_eval"] = {
        f"{d}|{v}|{c}|{s}": r for (d, v, c, s), r in eval_results.items()
    }
    save_raw()
    log(f"PHASE 4 done in {time.time() - t0:.1f}s, {len(eval_results)} evals")
    return eval_results


# ==============================================================================
# Phase 5: adaptive solver (Step 6), k0=5, best-T ranking + MSE, best-val only
# ==============================================================================

def _find_bestval_variant(dim, run_label, selected_T):
    """Looks for a variant at this dim/run_label that has a best-val
    checkpoint, preferring seed 0 (if selected_T matches a run trained
    tonight) then seeds 1, 2. Returns (variant_label, seed) or None."""
    candidates = []
    if run_label == "A1" and dim in selected_T:
        candidates.append((variant_label_for("A1", 0, selected_T[dim]), 0))
        candidates.append((variant_label_for("A1", 1, selected_T[dim]), 1))
        candidates.append((variant_label_for("A1", 2, selected_T[dim]), 2))
    else:
        candidates.append((variant_label_for("baseline", 1, None), 1))
        candidates.append((variant_label_for("baseline", 2, None), 2))
        candidates.append((variant_label_for("baseline", 0, None), 0))
    for label, seed in candidates:
        rc_bestval = os.path.join(RESULTS_DIR, f"dim_{dim}", label, "reduced_costs_test_bestval.npz")
        if os.path.exists(rc_bestval):
            return label, seed
    return None, None


def phase_5(selected_T):
    if budget_exceeded():
        raw["dropped"].append("Priority 5 (adaptive solver) skipped -- time budget exceeded")
        log("PHASE 5 SKIPPED: time budget exceeded")
        return {}
    log("PHASE 5: adaptive solver, k0=5, best-T ranking + MSE, best-val checkpoint only")
    results = {}
    for dim in DIMS:
        for run_label in ("A1", "baseline"):
            label, seed = _find_bestval_variant(dim, run_label, selected_T)
            if label is None:
                raw["flags"].append(f"dim={dim} {run_label}: no best-val checkpoint available, adaptive eval skipped")
                continue
            rc_bestval = os.path.join(RESULTS_DIR, f"dim_{dim}", label, "reduced_costs_test_bestval.npz")
            test_path = os.path.join(RESULTS_DIR, "data", f"dim_{dim}", "test.npz")
            try:
                res = run_adaptive_eval(dim, label, test_path, rc_bestval, k0=5, score_source="r_hat")
                res["seed_used"] = seed
                results[f"dim{dim}_{run_label}"] = res
            except Exception as e:
                raw["flags"].append(f"dim={dim} {run_label} ({label}) adaptive eval failed: {e}")
            if budget_exceeded():
                raw["dropped"].append("Priority 5 stopped partway -- time budget exceeded mid-phase")
                raw["priority5_adaptive"] = results
                save_raw()
                return results
    raw["priority5_adaptive"] = results
    save_raw()
    log("PHASE 5 done")
    return results


# ==============================================================================
# Margin statistic (exact u*, no model) -- per dim, excluding the LP's own
# 2n-1-basis degenerate zero-cost ties.
# ==============================================================================

def margin_stats(dim, any_variant):
    test_ds = NormalizedPairDataset(os.path.join(RESULTS_DIR, "data", f"dim_{dim}", "test.npz"))
    pi_star_all = test_ds.pi_star
    r_ustar_all = np.load(
        os.path.join(RESULTS_DIR, f"dim_{dim}", any_variant, "reduced_costs_test.npz")
    )["r_ustar"]
    tie_eps = 1e-4
    row_gaps = []
    n_instances, n, _ = r_ustar_all.shape
    for idx in range(n_instances):
        r = r_ustar_all[idx]
        support = pi_star_all[idx] > 1e-8
        sigma = support.argmax(axis=1)
        r_true = r[np.arange(n), sigma]
        r_row = r.copy()
        r_row[np.arange(n), sigma] = np.inf
        row_gaps.append(r_row.min(axis=1) - r_true)
    row_gaps = np.concatenate(row_gaps)
    nontie = row_gaps[row_gaps > tie_eps]
    return float(np.median(nontie)) if nontie.size else None


# ==============================================================================
# Report writing
# ==============================================================================

def _fmt(x, nd=3):
    if x is None:
        return "n/a"
    try:
        return f"{x:.{nd}f}"
    except Exception:
        return str(x)


def write_report(variants, eval_results, selected_T, margins, adaptive_results):
    lines = []
    lines.append("# Overnight run report\n")
    lines.append(f"Started: {raw['started_at']}  \nElapsed: {elapsed() / 3600:.2f}h of {BUDGET_SECONDS / 3600:.1f}h budget\n")

    lines.append("## What ran / was dropped\n")
    for k, v in raw.get("timings", {}).items():
        lines.append(f"- {k}: {v:.1f}s ({v / 60:.1f} min)")
    if raw["dropped"]:
        lines.append("\n**Dropped:**")
        for d in raw["dropped"]:
            lines.append(f"- {d}")
    else:
        lines.append("\nNothing was dropped -- all priorities ran within budget.")

    lines.append("\n## Priority 1: temperature re-selection\n")
    lines.append("| dim | full grid | selected T | val k_req by T |")
    lines.append("|---|---|---|---|")
    for dim in DIMS:
        sel = raw.get("t_reselection", {}).get(dim, {})
        if "selected_T" not in sel:
            lines.append(f"| {dim} | - | ERROR | {sel.get('error', 'n/a')} |")
            continue
        kreq_str = ", ".join(f"T={T}: {v:.2f}" for T, v in sel["val_k_req_by_T"].items())
        lines.append(f"| {dim} | {sel['full_grid']} | **{sel['selected_T']}** | {kreq_str} |")

    lines.append("\n## T vs. non-degenerate margin (exact u*, model-independent)\n")
    lines.append("| dim | selected T | median non-degenerate row margin | T / margin |")
    lines.append("|---|---|---|---|")
    for dim in DIMS:
        T = selected_T.get(dim)
        m = margins.get(dim)
        ratio = (T / m) if (T is not None and m) else None
        lines.append(f"| {dim} | {_fmt(T, 4)} | {_fmt(m, 5)} | {_fmt(ratio, 2)} |")
    lines.append(f"\n![T vs margin]({os.path.basename(MARGIN_PLOT_PATH)})\n")

    lines.append("\n## Collapsed runs (excluded from averages below)\n")
    collapsed = [v for v in variants if v["collapsed"]]
    if collapsed:
        for v in collapsed:
            lines.append(f"- dim={v['dim']} {v['variant_label']}: std(u_hat)={v['std_u_hat_test']:.2e}, "
                          f"test_r2={v['test_r2']:.4f}")
    else:
        lines.append("None.")

    def group_key(v):
        return (v["dim"], v["run_label"], v["fixed_T"] if v["run_label"] == "A1" else None)

    def ms(arr, nd=3):
        return f"{np.mean(arr):.{nd}f}+/-{np.std(arr):.{nd}f}" if arr else "n/a"

    def build_table(checkpoint):
        out = []
        groups = {}
        for v in variants:
            if v["collapsed"]:
                continue
            if checkpoint == "best_val" and not v["has_bestval"]:
                continue
            groups.setdefault(group_key(v), []).append(v)

        for (dim, run_label, T), vs in sorted(groups.items()):
            k_reqs, c20s, c30s, i20s, t1s, p90s, rmses, r2s = [], [], [], [], [], [], [], []
            for v in vs:
                key = (v["dim"], v["variant_label"], checkpoint, "r_hat")
                res = eval_results.get(key)
                if not res or "error" in res:
                    continue
                k_reqs.append(res["step4"]["k_req_stats"]["mean"])
                c20s.append(res["step4"]["sweep_at_k"][20]["correctness"])
                c30s.append(res["step4"]["sweep_at_k"][30]["correctness"])
                i20s.append(res["step4"]["sweep_at_k"][20]["infeasible_rate"])
                t1s.append(res["step5"]["top1_row_accuracy"])
                p90s.append(res["step5"]["per_edge_k_p90"])
                fm_name = "final_metrics.json" if checkpoint == "last_epoch" else "final_metrics_bestval.json"
                fm_path = os.path.join(RESULTS_DIR, f"dim_{dim}", v["variant_label"], fm_name)
                if not os.path.exists(fm_path):
                    continue
                with open(fm_path) as f:
                    fm = json.load(f)
                rmses.append(fm["test"]["rmse"])
                r2s.append(fm["test"]["centered_r2"])
            method = "ranking" if run_label == "A1" else "baseline"
            label_t = f" (T={T})" if T is not None else ""
            k_req_median = f"{np.median(k_reqs):.1f}" if k_reqs else "n/a"
            out.append(
                f"| {dim} | {method}{label_t} | {len(k_reqs)} | {ms(k_reqs)} | {k_req_median} | "
                f"{ms(c20s)} | {ms(c30s)} | {ms(i20s)} | {ms(t1s)} | {ms(p90s, 1)} | {ms(rmses)} | {ms(r2s)} |"
            )
        return out

    header = ["| dim | method | n seeds | k_req mean | k_req median | correct@20 | correct@30 | infeas@20 | top1 row acc | edge-k p90 | RMSE | R2 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    lines.append("\n## Main table -- last-epoch checkpoint (mean +/- std over available non-collapsed seeds)\n")
    lines.extend(header)
    lines.extend(build_table("last_epoch"))

    lines.append("\n## Main table -- best-validation checkpoint (mean +/- std; only variants trained tonight have this)\n")
    lines.extend(header)
    bv_rows = build_table("best_val")
    lines.extend(bv_rows if bv_rows else ["| (none available) | | | | | | | | | | | |"])

    lines.append("\n## Does ranking beat MSE at 64d/128d now?\n")
    lines.append("See the main table above and overnight_raw.json for full per-seed numbers. "
                  "Compare against the earlier (pre-overnight) numbers recorded in this conversation: "
                  "at dim=64, baseline k_req=24.31 vs ranking(T=0.02)=24.46; at dim=128 (healthy baseline "
                  "seeds), baseline k_req=27.5-28.8 vs ranking(T=0.03)=27.60 -- roughly tied. Tonight's narrower "
                  "T and best-val checkpoint selection are the two changes that could move this; check the table "
                  "above for both checkpoint types to see which one actually shifted the comparison.")

    lines.append("\n## Adaptive solver (Step 6, k0=5, best-val checkpoint)\n")
    if adaptive_results:
        lines.append("| dim | method | seed used | frac matches pi* | mean LP solves | mean final |E|/n |")
        lines.append("|---|---|---|---|---|---|")
        for key, res in adaptive_results.items():
            dim = res["dim"]
            method = "ranking" if "A1" in key else "baseline"
            lines.append(
                f"| {dim} | {method} | {res.get('seed_used')} | {res['frac_matches_pi_star']:.3f} | "
                f"{res['n_lp_solves']['mean']:.2f} | {res['final_edges_over_n']['mean']:.2f} |"
            )
    else:
        lines.append("Not run (dropped or no best-val checkpoints available).")

    lines.append("\n## Every flag / anomaly logged tonight\n")
    if raw["flags"]:
        for f_ in raw["flags"]:
            lines.append(f"- {f_}")
    else:
        lines.append("None.")

    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines))
    log(f"wrote {REPORT_PATH}")


def plot_margin(selected_T, margins):
    try:
        fig, ax1 = plt.subplots()
        dims = [d for d in DIMS if d in margins and margins[d] is not None]
        ax1.plot(dims, [margins[d] for d in dims], "o-", color="tab:blue", label="median non-degenerate margin")
        ax1.set_xlabel("dimension")
        ax1.set_ylabel("margin", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(dims, [selected_T.get(d) for d in dims], "s--", color="tab:red", label="selected T")
        ax2.set_ylabel("selected T", color="tab:red")
        plt.title("Selected T vs. non-degenerate margin, by dimension")
        plt.savefig(MARGIN_PLOT_PATH)
        plt.close()
    except Exception as e:
        raw["flags"].append(f"margin plot failed: {e}")


# ==============================================================================
# Main
# ==============================================================================

def main():
    log("OVERNIGHT RUN STARTING")
    phase12_results = phase_1_and_2()
    selected_T = reselect_T(phase12_results)
    phase_3(selected_T)

    variants = discover_variants()
    log(f"discovered {len(variants)} finished variants on disk")
    eval_results = phase_4(variants)

    margins = {}
    for dim in DIMS:
        any_variant = next((v["variant_label"] for v in variants if v["dim"] == dim), None)
        if any_variant:
            try:
                margins[dim] = margin_stats(dim, any_variant)
            except Exception as e:
                raw["flags"].append(f"dim={dim} margin computation failed: {e}")
                margins[dim] = None
    plot_margin(selected_T, margins)

    adaptive_results = phase_5(selected_T)

    write_report(variants, eval_results, selected_T, margins, adaptive_results)
    save_raw()
    log(f"OVERNIGHT RUN DONE, total elapsed {elapsed() / 3600:.2f}h")


if __name__ == "__main__":
    main()
