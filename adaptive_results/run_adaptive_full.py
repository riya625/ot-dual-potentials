"""Step 3 (full run): eval_adaptive_logged.adaptive_solve_logged across every
main-table run (RESULTS_INDEX.csv, in_main_table=y -- the same 24 runs as
analysis.run_analysis.MAIN_TABLE), every dimension (5/32/64/128), all 600
test instances, k0 in {2, 5, 10}, k_step=1 (the verified-identical-to-
eval_adaptive.adaptive_solve default): every main-table baseline/ranking
label, last-epoch checkpoint always and best-validation checkpoint where it
exists; a u*-oracle (score = that dimension's saved r_ustar) once per
dimension; a cost-only baseline (score = C itself) once per dimension.

No training, no inference -- every score is read from an already-saved
reduced_costs_test{,_bestval}.npz, or is C itself. pi*/u* are used only as
the oracle's starting score and for the final pi*-match check/reporting,
never inside adaptive_solve_logged's own column-generation loop.

Writes, as each (dim, label, checkpoint, k0) task finishes (so partial
results survive a crash):
  adaptive_results/per_instance/<dim>_<label>_<checkpoint>_k<k0>.csv
  adaptive_results/per_run/<dim>_<label>_<checkpoint>_k<k0>.json
and, at the end, adaptive_results/all_run_summaries.json (all per-run
summaries keyed by tag, for build_adaptive_tables.py to consume)."""
import csv
import json
import multiprocessing as mp
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ADAPTIVE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ADAPTIVE_DIR)
os.chdir(REPO)
sys.path.insert(0, REPO)

import numpy as np

from analysis.run_analysis import MAIN_TABLE, DIMS, has_checkpoint, reduced_costs_path
from eval_adaptive_logged import adaptive_solve_logged
from run_loss_study import NormalizedPairDataset

K0_GRID = [2, 5, 10]
CORRECTNESS_REL_TOL = 1e-6
PER_INSTANCE_DIR = os.path.join(ADAPTIVE_DIR, "per_instance")
PER_RUN_DIR = os.path.join(ADAPTIVE_DIR, "per_run")
os.makedirs(PER_INSTANCE_DIR, exist_ok=True)
os.makedirs(PER_RUN_DIR, exist_ok=True)

def make_tag(dim, label, checkpoint, k0):
    return f"{dim}_{label}_{checkpoint.replace('/', '-')}_k{k0}"


_TEST_DATA_CACHE = {}


def _get_test_data(dim):
    if dim not in _TEST_DATA_CACHE:
        ds = NormalizedPairDataset(MAIN_TABLE[dim]["test_path"])
        _TEST_DATA_CACHE[dim] = (ds.C.numpy(), ds.u_star.numpy(), ds.pi_star)
    return _TEST_DATA_CACHE[dim]


def build_tasks():
    tasks = []
    for dim in DIMS:
        cfg = MAIN_TABLE[dim]
        for method in ("baseline", "ranking"):
            for label in cfg[method]:
                for checkpoint in ("last_epoch", "best_val"):
                    if has_checkpoint(dim, label, checkpoint):
                        for k0 in K0_GRID:
                            tasks.append((dim, method, label, checkpoint, "r_hat", k0))
        floor_label = cfg["baseline"][0]
        for k0 in K0_GRID:
            tasks.append((dim, "oracle", "u_star_oracle", "n/a", "r_ustar", k0))
        for k0 in K0_GRID:
            tasks.append((dim, "cost_only", "cost_only", "n/a", "C", k0))
    return tasks


def run_one_task(task):
    dim, method, label, checkpoint, score_source, k0 = task
    C_all, u_star_all, pi_star_all = _get_test_data(dim)
    n_instances = C_all.shape[0]

    if score_source == "C":
        score_all = C_all
    elif score_source == "r_ustar":
        # r_ustar is model-independent and identical across every run/checkpoint
        # of this dimension (verified in analysis/run_analysis.py's Step 1
        # same-test-instances check); read it from any main-table run's file.
        rc_path = reduced_costs_path(dim, MAIN_TABLE[dim]["baseline"][0], "last_epoch")
        score_all = np.load(rc_path)["r_ustar"]
    else:
        rc_path = reduced_costs_path(dim, label, checkpoint)
        score_all = np.load(rc_path)[score_source]

    records = []
    for idx in range(n_instances):
        C = C_all[idx]
        pi_star = pi_star_all[idx]
        res = adaptive_solve_logged(C, score_all[idx], k0, k_step=1)
        plan = res["plan"]
        true_support = pi_star > 1e-8
        plan_support = plan > 1e-9
        support_match = bool(np.array_equal(plan_support, true_support))
        cost_plan = float(np.sum(plan * C))
        cost_star = float(np.sum(pi_star * C))
        rel_diff = abs(cost_plan - cost_star) / max(cost_star, 1e-12)
        cost_match = rel_diff <= CORRECTNESS_REL_TOL
        matches_pi_star = support_match and cost_match
        records.append({
            "idx": idx, "k0": k0,
            "n_lp_solves": res["n_lp_solves"], "doubling_steps": res["doubling_steps"],
            "column_rounds": res["column_rounds"], "final_k": res["final_k"],
            "final_edges": res["final_edges"], "final_edges_over_n": res["final_edges_over_n"],
            "edges_added_total": res["edges_added_total"], "most_negative_r_seen": res["most_negative_r_seen"],
            "capped": res["capped"],
            "starting_n_components": res["starting_n_components"], "starting_disconnected": res["starting_disconnected"],
            "n_m_scale_rounds": res["n_m_scale_rounds"], "edges_added_in_m_scale_rounds": res["edges_added_in_m_scale_rounds"],
            "n_wasted_rounds": res["n_wasted_rounds"], "any_solve_not_optimal": res["any_solve_not_optimal"],
            "support_match": support_match, "cost_match": cost_match, "rel_cost_diff": rel_diff,
            "matches_pi_star": matches_pi_star,
        })

    tag = make_tag(dim, label, checkpoint, k0)
    csv_path = os.path.join(PER_INSTANCE_DIR, f"{tag}.csv")
    fields = list(records[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow(r)

    def agg(key):
        vals = [r[key] for r in records]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                "min": float(np.min(vals)), "max": float(np.max(vals))}

    summary = {
        "dim": dim, "method": method, "label": label, "checkpoint": checkpoint,
        "score_source": score_source, "k0": k0, "n_instances": n_instances,
        "frac_certified": float(np.mean([not r["capped"] for r in records])),
        "frac_matches_pi_star": float(np.mean([r["matches_pi_star"] for r in records])),
        "frac_support_match": float(np.mean([r["support_match"] for r in records])),
        "frac_cost_match": float(np.mean([r["cost_match"] for r in records])),
        "n_any_solve_not_optimal": int(sum(r["any_solve_not_optimal"] for r in records)),
        "frac_starting_disconnected": float(np.mean([r["starting_disconnected"] for r in records])),
        "n_lp_solves": agg("n_lp_solves"), "column_rounds": agg("column_rounds"),
        "doubling_steps": agg("doubling_steps"), "final_edges_over_n": agg("final_edges_over_n"),
        "edges_added_total": agg("edges_added_total"),
        "total_m_scale_rounds": int(sum(r["n_m_scale_rounds"] for r in records)),
        "total_edges_added_in_m_scale_rounds": int(sum(r["edges_added_in_m_scale_rounds"] for r in records)),
        "total_wasted_rounds": int(sum(r["n_wasted_rounds"] for r in records)),
        "starting_n_components": agg("starting_n_components"),
    }
    json_path = os.path.join(PER_RUN_DIR, f"{tag}.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    return tag, summary


def main():
    tasks = build_tasks()
    print(f"{len(tasks)} tasks to run", flush=True)
    n_workers = min(8, mp.cpu_count())
    results = {}
    with mp.Pool(n_workers) as pool:
        for tag, summary in pool.imap_unordered(run_one_task, tasks):
            print(f"done {tag}: frac_certified={summary['frac_certified']:.3f} "
                  f"frac_matches_pi_star={summary['frac_matches_pi_star']:.3f} "
                  f"mean_lp_solves={summary['n_lp_solves']['mean']:.2f} "
                  f"mean_edges_over_n={summary['final_edges_over_n']['mean']:.2f}", flush=True)
            results[tag] = summary

    with open(os.path.join(ADAPTIVE_DIR, "all_run_summaries.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {os.path.join(ADAPTIVE_DIR, 'all_run_summaries.json')}", flush=True)


if __name__ == "__main__":
    main()
