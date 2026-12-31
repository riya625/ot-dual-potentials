"""Step 3 (full run): eval_adaptive_local.adaptive_solve_local, both
variants (unmatched_growth, hall_set_growth), across the SAME task list as
adaptive_results_sparse/ (build_tasks/make_tag imported directly from
adaptive_results.run_adaptive_full, so all three result sets -- big-M,
sparse-doubling, local-repair -- line up tag-for-tag): every main-table
run (RESULTS_INDEX.csv, in_main_table=y), both checkpoint types where
available, k0 in {2, 5, 10}, u*-oracle and cost-only per dimension, all 600
test instances per task.

No training, no inference -- same score sources as before (saved
reduced_costs_test{,_bestval}.npz, C itself, or r_ustar as the oracle's
starting score only).

Writes, as each (variant, dim, label, checkpoint, k0) task finishes (so
partial results survive a crash):
  adaptive_results_local/per_instance/<variant>/<tag>.csv
  adaptive_results_local/per_run/<variant>/<tag>.json
and, at the end, adaptive_results_local/all_run_summaries.json (keyed by
"<variant>/<tag>")."""
import csv
import json
import multiprocessing as mp
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(LOCAL_DIR)
os.chdir(REPO)
sys.path.insert(0, REPO)

import numpy as np

from adaptive_results.run_adaptive_full import build_tasks, make_tag
from analysis.run_analysis import MAIN_TABLE
from eval_adaptive_local import VARIANTS, adaptive_solve_local
from run_loss_study import NormalizedPairDataset

CORRECTNESS_REL_TOL = 1e-6
PER_INSTANCE_DIR = os.path.join(LOCAL_DIR, "per_instance")
PER_RUN_DIR = os.path.join(LOCAL_DIR, "per_run")
for v in VARIANTS:
    os.makedirs(os.path.join(PER_INSTANCE_DIR, v), exist_ok=True)
    os.makedirs(os.path.join(PER_RUN_DIR, v), exist_ok=True)

_TEST_DATA_CACHE = {}


def _get_test_data(dim):
    if dim not in _TEST_DATA_CACHE:
        ds = NormalizedPairDataset(MAIN_TABLE[dim]["test_path"])
        _TEST_DATA_CACHE[dim] = (ds.C.numpy(), ds.u_star.numpy(), ds.pi_star)
    return _TEST_DATA_CACHE[dim]


def build_full_tasks():
    base_tasks = build_tasks()
    return [(variant, *task) for variant in VARIANTS for task in base_tasks]


def run_one_task(full_task):
    variant, dim, method, label, checkpoint, score_source, k0 = full_task
    C_all, u_star_all, pi_star_all = _get_test_data(dim)
    n_instances = C_all.shape[0]

    if score_source == "C":
        score_all = C_all
    elif score_source == "r_ustar":
        from analysis.run_analysis import reduced_costs_path
        rc_path = reduced_costs_path(dim, MAIN_TABLE[dim]["baseline"][0], "last_epoch")
        score_all = np.load(rc_path)["r_ustar"]
    else:
        from analysis.run_analysis import reduced_costs_path
        rc_path = reduced_costs_path(dim, label, checkpoint)
        score_all = np.load(rc_path)[score_source]

    records = []
    for idx in range(n_instances):
        C = C_all[idx]
        pi_star = pi_star_all[idx]
        res = adaptive_solve_local(C, score_all[idx], k0, variant, k_step=1)
        plan = res["plan"]
        true_support = pi_star > 1e-8
        plan_support = (plan > 1e-9) if plan is not None else np.zeros_like(true_support)
        support_match = bool(np.array_equal(plan_support, true_support))
        cost_plan = float(np.sum(plan * C)) if plan is not None else None
        cost_star = float(np.sum(pi_star * C))
        rel_diff = (abs(cost_plan - cost_star) / max(cost_star, 1e-12)) if cost_plan is not None else None
        cost_match = (rel_diff <= CORRECTNESS_REL_TOL) if rel_diff is not None else False
        matches_pi_star = support_match and cost_match
        records.append({
            "idx": idx, "k0": k0, "variant": variant,
            "n_lp_solves": res["n_lp_solves"], "column_rounds": res["column_rounds"],
            "final_edges": res["final_edges"], "final_edges_over_n": res["final_edges_over_n"],
            "edges_added_total": res["edges_added_total"], "most_negative_r_seen": res["most_negative_r_seen"],
            "capped": res["capped"], "solver_failed": res["solver_failed"],
            "starting_n_components": res["starting_n_components"], "starting_disconnected": res["starting_disconnected"],
            "n_m_scale_rounds": res["n_m_scale_rounds"], "edges_added_in_m_scale_rounds": res["edges_added_in_m_scale_rounds"],
            "n_wasted_rounds": res["n_wasted_rounds"], "any_solve_not_optimal": res["any_solve_not_optimal"],
            "support_match": support_match, "cost_match": cost_match, "rel_cost_diff": rel_diff,
            "matches_pi_star": matches_pi_star,
            "n_edges_added_used_in_final_support": res["n_edges_added_used_in_final_support"],
            "frac_added_edges_used": res["frac_added_edges_used"],
            "repair_steps": res["repair_steps"], "edges_added_repair": res["edges_added_repair"],
            "n_matching_calls": res["n_matching_calls"], "repair_capped": res["repair_capped"],
            "repair_fallback_full_graph": res["repair_fallback_full_graph"],
            "edges_after_repair": res["edges_after_repair"], "edges_after_repair_over_n": res["edges_after_repair_over_n"],
            "wall_time_sec": res["wall_time_sec"],
        })

    tag = make_tag(dim, label, checkpoint, k0)
    csv_path = os.path.join(PER_INSTANCE_DIR, variant, f"{tag}.csv")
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

    added_used_vals = [r["frac_added_edges_used"] for r in records if r["frac_added_edges_used"] is not None]

    summary = {
        "variant": variant, "dim": dim, "method": method, "label": label, "checkpoint": checkpoint,
        "score_source": score_source, "k0": k0, "n_instances": n_instances,
        "frac_certified": float(np.mean([not r["capped"] for r in records])),
        "frac_solver_failed": float(np.mean([r["solver_failed"] for r in records])),
        "frac_matches_pi_star": float(np.mean([r["matches_pi_star"] for r in records])),
        "frac_support_match": float(np.mean([r["support_match"] for r in records])),
        "frac_cost_match": float(np.mean([r["cost_match"] for r in records])),
        "n_any_solve_not_optimal": int(sum(r["any_solve_not_optimal"] for r in records)),
        "frac_starting_disconnected": float(np.mean([r["starting_disconnected"] for r in records])),
        "n_lp_solves": agg("n_lp_solves"), "column_rounds": agg("column_rounds"),
        "final_edges_over_n": agg("final_edges_over_n"),
        "edges_added_total": agg("edges_added_total"),
        "total_m_scale_rounds": int(sum(r["n_m_scale_rounds"] for r in records)),
        "total_edges_added_in_m_scale_rounds": int(sum(r["edges_added_in_m_scale_rounds"] for r in records)),
        "total_wasted_rounds": int(sum(r["n_wasted_rounds"] for r in records)),
        "starting_n_components": agg("starting_n_components"),
        "mean_frac_added_edges_used": float(np.mean(added_used_vals)) if added_used_vals else None,
        "n_instances_with_edges_added": len(added_used_vals),
        "total_edges_added_used_in_final_support": int(sum(r["n_edges_added_used_in_final_support"] for r in records)),
        "repair_steps": agg("repair_steps"), "edges_added_repair": agg("edges_added_repair"),
        "n_matching_calls": agg("n_matching_calls"),
        "frac_repair_capped": float(np.mean([r["repair_capped"] for r in records])),
        "frac_repair_fallback_full_graph": float(np.mean([r["repair_fallback_full_graph"] for r in records])),
        "edges_after_repair_over_n": agg("edges_after_repair_over_n"),
        "wall_time_sec": agg("wall_time_sec"),
    }
    json_path = os.path.join(PER_RUN_DIR, variant, f"{tag}.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    return f"{variant}/{tag}", summary


def main():
    tasks = build_full_tasks()
    print(f"{len(tasks)} tasks to run (2 variants x {len(tasks) // 2} base tasks)", flush=True)
    n_workers = min(8, mp.cpu_count())
    results = {}
    with mp.Pool(n_workers) as pool:
        for key, summary in pool.imap_unordered(run_one_task, tasks):
            print(f"done {key}: frac_certified={summary['frac_certified']:.3f} "
                  f"frac_matches_pi_star={summary['frac_matches_pi_star']:.3f} "
                  f"frac_solver_failed={summary['frac_solver_failed']:.3f} "
                  f"mean_lp_solves={summary['n_lp_solves']['mean']:.2f} "
                  f"mean_edges_over_n={summary['final_edges_over_n']['mean']:.2f} "
                  f"mean_repair_steps={summary['repair_steps']['mean']:.2f}", flush=True)
            results[key] = summary

    with open(os.path.join(LOCAL_DIR, "all_run_summaries.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {os.path.join(LOCAL_DIR, 'all_run_summaries.json')}", flush=True)


if __name__ == "__main__":
    main()
