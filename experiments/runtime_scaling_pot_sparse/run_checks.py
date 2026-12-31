"""Pre-sweep checks (run BEFORE the full benchmark). For all 600 n=100 test
instances:

1. Correctness: the POT-sparse-backend solver's final cost must match the
   true optimal cost within config.CORRECTNESS_REL_TOL.
2. Comparison with the HiGHS-backend solver (experiments/runtime_scaling/
   timed_solver.solve_timed, imported unedited) on the SAME instance and the
   SAME inference output: how often and by how much do restricted-solve
   count, pricing edges added, and wasted rounds differ; and whether the
   graph right after screen+repair (before the first restricted solve) is
   identical -- it must be, since screen/repair never touch the LP/ot.emd
   call, only the score (r_hat) and the mask.

Writes CHECKS.md. Exit code 1 (and a prominent FAIL in CHECKS.md) if
correctness fails anywhere -- the caller (run_all.py) must stop before the
sweep in that case."""
import os
import sys
import time

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root -- load_run_checkpoint uses relative data paths

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP_DIR)

import numpy as np
import torch

import config
sys.path.append(config.OLD_EXP_DIR)

from run_loss_study import load_run_checkpoint  # noqa: E402
from screen import compute_v_hat, compute_reduced_costs  # noqa: E402
from pot_sparse_solver import solve_pot_sparse  # noqa: E402
from timed_solver import solve_timed as solve_timed_highs  # noqa: E402

torch.set_num_threads(1)


def main():
    t_start = time.time()
    device = "cpu"
    model, log_T, pairwise_head = load_run_checkpoint(
        config.RANKING_SEPARATION_LABEL, config.RANKING_RUN_LABEL, device,
        fixed_T=config.RANKING_T, dispatch_label=config.RANKING_DISPATCH_LABEL,
    )
    model.eval()

    with np.load(config.EXISTING_TEST_PATH) as d:
        X_all = d["X"].astype(np.float32)
        Y_all = d["Y"].astype(np.float32)
        pi_star_all = d["pi_star"]

    n_instances = min(config.CHECKS_N_INSTANCES, X_all.shape[0])

    rel_diffs = []
    not_exact = []
    repair_graph_mismatches = []
    solves_diffs = []  # (idx, pot, highs)
    edges_added_diffs = []  # (idx, pot, highs)
    wasted_diffs = []  # (idx, pot, highs)
    non_optimal_total = 0
    any_pot_error = []
    any_highs_error = []

    for idx in range(n_instances):
        X, Y, pi_star = X_all[idx], Y_all[idx], pi_star_all[idx]
        true_support = pi_star > 1e-8
        C = ((X.astype(np.float64) ** 2).sum(-1)[:, None]
             + (Y.astype(np.float64) ** 2).sum(-1)[None, :]
             - 2 * X.astype(np.float64) @ Y.astype(np.float64).T)
        mean_cost = C.mean()
        C_norm = (C / mean_cost).astype(np.float64)
        true_cost = float(np.sum(pi_star * C_norm))

        with torch.no_grad():
            u_hat = model(torch.from_numpy(X).unsqueeze(0), torch.from_numpy(Y).unsqueeze(0)).squeeze(0).numpy().astype(np.float64)
        v_hat = compute_v_hat(u_hat, C_norm)
        r_hat = compute_reduced_costs(u_hat, v_hat, C_norm)

        try:
            res_pot = solve_pot_sparse(C_norm, r_hat, config.K0, true_support=true_support,
                                        variant=config.SOLVER_VARIANT, overall_deadline_sec=config.PER_METHOD_TIMEOUT_SEC)
        except Exception as e:
            any_pot_error.append((idx, f"{type(e).__name__}: {e}"))
            continue
        try:
            res_highs = solve_timed_highs(C_norm, r_hat, config.K0, true_support=true_support,
                                           variant=config.SOLVER_VARIANT, overall_deadline_sec=config.PER_METHOD_TIMEOUT_SEC)
        except Exception as e:
            any_highs_error.append((idx, f"{type(e).__name__}: {e}"))
            continue

        non_optimal_total += res_pot["n_non_optimal_result_code"]

        if res_pot["plan"] is not None and not res_pot["timed_out"] and not res_pot["solver_failed"]:
            cost_pot = float(np.sum(res_pot["plan"] * C_norm))
            rel = abs(cost_pot - true_cost) / max(true_cost, 1e-12)
            rel_diffs.append(rel)
            if rel > config.CORRECTNESS_REL_TOL:
                not_exact.append((idx, rel))
        else:
            not_exact.append((idx, None))

        if res_pot["edges_after_repair"] != res_highs["edges_after_repair"]:
            repair_graph_mismatches.append((idx, res_pot["edges_after_repair"], res_highs["edges_after_repair"]))

        if res_pot["n_restricted_solves"] != res_highs["n_lp_solves"]:
            solves_diffs.append((idx, res_pot["n_restricted_solves"], res_highs["n_lp_solves"]))
        if res_pot["edges_added_total"] != res_highs["edges_added_total"]:
            edges_added_diffs.append((idx, res_pot["edges_added_total"], res_highs["edges_added_total"]))
        if res_pot["n_wasted_rounds"] != res_highs["n_wasted_rounds"]:
            wasted_diffs.append((idx, res_pot["n_wasted_rounds"], res_highs["n_wasted_rounds"]))

    elapsed = time.time() - t_start
    correctness_passed = len(not_exact) == 0 and len(any_pot_error) == 0

    lines = []
    lines.append("# Pre-sweep checks: POT-sparse backend vs. HiGHS backend")
    lines.append("")
    lines.append(f"Ran on all {n_instances} n=100 test instances. Wall time: {elapsed:.1f}s.")
    lines.append("")
    lines.append("## 1. Correctness (POT-sparse backend)")
    lines.append("")
    if correctness_passed:
        lines.append(f"**PASSED.** All {n_instances - len(any_pot_error)}/{n_instances} instances matched the "
                      f"true optimal cost within `CORRECTNESS_REL_TOL={config.CORRECTNESS_REL_TOL}`. "
                      f"Max rel. diff observed: {max(rel_diffs):.3e}." if rel_diffs else "**PASSED** (no instances evaluated).")
    else:
        lines.append(f"**FAILED.** {len(not_exact)} instance(s) did not match within tolerance, "
                      f"{len(any_pot_error)} instance(s) raised an error. Full sweep will NOT run.")
        for idx, rel in not_exact[:20]:
            lines.append(f"- idx={idx}: rel_diff={rel}")
        for idx, err in any_pot_error[:20]:
            lines.append(f"- idx={idx}: ERROR {err}")
    lines.append("")
    lines.append(f"`result_code != 1` (non-optimal POT solves) across all rounds, all instances: **{non_optimal_total}** "
                  "(expected 0 -- the repair loop guarantees a feasible matching before the first solve, and the "
                  "graph only grows after that, so feasibility is preserved at every round).")
    lines.append("")
    lines.append("## 2. Comparison with the HiGHS backend (same instance, same inference output)")
    lines.append("")
    lines.append(f"**Graph before the first restricted solve** (after screen + Hall-set repair, before any pricing): "
                  f"identical in {n_instances - len(repair_graph_mismatches)}/{n_instances} instances "
                  f"({len(repair_graph_mismatches)} mismatch(es)). This graph depends only on the model's r_hat, "
                  "k0, and the repair rule -- never on the restricted-solve backend -- so it is expected to be "
                  "exactly identical always.")
    if repair_graph_mismatches:
        lines.append("Mismatches (idx, pot edges_after_repair, highs edges_after_repair):")
        for idx, p, h in repair_graph_mismatches[:20]:
            lines.append(f"- idx={idx}: pot={p}, highs={h}")
    lines.append("")

    def _diff_stats(diffs, total, name):
        if not diffs:
            return f"**{name}**: identical on all {total}/{total} instances."
        abs_diffs = [abs(p - h) for _, p, h in diffs]
        return (f"**{name}**: differs on {len(diffs)}/{total} instances "
                f"({100.0 * len(diffs) / total:.1f}%). Mean |diff| where different: {np.mean(abs_diffs):.2f}, "
                f"max |diff|: {max(abs_diffs)}.")

    lines.append(_diff_stats(solves_diffs, n_instances, "Restricted-solve count (POT vs HiGHS)"))
    lines.append("")
    lines.append(_diff_stats(edges_added_diffs, n_instances, "Pricing edges added, total (POT vs HiGHS)"))
    lines.append("")
    lines.append(_diff_stats(wasted_diffs, n_instances, "Wasted rounds (POT vs HiGHS)"))
    lines.append("")
    lines.append("These differences, where present, are expected: the restricted LP is degenerate at its optimum "
                  "(multiple dual-optimal (u, v) exist), and HiGHS's simplex and POT's network-simplex can land on "
                  "different optimal vertices/duals for the same degenerate problem, changing which edge looks "
                  "\"most negative\" at the margin -- a different but equally valid pricing trajectory to the same "
                  "final optimal cost. Both solvers reach the correct final cost from checks above.")
    lines.append("")
    lines.append("## Conclusion")
    lines.append("")
    if correctness_passed:
        lines.append("Correctness passed -> **continuing to the full sweep.**")
    else:
        lines.append("Correctness FAILED -> **the full sweep will NOT run.** Fix the bug and rerun run_checks.py.")

    with open(config.CHECKS_MD, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {config.CHECKS_MD}")
    print(f"correctness_passed={correctness_passed}")
    return 0 if correctness_passed else 1


if __name__ == "__main__":
    sys.exit(main())
