"""Config for the POT-sparse-backend rerun of the runtime-scaling comparison.
Reuses experiments/runtime_scaling/'s instances and its HiGHS-backend /
full-LP results (read-only, never rerun) -- only the restricted-problem
backend for OUR solver changes (HiGHS LP -> POT sparse ot.emd), plus a fresh
rerun of dense ot.emd in this same session for fair timing."""
import os
import sys

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(EXP_DIR))
sys.path.insert(0, REPO)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

OLD_EXP_DIR = os.path.join(REPO, "experiments", "runtime_scaling")  # read-only reuse: data/, results/per_instance.csv

RESULTS_DIR = os.path.join(EXP_DIR, "results")
PLOTS_DIR = os.path.join(EXP_DIR, "plots")
LOGS_DIR = os.path.join(EXP_DIR, "logs")
for d in (RESULTS_DIR, PLOTS_DIR, LOGS_DIR):
    os.makedirs(d, exist_ok=True)

# ----------------------------------------------------------------- sizes (identical to experiments/runtime_scaling/)

N_VALUES = [100, 500, 1000, 2000]
N_INSTANCES = {100: 600, 500: 100, 1000: 100, 2000: 100}
NEW_INSTANCE_SEED = {n: 10000 + n for n in (500, 1000, 2000)}  # provenance only -- data is reused, not regenerated

SEPARATION_SCALE = 1.0

# ----------------------------------------------------------------- model / solver

RANKING_SEPARATION_LABEL = "sep_1.0"
RANKING_RUN_LABEL = "A1_T0.03_seed0"
RANKING_DISPATCH_LABEL = "A1"
RANKING_T = 0.03
EXISTING_TEST_PATH = os.path.join(REPO, "data", "test.npz")

SOLVER_VARIANT = "hall_set_growth"
K0 = 2
ROUND_CAP = 50
REPAIR_CAP = 200

CORRECTNESS_REL_TOL = 1e-6

# ----------------------------------------------------------------- timeouts

PER_METHOD_TIMEOUT_SEC = 600.0
METHODS = ["our_pot_sparse", "ot_emd", "our_highs_reused", "full_lp_highs_reused"]

# ----------------------------------------------------------------- checks (before sweep)

CHECKS_N = 100
CHECKS_N_INSTANCES = 600  # all of n=100's test set, per the task spec

# ----------------------------------------------------------------- resumable outputs

PER_INSTANCE_CSV = os.path.join(RESULTS_DIR, "per_instance.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "summary.csv")
SUMMARY_JSON = os.path.join(RESULTS_DIR, "summary.json")
PROGRESS_LOG = os.path.join(LOGS_DIR, "progress.log")
CHECKS_MD = os.path.join(EXP_DIR, "CHECKS.md")

OLD_DATA_DIR = os.path.join(OLD_EXP_DIR, "data")
OLD_PER_INSTANCE_CSV = os.path.join(OLD_EXP_DIR, "results", "per_instance.csv")
