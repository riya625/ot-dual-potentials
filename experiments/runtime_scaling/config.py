"""Config for the runtime-scaling comparison. Every setting and seed used by
the unattended run lives here. See INVENTORY.md for how each choice was
derived/justified."""
import os
import sys

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(EXP_DIR))
sys.path.insert(0, REPO)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

DATA_DIR = os.path.join(EXP_DIR, "data")
RESULTS_DIR = os.path.join(EXP_DIR, "results")
PLOTS_DIR = os.path.join(EXP_DIR, "plots")
LOGS_DIR = os.path.join(EXP_DIR, "logs")
for d in (DATA_DIR, RESULTS_DIR, PLOTS_DIR, LOGS_DIR):
    os.makedirs(d, exist_ok=True)

# ----------------------------------------------------------------- sizes

N_VALUES = [100, 500, 1000, 2000]
N_INSTANCES = {100: 600, 500: 100, 1000: 100, 2000: 100}  # n=100 reuses the existing 600-instance test set
NEW_INSTANCE_SEED = {n: 10000 + n for n in (500, 1000, 2000)}  # judgment call, see INVENTORY.md

# ----------------------------------------------------------------- GMM (same as the dim-5 test set)

SEPARATION_SCALE = 1.0  # reproduces data_generation._BASE_MEANS exactly -- same as data/test.npz's generation

# ----------------------------------------------------------------- model / solver

RANKING_SEPARATION_LABEL = "sep_1.0"
RANKING_RUN_LABEL = "A1_T0.03_seed0"
RANKING_DISPATCH_LABEL = "A1"
RANKING_T = 0.03
EXISTING_TEST_PATH = os.path.join(REPO, "data", "test.npz")
EXISTING_REDUCED_COSTS_PATH = os.path.join(
    REPO, "results_loss_study", RANKING_SEPARATION_LABEL, RANKING_RUN_LABEL, "reduced_costs_test.npz",
)

SOLVER_VARIANT = "hall_set_growth"
K0 = 2
ROUND_CAP = 50     # eval_adaptive_logged.ROUND_CAP, unchanged
REPAIR_CAP = 200   # eval_adaptive_local.REPAIR_CAP, unchanged

CORRECTNESS_REL_TOL = 1e-6  # same as every other correctness check in this project

# ----------------------------------------------------------------- timeouts

PER_METHOD_TIMEOUT_SEC = 600.0  # 10 minutes, per the task spec
METHODS = ["our_solver", "ot_emd", "full_lp"]

# ----------------------------------------------------------------- smoke test

SMOKE_N_INSTANCES = 5

PER_INSTANCE_CSV = os.path.join(RESULTS_DIR, "per_instance.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "summary.csv")
SUMMARY_JSON = os.path.join(RESULTS_DIR, "summary.json")
PROGRESS_LOG = os.path.join(LOGS_DIR, "progress.log")
