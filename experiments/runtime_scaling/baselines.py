"""The two exact baselines, timed, with a hard per-call timeout matching
config.PER_METHOD_TIMEOUT_SEC (10 minutes per the task spec).

1. POT ot.emd on the full dense problem -- timed via a SIGALRM wall-clock
   timeout (POT's C++ network-simplex call has no native time_limit option).
2. Full LP, same HiGHS backend as our restricted solver -- timed via scipy's
   native `options={"time_limit": ...}` (exact, not a signal-based
   approximation), by calling timed_solver._solve_restricted_lp_timed with
   mask = all True.

No training, no inference in this file -- these are exact classical
solvers, run on the same (X, Y) / cost matrix as every other method for a
given instance."""
import os
import signal
import sys
import time

import numpy as np
import ot

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(EXP_DIR))
sys.path.insert(0, REPO)

from timed_solver import _solve_restricted_lp_timed  # noqa: E402


class _TimeoutError(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _TimeoutError("SIGALRM timeout")


def _with_alarm_timeout(seconds, fn, *args, **kwargs):
    """Unix-only (signal.alarm) wall-clock timeout for a blocking call.
    Returns (result, timed_out). Note: a signal can only be delivered when
    control returns to the Python interpreter, so a single long-running C
    call could in principle overrun this slightly -- acceptable here since
    ot.emd was independently timed at well under 1s even at n=2000 (see
    INVENTORY.md), so this is a safety net, not the primary mechanism."""
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        result = fn(*args, **kwargs)
        return result, False
    except _TimeoutError:
        return None, True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def run_ot_emd(C, timeout_sec):
    """Returns dict: plan, cost, time_sec, timed_out, success."""
    n = C.shape[0]
    a = np.ones(n) / n
    b = np.ones(n) / n
    M = np.ascontiguousarray(C, dtype=np.float64)

    def call():
        t0 = time.perf_counter()
        plan, log = ot.emd(a, b, M, log=True)
        t = time.perf_counter() - t0
        return plan, log, t

    result, timed_out = _with_alarm_timeout(timeout_sec, call)
    if timed_out or result is None:
        return {"plan": None, "cost": None, "time_sec": timeout_sec, "timed_out": True, "success": False}
    plan, log, t = result
    warning = log.get("warning")
    success = warning is None
    cost = float(np.sum(plan * C))
    return {"plan": plan, "cost": cost, "time_sec": t, "timed_out": False, "success": success, "warning": warning}


def run_full_lp(C, timeout_sec):
    """Returns dict: plan, cost, time_sec, timed_out, success."""
    n = C.shape[0]
    mask = np.ones((n, n), dtype=bool)
    t0 = time.perf_counter()
    plan, u, v, success, status, message, timed_out = _solve_restricted_lp_timed(C, mask, time_limit=timeout_sec)
    t = time.perf_counter() - t0
    cost = float(np.sum(plan * C)) if success else None
    return {"plan": plan if success else None, "cost": cost, "time_sec": t, "timed_out": timed_out,
            "success": success, "status": status, "message": message}
