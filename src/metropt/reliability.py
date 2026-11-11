"""Illustrative reliability numbers from four documented failures."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .failures import failure_table

DAY = 86400.0


def mtbf_poisson(total_days: float, n: int, conf: float = 0.95) -> dict:
    """Time-terminated observation, chi-square interval (assumes a constant failure rate)."""
    a = 1 - conf
    return {"mtbf_days": round(total_days / n, 2),
            "lower_days": round(2 * total_days / stats.chi2.ppf(1 - a / 2, 2 * n + 2), 2),
            "upper_days": round(2 * total_days / stats.chi2.ppf(a / 2, 2 * n), 2)}


def weibull_loglik(beta: float, eta: float, t: np.ndarray, cens: np.ndarray) -> float:
    z = (t / eta) ** beta
    ll_f = np.log(beta / eta) + (beta - 1) * np.log(t / eta) - z
    return float(np.sum(np.where(cens, -z, ll_f)))


def eta_hat(beta: float, t: np.ndarray, cens: np.ndarray) -> float:
    r = int((~cens).sum())
    return float((np.sum(t ** beta) / r) ** (1 / beta))


def weibull_fit(t, cens, conf: float = 0.95) -> dict:
    """Weibull MLE with right censoring; profile-likelihood interval for the shape."""
    t, cens = np.asarray(t, float), np.asarray(cens, bool)

    def prof(lb: float) -> float:
        b = math.exp(lb)
        return weibull_loglik(b, eta_hat(b, t, cens), t, cens)

    res = optimize.minimize_scalar(lambda lb: -prof(lb), bounds=(-3, 3), method="bounded")
    cut = prof(res.x) - stats.chi2.ppf(conf, 1) / 2

    def f(lb: float) -> float:
        return prof(lb) - cut

    lo = math.exp(optimize.brentq(f, -3, res.x)) if f(-3) < 0 else None
    hi = math.exp(optimize.brentq(f, res.x, 3)) if f(3) < 0 else None
    b = math.exp(res.x)
    eta = eta_hat(b, t, cens)

    def prof_eta(le: float) -> float:  # profile log-likelihood in log(eta)
        r = optimize.minimize_scalar(lambda lb: -weibull_loglik(math.exp(lb), math.exp(le), t, cens),
                                     bounds=(-3, 3), method="bounded")
        return -r.fun - cut

    le0 = math.log(eta)
    e_lo = math.exp(optimize.brentq(prof_eta, le0 - 5, le0)) if prof_eta(le0 - 5) < 0 else None
    e_hi = math.exp(optimize.brentq(prof_eta, le0, le0 + 5)) if prof_eta(le0 + 5) < 0 else None
    return {"beta": round(b, 3), "beta_lower": None if lo is None else round(lo, 3),
            "beta_upper": None if hi is None else round(hi, 3),
            "eta_days": round(eta, 2),
            "eta_lower_days": None if e_lo is None else round(e_lo, 2),
            "eta_upper_days": None if e_hi is None else round(e_hi, 2),
            "mean_days": round(eta * math.gamma(1 + 1 / b), 2)}


def run(first_ts: str, last_ts: str) -> dict:
    f = failure_table()
    t0, t1 = pd.Timestamp(first_ts), pd.Timestamp(last_ts)
    starts = list(f["start"])
    gaps = [(b - a).total_seconds() / DAY for a, b in zip(starts[:-1], starts[1:])]
    censored = (t1 - starts[-1]).total_seconds() / DAY
    total = (t1 - t0).total_seconds() / DAY
    return {
        "n_failures": len(starts),
        "observation_days": round(total, 2),
        "time_between_failure_starts_days": [round(g, 2) for g in gaps],
        "right_censored_after_last_failure_days": round(censored, 2),
        "mtbf_constant_rate": mtbf_poisson(total, len(starts)),
        "weibull_renewal": weibull_fit(gaps + [censored], [False] * len(gaps) + [True]),
        "caveat": "4 failures on one unit; intervals are wide and the model choice dominates.",
    }
