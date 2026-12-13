"""Collects every check of the prior study -> tables/checks.csv.

Step N checks (N >= 1) live in stepN_*.stepN_checks().

Step 0 (implementation verification), Prior_Study_Plan.md Sec. 4:
  0.1 probit values
  0.2 closed forms vs. numerical quantiles of the SAS CDF          (< 1e-8)
  0.3 inversion round trip                                          (< 1e-10)
  0.4 location-scale invariance                                     (< 1e-12)
  0.5 prior R reproduces P(T<4)=0.975, P(|S|<0.5)=0.95 within MC error

Run:  python prior_study/checks.py
"""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

import config
import core

HERE = Path(__file__).resolve().parent
STEP = 0
N_RANDOM = 1000           # random parameter sets for checks 0.2-0.4

# Parameter ranges for random checks (cover all priors' bulk and beyond)
RANGES = dict(mu=(-10, 10), sigma=(0.1, 10), delta=(0.3, 3.0), u=(-2.0, 2.0))


def random_params(rng, n):
    lo_hi = lambda k: rng.uniform(*RANGES[k], n)
    mu, sigma, delta, u = lo_hi("mu"), lo_hi("sigma"), lo_hi("delta"), lo_hi("u")
    return mu, sigma, delta * u, delta   # (mu, sigma, eps, delta)


def numerical_quantile(p, mu, sigma, eps, delta):
    """Root of F(x) = p, F = SAS CDF (independent of the closed-form Q)."""
    lo, hi = mu - sigma, mu + sigma
    while core.sas_cdf(lo, mu, sigma, eps, delta) > p:
        lo = mu - 2 * (mu - lo)
    while core.sas_cdf(hi, mu, sigma, eps, delta) < p:
        hi = mu + 2 * (hi - mu)
    return brentq(lambda x: core.sas_cdf(x, mu, sigma, eps, delta) - p, lo, hi,
                  xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=500)


def row(check, metric, value, threshold, passed, note=""):
    return dict(step=STEP, check=check, metric=metric, value=f"{value:.3e}" if isinstance(value, float) else value,
                threshold=threshold, passed="PASS" if passed else "FAIL", note=note)


# ---------------------------------------------------------------- 0.1
def check_probit():
    r = core.ratios(1.0, 0.0)
    exact = dict(T=core.T0, S=0.0, H=0.0, D=0.0,
                 R95=norm.ppf(0.95) / (2 * core.Z), R05=norm.ppf(0.95) / (2 * core.Z))
    plan = dict(T=2.412, S=0.0, H=0.0, D=0.0, R95=1.219, R05=1.219)   # values as printed in the plan
    err_exact = max(abs(r[k] - exact[k]) for k in exact)
    err_plan = max(abs(r[k] - plan[k]) for k in plan)
    return [
        row("0.1 probit", "max |closed form - exact probit value|", float(err_exact), "< 1e-12", err_exact < 1e-12,
            "T, S, H, D, R95, R05 at (eps, delta) = (0, 1)"),
        row("0.1 probit", "max |closed form - plan's 3-decimal value|", float(err_plan), "< 5e-4", err_plan < 5e-4,
            f"T={r['T']:.4f}, R95=R05={r['R95']:.4f}"),
    ]


# ---------------------------------------------------------------- 0.2
def check_closed_forms(rng):
    mu, sigma, eps, delta = random_params(rng, N_RANDOM)
    diff_keys = ["IQR", "W", "U", "L"]
    ratio_keys = ["T", "H", "S", "R95", "R05", "R99", "R01", "D"]
    err_diff, err_ratio = 0.0, 0.0
    for i in range(N_RANDOM):
        th = (mu[i], sigma[i], eps[i], delta[i])
        num = core.ratios_from_qfun(lambda p: numerical_quantile(p, *th))
        u = eps[i] / delta[i]
        cf = {**core.differences(sigma[i], delta[i], u), **core.ratios(delta[i], u)}
        err_diff = max(err_diff, max(abs(num[k] - cf[k]) / abs(cf[k]) for k in diff_keys))
        err_ratio = max(err_ratio, max(abs(num[k] - cf[k]) for k in ratio_keys))
    return [
        row("0.2 closed forms", "max relative error, IQR W U L", err_diff, "< 1e-8", err_diff < 1e-8,
            f"{N_RANDOM} random (mu,sigma,eps,delta); numerical = root of SAS CDF"),
        row("0.2 closed forms", "max abs error, T H S R95 R05 R99 R01 D", err_ratio, "< 1e-8", err_ratio < 1e-8,
            f"ranges {RANGES}"),
    ]


# ---------------------------------------------------------------- 0.3
def check_round_trip(rng):
    mu, sigma, eps, delta = random_params(rng, N_RANDOM)
    q = core.anchors(mu, sigma, eps, delta)
    mu2, sigma2, eps2, delta2 = core.params_from_anchors(*q)
    errs = dict(mu=np.abs(mu2 - mu) / sigma, sigma=np.abs(sigma2 - sigma) / sigma,
                eps=np.abs(eps2 - eps), delta=np.abs(delta2 - delta))
    worst = max(float(e.max()) for e in errs.values())
    detail = ", ".join(f"{k}={float(e.max()):.1e}" for k, e in errs.items())
    return [row("0.3 inversion round trip", "max error (mu, sigma relative to sigma)", worst, "< 1e-10",
                worst < 1e-10, detail)]


# ---------------------------------------------------------------- 0.4
def check_invariance(rng):
    mu, sigma, eps, delta = random_params(rng, N_RANDOM)
    keys = ["T", "H", "S", "R95", "R05", "R99", "R01", "D"]
    worst = 0.0
    for i in range(N_RANDOM):
        std = core.ratios_from_qfun(lambda p: core.sas_quantile(p, 0.0, 1.0, eps[i], delta[i]))
        loc = core.ratios_from_qfun(lambda p: core.sas_quantile(p, mu[i], sigma[i], eps[i], delta[i]))
        worst = max(worst, max(abs(std[k] - loc[k]) for k in keys))
    return [row("0.4 location-scale invariance", "max |ratio(mu,sigma) - ratio(0,1)|", worst, "< 1e-12",
                worst < 1e-12, "ratios computed from quantiles by definition")]


# ---------------------------------------------------------------- 0.5
def check_prior_R(rng):
    d = core.sample_TS(config.N_DRAWS, rng, **config.R)
    rows = []
    # analytic calibration (exact, no MC)
    pT = norm.cdf((np.log(2) - config.R_A) / config.R_B)
    pS = 2 * norm.cdf(np.arctanh(0.5) / config.R_C) - 1
    err_an = max(abs(pT - 0.975), abs(pS - 0.95))
    rows.append(row("0.5 prior R", "analytic |P - target| (both targets)", float(err_an), "< 1e-12", err_an < 1e-12,
                    f"a={config.R_A:.4f}, b={config.R_B:.4f}, c={config.R_C:.4f}"))
    for name, hits, target in [("P(T<4)", d["T"] < 4, 0.975), ("P(|S|<0.5)", np.abs(d["S"]) < 0.5, 0.95)]:
        est = hits.mean()
        se = np.sqrt(target * (1 - target) / config.N_DRAWS)
        z = (est - target) / se
        rows.append(row("0.5 prior R", f"MC {name} (target {target})", f"{est:.4f}", "|z| < 3",
                        abs(z) < 3, f"MC SE={se:.4f}, z={z:+.2f}, n={config.N_DRAWS}"))
    return rows


def step0_checks():
    rng = config.rng_for_step(STEP)
    return (check_probit() + check_closed_forms(rng) + check_round_trip(rng)
            + check_invariance(rng) + check_prior_R(rng))


def main():
    commit = config.provenance()
    import step1_ratios
    import step2_catalog
    import step3_coordinates
    import step4_sensitivity
    import step5_prior_set
    import step6_predictive
    import step7_matrix
    rows = (step0_checks() + step1_ratios.step1_checks() + step2_catalog.step2_checks()
            + step3_coordinates.step3_checks() + step4_sensitivity.step4_checks()
            + step5_prior_set.step5_checks() + step6_predictive.step6_checks()
            + step7_matrix.step7_checks())
    for r in rows:
        r.update(commit=commit, seed=f"[{config.GLOBAL_SEED}, {r['step']}]")
    out = HERE / "tables" / "checks.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['passed']}  {r['check']:<30} {r['metric']:<45} {r['value']:>10}  {r['threshold']:<8} {r['note']}")
    print(f"\n{sum(r['passed'] == 'PASS' for r in rows)}/{len(rows)} pass  -> {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
