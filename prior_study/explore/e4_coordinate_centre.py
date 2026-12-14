"""E4 — Is a prior "centred at probit" centred in quantile terms?  (prior only)

All priors below put their centre at the probit shape (delta = 1, skew 0). Question: where
is the centre of the implied tail ratios? Measured by the prior percentile of the probit
value of R95 (0.5 = centred) and the shift of the prior median of R95, in IQR units.

Coordinates (as in Step 3, shared log delta ~ N(0, s^2)):
  (log d, eps)   eps ~ N(0, s^2)      <- the design-comparison priors A/B/C (s = 0.25/0.5/1)
  (log d, eps/d) u   ~ N(0, s^2)      <- equivalent to (T, S)
  (T, H)         H ~ N(0, (s h(T0))^2), |H| < h(T) by rejection
plus the R family (log(T-2), atanh S) at width x k.

Part 2 maps the design-comparison priors A/B/C onto the Step 5 prior set (KS distance on R95,
R05) and gives the prior percentiles of the design-comparison truths (Mild, Clear).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from scipy.stats import ks_2samp
import core, config as C

N = 400_000
rng = np.random.default_rng([20261213, 104])
P95, P99 = core.ratios(1.0, 0.0)["R95"], core.ratios(1.0, 0.0)["R99"]

def draw(coord, s, n=N):
    ld = rng.normal(0, s, n); d = np.exp(ld)
    if coord == "eps":
        u = rng.normal(0, s, n) / d
    elif coord == "u":
        u = rng.normal(0, s, n)
    elif coord == "H":
        T = core.T_from_delta(d); H = rng.normal(0, s * core.H0, n)
        ok = np.abs(H) < core.h(T); d, T, H = d[ok], T[ok], H[ok]
        u = np.arctanh(H / core.h(T))
    return core.ratios(d, u)

def summary(r):
    R95, R99 = r["R95"], r["R99"]
    return dict(pct=np.mean(R95 <= P95), med95=np.median(R95) - P95, mean95=np.mean(np.minimum(R95, 1e6)) - P95,
                med99=np.median(R99) - P99, hi95=np.quantile(R95, .95), lo95=np.quantile(R95, .05))

print("Part 1 — where 'centred at probit' puts the R95 centre (probit R95 = 1.219)")
print(f"{'coords':10s} {'s':>5s}  pct(probit)  median shift  mean shift   median R99 shift   R95 90% interval")
for coord, lab in (("eps", "(logd,eps)"), ("u", "(T,S)"), ("H", "(T,H)")):
    for s in C.STEP3_S:
        m = summary(draw(coord, s))
        print(f"{lab:10s} {s:5.2f}  {m['pct']:.3f}        {m['med95']:+.3f}       {m['mean95']:+9.3f}    {m['med99']:+.3f}"
              f"            [{m['lo95']:.2f}, {m['hi95']:.2f}]")
print("R family (log(T-2), atanh S), widths x k:")
for k in (0.5, 1, 1.5, 2):
    r = core.sample_TS(N, rng, C.R["mT"], C.R["sT"] * k, 0.0, C.R["sS"] * k); r = core.ratios(r["delta"], r["u"])
    m = summary(r)
    print(f"{'R x'+str(k):10s} {'':5s}  {m['pct']:.3f}        {m['med95']:+.3f}       {m['mean95']:+9.3f}    {m['med99']:+.3f}"
          f"            [{m['lo95']:.2f}, {m['hi95']:.2f}]")

# ---------------------------------------------------------------- Part 2
print("\nPart 2 — the design-comparison priors A/B/C seen through the Step 5 prior set")
old = {p: draw("eps", s) for p, s in (("A", .25), ("B", .5), ("C", 1.0))}
new = {}
for name, pr in C.PRIOR_SET.items():
    r = core.sample_TS(N, rng, **pr); new[name] = core.ratios(r["delta"], r["u"])
for p, r in old.items():
    d = sorted(((max(ks_2samp(r["R95"][:50000], v["R95"][:50000]).statistic,
                     ks_2samp(r["R05"][:50000], v["R05"][:50000]).statistic), k) for k, v in new.items()))[:3]
    ext = np.mean((r["R95"] > 3) | (r["R05"] > 3))
    print(f"  {p}: R95 90% [{np.quantile(r['R95'],.05):.2f}, {np.quantile(r['R95'],.95):.2f}]  "
          f"R99 95th pct {np.quantile(r['R99'],.95):6.2f}  extreme {ext:.3f}  closest: "
          + ", ".join(f"{k} (KS {v:.3f})" for v, k in d))

print("\n  Prior percentile of the design-comparison truths' R95 / R05 (0.05-0.95 = inside central 90%)")
truths = {"Mild": (0.15, 0.9), "Clear": (0.6, np.exp(-0.36))}
rows = list(old.items()) + [("R", new["R"]), ("P-D-P", new["P-D-P"])]
for tn, (e, d) in truths.items():
    t = core.ratios(d, e / d)
    print(f"  {tn} (T={t['T']:.2f}, S={t['S']:+.2f}, R95={t['R95']:.2f}, R05={t['R05']:.2f}): " +
          "  ".join(f"{k} {np.mean(v['R95'] <= t['R95']):.3f}/{np.mean(v['R05'] <= t['R05']):.3f}" for k, v in rows))
