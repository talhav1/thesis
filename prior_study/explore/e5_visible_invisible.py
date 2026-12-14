"""E5 — Visible vs invisible: how different are prior curves in the centre vs in the tail?  (prior only)

Every curve is standardised to median 0, IQR 1. The "central region" is where a
standardised probit curve has p in [0.10, 0.90] (x = Phi^-1(p) / (2z)).

Per prior draw:
  signal = max over the central region of |F_draw(x) - F_probit(x)|   (probability units)
  tail   = R95 - R95_probit, R99 - R99_probit                          (IQR units)

Questions:
  (a) what share of each prior's draws is near-indistinguishable from probit in the centre
      (signal < 0.01 / 0.02), and how far apart are their tails?
  (b) catalog curves: central signal vs tail gap.
  (c) given R95 exactly at probit, how much freedom is left in R99?
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from scipy.stats import norm
import core, config as C

N = 200_000
rng = np.random.default_rng([20261213, 105])
P0r = core.ratios(1.0, 0.0)
xg = norm.ppf(np.linspace(0.10, 0.90, 41)) / (2 * core.Z)   # central region, standardised units
Fp = norm.cdf(xg * 2 * core.Z)

def std_cdf(delta, u, x):
    """CDF of the SAS curve standardised to median 0, IQR 1 (vectorised over draws)."""
    c = core.conversions(delta, u)
    sig = 1 / c["IQR_sigma"]; mu = -sig * c["m_offset"]
    return core.sas_cdf(x[None, :], mu[:, None], sig[:, None], (delta * u)[:, None], delta[:, None])

def signal(delta, u, chunk=20_000):
    out = np.empty(len(delta))
    for i in range(0, len(delta), chunk):
        out[i:i + chunk] = np.abs(std_cdf(delta[i:i + chunk], u[i:i + chunk], xg) - Fp).max(1)
    return out

print("(a) Draws that look like probit in the centre (p 0.10-0.90), and their tails")
print(f"{'prior':7s} {'P(sig<.01)':>10s} {'P(sig<.02)':>10s}  | among sig<.02: R95-probit 90%     R99-probit 90%     | all draws: R99-probit 90%")
for name in ["P-C-P", "R", "P-Sym", "P-R-H", "P-D-P"]:
    r = core.sample_TS(N, rng, **C.PRIOR_SET[name]); d, u = r["delta"], r["u"]
    rr = core.ratios(d, u); s = signal(d, u)
    t95, t99 = rr["R95"] - P0r["R95"], rr["R99"] - P0r["R99"]
    b = s < 0.02
    q = lambda v: f"[{np.quantile(v,.05):+.2f}, {np.quantile(v,.95):+.2f}]"
    print(f"{name:7s} {np.mean(s<.01):10.3f} {np.mean(b):10.3f}  |  {q(t95[b]):18s} {q(t99[b]):18s} |  {q(t99)}")

print("\n(b) Catalog: central signal vs tail gaps (true curves, standardised)")
print(f"{'curve':15s} signal(p.10-.90)  R95 gap  R99 gap  R05 gap  R01 gap")
for name, qf, _ in C.CATALOG[1:]:
    m, iqr = qf(0.5), qf(0.75) - qf(0.25)
    # CDF of the standardised true curve on the grid, by inverting its quantile function numerically
    pp = np.linspace(1e-6, 1 - 1e-6, 200_001); xs = (qf(pp) - m) / iqr
    Ft = np.interp(xg, xs, pp)
    rr = core.ratios_from_qfun(qf)
    print(f"{name:15s} {np.abs(Ft-Fp).max():.4f}            {rr['R95']-P0r['R95']:+.2f}    {rr['R99']-P0r['R99']:+.2f}"
          f"    {rr['R05']-P0r['R05']:+.2f}    {rr['R01']-P0r['R01']:+.2f}")

print("\n(c) R95 pinned at probit (|R95 - 1.219| < 0.01): remaining range of R99 and R05")
for name in ["R", "P-D-P"]:
    r = core.sample_TS(2_000_000, rng, **C.PRIOR_SET[name]); rr = core.ratios(r["delta"], r["u"])
    k = np.abs(rr["R95"] - P0r["R95"]) < 0.01
    print(f"  {name:6s} n={k.sum():6d}  R99 90% [{np.quantile(rr['R99'][k],.05):.2f}, {np.quantile(rr['R99'][k],.95):.2f}] "
          f"(probit {P0r['R99']:.2f})   R05 90% [{np.quantile(rr['R05'][k],.05):.2f}, {np.quantile(rr['R05'][k],.95):.2f}]"
          f"   T 90% [{np.quantile(rr['T'][k],.05):.2f}, {np.quantile(rr['T'][k],.95):.2f}]")

print("\n(d) Tail gap per unit of central signal (prior draws with signal > 0.005)")
for name in ["R", "P-D-P"]:
    r = core.sample_TS(N, rng, **C.PRIOR_SET[name]); d, u = r["delta"], r["u"]
    rr = core.ratios(d, u); s = signal(d, u); k = s > 0.005
    for key in ("R95", "R99"):
        a = np.abs(rr[key] - P0r[key])[k] / s[k]
        print(f"  {name:6s} |{key} gap| / signal: median {np.median(a):5.1f}, 90% [{np.quantile(a,.05):.1f}, {np.quantile(a,.95):.1f}]  IQR per unit probability")

print("\n(e) Which single standardised quantile q_p (median 0, IQR 1) carries the most about the tail?")
print("    share of prior variance of R95 / R99 / R05 explained by q_p (binned conditional mean, 200 bins)")
def r2(xv, yv, bins=200):
    e = np.quantile(xv, np.linspace(0, 1, bins + 1)); i = np.clip(np.searchsorted(e, xv) - 1, 0, bins - 1)
    m = np.bincount(i, yv, bins) / np.maximum(np.bincount(i, None, bins), 1)
    return 1 - np.mean((yv - m[i]) ** 2) / np.var(yv)
for name in ["R", "P-D-P"]:
    r = core.sample_TS(N, rng, **C.PRIOR_SET[name]); d, u = r["delta"], r["u"]
    rr = core.ratios(d, u); c = core.conversions(d, u)
    sig = 1 / c["IQR_sigma"]; mu = -sig * c["m_offset"]
    clip = lambda v: np.clip(v, *np.quantile(v, [0.001, 0.999]))     # robust to a few huge ratios
    out = []
    for p in (0.80, 0.85, 0.90, 0.10):
        zp = core.sas_quantile(p, mu, sig, d * u, d)
        out.append(f"q{p:.2f}: {r2(zp, clip(rr['R95'])):.2f}/{r2(zp, clip(rr['R99'])):.2f}/{r2(zp, clip(rr['R05'])):.2f}")
    print(f"  {name:6s} " + "  ".join(out))
