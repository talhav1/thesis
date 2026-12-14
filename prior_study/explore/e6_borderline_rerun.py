"""E6 — Rerun of the two Step 7 borderline cells (plan §7.3 #15). Prior only.

  R x Cloglog    : pct_R95 = 0.049 ± 0.0015 (class edge 0.05)
  R x Beta(5,8)  : pct_R05 = 0.244 ± 0.0030 (class edge 0.25)

Two independent methods:
  1. Monte Carlo: 5 fresh seeds x 2,000,000 draws (binomial SE per seed, pooled SE).
  2. Deterministic quadrature: P(R <= c) = E_a[ P_u(R(a, u) <= c) ], with a = log(T-2) on
     Gauss-Hermite nodes (200) and u on a fine grid (40,001 points over ±10 sd) — no randomness.
Class rule as in Step 7 (from the more extreme of the R95 and R05 percentiles).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from scipy import stats
import core, config as C
from step7_matrix import classify
from step2_catalog import catalog_table

cat = catalog_table().set_index("curve")
hp = C.PRIOR_SET["R"]
CELLS = [("Cloglog", "R95"), ("Beta(5,8)", "R05")]
NSEED, NDRAW = 5, 2_000_000

def quadrature(key, c):
    xa, wa = np.polynomial.hermite_e.hermegauss(200); wa = wa / wa.sum()
    a = hp["mT"] + hp["sT"] * xa
    u = np.linspace(hp["mS"] - 10 * hp["sS"], hp["mS"] + 10 * hp["sS"], 40_001)
    wu = stats.norm.pdf(u, hp["mS"], hp["sS"]); wu /= wu.sum()
    T = 2 + np.exp(a); d = core.delta_from_T(T)
    R = core.ratios(d[:, None], u[None, :])[key]
    return float(wa @ ((R <= c) @ wu))

print(f"{'cell':22s} {'Step 7':>14s}   {'MC 5 x 2M (pooled ± SE)':>26s}   per-seed range     quadrature   class")
for curve, key in CELLS:
    c95, c05 = cat.loc[curve, "R95"], cat.loc[curve, "R05"]
    target = cat.loc[curve, key]
    pcts, both = [], []
    for s in range(NSEED):
        rng = np.random.default_rng([C.GLOBAL_SEED, 7, 1000 + s])     # fresh streams, not the Step 7 ones
        d = core.sample_TS(NDRAW, rng, **hp); r = core.ratios(d["delta"], d["u"])
        p95, p05 = (r["R95"] <= c95).mean(), (r["R05"] <= c05).mean()
        pcts.append(p95 if key == "R95" else p05); both.append((p95, p05))
    p = np.mean(pcts); se = np.sqrt(p * (1 - p) / (NSEED * NDRAW))
    q95, q05 = quadrature("R95", c95), quadrature("R05", c05)
    q = q95 if key == "R95" else q05
    step7 = {"Cloglog": "0.0490 ± 0.0015", "Beta(5,8)": "0.2440 ± 0.0030"}[curve]
    print(f"R x {curve:18s} {step7:>14s}   {p:.4f} ± {se:.5f}            [{min(pcts):.4f}, {max(pcts):.4f}]   {q:.4f}       "
          f"{classify(q95, q05)}  (other tail: R95 {q95:.3f} / R05 {q05:.3f})")
