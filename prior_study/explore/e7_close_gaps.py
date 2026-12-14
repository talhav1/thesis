"""E7 — Close the open gaps of plan §7.6 (prior only; no data, likelihood or posterior).

  (a) Lower-tail representability: anchor-matched SAS gap at q0.05 / q0.01 (Step 2 proposal),
      for the catalog, the supplementary curves and the family paths.
  (b) R-wide-S = R with the S sd x 2.5 (plan §7.2 #6) through Steps 5–7:
      interpretation row, extreme share, mass beyond ±6 IQR, matrix row.
  (c) Supplementary catalog columns in the Step 7 matrix: Gamma(2), Weibull(1.5),
      InvGauss(1), t3 (plan §7.2 #11) and Beta(2,5) (the wrong-model truth in Felix's thesis).
  (d) Scale conversion for the supplementary curves (Step 8 table), incl. Beta(2,5).

Step 7 rows reuse the exact Step 7 draws (config.rng_for_step(7)), so the supplementary
columns are on the same footing as the committed matrix. R-wide-S gets its own stream
[GLOBAL_SEED, 107]. 20,000 draws per prior (plan convention), binomial / bootstrap SE.

Run:  python prior_study/explore/e7_close_gaps.py   (writes explore/e7_output.txt and explore/e7_*.csv)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

import core, config as C
from step2_catalog import summarize, FAMILIES
from step5_prior_set import prior_table, interpretation, KEYS
from step7_matrix import all_samples as step7_samples, classify

HERE = Path(__file__).resolve().parent
OUT = []
def say(s=""):
    print(s); OUT.append(s)

SUPP = [
    ("Gamma(2)",     stats.gamma(2).ppf),
    ("Weibull(1.5)", stats.weibull_min(1.5).ppf),
    ("InvGauss(1)",  stats.invgauss(1).ppf),
    ("t3",           stats.t(3).ppf),
    ("Beta(2,5)",    stats.beta(2, 5).ppf),
]
CURVES = [(n, q) for n, q, _ in C.CATALOG] + SUPP


def lower_gaps(qfun):
    """Anchor-matched SAS (Sec. 3.4) minus truth at 0.05 / 0.01, in IQR units.
    Sign convention as Step 2: negative = SAS quantile below the truth. For the lower tail a
    positive gap means SAS puts q0.05 / q0.01 too close to the median (tail too short)."""
    q = [qfun(p) for p in core.anchor_levels()]
    mu, sigma, eps, delta = core.params_from_anchors(*q)
    iqr = q[3] - q[1]
    g = lambda p: (core.sas_quantile(p, mu, sigma, eps, delta) - qfun(p)) / iqr
    return g(0.05), g(0.01)


# ---------------------------------------------------------------- (a) lower-tail gaps
say("E7(a) — anchor-matched SAS gap, IQR units (SAS − truth). Upper: negative = SAS tail too short.")
say("        Lower: positive = SAS tail too short.")
say(f"{'curve':16s} {'T':>6s} {'S':>6s} {'gap.95':>7s} {'gap.99':>7s} {'gap.05':>7s} {'gap.01':>7s}")
rows_a = []
for n, q in CURVES:
    s = summarize(q); g05, g01 = lower_gaps(q)
    rows_a.append(dict(curve=n, T=s["T"], S=s["S"], gap95=s["gap95"], gap99=s["gap99"], gap05=g05, gap01=g01))
    say(f"{n:16s} {s['T']:6.3f} {s['S']:+6.3f} {s['gap95']:+7.3f} {s['gap99']:+7.3f} {g05:+7.3f} {g01:+7.3f}")
path_rows = []
for fam, grid in C.FAMILY_PATHS.items():
    for v in grid:
        q = FAMILIES[fam][1](v); s = summarize(q); g05, g01 = lower_gaps(q)
        path_rows.append(dict(family=fam, param=v, gap95=s["gap95"], gap99=s["gap99"], gap05=g05, gap01=g01))
pr = pd.DataFrame(path_rows)
say("Family paths, worst |gap| per tail level:")
for fam, d in pr.groupby("family"):
    worst = {k: d.loc[d[k].abs().idxmax()] for k in ("gap95", "gap99", "gap05", "gap01")}
    say("  " + fam + ": " + ", ".join(f"{k} {w[k]:+.3f} (param {w['param']:.2f})" for k, w in worst.items()))
pd.DataFrame(rows_a).to_csv(HERE / "e7_gaps.csv", index=False)
pr.to_csv(HERE / "e7_gaps_paths.csv", index=False)

# ---------------------------------------------------------------- (b) R-wide-S through Steps 5–7
RWS = dict(mT=C.R_A, sT=C.R_B, mS=0.0, sS=2.5 * C.R_C)
rng = np.random.default_rng([C.GLOBAL_SEED, 107])
d = core.sample_TS(C.N_DRAWS, rng, **RWS)
d.update(core.ratios(d["delta"], d["u"]))
say()
say(f"E7(b) — R-wide-S: log(T−2) ~ N({RWS['mT']:.4f}, {RWS['sT']:.4f}²), atanh S ~ N(0, {RWS['sS']:.4f}²)")
say(f"  P(|S| < 0.5) exact = {2*stats.norm.cdf(np.arctanh(0.5)/RWS['sS'])-1:.3f}")
brng = np.random.default_rng([C.GLOBAL_SEED, 107, 999])
row = dict(id="R-wide-S")
for k in KEYS:
    x = d[k]; QS = [0.05, 0.5, 0.95]
    est = np.quantile(x, QS)
    boot = np.array([np.quantile(x[brng.integers(0, len(x), len(x))], QS) for _ in range(200)])
    for p, e, s_ in zip(QS, est, boot.std(axis=0, ddof=1)):
        row[f"{k}_q{int(p*100):02d}"], row[f"{k}_q{int(p*100):02d}_se"] = e, s_
row["interpretation"] = interpretation(row)
say("  Step 5: " + row["interpretation"])
say(f"  S 90%: {row['S_q05']:+.2f} to {row['S_q95']:+.2f};  T 90%: {row['T_q05']:.2f}–{row['T_q95']:.2f}")
n = C.N_DRAWS
ext = (d["R95"] > 3) | (d["R05"] > 3)
se = lambda p: np.sqrt(max(p * (1 - p), 1 / n) / n)
for lab, hit in [("extreme", ext), ("R95>3", d["R95"] > 3), ("R05>3", d["R05"] > 3)]:
    say(f"  Step 6: share {lab} = {hit.mean():.4f} ± {se(hit.mean()):.4f}")
# mass beyond ±6 IQR from the median (as reported for P-D-P in Step 6)
m = np.sinh(d["u"]); iqr = 2 * np.cosh(d["u"]) * np.sinh(core.B / d["delta"])
tail = (1 - core.sas_cdf(m + 6 * iqr, 0, 1, d["eps"], d["delta"])) + core.sas_cdf(m - 6 * iqr, 0, 1, d["eps"], d["delta"])
say(f"  Step 6: draws with >5% mass beyond ±6 IQR = {(tail > 0.05).mean():.4f}; >1% = {(tail > 0.01).mean():.4f}")
step6_rws = dict(id="R-wide-S", share_extreme=ext.mean(), share_R95_gt3=(d["R95"] > 3).mean(),
                 share_R05_gt3=(d["R05"] > 3).mean(), mass6_gt5=(tail > 0.05).mean())

# ---------------------------------------------------------------- (b)+(c) matrix rows / columns
S7 = step7_samples()
S7["R-wide-S"] = d
PRIORS = {**C.PRIOR_SET, "R-wide-S": RWS}
cat = {n: summarize(q) for n, q in CURVES}
mrows = []
for pid, hp in PRIORS.items():
    s = S7[pid]
    for cname, _ in CURVES:
        c = cat[cname]
        p95, p05 = (s["R95"] <= c["R95"]).mean(), (s["R05"] <= c["R05"]).mean()
        se95, se05 = se(p95), se(p05)
        cls = classify(p95, p05)
        alts = {classify(a, b) for a in (p95 - 2*se95, p95, p95 + 2*se95) for b in (p05 - 2*se05, p05, p05 + 2*se05)}
        mrows.append(dict(prior=pid, curve=cname, supplementary=cname in dict(SUPP),
                          curve_R95=c["R95"], curve_R05=c["R05"], pct_R95=p95, pct_R95_se=se95,
                          pct_R05=p05, pct_R05_se=se05, cls=cls, borderline=len(alts) > 1))
M = pd.DataFrame(mrows)
M.to_csv(HERE / "e7_matrix.csv", index=False)
short = {"central 50%": "50", "central 90%": "90", "outside": "out"}
say()
say("E7(c) — Step 7 classes (from the more extreme of the R95/R05 percentiles); * = borderline (±2 SE)")
names = [n for n, _ in CURVES]
say(f"{'prior':9s} " + " ".join(f"{n[:9]:>9s}" for n in names))
for pid in PRIORS:
    r = M[M.prior == pid].set_index("curve")
    say(f"{pid:9s} " + " ".join(f"{short[r.loc[n,'cls']] + ('*' if r.loc[n,'borderline'] else ''):>9s}" for n in names))
say("Curve values: " + "; ".join(f"{n} R95 {cat[n]['R95']:.3f} R05 {cat[n]['R05']:.3f}" for n, _ in SUPP))
nonnormal = [n for n in names if n != "Probit"]
say("Non-normal curves outside the central 90% (main 7 | supplementary 5):")
for pid in PRIORS:
    r = M[M.prior == pid]
    a = ((r.cls == "outside") & ~r.supplementary & (r.curve != "Probit")).sum()
    b = ((r.cls == "outside") & r.supplementary).sum()
    say(f"  {pid:9s} {a} | {b}")

# ---------------------------------------------------------------- (d) conversion for supplementary curves
say()
say("E7(d) — scale conversion (anchor-matched SAS), as in tables/step8_catalog_conversion.csv")
say(f"{'curve':14s} {'IQR/σ':>7s} {'σ/(IQR/2z)':>11s} {'(m−μ)/IQR':>10s} {'IQR/(2z·SD)':>12s}")
for n, q in SUPP:
    qq = [q(p) for p in core.anchor_levels()]
    mu, sigma, eps, delta = core.params_from_anchors(*qq)
    iqr = qq[3] - qq[1]
    dist = {"Gamma(2)": stats.gamma(2), "Weibull(1.5)": stats.weibull_min(1.5), "InvGauss(1)": stats.invgauss(1),
            "t3": stats.t(3), "Beta(2,5)": stats.beta(2, 5)}[n]
    sd = dist.std()
    say(f"{n:14s} {iqr/sigma:7.3f} {sigma/(iqr/(2*core.Z)):11.3f} {(qq[2]-mu)/iqr:+10.3f} {iqr/(2*core.Z*sd):12.3f}")

# Felix's Beta(2,5): probit with sigma = SD (his scaling) vs. the true tail quantiles
b = stats.beta(2, 5); mb, sb = b.mean(), b.std()
say()
say("Felix's wrong-model truth, Beta(2,5) scaled to mean 1000, SD 50 (his §5.2):")
for p in (0.01, 0.05, 0.95, 0.99):
    true = 1000 + 50 * (b.ppf(p) - mb) / sb
    prob = 1000 + 50 * stats.norm.ppf(p)
    say(f"  q{p:.2f}: true {true:7.1f}  probit(μ=1000, σ=50) {prob:7.1f}  diff {prob-true:+6.1f}")

(HERE / "e7_output.txt").write_text("\n".join(OUT) + "\n")
pd.DataFrame([row]).to_csv(HERE / "e7_rws_step5.csv", index=False)
pd.DataFrame([step6_rws]).to_csv(HERE / "e7_rws_step6.csv", index=False)
