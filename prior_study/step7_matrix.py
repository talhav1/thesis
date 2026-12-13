"""Step 7 — Standard distributions under each prior (RQ7).

Rows: config.PRIOR_SET (Step 5 order, P0 excluded). Columns: config.CATALOG (Step 2 order).
Primary (coordinate-invariant): prior percentile of the curve's R95 and R05,
    P_prior(R95 <= R95_curve), from 20,000 draws (binomial MC SE).
Secondary: exact marginal percentiles of T and S (normal CDFs in R's coordinates);
    joint HPD level in (log(T−2), atanh S) — supplement only, not reparameterization-invariant.
Class, from the more extreme of the R95 and R05 percentiles p:
    central 50%  if 0.25 <= p <= 0.75 for both;  central 90% if 0.05 <= p <= 0.95 for both;  else outside.
    '*' marks cells whose class could flip within ±2 MC SE.

Outputs: tables/step7_matrix.csv, figs/step7_heatmaps.png, data/step7.json
Checks: step7_checks()

Run:  python prior_study/step7_matrix.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config
import core
from step2_catalog import catalog_table

HERE = Path(__file__).resolve().parent
STEP = 7
CLASS_SHORT = {"central 50%": "50%", "central 90%": "90%", "outside": "out"}


def all_samples():
    streams = config.rng_for_step(STEP).spawn(len(config.PRIOR_SET))
    out = {}
    for (pid, hp), st in zip(config.PRIOR_SET.items(), streams):
        d = core.sample_TS(config.N_DRAWS, st, **hp)
        out[pid] = {**d, **core.ratios(d["delta"], d["u"])}
    return out


def classify(p95, p05):
    ext = max(abs(p95 - 0.5), abs(p05 - 0.5))
    return "central 50%" if ext <= 0.25 else ("central 90%" if ext <= 0.45 else "outside")


def matrix(samples):
    cat = catalog_table().set_index("curve")
    n = config.N_DRAWS
    rows = []
    for pid, hp in config.PRIOR_SET.items():
        d = samples[pid]
        for curve, *_ in config.CATALOG:
            c = cat.loc[curve]
            p95, p05 = (d["R95"] <= c["R95"]).mean(), (d["R05"] <= c["R05"]).mean()
            se = lambda p: np.sqrt(max(p * (1 - p), 1 / n) / n)
            se95, se05 = se(p95), se(p05)
            cls = classify(p95, p05)
            # borderline: does the class change anywhere within ±2 SE of either percentile?
            alts = {classify(a, b) for a in (p95 - 2 * se95, p95, p95 + 2 * se95)
                    for b in (p05 - 2 * se05, p05, p05 + 2 * se05)}
            zT = (np.log(c["T"] - 2) - hp["mT"]) / hp["sT"]
            zS = (np.arctanh(c["S"]) - hp["mS"]) / hp["sS"]
            rows.append(dict(prior=pid, curve=curve, curve_R95=c["R95"], curve_R05=c["R05"],
                             pct_R95=p95, pct_R95_se=se95, pct_R05=p05, pct_R05_se=se05,
                             cls=cls, borderline=len(alts) > 1,
                             pct_T=stats.norm.cdf(zT), pct_S=stats.norm.cdf(zS),
                             hpd_level=stats.chi2.cdf(zT**2 + zS**2, 2)))
    return pd.DataFrame(rows)


def fig_heatmaps(m, path):
    priors = list(config.PRIOR_SET)
    curves = [c for c, *_ in config.CATALOG]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.6), constrained_layout=True)
    for ax, k, title in zip(axes, ["R95", "R05"],
                            ["R₉₅ (upper tail): prior percentile of the curve's value",
                             "R₀₅ (lower tail): prior percentile of the curve's value"]):
        P = m.pivot(index="prior", columns="curve", values=f"pct_{k}").loc[priors, curves].values
        im = ax.imshow(P, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
        for i, pid in enumerate(priors):
            for j, cv in enumerate(curves):
                r = m[(m.prior == pid) & (m.curve == cv)].iloc[0]
                p = P[i, j]
                txt = f"{p:.2f}\n{CLASS_SHORT[r.cls]}{'*' if r.borderline else ''}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                        color="w" if abs(p - 0.5) > 0.35 else "k",
                        fontweight="bold" if r.cls == "outside" else "normal")
        ax.set_xticks(range(len(curves)), curves, rotation=30, ha="right")
        ax.set_yticks(range(len(priors)), priors)
        for t in ax.get_yticklabels():
            if t.get_text() == "R":
                t.set_color(config.R_COLOR); t.set_fontweight("bold")
        for t, (_, _, col) in zip(ax.get_xticklabels(), config.CATALOG):
            t.set_color(col)
        ax.set_title(title, fontsize=12)
        for y in (2.5, 5.5, 6.5):
            ax.axhline(y, color="w", lw=2)
    fig.colorbar(im, ax=axes, shrink=0.8, label="prior percentile  (0.5 = curve at the prior's median)")
    fig.suptitle("Step 7 — where each standard curve falls under each prior.  Cell label: class from the more "
                 "extreme of R₉₅/R₀₅ (50% / 90% / out); * = class could flip within ±2 MC SE", fontsize=12)
    fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- checks
def _row(check, metric, value, threshold, passed, note=""):
    return dict(step=STEP, check=check, metric=metric,
                value=f"{value:.3e}" if isinstance(value, float) else value,
                threshold=threshold, passed="PASS" if passed else "FAIL", note=note)


def step7_checks(samples=None, m=None):
    samples = samples or all_samples()
    m = matrix(samples) if m is None else m
    cat = catalog_table().set_index("curve")
    rows, n = [], config.N_DRAWS
    # 7.1 MC marginal percentiles of T and S agree with the exact ones (validates draws ↔ prior definition)
    zs = []
    for _, r in m.iterrows():
        d = samples[r.prior]
        c = cat.loc[r.curve]
        for mc, ex in (((d["T"] <= c["T"]).mean(), r.pct_T), ((d["S"] <= c["S"]).mean(), r.pct_S)):
            zs.append((mc - ex) / np.sqrt(max(ex * (1 - ex), 1 / n) / n))
    z = float(np.max(np.abs(zs)))
    rows.append(_row("7.1 marginal percentiles", "max |z|, MC vs exact percentile of T and S", z, "< 3.9", z < 3.9,
                     f"{len(zs)} tests; 3.9 ≈ Bonferroni 5% for 144 two-sided tests"))
    # 7.2 exact anchors: SAS-heavy(-skew) T sits at the Heavy center (pct 0.5 exactly); probit at Probit center
    e = float(max(abs(m[(m.prior == "P-C-H") & (m.curve == "SAS-heavy")].pct_T.iloc[0] - 0.5),
                  abs(m[(m.prior == "P-C-H") & (m.curve == "SAS-heavy")].pct_S.iloc[0] - 0.5),
                  abs(m[(m.prior == "R") & (m.curve == "Probit")].pct_T.iloc[0] - 0.5),
                  abs(m[(m.prior == "R") & (m.curve == "Probit")].hpd_level.iloc[0])))
    rows.append(_row("7.2 centers", "|pct − 0.5| for curves at a prior's center; HPD level of probit under R", e,
                     "< 1e-12", e < 1e-12, "SAS-heavy under P-C-H; probit under R"))
    # 7.3 classification is a function of the table (recompute from stored percentiles)
    bad = int(sum(classify(r.pct_R95, r.pct_R05) != r.cls for _, r in m.iterrows()))
    rows.append(_row("7.3 classification", "cells whose class ≠ rule applied to stored percentiles", bad, "= 0",
                     bad == 0, f"{len(m)} cells"))
    return rows


def main():
    samples = all_samples()
    m = matrix(samples)
    m.to_csv(HERE / "tables" / "step7_matrix.csv", index=False, float_format="%.5g")
    fig_heatmaps(m, HERE / "figs" / "step7_heatmaps.png")
    (HERE / "data" / "step7.json").write_text(json.dumps(dict(
        provenance=config.provenance(), seed=[config.GLOBAL_SEED, STEP],
        priors=list(config.PRIOR_SET), curves=[c for c, *_ in config.CATALOG],
        cells=m.to_dict(orient="records")), ensure_ascii=False))
    pd.set_option("display.width", 250)
    lab = m.assign(lbl=m.cls.map(CLASS_SHORT) + np.where(m.borderline, "*", ""))
    print(lab.pivot(index="prior", columns="curve", values="lbl").loc[list(config.PRIOR_SET),
                                                                       [c for c, *_ in config.CATALOG]])
    for r in step7_checks(samples, m):
        print(r["passed"], r["check"], "|", r["metric"], r["value"])


if __name__ == "__main__":
    main()
