"""Step 4 — Family, width and dependence (RQ4).

Every row changes ONE element of R and stays centered at probit (median T = T0, median S = 0):
  width ×0.5 / ×1 (= R) / ×2   both sds scaled (reused as Step 5's Probit column)
  T family     log δ ~ N(0, s_T²), s_T matched on P(T < 4) = 0.975   (S as in R)
  S family     S = 2Y − 1, Y ~ Beta(α, α), α matched on P(|S| < 0.5) = 0.95   (T as in R)
  dep ρ=+0.5 / ρ=−0.5   Gaussian copula on (log(T−2), atanh S), R's marginals
                        (both signs: Step 2 recorded conflicting directions; illustrative)

Per row: q05, q50, q95, q99 of T, R95, R05, R99 (bootstrap MC SE).
Outputs: tables/step4_comparison.csv, figs/step4_densities.png, data/step4.json
Checks: step4_checks()

Run:  python prior_study/step4_sensitivity.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

import config
import core

HERE = Path(__file__).resolve().parent
STEP = 4
QS = [0.05, 0.5, 0.95, 0.99]
QUANTS = ["T", "R95", "R05", "R99"]
N_BOOT = 200

# ---------------------------------------------------------------- matched family parameters (closed form / 1-d root)
DELTA_AT_T4 = core.B / np.arccosh(2.0)                         # T < 4  <=>  δ > DELTA_AT_T4
S_T_LOGDELTA = -np.log(DELTA_AT_T4) / config.Z975              # P(log δ > log δ4) = 0.975  -> ~0.375
ALPHA_BETA = brentq(lambda a: stats.beta.cdf(0.75, a, a) - stats.beta.cdf(0.25, a, a) - 0.95, 0.5, 200)  # ~6.92

ROWS = [  # (id, group, label)
    ("W×0.5", "width", "both sds × 0.5"),
    ("R", "width", "R (reference)"),
    ("W×2", "width", "both sds × 2"),
    ("T-fam", "family", f"T: log δ ~ N(0, {S_T_LOGDELTA:.3f}²)"),
    ("S-fam", "family", f"S: scaled Beta({ALPHA_BETA:.2f}, {ALPHA_BETA:.2f})"),
    ("dep+", "dependence", "copula ρ = +0.5"),
    ("dep−", "dependence", "copula ρ = −0.5"),
]
ROW_COLORS = {"W×0.5": "#257de0", "W×2": "#f47230", "T-fam": "#257de0", "S-fam": "#f47230",
              "dep+": "#257de0", "dep−": "#f47230"}


# ---------------------------------------------------------------- samplers
def sample_row(rid, n, rng):
    a, b, c = config.R_A, config.R_B, config.R_C
    if rid in ("W×0.5", "R", "W×2"):
        w = {"W×0.5": 0.5, "R": 1.0, "W×2": 2.0}[rid]
        d = core.sample_TS(n, rng, mT=a, sT=b * w, mS=0.0, sS=c * w)
        return dict(T=d["T"], S=d["S"], delta=d["delta"], u=d["u"])
    if rid == "T-fam":
        delta = np.exp(rng.normal(0.0, S_T_LOGDELTA, n))
        u = rng.normal(0.0, c, n)
    elif rid == "S-fam":
        T = 2 + np.exp(rng.normal(a, b, n))
        S = 2 * rng.beta(ALPHA_BETA, ALPHA_BETA, n) - 1
        delta, u = core.delta_from_T(T), np.arctanh(S)
    else:
        rho = 0.5 if rid == "dep+" else -0.5
        z1 = rng.normal(size=n)
        z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.normal(size=n)
        delta, u = core.delta_from_T(2 + np.exp(a + b * z1)), c * z2
    return dict(T=core.T_from_delta(delta), S=np.tanh(u), delta=delta, u=u)


def all_samples():
    streams = config.rng_for_step(STEP).spawn(len(ROWS))
    out = {}
    for (rid, _, _), st in zip(ROWS, streams):
        d = sample_row(rid, config.N_DRAWS, st)
        out[rid] = {**d, **{k: v for k, v in core.ratios(d["delta"], d["u"]).items() if k in QUANTS[1:]}}
    return out


# ---------------------------------------------------------------- table
def comparison_table(samples):
    rng = np.random.default_rng([config.GLOBAL_SEED, STEP, 999])     # bootstrap stream
    rows = []
    for rid, grp, lab in ROWS:
        d = samples[rid]
        row = dict(id=rid, group=grp, label=lab)
        for k in QUANTS:
            x = d[k]
            est = np.quantile(x, QS)
            boot = np.array([np.quantile(x[rng.integers(0, len(x), len(x))], QS) for _ in range(N_BOOT)])
            se = boot.std(axis=0, ddof=1)
            for p, e, s in zip(QS, est, se):
                row[f"{k}_q{int(p*100):02d}"] = e
                row[f"{k}_q{int(p*100):02d}_se"] = s
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure
def _logkde(x, grid):
    lx = np.log(x)
    kde = stats.gaussian_kde(lx)
    return kde(np.log(grid)) / grid     # density of x, from KDE on log x


def fig_densities(samples, path):
    groups = ["width", "family", "dependence"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True, sharex="row")
    grids = {"R95": np.geomspace(0.3, 12, 500), "R99": np.geomspace(0.4, 30, 500)}
    for i, k in enumerate(["R95", "R99"]):
        for j, g in enumerate(groups):
            ax = axes[i, j]
            ax.plot(grids[k], _logkde(samples["R"][k], grids[k]), color=config.R_COLOR, lw=2.5, label="R")
            for rid, grp, lab in ROWS:
                if grp == g and rid != "R":
                    ax.plot(grids[k], _logkde(samples[rid][k], grids[k]), color=ROW_COLORS[rid], lw=2,
                            label=lab)
            pv = core.ratios(1.0, 0.0)[k]
            ax.axvline(pv, color="k", lw=0.8, ls=":")
            ax.set(xscale="log", xlabel=f"{k}  (IQR units, log scale; dotted = probit)", ylabel="density",
                   title=f"{k}: {g}")
            ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if i == 0:
                ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Step 4 — one element of R changed at a time (R in gray; all centered at probit)", fontsize=13)
    fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- checks
def _row(check, metric, value, threshold, passed, note=""):
    return dict(step=STEP, check=check, metric=metric,
                value=f"{value:.3e}" if isinstance(value, float) else value,
                threshold=threshold, passed="PASS" if passed else "FAIL", note=note)


def _z(hits, target):
    return (hits.mean() - target) / np.sqrt(target * (1 - target) / len(hits))


def step4_checks(samples=None):
    samples = samples or all_samples()
    rows = []
    # 4.1 matched families: exact calibration
    pT = stats.norm.sf(np.log(DELTA_AT_T4) / S_T_LOGDELTA)
    pS = stats.beta.cdf(0.75, ALPHA_BETA, ALPHA_BETA) - stats.beta.cdf(0.25, ALPHA_BETA, ALPHA_BETA)
    e = float(max(abs(pT - 0.975), abs(pS - 0.95)))
    rows.append(_row("4.1 family matching", "analytic |P − target|, T-fam and S-fam", e, "< 1e-10", e < 1e-10,
                     f"s_T = {S_T_LOGDELTA:.4f}, α = {ALPHA_BETA:.4f}"))
    # 4.2 rows that keep R's widths: MC calibration of both targets
    zs = []
    for rid in ("R", "T-fam", "S-fam", "dep+", "dep−"):
        d = samples[rid]
        zs += [_z(d["T"] < 4, 0.975), _z(np.abs(d["S"]) < 0.5, 0.95)]
    z = float(np.max(np.abs(zs)))
    rows.append(_row("4.2 calibration kept", "max |z|, P(T<4)=0.975 and P(|S|<0.5)=0.95", z, "< 3.5", z < 3.5,
                     "5 rows × 2 targets (all rows except the width variants)"))
    # 4.3 center: every row has median T = T0 and median S = 0
    zs = []
    for rid, _, _ in ROWS:
        d = samples[rid]
        zs += [_z(d["T"] < core.T0, 0.5), _z(d["S"] < 0, 0.5)]
    z = float(np.max(np.abs(zs)))
    rows.append(_row("4.3 centered at probit", "max |z|, P(T < T0) = P(S < 0) = 0.5", z, "< 3.5", z < 3.5,
                     "7 rows × 2"))
    # 4.4 copula correlation
    zs = []
    for rid, rho in (("dep+", 0.5), ("dep−", -0.5)):
        d = samples[rid]
        r = np.corrcoef(np.log(d["T"] - 2), d["u"])[0, 1]
        zs.append((np.arctanh(r) - np.arctanh(rho)) * np.sqrt(len(d["u"]) - 3))
    z = float(np.max(np.abs(zs)))
    rows.append(_row("4.4 copula", "max |z|, corr(log(T−2), atanh S) vs ±0.5 (Fisher z)", z, "< 3", z < 3))
    return rows


# ---------------------------------------------------------------- main
def main():
    samples = all_samples()
    tab = comparison_table(samples)
    tab.to_csv(HERE / "tables" / "step4_comparison.csv", index=False, float_format="%.5g")
    fig_densities(samples, HERE / "figs" / "step4_densities.png")
    grid = {"R95": np.geomspace(0.3, 12, 200), "R99": np.geomspace(0.4, 30, 200)}
    dens = {rid: {k: np.round(_logkde(samples[rid][k], grid[k]), 6).tolist() for k in grid} for rid, _, _ in ROWS}
    (HERE / "data" / "step4.json").write_text(json.dumps(dict(
        provenance=config.provenance(), seed=[config.GLOBAL_SEED, STEP], rows=tab.to_dict(orient="records"),
        density_grid={k: np.round(v, 6).tolist() for k, v in grid.items()}, densities=dens), ensure_ascii=False))
    show = ["id"] + [f"{k}_q{q}" for k in QUANTS for q in ("05", "50", "95", "99")]
    pd.set_option("display.width", 250)
    print(tab[show].round(3).to_string(index=False))
    for r in step4_checks(samples):
        print(r["passed"], r["check"], "|", r["metric"], r["value"])


if __name__ == "__main__":
    main()
