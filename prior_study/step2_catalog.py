"""Step 2 — Standard distributions in ratio space (RQ2).

For each catalog curve: anchors -> T, H, S, R's -> (delta, u) by inversion;
SAS representability gap = anchor-matched SAS quantile minus true quantile,
at 0.95 and 0.99, in IQR units. Family paths traced in (log(T-2), atanh S).

Outputs
  tables/step2_catalog.csv        one row per catalog curve
  tables/step2_family_paths.csv   path points + direction summary
  figs/step2_TH.png               (T, H) with |H| = h(T), R's 50/90% regions, catalog, paths
                                  + the same in R's coordinates (log(T-2), atanh S)
Checks: step2_checks()

Run:  python prior_study/step2_catalog.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config
import core
from step1_ratios import r_region

HERE = Path(__file__).resolve().parent
STEP = 2
PATH_COLORS = dict(lognormal="#d62728", weibull="#6a4ce2", student_t="#f2a600")
FAMILIES = dict(  # name -> (parameter label, parameter -> quantile function)
    lognormal=("σ_ln", lambda v: stats.lognorm(v).ppf),
    weibull=("shape", lambda v: stats.weibull_min(v).ppf),
    student_t=("ν", lambda v: stats.t(v).ppf),
)


# ---------------------------------------------------------------- per-curve summary
def _matched_err(q, qs):
    """The Sec. 3.4 inversion matches 4 of the 5 anchor degrees of freedom:
    median q3, IQR = q4 - q2, W = q5 - q1 and U - L = q5 + q1 - 2 q3.
    The fifth (inner asymmetry q4 + q2 - 2 q3) is free; see inner_misfit."""
    f = lambda a: np.array([a[2], a[3] - a[1], a[4] - a[0], a[4] + a[0] - 2 * a[2]])
    return float(np.max(np.abs(f(q) - f(qs))))


def summarize(qfun):
    """Ratios by definition, inverted SAS parameters, representability gaps."""
    r = core.ratios_from_qfun(qfun)
    q = [qfun(p) for p in core.anchor_levels()]
    mu, sigma, eps, delta = core.params_from_anchors(*q)
    sas = lambda p: core.sas_quantile(p, mu, sigma, eps, delta)
    out = {k: r[k] for k in ("T", "H", "S", "R95", "R05", "R99", "R01", "D")}
    out.update(delta=delta, u=eps / delta, eps=eps,
               gap95=(sas(0.95) - qfun(0.95)) / r["IQR"],
               gap99=(sas(0.99) - qfun(0.99)) / r["IQR"],
               matched_err=_matched_err(q, [sas(p) for p in core.anchor_levels()]) / r["IQR"],
               inner_misfit=((sas(0.75) + sas(0.25)) - (q[3] + q[1])) / r["IQR"])
    return out


def catalog_table():
    return pd.DataFrame([dict(curve=name, **summarize(qf)) for name, qf, _ in config.CATALOG])


# ---------------------------------------------------------------- family paths
def family_paths():
    rows = []
    for fam, grid in config.FAMILY_PATHS.items():
        label, make = FAMILIES[fam]
        for v in grid:
            s = summarize(make(v))
            rows.append(dict(family=fam, param=label, value=v, T=s["T"], H=s["H"], S=s["S"],
                             logTm2=np.log(s["T"] - 2), atanhS=np.arctanh(s["S"]),
                             R95=s["R95"], R05=s["R05"], gap95=s["gap95"], gap99=s["gap99"]))
    return pd.DataFrame(rows)


def path_directions(fp):
    """Approved rule: record a direction only for paths monotone in S (and not on S = 0).
    Direction = sign of Spearman correlation of (log(T-2), atanh S) along the path."""
    out = []
    for fam, g in fp.groupby("family", sort=False):
        dS = np.diff(g.S.values)
        on_axis = np.max(np.abs(g.S)) < 1e-8
        monotone = bool(np.all(dS > 0) or np.all(dS < 0))
        rho = stats.spearmanr(g.logTm2, g.atanhS).statistic if not on_axis else np.nan
        dT = np.diff(g["T"].values)
        out.append(dict(
            family=fam, S_range=f"[{g.S.min():.3f}, {g.S.max():.3f}]",
            T_range=f"[{g['T'].min():.3f}, {g['T'].max():.3f}]",
            S_monotone=monotone, T_monotone=bool(np.all(dT > 0) or np.all(dT < 0)), on_S0=on_axis,
            spearman_logT_atanhS=rho,
            direction=("none (S = 0)" if on_axis else
                       ("positive" if rho > 0 else "negative") if monotone else "not recorded (S not monotone)"),
        ))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- figure
def fig_TH(cat, fp, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.8), constrained_layout=True)
    # ---- (T, H)
    Tb = np.linspace(2.0005, 4.5, 600)
    a1.fill_between(Tb, core.h(Tb), 1.05, color="0.92", zorder=0)
    a1.fill_between(Tb, -core.h(Tb), -1.05, color="0.92", zorder=0)
    a1.plot(Tb, core.h(Tb), color="k", lw=1.2, label="boundary |H| = h(T)")
    a1.plot(Tb, -core.h(Tb), color="k", lw=1.2)
    for prob, ls in [(0.5, "--"), (0.9, ":")]:
        T, S = r_region(prob)
        a1.plot(T, S * core.h(T), color=config.R_COLOR, ls=ls, lw=1.8, label=f"R: {int(prob*100)}% region")
        a2.plot(np.log(T - 2), np.arctanh(S), color=config.R_COLOR, ls=ls, lw=1.8)
    for fam, g in fp.groupby("family", sort=False):
        lab = f"{fam} path ({g.param.iloc[0]} {g.value.min():g}→{g.value.max():g})"
        for ax, x, y in [(a1, g["T"], g["H"]), (a2, g.logTm2, g.atanhS)]:
            ax.plot(x, y, color=PATH_COLORS[fam], lw=2, alpha=0.75, label=lab if ax is a1 else None)
            ax.annotate("", xy=(x.iloc[-1], y.iloc[-1]), xytext=(x.iloc[-4], y.iloc[-4]),
                        arrowprops=dict(arrowstyle="-|>", color=PATH_COLORS[fam], lw=2))
    markers = ["o", "s", "v", "^", "D", "<", ">", "P"]
    for (name, _, col), m, (_, r) in zip(config.CATALOG, markers, cat.iterrows()):
        a1.plot(r["T"], r["H"], m, color=col, ms=10, mec="k", mew=0.8, label=name, zorder=5)
        a2.plot(np.log(r["T"] - 2), np.arctanh(r["S"]), m, color=col, ms=10, mec="k", mew=0.8, zorder=5)
    a1.set(xlim=(2.0, 4.5), ylim=(-1.02, 1.02), xlabel="T = W / IQR", ylabel="H = (U − L) / W",
           title="(T, H): feasible region |H| < h(T) (gray = infeasible)")
    a2.set(xlabel="log(T − 2)", ylabel="atanh S", title="Same, in R's coordinates (log(T − 2), atanh S)")
    for ax in (a1, a2):
        ax.axhline(0, color="0.75", lw=0.8, zorder=0)
    a2.axvline(config.R_A, color="0.75", lw=0.8, zorder=0)
    a1.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5, frameon=False)
    fig.suptitle("Step 2 — standard distributions in ratio space", fontsize=13)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- checks
def _row(check, metric, value, threshold, passed, note=""):
    return dict(step=STEP, check=check, metric=metric,
                value=f"{value:.3e}" if isinstance(value, float) else value,
                threshold=threshold, passed="PASS" if passed else "FAIL", note=note)


def step2_checks():
    cat = catalog_table().set_index("curve")
    rows = []
    sas = cat.loc[["SAS-light", "SAS-heavy", "SAS-heavy-skew"]]
    spec = pd.DataFrame(dict(T=[2.2, 3.0, 3.0], S=[0.0, 0.0, 0.6]), index=sas.index)
    e = float(max((sas["T"] - spec["T"]).abs().max(), (sas["S"] - spec["S"]).abs().max()))
    rows.append(_row("2.1 SAS curves recovered", "max |(T, S) recovered − specified|", e, "< 1e-10", e < 1e-10,
                     "curves 6–8"))
    e = float(sas[["gap95", "gap99"]].abs().values.max())
    rows.append(_row("2.1 SAS curves recovered", "max |gap| at 0.95, 0.99 (IQR units)", e, "< 1e-10", e < 1e-10,
                     "zero by construction for curves 6–8"))
    e = float(cat.matched_err.max())
    rows.append(_row("2.2 anchor match", "max |matched SAS − curve| in median, IQR, W, U−L (IQR units)", e,
                     "< 1e-10", e < 1e-10, "all 8 curves; the 5th anchor dof (inner asymmetry) is not matched "
                     "by Sec. 3.4 — reported as inner_misfit in step2_catalog.csv"))
    pr = cat.loc["Probit"]
    e = float(max(abs(pr["T"] - core.T0), abs(pr["S"]), abs(pr["delta"] - 1), abs(pr["u"])))
    rows.append(_row("2.3 probit", "max |(T, S, δ, u) − (T0, 0, 1, 0)|", e, "< 1e-10", e < 1e-10))
    fp = family_paths()
    e = float(max(abs(cat.loc["Logistic", "S"]), fp.loc[fp.family == "student_t", "S"].abs().max()))
    rows.append(_row("2.4 symmetric curves", "max |S|, logistic and Student t path", e, "< 1e-10", e < 1e-10))
    ok = cat.loc["Cloglog", "S"] < 0 and cat.loc["Lognormal", "S"] > 0
    rows.append(_row("2.5 skew signs", "S(cloglog) < 0 and S(lognormal) > 0",
                     f"{cat.loc['Cloglog', 'S']:+.3f}, {cat.loc['Lognormal', 'S']:+.3f}", "signs as defined", ok,
                     "cloglog: long lower tail; lognormal: long upper tail"))
    return rows


# ---------------------------------------------------------------- main
def main():
    cat, fp = catalog_table(), family_paths()
    dirs = path_directions(fp)
    cat.to_csv(HERE / "tables" / "step2_catalog.csv", index=False, float_format="%.6g")
    fp.to_csv(HERE / "tables" / "step2_family_paths.csv", index=False, float_format="%.6g")
    dirs.to_csv(HERE / "tables" / "step2_path_directions.csv", index=False, float_format="%.4g")
    fig_TH(cat, fp, HERE / "figs" / "step2_TH.png")
    pd.set_option("display.width", 200)
    print(cat.round(4).to_string(index=False)); print(); print(dirs.to_string(index=False))


if __name__ == "__main__":
    main()
