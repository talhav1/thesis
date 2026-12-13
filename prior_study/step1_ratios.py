"""Step 1 — Parameters, differences and ratios (RQ1).

Outputs
  figs/step1_contours.png            R95, R05, R99, D, H over (T, S)
  figs/step1_differences.png         IQR, W, U, L vs (delta, u) at sigma = 1
  tables/step1_sensitivity.csv       dR/dT, dR/dS at probit (analytic + finite difference)
  tables/step1_parameter_effects.csv parameter -> quantities it changes
Checks (rows for tables/checks.csv): step1_checks()

Run:  python prior_study/step1_ratios.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd
from scipy.stats import chi2

import config
import core

HERE = Path(__file__).resolve().parent
STEP = 1
SIGMA = config.FIXED_SIGMA_STEP1
LINE_COLORS = ["#257de0", "#f47230", "#00b894"]   # reference categorical slots 1-3
GRID_T = np.linspace(2.02, 5.0, 300)
GRID_S = np.linspace(-0.9, 0.9, 301)


# ---------------------------------------------------------------- helpers
def ratios_TS(T, S):
    """Closed-form shape quantities in (T, S) coordinates."""
    return core.ratios(core.delta_from_T(T), np.arctanh(S))


def r_region(prob, n=400):
    """Boundary of R's central `prob` region, defined in its prior coordinates
    (log(T-2), atanh S) and mapped to (T, S)."""
    r = np.sqrt(chi2.ppf(prob, 2))
    th = np.linspace(0, 2 * np.pi, n)
    p = config.R
    return 2 + np.exp(p["mT"] + p["sT"] * r * np.cos(th)), np.tanh(p["mS"] + p["sS"] * r * np.sin(th))


# ---------------------------------------------------------------- sensitivities
def sensitivity_analytic():
    """At probit (delta=1, u=0), with x=B, a=A95:
         R95 = R05 = sinh(a)/(2 sinh x) along S=0
         dR95/dS = -dR05/dS = (cosh a - 1)/(2 sinh x)          (dS/du = 1 at u=0)
         dR95/dT =  dR05/dT = [(a/x) cosh a sinh x - sinh a cosh x]/(2 sinh^2 x) / (2 sinh x)"""
    x, a = core.B, core.A95
    dS = (np.cosh(a) - 1) / (2 * np.sinh(x))
    dT = ((a / x) * np.cosh(a) * np.sinh(x) - np.sinh(a) * np.cosh(x)) / (2 * np.sinh(x) ** 2) / (2 * np.sinh(x))
    return {("R95", "T"): dT, ("R05", "T"): dT, ("R95", "S"): dS, ("R05", "S"): -dS}


def sensitivity_fd(hstep=1e-5):
    T0 = core.T0
    out = {}
    for q in ("R95", "R05"):
        out[(q, "T")] = (ratios_TS(T0 + hstep, 0.0)[q] - ratios_TS(T0 - hstep, 0.0)[q]) / (2 * hstep)
        out[(q, "S")] = (ratios_TS(T0, hstep)[q] - ratios_TS(T0, -hstep)[q]) / (2 * hstep)
    return out


def sensitivity_table():
    an, fd = sensitivity_analytic(), sensitivity_fd()
    rows = [dict(quantity=q, wrt=w, analytic=an[(q, w)], finite_difference=fd[(q, w)],
                 abs_diff=abs(an[(q, w)] - fd[(q, w)])) for (q, w) in an]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- parameter effects
EFFECT_COLS = ["median", "IQR", "W", "U", "L", "T", "H", "S", "R95", "R05", "R99", "R01", "D"]
PARAM_MOVES = {  # name -> function(theta, step) returning perturbed (mu, sigma, eps, delta)
    "mu":                 lambda th, h: (th[0] + h, th[1], th[2], th[3]),
    "sigma":              lambda th, h: (th[0], th[1] * (1 + h), th[2], th[3]),
    "eps (delta fixed)":  lambda th, h: (th[0], th[1], th[2] + h, th[3]),
    "delta (eps fixed)":  lambda th, h: (th[0], th[1], th[2], th[3] * (1 + h)),
    "delta (u fixed) = T": lambda th, h: (th[0], th[1], th[2] * (1 + h), th[3] * (1 + h)),
    "u (delta fixed) = S": lambda th, h: (th[0], th[1], th[2] + h * th[3], th[3]),
}


def _quantities(mu, sigma, eps, delta):
    q = core.ratios_from_qfun(lambda p: core.sas_quantile(p, mu, sigma, eps, delta))
    q["median"] = core.sas_quantile(0.5, mu, sigma, eps, delta)
    return q


def _changes(theta, move, h=1e-3, tol=1e-8):
    a, b = _quantities(*theta), _quantities(*move(theta, h))
    return {k: bool(abs(b[k] - a[k]) > tol * max(1.0, abs(a[k]))) for k in EFFECT_COLS}


def parameter_effects(rng, n_base=20):
    """Verdict per (parameter, quantity) at n_base random generic points (u != 0)
    and at n_base symmetric points (u = 0). Returns (table, n_inconsistent)."""
    mu = rng.uniform(-3, 3, n_base); sigma = rng.uniform(0.5, 3, n_base)
    delta = rng.uniform(0.5, 2, n_base); u = rng.choice([-1, 1], n_base) * rng.uniform(0.2, 1.2, n_base)
    rows, n_incons = [], 0
    for name, move in PARAM_MOVES.items():
        gen = [_changes((mu[i], sigma[i], delta[i] * u[i], delta[i]), move) for i in range(n_base)]
        sym = [_changes((mu[i], sigma[i], 0.0, delta[i]), move) for i in range(n_base)]
        row = {"parameter": name}
        for k in EFFECT_COLS:
            g, s = {d[k] for d in gen}, {d[k] for d in sym}
            n_incons += (len(g) > 1) + (len(s) > 1)
            g, s = g.pop() if len(g) == 1 else None, s.pop() if len(s) == 1 else None
            if g is None or s is None:
                row[k] = "inconsistent"
            else:
                row[k] = {(True, True): "yes", (True, False): "yes (not at S=0)",
                          (False, False): "no", (False, True): "only at S=0"}[(g, s)]
        rows.append(row)
    return pd.DataFrame(rows), n_incons


# ---------------------------------------------------------------- figures
def fig_contours(path):
    TT, SS = np.meshgrid(GRID_T, GRID_S)
    Q = ratios_TS(TT, SS)
    panels = [  # (key, title, cmap, levels)
        ("R95", r"$R_{95}$  (upper tail ratio)", "Blues", np.arange(0.8, 3.01, 0.2)),
        ("R05", r"$R_{05}$  (lower tail ratio)", "Blues", np.arange(0.8, 3.01, 0.2)),
        ("R99", r"$R_{99}$", "Blues", np.arange(1.0, 6.01, 0.5)),
        ("D", r"$D = R_{95} - R_{05}$", "RdBu_r", np.arange(-1.6, 1.61, 0.2)),
        ("H", r"$H = (U-L)/W$", "RdBu_r", np.arange(-0.8, 0.81, 0.1)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), constrained_layout=True)
    rx50, ry50 = r_region(0.5); rx90, ry90 = r_region(0.9)
    for ax, (k, title, cmap, lev) in zip(axes.flat, panels):
        Z = np.clip(Q[k], lev[0], lev[-1])
        if cmap == "RdBu_r":
            m = max(abs(lev[0]), abs(lev[-1]))
            cf = ax.contourf(TT, SS, Z, levels=lev, cmap=cmap, vmin=-m, vmax=m, extend="both")
        else:
            cf = ax.contourf(TT, SS, Z, levels=lev, cmap=cmap, extend="max")
        cs = ax.contour(TT, SS, Q[k], levels=lev[::2], colors="k", linewidths=0.6)
        ax.clabel(cs, fmt=lambda v: f"{v + 0.0:.1f}".replace("-0.0", "0.0"), fontsize=7)
        ax.plot(rx50, ry50, color=config.R_COLOR, lw=1.6, ls="--")
        ax.plot(rx90, ry90, color=config.R_COLOR, lw=1.6, ls=":")
        ax.plot(core.T0, 0, marker="X", ms=10, color="k", mec="w")
        ax.set(title=title, xlabel="T (tail spread)", ylabel="S (normalized skew)")
        fig.colorbar(cf, ax=ax, shrink=0.85)
    ax = axes.flat[5]; ax.axis("off")
    ax.plot([], [], color=config.R_COLOR, ls="--", lw=1.6, label="R: 50% region (prior coords)")
    ax.plot([], [], color=config.R_COLOR, ls=":", lw=1.6, label="R: 90% region (prior coords)")
    ax.plot([], [], "X", color="k", ms=10, label=r"probit $(T_0, 0)$")
    ax.legend(loc="center", frameon=False, fontsize=11)
    ax.text(0.5, 0.15, "Closed forms, Sec. 3.3.\nR95, R05 share one color scale.",
            ha="center", transform=ax.transAxes, fontsize=10, color="0.3")
    fig.suptitle("Step 1 — tail ratios, tail asymmetry and skew ratio over (T, S)", fontsize=13)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _tidy_log(ax, x=False):
    """Major ticks at 1-2-5 per decade, plain labels, no minor labels."""
    axes_ = [ax.yaxis] + ([ax.xaxis] if x else [])
    for a in axes_:
        a.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_minor_formatter(NullFormatter())


def fig_differences(path):
    keys = ["IQR", "W", "U", "L"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5), constrained_layout=True)
    d = np.geomspace(0.3, 3.0, 300)
    for j, k in enumerate(keys):
        ax = axes[0, j]
        for c, u in zip(LINE_COLORS, [0.0, 0.5, 1.0]):
            ax.plot(d, core.differences(SIGMA, d, u)[k], color=c, lw=2, label=f"u = {u}")
        ax.set(xscale="log", yscale="log", xlabel=r"$\delta$ (log scale)", title=f"{k} vs δ  (σ = 1)")
        ax.axvline(1.0, color="0.7", lw=0.8)
        _tidy_log(ax, x=True)
        top = ax.secondary_xaxis("top")
        tvals = [2.1, 2.41, 3, 5]
        top.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([core.delta_from_T(t) for t in tvals]))
        top.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:g}" for t in tvals]))
        top.xaxis.set_minor_formatter(NullFormatter())
        top.set_xlabel("T = 2cosh(B/δ)", fontsize=8)
        top.tick_params(labelsize=8)
    uu = np.linspace(-1.5, 1.5, 300)
    for j, k in enumerate(keys):
        ax = axes[1, j]
        for c, dl in zip(LINE_COLORS, [0.5, 1.0, 2.0]):
            ax.plot(uu, core.differences(SIGMA, dl, uu)[k], color=c, lw=2, label=f"δ = {dl}")
        ax.set(yscale="log", xlabel="u = ε/δ  (S = tanh u)", title=f"{k} vs u  (σ = 1)")
        ax.axvline(0.0, color="0.7", lw=0.8)
        _tidy_log(ax)
    axes[0, 0].legend(frameon=False); axes[1, 0].legend(frameon=False)
    fig.suptitle("Step 1 — quantile differences as functions of (δ, u) at σ = 1  (all scale linearly in σ)",
                 fontsize=13)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- checks
def _row(check, metric, value, threshold, passed, note=""):
    return dict(step=STEP, check=check, metric=metric,
                value=f"{value:.3e}" if isinstance(value, float) else value,
                threshold=threshold, passed="PASS" if passed else "FAIL", note=note)


def step1_checks():
    rows = []
    st = sensitivity_table()
    e = float(st.abs_diff.max())
    rows.append(_row("1.1 sensitivities", "max |analytic - finite difference|", e, "< 1e-7", e < 1e-7,
                     "dR95/dT, dR95/dS, dR05/dT, dR05/dS at probit"))
    e = float(np.max(np.abs(ratios_TS(GRID_T, 0.0)["R95"] - ratios_TS(GRID_T, 0.0)["R05"])))
    rows.append(_row("1.2 symmetry", "max |R95 - R05| on S = 0", e, "< 1e-12", e < 1e-12,
                     "T alone sets the tail ratios when S = 0"))
    TT, SS = np.meshgrid(GRID_T, GRID_S)
    Q, Q0 = ratios_TS(TT, SS), ratios_TS(TT, 0.0 * SS)
    d = core.delta_from_T(TT)
    ids = {
        "R95 + R05 = sinh(A95/δ)/sinh(B/δ)  (T only)":
            np.max(np.abs(Q["R95"] + Q["R05"] - (Q0["R95"] + Q0["R05"]))),
        "D = S·(cosh(A95/δ) − 1)/sinh(B/δ)":
            np.max(np.abs(Q["D"] - SS * (np.cosh(core.A95 / d) - 1) / np.sinh(core.B / d))),
        "H = S·h(T)": np.max(np.abs(Q["H"] - SS * core.h(TT))),
    }
    for name, e in ids.items():
        rows.append(_row("1.3 identities", name, float(e), "< 1e-12", e < 1e-12, "300×301 (T, S) grid"))
    _, n_inc = parameter_effects(config.rng_for_step(STEP))
    rows.append(_row("1.4 parameter effects", "inconsistent verdicts across 20 base points", n_inc, "= 0",
                     n_inc == 0, "each cell must be the same at every random base point"))
    return rows


# ---------------------------------------------------------------- main
def main():
    (HERE / "figs").mkdir(exist_ok=True); (HERE / "tables").mkdir(exist_ok=True)
    fig_contours(HERE / "figs" / "step1_contours.png")
    fig_differences(HERE / "figs" / "step1_differences.png")
    st = sensitivity_table()
    st.to_csv(HERE / "tables" / "step1_sensitivity.csv", index=False, float_format="%.10g")
    pe, _ = parameter_effects(config.rng_for_step(STEP))
    pe.to_csv(HERE / "tables" / "step1_parameter_effects.csv", index=False)
    print(st.to_string(index=False)); print(); print(pe.to_string(index=False))


if __name__ == "__main__":
    main()
