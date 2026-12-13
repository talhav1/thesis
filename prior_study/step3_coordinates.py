"""Step 3 — Coordinates and induced dependence (RQ3).

All three priors share log(delta) ~ N(0, s^2) (centered at probit); only the skew
coordinate changes:
  (log δ, ε)    eps ~ N(0, s^2),  u = eps/delta
  (log δ, ε/δ)  u ~ N(0, s^2)                      == independent in (T, S)
  (T, H)        H ~ N(0, (s·h(T0))^2), pairs with |H| >= h(T) rejected and redrawn
                (approved default: redraw until N accepted; rejection rate reported)
s in config.STEP3_S.

Measures per (coordinate, s), n = config.N_DRAWS:
  Spearman rho(T, S)                       (plan)
  bias-corrected distance correlation dCor²_U(T, S) on ranks   (plan; ranks make it
       invariant to the marginal scales of T and S, so it measures the copula;
       U-centered, so ~0 under independence)
  Spearman rho(T, |S|)                     (ADDED: all three priors are symmetric in S
       given T, so rho(T, S) ~ 0 even when |S| depends on T)
  central 90% range of T, R95, R05

Outputs
  tables/step3_dependence.csv, figs/step3_dependence.png, figs/step3_ranges.png,
  figs/step3_scatter.png, data/step3.json
Checks: step3_checks()

Run:  python prior_study/step3_coordinates.py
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
from step1_ratios import r_region

HERE = Path(__file__).resolve().parent
STEP = 3
COORDS = ["(log δ, ε)", "(log δ, ε/δ)", "(T, H)"]
COORD_COLORS = dict(zip(COORDS, ["#257de0", "#f47230", "#00b894"]))  # reference categorical slots 1-3
DCOR_N, DCOR_REPS = 2000, 50      # dCor on subsamples (O(n^2) memory); 50 reps so the SE has 49 df
                                  # (10 reps gave an under-dispersed SE: |z|>3 in 6.7% of pure-null datasets)
SCATTER_S = [0.25, 1.0]
N_SCATTER = 3000


# ---------------------------------------------------------------- samplers
def sample(coord, s, n, rng):
    """Draws from one Step 3 prior. Returns T, S, delta, u, H and, for (T, H),
    n_tried / n_rejected over all proposals drawn."""
    if coord == "(T, H)":
        ds, hs, n_tried, n_rej = [], [], 0, 0
        while sum(map(len, ds)) < n:
            m = 2 * n
            d = np.exp(rng.normal(0.0, s, m))
            hh = rng.normal(0.0, s * core.H0, m)
            ok = np.abs(hh) < np.tanh(core.B / d)   # h(T) = tanh(B/δ); avoids cancellation in sqrt(1 - 4/T²) near T = 2
            n_tried += m
            n_rej += int(np.sum(~ok))
            ds.append(d[ok]); hs.append(hh[ok])
        delta, H = np.concatenate(ds)[:n], np.concatenate(hs)[:n]
        T = core.T_from_delta(delta)
        S = H / np.tanh(core.B / delta)
        return dict(T=T, S=S, delta=delta, u=np.arctanh(S), H=H, n_tried=n_tried, n_rej=n_rej,
                    n_degenerate=int(np.sum(np.abs(S) >= 1)))
    delta = np.exp(rng.normal(0.0, s, n))
    u = rng.normal(0.0, s, n) / delta if coord == "(log δ, ε)" else rng.normal(0.0, s, n)
    T = core.T_from_delta(delta)
    S = np.tanh(u)
    return dict(T=T, S=S, delta=delta, u=u, H=S * np.tanh(core.B / delta), n_tried=n, n_rej=0,
                n_degenerate=int(np.sum(np.abs(S) >= 1)))


def all_samples():
    """Every (coordinate, s) draw set, each from its own spawned stream."""
    streams = config.rng_for_step(STEP).spawn(len(COORDS) * len(config.STEP3_S))
    out, k = {}, 0
    for c in COORDS:
        for s in config.STEP3_S:
            out[(c, s)] = sample(c, s, config.N_DRAWS, streams[k]); k += 1
    return out


# ---------------------------------------------------------------- measures
def dcor2_u(x, y):
    """Bias-corrected (U-centered) squared distance correlation, Székely & Rizzo (2014)."""
    def ucenter(v):
        a = np.abs(v[:, None] - v[None, :])
        n = len(v)
        A = a - a.sum(0)[None, :] / (n - 2) - a.sum(1)[:, None] / (n - 2) + a.sum() / ((n - 1) * (n - 2))
        np.fill_diagonal(A, 0.0)
        return A
    A, B = ucenter(x), ucenter(y)
    n = len(x)
    v = lambda P, Q: np.sum(P * Q) / (n * (n - 3))
    return v(A, B) / np.sqrt(v(A, A) * v(B, B))


def measures(d, rng):
    T, S = d["T"], d["S"]
    n = len(T)
    rho, rho_abs = stats.spearmanr(T, S).statistic, stats.spearmanr(T, np.abs(S)).statistic
    se_rho = lambda r: (1 - r**2) / np.sqrt(n - 3)   # large-sample approx. (Fisher)
    rT, rS = stats.rankdata(T) / n, stats.rankdata(S) / n
    dc = []
    for _ in range(DCOR_REPS):
        i = rng.choice(n, DCOR_N, replace=False)
        dc.append(dcor2_u(rT[i], rS[i]))
    rv = core.ratios(d["delta"], d["u"])
    q = lambda x: np.quantile(x, [0.05, 0.95])
    out = dict(spearman_TS=rho, spearman_TS_se=se_rho(rho), spearman_TabsS=rho_abs,
               spearman_TabsS_se=se_rho(rho_abs), dcor2u=np.mean(dc), dcor2u_se=np.std(dc, ddof=1) / np.sqrt(DCOR_REPS),
               n_degenerate=d["n_degenerate"],   # |S| rounds to 1 in float64 (never dropped; counted)
               rejection_rate=d["n_rej"] / d["n_tried"],
               rejection_rate_se=np.sqrt((d["n_rej"] / d["n_tried"]) * (1 - d["n_rej"] / d["n_tried"]) / d["n_tried"]))
    for k, x in [("T", T), ("R95", rv["R95"]), ("R05", rv["R05"])]:
        lo, hi = q(x)
        out.update({f"{k}_q05": lo, f"{k}_q95": hi, f"{k}_w90": hi - lo})
    return out


def dependence_table(samples):
    rng = np.random.default_rng([config.GLOBAL_SEED, STEP, 999])   # subsampling stream for dCor
    rows = [dict(coord=c, s=s, **measures(samples[(c, s)], rng)) for (c, s) in samples]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def fig_dependence(tab, path):
    panels = [("spearman_TS", "Spearman ρ(T, S)  [plan]"),
              ("spearman_TabsS", "Spearman ρ(T, |S|)  [added]"),
              ("dcor2u", "dCor²(T, S), bias-corrected, on ranks  [plan]")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for ax, (k, title) in zip(axes, panels):
        for c in COORDS:
            g = tab[tab.coord == c]
            ax.errorbar(g.s, g[k], yerr=2 * g[f"{k}_se"], color=COORD_COLORS[c], lw=2, marker="o", ms=7,
                        capsize=3, label=c)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set(xlabel="s (sd of log δ and of the skew coordinate, scaled)", title=title)
    axes[0].legend(title="independent in", frameon=False)
    fig.suptitle("Step 3 — T–S dependence induced by the coordinate system (error bars ±2 MC SE)", fontsize=13)
    fig.savefig(path, dpi=150); plt.close(fig)


def fig_ranges(tab, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for ax, k in zip(axes, ["T", "R95", "R05"]):
        for c in COORDS:
            g = tab[tab.coord == c]
            ax.fill_between(g.s, g[f"{k}_q05"], g[f"{k}_q95"], color=COORD_COLORS[c], alpha=0.12)
            ax.plot(g.s, g[f"{k}_q05"], color=COORD_COLORS[c], lw=2, marker="o", ms=6, label=c)
            ax.plot(g.s, g[f"{k}_q95"], color=COORD_COLORS[c], lw=2, marker="o", ms=6)
        ax.set(xlabel="s", title=f"{k}: central 90% interval", yscale="log")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].axhline(core.T0, color="k", lw=0.8, ls=":"); axes[1].axhline(1.2193, color="k", lw=0.8, ls=":")
    axes[2].axhline(1.2193, color="k", lw=0.8, ls=":")
    axes[0].legend(title="independent in", frameon=False)
    fig.suptitle("Step 3 — implied 90% ranges vs s (dotted = probit value)", fontsize=13)
    fig.savefig(path, dpi=150); plt.close(fig)


def fig_scatter(samples, path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True, sharex="row", sharey="row")
    rT90, rS90 = r_region(0.9)
    for i, s in enumerate(SCATTER_S):
        for j, c in enumerate(COORDS):
            ax, d = axes[i, j], samples[(c, s)]
            x, y = np.log(d["T"][:N_SCATTER] - 2), d["u"][:N_SCATTER]   # atanh S = u (finite even where S rounds to ±1)
            ax.scatter(x, y, s=4, alpha=0.35, color=COORD_COLORS[c], lw=0)
            ax.plot(np.log(rT90 - 2), np.arctanh(rS90), color=config.R_COLOR, ls=":", lw=1.6)
            ax.plot(config.R_A, 0, "X", color="k", ms=9, mec="w")
            ax.set(title=f"independent in {c},  s = {s}", xlabel="log(T − 2)", ylabel="atanh S")
    fig.suptitle(f"Step 3 — prior draws in R's coordinates (first {N_SCATTER}; gray dotted = R's 90% region; × = probit)",
                 fontsize=13)
    fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- data for the page
def write_json(tab, samples, path):
    keep = {}
    for s in SCATTER_S:
        for c in COORDS:
            d = samples[(c, s)]
            keep[f"{c}|{s}"] = dict(T=np.round(d["T"][:1000], 6).tolist(), S=np.round(d["S"][:1000], 6).tolist())
    payload = dict(provenance=config.provenance(), seed=[config.GLOBAL_SEED, STEP],
                   measures=tab.to_dict(orient="records"), draws=keep)
    path.write_text(json.dumps(payload, ensure_ascii=False))


# ---------------------------------------------------------------- checks
def _row(check, metric, value, threshold, passed, note=""):
    return dict(step=STEP, check=check, metric=metric,
                value=f"{value:.3e}" if isinstance(value, float) else value,
                threshold=threshold, passed="PASS" if passed else "FAIL", note=note)


def step3_checks(samples=None, tab=None):
    samples = samples or all_samples()
    tab = dependence_table(samples) if tab is None else tab
    rows = []
    # 3.1 shared log δ ~ N(0, s²): sample mean and sd of log δ
    zs = []
    for (c, s), d in samples.items():
        ld = np.log(d["delta"])
        if c != "(T, H)":   # (T, H) log δ is truncated by the rejection step
            zs += [ld.mean() / (s / np.sqrt(len(ld))), (ld.std(ddof=1) - s) / (s / np.sqrt(2 * (len(ld) - 1)))]
    z = float(np.max(np.abs(zs)))
    rows.append(_row("3.1 shared log δ", "max |z|, mean and sd of log δ vs N(0, s²)", z, "< 3.5", z < 3.5,
                     "10 untruncated samples × 2 stats (Bonferroni-ish bound for 20 z's)"))
    # 3.2 Var(u) in (log δ, ε) = s² E[δ⁻²] = s² exp(2 s²)
    zs = []
    for s in config.STEP3_S:
        u = samples[("(log δ, ε)", s)]["u"]
        v, m4 = u.var(ddof=1), np.mean((u - u.mean()) ** 4)
        zs.append((v - s**2 * np.exp(2 * s**2)) / np.sqrt((m4 - v**2) / len(u)))
    z = float(np.max(np.abs(zs)))
    rows.append(_row("3.2 (log δ, ε) mechanism", "max |z|, Var(u) vs s²·exp(2s²)", z, "< 3", z < 3,
                     "Var(u | δ) = s²/δ² integrated over log δ ~ N(0, s²)"))
    # 3.3 (T, H): accepted draws feasible
    margin = min(float(np.min(1 - np.abs(d["H"]) / np.tanh(core.B / d["delta"]))) for (c, s), d in samples.items()
                 if c == "(T, H)")
    rows.append(_row("3.3 (T, H) truncation", "min (1 − |H|/h(T)) over accepted draws", margin, "> 0", margin > 0))
    # 3.4 (log δ, ε/δ): independence -> every dependence measure within 3 SE of 0
    g = tab[tab.coord == "(log δ, ε/δ)"]
    zmax = float(max((g.spearman_TS / g.spearman_TS_se).abs().max(), (g.spearman_TabsS / g.spearman_TabsS_se).abs().max(),
                     (g.dcor2u / g.dcor2u_se).abs().max()))
    rows.append(_row("3.4 (T, S) independence", "max |measure / SE| for (log δ, ε/δ), all s", zmax, "< 3.5",
                     zmax < 3.5, "5 s × 3 measures; this coordinate is independent by construction"))
    return rows


# ---------------------------------------------------------------- main
def main():
    for d in ("figs", "tables", "data"):
        (HERE / d).mkdir(exist_ok=True)
    samples = all_samples()
    tab = dependence_table(samples)
    tab.to_csv(HERE / "tables" / "step3_dependence.csv", index=False, float_format="%.5g")
    fig_dependence(tab, HERE / "figs" / "step3_dependence.png")
    fig_ranges(tab, HERE / "figs" / "step3_ranges.png")
    fig_scatter(samples, HERE / "figs" / "step3_scatter.png")
    write_json(tab, samples, HERE / "data" / "step3.json")
    cols = ["coord", "s", "n_degenerate", "spearman_TS", "spearman_TabsS", "dcor2u", "dcor2u_se", "rejection_rate",
            "T_q05", "T_q95", "R95_q95", "R05_q95"]
    pd.set_option("display.width", 200)
    print(tab[cols].round(4).to_string(index=False))
    for r in step3_checks(samples, tab):
        print(r["passed"], r["check"], "|", r["metric"], r["value"])


if __name__ == "__main__":
    main()
