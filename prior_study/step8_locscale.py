"""Step 8 — Location–scale coordinates (RQ8).

Shape priors: R and P-D-P (config.STEP8_SHAPES, from Step 5).
Location–scale priors (Sec. 3.6), in reference units (probit curve with median 0, IQR 1):
    LS-σ (parametric):  mu ~ N(0, s_m^2),  log sigma ~ N(log sigma0, s_s^2)
    LS-Q (quantile):    m  ~ N(0, s_m^2),  log IQR   ~ N(0, s_s^2)
    s_m = s_s = 0.25, sigma0 = 1/(2z). Both independent of (T, S); identical at probit shape.

Common random numbers: within a shape prior, LS-σ and LS-Q use the same shape draws and
the same two standard normals (z_m, z_s), so every LS-σ vs LS-Q difference is caused by
the coordinate system alone.

Per run (2 shapes × 2 LS specs, 20,000 draws):
    Spearman ρ(log IQR, T), ρ(log IQR, |S|), ρ(m, S)                          (bootstrap SE)
    90% intervals of m, IQR, q95 = m + IQR·R95, q05 = m − IQR·R05            (bootstrap SE)
    Var(log(q95 − m)) = Var(log IQR) + Var(log R95) + 2 Cov                   (shares)
Catalog conversion table: IQR/σ and (m − μ)/σ of each Step 2 curve's anchor-matched SAS,
and σ relative to the probit-equivalent scale IQR/(2z).

Outputs: tables/step8_locscale.csv, tables/step8_catalog_conversion.csv,
         figs/step8_scatter.png, figs/step8_intervals.png, data/step8.json
Checks: step8_checks()

Run:  python prior_study/step8_locscale.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy import stats

import config
import core
from step2_catalog import catalog_table

HERE = Path(__file__).resolve().parent
STEP = 8
N_BOOT = 200
QS = (0.05, 0.5, 0.95)
INTERVAL_KEYS = ["m", "IQR", "q95", "q05"]
LS_COLORS = {"LS-σ": "#d1495b", "LS-Q": "#257de0"}
N_PAGE = 1500           # draws exported for the page (scatter); first 50 are the CDF draws


# ---------------------------------------------------------------- sampling
def all_samples():
    """{(shape, ls): dict} with shape draws, LS draws and derived quantities."""
    streams = config.rng_for_step(STEP).spawn(len(config.STEP8_SHAPES))
    out = {}
    for shape, st in zip(config.STEP8_SHAPES, streams):
        d = core.sample_TS(config.N_DRAWS, st, **config.PRIOR_SET[shape])
        z_m, z_s = st.standard_normal((2, config.N_DRAWS))
        r = core.ratios(d["delta"], d["u"])
        for ls, spec in config.LS_SPECS.items():
            l = core.sample_LS(spec, d["delta"], d["u"], z_m, z_s, config.LS_SM, config.LS_SS, config.SIGMA0)
            out[(shape, ls)] = dict(**{**d, **r, **l}, z_m=z_m, z_s=z_s,
                                   q95=l["m"] + l["IQR"] * r["R95"], q05=l["m"] - l["IQR"] * r["R05"])
    return out


# ---------------------------------------------------------------- measures
def _spearman(a, b):
    return stats.spearmanr(a, b).statistic


def dependence(d):
    return {"rho_logIQR_T": (np.log(d["IQR"]), d["T"]),
            "rho_logIQR_absS": (np.log(d["IQR"]), np.abs(d["S"])),
            "rho_m_S": (d["m"], d["S"])}


def decomposition(d):
    y_i, y_r = np.log(d["IQR"]), np.log(d["R95"])
    y = np.log(d["q95"] - d["m"])
    c = np.cov(np.vstack([y_i, y_r]), ddof=1)
    var = np.var(y, ddof=1)
    return dict(var_log_upper=var, share_logIQR=c[0, 0] / var, share_logR95=c[1, 1] / var,
                share_cov=2 * c[0, 1] / var, corr_logIQR_logR95=c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]),
                identity_err=abs(var - (c[0, 0] + c[1, 1] + 2 * c[0, 1])))


def run_table(samples):
    rng = np.random.default_rng([config.GLOBAL_SEED, STEP, 999])     # bootstrap stream
    rows = []
    n = config.N_DRAWS
    for (shape, ls), d in samples.items():
        row = dict(shape=shape, ls=ls)
        idx = [rng.integers(0, n, n) for _ in range(N_BOOT)]
        for k, (a, b) in dependence(d).items():
            row[k] = _spearman(a, b)
            row[k + "_se"] = np.std([_spearman(a[i], b[i]) for i in idx], ddof=1)
        for k in INTERVAL_KEYS:
            x = d[k]
            est = np.quantile(x, QS)
            se = np.array([np.quantile(x[i], QS) for i in idx]).std(axis=0, ddof=1)
            for p, e, s in zip(QS, est, se):
                row[f"{k}_q{int(p * 100):02d}"], row[f"{k}_q{int(p * 100):02d}_se"] = e, s
            row[f"{k}_width90"] = est[2] - est[0]
        row.update(decomposition(d))
        rows.append(row)
    return pd.DataFrame(rows)


def conversion_table():
    """IQR/σ, (m − μ)/σ of each catalog curve's anchor-matched SAS (Step 2 inversion)."""
    cat = catalog_table()
    c = core.conversions(cat["delta"].values, cat["u"].values)
    out = pd.DataFrame(dict(curve=cat.curve, T=cat["T"], S=cat["S"], delta=cat["delta"], u=cat["u"],
                            IQR_sigma=c["IQR_sigma"], m_offset=c["m_offset"]))
    # sigma relative to the probit-equivalent scale IQR/(2z): sigma / (IQR/(2z)) = 2z / (IQR/sigma)
    out["sigma_over_probit_eq"] = 2 * core.Z / out.IQR_sigma
    # median offset in IQR units: (m − mu)/IQR
    out["m_offset_IQR"] = out.m_offset / out.IQR_sigma
    return out


# ---------------------------------------------------------------- figures
def fig_scatter(samples, tab, path, shape="P-D-P", n_show=3000):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, constrained_layout=True)
    t = tab.set_index(["shape", "ls"])
    edges = np.quantile(samples[(shape, "LS-Q")]["T"], np.linspace(0, 1, 21))
    for ax, ls in zip(axes, config.LS_SPECS):
        d = samples[(shape, ls)]
        T, y = d["T"], np.log(d["IQR"])
        ax.scatter(T[:n_show], y[:n_show], s=4, alpha=0.3, color=LS_COLORS[ls], lw=0)
        b = np.digitize(T, edges[1:-1])
        mids = [np.median(T[b == k]) for k in range(20)]
        meds = [np.median(y[b == k]) for k in range(20)]
        ax.plot(mids, meds, color="k", lw=2, label="binned median")
        ax.axhline(0, color="0.6", lw=0.8, ls="--")
        ax.axvline(core.T0, color="0.6", lw=0.8, ls=":")
        r, se = t.loc[(shape, ls), "rho_logIQR_T"], t.loc[(shape, ls), "rho_logIQR_T_se"]
        ax.set(xscale="log", xlabel="T (log scale; dotted = probit T₀)",
               title=f"{ls}  (shape prior {shape})   Spearman ρ(log IQR, T) = {r:+.3f} ± {se:.3f}")
        ax.set_xticks([2.1, 2.4, 3, 4, 6, 10, 20]); ax.set_xticklabels(["2.1", "2.4", "3", "4", "6", "10", "20"])
        ax.set_xlim(2.02, np.quantile(T, 0.995))
    axes[0].set_ylabel("log IQR  (reference units; dashed = reference IQR 1)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle(f"Step 8 — implied log IQR vs. tail spread T, first {n_show:,} of {config.N_DRAWS:,} draws",
                 fontsize=12)
    fig.savefig(path, dpi=150); plt.close(fig)


def fig_intervals(tab, path):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), constrained_layout=True, sharey=True)
    labels = {"m": "median m", "IQR": "IQR", "q95": "q₀.₉₅ = m + IQR·R₉₅", "q05": "q₀.₀₅ = m − IQR·R₀₅"}
    runs = list(tab.itertuples())
    ys = np.arange(len(runs))[::-1]
    for ax, k in zip(axes, INTERVAL_KEYS):
        for y, r in zip(ys, runs):
            lo, med, hi = getattr(r, f"{k}_q05"), getattr(r, f"{k}_q50"), getattr(r, f"{k}_q95")
            ax.plot([lo, hi], [y, y], color=LS_COLORS[r.ls], lw=3)
            ax.plot(med, y, "o", color="k", ms=4)
        ref = dict(m=0.0, IQR=1.0, q95=1.2193, q05=-1.2193)[k]   # reference probit curve
        ax.axvline(ref, color="0.6", ls=":", lw=1)
        ax.set_title(labels[k], fontsize=11)
        if k == "IQR":
            ax.set_xscale("log")
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
    axes[0].set_yticks(ys, [f"{r.shape} × {r.ls}" for r in runs])
    fig.suptitle("Step 8 — implied 90% intervals (dot = median; dotted = reference probit curve), "
                 "reference units", fontsize=12)
    fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- checks
def _row(check, metric, value, threshold, passed, note=""):
    return dict(step=STEP, check=check, metric=metric,
                value=f"{value:.3e}" if isinstance(value, float) else value,
                threshold=threshold, passed="PASS" if passed else "FAIL", note=note)


def step8_checks(samples=None, tab=None):
    samples = samples or all_samples()
    tab = run_table(samples) if tab is None else tab
    rows = []
    n = config.N_DRAWS
    # 8.1 the two specs coincide at probit shape (exact, common random numbers)
    rng = np.random.default_rng([config.GLOBAL_SEED, STEP, 1])
    z = rng.standard_normal((2, 1000))
    one, zero = np.ones(1000), np.zeros(1000)
    a = core.sample_LS("sigma", one, zero, *z, config.LS_SM, config.LS_SS, config.SIGMA0)
    b = core.sample_LS("Q", one, zero, *z, config.LS_SM, config.LS_SS, config.SIGMA0)
    err = max(float(np.max(np.abs(a[k] - b[k]))) for k in ("mu", "sigma", "m", "IQR"))
    rows.append(_row("8.1 specs agree at probit", "max |LS-σ − LS-Q| in μ, σ, m, IQR at (δ, u) = (1, 0)", err,
                     "< 1e-12", err < 1e-12, "same (z_m, z_s); reference curve sigma0 = 1/(2z)"))
    # 8.2 calibration: analytic (stated probabilities) and MC (each spec's own coordinates)
    pm = 2 * stats.norm.cdf(0.41 / config.LS_SM) - 1
    ps = 2 * stats.norm.cdf(np.log(1.51) / config.LS_SS) - 1
    err_an = max(abs(pm - 0.9), abs(ps - 0.9))
    rows.append(_row("8.2 LS calibration", "analytic |P − 0.9|, |m| < 0.41 and IQR within ×1.51", float(err_an),
                     "< 2e-3", err_an < 2e-3, f"P = {pm:.4f}, {ps:.4f} (plan's values are 2-decimal roundings)"))
    zs = []
    for shape in config.STEP8_SHAPES:
        ds, dq = samples[(shape, "LS-σ")], samples[(shape, "LS-Q")]
        for x, mean, sd in [(ds["mu"], 0, config.LS_SM), (np.log(ds["sigma"]), np.log(config.SIGMA0), config.LS_SS),
                            (dq["m"], 0, config.LS_SM), (np.log(dq["IQR"]), 0, config.LS_SS)]:
            zs += [(x.mean() - mean) / (sd / np.sqrt(n)), (x.std(ddof=1) / sd - 1) / np.sqrt(1 / (2 * (n - 1)))]
    zmax = float(np.max(np.abs(zs)))
    rows.append(_row("8.2 LS calibration", "max |z|, mean and sd of μ, log σ (LS-σ) and m, log IQR (LS-Q)", zmax,
                     "< 3.5", zmax < 3.5, "2 shape priors × 2 normals × (mean, sd) = 8 distinct tests (LS-σ and LS-Q share z_m, z_s)"))
    # 8.3 LS-Q: no dependence between (m, IQR) and shape, by construction
    zq = []
    for shape in config.STEP8_SHAPES:
        r = tab.set_index(["shape", "ls"]).loc[(shape, "LS-Q")]
        zq += [r[k] / r[k + "_se"] for k in ("rho_logIQR_T", "rho_logIQR_absS", "rho_m_S")]
    zmax = float(np.max(np.abs(zq)))
    rows.append(_row("8.3 LS-Q independence", "max |ρ / SE|, three Spearman measures under LS-Q", zmax, "< 3.5",
                     zmax < 3.5, "2 shape priors × 3 measures"))
    # 8.4 absolute quantiles: m + IQR·R95 equals Q(0.95) from (μ, σ, ε, δ); decomposition identity
    err_q, err_id = 0.0, 0.0
    for (shape, ls), d in samples.items():
        sl = slice(0, 2000)
        q95 = core.sas_quantile(0.95, d["mu"][sl], d["sigma"][sl], d["eps"][sl], d["delta"][sl])
        q05 = core.sas_quantile(0.05, d["mu"][sl], d["sigma"][sl], d["eps"][sl], d["delta"][sl])
        q50 = core.sas_quantile(0.5, d["mu"][sl], d["sigma"][sl], d["eps"][sl], d["delta"][sl])
        iqr = (core.sas_quantile(0.75, d["mu"][sl], d["sigma"][sl], d["eps"][sl], d["delta"][sl])
               - core.sas_quantile(0.25, d["mu"][sl], d["sigma"][sl], d["eps"][sl], d["delta"][sl]))
        scale = np.maximum(1.0, np.abs(q95))
        err_q = max(err_q, float(np.max(np.abs(q95 - d["q95"][sl]) / scale)), float(np.max(np.abs(q05 - d["q05"][sl]) / np.maximum(1.0, np.abs(q05)))),
                    float(np.max(np.abs(q50 - d["m"][sl]))), float(np.max(np.abs(iqr / d["IQR"][sl] - 1))))
    err_id = float(tab.identity_err.max() / tab.var_log_upper.min())
    rows.append(_row("8.4 absolute quantiles", "max rel. |Q(p; μ, σ, ε, δ) − decomposition| for m, IQR, q95, q05",
                     err_q, "< 1e-10", err_q < 1e-10, "first 2,000 draws of each run, Q evaluated directly"))
    rows.append(_row("8.4 absolute quantiles", "Var(log(q95−m)) − [Var log IQR + Var log R95 + 2 Cov], relative",
                     err_id, "< 1e-10", err_id < 1e-10, "algebraic identity on the sample"))
    # 8.5 catalog conversion: closed form equals the matched SAS's own IQR/σ and (q3 − μ)/σ
    conv = conversion_table()
    err = 0.0
    for name, qf, _ in config.CATALOG:
        q = [qf(p) for p in core.anchor_levels()]
        mu, sigma, eps, delta = core.params_from_anchors(*q)
        c = conv.set_index("curve").loc[name]
        err = max(err, abs((q[3] - q[1]) / sigma - c.IQR_sigma), abs((q[2] - mu) / sigma - c.m_offset))
    pr = conv.set_index("curve").loc["Probit"]
    err_p = max(abs(pr.IQR_sigma - 2 * core.Z), abs(pr.sigma_over_probit_eq - 1), abs(pr.m_offset))
    rows.append(_row("8.5 catalog conversion", "max |closed form − matched SAS's IQR/σ, (q₃ − μ)/σ|", float(err),
                     "< 1e-10", err < 1e-10, "8 catalog curves (anchor-matched SAS)"))
    rows.append(_row("8.5 catalog conversion", "probit: |IQR/σ − 2z|, |σ/(IQR/2z) − 1|, |(m−μ)/σ|", float(err_p),
                     "< 1e-10", err_p < 1e-10, ""))
    return rows


# ---------------------------------------------------------------- main
def main():
    samples = all_samples()
    tab = run_table(samples)
    conv = conversion_table()
    tab.to_csv(HERE / "tables" / "step8_locscale.csv", index=False, float_format="%.5g")
    conv.to_csv(HERE / "tables" / "step8_catalog_conversion.csv", index=False, float_format="%.6g")
    fig_scatter(samples, tab, HERE / "figs" / "step8_scatter.png")
    fig_intervals(tab, HERE / "figs" / "step8_intervals.png")
    draws = {}
    for shape in config.STEP8_SHAPES:
        d = samples[(shape, "LS-Q")]
        sl = slice(0, N_PAGE)
        draws[shape] = {k: np.round(d[k][sl], 8).tolist() for k in ("delta", "u", "z_m", "z_s")}
    (HERE / "data" / "step8.json").write_text(json.dumps(dict(
        provenance=config.provenance(), seed=[config.GLOBAL_SEED, STEP],
        ls=dict(s_m=config.LS_SM, s_s=config.LS_SS, sigma0=config.SIGMA0),
        table=tab.to_dict(orient="records"), conversion=conv.to_dict(orient="records"), draws=draws),
        ensure_ascii=False))
    pd.set_option("display.width", 250)
    cols = ["shape", "ls", "rho_logIQR_T", "rho_logIQR_absS", "rho_m_S", "IQR_q05", "IQR_q95", "m_q05", "m_q95",
            "q95_q05", "q95_q50", "q95_q95", "q05_q05", "q05_q95", "share_logIQR", "share_logR95", "share_cov"]
    print(tab[cols].round(3).to_string(index=False))
    print(conv.round(4).to_string(index=False))
    for r in step8_checks(samples, tab):
        print(r["passed"], r["check"], "|", r["metric"], r["value"], r["note"])


if __name__ == "__main__":
    main()
