"""Step 6 — Prior predictive distributions (RQ6).

Per prior (config.PRIOR_SET, Step 5 order): 20,000 draws for summaries, the first
50 shown as CDFs standardized to median 0, IQR 1 (probit overlaid).
Extremity: share of draws with R95 > 3 or R05 > 3 (config.STEP6_EXTREME, ~2.5× probit).

Outputs: figs/step6_cdf_draws.png, tables/step6_ratio_distributions.csv, data/step6.json
Checks: step6_checks()

Run:  python prior_study/step6_predictive.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

import config
import core

HERE = Path(__file__).resolve().parent
STEP = 6
KEYS = ["T", "H", "R95", "R05", "D"]
P_GRID = np.concatenate([np.geomspace(1e-4, 0.25, 120), np.linspace(0.25, 0.75, 61)[1:-1],
                         1 - np.geomspace(0.25, 1e-4, 120)])
EXTREME_COLOR, NORMAL_COLOR = "#f47230", "#257de0"
X_LIM = (-6, 6)


def standardized_quantile(p, delta, u):
    """x(p) = (Q(p) − median) / IQR for SAS with σ = 1 (μ, σ cancel)."""
    q = np.sinh(np.arcsinh(norm.ppf(p))[:, None] / delta[None, :] + u[None, :])
    return (q - np.sinh(u)[None, :]) / (2 * np.cosh(u) * np.sinh(core.B / delta))[None, :]


def all_samples():
    streams = config.rng_for_step(STEP).spawn(len(config.PRIOR_SET))
    out = {}
    for (pid, hp), st in zip(config.PRIOR_SET.items(), streams):
        d = core.sample_TS(config.N_DRAWS, st, **hp)
        r = core.ratios(d["delta"], d["u"])
        out[pid] = {**d, **r, "extreme": (r["R95"] > config.STEP6_EXTREME) | (r["R05"] > config.STEP6_EXTREME)}
    return out


def ratio_table(samples):
    rows = []
    n = config.N_DRAWS
    for pid, d in samples.items():
        row = dict(id=pid)
        for k in KEYS:
            row.update({f"{k}_q{q}": v for q, v in zip(("05", "50", "95"), np.quantile(d[k], [0.05, 0.5, 0.95]))})
        for name, hit in [("extreme", d["extreme"]), ("R95_gt3", d["R95"] > 3), ("R05_gt3", d["R05"] > 3)]:
            p = hit.mean()
            row[f"share_{name}"], row[f"share_{name}_se"] = p, np.sqrt(max(p * (1 - p), 1 / n) / n)
        row["extreme_in_50_shown"] = int(d["extreme"][:config.N_DISPLAY].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def fig_cdfs(samples, tab, path):
    ids = list(config.PRIOR_SET)
    fig, axes = plt.subplots(3, 3, figsize=(15, 12), constrained_layout=True, sharex=True, sharey=True)
    probit_x = (norm.ppf(P_GRID)) / (2 * norm.ppf(0.75))
    t = tab.set_index("id")
    for ax, pid in zip(axes.flat, ids):
        d = samples[pid]
        sl = slice(0, config.N_DISPLAY)
        X = standardized_quantile(P_GRID, d["delta"][sl], d["u"][sl])
        ext = d["extreme"][sl]
        for j in np.argsort(ext):   # extreme drawn last (on top)
            ax.plot(X[:, j], P_GRID, color=EXTREME_COLOR if ext[j] else NORMAL_COLOR,
                    lw=1.1 if ext[j] else 0.8, alpha=0.9 if ext[j] else 0.45)
        ax.plot(probit_x, P_GRID, color="k", lw=2, label="probit")
        ax.axvline(-0.5, color="0.8", lw=0.6); ax.axvline(0.5, color="0.8", lw=0.6)
        s, se = t.loc[pid, "share_extreme"], t.loc[pid, "share_extreme_se"]
        k = int(round(s * config.N_DRAWS))
        ax.set_title(f"{pid}   extreme: {100*s:.2f}% ± {100*se:.2f}  ({k:,}/{config.N_DRAWS:,});  "
                     f"{ext.sum()}/{config.N_DISPLAY} shown",
                     fontsize=11, color=config.R_COLOR if pid == "R" else "k")
        ax.set(xlim=X_LIM, ylim=(0, 1))
    for ax in axes[-1]:
        ax.set_xlabel("standardized x  (median 0, IQR 1; gray lines = quartiles)")
    for ax in axes[:, 0]:
        ax.set_ylabel("F(x)")
    handles = [plt.Line2D([], [], color="k", lw=2, label="probit"),
               plt.Line2D([], [], color=NORMAL_COLOR, lw=1.2, label="prior draw"),
               plt.Line2D([], [], color=EXTREME_COLOR, lw=1.5, label="extreme draw (R₉₅ > 3 or R₀₅ > 3)")]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=11)
    fig.suptitle(f"Step 6 — {config.N_DISPLAY} standardized CDF draws per prior; extreme share from "
                 f"{config.N_DRAWS:,} draws (±1 MC SE)", fontsize=13)
    fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- checks
def _row(check, metric, value, threshold, passed, note=""):
    return dict(step=STEP, check=check, metric=metric,
                value=f"{value:.3e}" if isinstance(value, float) else value,
                threshold=threshold, passed="PASS" if passed else "FAIL", note=note)


def step6_checks(samples=None, tab=None):
    samples = samples or all_samples()
    tab = ratio_table(samples) if tab is None else tab
    rows = []
    # 6.1 displayed curves are standardized, and their 0.95 / 0.05 points equal the closed-form R's
    e_std, e_r = 0.0, 0.0
    for pid, d in samples.items():
        sl = slice(0, config.N_DISPLAY)
        X = standardized_quantile(np.array([0.05, 0.25, 0.5, 0.75, 0.95]), d["delta"][sl], d["u"][sl])
        e_std = max(e_std, np.abs(X[2]).max(), np.abs(X[3] - X[1] - 1).max())
        e_r = max(e_r, np.abs(X[4] - d["R95"][sl]).max(), np.abs(-X[0] - d["R05"][sl]).max())
    rows.append(_row("6.1 standardization", "max |median|, |IQR − 1| of displayed curves", float(e_std), "< 1e-12",
                     e_std < 1e-12, "9 priors × 50 curves"))
    rows.append(_row("6.1 standardization", "max |curve quantile − closed-form R95/R05|", float(e_r), "< 1e-12",
                     e_r < 1e-12, "the curves shown are the draws counted"))
    # 6.2 symmetric priors (S centered at 0): P(R95 > 3) = P(R05 > 3)
    zs = []
    for pid, hp in config.PRIOR_SET.items():
        if hp["mS"] == 0.0:
            d = samples[pid]
            a, b = (d["R95"] > 3), (d["R05"] > 3)
            diff = a.astype(float) - b.astype(float)       # paired
            if diff.std() > 0:
                zs.append(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))))
    z = float(np.max(np.abs(zs)))
    rows.append(_row("6.2 symmetry", "max |z|, P(R95>3) − P(R05>3) for S-centered priors", z, "< 3.5", z < 3.5,
                     f"{len(zs)} priors (paired difference)"))
    # 6.3 extreme share agrees with Step 5's distribution of the same quantity (independent draws)
    s5 = pd.read_csv(HERE / "tables" / "step5_prior_set.csv").set_index("id")
    zs = []
    for pid, d in samples.items():
        for k in ("R95", "R05"):
            q95 = s5.loc[pid, f"{k}_q95"]   # Step 5's 95th pct: P(X > q95) should be 0.05 here
            p = (d[k] > q95).mean()
            zs.append((p - 0.05) / np.sqrt(0.05 * 0.95 * (1 / len(d[k]) + 1 / len(d[k]))))
    z = float(np.max(np.abs(zs)))
    rows.append(_row("6.3 agreement with Step 5", "max |z|, share above Step 5's 95th pct vs 0.05", z, "< 3.5",
                     z < 3.5, "9 priors × R95, R05; conservative SE (both samples' variance)"))
    return rows


def main():
    samples = all_samples()
    tab = ratio_table(samples)
    tab.to_csv(HERE / "tables" / "step6_ratio_distributions.csv", index=False, float_format="%.5g")
    fig_cdfs(samples, tab, HERE / "figs" / "step6_cdf_draws.png")
    pts = np.array([0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999])
    curves = {pid: dict(delta=np.round(d["delta"][:config.N_DISPLAY], 8).tolist(),
                        u=np.round(d["u"][:config.N_DISPLAY], 8).tolist(),
                        extreme=d["extreme"][:config.N_DISPLAY].astype(int).tolist()) for pid, d in samples.items()}
    (HERE / "data" / "step6.json").write_text(json.dumps(dict(
        provenance=config.provenance(), seed=[config.GLOBAL_SEED, STEP], threshold=config.STEP6_EXTREME,
        table=tab.to_dict(orient="records"), display_draws=curves, check_points=pts.tolist()), ensure_ascii=False))
    pd.set_option("display.width", 250)
    print(tab[["id", "share_extreme", "share_extreme_se", "share_R95_gt3", "share_R05_gt3", "extreme_in_50_shown",
               "H_q05", "H_q95", "T_q95"]].round(4).to_string(index=False))
    for r in step6_checks(samples, tab):
        print(r["passed"], r["check"], "|", r["metric"], r["value"])


if __name__ == "__main__":
    main()
