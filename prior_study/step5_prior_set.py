"""Step 5 — Representative prior set (RQ5).

Priors: config.PRIOR_SET (3×3 grid cells P-C-P … P-D-P, plus P-Sym, P-Dir) and P0
(point mass at probit, reference values only). All in R's family:
log(T−2) ~ N(mT, sT²), atanh S ~ N(mS, sS²), independent.

Per prior: implied 90% intervals (and medians) of R95, R05, D — stated in quantile
terms — plus T and S for reference. Bootstrap MC SE on every quantile.

Outputs: tables/step5_prior_set.csv, figs/step5_intervals.png
Checks: step5_checks()

Run:  python prior_study/step5_prior_set.py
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

HERE = Path(__file__).resolve().parent
STEP = 5
QS = [0.05, 0.5, 0.95]
KEYS = ["R95", "R05", "D", "T", "S"]
N_BOOT = 200
GROUP_COLORS = {"P": "#257de0", "H": "#f47230", "L": "#00b894", "named": "#6a4ce2"}


def center_of(pid):
    return {"P-Sym": "named", "P-Dir": "named"}.get(pid, pid.split("-")[-1] if pid != "R" else "P")


def all_samples():
    streams = config.rng_for_step(STEP).spawn(len(config.PRIOR_SET))
    out = {}
    for (pid, hp), st in zip(config.PRIOR_SET.items(), streams):
        d = core.sample_TS(config.N_DRAWS, st, **hp)
        out[pid] = {**d, **core.ratios(d["delta"], d["u"])}
    return out


def p0_values():
    r = core.ratios(1.0, 0.0)
    return dict(R95=r["R95"], R05=r["R05"], D=0.0, T=core.T0, S=0.0)


def interpretation(row):
    return (f"With probability 0.9: the 95th percentile lies {row['R95_q05']:.2f}–{row['R95_q95']:.2f} IQRs above the median; "
            f"the 5th percentile lies {row['R05_q05']:.2f}–{row['R05_q95']:.2f} IQRs below it; "
            f"upper minus lower tail length D is {row['D_q05']:+.2f} to {row['D_q95']:+.2f} IQRs "
            f"(median {row['D_q50']:+.2f}).")


def prior_table(samples):
    rng = np.random.default_rng([config.GLOBAL_SEED, STEP, 999])
    rows = []
    for pid, hp in config.PRIOR_SET.items():
        d = samples[pid]
        row = dict(id=pid, mT=hp["mT"], sT=hp["sT"], mS=hp["mS"], sS=hp["sS"],
                   T_center=2 + np.exp(hp["mT"]), S_center=np.tanh(hp["mS"]))
        for k in KEYS:
            x = d[k]
            est = np.quantile(x, QS)
            boot = np.array([np.quantile(x[rng.integers(0, len(x), len(x))], QS) for _ in range(N_BOOT)])
            for p, e, s in zip(QS, est, boot.std(axis=0, ddof=1)):
                row[f"{k}_q{int(p*100):02d}"], row[f"{k}_q{int(p*100):02d}_se"] = e, s
        row["interpretation"] = interpretation(row)
        rows.append(row)
    p0 = p0_values()
    rows.append(dict(id="P0", mT=config.R_A, sT=0.0, mS=0.0, sS=0.0, T_center=core.T0, S_center=0.0,
                     **{f"{k}_q{q}": p0[k] for k in KEYS for q in ("05", "50", "95")},
                     interpretation=(f"Point mass at probit: the 95th and 5th percentiles lie exactly "
                                     f"{p0['R95']:.2f} IQRs from the median; D = 0.")))
    return pd.DataFrame(rows)


def fig_intervals(tab, path):
    t = tab[tab.id != "P0"].iloc[::-1]
    p0 = p0_values()
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), constrained_layout=True, sharey=True)
    y = np.arange(len(t))
    for ax, k, lab in zip(axes, ["R95", "R05", "D"],
                          ["R₉₅: 95th pct above median (IQRs)", "R₀₅: 5th pct below median (IQRs)",
                           "D = R₉₅ − R₀₅ (IQRs)"]):
        for yi, (_, r) in zip(y, t.iterrows()):
            col = config.R_COLOR if r.id == "R" else GROUP_COLORS[center_of(r.id)]
            ax.plot([r[f"{k}_q05"], r[f"{k}_q95"]], [yi, yi], color=col, lw=4, solid_capstyle="round")
            ax.plot(r[f"{k}_q50"], yi, "o", color="w", mec=col, mew=2, ms=8)
        ax.axvline(p0[k], color="k", lw=1, ls=":")
        ax.set(xlabel=lab, xscale="log" if k != "D" else "linear")
        if k != "D":
            ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.5, 0.75, 1, 1.5, 2, 3, 4, 5]))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(axis="x", color="0.9")
    axes[0].set_yticks(y, t.id)
    handles = [plt.Line2D([], [], color=c, lw=4, label=l) for c, l in
               [(GROUP_COLORS["P"], "Probit center"), (GROUP_COLORS["H"], "Heavy center (T = 3)"),
                (GROUP_COLORS["L"], "Left-skew center (S = −0.5)"), (GROUP_COLORS["named"], "P-Sym, P-Dir"),
                (config.R_COLOR, "R")]] + [plt.Line2D([], [], color="k", ls=":", label="P0 (probit)")]
    fig.legend(handles=handles, frameon=False, fontsize=10, loc="outside lower center", ncols=6)
    fig.suptitle("Step 5 — prior set: implied central 90% intervals (bar) and medians (circle)", fontsize=13)
    fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- checks
def _row(check, metric, value, threshold, passed, note=""):
    return dict(step=STEP, check=check, metric=metric,
                value=f"{value:.3e}" if isinstance(value, float) else value,
                threshold=threshold, passed="PASS" if passed else "FAIL", note=note)


def step5_checks(samples=None, tab=None):
    samples = samples or all_samples()
    tab = prior_table(samples) if tab is None else tab
    rows, n = [], config.N_DRAWS
    # 5.1 centers: P(T < T_center) = P(S < S_center) = 0.5
    zs = []
    for pid, hp in config.PRIOR_SET.items():
        d = samples[pid]
        for hit in (d["T"] < 2 + np.exp(hp["mT"]), d["S"] < np.tanh(hp["mS"])):
            zs.append((hit.mean() - 0.5) / np.sqrt(0.25 / n))
    z = float(np.max(np.abs(zs)))
    rows.append(_row("5.1 centers", "max |z|, P(T < T_c) = P(S < S_c) = 0.5", z, "< 3.5", z < 3.5, "9 priors × 2"))
    # 5.2 widths: sample sd of log(T−2) and atanh S vs sT, sS
    zs = []
    for pid, hp in config.PRIOR_SET.items():
        d = samples[pid]
        for x, s in ((np.log(d["T"] - 2), hp["sT"]), (d["u"], hp["sS"])):
            zs.append((x.std(ddof=1) - s) / (s / np.sqrt(2 * (n - 1))))
    z = float(np.max(np.abs(zs)))
    rows.append(_row("5.2 widths", "max |z|, sd(log(T−2)), sd(atanh S) vs prior sds", z, "< 3.5", z < 3.5,
                     "9 priors × 2"))
    # 5.3 Probit column = Step 4 width rows (independent draws; agreement within combined SE)
    s4 = pd.read_csv(HERE / "tables" / "step4_comparison.csv").set_index("id")
    t5 = tab.set_index("id")
    zs = []
    for p5, p4 in (("P-C-P", "W×0.5"), ("R", "R"), ("P-D-P", "W×2")):
        for k in ("R95", "R05"):
            for q in ("05", "50", "95"):
                c = f"{k}_q{q}"
                zs.append((t5.loc[p5, c] - s4.loc[p4, c]) / np.hypot(t5.loc[p5, c + "_se"], s4.loc[p4, c + "_se"]))
    z = float(np.max(np.abs(zs)))
    rows.append(_row("5.3 reuse of Step 4", "max |z|, Probit column vs Step 4 width rows", z, "< 3.5", z < 3.5,
                     "3 priors × R95, R05 × q05, q50, q95 (independent streams)"))
    return rows


def main():
    samples = all_samples()
    tab = prior_table(samples)
    tab.to_csv(HERE / "tables" / "step5_prior_set.csv", index=False, float_format="%.5g")
    fig_intervals(tab, HERE / "figs" / "step5_intervals.png")
    pd.set_option("display.width", 250)
    cols = ["id", "T_center", "S_center", "R95_q05", "R95_q50", "R95_q95", "R05_q05", "R05_q50", "R05_q95",
            "D_q05", "D_q50", "D_q95", "T_q95"]
    print(tab[cols].round(3).to_string(index=False))
    for r in step5_checks(samples, tab):
        print(r["passed"], r["check"], "|", r["metric"], r["value"])


if __name__ == "__main__":
    main()
