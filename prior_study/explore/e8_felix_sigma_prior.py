"""E8 — Validate the reading of Felix's "σ prior with median below the truth" finding (plan §7.3 #12).

Claim under test (plan §7.3, from his Tables 9–10): the finding is a centring × width interaction of
a lognormal σ prior — at τ = 0.6 the prior centred on the true σ is best; at τ = 0.9 a median at σ/2 is
best, because the wide right-skewed prior pulls the posterior median of σ up when n = 25 Bruceton
trials say little about σ.

Setting (Felix §3–4, standardised): probit truth μ = 0, σ = 1 (his μ = 1000, σ = 50; MSEs below are
multiplied by 50² to compare with his tables). Bruceton up-and-down, step = σ, start at μ, n = 25.
Prior μ ~ N(0, 4²) (his c = 0 centre), log σ ~ N(log σ_c, τ²), independent. Posterior on a 2-D grid
(μ × log σ), point estimate = posterior median, as in Felix. Separation datasets (no overlap of
responses) are counted and the main table drops them, as Felix does; the kept-all table is reported too.

Added beyond Felix: (i) bias of the posterior median (tests the "pulled up" mechanism directly);
(ii) 90% coverage from the rank statistic (plan §7.5 #17 asks for coverage, not only MSE);
(iii) a "mean-centred" prior, median σ·exp(−τ²/2), whose prior MEAN is the true σ — if the mechanism is
the right skew of the lognormal, this should recover most of the gap at τ = 0.9.

Pilot tier: R = 2000 datasets, common random numbers across priors. MC SE by bootstrap over datasets.
Run:  python prior_study/explore/e8_felix_sigma_prior.py   (writes explore/e8_output.txt, e8_felix.csv)
"""
import sys, os, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
OUT = []
def say(s=""):
    print(s); OUT.append(s)

SEED = [20261213, 108]
R = 2000
N = 25
Z99, Z95 = norm.ppf(0.99), norm.ppf(0.95)
SCALE = 50.0  # Felix's sigma_true, to put MSEs on his scale

# grid
MU = np.linspace(-8, 8, 321)
LS = np.linspace(np.log(0.03), np.log(30), 301)
MUg, LSg = np.meshgrid(MU, LS, indexing="ij")
SIGg = np.exp(LSg)
Q99g = MUg + norm.ppf(0.99) * SIGg
Q95g = MUg + norm.ppf(0.95) * SIGg

def bruceton(rng, n=N, step=1.0, start=0.0):
    x = start; xs = np.empty(n); ys = np.empty(n, int)
    for i in range(n):
        y = int(rng.random() < norm.cdf(x))      # truth mu=0, sigma=1
        xs[i], ys[i] = x, y
        x = x - step if y == 1 else x + step
    return xs, ys

def separated(xs, ys):
    if ys.all() or (~ys.astype(bool)).all():
        return True
    return xs[ys == 0].max() < xs[ys == 1].min()

def loglik(xs, ys):
    lv, inv = np.unique(xs, return_inverse=True)
    k1 = np.bincount(inv, weights=ys, minlength=len(lv))
    k = np.bincount(inv, minlength=len(lv))
    ll = np.zeros_like(MUg)
    for x, a, m in zip(lv, k1, k):
        zz = (x - MUg) / SIGg
        ll += a * norm.logcdf(zz) + (m - a) * norm.logsf(zz)
    return ll

_ORD = {}
def post_quantile_stats(w, val, true):
    """posterior median and rank P(val < true | data) for a grid quantity (grid sort order cached)."""
    key = id(val)
    if key not in _ORD:
        v = val.ravel(); o = np.argsort(v, kind="stable")
        _ORD[key] = (o, v[o], v < true)
    o, vs, below = _ORD[key]
    ww = w.ravel(); cw = np.cumsum(ww[o])
    med = vs[min(np.searchsorted(cw, 0.5), len(vs) - 1)]
    rank = ww[below.ravel()].sum()
    return med, rank

# priors: (label, sigma_c, tau)
PRIORS = []
for tau in (0.6, 0.9):
    for sc in (0.25, 0.5, 1.0, 3.0):
        PRIORS.append((f"med {sc*SCALE:g}, τ {tau}", sc, tau))
    PRIORS.append((f"mean-centred (med {np.exp(-tau**2/2)*SCALE:.1f}), τ {tau}", np.exp(-tau**2 / 2), tau))

def main():
    rng = np.random.default_rng(SEED)
    logp_mu = norm.logpdf(MUg, 0, 4)
    rows = []
    for r in range(R):
        xs, ys = bruceton(rng)
        sep = separated(xs, ys)
        ll = loglik(xs, ys)
        for lab, sc, tau in PRIORS:
            lp = ll + logp_mu + norm.logpdf(LSg, np.log(sc), tau)   # density in log sigma
            w = np.exp(lp - lp.max()); w /= w.sum()
            s_med, s_rank = post_quantile_stats(w, SIGg, 1.0)
            q99_med, q99_rank = post_quantile_stats(w, Q99g, Z99)
            q95_med, q95_rank = post_quantile_stats(w, Q95g, Z95)
            mass_edge = w[:, :3].sum() + w[:, -3:].sum() + w[:3].sum() + w[-3:].sum()
            rows.append(dict(rep=r, prior=lab, sigma_c=sc, tau=tau, sep=sep,
                             s_med=s_med, s_rank=s_rank, q99_med=q99_med, q99_rank=q99_rank,
                             q95_med=q95_med, q95_rank=q95_rank, edge=mass_edge))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "e8_felix.csv", index=False)

    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE).decode().strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], cwd=HERE) != 0
    except Exception:
        commit, dirty = "?", True
    say(f"E8 — Felix σ-prior replication. seed {SEED}, R = {R}, n = {N}, commit {commit}{' (dirty)' if dirty else ''}")
    say(f"separated datasets: {df.groupby('rep').sep.first().sum()} of {R} "
        f"({df.groupby('rep').sep.first().mean():.3f}); max grid-edge mass {df.edge.max():.2e}")

    boot_idx = np.random.default_rng([*SEED, 1]).integers(0, R, (300, R))
    def summarise(d, tag):
        say(""); say(f"--- {tag}: MSE ×50² (bootstrap SE), bias of posterior median (σ units), 90% coverage ---")
        say(f"{'prior':34s} {'σ MSE':>13s} {'x.99 MSE':>15s} {'σ bias':>7s} {'x.99 bias':>9s} {'cov σ':>6s} {'cov x.99':>8s} {'cov x.95':>8s}")
        out = []
        for lab, sc, tau in PRIORS:
            g = d[d.prior == lab].set_index("rep").sort_index()
            es = (g.s_med - 1.0).values; eq = (g.q99_med - Z99).values
            ms, mq = (es**2).mean() * SCALE**2, (eq**2).mean() * SCALE**2
            reps = np.arange(len(g))
            bi = boot_idx % len(g)
            ses = (es[bi]**2).mean(1).std() * SCALE**2; seq = (eq[bi]**2).mean(1).std() * SCALE**2
            cov = lambda rk: ((rk > 0.05) & (rk < 0.95)).mean()
            c_s, c_q, c_q5 = cov(g.s_rank), cov(g.q99_rank), cov(g.q95_rank)
            say(f"{lab:34s} {ms:7.0f} ±{ses:4.0f} {mq:8.0f} ±{seq:4.0f} {es.mean():+7.3f} {eq.mean():+9.3f} {c_s:6.3f} {c_q:8.3f} {c_q5:8.3f}")
            out.append(dict(subset=tag, prior=lab, tau=tau, sigma_c=sc, mse_sigma=ms, se_mse_sigma=ses,
                            mse_x99=mq, se_mse_x99=seq, bias_sigma=es.mean(), bias_x99=eq.mean(),
                            cov_sigma=c_s, cov_x99=c_q, cov_x95=c_q5, n=len(g)))
        return out
    summ = summarise(df[~df.sep], "separation dropped (Felix)") + summarise(df, "all datasets")
    pd.DataFrame(summ).to_csv(HERE / "e8_summary.csv", index=False)

    # paired differences for the two key comparisons (separation dropped)
    d = df[~df.sep]
    say(""); say("--- paired MSE differences, x.99 (×50², separation dropped; negative = first is better) ---")
    def paired(a, b):
        ga = d[d.prior == a].set_index("rep").sort_index(); gb = d[d.prior == b].set_index("rep").sort_index()
        diff = ((ga.q99_med - Z99)**2 - (gb.q99_med - Z99)**2).values * SCALE**2
        say(f"{a:34s} − {b:34s}: {diff.mean():+7.0f} ± {diff.std(ddof=1)/np.sqrt(len(diff)):4.0f}")
    paired("med 50, τ 0.6", "med 25, τ 0.6")
    paired("med 50, τ 0.9", "med 25, τ 0.9")
    paired("med 50, τ 0.6", "med 25, τ 0.9")
    paired(f"mean-centred (med {np.exp(-0.81/2)*SCALE:.1f}), τ 0.9", "med 25, τ 0.9")
    paired(f"mean-centred (med {np.exp(-0.81/2)*SCALE:.1f}), τ 0.9", "med 50, τ 0.9")

    (HERE / "e8_output.txt").write_text("\n".join(OUT) + "\n")

if __name__ == "__main__":
    main()
