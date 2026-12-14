"""E9 — Estimation pilot: does a prior's Step 7 class predict q0.95 coverage? (plan §7.5 #15, #16)

Outside the prior-only scope; a pilot to test the two hypotheses the prior study hands to the
follow-up, so they can be presented as findings rather than expectations:
  #16  a prior that places the truth "outside" its central 90% (Step 7) under-covers q0.95 when n = 30
       trials barely update the shape; R ≈ old prior A (E4) so R should under-cover the Clear truth as A
       did; R-wide-S (which holds every non-normal catalog curve) should not.
  #15  posterior / prior SD of R95, log(T − 2), atanh S per design (is the shape updated at all?).

Model: 4-parameter SAS in (m, log IQR, T, S) coordinates. Location–scale prior shared by every shape
prior: m ~ N(0, 1), log IQR ~ N(0, 0.5²) (truth units: median 0, IQR 1 — wider than LS-Q's 0.25 so the
location–scale prior is not doing the work). Shape priors (densities written in (η = log δ, u = ε/δ)):
  A        η ~ N(0, .25²), ε ~ N(0, .25²)       (old design-comparison prior; (log δ, ε) coordinates)
  R        log(T − 2) ~ N(a, b²), atanh S ~ N(0, c²)
  R-wide-S R with c × 2.5
  P-D-P    R with b, c × 2
  P-Dir    R with S centred at +0.5
Posterior by importance sampling: one fixed set of M proposal particles (wide in every coordinate) is
reweighted to each prior by the density ratio and to each dataset by its likelihood, so all priors see
the same particles and the same datasets (common random numbers). ESS is reported per cell.

Truths (standardised to median 0, IQR 1): Normal, Clear (ε = 0.6, η = −0.36, the design-comparison
"Clear"), SAS-heavy (T = 3, S = 0), Lognormal (σ_ln = 0.5).
Designs, n = 30: Bruceton (step = probit-equivalent σ of the truth = 1/(2z), start at the true median);
Oracle-tail fixed design (22 trials at p = .05–.85, 8 at p = .90–.99, as in the design comparison).
Coverage is read off the rank statistic (CLAUDE.md §4): 0.05 < P(q < q_true | data) < 0.95.

Pilot tier: R_REP datasets per truth × design. Run:  python prior_study/explore/e9_estimation_pilot.py
"""
import sys, os, subprocess, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm

import core, config as C

HERE = Path(__file__).resolve().parent
OUT = []
def say(s=""):
    print(s, flush=True); OUT.append(s)

SEED = [C.GLOBAL_SEED, 109]
M = int(os.environ.get("E9_M", 300_000))
R_REP = int(os.environ.get("E9_R", 400))
N_TRIALS = 30
Z95 = norm.ppf(0.95)

# ------------------------------------------------------------------ particles (proposal)
def lognorm_pdf(x, m, s):
    return norm.logpdf(x, m, s)

@np.errstate(all="ignore")
def make_particles(rng):
    # proposal: t4 in every coordinate, wide
    t = stats.t(4)
    sc = dict(eta=0.8, u=0.8, m=1.0, lI=0.5)
    eta, u, m, lI = (sc[k] * t.rvs(M, random_state=rng) for k in ("eta", "u", "m", "lI"))
    lq = sum(t.logpdf(v / sc[k]) - np.log(sc[k]) for k, v in zip(("eta", "u", "m", "lI"), (eta, u, m, lI)))
    delta = np.exp(eta); x = core.B / delta; eps = u * delta
    IQR = np.exp(lI)
    sigma = IQR / (2 * np.cosh(u) * np.sinh(x))
    mu = m - sigma * np.sinh(u)
    T = 2 * np.cosh(x); S = np.tanh(u)
    q95 = mu + sigma * np.sinh((core.A95 + eps) / delta)
    q05 = mu + sigma * np.sinh((-core.A95 + eps) / delta)
    R95 = (q95 - m) / IQR
    with np.errstate(divide="ignore"):
        lT2 = np.log(T - 2)
    # Jacobian |d log(T-2) / d eta| = 2 x sinh x / (T - 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_jT = np.log(2 * x * np.sinh(x)) - lT2
    # log prior density of location-scale (shared)
    lp_ls = norm.logpdf(m, 0, 1) + norm.logpdf(lI, 0, 0.5)
    P = dict(eta=eta, u=u, m=m, lI=lI, delta=delta, eps=eps, mu=mu, sigma=sigma, T=T, S=S,
             q95=q95, q05=q05, R95=R95, lT2=lT2, log_jT=log_jT, lq=lq, lp_ls=lp_ls)
    return P

def shape_logprior(P, name):
    eta, u, delta = P["eta"], P["u"], P["delta"]
    if name == "A":
        return norm.logpdf(eta, 0, .25) + norm.logpdf(u * delta, 0, .25) + np.log(delta)
    base = dict(R=C.R, **{"P-D-P": C.PRIOR_SET["P-D-P"], "P-Dir": C.PRIOR_SET["P-Dir"]})
    if name == "R-wide-S":
        pr = dict(C.R); pr["sS"] = C.R["sS"] * 2.5
    else:
        pr = base[name]
    # atanh S = u, so the u density is the atanh-S density directly
    return norm.logpdf(P["lT2"], pr["mT"], pr["sT"]) + P["log_jT"] + norm.logpdf(u, pr["mS"], pr["sS"])

PRIORS = ["A", "R", "R-wide-S", "P-D-P", "P-Dir"]

# ------------------------------------------------------------------ truths
def std_truth(ppf, cdf):
    med, iqr = ppf(0.5), ppf(0.75) - ppf(0.25)
    return (lambda p: (ppf(p) - med) / iqr), (lambda x: cdf(med + iqr * np.asarray(x)))

def sas_truth(eps, delta):
    return std_truth(lambda p: core.sas_quantile(p, 0, 1, eps, delta),
                     lambda x: core.sas_cdf(x, 0, 1, eps, delta))

dH = core.delta_from_T(3.0)
LN = stats.lognorm(0.5)
TRUTHS = {
    "Normal":    sas_truth(0.0, 1.0),
    "Clear":     sas_truth(0.6, np.exp(-0.36)),
    "SAS-heavy": sas_truth(0.0, dH),
    "Lognormal": std_truth(LN.ppf, LN.cdf),
}

# ------------------------------------------------------------------ designs
STEP_B = 1 / (2 * core.Z)
ORACLE_P = np.r_[np.repeat([.05, .15, .30, .50], 4), np.repeat([.70, .85], 3), np.repeat([.90, .95, .97, .99], 2)]
assert len(ORACLE_P) == N_TRIALS

def bruceton(rng, cdf):
    x = 0.0; xs = np.empty(N_TRIALS); ys = np.empty(N_TRIALS)
    for i in range(N_TRIALS):
        y = float(rng.random() < cdf(x)); xs[i], ys[i] = x, y
        x = x - STEP_B if y else x + STEP_B
    return xs, ys

def oracle(rng, cdf, ppf):
    xs = ppf(ORACLE_P); ys = (rng.random(N_TRIALS) < cdf(xs)).astype(float)
    return xs, ys

@np.errstate(all="ignore")
def loglik(P, xs, ys):
    lv, inv = np.unique(np.round(xs, 12), return_inverse=True)
    k1 = np.bincount(inv, weights=ys, minlength=len(lv)); k = np.bincount(inv, minlength=len(lv))
    ll = np.zeros(M)
    for x, a, n in zip(lv, k1, k):
        zz = np.sinh(P["delta"] * np.arcsinh((x - P["mu"]) / P["sigma"]) - P["eps"])
        if a: ll += a * norm.logcdf(zz)
        if n - a: ll += (n - a) * norm.logsf(zz)
    return ll

class Sorted:
    """Weighted quantiles / ranks for a fixed particle quantity: sort once."""
    def __init__(self, v):
        self.o = np.argsort(v, kind="stable"); self.vs = v[self.o]
    def quantiles(self, w, ps):
        cw = np.cumsum(w[self.o]); cw /= cw[-1]
        return self.vs[np.minimum(np.searchsorted(cw, ps), len(cw) - 1)]
    def rank(self, w, true):
        k = np.searchsorted(self.vs, true); return w[self.o[:k]].sum() / w.sum()

def wsd(w, v):
    """robust spread: weighted 5–95% range (prior SDs of R95 are dominated by extreme draws, E4)."""
    o = np.argsort(v, kind="stable"); cw = np.cumsum(w[o]); cw /= cw[-1]
    lo, hi = v[o][np.searchsorted(cw, [0.05, 0.95])]
    return hi - lo

def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    P = make_particles(rng)
    ok = np.isfinite(P["q95"]) & np.isfinite(P["lT2"]) & np.isfinite(P["log_jT"]) & np.isfinite(P["q05"])
    say(f"E9 — estimation pilot. seed {SEED}, M = {M} particles ({(~ok).sum()} non-finite dropped), "
        f"R = {R_REP} per truth × design, n = {N_TRIALS}")
    lw_prior = {}
    for name in PRIORS:
        lp = shape_logprior(P, name) + P["lp_ls"] - P["lq"]
        lp[~ok] = -np.inf
        lw_prior[name] = lp
    S95, S05, SR = Sorted(np.where(ok, P["q95"], 0)), Sorted(np.where(ok, P["q05"], 0)), Sorted(np.where(ok, P["R95"], 0))

    # prior summaries: ESS of the prior itself, prior percentile of each truth's R95 (Step 7 style)
    say(""); say("prior check: prior ESS (of M), prior pct of truth R95, class (50/90/out)")
    prior_info = {}
    for name in PRIORS:
        w = np.exp(lw_prior[name] - lw_prior[name].max())
        ess = w.sum() ** 2 / (w ** 2).sum()
        sd = dict(R95=wsd(w, np.where(ok, P["R95"], 0)), lT2=wsd(w, np.where(ok, P["lT2"], 0)), u=wsd(w, P["u"]))
        line = f"  {name:9s} ESS {ess:8.0f} |"
        prior_info[name] = dict(sd=sd)
        for tn, (ppf, cdf) in TRUTHS.items():
            r95 = ppf(0.95)  # standardised: median 0, IQR 1
            pct = SR.rank(w, r95)
            cls = "50" if 0.25 <= pct <= 0.75 else ("90" if 0.05 <= pct <= 0.95 else "out")
            prior_info[name][tn] = (pct, cls)
            line += f" {tn} {pct:.3f} ({cls})"
        say(line)

    rows = []
    drng = np.random.default_rng([*SEED, 1])
    for tn, (ppf, cdf) in TRUTHS.items():
        q95t, q05t, R95t = ppf(0.95), ppf(0.05), ppf(0.95)
        for dn in ("Bruceton", "Oracle-tail"):
            for r in range(R_REP):
                xs, ys = bruceton(drng, cdf) if dn == "Bruceton" else oracle(drng, cdf, ppf)
                ll = loglik(P, xs, ys)
                for name in PRIORS:
                    lw = lw_prior[name] + ll
                    w = np.exp(lw - lw.max())
                    ess = w.sum() ** 2 / (w ** 2).sum()
                    q5, q50, q95_ = S95.quantiles(w, [0.05, 0.5, 0.95])
                    rows.append(dict(truth=tn, design=dn, rep=r, prior=name, ess=ess,
                                     q95_med=q50, q95_lo=q5, q95_hi=q95_, q95_rank=S95.rank(w, q95t),
                                     q05_rank=S05.rank(w, q05t), R95_rank=SR.rank(w, R95t),
                                     sd_R95=wsd(w, np.where(ok, P["R95"], 0)),
                                     sd_lT2=wsd(w, np.where(ok, P["lT2"], 0)), sd_u=wsd(w, P["u"]),
                                     frac_tail=(ys[xs >= q95t]).size / N_TRIALS))
            say(f"  done {tn} × {dn}  ({time.time() - t0:.0f} s)")
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "e9_raw.csv.gz", index=False)

    cov = lambda rk: ((rk > 0.05) & (rk < 0.95)).mean()
    summ = []
    for (tn, dn, name), g in df.groupby(["truth", "design", "prior"], sort=False):
        ppf = TRUTHS[tn][0]
        c95 = cov(g.q95_rank); c05 = cov(g.q05_rank)
        summ.append(dict(truth=tn, design=dn, prior=name, prior_pct_R95=prior_info[name][tn][0],
                         step7_class=prior_info[name][tn][1],
                         cov_q95=c95, se_cov_q95=np.sqrt(c95 * (1 - c95) / len(g)),
                         cov_q05=c05, bias_q95=(g.q95_med - ppf(0.95)).mean(),
                         se_bias_q95=(g.q95_med - ppf(0.95)).std(ddof=1) / np.sqrt(len(g)),
                         width_q95=(g.q95_hi - g.q95_lo).median(),
                         sdratio_R95=(g.sd_R95 / prior_info[name]["sd"]["R95"]).median(),
                         sdratio_lT2=(g.sd_lT2 / prior_info[name]["sd"]["lT2"]).median(),
                         sdratio_atanhS=(g.sd_u / prior_info[name]["sd"]["u"]).median(),
                         ess_min=g.ess.min(), ess_med=g.ess.median(), n=len(g)))
    sm = pd.DataFrame(summ); sm.to_csv(HERE / "e9_summary.csv", index=False)

    say(""); say("--- q0.95: coverage (90%, rank) ± SE, bias ± SE, median width; q0.05 coverage; post/prior 90%-range ratio (R95, log(T-2), atanh S); ESS min/median ---")
    for (tn, dn), g in sm.groupby(["truth", "design"], sort=False):
        say(f"[{tn} × {dn}]  true q0.95 = {TRUTHS[tn][0](0.95):.3f}")
        for _, s in g.iterrows():
            say(f"  {s.prior:9s} pct {s.prior_pct_R95:.3f} ({s.step7_class:>3s}) | cov95 {s.cov_q95:.3f}±{s.se_cov_q95:.3f} "
                f"bias {s.bias_q95:+.3f}±{s.se_bias_q95:.3f} width {s.width_q95:5.2f} | cov05 {s.cov_q05:.3f} | "
                f"SDr {s.sdratio_R95:.2f} {s.sdratio_lT2:.2f} {s.sdratio_atanhS:.2f} | ESS {s.ess_min:6.0f} {s.ess_med:7.0f}")

    # paired coverage difference R-wide-S vs R (and vs A) per cell
    say(""); say("--- paired q0.95 coverage differences (R-wide-S − R, R − A), ± SE ---")
    for (tn, dn), g in df.groupby(["truth", "design"], sort=False):
        piv = g.pivot(index="rep", columns="prior", values="q95_rank")
        c = (piv > 0.05) & (piv < 0.95)
        d1 = (c["R-wide-S"].astype(float) - c["R"]); d2 = (c["R"].astype(float) - c["A"])
        say(f"  {tn:9s} {dn:11s}  R-wide-S − R {d1.mean():+.3f} ± {d1.std(ddof=1)/np.sqrt(len(d1)):.3f}   "
            f"R − A {d2.mean():+.3f} ± {d2.std(ddof=1)/np.sqrt(len(d2)):.3f}")

    # step 7 class vs coverage
    say(""); say("--- Step 7 class of the truth vs q0.95 coverage (all cells) ---")
    for cls, g in sm.groupby("step7_class"):
        say(f"  {cls:>3s}: n cells {len(g):2d}, coverage mean {g.cov_q95.mean():.3f}, min {g.cov_q95.min():.3f}, max {g.cov_q95.max():.3f}")
    rho = stats.spearmanr(np.abs(sm.prior_pct_R95 - 0.5), sm.cov_q95)
    say(f"  Spearman ρ(|prior pct − 0.5|, coverage) = {rho.correlation:+.2f} (p = {rho.pvalue:.3g}, {len(sm)} cells)")

    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE).decode().strip()
    except Exception:
        commit = "?"
    say(""); say(f"commit {commit} (dirty: script not yet committed), runtime {time.time() - t0:.0f} s")
    (HERE / "e9_output.txt").write_text("\n".join(OUT) + "\n")

if __name__ == "__main__":
    main()
