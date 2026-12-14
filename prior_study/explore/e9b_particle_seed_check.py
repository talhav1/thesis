"""E9b — importance-sampling stability check for E9: same datasets (Clear × Bruceton), a fresh particle set.
Run:  python prior_study/explore/e9b_particle_seed_check.py   (writes explore/e9b_output.txt)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import e9_estimation_pilot as e
OUT = []
P = e.make_particles(np.random.default_rng([*e.SEED, 777]))
ok = np.isfinite(P["q95"]) & np.isfinite(P["lT2"]) & np.isfinite(P["log_jT"]) & np.isfinite(P["q05"])
S95 = e.Sorted(np.where(ok, P["q95"], 0))
ppf, cdf = e.TRUTHS["Clear"]
drng = np.random.default_rng([*e.SEED, 1])
# replay E9's dataset stream: Normal (Bruceton, Oracle) come first, then Clear Bruceton
for tn in ("Normal",):
    for r in range(e.R_REP): e.bruceton(drng, e.TRUTHS[tn][1])
    for r in range(e.R_REP): e.oracle(drng, e.TRUTHS[tn][1], e.TRUTHS[tn][0])
lp = {n: np.where(ok, e.shape_logprior(P, n) + P["lp_ls"] - P["lq"], -np.inf) for n in e.PRIORS}
ranks = {n: [] for n in e.PRIORS}; meds = {n: [] for n in e.PRIORS}
for r in range(e.R_REP):
    xs, ys = e.bruceton(drng, cdf); ll = e.loglik(P, xs, ys)
    for n in e.PRIORS:
        lw = lp[n] + ll; w = np.exp(lw - lw.max())
        ranks[n].append(S95.rank(w, ppf(0.95))); meds[n].append(S95.quantiles(w, [0.5])[0])
import pandas as pd
ref = pd.read_csv(os.path.join(os.path.dirname(__file__), "e9_raw.csv.gz"))
ref = ref[(ref.truth == "Clear") & (ref.design == "Bruceton")]
for n in e.PRIORS:
    rk = np.array(ranks[n]); g = ref[ref.prior == n].sort_values("rep")
    c_new = ((rk > .05) & (rk < .95)).mean(); c_old = ((g.q95_rank > .05) & (g.q95_rank < .95)).mean()
    s = (f"{n:9s} coverage particle set 1 {c_old:.3f}, set 2 {c_new:.3f}; max |Δ rank| {np.abs(rk - g.q95_rank.values).max():.3f}, "
         f"median |Δ posterior median q95| {np.median(np.abs(np.array(meds[n]) - g.q95_med.values)):.4f}")
    print(s); OUT.append(s)
open(os.path.join(os.path.dirname(__file__), "e9b_output.txt"), "w").write("\n".join(OUT) + "\n")
