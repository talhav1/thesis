# Prior study — results note (draft, built step by step)

## Step 0 — Implementation verification

- **Question:** do `core.py` formulas match the SAS definition, and does prior R hit its calibration targets?
- **Computed:** 9 checks (`tables/checks.csv`): probit values; closed forms vs. root-finding on the SAS CDF (1,000 random parameter sets, δ ∈ [0.3, 3], u ∈ [−2, 2]); anchor inversion round trip; location–scale invariance; prior R analytic + 20,000-draw MC calibration.
- **Result:** 9/9 pass. Worst errors: closed forms 6e-14 (tol 1e-8); round trip 1.8e-12 (tol 1e-10); invariance 4e-14 (tol 1e-12). R: a = −0.8857, b = 0.8056, c = 0.2803; MC P(T<4) = 0.9732 (SE 0.0011), P(|S|<0.5) = 0.9480 (SE 0.0015).
- **Surprises:** none. Plan's printed probit values are 3-decimal roundings (T₀ = 2.4124, R₉₅ = 1.2193).
- **Run:** seed [20261213, 0]; provenance `91a390d-dirty code:c6765bc47287` (code hash pins the exact code; see config.provenance).

## Step 1 — Parameters, differences and ratios (RQ1)

- **Question:** how do (δ, u) — equivalently (T, S) — determine IQR, W, U, L and the ratios?
- **Computed:** contours of R₉₅, R₀₅, R₉₉, D, H over T ∈ [2.02, 5], S ∈ [−0.9, 0.9] (`figs/step1_contours.png`); IQR, W, U, L vs δ and u at σ = 1 (`figs/step1_differences.png`); sensitivities at probit (`tables/step1_sensitivity.csv`); parameter-effect table at 20 generic and 20 symmetric base points (`tables/step1_parameter_effects.csv`). Checks 1.1–1.4 pass.
- **Result:** hypothesis holds, in an exact factorized form: (R₉₅ + R₀₅)/2 = sinh(A₉₅/δ) / (2 sinh(B/δ)) depends on T alone for every S; D = S·(cosh(A₉₅/δ) − 1)/sinh(B/δ) and H = S·h(T), so S sets the sign and T scales the magnitude. At probit: ∂R₉₅/∂T = ∂R₀₅/∂T = 0.515; ∂R₉₅/∂S = −∂R₀₅/∂S = 0.686 (+0.1 in S moves the 95th percentile 0.069 IQR outward and the 5th 0.069 IQR inward).
- **Parameter effects:** in (T, S) each coordinate is clean — T leaves median and S unchanged, S leaves T unchanged. In (δ, ε), changing δ with ε fixed also changes S, H, D and the median (except at S = 0) — the mechanism behind the Step 3 hypothesis.
- **Surprises:** (1) asymmetry is not determined by S alone — the same S gives a larger D at heavier tails, so "moderate skew" in S is more extreme in quantile terms when T is large. (2) On the short side, the tail ratio is non-monotone in T: for S = −0.5, R₉₅ falls from 0.95 (T = 2.02) to 0.87 (T = 2.3) and then rises; for S = −0.8, the minimum is 0.61 at T = 3.3 (mirror image for R₀₅ at S > 0). Heavier tails do not always lengthen both tails.
- **Proposed addition (not done):** report the sensitivities per prior sd in R's coordinates (log(T−2), atanh S), which gives the one-sd effect of each prior coordinate in IQR units.
- **Run:** seed [20261213, 1]; provenance in `tables/checks.csv`.

## Step 2 — Standard distributions in ratio space (RQ2)

- **Question:** where do the 8 catalog curves and 3 family paths lie in (T, H, S), and how well does an anchor-matched SAS represent them?
- **Computed:** `tables/step2_catalog.csv` (T, H, S, R's, (δ, u), gaps at 0.95/0.99), `tables/step2_family_paths.csv`, `tables/step2_path_directions.csv`, `figs/step2_TH.png`. Checks 2.1–2.5 pass.
- **Result:** near-normal curves sit close to T₀ = 2.41 (Beta(5,8) 2.31, logistic 2.65); skewed curves: cloglog S = −0.45, lognormal S = +0.59. Gap at q₀.₉₅ ≤ 0.004 IQR for every catalog curve (≤ 0.011 on all paths) — but this is near-automatic, because p₂ = 0.948 is almost at 0.95. Gap at q₀.₉₉ is the informative one: logistic −0.08, cloglog +0.08, lognormal −0.31 IQR; on the paths up to −1.21 (lognormal σ_ln = 1) and −0.47 (t₃). Large gaps are negative: beyond the anchors, matched SAS puts the far tail too close to the median.
- **Directions (approved rule: S-monotone paths only):** lognormal positive (ρ_s = 1.00: heavier ↔ more right-skewed); Weibull negative (ρ_s = −0.70; S monotone, T not); Student t on S = 0. The two recorded directions conflict.
- **Surprises:** (1) the §3.4 inversion matches 4 of the 5 anchor degrees of freedom (median, IQR, W, U − L); the inner asymmetry (q₄ + q₂ − 2q₃) is free, with misfit up to 0.05 IQR (lognormal). My first version of check 2.2 assumed all 5 anchors match; it was re-specified, not loosened. (2) The conflicting directions suggest dependence is between T and |S| rather than T and S (mirroring a curve flips the sign of S but not T), which a Gaussian copula on (log(T − 2), atanh S) cannot express.
- **Decision (Tal, 2026-12-13):** Step 4 dependence row runs both ρ = +0.5 and ρ = −0.5, labeled illustrative, since the recorded directions conflict. **Proposed addition (not done):** lower-tail gaps at 0.05 / 0.01 (cloglog's long tail is the lower one).
- **Run:** seed n/a (deterministic); provenance in `tables/checks.csv`.

## Step 3 — Coordinates and induced dependence (RQ3)

- **Question:** does the coordinate system of an "independent" prior induce T–S dependence?
- **Computed:** 3 coordinates × s ∈ {0.1, 0.25, 0.5, 0.75, 1}, 20,000 draws each, shared log δ ~ N(0, s²). `tables/step3_dependence.csv`, `figs/step3_dependence.png`, `figs/step3_ranges.png`, `figs/step3_scatter.png`, `data/step3.json`. Checks 3.1–3.4 pass.
- **Result:** hypothesis confirmed for two of three. (log δ, ε): dependence grows with s — ρ(T, |S|) = 0.10, 0.25, 0.45, 0.59, 0.70; dCor² 0.003 → 0.11. (log δ, ε/δ): none at any s (all measures within 2.6 SE of 0). (T, H): weak *negative* dependence, ρ(T, |S|) = −0.08 to −0.23 (largest at s = 0.5), rejection rate 0, 0.1%, 8.9%, 24.6%, 37.0%.
- **Ranges:** at s = 0.25 the three agree (R₉₅ 90% range ≈ 0.95–1.7). At s = 1 they diverge: (log δ, ε) pushes the short-side tail down (R₉₅ 5th pct 0.23 vs 0.60); (T, H) truncation removes light-tailed draws and stretches T (95th pct 44.9 vs 26.9).
- **Surprises:** (1) Spearman ρ(T, S) is ≈ 0 for all three (|ρ| ≤ 0.018): every prior here is symmetric in S given T, so dependence lives in |S|. I added ρ(T, |S|) for this reason (marked "added"); dCor (plan) agrees. (2) The (T, H) dependence is mostly not from truncation: at s = 0.1 there are no rejections, yet ρ(T, |S|) = −0.08, because S = H/h(T) inflates |S| for light tails (small h). (3) 64 draws (0.3%) in (log δ, ε) at s = 1 have |S| = 1 in float64 (u > 19); counted, not dropped.
- **Process note:** the first run failed check 3.4 (max z = 4.7, from dCor). Cause: an SE estimated from 10 subsamples is noisy (|z| > 3 in 6.7% of pure-null simulations). Fixed by using 50 subsamples (z now 2.6); the threshold was not changed.
- **Role:** supports (T, S) — equivalently (log δ, ε/δ) — as the coordinate system for Steps 4–7.
- **Run:** seed [20261213, 3] (spawned streams per cell); provenance in `tables/checks.csv`.

## Step 4 — Family, width and dependence (RQ4)

- **Question:** at a fixed probit center, how much do the implied tail ratios depend on the prior's family, width and dependence?
- **Computed:** 7 rows (width ×0.5/×1/×2; T family log δ ~ N(0, 0.375²); S family scaled Beta(6.92, 6.92); copula ρ = ±0.5), 20,000 draws each; q05/q50/q95/q99 of T, R₉₅, R₀₅, R₉₉ with bootstrap SE. `tables/step4_comparison.csv`, `figs/step4_densities.png`, `data/step4.json`. Checks 4.1–4.4 pass.
- **Result — width dominates:** R₉₉ 95th pct = 2.31 / 3.44 / 10.65 for width ×0.5 / ×1 / ×2 (R₉₅: 1.49 / 1.95 / 4.14). Doubling the widths multiplies the far-tail upper quantile by ~3; halving cuts it by a third.
- **Family — no detectable difference** at 20,000 draws: every family-vs-R gap in the 95th/99th pct of T, R₉₅, R₉₉ is within 2.1 SE (largest: T-fam R₉₉ 99th pct +0.30, z = 2.1). Exact T quantiles confirm: the two T families agree to 0.06 through the 99th pct and separate only beyond it (99.99th: 10.3 vs 12.8). The hypothesis "families differ in the far tail" holds only past the 99.9th percentile.
- **Dependence — moderate and directional:** ρ = +0.5 lengthens the upper tail and shortens the lower (R₉₅ 95th pct 1.95 → 2.24, R₀₅ → 1.67, z ≥ 13); ρ = −0.5 is the mirror image. T and the medians are unchanged. Illustrative magnitude only (Step 2: conflicting directions).
- **Ordering of effects on the tails:** width ≫ dependence ≫ family.
- **Surprise:** dependence does not widen R₉₅ overall; it reallocates spread between the two tails, so its effect is invisible in T and in symmetric summaries.
- **Role for Step 5:** family = R's normal families (no reason to change); widths ×0.5 / ×1 / ×2 as planned.
- **Run:** seed [20261213, 4] (spawned streams per row; bootstrap stream [.., 4, 999]); provenance in `tables/checks.csv`.

## Step 5 — Representative prior set (RQ5)

- **Question:** do the 3 × 3 grid cells plus P0, P-Sym and P-Dir span the range and give distinct quantile-term interpretations?
- **Computed:** 9 priors × 20,000 draws; 90% intervals and medians of R₉₅, R₀₅, D (plus T, S) with bootstrap SE; one-sentence interpretation per prior. `tables/step5_prior_set.csv`, `figs/step5_intervals.png`. Checks 5.1–5.3 pass (5.3: Probit column reproduces the Step 4 width rows within MC).
- **Result:** yes, with one redundancy. Examples — R: 95th pct 0.93–1.94 IQRs above the median, D −0.70 to +0.70; P-C-P: 1.05–1.49, D ±0.32; P-D-P: 0.78–4.38, D ±2.1; P-C-H: 1.19–2.11; P-C-L: 0.78–1.03 above / 1.33–1.94 below, D entirely negative (−1.09 to −0.38).
- **Distinctions that matter:** P-Sym and P-D-P give nearly the same R₉₅ range (≈ 1.0–4.1 vs 0.78–4.4) but differ in D (±0.60 vs ±2.1): "tails may be long but symmetric" vs "anything goes". Both Left-skew priors commit to the sign of the asymmetry (D < 0 over the whole 90% interval, even at R's width).
- **Surprises:** (1) P-Dir is P-R-L mirrored (S center +0.5 vs −0.5, same widths), so it adds only a direction, not a new shape; consider replacing it (e.g. a Heavy + right-skew prior) — supervisor question. (2) Width spreads the tail ratios upward much more than downward (P-D-P R₉₅: −0.43 / +3.2 around the median), because the ratios are bounded below but not above.
- **Run:** seed [20261213, 5] (spawned streams per prior; bootstrap [.., 5, 999]); provenance in `tables/checks.csv`.

## Step 6 — Prior predictive distributions (RQ6)

- **Question:** what curves does each prior generate, and how often are they extreme (R₉₅ > 3 or R₀₅ > 3)?
- **Computed:** 9 priors × 20,000 draws; 50 standardized CDFs per prior (`figs/step6_cdf_draws.png`); T, H, R₉₅, R₀₅, D quantiles and extreme shares with binomial SE (`tables/step6_ratio_distributions.csv`); `data/step6.json`. Checks 6.1–6.3 pass.
- **Result:** hypothesis holds. Extreme share: concentrated P-C-P 0 / 20,000, P-C-L 0, P-C-H 0.19%; R 0.91%; P-R-L 2.2%, P-Dir 2.3%; P-R-H 9.6%, P-Sym 9.6%; diffuse P-D-P 13.5% (11 of the 50 curves shown). With 0 events, the 95% upper bound is 0.015% (3/n).
- **Center matters as much as width:** P-R-H (reference width, Heavy center) is as extreme as P-Sym (T sd ×2) and 10× R.
- **Where the extremes are:** skewed priors put them on one side (P-R-L: 2.17% lower vs 0.03% upper; P-Dir mirror). P-Sym's extremes are mostly *both* tails at once (6.7% of 9.6%), P-D-P's mostly one tail (9.6% of 13.5%) — the Step 5 distinction ("long but symmetric" vs "anything goes"), now visible in the curves.
- **Surprise:** none beyond the above; no prior looks implausible enough to remove, but under P-D-P 5.7% of draws put more than 5% of their mass beyond ±6 IQRs from the median (14.3% put more than 1%; worst draw 28%) — a candidate to narrow if David finds that unrealistic.
- **Run:** seed [20261213, 6] (spawned streams per prior); provenance in `tables/checks.csv`.

## Step 7 — Standard distributions under each prior (RQ7)

- **Question:** where does each catalog curve fall under each prior: central 50%, central 90%, or outside?
- **Computed:** 9 priors × 8 curves; prior percentiles of each curve's R₉₅ and R₀₅ (20,000 draws, binomial SE); exact marginal percentiles of T, S and HPD level (supplement). `tables/step7_matrix.csv`, `figs/step7_heatmaps.png`, `data/step7.json`. Checks 7.1–7.3 pass.
- **Result:** hypothesis holds. Non-normal curves (7) outside the central 90%: concentrated P-C-P 4, P-C-H 5, P-C-L 6; reference R 3, P-R-H 3, P-R-L 6, P-Dir 4, P-Sym 3; diffuse P-D-P 0 (4 central 50%, 3 central 90%) — at the price of a 13.5% extreme share (Step 6).
- **Skew decides membership at reference width:** R and P-R-H exclude exactly the three skewed curves (cloglog, lognormal, SAS-heavy-skew) and contain the four symmetric/mild ones. P-Sym splits the catalog cleanly by symmetry (all 4 symmetric non-normal curves central 50%, all 3 skewed outside). The skewed priors contain their own side only: P-C-L/P-R-L hold cloglog at 50% and exclude nearly everything else (P-C-L excludes probit itself); P-Dir holds lognormal and SAS-heavy-skew at 90%.
- **Matched / mismatched pairs for the follow-up estimation study** (examples): matched — P-C-H × SAS-heavy (50%), P-C-L × cloglog (50%); overconfident and wrong — P-C-P × lognormal, P-C-L × logistic; diffuse — P-D-P × any.
- **Borderline (class could flip within ±2 MC SE):** R × cloglog (R₉₅ pct 0.049 ± 0.0015, at the 0.05 edge) and R × Beta(5,8) (R₀₅ pct 0.244, at the 0.25 edge).
- **Check note:** 7.1's max z = 3.69 (threshold 3.9, set before the run) comes from one cell tested twice (T = 3 for both SAS-heavy curves) under P-Sym, whose T draws have KS p = 0.002. Diagnostic only, not used in results: 200 fresh P-Sym samples give uniform KS p-values (0.5% below 0.01), so this is a chance fluctuation of the planned seed, not a sampler error. The planned seed was kept.
- **Run:** seed [20261213, 7] (spawned streams per prior); provenance in `tables/checks.csv`.

## Step 0 addendum (plan v6) — conversion checks

- **Question:** are the new §3.3 conversions IQR/σ = 2 cosh u sinh x and (m − μ)/σ = sinh u correct?
- **Computed:** check 0.6 (own stream [20261213, 0, 6], so checks 0.1–0.5 reproduce their committed values exactly): plan reference values; probit IQR/σ = 2z exactly; closed form vs. root-finding on the SAS CDF at 1,000 random parameter sets.
- **Result:** 3/3 pass. Probit IQR/σ = 1.3490; T = 3, S = 0 → 2.2361; T₀, S = 0.5 → 1.5577, (m − μ)/σ = 0.5774. Max error vs. numerical 1.4e-14 (tol 1e-8).
- **Surprises:** none.

## Step 8 — Location–scale coordinates (RQ8)

- **Question:** does a location–scale prior in (μ, σ) rather than (median, IQR) induce dependence between scale and shape, and how does that change the implied absolute tail quantiles?
- **Computed:** shape priors R and P-D-P × LS-σ / LS-Q (s_m = s_s = 0.25, σ₀ = 1/(2z)), 20,000 draws per run, with common random numbers (same shape draws and same (z_m, z_s) in both LS specs, so every difference is caused by the coordinates alone). Spearman measures and 90% intervals with bootstrap SE (200); variance decomposition of log(q₀.₉₅ − m); catalog conversion table. `tables/step8_locscale.csv`, `tables/step8_catalog_conversion.csv`, `figs/step8_scatter.png`, `figs/step8_intervals.png`, `data/step8.json`. Checks 8.1–8.5 pass.
- **Result — hypothesis holds for T and the median, only weakly for |S|:** under LS-σ, ρ(log IQR, T) = +0.856 (R) / +0.943 (P-D-P), ρ(m, S) = +0.635 / +0.853, ρ(log IQR, |S|) = +0.069 / +0.150 (all ±≤0.007). Under LS-Q all three are within 1.5 SE of 0.
- **Absolute tail quantiles:** 90% interval of q₀.₉₅ (reference units): R 0.24–4.65 (LS-σ) vs 0.58–2.34 (LS-Q), width ×2.5; P-D-P −0.13–26.7 vs 0.52–4.56, width ×6.6. Same for q₀.₀₅ by symmetry. The implied median interval widens from ±0.41 to ±0.56 (R) and ±0.93 (P-D-P); the implied IQR interval from 0.66–1.50 to 0.45–2.50 (R) and 0.27–6.81 (P-D-P).
- **Decomposition of Var(log(q₀.₉₅ − m)):** LS-Q is additive (covariance share ≈ 0): scale 53% / shape 46% under R, 16% / 84% under P-D-P. LS-σ quadruples the variance under R (0.47 vs 0.12) and multiplies it by 5.5 under P-D-P (2.05 vs 0.37); the covariance term is 31% / 36% of it (corr(log IQR, log R₉₅) = 0.59 / 0.67).
- **Catalog conversion (σ relative to the probit-equivalent scale IQR/(2z)):** logistic 0.78, cloglog 0.76, lognormal 0.63, Beta(5,8) 1.15, SAS-light 1.47, SAS-heavy 0.60, SAS-heavy-skew 0.48. Heavier-than-probit curves have an SAS σ well below their probit-equivalent scale; the median offset (m − μ)/IQR reaches −0.28 (cloglog) and +0.34 (lognormal).
- **Surprises:** (1) under LS-σ × P-D-P, 5% of draws put q₀.₉₅ below the reference median (5th pct −0.13): light-tailed draws (T → 2) shrink the IQR and skewed draws move the median, together enough to cross. (2) The |S| effect on the IQR is small at these widths; the scale–shape coupling under LS-σ is almost entirely through T. (3) Check 8.2's largest z (−3.16, sd of z_s in the P-D-P stream) is near its threshold (3.5, set before the run) — a chance value among 8 distinct tests; the sampler is numpy's standard normal.
- **Recommendation for the follow-up estimation study:** LS-Q. It keeps "independent" meaning independent in quantile terms, and the stated widths (median ±0.41 IQR, IQR within ×1.51) hold for every shape; under LS-σ the same stated widths are re-scaled by the shape draw.
- **For Felix's σ finding:** the conversion table gives one testable reading: if the truth is heavier-tailed than probit, the SAS σ of the truth is below the probit-equivalent σ (0.60× for SAS-heavy), so a σ prior "with median below the true value" may simply be centered on the SAS-correct scale. To test in the follow-up, not concluded here.
- **Run:** seed [20261213, 8] (spawned streams per shape prior; bootstrap [.., 8, 999]); provenance in `tables/checks.csv`.

## Exploratory checks after Step 8 (proposed additions — outside the plan)

Scripts in `explore/` (seeds 1, 2; 400,000 draws). Not part of `checks.csv`. They feed plan §7 (revised 2026-12-14).

- **E1 — what it takes for R to contain the catalog.** Both widths × k (probit center): k = 1 → 3 non-normal curves outside the central 90%, extreme share 0.9%; k = 1.25–1.5 → 2 outside (lognormal, SAS-heavy-skew), 3.2–6.5%; k = 1.75 → 0 outside, 10.2%; k = 2 → 13.8%. Lognormal is always the worst curve (its short lower tail, R₀₅ = 0.82). S width × kS only: kS = 2 → 1 outside (SAS-heavy-skew), 1.9%; kS = 2.5 → 0 outside, 2.4% extreme (P(|S| < 0.5) ≈ 0.57). **Result:** R's binding constraint is the S width; widening S alone contains the catalog at ¼ of the extreme share.
- **E2 — more families in (T, S).** Gamma, Weibull, Gumbel, skew-normal, lognormal, inverse Gaussian, log-logistic, GEV. Most sit at T ≈ 2.3–2.7 while |S| reaches 0.6–0.9 (gamma(1) = exponential: T = 2.65, S = 0.86; skew-normal(10): T = 2.29, S = 0.69; invgauss(2): T = 3.79, S = 0.90). Heavy skewed families (lognormal, inverse Gaussian, log-logistic, GEV ξ < 0) get heavier as |S| grows; Weibull and skew-normal skew at T ≈ T₀ or below. **Result:** no common T–|S| direction; supports independence as the default.
- **E3 — SAS extrapolation from the visited region.** SAS least-squares matched to exact quantiles at 0.10, 0.25, 0.5, 0.75, 0.90 (max misfit ≤ 0.02 IQR); gap at 0.95 / 0.99 in IQR units: logistic −0.02 / −0.12, cloglog +0.03 / +0.12, lognormal −0.07 / −0.43, gamma(2) −0.05 / −0.26, Weibull(1.5) −0.03 / −0.16, t₃ −0.06 / −0.63, invgauss(1) −0.12 / −0.73, lognormal σ_ln = 1 −0.20 / −1.62. **Result:** for q₀.₉₅, SAS misspecification is small when the 0.10–0.90 quantiles are known; the q₀.₉₅ error in practice comes from shape left unidentified by finite data, i.e. from the prior. At q₀.₉₉ the family itself matters.
- **E4 — is "centred at probit" centred in quantile terms?** (`explore/e4_coordinate_centre.py`, seed [20261213, 104], 400,000 draws; rerun with seed 999 agrees to ±0.005.) Prior percentile of the probit R₉₅ at s = 0.25 / 0.5 / 1: (log δ, ε) 0.54 / 0.57 / 0.61 (median R₉₅ −0.02 / −0.06 / −0.15 IQR, R₉₉ −0.04 / −0.13 / −0.31); (T, H) 0.47 / 0.45 / 0.37 (+0.01 / +0.05 / +0.25, R₉₉ +0.56 at s = 1); (T, S) and the R family ≤ 0.52 (shift ≤ 0.03). The prior mean of R₉₅ is unusable for s ≥ 0.75 (> 20 in every coordinate). Design-comparison priors mapped onto the prior set (KS on R₉₅, R₀₅): A ≈ R (0.067), B ≈ P-D-P (0.070), C wider than any prior in the set (26% extreme draws, R₉₉ 95th pct 35). Clear truth (T = 2.88, S = 0.70): R₉₅ percentile A 0.992, R 0.973, B 0.91, C 0.81. **Result:** the coordinate system shifts the tail centre in opposite directions — inward for (log δ, ε), outward for (T, H) — growing with width; only (T, S) stays centred. R behaves like the old prior A on the tail.
- **E5 — visible vs invisible** (`explore/e5_visible_invisible.py`, seed [20261213, 105]; seed 999 agrees). Curves standardised to median 0, IQR 1; signal = max |F − Φ_std| over p 0.10–0.90. (a) Draws within 0.02 of probit in the centre: P-C-P 56%, R 20%, P-R-H 11%, P-D-P 5%; their R₉₅ lies within −0.12 to +0.15 and R₉₉ within −0.26 to +0.32 under every prior (a property of SAS, not of the prior). (b) Catalog: logistic signal 0.010 → R₉₉ +0.37; SAS-heavy 0.025 → R₉₅ +0.30; lognormal 0.086 → R₉₅ +0.64, R₉₉ +1.48; Beta(5,8) 0.021 → R₉₅ +0.04 (its signal is skew, not tail). (d) Tail gap per unit central signal: median 5.5 IQR (R₉₅) and 10.5 (R₉₉), 90% up to 13 / 31 under R, 30 / 91 under P-D-P. (c) R₉₅ pinned at probit leaves R₉₉ 1.63–1.90 but R₀₅ 0.94–1.75 (R). (e) Share of prior variance explained by one standardised quantile, R₉₅ / R₉₉ / R₀₅ under R: q₀.₈₀ 0.74 / 0.59 / 0.29; q₀.₈₅ 0.89 / 0.78 / 0.17; q₀.₉₀ 0.97 / 0.90 / 0.12; q₀.₁₀ 0.12 / 0.14 / 0.97 (P-D-P: q₀.₉₀ 0.92 / 0.79 / 0.26). **Result:** under SAS the upper tail is almost fixed by q₀.₉₀ but only loosely by q₀.₈₀, and nearly independent of the lower tail. A 0.01 central difference in probability corresponds to ≈ 0.05–0.13 IQR at q₀.₉₅.
- **E6 — rerun of the Step 7 borderline cells** (`explore/e6_borderline_rerun.py`; 5 fresh seeds [20261213, 7, 1000+s] × 2,000,000 draws, plus deterministic quadrature: Gauss–Hermite in log(T − 2), 40,001-point grid in u). R × Cloglog pct R₉₅: 0.0491 ± 0.00007 (quadrature 0.0491) → **outside**, confirmed (13 SE below the 0.05 edge). R × Beta(5,8) pct R₀₅: 0.2517 ± 0.00014 (quadrature 0.2516) → **central 50%**, not central 90% as in `tables/step7_matrix.csv` (0.244 ± 0.003 there, 2.6 SE low: a chance value of the planned seed). The committed Step 7 table is not edited; cite this rerun for that cell. Step 7 counts are unchanged (R still has 3 non-normal curves outside; Beta(5,8) moves from central 90% to central 50%).
