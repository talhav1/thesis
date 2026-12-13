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
