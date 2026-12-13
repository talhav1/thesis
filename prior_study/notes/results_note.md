# Prior study — results note (draft, built step by step)

## Step 0 — Implementation verification

- **Question:** do `core.py` formulas match the SAS definition, and does prior R hit its calibration targets?
- **Computed:** 9 checks (`tables/checks.csv`): probit values; closed forms vs. root-finding on the SAS CDF (1,000 random parameter sets, δ ∈ [0.3, 3], u ∈ [−2, 2]); anchor inversion round trip; location–scale invariance; prior R analytic + 20,000-draw MC calibration.
- **Result:** 9/9 pass. Worst errors: closed forms 6e-14 (tol 1e-8); round trip 1.8e-12 (tol 1e-10); invariance 4e-14 (tol 1e-12). R: a = −0.8857, b = 0.8056, c = 0.2803; MC P(T<4) = 0.9732 (SE 0.0011), P(|S|<0.5) = 0.9480 (SE 0.0015).
- **Surprises:** none. Plan's printed probit values are 3-decimal roundings (T₀ = 2.4124, R₉₅ = 1.2193).
- **Run:** seed [20261213, 0]; provenance `91a390d-dirty code:c6765bc47287` (code hash pins the exact code; see config.provenance).
