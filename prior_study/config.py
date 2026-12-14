"""Configuration for the prior study (Prior_Study_Plan.md v6).

Every number here is either stated in the plan or derived from a statement in
the plan by a closed-form calibration (shown next to it).
"""
import numpy as np
from scipy import stats

import core

# ---------------------------------------------------------------- seeds / MC
GLOBAL_SEED = 20261213
N_DRAWS = 20_000          # prior draws for summaries
N_DISPLAY = 50            # curves for display


def rng_for_step(step: int) -> np.random.Generator:
    """One global seed plus a per-step offset: default_rng([GLOBAL_SEED, step])."""
    return np.random.default_rng([GLOBAL_SEED, step])


def provenance() -> str:
    """'<HEAD>[-dirty] code:<sha256[:12] of prior_study/*.py>'.
    -dirty refers to the .py files only; the code hash pins the exact code even
    when outputs are committed together with it in the step's commit."""
    import hashlib
    import subprocess
    from pathlib import Path
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in sorted(here.glob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=here, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "*.py"], cwd=here, text=True).strip()
        sha += "-dirty" if dirty else ""
    except Exception:
        sha = "unknown"
    return f"{sha} code:{h.hexdigest()[:12]}"


# ---------------------------------------------------------------- reference prior R (Sec. 3.5)
Z975 = stats.norm.ppf(0.975)
R_A = np.log(core.T0 - 2)                 # center: log(T0-2) ~ -0.886
R_B = (np.log(4 - 2) - R_A) / Z975        # P(T < 4) = 0.975        -> b ~ 0.806
R_C = np.arctanh(0.5) / Z975              # P(|S| < 0.5) = 0.95     -> c ~ 0.280
R = dict(mT=R_A, sT=R_B, mS=0.0, sS=R_C)

# ---------------------------------------------------------------- catalog (Step 2 order and colors)
def _sas_q(T, S):
    delta, u = core.delta_from_T(T), np.arctanh(S)
    return lambda p: core.sas_quantile(p, 0.0, 1.0, delta * u, delta)


CATALOG = [  # (name, quantile function, color)
    ("Probit",         stats.norm.ppf,                       "#1f77b4"),
    ("Logistic",       stats.logistic.ppf,                   "#ff7f0e"),
    ("Cloglog",        stats.gumbel_l.ppf,                   "#2ca02c"),  # F = 1 - exp(-e^x)
    ("Lognormal",      stats.lognorm(0.5).ppf,               "#d62728"),
    ("Beta(5,8)",      stats.beta(5, 8).ppf,                 "#9467bd"),
    ("SAS-light",      _sas_q(2.2, 0.0),                     "#8c564b"),
    ("SAS-heavy",      _sas_q(3.0, 0.0),                     "#e377c2"),
    ("SAS-heavy-skew", _sas_q(3.0, 0.6),                     "#17becf"),
]
R_COLOR = "#7f7f7f"  # R always gray

FAMILY_PATHS = dict(
    lognormal=np.linspace(0.1, 1.0, 46),   # sigma_ln
    weibull=np.linspace(1.0, 10.0, 46),    # shape
    student_t=np.linspace(3.0, 30.0, 46),  # nu
)

# ---------------------------------------------------------------- prior set (Step 5)
CENTERS = dict(
    P=dict(mT=R_A, mS=0.0),                    # Probit: (T0, S=0)
    H=dict(mT=np.log(3.0 - 2), mS=0.0),        # Heavy: (T=3, S=0)
    L=dict(mT=R_A, mS=np.arctanh(-0.5)),       # Left-skew: (T0, S=-0.5)
)
WIDTHS = dict(C=0.5, R=1.0, D=2.0)             # x R's sds


def _prior(center, wT, wS=None):
    wS = wT if wS is None else wS
    return dict(**CENTERS[center], sT=R_B * wT, sS=R_C * wS)


PRIOR_SET = {  # Step 5 order (Step 7 rows); P0 handled separately as a point mass
    "P-C-P": _prior("P", 0.5), "P-C-H": _prior("H", 0.5), "P-C-L": _prior("L", 0.5),
    "R":     _prior("P", 1.0), "P-R-H": _prior("H", 1.0), "P-R-L": _prior("L", 1.0),
    "P-D-P": _prior("P", 2.0),
    "P-Sym": _prior("P", 2.0, 0.5),                               # T sd x2, S sd x0.5
    "P-Dir": dict(mT=R_A, sT=R_B, mS=np.arctanh(0.5), sS=R_C),   # T center: probit (approved default)
}
P0 = dict(T=core.T0, S=0.0)

# ---------------------------------------------------------------- sweeps
STEP3_S = [0.1, 0.25, 0.5, 0.75, 1.0]
STEP4_WIDTH = [0.5, 1.0, 2.0]
STEP6_EXTREME = 3.0       # R95 > 3 or R05 > 3
FIXED_SIGMA_STEP1 = 1.0   # approved default

# ---------------------------------------------------------------- location-scale priors (Sec. 3.6, Step 8 only)
SIGMA0 = 1 / (2 * core.Z)                 # reference probit curve: median 0, IQR 1 -> sigma0 ~ 0.741
LS_SM = 0.25                              # median within +-0.41 IQR w.p. 0.9   (1.645 * 0.25 = 0.411)
LS_SS = 0.25                              # IQR within a factor 1.51 w.p. 0.9  (exp(1.645 * 0.25) = 1.509)
LS_SPECS = {"LS-σ": "sigma", "LS-Q": "Q"}
STEP8_SHAPES = ["R", "P-D-P"]             # shape priors from Step 5
