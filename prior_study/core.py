"""SAS math for the prior study (Prior_Study_Plan.md, Section 3).

Q(p) = mu + sigma * sinh((asinh(Phi^-1(p)) + eps) / delta),   u = eps / delta.

Contents
  constants          Z, B, P2, A95, A99, T0, H0          (Sec. 3.2-3.3)
  SAS distribution   sas_quantile, sas_cdf                (Sec. 3.1)
  anchors            anchor_levels, anchors               (Sec. 3.2)
  closed forms       differences, ratios                  (Sec. 3.3)
  conversions        IQR/sigma, (m - mu)/sigma            (Sec. 3.3, v6)
  from quantiles     ratios_from_qfun                     (any curve, by definition)
  inversion          params_from_anchors                  (Sec. 3.4)
  maps               T<->delta, S<->u, h(T)
  prior sampler      sample_TS                            (Sec. 3.5, Step 5 family)
  location-scale     sample_LS                            (Sec. 3.6, Step 8 only)

Everything here is pure math: no I/O, no randomness except through a passed rng.
"""
import numpy as np
from scipy.stats import norm

# ---------------------------------------------------------------- constants
Z = norm.ppf(0.75)                        # Phi^-1(0.75)
B = np.arcsinh(Z)                         # ~0.6316
P2 = norm.cdf(2 * Z * np.sqrt(1 + Z**2))  # ~0.9481, asinh(Phi^-1(P2)) = 2B
A95 = np.arcsinh(norm.ppf(0.95))          # ~1.273
A99 = np.arcsinh(norm.ppf(0.99))
T0 = 2 * np.cosh(B)                       # probit T ~2.412


# ---------------------------------------------------------------- distribution
def sas_quantile(p, mu=0.0, sigma=1.0, eps=0.0, delta=1.0):
    """Q(p) = mu + sigma*sinh((asinh(Phi^-1(p)) + eps)/delta)."""
    return mu + sigma * np.sinh((np.arcsinh(norm.ppf(p)) + eps) / delta)


def sas_cdf(x, mu=0.0, sigma=1.0, eps=0.0, delta=1.0):
    """F(x) = Phi(sinh(delta*asinh((x-mu)/sigma) - eps)); the inverse of Q."""
    return norm.cdf(np.sinh(delta * np.arcsinh((x - mu) / sigma) - eps))


# ---------------------------------------------------------------- anchors
def anchor_levels():
    """Levels of q1..q5: 1-P2, 0.25, 0.5, 0.75, P2."""
    return np.array([1 - P2, 0.25, 0.5, 0.75, P2])


def anchors(mu, sigma, eps, delta):
    """q_j = mu + sigma*sinh(u + j*x), j=-2..2, x = B/delta. Returns (q1..q5)."""
    u, x = eps / delta, B / delta
    return tuple(mu + sigma * np.sinh(u + j * x) for j in (-2, -1, 0, 1, 2))


# ---------------------------------------------------------------- maps
def T_from_delta(delta):
    return 2 * np.cosh(B / delta)


def delta_from_T(T):
    return B / np.arccosh(T / 2)


def h(T):
    """h(T) = sqrt(1 - 4/T^2) = tanh(x); feasible H satisfies |H| < h(T)."""
    return np.sqrt(1 - 4 / T**2)


H0 = h(T0)  # h at probit


# ---------------------------------------------------------------- closed forms
def differences(sigma, delta, u):
    """IQR, W, U, L (Sec. 3.3 closed forms)."""
    x = B / delta
    return dict(
        IQR=2 * sigma * np.cosh(u) * np.sinh(x),
        W=2 * sigma * np.cosh(u) * np.sinh(2 * x),
        U=sigma * (np.sinh(u + 2 * x) - np.sinh(u)),
        L=sigma * (np.sinh(u) - np.sinh(u - 2 * x)),
    )


def ratios(delta, u):
    """Scale-free shape quantities (Sec. 3.3 closed forms) from (delta, u)."""
    x = B / delta
    den = 2 * np.cosh(u) * np.sinh(x)
    R95 = (np.sinh(u + A95 / delta) - np.sinh(u)) / den
    R05 = (np.sinh(u) - np.sinh(u - A95 / delta)) / den
    R99 = (np.sinh(u + A99 / delta) - np.sinh(u)) / den
    R01 = (np.sinh(u) - np.sinh(u - A99 / delta)) / den
    return dict(
        T=2 * np.cosh(x),
        H=np.tanh(u) * np.tanh(x),
        S=np.tanh(u),
        R95=R95, R05=R05, R99=R99, R01=R01, D=R95 - R05,
    )


def conversions(delta, u):
    """Sec. 3.3 (v6): scale conversion IQR/sigma = 2 cosh u sinh x and
    location offset (m - mu)/sigma = sinh u. Not location-scale invariant
    quantities themselves, but ratios of them to sigma depend on shape only."""
    x = B / delta
    return dict(IQR_sigma=2 * np.cosh(u) * np.sinh(x), m_offset=np.sinh(u))


# ---------------------------------------------------------------- from quantiles
def ratios_from_qfun(qfun):
    """Every Sec. 3.3 quantity computed by its *definition* from a quantile
    function qfun(p). Works for any curve (catalog, numerical SAS)."""
    q1, q2, q3, q4, q5 = (qfun(p) for p in anchor_levels())
    IQR, W, U, L = q4 - q2, q5 - q1, q5 - q3, q3 - q1
    T, H = W / IQR, (U - L) / W
    out = dict(IQR=IQR, W=W, U=U, L=L, T=T, H=H, S=H / h(T),
               R95=(qfun(0.95) - q3) / IQR, R05=(q3 - qfun(0.05)) / IQR,
               R99=(qfun(0.99) - q3) / IQR, R01=(q3 - qfun(0.01)) / IQR)
    out["D"] = out["R95"] - out["R05"]
    return out


# ---------------------------------------------------------------- inversion
def params_from_anchors(q1, q2, q3, q4, q5):
    """Sec. 3.4: anchors -> (mu, sigma, eps, delta)."""
    IQR, W = q4 - q2, q5 - q1
    T, H = W / IQR, ((q5 - q3) - (q3 - q1)) / W
    S = H / h(T)
    delta = B / np.arccosh(T / 2)
    u = np.arctanh(S)
    eps = delta * u
    sigma = W / (2 * np.cosh(u) * np.sinh(2 * B / delta))
    mu = q3 - sigma * np.sinh(u)
    return mu, sigma, eps, delta


# ---------------------------------------------------------------- prior sampler
def sample_TS(n, rng, mT, sT, mS, sS):
    """Independent prior in (T, S) coordinates (the R family):
        log(T-2) ~ N(mT, sT^2),  atanh S = u ~ N(mS, sS^2).
    Returns dict with T, S, delta, u, eps."""
    T = 2 + np.exp(rng.normal(mT, sT, n))
    u = rng.normal(mS, sS, n)
    delta = delta_from_T(T)
    return dict(T=T, S=np.tanh(u), delta=delta, u=u, eps=delta * u)


# ---------------------------------------------------------------- location-scale (Step 8)
def sample_LS(spec, delta, u, z_m, z_s, s_m, s_s, sigma0):
    """Sec. 3.6: location-scale draws given shape draws (delta, u) and standard
    normals (z_m, z_s), so that the two specs can share random numbers.

      'sigma' (LS-sigma):  mu = s_m z_m,          log sigma = log sigma0 + s_s z_s
      'Q'     (LS-Q):      m  = s_m z_m,          log IQR   = s_s z_s

    Returns dict with mu, sigma, m (median), IQR, all in reference units
    (reference probit curve: median 0, IQR 1, sigma0 = 1/(2Z)).
    At probit shape (delta, u) = (1, 0) the two specs give identical draws."""
    c = conversions(delta, u)
    if spec == "sigma":
        mu = s_m * z_m
        sigma = sigma0 * np.exp(s_s * z_s)
        m, IQR = mu + sigma * c["m_offset"], sigma * c["IQR_sigma"]
    elif spec == "Q":
        m = s_m * z_m
        IQR = np.exp(s_s * z_s)
        sigma = IQR / c["IQR_sigma"]
        mu = m - sigma * c["m_offset"]
    else:
        raise ValueError(spec)
    return dict(mu=mu, sigma=sigma, m=m, IQR=IQR)
