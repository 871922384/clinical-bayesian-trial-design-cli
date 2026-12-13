"""Numerical special functions used by the Bayesian trial design engines.

Everything here is implemented with the Python standard library only
(``math``/``cmath``).  The routines mirror the algorithms used by R's
``stats`` package (Lentz continued fraction for the regularized incomplete
beta, safeguarded Newton iteration for Beta quantiles, ``erfc`` based normal
tails and Golub-Welsch style Gauss-Hermite nodes) so that results agree with
R 4.6.1 to well below the tolerances documented in ``docs/r-crosscheck.md``.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import List, Tuple

__all__ = [
    "lbeta",
    "betainc",
    "beta_quantile",
    "beta_pdf",
    "beta_log_pdf",
    "binom_pmf",
    "binom_cdf",
    "norm_cdf",
    "norm_ppf",
    "gauss_hermite",
]

_FPMIN = 1.0e-300
_EPS = 3.0e-16
_MAXIT = 500


def lbeta(a: float, b: float) -> float:
    """Natural log of the Beta function B(a, b)."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("lbeta requires a > 0 and b > 0")
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz)."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= _EPS:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) = P(X <= x)."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("betainc requires a > 0 and b > 0")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = a * math.log(x) + b * math.log1p(-x) - lbeta(a, b)
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        value = front * _betacf(a, b, x) / a
    else:
        value = 1.0 - front * _betacf(b, a, 1.0 - x) / b
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def beta_log_pdf(x: float, a: float, b: float) -> float:
    """Log density of Beta(a, b); -inf outside the open unit interval."""
    if x <= 0.0 or x >= 1.0:
        return -math.inf
    return (a - 1.0) * math.log(x) + (b - 1.0) * math.log1p(-x) - lbeta(a, b)


def beta_pdf(x: float, a: float, b: float) -> float:
    value = beta_log_pdf(x, a, b)
    if value == -math.inf:
        return 0.0
    return math.exp(value)


def beta_quantile(a: float, b: float, p: float) -> float:
    """Quantile function of Beta(a, b) via safeguarded Newton iteration."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("beta_quantile requires a > 0 and b > 0")
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    if a == 1.0 and b == 1.0:
        return p
    lo, hi = 0.0, 1.0
    x = a / (a + b)
    if not (0.0 < x < 1.0):
        x = 0.5
    for _ in range(300):
        f = betainc(a, b, x) - p
        if f == 0.0:
            return x
        if f < 0.0:
            lo = x
        else:
            hi = x
        log_density = beta_log_pdf(x, a, b)
        pdf = math.exp(log_density) if log_density > -745.0 else 0.0
        if pdf > 0.0:
            step = f / pdf
            xn = x - step
        else:
            xn = 0.5 * (lo + hi)
        if not (lo < xn < hi):
            xn = 0.5 * (lo + hi)
        if abs(xn - x) <= 4.0 * _EPS * max(abs(x), 1.0e-300):
            return xn
        x = xn
        if hi - lo <= 1.0e-17:
            break
    return x


def binom_pmf(k: int, n: int, p: float) -> float:
    """Exact binomial probability mass function."""
    if k < 0 or k > n:
        return 0.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_coef = (
        math.lgamma(n + 1.0) - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0)
    )
    return math.exp(log_coef + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_cdf(k: int, n: int, p: float) -> float:
    """Exact binomial CDF P(X <= k), computed with the incomplete beta."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    return betainc(n - k, k + 1, 1.0 - p)


def norm_cdf(x: float) -> float:
    """Standard normal CDF with full double precision in both tails."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Standard normal quantile function (Acklam approximation + Halley)."""
    if not (0.0 < p < 1.0):
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        raise ValueError("norm_ppf requires 0 < p < 1")
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        x = (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    elif p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    else:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    # Two Halley refinement steps using the exact erfc based CDF.
    for _ in range(2):
        e = norm_cdf(x) - p
        u = e * math.sqrt(2.0 * math.pi) * math.exp(0.5 * x * x)
        x = x - u / (1.0 + 0.5 * x * u)
    return x


@lru_cache(maxsize=None)
def gauss_hermite(n: int) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Gauss-Hermite nodes/weights for the exp(-x^2) weight.

    The nodes are the roots of the (normalised) Hermite polynomial ``H_n``
    located by sign-change bracketing on a fine grid followed by bisection,
    and the weights follow from ``w_i = 1 / sum_k p_k(x_i)^2``.  This is a
    Golub-Welsch equivalent that needs no linear algebra library and is
    accurate to ~1e-15 for ``n <= 128``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if n == 1:
        return (0.0,), (math.sqrt(math.pi),)

    def pn(x: float) -> float:
        p_prev = 0.0
        p_cur = math.pi ** -0.25
        for k in range(1, n + 1):
            p_next = x * math.sqrt(2.0 / k) * p_cur - math.sqrt((k - 1.0) / k) * p_prev
            p_prev, p_cur = p_cur, p_next
        return p_cur

    limit = math.sqrt(2.0 * n + 1.0) + 2.0
    grid_points = max(200 * n, 1000)
    brackets: List[Tuple[float, float]] = []
    x_left = -limit
    v_left = pn(x_left)
    for i in range(1, grid_points + 1):
        x_right = -limit + 2.0 * limit * (i - 0.5) / grid_points
        v_right = pn(x_right)
        if v_left == 0.0:
            brackets.append((x_left, x_left))
        elif (v_left < 0.0) != (v_right < 0.0):
            brackets.append((x_left, x_right))
        x_left, v_left = x_right, v_right
    if len(brackets) != n:
        raise ArithmeticError("failed to bracket all Hermite roots")

    roots: List[float] = []
    for lo, hi in brackets:
        if lo == hi:
            roots.append(lo)
            continue
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid == lo or mid == hi:
                break
            if (pn(lo) < 0.0) != (pn(mid) < 0.0):
                hi = mid
            else:
                lo = mid
        root = 0.5 * (lo + hi)
        # One Newton polish step using p_n' = sqrt(2n) p_{n-1}.
        p_prev = 0.0
        p_cur = math.pi ** -0.25
        p_prev2 = 0.0
        for k in range(1, n + 1):
            p_prev2 = p_prev
            p_prev = p_cur
            p_cur = root * math.sqrt(2.0 / k) * p_prev - math.sqrt((k - 1.0) / k) * p_prev2
        deriv = math.sqrt(2.0 * n) * p_prev
        if deriv != 0.0:
            root -= p_cur / deriv
        roots.append(root)

    roots.sort()
    weights: List[float] = []
    for root in roots:
        total = 0.0
        p_prev = 0.0
        p_cur = math.pi ** -0.25
        for k in range(0, n):
            total += p_cur * p_cur
            p_next = root * math.sqrt(2.0 / (k + 1)) * p_cur - math.sqrt(
                k / (k + 1.0)
            ) * p_prev
            p_prev, p_cur = p_cur, p_next
        weights.append(1.0 / total)
    return tuple(roots), tuple(weights)
