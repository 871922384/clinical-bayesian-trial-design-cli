"""Exact Bayesian predictive probability of success (PPoS)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .beta_binomial import resolve_prior
from .special import betainc, lbeta

__all__ = ["PPoSResult", "predictive_pmf", "posterior_prob_gt", "ppos"]


def posterior_prob_gt(a: float, b: float, p0: float) -> float:
    """Posterior probability ``P(p > p0 | Beta(a, b))``."""
    return 1.0 - betainc(a, b, p0)


def predictive_pmf(
    k2: int, n2: int, a: float, b: float
) -> float:
    """Beta-Binomial posterior predictive pmf for ``k2`` future responders."""
    if k2 < 0 or k2 > n2:
        return 0.0
    log_coef = (
        math.lgamma(n2 + 1.0)
        - math.lgamma(k2 + 1.0)
        - math.lgamma(n2 - k2 + 1.0)
    )
    log_beta = lbeta(a + k2, b + n2 - k2) - lbeta(a, b)
    return math.exp(log_coef + log_beta)


@dataclass
class PPoSResult:
    """Exact predictive probability of success at an interim analysis."""

    responders: int
    n: int
    total: int
    prior: Tuple[float, float]
    p0: float
    gamma: float
    ppos: float
    k2_min: Optional[int]
    n2: int
    current_prob: float
    final_alpha: float
    final_beta: float
    rows: List[Dict[str, Any]] = None  # type: ignore[assignment]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "engine": "ppos",
            "interim": {"responders": self.responders, "n": self.n},
            "planned_total": self.total,
            "prior": {"alpha": self.prior[0], "beta": self.prior[1]},
            "posterior": {"alpha": self.final_alpha, "beta": self.final_beta},
            "p0": self.p0,
            "gamma": self.gamma,
            "ppos": self.ppos,
            "k2_min": self.k2_min,
            "future_patients": self.n2,
            "current_prob_gt_p0": self.current_prob,
            "grid": self.rows,
        }


def ppos(
    responders: int,
    n: int,
    total: int,
    p0: float = 0.3,
    gamma: float = 0.95,
    prior: Any = "jeffreys",
    include_grid: bool = True,
    grid_limit: Optional[int] = None,
) -> PPoSResult:
    """Exact PPoS over the discrete Beta-Binomial predictive distribution.

    The final decision is a success when ``P(p > p0 | k1 + k2, total) >= gamma``.
    The predictive distribution of ``k2`` (future responders among
    ``total - n`` remaining patients) is Beta-Binomial with parameters
    ``(total - n, alpha0 + k1, beta0 + n - k1)``; the sum is evaluated with
    ``math.fsum`` so the result is exact to double precision.
    """
    if total < n:
        raise ValueError("planned total must be >= the interim sample size")
    if n < 0:
        raise ValueError("n must be non-negative")
    if not 0 <= responders <= n:
        raise ValueError("responders must lie between 0 and n")
    if not 0.0 < p0 < 1.0:
        raise ValueError("p0 must lie strictly between 0 and 1")
    if not 0.0 < gamma < 1.0:
        raise ValueError("gamma must lie in (0, 1)")
    alpha0, beta0 = resolve_prior(prior)
    a = alpha0 + responders
    b = beta0 + n - responders
    n2 = total - n
    current = posterior_prob_gt(a, b, p0)

    if n2 == 0:
        success = current >= gamma
        return PPoSResult(
            responders,
            n,
            total,
            (alpha0, beta0),
            p0,
            gamma,
            1.0 if success else 0.0,
            0 if success else None,
            0,
            current,
            a,
            b,
            rows=[] if not include_grid else [
                {
                    "k2": 0,
                    "predicted_prob": 1.0,
                    "posterior_prob_gt_p0": current,
                    "success": success,
                }
            ],
        )

    terms: List[float] = []
    rows: List[Dict[str, Any]] = []
    k2_min: Optional[int] = None
    for k2 in range(n2 + 1):
        prob = predictive_pmf(k2, n2, a, b)
        post = posterior_prob_gt(a + k2, b + n2 - k2, p0)
        success = post >= gamma
        terms.append(prob if success else 0.0)
        if success and k2_min is None:
            k2_min = k2
        if include_grid and (grid_limit is None or k2 < grid_limit):
            rows.append(
                {
                    "k2": k2,
                    "predicted_prob": prob,
                    "posterior_prob_gt_p0": post,
                    "success": success,
                }
            )
    return PPoSResult(
        responders=responders,
        n=n,
        total=total,
        prior=(alpha0, beta0),
        p0=p0,
        gamma=gamma,
        ppos=math.fsum(terms),
        k2_min=k2_min,
        n2=n2,
        current_prob=current,
        final_alpha=a,
        final_beta=b,
        rows=rows,
    )
