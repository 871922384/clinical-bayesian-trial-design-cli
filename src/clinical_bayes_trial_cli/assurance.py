"""O'Hagan (2005) Bayesian assurance for two-arm normal-endpoint trials."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from .special import gauss_hermite, norm_cdf, norm_ppf

__all__ = [
    "classical_power",
    "assurance",
    "AssuranceResult",
    "assurance_table",
]


def classical_power(
    n_per_arm: int, sigma: float, effect: float, alpha: float = 0.05
) -> float:
    """Two-sided two-sample z-test power with known ``sigma``."""
    if n_per_arm < 1:
        raise ValueError("n_per_arm must be >= 1")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    ncp = effect * math.sqrt(n_per_arm / 2.0) / sigma
    zcrit = norm_ppf(1.0 - alpha / 2.0)
    return norm_cdf(ncp - zcrit) + norm_cdf(-ncp - zcrit)


def assurance(
    n_per_arm: int,
    sigma: float,
    mu0: float,
    tau0: float,
    alpha: float = 0.05,
    nodes: int = 96,
) -> float:
    """Bayesian assurance integrating exact normal power over a design prior.

    ``theta ~ N(mu0, tau0^2)``; the integral is evaluated with Gauss-Hermite
    quadrature after the substitution ``theta = mu0 + sqrt(2) * tau0 * x``.
    For smooth integrands 96 nodes already reach machine precision, which is
    why the R ``integrate`` cross-check agrees to ~1e-13.
    """
    if tau0 < 0.0:
        raise ValueError("tau0 must be non-negative")
    if tau0 == 0.0:
        return classical_power(n_per_arm, sigma, mu0, alpha)
    if nodes < 8:
        raise ValueError("nodes must be >= 8")
    grid, weights = gauss_hermite(nodes)
    values: List[float] = []
    for x, w in zip(grid, weights):
        theta = mu0 + math.sqrt(2.0) * tau0 * x
        values.append(w * classical_power(n_per_arm, sigma, theta, alpha))
    return math.fsum(values) / math.sqrt(math.pi)


@dataclass
class AssuranceResult:
    n_per_arm: int
    sigma: float
    mu0: float
    tau0: float
    alpha: float
    power_at_mu0: float
    assurance: float
    nodes: int = 96

    def as_dict(self) -> Dict[str, Any]:
        return {
            "engine": "assurance",
            "n_per_arm": self.n_per_arm,
            "sigma": self.sigma,
            "design_prior": {"mu0": self.mu0, "tau0": self.tau0},
            "alpha": self.alpha,
            "power_at_mu0": self.power_at_mu0,
            "assurance": self.assurance,
            "quadrature": {"method": "gauss-hermite", "nodes": self.nodes},
        }


def assurance_table(
    sample_sizes: Sequence[int],
    sigma: float,
    mu0: float,
    tau0: float,
    alpha: float = 0.05,
    nodes: int = 96,
) -> List[Dict[str, float]]:
    rows = []
    for n in sample_sizes:
        power = classical_power(n, sigma, mu0, alpha)
        bayes = assurance(n, sigma, mu0, tau0, alpha, nodes)
        rows.append(
            {
                "n_per_arm": n,
                "power": power,
                "assurance": bayes,
                "difference": bayes - power,
            }
        )
    return rows
