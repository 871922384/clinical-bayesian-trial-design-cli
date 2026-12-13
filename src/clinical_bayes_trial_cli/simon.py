"""Exact Simon (1989) two-stage Phase II single-arm designs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .special import binom_cdf, binom_pmf

__all__ = ["SimonDesign", "simon_design", "evaluate_design"]


@dataclass
class SimonDesign:
    """One exact Simon two-stage design."""

    kind: str
    n1: int
    r1: int
    r: int
    n: int
    alpha_actual: float
    power_actual: float
    en_p0: float
    pet_p0: float
    en_p1: float
    pet_p1: float

    @property
    def n2(self) -> int:
        return self.n - self.n1

    def as_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "n1": self.n1,
            "r1": self.r1,
            "r": self.r,
            "N": self.n,
            "n2": self.n2,
            "alpha_actual": self.alpha_actual,
            "power_actual": self.power_actual,
            "EN_p0": self.en_p0,
            "PET_p0": self.pet_p0,
            "EN_p1": self.en_p1,
            "PET_p1": self.pet_p1,
        }


def _design_probabilities(
    n1: int, r1: int, n: int, r: float, p: float
) -> Tuple[float, float]:
    """Return ``(P(reject), P(stop at stage 1)`` for a design at response rate p.

    Rejection means at least ``r`` total responders observed after continuing
    past stage 1, i.e. ``K1 > r1`` and ``K1 + K2 >= r``.
    """
    n2 = n - n1
    reject_terms: List[float] = []
    for k1 in range(r1 + 1, n1 + 1):
        w1 = binom_pmf(k1, n1, p)
        if w1 == 0.0:
            continue
        for k2 in range(0, n2 + 1):
            if k1 + k2 >= r:
                reject_terms.append(w1 * binom_pmf(k2, n2, p))
    return math.fsum(reject_terms), binom_cdf(r1, n1, p)


def evaluate_design(
    n1: int, r1: int, r: int, n: int, p0: float, p1: float
) -> Dict[str, float]:
    """Exact operating characteristics of a fixed Simon design."""
    if not 0 <= r1 < n1 < n:
        raise ValueError("require 0 <= r1 < n1 < N")
    if not r1 < r <= n:
        raise ValueError("require r1 < r <= N")
    alpha, pet0 = _design_probabilities(n1, r1, n, r, p0)
    power, pet1 = _design_probabilities(n1, r1, n, r, p1)
    n2 = n - n1
    return {
        "alpha_actual": alpha,
        "power_actual": power,
        "EN_p0": n1 + (1.0 - pet0) * n2,
        "PET_p0": pet0,
        "EN_p1": n1 + (1.0 - pet1) * n2,
        "PET_p1": pet1,
    }


def simon_design(
    p0: float,
    p1: float,
    alpha: float = 0.05,
    beta: float = 0.2,
    max_n: int = 100,
    min_n: int = 4,
) -> Dict[str, Any]:
    """Enumerate all Simon two-stage designs and return optimal + minimax.

    The search covers every ``(n1, r1, r)`` combination with
    ``1 <= n1 < N <= max_n``.  Probabilities use exact binomial tails;
    no normal approximation is involved.  The *optimal* design minimises
    ``EN(p0)``; the *minimax* design minimises ``N`` (ties broken by
    smaller ``EN(p0)``).
    """
    if not 0.0 < p0 < p1 < 1.0:
        raise ValueError("require 0 < p0 < p1 < 1")
    if not 0.0 < alpha < 1.0 or not 0.0 < beta < 1.0:
        raise ValueError("alpha and beta must lie in (0, 1)")
    if max_n < min_n + 2:
        raise ValueError("max_n too small for a two-stage design")

    target_power = 1.0 - beta
    best_opt: Optional[Tuple[float, int, SimonDesign]] = None
    best_min: Optional[Tuple[int, float, SimonDesign]] = None
    pmf_cache: Dict[Tuple[int, float, int], List[float]] = {}

    def pmfs(n1: int, p: float) -> List[float]:
        key = (n1, p, 0)
        cached = pmf_cache.get(key)
        if cached is None:
            cached = [binom_pmf(k, n1, p) for k in range(n1 + 1)]
            pmf_cache[key] = cached
        return cached

    for n in range(min_n, max_n + 1):
        for n1 in range(1, n):
            n2 = n - n1
            w0 = pmfs(n1, p0)
            w1 = pmfs(n1, p1)
            # Rows of the total-responder distribution contributed by k1.
            cont0 = [0.0] * (n + 1)
            cont1 = [0.0] * (n + 1)
            for r1 in range(n1 - 1, -1, -1):
                k1 = r1 + 1
                if w0[k1] != 0.0:
                    base = w0[k1]
                    for k2 in range(n2 + 1):
                        cont0[k1 + k2] += base * binom_pmf(k2, n2, p0)
                if w1[k1] != 0.0:
                    base = w1[k1]
                    for k2 in range(n2 + 1):
                        cont1[k1 + k2] += base * binom_pmf(k2, n2, p1)

                suffix0 = [0.0] * (n + 2)
                suffix1 = [0.0] * (n + 2)
                running0 = 0.0
                running1 = 0.0
                for t in range(n, -1, -1):
                    running0 += cont0[t]
                    running1 += cont1[t]
                    suffix0[t] = running0
                    suffix1[t] = running1

                # Smallest r > r1 whose type-I error is within budget.
                r = None
                for candidate in range(r1 + 1, n + 1):
                    if suffix0[candidate] <= alpha:
                        r = candidate
                        break
                if r is None:
                    continue
                alpha_actual = suffix0[r]
                power_actual = suffix1[r]
                if power_actual < target_power:
                    continue
                pet0 = binom_cdf(r1, n1, p0)
                pet1 = binom_cdf(r1, n1, p1)
                design = SimonDesign(
                    kind="candidate",
                    n1=n1,
                    r1=r1,
                    r=r,
                    n=n,
                    alpha_actual=alpha_actual,
                    power_actual=power_actual,
                    en_p0=n1 + (1.0 - pet0) * n2,
                    pet_p0=pet0,
                    en_p1=n1 + (1.0 - pet1) * n2,
                    pet_p1=pet1,
                )
                if best_min is None or (design.n, design.en_p0) < (
                    best_min[0],
                    best_min[1],
                ):
                    best_min = (design.n, design.en_p0, design)
                if best_opt is None or (
                    design.en_p0,
                    design.n,
                    -design.power_actual,
                ) < (
                    best_opt[0],
                    best_opt[1],
                    -best_opt[2].power_actual,
                ):
                    best_opt = (design.en_p0, design.n, design)

    if best_opt is None or best_min is None:
        raise ValueError(
            f"no feasible two-stage design found for p0={p0}, p1={p1} within N <= {max_n}"
        )
    optimal = best_opt[2]
    optimal.kind = "optimal"
    minimax = best_min[2]
    minimax.kind = "minimax"
    return {
        "engine": "simon-two-stage",
        "inputs": {
            "p0": p0,
            "p1": p1,
            "alpha": alpha,
            "beta": beta,
            "max_n": max_n,
        },
        "optimal": optimal.as_dict(),
        "minimax": minimax.as_dict(),
    }
