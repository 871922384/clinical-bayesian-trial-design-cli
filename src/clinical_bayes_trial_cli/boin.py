"""BOIN (Bayesian Optimal Interval) Phase I dose-escalation engine."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .special import betainc

__all__ = [
    "BOINBoundaries",
    "boin_boundaries",
    "elimination_probability",
    "simulate_trial",
    "operating_characteristics",
    "default_scenarios",
]


@dataclass
class BOINBoundaries:
    """Escalation/de-escalation boundaries for a BOIN design."""

    phi: float
    phi1: float
    phi2: float
    lambda_e: float
    lambda_d: float
    elimination_threshold: float = 0.95

    def as_dict(self) -> Dict[str, Any]:
        return {
            "phi": self.phi,
            "phi1": self.phi1,
            "phi2": self.phi2,
            "lambda_e": self.lambda_e,
            "lambda_d": self.lambda_d,
            "elimination_threshold": self.elimination_threshold,
            "decision_table": [
                {
                    "region": "escalate",
                    "observed_dlt_rate": f"<= {self.lambda_e:.6f}",
                },
                {
                    "region": "stay",
                    "observed_dlt_rate": f"({self.lambda_e:.6f}, {self.lambda_d:.6f})",
                },
                {
                    "region": "de-escalate",
                    "observed_dlt_rate": f">= {self.lambda_d:.6f}",
                },
            ],
        }


def boin_boundaries(
    phi: float,
    phi1: Optional[float] = None,
    phi2: Optional[float] = None,
) -> BOINBoundaries:
    """Exact BOIN boundaries (Liu & Yuan, 2015) with equal prior weights."""
    if not 0.0 < phi < 1.0:
        raise ValueError("target DLT rate phi must lie in (0, 1)")
    phi1 = 0.6 * phi if phi1 is None else float(phi1)
    phi2 = 1.4 * phi if phi2 is None else float(phi2)
    if not 0.0 < phi1 < phi < phi2 < 1.0:
        raise ValueError("require 0 < phi1 < phi < phi2 < 1")
    lambda_e = math.log((1.0 - phi1) / (1.0 - phi)) / math.log(
        phi * (1.0 - phi1) / (phi1 * (1.0 - phi))
    )
    lambda_d = math.log((1.0 - phi) / (1.0 - phi2)) / math.log(
        phi2 * (1.0 - phi) / (phi * (1.0 - phi2))
    )
    return BOINBoundaries(phi, phi1, phi2, lambda_e, lambda_d)


def elimination_probability(y: int, n: int, phi: float) -> float:
    """Posterior ``P(p > phi | data)`` under a uniform Beta(1, 1) prior."""
    if n <= 0:
        return 0.0
    return 1.0 - betainc(1.0 + y, 1.0 + n - y, phi)


@dataclass
class _DoseStats:
    n: int = 0
    dlt: int = 0
    selections: int = 0
    eliminated: int = 0

    @property
    def rate(self) -> float:
        return self.dlt / self.n if self.n else 0.0


def simulate_trial(
    true_rates: Sequence[float],
    boundaries: BOINBoundaries,
    rng: random.Random,
    cohort: int = 3,
    max_n: int = 30,
) -> Tuple[int, List[_DoseStats], int]:
    """Simulate one BOIN trial; returns (MTD index, per-dose stats, n treated)."""
    k = len(true_rates)
    stats = [_DoseStats() for _ in range(k)]
    eliminated = [False] * k
    current = 0
    treated = 0
    last_dose = 0

    while treated < max_n:
        size = min(cohort, max_n - treated)
        if size <= 0:
            break
        rate = true_rates[current]
        dlt = 0
        for _ in range(size):
            if rng.random() < rate:
                dlt += 1
        stats[current].n += size
        stats[current].dlt += dlt
        treated += size
        last_dose = current

        d = stats[current]
        if elimination_probability(d.dlt, d.n, boundaries.phi) > boundaries.elimination_threshold:
            eliminated[current] = True
            stats[current].eliminated += 1
            if current == 0:
                break
            # De-escalate to the highest non-eliminated dose below.
            nxt = None
            for candidate in range(current - 1, -1, -1):
                if not eliminated[candidate]:
                    nxt = candidate
                    break
            if nxt is None:
                break
            current = nxt
            continue

        phat = d.rate
        if phat <= boundaries.lambda_e:
            if current < k - 1 and not eliminated[current + 1]:
                current += 1
            else:
                current = min(current, k - 1)
        elif phat >= boundaries.lambda_d:
            if current > 0:
                current -= 1
            else:
                current = 0
        # else: stay at the current dose

    # MTD: the non-eliminated, treated dose whose observed DLT rate is
    # closest to the target (ties go to the higher dose).  This is the usual
    # BOIN maximum-tolerated-dose estimator, and it avoids systematically
    # selecting a dose below the target.
    mtd = -1
    best_distance = math.inf
    for idx in range(k):
        d = stats[idx]
        if d.n <= 0 or eliminated[idx]:
            continue
        distance = abs(d.rate - boundaries.phi)
        if distance < best_distance - 1e-12 or (
            abs(distance - best_distance) <= 1e-12 and idx > mtd
        ):
            best_distance = distance
            mtd = idx
    if mtd < 0:
        for idx in range(k):
            if stats[idx].n > 0:
                mtd = idx
                break
    if mtd < 0:
        mtd = last_dose
    return mtd, stats, treated


def operating_characteristics(
    scenarios: Sequence[Sequence[float]],
    boundaries: BOINBoundaries,
    n_trials: int = 2000,
    seed: int = 20260101,
    cohort: int = 3,
    max_n: int = 30,
) -> Dict[str, Any]:
    """Deterministic seeded BOIN operating characteristics across scenarios."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if cohort < 1:
        raise ValueError("cohort must be >= 1")
    if not scenarios:
        raise ValueError("at least one toxicity scenario is required")
    n_doses = len(scenarios[0])
    if n_doses < 1:
        raise ValueError("scenario must define at least one dose")
    for scenario in scenarios:
        if len(scenario) != n_doses:
            raise ValueError("all scenarios must define the same number of doses")
        for rate in scenario:
            if not 0.0 <= rate <= 1.0:
                raise ValueError("toxicity rates must lie in [0, 1]")

    results = []
    for index, scenario in enumerate(scenarios):
        rng = random.Random(seed + 104729 * index)
        totals = [_DoseStats() for _ in range(n_doses)]
        total_patients = 0
        total_dlt = 0
        no_mtd = 0
        for _ in range(n_trials):
            mtd, stats, treated = simulate_trial(
                scenario, boundaries, rng, cohort=cohort, max_n=max_n
            )
            total_patients += treated
            for level, (agg, trial) in enumerate(zip(totals, stats)):
                agg.n += trial.n
                agg.dlt += trial.dlt
                total_dlt += trial.dlt
            if mtd >= 0:
                totals[mtd].selections += 1
            else:
                no_mtd += 1
        results.append(
            {
                "scenario": list(scenario),
                "doses": [
                    {
                        "dose": level + 1,
                        "true_dlt_rate": scenario[level],
                        "mtd_selection_pct": 100.0 * totals[level].selections / n_trials,
                        "mean_dlt_rate_pct": 100.0 * totals[level].rate,
                        "mean_patients": totals[level].n / n_trials,
                    }
                    for level in range(n_doses)
                ],
                "mean_patients_total": total_patients / n_trials,
                "mean_dlt_rate_pct": 100.0 * total_dlt / total_patients
                if total_patients
                else 0.0,
                "no_mtd_pct": 100.0 * no_mtd / n_trials,
            }
        )
    return {
        "engine": "boin-phase1",
        "boundaries": boundaries.as_dict(),
        "config": {
            "n_trials": n_trials,
            "seed": seed,
            "cohort": cohort,
            "max_n": max_n,
            "n_doses": n_doses,
        },
        "scenarios": results,
    }


def default_scenarios(n_doses: int = 5) -> List[List[float]]:
    """Synthetic BOIN scenarios spanning below-target to above-target toxicity."""
    if n_doses != 5:
        return [[min(0.99, 0.08 + 0.12 * level) for level in range(n_doses)]]
    return [
        [0.02, 0.05, 0.10, 0.20, 0.35],
        [0.05, 0.12, 0.25, 0.40, 0.55],
        [0.15, 0.30, 0.45, 0.60, 0.70],
    ]
