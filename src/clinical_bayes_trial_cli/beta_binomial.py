"""Exact Beta-Binomial conjugate analysis for single-arm binary endpoints."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .special import beta_log_pdf, beta_pdf, beta_quantile, betainc, lbeta

__all__ = [
    "PRIORS",
    "BetaSummary",
    "outcomes_from_trials",
    "resolve_prior",
    "hpd_interval",
    "summarize",
    "bayes_factor",
    "load_arms",
    "summarize_arms",
]

PRIORS: Dict[str, Tuple[float, float]] = {
    "jeffreys": (0.5, 0.5),
    "uniform": (1.0, 1.0),
    "haldane": (1e-3, 1e-3),
}

_DEFAULT_LEVEL = 0.95


def resolve_prior(prior: Any = "jeffreys") -> Tuple[float, float]:
    """Resolve a prior specification into ``(alpha0, beta0)``.

    ``prior`` may be one of the named priors (``jeffreys``, ``uniform``),
    a ``(a, b)`` tuple/list, or a string ``"a,b"``.
    """
    if prior is None:
        return PRIORS["jeffreys"]
    if isinstance(prior, str):
        key = prior.strip().lower()
        if key in PRIORS:
            return PRIORS[key]
        if "," in key:
            left, right = key.split(",", 1)
            alpha0, beta0 = float(left), float(right)
        else:
            raise ValueError(f"unknown prior: {prior!r}")
    elif isinstance(prior, (tuple, list)) and len(prior) == 2:
        alpha0, beta0 = float(prior[0]), float(prior[1])
    else:
        raise ValueError(f"cannot interpret prior: {prior!r}")
    if alpha0 <= 0.0 or beta0 <= 0.0:
        raise ValueError("prior parameters must be strictly positive")
    return alpha0, beta0


def outcomes_from_trials(trials: Sequence[Any]) -> Tuple[int, int]:
    """Count responders from a sequence of 0/1 or boolean outcomes."""
    responders = 0
    for value in trials:
        if isinstance(value, bool):
            responders += int(value)
        else:
            iv = int(value)
            if iv not in (0, 1):
                raise ValueError("trial outcomes must be 0/1 or boolean")
            responders += iv
    return responders, len(trials)


def _mode(alpha: float, beta: float) -> Optional[float]:
    if alpha > 1.0 and beta > 1.0:
        return (alpha - 1.0) / (alpha + beta - 2.0)
    if alpha < 1.0 and beta < 1.0:
        return None
    if alpha <= 1.0 and beta > 1.0:
        return 0.0
    if alpha > 1.0 and beta <= 1.0:
        return 1.0
    return None


def hpd_interval(
    alpha: float, beta: float, level: float = _DEFAULT_LEVEL
) -> Tuple[float, float]:
    """Exact Highest Posterior Density interval for a Beta distribution.

    For a unimodal Beta (``alpha > 1`` and ``beta > 1``) the interval is the
    shortest ``level``-mass interval, obtained by solving
    ``dbeta(lo) = dbeta(hi)`` with ``P(lo < p < hi) = level``.  For monotone
    densities the HPD interval is one-sided; for the U-shaped case
    (``alpha <= 1`` and ``beta <= 1``) the HPD set is disconnected and the
    equal-tailed interval is returned instead.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    if alpha > 1.0 and beta > 1.0:
        lo_max = beta_quantile(alpha, beta, 1.0 - level)

        def gap(lo: float) -> float:
            hi = beta_quantile(alpha, beta, betainc(alpha, beta, lo) + level)
            return beta_pdf(lo, alpha, beta) - beta_pdf(hi, alpha, beta)

        lo_a, lo_b = 0.0, lo_max
        if gap(lo_a) >= 0.0:
            return 0.0, beta_quantile(alpha, beta, level)
        for _ in range(300):
            mid = 0.5 * (lo_a + lo_b)
            if mid <= lo_a or mid >= lo_b:
                break
            if gap(mid) >= 0.0:
                lo_b = mid
            else:
                lo_a = mid
        lo = 0.5 * (lo_a + lo_b)
        hi = beta_quantile(alpha, beta, betainc(alpha, beta, lo) + level)
        return lo, hi
    if alpha <= 1.0 and beta >= 1.0:
        return 0.0, beta_quantile(alpha, beta, level)
    if alpha >= 1.0 and beta <= 1.0:
        return beta_quantile(alpha, beta, 1.0 - level), 1.0
    tail = (1.0 - level) / 2.0
    return beta_quantile(alpha, beta, tail), beta_quantile(alpha, beta, 1.0 - tail)


def bayes_factor(k: int, n: int, p0: float, prior: Any = "jeffreys") -> float:
    """Savage-Dickey Bayes factor BF10 for H0: p = p0 versus H1: p ~ Beta."""
    alpha0, beta0 = resolve_prior(prior)
    if not 0.0 < p0 < 1.0:
        raise ValueError("p0 must lie strictly between 0 and 1")
    if not 0 <= k <= n:
        raise ValueError("responders must lie between 0 and n")
    log_prior = beta_log_pdf(p0, alpha0, beta0)
    log_post = beta_log_pdf(p0, alpha0 + k, beta0 + n - k)
    return math.exp(log_prior - log_post)


@dataclass
class BetaSummary:
    """Posterior summary for one cohort arm."""

    arm: str
    responders: int
    n: int
    prior: Tuple[float, float]
    posterior: Tuple[float, float]
    mean: float
    median: float
    mode: Optional[float]
    sd: float
    ci_low: float
    ci_high: float
    hpd_low: float
    hpd_high: float
    prob_gt_p0: float
    bf10: float
    p0: float
    level: float = _DEFAULT_LEVEL

    @property
    def alpha_post(self) -> float:
        return self.posterior[0]

    @property
    def beta_post(self) -> float:
        return self.posterior[1]

    @property
    def log10_bf10(self) -> float:
        return math.log10(self.bf10) if self.bf10 > 0.0 else -math.inf

    def as_dict(self) -> Dict[str, Any]:
        return {
            "engine": "beta-binomial",
            "arm": self.arm,
            "prior": {"alpha": self.prior[0], "beta": self.prior[1]},
            "data": {"responders": self.responders, "n": self.n, "p0": self.p0},
            "posterior": {"alpha": self.alpha_post, "beta": self.beta_post},
            "mean": self.mean,
            "median": self.median,
            "mode": self.mode,
            "sd": self.sd,
            "credible_interval": {
                "level": self.level,
                "low": self.ci_low,
                "high": self.ci_high,
                "type": "equal-tailed",
            },
            "hpd_interval": {
                "level": self.level,
                "low": self.hpd_low,
                "high": self.hpd_high,
            },
            "prob_gt_p0": self.prob_gt_p0,
            "bayes_factor_bf10": self.bf10,
            "log10_bf10": self.log10_bf10,
        }


def summarize(
    responders: int,
    n: int,
    p0: float = 0.3,
    prior: Any = "jeffreys",
    level: float = _DEFAULT_LEVEL,
    arm: str = "SYN-ARM-01",
) -> BetaSummary:
    """Exact conjugate Beta posterior summary for ``responders`` out of ``n``."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if not 0 <= responders <= n:
        raise ValueError("responders must lie between 0 and n")
    if not 0.0 < p0 < 1.0:
        raise ValueError("p0 must lie strictly between 0 and 1")
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    alpha0, beta0 = resolve_prior(prior)
    a = alpha0 + responders
    b = beta0 + n - responders
    mean = a / (a + b)
    variance = a * b / ((a + b) ** 2 * (a + b + 1.0))
    tail = (1.0 - level) / 2.0
    hpd_low, hpd_high = hpd_interval(a, b, level)
    return BetaSummary(
        arm=arm,
        responders=responders,
        n=n,
        prior=(alpha0, beta0),
        posterior=(a, b),
        mean=mean,
        median=beta_quantile(a, b, 0.5),
        mode=_mode(a, b),
        sd=math.sqrt(variance),
        ci_low=beta_quantile(a, b, tail),
        ci_high=beta_quantile(a, b, 1.0 - tail),
        hpd_low=hpd_low,
        hpd_high=hpd_high,
        prob_gt_p0=1.0 - betainc(a, b, p0),
        bf10=bayes_factor(responders, n, p0, prior),
        p0=p0,
        level=level,
    )


def _coerce_arm(row: Dict[str, Any], index: int) -> Tuple[str, int, int]:
    arm = str(row.get("arm") or row.get("arm_id") or f"SYN-ARM-{index + 1:02d}")
    if "responders" in row:
        responders = int(row["responders"])
    elif "events" in row:
        responders = int(row["events"])
    elif "trials" in row:
        responders, _ = outcomes_from_trials(row["trials"])
    else:
        raise ValueError(f"arm {arm!r} lacks a responders/events/trials field")
    n_value = row.get("n", row.get("N"))
    if n_value is None:
        if "trials" in row:
            n_value = len(row["trials"])
        else:
            raise ValueError(f"arm {arm!r} lacks an n field")
    n = int(n_value)
    return arm, responders, n


def load_arms(source: str) -> List[Dict[str, Any]]:
    """Load cohort arms from ``.json`` or ``.csv`` files (or inline JSON)."""
    text = source
    if source.endswith(".json") and not source.lstrip().startswith(("[", "{")):
        with open(source, "r", encoding="utf-8") as handle:
            text = handle.read()
    elif source.endswith(".csv"):
        import csv

        with open(source, "r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    payload = json.loads(text)
    if isinstance(payload, dict):
        payload = payload.get("arms", [payload])
    if not isinstance(payload, list):
        raise ValueError("cohort payload must be a JSON list of arms")
    return [dict(item) for item in payload]


def summarize_arms(
    rows: Iterable[Dict[str, Any]],
    p0: float = 0.3,
    prior: Any = "jeffreys",
    level: float = _DEFAULT_LEVEL,
) -> List[BetaSummary]:
    summaries = []
    for index, row in enumerate(rows):
        arm, responders, n = _coerce_arm(row, index)
        arm_p0 = float(row.get("p0", p0))
        summaries.append(
            summarize(responders, n, arm_p0, prior, level, arm=arm)
        )
    return summaries
