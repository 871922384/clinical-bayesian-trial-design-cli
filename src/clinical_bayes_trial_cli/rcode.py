"""Generators for reproducible base-R scripts (``--r-code``).

The emitted scripts rely only on ``stats`` (and ``graphics`` is not needed),
and print ``key=value`` lines with 17 significant digits so they can be
diffed against the Python engines by ``tests/test_r_crosscheck.py``.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

__all__ = [
    "beta_binomial_r",
    "ppos_r",
    "simon_r",
    "boin_r",
    "assurance_r",
]


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return repr(value)
    return repr(value)


def beta_binomial_r(
    responders: int,
    n: int,
    p0: float,
    alpha0: float,
    beta0: float,
    level: float = 0.95,
) -> str:
    return f"""# Exact Beta-Binomial posterior summary (base R, stats only)
a0 <- {_fmt(float(alpha0))}
b0 <- {_fmt(float(beta0))}
k <- {responders}L
n <- {n}L
p0 <- {_fmt(float(p0))}
level <- {_fmt(float(level))}

a <- a0 + k
b <- b0 + n - k
alpha <- 1 - level

qlo <- qbeta(alpha / 2, a, b)
qhi <- qbeta(1 - alpha / 2, a, b)

hpd_gap <- function(lo) {{
  hi <- qbeta(pbeta(lo, a, b) + level, a, b)
  dbeta(lo, a, b) - dbeta(hi, a, b)
}}
lo_max <- qbeta(1 - level, a, b)
lo <- uniroot(hpd_gap, c(0, lo_max), tol = 1e-15)$root
hi <- qbeta(pbeta(lo, a, b) + level, a, b)

cat(sprintf("mean=%.17g\\n", a / (a + b)))
cat(sprintf("median=%.17g\\n", qbeta(0.5, a, b)))
cat(sprintf("mode=%.17g\\n", if (a > 1 && b > 1) (a - 1) / (a + b - 2) else 0))
cat(sprintf("sd=%.17g\\n", sqrt(a * b / ((a + b)^2 * (a + b + 1)))))
cat(sprintf("ci_low=%.17g\\n", qlo))
cat(sprintf("ci_high=%.17g\\n", qhi))
cat(sprintf("hpd_low=%.17g\\n", lo))
cat(sprintf("hpd_high=%.17g\\n", hi))
cat(sprintf("prob_gt_p0=%.17g\\n", pbeta(p0, a, b, lower.tail = FALSE)))
cat(sprintf("bf10=%.17g\\n", dbeta(p0, a0, b0) / dbeta(p0, a, b)))
"""


def ppos_r(
    responders: int,
    n: int,
    total: int,
    p0: float,
    gamma: float,
    alpha0: float,
    beta0: float,
) -> str:
    return f"""# Exact Bayesian predictive probability of success (base R, stats only)
a0 <- {_fmt(float(alpha0))}
b0 <- {_fmt(float(beta0))}
k1 <- {responders}L
n1 <- {n}L
N <- {total}L
p0 <- {_fmt(float(p0))}
gamma <- {_fmt(float(gamma))}

a <- a0 + k1
b <- b0 + n1 - k1
n2 <- N - n1
k2 <- 0:n2
pmf <- choose(n2, k2) * beta(a + k2, b + n2 - k2) / beta(a, b)
post <- pbeta(p0, a + k2, b + n2 - k2, lower.tail = FALSE)
success <- post >= gamma
ppos <- sum(pmf[success])

cat(sprintf("ppos=%.17g\\n", ppos))
cat(sprintf("k2_min=%.17g\\n", if (any(success)) min(k2[success]) else NA))
cat(sprintf("current_prob=%.17g\\n", pbeta(p0, a, b, lower.tail = FALSE)))
"""


def simon_r(
    design: Dict[str, Any],
    p0: float,
    p1: float,
) -> str:
    d = design
    return f"""# Exact operating characteristics of a Simon two-stage design (base R)
n1 <- {int(d['n1'])}L
r1 <- {int(d['r1'])}L
r <- {int(d['r'])}L
N <- {int(d['N'])}L
p0 <- {_fmt(float(p0))}
p1 <- {_fmt(float(p1))}
n2 <- N - n1

reject <- function(p) {{
  total <- 0
  for (k1 in (r1 + 1):n1) {{
    if (k1 > n1) next
    total <- total + dbinom(k1, n1, p) * pbinom(r - k1 - 1, n2, p, lower.tail = FALSE)
  }}
  total
}}

alpha_actual <- reject(p0)
power_actual <- reject(p1)
pet0 <- pbinom(r1, n1, p0)
pet1 <- pbinom(r1, n1, p1)

cat(sprintf("alpha_actual=%.17g\\n", alpha_actual))
cat(sprintf("power_actual=%.17g\\n", power_actual))
cat(sprintf("EN_p0=%.17g\\n", n1 + (1 - pet0) * n2))
cat(sprintf("PET_p0=%.17g\\n", pet0))
cat(sprintf("EN_p1=%.17g\\n", n1 + (1 - pet1) * n2))
cat(sprintf("PET_p1=%.17g\\n", pet1))
"""


def boin_r(phi: float, phi1: float, phi2: float, y: int, n: int) -> str:
    return f"""# Exact BOIN boundaries and elimination rule (base R, stats only)
phi <- {_fmt(float(phi))}
phi1 <- {_fmt(float(phi1))}
phi2 <- {_fmt(float(phi2))}
y <- {y}L
n <- {n}L

lambda_e <- log((1 - phi1) / (1 - phi)) / log(phi * (1 - phi1) / (phi1 * (1 - phi)))
lambda_d <- log((1 - phi) / (1 - phi2)) / log(phi2 * (1 - phi) / (phi * (1 - phi2)))
p_elim <- pbeta(phi, 1 + y, 1 + n - y, lower.tail = FALSE)

cat(sprintf("lambda_e=%.17g\\n", lambda_e))
cat(sprintf("lambda_d=%.17g\\n", lambda_d))
cat(sprintf("elimination_prob=%.17g\\n", p_elim))
"""


def assurance_r(
    n_per_arm: int,
    sigma: float,
    mu0: float,
    tau0: float,
    alpha: float = 0.05,
) -> str:
    return f"""# Bayesian assurance via base R integrate() (O'Hagan 2005)
n <- {n_per_arm}L
sigma <- {_fmt(float(sigma))}
mu0 <- {_fmt(float(mu0))}
tau0 <- {_fmt(float(tau0))}
alpha <- {_fmt(float(alpha))}

power_at <- function(theta) {{
  ncp <- theta * sqrt(n / 2) / sigma
  z <- qnorm(1 - alpha / 2)
  pnorm(ncp - z) + pnorm(-ncp - z)
}}

if (tau0 == 0) {{
  assurance <- power_at(mu0)
}} else {{
  assurance <- integrate(
    function(theta) dnorm(theta, mu0, tau0) * power_at(theta),
    lower = -Inf, upper = Inf, rel.tol = 1e-12, subdivisions = 2000
  )$value
}}

cat(sprintf("power=%.17g\\n", power_at(mu0)))
cat(sprintf("assurance=%.17g\\n", assurance))
"""
