"""Zero-dependency Bayesian clinical trial design toolkit.

The package implements exact Beta-Binomial monitoring, predictive probability
of success, Simon two-stage designs, BOIN Phase I operating characteristics,
Bayesian assurance and deterministic SVG figures using only the Python
standard library.
"""

__version__ = "1.0.0"

from .assurance import assurance, assurance_table, classical_power
from .beta_binomial import (
    PRIORS,
    BetaSummary,
    bayes_factor,
    hpd_interval,
    resolve_prior,
    summarize,
)
from .boin import boin_boundaries, elimination_probability, operating_characteristics
from .ppos import ppos
from .simon import evaluate_design, simon_design

__all__ = [
    "__version__",
    "PRIORS",
    "BetaSummary",
    "assurance",
    "assurance_table",
    "bayes_factor",
    "boin_boundaries",
    "classical_power",
    "elimination_probability",
    "evaluate_design",
    "hpd_interval",
    "operating_characteristics",
    "ppos",
    "resolve_prior",
    "simon_design",
    "summarize",
]
