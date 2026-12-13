# clinical-bayes-trial

**Zero-dependency Bayesian clinical trial design, monitoring and
operating-characteristic toolkit** for biostatisticians, DSMB methodology
workflows and AI coding agents.

`clinical-bayes-trial` is a Python 3.10+ command line tool (and importable
library, `clinical_bayes_trial_cli`) implemented with the **Python standard
library only**. Every probability is computed with exact discrete sums,
exact incomplete-beta evaluations, or high-order quadrature — no normal
approximations and no third-party runtime packages.

> This is a statistical **trial-design methodology** tool. It provides no
> diagnosis, treatment or prescribing advice, is **not a medical device**, and
> must not be used to make individual patient-care decisions.
> All bundled examples are **100% synthetic** (`SYN-` identifiers) and contain
> no real patient data.

---

## Installation

```bash
python -m pip install "git+https://github.com/871922384/clinical-bayesian-trial-design-cli.git"
```

or from a source checkout:

```bash
python -m pip install .
clinical-bayes-trial --version
```

No runtime dependencies. Tests use `unittest`; R cross-checks use base R
`stats` plus `jsonlite`.

---

## Quick start

```bash
# Exact Beta posterior with equal-tailed and HPD intervals, P(p > p0), BF10
clinical-bayes-trial beta-binomial -k 8 --n 20 --p0 0.3 --prior jeffreys

# Cohort file (JSON or CSV) — one row per synthetic arm
clinical-bayes-trial beta-binomial --csv examples/beta_binomial_arms.csv --json

# Exact predictive probability of success at an interim look
clinical-bayes-trial ppos -k 8 --n 20 --total 40 --p0 0.3 --gamma 0.95 --grid

# Simon two-stage optimal + minimax designs (exact binomial tails)
clinical-bayes-trial simon-two-stage --p0 0.05 --p1 0.25 --alpha 0.05 --beta 0.10

# BOIN boundaries + seeded operating characteristics
clinical-bayes-trial boin-phase1 --phi 0.30 --n-trials 2000 --seed 20260101 \
  --scenario "0.02,0.05,0.10,0.20,0.35"

# O'Hagan Bayesian assurance versus classical power
clinical-bayes-trial assurance --n-per-arm 30 --sigma 1.0 --effect 0.5 --tau0 0.2

# Deterministic publication-ready SVG figures (no matplotlib / cairo)
clinical-bayes-trial plot-posterior -k 8 --n 20 --p0 0.3 --out posterior.svg
clinical-bayes-trial plot-boin-oc --phi 0.3 --out boin-oc.svg

# Machine-readable engine catalogue
clinical-bayes-trial engines --json

# Reproducible base-R script for any analysis
clinical-bayes-trial ppos -k 8 --n 20 --total 40 --p0 0.3 --r-code > ppos.R
Rscript ppos.R
```

Add `--json` to any analysis subcommand for a stable JSON document suitable
for downstream automation.

---

## Engines

### 1. `beta-binomial` — exact conjugate monitoring

With prior `Beta(a0, b0)` and `k` responders among `n` patients the posterior is
`Beta(a0 + k, b0 + n - k)`. The engine reports the exact posterior mean,
median, mode, SD, the exact equal-tailed interval, the exact **highest
posterior density** interval, `P(p > p0 | data)`, and the **Savage–Dickey Bayes
factor**

```
BF10 = f_prior(p0) / f_posterior(p0)
```

against the point null `H0: p = p0`. Defaults are Jeffreys `Beta(0.5, 0.5)` or
uniform `Beta(1, 1)`; any positive pair is accepted (`--prior 2,3`).

HPD intervals are solved from `f(lo) = f(hi)` together with
`F(hi) - F(lo) = level`; monotone Beta densities yield one-sided HPD limits.

### 2. `ppos` — exact predictive probability of success

For an interim `(k1, n1)`, planned total `N`, and decision rule
`P(p > p0 | final data) >= gamma`, the number of future responders follows a
Beta-Binomial distribution:

```
k2 | data ~ BetaBinomial(N - n1, a0 + k1, b0 + n1 - k1)
PPoS = sum_{k2 : posterior success} Pr(k2 | data)
```

The sum runs over **every** `k2 = 0 … N - n1` using `math.fsum`; `k2_min` is
the smallest future responder count that reaches the success threshold, and
`--grid` prints the full predictive/futility-efficacy table.

### 3. `simon-two-stage` — exact Simon (1989) designs

Enumerates every `(r1, n1, r, N)` with `1 <= n1 < N <= max_n`, computing type I
error and power from exact binomial tails:

```
alpha = sum_{k1 > r1} Bin(k1; n1, p0) * P(K2 >= r - k1; n2, p0)
EN(p0) = n1 + (1 - PET(p0)) * n2,   PET(p0) = P(K1 <= r1 | p0)
```

The **optimal** design minimises `EN(p0)`; the **minimax** design minimises
`N`. Both are reported with exact `alpha_actual`, `power_actual`, `EN(p0)` and
`PET(p0)`.

### 4. `boin-phase1` — BOIN boundaries and operating characteristics

For target DLT rate `phi`, `phi1 = 0.6 phi`, `phi2 = 1.4 phi` and equal prior
weights the escalation/de-escalation boundaries are

```
lambda_e = log((1 - phi1)/(1 - phi)) / log(phi (1 - phi1) / (phi1 (1 - phi)))
lambda_d = log((1 - phi)/(1 - phi2)) / log(phi2 (1 - phi) / (phi (1 - phi2)))
```

Decision rule: escalate if the observed rate is `<= lambda_e`, de-escalate if
`>= lambda_d`, otherwise stay. A dose is eliminated when
`P(p_j > phi | data) > 0.95` under a `Beta(1, 1)` prior, and the MTD is the
treated, non-eliminated dose whose observed rate is closest to `phi`.
Simulations are fully determined by `--seed` (Mersenne Twister, cohort size
`--cohort`, `--n-trials` replicates) and report per-dose MTD selection %,
observed DLT rate and average patients treated.

### 5. `assurance` — O'Hagan (2005) Bayesian assurance

For a two-arm trial with `n` patients per arm, known `sigma` and two-sided
`alpha`, classical power at effect `theta` is

```
Phi(theta sqrt(n/2)/sigma - z_{1-alpha/2}) + Phi(-theta sqrt(n/2)/sigma - z_{1-alpha/2})
```

Assurance integrates that power over the design prior
`theta ~ N(mu0, tau0^2)` using Gauss–Hermite quadrature. The CLI prints
classical power and assurance side by side across a sample-size grid.

### 6. `plot-posterior` and `plot-boin-oc` — deterministic SVG

Pure-Python SVG writers. Every coordinate is snapped to six decimals with
`round()` and then printed with two decimals, so the same inputs produce
**byte-identical** files on macOS ARM64 and Linux x86_64. The posterior figure
shades the 95% HPD region and marks `p0`; the BOIN figure combines MTD
selection bars with the observed DLT-rate line and the target line.

---

## Numerical verification against R 4.6.1

`examples/r_cross_check.R` recomputes every engine independently with base R
`stats` (`dbeta`, `pbeta`, `qbeta`, `dbinom`, `pbinom`, `uniroot`, `integrate`)
and serialises reference values to `tests/r_reference_bayes.json`. The Python
suite asserts:

| Engine | Quantity | Tolerance |
| --- | --- | --- |
| `beta-binomial` | mean/median/SD/CI/HPD/P(p>p0)/BF10 | `< 1e-10` |
| `ppos` | exact Beta-Binomial PPoS sum | `< 1e-12` |
| `simon-two-stage` | `alpha_actual`, `power_actual`, `EN`, `PET` | `< 1e-12` |
| `boin-phase1` | `lambda_e`, `lambda_d`, elimination probability | `< 1e-12` |
| `assurance` | Gauss-Hermite integral versus `integrate()` | `< 1e-9` |

See [docs/r-crosscheck.md](docs/r-crosscheck.md) for the case list and the
measured maximum absolute deltas.

Reproduce locally:

```bash
Rscript examples/r_cross_check.R --emit tests/r_reference_bayes.json
python -m unittest tests.test_r_crosscheck -v
```

---

## Repository layout

```
src/clinical_bayes_trial_cli/   library + CLI (stdlib only)
tests/                          unittest suite, R reference JSON
examples/                       synthetic SYN- scenarios + r_cross_check.R
gallery/                        SVGs generated by scripts/build_gallery.sh
docs/r-crosscheck.md            R verification protocol and deltas
```

Regenerate the gallery and confirm byte-level determinism:

```bash
bash scripts/build_gallery.sh
git diff --exit-code -- gallery
```

---

## Related tools

- [Jikeyan clinical research tools](https://jikeyan.cn/en/tools/)
- [Jikeyan global mesh](https://global.jikeyan.cn/en/mesh/)
- [Jikeyan downloads](https://jikeyan.cn/download/)
- [jikeyan-research-mcp](https://github.com/871922384/jikeyan-research-mcp) — research MCP server
- [medical-sample-size-calculator](https://github.com/871922384/medical-sample-size-calculator) — classical sample-size calculator
- [clinical-trial-randomization-cli](https://github.com/871922384/clinical-trial-randomization-cli) — randomization and allocation CLI

## Citation

See [CITATION.cff](CITATION.cff). MIT licensed.

## References

- Simon R. (1989). Optimal two-stage designs for phase II clinical trials.
  *Controlled Clinical Trials* 10:1–10.
- Liu S. & Yuan Y. (2015). Bayesian optimal interval designs for phase I
  clinical trials. *Journal of the Royal Statistical Society: Series C*
  64:507–523.
- O'Hagan A., Stevens J.W. & Campbell M.J. (2005). Assurance in clinical trial
  design. *Pharmaceutical Statistics* 4:187–201.
- Savage L.J. (1961). The subjective basis of statistical practice.
  Technical report, University of Michigan.
