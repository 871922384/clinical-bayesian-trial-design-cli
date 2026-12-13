# R 4.6.1 numerical cross-check

Every analytical engine is verified against **R 4.6.1** running base `stats`
only (`jsonlite` is used exclusively to serialise results). The R script
`examples/r_cross_check.R` recomputes the reference values from scratch — it
does not import or call any Python code.

```bash
Rscript examples/r_cross_check.R --emit tests/r_reference_bayes.json
python -m unittest tests.test_r_crosscheck -v
```

CI regenerates `tests/r_reference_bayes.json` on every run and then executes
the Python suite plus every `--r-code` script with `Rscript`, so a change in
either implementation is caught immediately.

## Reference cases

### Beta-Binomial posterior (5 cases)

| prior `(a0, b0)` | responders / n | `p0` | level |
| --- | --- | --- | --- |
| (0.5, 0.5) Jeffreys | 8 / 20 | 0.30 | 0.95 |
| (1, 1) uniform | 3 / 12 | 0.25 | 0.95 |
| (0.5, 0.5) Jeffreys | 15 / 30 | 0.40 | 0.90 |
| (2, 3) | 0 / 8 | 0.20 | 0.95 |
| (1, 1) uniform | 0 / 0 | 0.30 | 0.95 |

Compared quantities: posterior mean, median, mode, SD, equal-tailed limits,
HPD limits, `P(p > p0 | data)`, Savage–Dickey `BF10`. R computes the HPD limits
by solving `dbeta(lo) = dbeta(hi)` with `uniroot(tol = 1e-15)` on the same
bracket used by the Python bisection.

### PPoS (4 cases)

| interim `(k1, n1)` | planned `N` | `p0` | `gamma` | prior |
| --- | --- | --- | --- | --- |
| (8, 20) | 40 | 0.30 | 0.95 | Jeffreys |
| (5, 15) | 35 | 0.25 | 0.975 | uniform |
| (0, 10) | 30 | 0.20 | 0.90 | Jeffreys |
| (18, 25) | 25 | 0.60 | 0.95 | Jeffreys |

R forms the Beta-Binomial predictive pmf as
`choose(n2, k2) * beta(a + k2, b + n2 - k2) / beta(a, b)` and sums the terms
whose final posterior probability reaches `gamma`.

### Simon two-stage designs (8 evaluated designs)

| `p0` | `p1` | designs (n1, r1, r, N) |
| --- | --- | --- |
| 0.20 | 0.40 | (13, 3, 13, 43) optimal, (18, 4, 11, 33) minimax |
| 0.10 | 0.30 | (18, 2, 7, 35) optimal, (22, 2, 7, 33) minimax |
| 0.35 | 0.55 | (12, 4, 15, 32) optimal, (17, 6, 14, 29) minimax |
| 0.05 | 0.25 | (9, 0, 4, 30) optimal, (15, 0, 4, 25) minimax |

R recomputes `alpha_actual`, `power_actual`, `EN(p0)`, `PET(p0)`, `EN(p1)` and
`PET(p1)` for each design directly from `dbinom`/`pbinom`. A separate Python
test asserts that `simon_design` returns those same designs; the design search
itself is additionally checked against a naive brute-force enumerator in the
unit suite.

### BOIN (4 cases)

| `phi` | data `(y / n)` |
| --- | --- |
| 0.30 | 3 / 6 |
| 0.25 | 2 / 9 |
| 0.20 | 0 / 3 |
| 0.35 | 7 / 12 |

Compares `lambda_e`, `lambda_d` and the elimination probability
`P(p > phi | data)` computed as `pbeta(phi, 1 + y, 1 + n - y, lower.tail = FALSE)`.

### Assurance (3 cases)

| n / arm | sigma | mu0 | tau0 | alpha |
| --- | --- | --- | --- | --- |
| 30 | 1.0 | 0.50 | 0.20 | 0.05 |
| 64 | 2.0 | 0.40 | 0.25 | 0.05 |
| 20 | 1.0 | 0.30 | 0.10 | 0.10 |

R evaluates `integrate(dnorm(theta, mu0, tau0) * power(theta), -Inf, Inf,
rel.tol = 1e-12)`; Python uses 96-node Gauss–Hermite quadrature.

## Tolerances and measured deltas

Measured on 2026-12-13 with R 4.6.1 on macOS ARM64 (`tests/r_reference_bayes.json`
regenerated immediately before the measurement):

| Engine | Required tolerance | Measured max absolute delta |
| --- | --- | --- |
| Beta-Binomial summary (incl. HPD, BF10) | `< 1e-10` | `7.8e-16` |
| PPoS exact sum | `< 1e-12` | `1.9e-15` |
| Simon `alpha`/`power`/`EN`/`PET` | `< 1e-12` | `3.6e-14` |
| BOIN boundaries + elimination | `< 1e-12` | `1.0e-15` |
| Bayesian assurance integral | `< 1e-9` | `3.3e-16` |

The Simon delta is dominated by the order of the floating-point summation in
`EN(p0) = n1 + (1 - PET) * n2`; it remains two orders of magnitude inside the
`1e-12` budget.

## Determinism of generated SVGs

`scripts/build_gallery.sh` regenerates `gallery/*.svg`. Coordinates are
snapped with `round(x, 6)` and formatted with two decimals, so libm
last-bit differences between macOS ARM64 and Linux x86_64 cannot change the
rendered text. CI enforces this with:

```bash
bash scripts/build_gallery.sh
git diff --exit-code -- gallery
```
