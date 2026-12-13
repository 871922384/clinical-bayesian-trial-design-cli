#!/usr/bin/env Rscript
# Exact Bayesian clinical trial design reference values, computed with base R
# (stats) and serialised with jsonlite.  Run from the repository root:
#
#   Rscript examples/r_cross_check.R --emit tests/r_reference_bayes.json
#
# Every entry is recomputed independently of the Python package; the Python
# test-suite then asserts agreement at the tolerances documented in
# docs/r-crosscheck.md.

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
emit_path <- "tests/r_reference_bayes.json"
i <- 1
while (i <= length(args)) {
  if (args[i] == "--emit" && i < length(args)) {
    emit_path <- args[i + 1]
    i <- i + 2
  } else {
    i <- i + 1
  }
}

hpd_beta <- function(a, b, level = 0.95) {
  alpha <- 1 - level
  if (a > 1 && b > 1) {
    gap <- function(lo) {
      hi <- qbeta(pbeta(lo, a, b) + level, a, b)
      dbeta(lo, a, b) - dbeta(hi, a, b)
    }
    lo_max <- qbeta(1 - level, a, b)
    lo <- uniroot(gap, c(0, lo_max), tol = 1e-15)$root
    hi <- qbeta(pbeta(lo, a, b) + level, a, b)
    return(c(lo, hi))
  }
  if (a <= 1 && b >= 1) {
    return(c(0, qbeta(level, a, b)))
  }
  if (a >= 1 && b <= 1) {
    return(c(qbeta(1 - level, a, b), 1))
  }
  tail <- (1 - level) / 2
  c(qbeta(tail, a, b), qbeta(1 - tail, a, b))
}

beta_cases <- list(
  list(a0 = 0.5, b0 = 0.5, k = 8L, n = 20L, p0 = 0.3, level = 0.95),
  list(a0 = 1, b0 = 1, k = 3L, n = 12L, p0 = 0.25, level = 0.95),
  list(a0 = 0.5, b0 = 0.5, k = 15L, n = 30L, p0 = 0.4, level = 0.9),
  list(a0 = 2, b0 = 3, k = 0L, n = 8L, p0 = 0.2, level = 0.95),
  list(a0 = 1, b0 = 1, k = 0L, n = 0L, p0 = 0.3, level = 0.95)
)

beta_results <- lapply(beta_cases, function(cs) {
  a <- cs$a0 + cs$k
  b <- cs$b0 + cs$n - cs$k
  hpd <- hpd_beta(a, b, cs$level)
  mode <- if (a > 1 && b > 1) (a - 1) / (a + b - 2) else NA
  list(
    a0 = cs$a0, b0 = cs$b0, k = cs$k, n = cs$n, p0 = cs$p0, level = cs$level,
    mean = a / (a + b),
    median = qbeta(0.5, a, b),
    mode = mode,
    sd = sqrt(a * b / ((a + b)^2 * (a + b + 1))),
    ci_low = qbeta((1 - cs$level) / 2, a, b),
    ci_high = qbeta(1 - (1 - cs$level) / 2, a, b),
    hpd_low = hpd[1],
    hpd_high = hpd[2],
    prob_gt_p0 = pbeta(cs$p0, a, b, lower.tail = FALSE),
    bf10 = dbeta(cs$p0, cs$a0, cs$b0) / dbeta(cs$p0, a, b)
  )
})

ppos_cases <- list(
  list(a0 = 0.5, b0 = 0.5, k1 = 8L, n1 = 20L, N = 40L, p0 = 0.3, gamma = 0.95),
  list(a0 = 1, b0 = 1, k1 = 5L, n1 = 15L, N = 35L, p0 = 0.25, gamma = 0.975),
  list(a0 = 0.5, b0 = 0.5, k1 = 0L, n1 = 10L, N = 30L, p0 = 0.2, gamma = 0.9),
  list(a0 = 0.5, b0 = 0.5, k1 = 18L, n1 = 25L, N = 25L, p0 = 0.6, gamma = 0.95)
)

ppos_results <- lapply(ppos_cases, function(cs) {
  a <- cs$a0 + cs$k1
  b <- cs$b0 + cs$n1 - cs$k1
  n2 <- cs$N - cs$n1
  k2 <- 0:n2
  pmf <- choose(n2, k2) * beta(a + k2, b + n2 - k2) / beta(a, b)
  post <- pbeta(cs$p0, a + k2, b + n2 - k2, lower.tail = FALSE)
  success <- post >= cs$gamma
  list(
    a0 = cs$a0, b0 = cs$b0, k1 = cs$k1, n1 = cs$n1, N = cs$N,
    p0 = cs$p0, gamma = cs$gamma,
    ppos = sum(pmf[success]),
    k2_min = if (any(success)) min(k2[success]) else NA,
    current_prob = pbeta(cs$p0, a, b, lower.tail = FALSE)
  )
})

simon_eval <- function(n1, r1, r, N, p0, p1) {
  n2 <- N - n1
  reject <- function(p) {
    total <- 0
    for (k1 in (r1 + 1):n1) {
      total <- total + dbinom(k1, n1, p) * pbinom(r - k1 - 1, n2, p, lower.tail = FALSE)
    }
    total
  }
  pet0 <- pbinom(r1, n1, p0)
  pet1 <- pbinom(r1, n1, p1)
  list(
    n1 = n1, r1 = r1, r = r, N = N, p0 = p0, p1 = p1,
    alpha_actual = reject(p0),
    power_actual = reject(p1),
    EN_p0 = n1 + (1 - pet0) * n2,
    PET_p0 = pet0,
    EN_p1 = n1 + (1 - pet1) * n2,
    PET_p1 = pet1
  )
}

simon_results <- list(
  simon_eval(13L, 3L, 13L, 43L, 0.2, 0.4),
  simon_eval(18L, 4L, 11L, 33L, 0.2, 0.4),
  simon_eval(18L, 2L, 7L, 35L, 0.1, 0.3),
  simon_eval(22L, 2L, 7L, 33L, 0.1, 0.3),
  simon_eval(12L, 4L, 15L, 32L, 0.35, 0.55),
  simon_eval(17L, 6L, 14L, 29L, 0.35, 0.55),
  simon_eval(9L, 0L, 4L, 30L, 0.05, 0.25),
  simon_eval(15L, 0L, 4L, 25L, 0.05, 0.25)
)

boin_cases <- list(
  list(phi = 0.3, y = 3L, n = 6L),
  list(phi = 0.25, y = 2L, n = 9L),
  list(phi = 0.2, y = 0L, n = 3L),
  list(phi = 0.35, y = 7L, n = 12L)
)

boin_results <- lapply(boin_cases, function(cs) {
  phi1 <- 0.6 * cs$phi
  phi2 <- 1.4 * cs$phi
  lambda_e <- log((1 - phi1) / (1 - cs$phi)) /
    log(cs$phi * (1 - phi1) / (phi1 * (1 - cs$phi)))
  lambda_d <- log((1 - cs$phi) / (1 - phi2)) /
    log(phi2 * (1 - cs$phi) / (cs$phi * (1 - phi2)))
  list(
    phi = cs$phi, y = cs$y, n = cs$n,
    lambda_e = lambda_e, lambda_d = lambda_d,
    elimination_prob = pbeta(cs$phi, 1 + cs$y, 1 + cs$n - cs$y, lower.tail = FALSE)
  )
})

assurance_cases <- list(
  list(n = 30L, sigma = 1, mu0 = 0.5, tau0 = 0.2, alpha = 0.05),
  list(n = 64L, sigma = 2, mu0 = 0.4, tau0 = 0.25, alpha = 0.05),
  list(n = 20L, sigma = 1, mu0 = 0.3, tau0 = 0.1, alpha = 0.1)
)

assurance_results <- lapply(assurance_cases, function(cs) {
  power_at <- function(theta) {
    ncp <- theta * sqrt(cs$n / 2) / cs$sigma
    z <- qnorm(1 - cs$alpha / 2)
    pnorm(ncp - z) + pnorm(-ncp - z)
  }
  if (cs$tau0 == 0) {
    bayes <- power_at(cs$mu0)
  } else {
    bayes <- integrate(
      function(theta) dnorm(theta, cs$mu0, cs$tau0) * power_at(theta),
      lower = -Inf, upper = Inf, rel.tol = 1e-12, subdivisions = 2000
    )$value
  }
  list(
    n = cs$n, sigma = cs$sigma, mu0 = cs$mu0, tau0 = cs$tau0, alpha = cs$alpha,
    power = power_at(cs$mu0), assurance = bayes
  )
})

payload <- list(
  r_version = paste(R.version$major, R.version$minor, sep = "."),
  beta = beta_results,
  ppos = ppos_results,
  simon = simon_results,
  boin = boin_results,
  assurance = assurance_results
)

json <- toJSON(payload, digits = 17, auto_unbox = TRUE, pretty = TRUE, na = "null")
writeLines(json, emit_path)
cat(sprintf("wrote %s (%d beta, %d ppos, %d simon, %d boin, %d assurance cases)\n",
            emit_path, length(beta_results), length(ppos_results),
            length(simon_results), length(boin_results), length(assurance_results)))
