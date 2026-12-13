#!/usr/bin/env bash
# Regenerate the deterministic SVG gallery.  Requires only Python 3.10+.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p "${ROOT}/gallery"

"${PYTHON_BIN}" -m clinical_bayes_trial_cli plot-posterior \
  -k 12 --n 34 --p0 0.35 --prior uniform --arm-id SYN-GAL-01 \
  --out "${ROOT}/gallery/posterior-uniform.svg"

"${PYTHON_BIN}" -m clinical_bayes_trial_cli plot-posterior \
  -k 21 --n 48 --p0 0.40 --prior jeffreys --arm-id SYN-GAL-02 \
  --out "${ROOT}/gallery/posterior-jeffreys.svg"

"${PYTHON_BIN}" -m clinical_bayes_trial_cli plot-boin-oc \
  --phi 0.30 --n-trials 2000 --seed 20260101 \
  --scenario "0.02,0.05,0.10,0.20,0.35" \
  --out "${ROOT}/gallery/boin-oc.svg"

echo "gallery rebuilt in ${ROOT}/gallery"
