"""Command line interface for ``clinical-bayes-trial``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .assurance import AssuranceResult, assurance, assurance_table, classical_power
from .beta_binomial import (
    BetaSummary,
    load_arms,
    resolve_prior,
    summarize,
    summarize_arms,
)
from .boin import (
    boin_boundaries,
    default_scenarios,
    elimination_probability,
    operating_characteristics,
)
from .ppos import ppos
from .rcode import assurance_r, beta_binomial_r, boin_r, ppos_r, simon_r
from .simon import simon_design
from .svg import boin_oc_svg, posterior_svg

_ENGINES: List[Dict[str, str]] = [
    {
        "name": "beta-binomial",
        "summary": "Exact conjugate Beta posterior: mean, median, mode, SD, equal-tailed and HPD intervals, P(p > p0), Savage-Dickey BF10.",
        "reference": "Savage (1961); Dickey (1971); Gelman et al. (2013), Bayesian Data Analysis.",
    },
    {
        "name": "ppos",
        "summary": "Exact Beta-Binomial predictive probability of success over all future responder counts.",
        "reference": "Lee & Liu (2008); Dmitrienko & Wang (2013).",
    },
    {
        "name": "simon-two-stage",
        "summary": "Exact Simon (1989) optimal and minimax single-arm Phase II designs with exact binomial tails.",
        "reference": "Simon R. (1989), Controlled Clinical Trials 10:1-10.",
    },
    {
        "name": "boin-phase1",
        "summary": "BOIN escalation/de-escalation boundaries, elimination rule and seeded operating characteristics.",
        "reference": "Liu S. & Yuan Y. (2015), Clinical Cancer Research 21:3870-3878.",
    },
    {
        "name": "assurance",
        "summary": "Bayesian assurance integrating exact normal power over a design prior (Gauss-Hermite).",
        "reference": "O'Hagan A., Stevens J.W. & Campbell M.J. (2005), Pharmaceutical Statistics 4:187-201.",
    },
    {
        "name": "plot-posterior",
        "summary": "Deterministic SVG of prior vs posterior Beta densities with the 95% HPD interval shaded.",
        "reference": "Generated with the zero-dependency SVG writer in this package.",
    },
    {
        "name": "plot-boin-oc",
        "summary": "Deterministic SVG bar+line chart of BOIN MTD selection and DLT rates by dose.",
        "reference": "Generated with the zero-dependency SVG writer in this package.",
    },
]


def _print_pairs(pairs: Sequence[Sequence[Any]], indent: int = 2) -> None:
    width = max(len(str(row[0])) for row in pairs) if pairs else 0
    pad = " " * indent
    for key, value in pairs:
        print(f"{pad}{str(key):<{width}}  {value}")


def _summary_pairs(summary: BetaSummary) -> List[List[Any]]:
    return [
        ["engine", "beta-binomial"],
        ["arm", summary.arm],
        ["prior", f"Beta({summary.prior[0]:g}, {summary.prior[1]:g})"],
        ["data", f"{summary.responders}/{summary.n} responders"],
        ["p0", f"{summary.p0:.6g}"],
        ["posterior", f"Beta({summary.alpha_post:g}, {summary.beta_post:g})"],
        ["mean", f"{summary.mean:.6f}"],
        ["median", f"{summary.median:.6f}"],
        ["mode", "n/a" if summary.mode is None else f"{summary.mode:.6f}"],
        ["sd", f"{summary.sd:.6f}"],
        [
            f"{100 * summary.level:g}% equal-tailed CI",
            f"[{summary.ci_low:.6f}, {summary.ci_high:.6f}]",
        ],
        [
            f"{100 * summary.level:g}% HPD interval",
            f"[{summary.hpd_low:.6f}, {summary.hpd_high:.6f}]",
        ],
        ["P(p > p0 | data)", f"{summary.prob_gt_p0:.6f}"],
        ["Savage-Dickey BF10", f"{summary.bf10:.6g}"],
    ]


def _print_beta(summaries: Sequence[BetaSummary], as_json: bool) -> None:
    if as_json:
        if len(summaries) == 1:
            print(json.dumps(summaries[0].as_dict(), indent=2, allow_nan=True))
        else:
            print(
                json.dumps(
                    {
                        "engine": "beta-binomial",
                        "arms": [s.as_dict() for s in summaries],
                    },
                    indent=2,
                    allow_nan=True,
                )
            )
        return
    for index, summary in enumerate(summaries):
        header = f"Cohort arm {summary.arm}"
        print(header)
        print("-" * len(header))
        _print_pairs(_summary_pairs(summary))
        if index != len(summaries) - 1:
            print()


def _cmd_beta(args: argparse.Namespace) -> int:
    prior = resolve_prior(args.prior)
    if args.csv or args.arms:
        source = args.csv or args.arms
        rows = load_arms(source)
        summaries = summarize_arms(rows, args.p0, prior, args.level)
    else:
        if args.responders is None or args.n is None:
            raise ValueError("beta-binomial requires --responders and --n (or --csv)")
        summaries = [
            summarize(
                args.responders,
                args.n,
                args.p0,
                prior,
                args.level,
                arm=args.arm_id,
            )
        ]
    if args.r_code:
        summary = summaries[0]
        print(
            beta_binomial_r(
                summary.responders,
                summary.n,
                summary.p0,
                summary.prior[0],
                summary.prior[1],
                summary.level,
            )
        )
        return 0
    _print_beta(summaries, args.json)
    return 0


def _cmd_ppos(args: argparse.Namespace) -> int:
    prior = resolve_prior(args.prior)
    result = ppos(
        args.responders,
        args.n,
        args.total,
        args.p0,
        args.gamma,
        prior,
        include_grid=args.grid,
    )
    if args.r_code:
        print(
            ppos_r(
                args.responders,
                args.n,
                args.total,
                args.p0,
                args.gamma,
                prior[0],
                prior[1],
            )
        )
        return 0
    if args.json:
        print(json.dumps(result.as_dict(), indent=2, allow_nan=True))
        return 0
    pairs: List[List[Any]] = [
        ["engine", "ppos"],
        ["interim", f"{result.responders}/{result.n}"],
        ["planned total", result.total],
        ["future patients", result.n2],
        ["prior", f"Beta({result.prior[0]:g}, {result.prior[1]:g})"],
        ["decision threshold gamma", f"{result.gamma:.6g}"],
        ["P(p > p0) now", f"{result.current_prob:.6f}"],
        ["PPoS", f"{result.ppos:.6f}"],
        ["minimum future responders k2_min", result.k2_min],
    ]
    _print_pairs(pairs)
    if args.grid and result.rows:
        print()
        print("k2  predictive_prob  posterior_prob_gt_p0  success")
        for row in result.rows:
            print(
                f"{row['k2']:>2}  {row['predicted_prob']:.8f}         "
                f"{row['posterior_prob_gt_p0']:.8f}            {row['success']}"
            )
    return 0


def _cmd_simon(args: argparse.Namespace) -> int:
    result = simon_design(
        args.p0, args.p1, args.alpha, args.beta, max_n=args.max_n
    )
    if args.r_code:
        print(simon_r(result["optimal"], args.p0, args.p1))
        return 0
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=True))
        return 0
    print("engine: simon-two-stage")
    print(
        "inputs: p0={p0:.6g} p1={p1:.6g} alpha={a:.6g} beta={b:.6g} max_n={m}".format(
            p0=args.p0, p1=args.p1, a=args.alpha, b=args.beta, m=args.max_n
        )
    )
    header = "design    n1  r1   r   N   alpha_actual  power_actual  EN(p0)   PET(p0)"
    print(header)
    print("-" * len(header))
    for key in ("optimal", "minimax"):
        d = result[key]
        print(
            f"{key:<8} {d['n1']:>3} {d['r1']:>3} {d['r']:>3} {d['N']:>3}   "
            f"{d['alpha_actual']:.8f}   {d['power_actual']:.8f}   "
            f"{d['EN_p0']:.4f}   {d['PET_p0']:.4f}"
        )
    return 0


def _parse_scenarios(raw: Sequence[str]) -> List[List[float]]:
    scenarios: List[List[float]] = []
    for item in raw or []:
        rates = [float(part) for part in item.replace(" ", "").split(",") if part]
        if not rates:
            raise ValueError("scenario must contain at least one rate")
        scenarios.append(rates)
    return scenarios


def _cmd_boin(args: argparse.Namespace) -> int:
    boundaries = boin_boundaries(args.phi, args.phi1, args.phi2)
    scenarios = _parse_scenarios(args.scenario) or default_scenarios()
    if args.r_code:
        print(
            boin_r(
                boundaries.phi,
                boundaries.phi1,
                boundaries.phi2,
                args.dlt,
                args.dose_n,
            )
        )
        return 0
    oc = operating_characteristics(
        scenarios,
        boundaries,
        n_trials=args.n_trials,
        seed=args.seed,
        cohort=args.cohort,
        max_n=args.max_n,
    )
    if args.json:
        print(json.dumps(oc, indent=2, allow_nan=True))
        return 0
    pairs: List[List[Any]] = [
        ["engine", "boin-phase1"],
        ["target phi", f"{boundaries.phi:.6f}"],
        ["phi1 (escalation anchor)", f"{boundaries.phi1:.6f}"],
        ["phi2 (de-escalation anchor)", f"{boundaries.phi2:.6f}"],
        ["lambda_e", f"{boundaries.lambda_e:.6f}"],
        ["lambda_d", f"{boundaries.lambda_d:.6f}"],
        ["elimination rule", "P(p > phi | data) > 0.95"],
        ["simulations", f"{args.n_trials} (seed {args.seed}, cohort {args.cohort})"],
    ]
    _print_pairs(pairs)
    for index, scenario in enumerate(oc["scenarios"]):
        print()
        print(
            "scenario {}: true DLT rates {}".format(
                index + 1, ", ".join(f"{r:.3f}" for r in scenario["scenario"])
            )
        )
        print("dose  MTD%   DLT%   patients")
        for dose in scenario["doses"]:
            print(
                f"{dose['dose']:>4}  {dose['mtd_selection_pct']:>5.1f}  "
                f"{dose['mean_dlt_rate_pct']:>5.1f}  {dose['mean_patients']:>8.2f}"
            )
        print(
            "total: patients {:.2f}, DLT rate {:.1f}%, no MTD {:.1f}%".format(
                scenario["mean_patients_total"],
                scenario["mean_dlt_rate_pct"],
                scenario["no_mtd_pct"],
            )
        )
    return 0


def _cmd_assurance(args: argparse.Namespace) -> int:
    if args.n_per_arm < 1:
        raise ValueError("--n-per-arm must be >= 1")
    result = AssuranceResult(
        n_per_arm=args.n_per_arm,
        sigma=args.sigma,
        mu0=args.effect,
        tau0=args.tau0,
        alpha=args.alpha,
        power_at_mu0=classical_power(args.n_per_arm, args.sigma, args.effect, args.alpha),
        assurance=assurance(
            args.n_per_arm, args.sigma, args.effect, args.tau0, args.alpha
        ),
        nodes=96,
    )
    if args.r_code:
        print(assurance_r(args.n_per_arm, args.sigma, args.effect, args.tau0, args.alpha))
        return 0
    grid = [int(part) for part in args.grid.replace(" ", "").split(",") if part]
    if args.json:
        payload = result.as_dict()
        payload["table"] = assurance_table(
            grid, args.sigma, args.effect, args.tau0, args.alpha
        )
        print(json.dumps(payload, indent=2, allow_nan=True))
        return 0
    pairs: List[List[Any]] = [
        ["engine", "assurance"],
        ["n per arm", result.n_per_arm],
        ["sigma", f"{result.sigma:.6g}"],
        ["design prior", f"theta ~ N({result.mu0:.6g}, {result.tau0:.6g}^2)"],
        ["alpha (two-sided)", f"{result.alpha:.6g}"],
        ["classical power at mu0", f"{result.power_at_mu0:.6f}"],
        ["Bayesian assurance", f"{result.assurance:.6f}"],
    ]
    _print_pairs(pairs)
    print()
    print("n_per_arm   power      assurance")
    for row in assurance_table(
        grid, args.sigma, args.effect, args.tau0, args.alpha
    ):
        print(
            f"{row['n_per_arm']:>9}   {row['power']:.6f}   {row['assurance']:.6f}"
        )
    return 0


def _cmd_plot_posterior(args: argparse.Namespace) -> int:
    summary = summarize(
        args.responders,
        args.n,
        args.p0,
        args.prior,
        args.level,
        arm=args.arm_id,
    )
    svg = posterior_svg(summary)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(svg)
    print(args.out)
    return 0


def _cmd_plot_boin(args: argparse.Namespace) -> int:
    boundaries = boin_boundaries(args.phi, args.phi1, args.phi2)
    scenarios = _parse_scenarios(args.scenario) or default_scenarios()
    oc = operating_characteristics(
        scenarios,
        boundaries,
        n_trials=args.n_trials,
        seed=args.seed,
        cohort=args.cohort,
        max_n=args.max_n,
    )
    svg = boin_oc_svg(oc, scenario_index=args.scenario_index)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(svg)
    print(args.out)
    return 0


def _cmd_engines(args: argparse.Namespace) -> int:
    if args.json:
        print(
            json.dumps(
                {"version": __version__, "engines": _ENGINES}, indent=2
            )
        )
        return 0
    print(f"clinical-bayes-trial {__version__}")
    print("Zero-dependency Bayesian clinical trial design engines")
    print()
    for engine in _ENGINES:
        print(engine["name"])
        print(f"  {engine['summary']}")
        print(f"  reference: {engine['reference']}")
        print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical-bayes-trial",
        description=(
            "Bayesian clinical trial monitoring, PPoS, Simon two-stage and "
            "BOIN Phase I design tools (stdlib only)."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    beta = sub.add_parser("beta-binomial", help="exact Beta-Binomial posterior")
    beta.add_argument("--responders", "-k", type=int)
    beta.add_argument("--n", type=int)
    beta.add_argument("--p0", type=float, default=0.3)
    beta.add_argument("--prior", default="jeffreys")
    beta.add_argument("--level", type=float, default=0.95)
    beta.add_argument("--arm-id", default="SYN-ARM-01")
    beta.add_argument("--csv")
    beta.add_argument("--arms")
    beta.add_argument("--json", action="store_true")
    beta.add_argument("--r-code", action="store_true")
    beta.set_defaults(func=_cmd_beta)

    pp = sub.add_parser("ppos", help="exact predictive probability of success")
    pp.add_argument("--responders", "-k", type=int, required=True)
    pp.add_argument("--n", type=int, required=True)
    pp.add_argument("--total", type=int, required=True)
    pp.add_argument("--p0", type=float, default=0.3)
    pp.add_argument("--gamma", type=float, default=0.95)
    pp.add_argument("--prior", default="jeffreys")
    pp.add_argument("--grid", action="store_true")
    pp.add_argument("--json", action="store_true")
    pp.add_argument("--r-code", action="store_true")
    pp.set_defaults(func=_cmd_ppos)

    simon = sub.add_parser("simon-two-stage", help="exact Simon two-stage designs")
    simon.add_argument("--p0", type=float, required=True)
    simon.add_argument("--p1", type=float, required=True)
    simon.add_argument("--alpha", type=float, default=0.05)
    simon.add_argument("--beta", type=float, default=0.2)
    simon.add_argument("--max-n", type=int, default=100)
    simon.add_argument("--json", action="store_true")
    simon.add_argument("--r-code", action="store_true")
    simon.set_defaults(func=_cmd_simon)

    boin = sub.add_parser("boin-phase1", help="BOIN boundaries and simulations")
    boin.add_argument("--phi", type=float, default=0.3)
    boin.add_argument("--phi1", type=float, default=None)
    boin.add_argument("--phi2", type=float, default=None)
    boin.add_argument("--scenario", action="append", default=[])
    boin.add_argument("--n-trials", type=int, default=2000)
    boin.add_argument("--seed", type=int, default=20260101)
    boin.add_argument("--cohort", type=int, default=3)
    boin.add_argument("--max-n", type=int, default=30)
    boin.add_argument("--dlt", type=int, default=3)
    boin.add_argument("--dose-n", type=int, default=6)
    boin.add_argument("--json", action="store_true")
    boin.add_argument("--r-code", action="store_true")
    boin.set_defaults(func=_cmd_boin)

    ass = sub.add_parser("assurance", help="O'Hagan Bayesian assurance")
    ass.add_argument("--n-per-arm", type=int, default=30)
    ass.add_argument("--sigma", type=float, default=1.0)
    ass.add_argument("--effect", type=float, default=0.5)
    ass.add_argument("--tau0", type=float, default=0.2)
    ass.add_argument("--alpha", type=float, default=0.05)
    ass.add_argument("--grid", default="20,30,40,50,60,80,100")
    ass.add_argument("--json", action="store_true")
    ass.add_argument("--r-code", action="store_true")
    ass.set_defaults(func=_cmd_assurance)

    plot = sub.add_parser("plot-posterior", help="SVG prior/posterior plot")
    plot.add_argument("--responders", "-k", type=int, required=True)
    plot.add_argument("--n", type=int, required=True)
    plot.add_argument("--p0", type=float, default=0.3)
    plot.add_argument("--prior", default="jeffreys")
    plot.add_argument("--level", type=float, default=0.95)
    plot.add_argument("--arm-id", default="SYN-ARM-01")
    plot.add_argument("--out", required=True)
    plot.set_defaults(func=_cmd_plot_posterior)

    plotb = sub.add_parser("plot-boin-oc", help="SVG BOIN operating characteristics")
    plotb.add_argument("--phi", type=float, default=0.3)
    plotb.add_argument("--phi1", type=float, default=None)
    plotb.add_argument("--phi2", type=float, default=None)
    plotb.add_argument("--scenario", action="append", default=[])
    plotb.add_argument("--n-trials", type=int, default=2000)
    plotb.add_argument("--seed", type=int, default=20260101)
    plotb.add_argument("--cohort", type=int, default=3)
    plotb.add_argument("--max-n", type=int, default=30)
    plotb.add_argument("--scenario-index", type=int, default=0)
    plotb.add_argument("--out", required=True)
    plotb.set_defaults(func=_cmd_plot_boin)

    engines = sub.add_parser("engines", help="list available engines")
    engines.add_argument("--json", action="store_true")
    engines.set_defaults(func=_cmd_engines)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
