"""Dependency-free, byte-deterministic SVG generators.

Every coordinate is snapped to six decimal places and then rendered with two
decimals, so the same inputs produce byte-identical files on macOS ARM64 and
Linux x86_64 even when the last bit of a libm result differs.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

from .beta_binomial import BetaSummary
from .special import beta_pdf

__all__ = ["snap", "fmt", "posterior_svg", "boin_oc_svg", "SVG_NS"]

SVG_NS = "http://www.w3.org/2000/svg"

_W = 760
_H = 460
_LEFT = 72.0
_RIGHT = 728.0
_TOP = 48.0
_BOTTOM = 392.0

_INK = "#1a1a1a"
_MUTED = "#666666"
_GRID = "#e3e3e3"
_POST = "#1f4e79"
_PRIOR = "#b05a00"
_SHADE = "#9dc3e6"


def snap(value: float, digits: int = 6) -> float:
    """Snap a float to ``digits`` decimals deterministically."""
    if value == 0.0:
        return 0.0
    scale = 10.0 ** digits
    scaled = round(value * scale)
    if scaled == 0:
        return 0.0
    return scaled / scale


def fmt(value: float) -> str:
    """Snap to six decimals, then format with two decimals (no ``-0.00``)."""
    text = f"{snap(value):.2f}"
    return "0.00" if text == "-0.00" else text


def _nice_step(raw: float) -> float:
    if raw <= 0.0:
        return 1.0
    exponent = math.floor(math.log10(raw))
    base = 10.0 ** exponent
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = mult * base
        if step >= raw:
            return step
    return 10.0 * base


def _path(points: Sequence[Tuple[float, float]]) -> str:
    if not points:
        return ""
    parts = [f"M {fmt(points[0][0])},{fmt(points[0][1])}"]
    for x, y in points[1:]:
        parts.append(f"L {fmt(x)},{fmt(y)}")
    return " ".join(parts)


def _header(title: str, desc: str) -> List[str]:
    return [
        f'<svg xmlns="{SVG_NS}" width="{_W}" height="{_H}" '
        f'viewBox="0 0 {_W} {_H}" role="img">',
        f"<title>{escape(title)}</title>",
        f"<desc>{escape(desc)}</desc>",
        f'<rect x="0" y="0" width="{_W}" height="{_H}" fill="#ffffff"/>',
    ]


def posterior_svg(
    summary: BetaSummary,
    samples: int = 241,
    title: Optional[str] = None,
) -> str:
    """Prior vs posterior Beta density with shaded HPD and p0 reference."""
    a0, b0 = summary.prior
    a1, b1 = summary.posterior
    p0 = summary.p0
    x_min, x_max = 0.0, 1.0

    xs = [x_min + (x_max - x_min) * i / (samples - 1) for i in range(samples)]
    prior_y = [beta_pdf(x, a0, b0) for x in xs]
    post_y = [beta_pdf(x, a1, b1) for x in xs]
    y_max = max(max(prior_y), max(post_y), 1e-9)
    step = _nice_step(y_max / 4.0)
    y_axis = step * math.ceil(y_max / step)
    if y_axis <= 0.0:
        y_axis = step

    def sx(x: float) -> float:
        return _LEFT + (x - x_min) / (x_max - x_min) * (_RIGHT - _LEFT)

    def sy(y: float) -> float:
        return _BOTTOM - y / y_axis * (_BOTTOM - _TOP)

    parts = _header(
        title or "Bayesian Beta posterior",
        "Prior and posterior Beta densities with 95% highest posterior density interval.",
    )

    # Grid and y ticks.
    ticks = int(round(y_axis / step))
    for i in range(ticks + 1):
        value = step * i
        y = sy(value)
        parts.append(
            f'<line x1="{fmt(_LEFT)}" y1="{fmt(y)}" x2="{fmt(_RIGHT)}" y2="{fmt(y)}" '
            f'stroke="{_GRID}" stroke-width="1"/>'
        )
        label = f"{value:.3f}".rstrip("0").rstrip(".")
        if not label:
            label = "0"
        parts.append(
            f'<text x="{fmt(_LEFT - 10)}" y="{fmt(y + 4)}" text-anchor="end" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="12" fill="{_MUTED}">'
            f"{escape(label)}</text>"
        )

    # HPD shading under the posterior.
    lo, hi = summary.hpd_low, summary.hpd_high
    shade_xs = [lo + (hi - lo) * i / 80.0 for i in range(81)]
    shade = [(sx(x), sy(beta_pdf(x, a1, b1))) for x in shade_xs]
    area = f"{_path(shade)} L {fmt(sx(hi))},{fmt(_BOTTOM)} L {fmt(sx(lo))},{fmt(_BOTTOM)} Z"
    parts.append(f'<path d="{area}" fill="{_SHADE}" fill-opacity="0.55" stroke="none"/>')

    # p0 reference line.
    parts.append(
        f'<line x1="{fmt(sx(p0))}" y1="{fmt(_TOP)}" x2="{fmt(sx(p0))}" y2="{fmt(_BOTTOM)}" '
        f'stroke="#c00000" stroke-width="1.5" stroke-dasharray="6 4"/>'
    )
    parts.append(
        f'<text x="{fmt(sx(p0) + 6)}" y="{fmt(_TOP + 14)}" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#c00000">'
        f"p0 = {p0:.3f}</text>"
    )

    # Curves.
    prior_pts = [(sx(x), sy(y)) for x, y in zip(xs, prior_y)]
    post_pts = [(sx(x), sy(y)) for x, y in zip(xs, post_y)]
    parts.append(
        f'<path d="{_path(prior_pts)}" fill="none" stroke="{_PRIOR}" '
        f'stroke-width="1.8" stroke-dasharray="7 4"/>'
    )
    parts.append(
        f'<path d="{_path(post_pts)}" fill="none" stroke="{_POST}" stroke-width="2.4"/>'
    )

    # Axes.
    parts.append(
        f'<line x1="{fmt(_LEFT)}" y1="{fmt(_BOTTOM)}" x2="{fmt(_RIGHT)}" y2="{fmt(_BOTTOM)}" '
        f'stroke="{_INK}" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{fmt(_LEFT)}" y1="{fmt(_TOP)}" x2="{fmt(_LEFT)}" y2="{fmt(_BOTTOM)}" '
        f'stroke="{_INK}" stroke-width="1.2"/>'
    )
    for i in range(6):
        value = i / 5.0
        x = sx(value)
        parts.append(
            f'<line x1="{fmt(x)}" y1="{fmt(_BOTTOM)}" x2="{fmt(x)}" y2="{fmt(_BOTTOM + 5)}" '
            f'stroke="{_INK}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{fmt(x)}" y="{fmt(_BOTTOM + 20)}" text-anchor="middle" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="12" fill="{_MUTED}">'
            f"{value:.1f}</text>"
        )

    parts.append(
        f'<text x="{fmt((_LEFT + _RIGHT) / 2)}" y="{fmt(_BOTTOM + 44)}" text-anchor="middle" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="13" fill="{_INK}">'
        "Response probability p</text>"
    )
    parts.append(
        f'<text x="{fmt(20)}" y="{fmt((_TOP + _BOTTOM) / 2)}" text-anchor="middle" '
        f'transform="rotate(-90 20 {fmt((_TOP + _BOTTOM) / 2)})" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="13" fill="{_INK}">'
        "Posterior density</text>"
    )

    # Legend.
    legend_x = 470.0
    legend_y = 24.0
    parts.append(
        f'<line x1="{fmt(legend_x)}" y1="{fmt(legend_y)}" x2="{fmt(legend_x + 26)}" '
        f'y2="{fmt(legend_y)}" stroke="{_PRIOR}" stroke-width="1.8" stroke-dasharray="7 4"/>'
    )
    parts.append(
        f'<text x="{fmt(legend_x + 32)}" y="{fmt(legend_y + 4)}" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="12" fill="{_INK}">'
        f"Prior Beta({a0:g}, {b0:g})</text>"
    )
    parts.append(
        f'<line x1="{fmt(legend_x + 150)}" y1="{fmt(legend_y)}" x2="{fmt(legend_x + 176)}" '
        f'y2="{fmt(legend_y)}" stroke="{_POST}" stroke-width="2.4"/>'
    )
    parts.append(
        f'<text x="{fmt(legend_x + 182)}" y="{fmt(legend_y + 4)}" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="12" fill="{_INK}">'
        f"Posterior Beta({a1:g}, {b1:g})</text>"
    )

    caption = (
        f"{summary.arm}: {summary.responders}/{summary.n} responders, "
        f"posterior mean {summary.mean:.4f}, 95% HPD [{lo:.4f}, {hi:.4f}], "
        f"P(p > p0) = {summary.prob_gt_p0:.4f}, BF10 = {summary.bf10:.4g}"
    )
    parts.append(
        f'<text x="{fmt((_LEFT + _RIGHT) / 2)}" y="{fmt(_H - 12)}" text-anchor="middle" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="11" fill="{_MUTED}">'
        f"{escape(caption)}</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def boin_oc_svg(
    oc: Dict[str, Any],
    scenario_index: int = 0,
    title: Optional[str] = None,
) -> str:
    """BOIN operating-characteristic bars (MTD %) with a DLT-rate line."""
    scenarios = oc.get("scenarios") or []
    if not scenarios:
        raise ValueError("operating characteristics contain no scenarios")
    if not 0 <= scenario_index < len(scenarios):
        raise ValueError("scenario_index out of range")
    scenario = scenarios[scenario_index]
    doses = scenario["doses"]
    n_doses = len(doses)
    phi = float(oc["boundaries"]["phi"])

    parts = _header(
        title or "BOIN Phase I operating characteristics",
        "MTD selection percentage per dose with observed DLT rate and the target toxicity rate.",
    )

    plot_left = _LEFT + 8.0

    def sy(pct: float) -> float:
        return _BOTTOM - max(0.0, min(100.0, pct)) / 100.0 * (_BOTTOM - _TOP)

    for i in range(0, 101, 20):
        y = sy(float(i))
        parts.append(
            f'<line x1="{fmt(plot_left)}" y1="{fmt(y)}" x2="{fmt(_RIGHT)}" y2="{fmt(y)}" '
            f'stroke="{_GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{fmt(plot_left - 10)}" y="{fmt(y + 4)}" text-anchor="end" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="12" fill="{_MUTED}">'
            f"{i}%</text>"
        )

    slot = (_RIGHT - plot_left) / n_doses
    bar_width = slot * 0.52
    line_points: List[Tuple[float, float]] = []
    for index, dose in enumerate(doses):
        center = plot_left + slot * (index + 0.5)
        top = sy(dose["mtd_selection_pct"])
        colour = "#2f6b9a" if index % 2 == 0 else "#6f9fc4"
        parts.append(
            f'<rect x="{fmt(center - bar_width / 2)}" y="{fmt(top)}" '
            f'width="{fmt(bar_width)}" height="{fmt(_BOTTOM - top)}" '
            f'fill="{colour}" fill-opacity="0.9"/>'
        )
        parts.append(
            f'<text x="{fmt(center)}" y="{fmt(top - 6)}" text-anchor="middle" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="11" fill="{_INK}">'
            f"{dose['mtd_selection_pct']:.1f}</text>"
        )
        parts.append(
            f'<text x="{fmt(center)}" y="{fmt(_BOTTOM + 20)}" text-anchor="middle" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="12" fill="{_MUTED}">'
            f"{dose['dose']}</text>"
        )
        line_points.append((center, sy(dose["mean_dlt_rate_pct"])))

    parts.append(
        f'<path d="{_path(line_points)}" fill="none" stroke="{_PRIOR}" stroke-width="2.2"/>'
    )
    for x, y in line_points:
        parts.append(
            f'<circle cx="{fmt(x)}" cy="{fmt(y)}" r="3.5" fill="{_PRIOR}"/>'
        )

    target_y = sy(100.0 * phi)
    parts.append(
        f'<line x1="{fmt(plot_left)}" y1="{fmt(target_y)}" x2="{fmt(_RIGHT)}" y2="{fmt(target_y)}" '
        f'stroke="#c00000" stroke-width="1.4" stroke-dasharray="6 4"/>'
    )
    parts.append(
        f'<text x="{fmt(_RIGHT - 4)}" y="{fmt(target_y - 6)}" text-anchor="end" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="11" fill="#c00000">'
        f"target phi = {phi:.2f}</text>"
    )

    parts.append(
        f'<line x1="{fmt(plot_left)}" y1="{fmt(_BOTTOM)}" x2="{fmt(_RIGHT)}" y2="{fmt(_BOTTOM)}" '
        f'stroke="{_INK}" stroke-width="1.2"/>'
    )
    parts.append(
        f'<text x="{fmt((plot_left + _RIGHT) / 2)}" y="{fmt(_BOTTOM + 44)}" text-anchor="middle" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="13" fill="{_INK}">'
        "Dose level</text>"
    )
    parts.append(
        f'<text x="{fmt(18)}" y="{fmt((_TOP + _BOTTOM) / 2)}" text-anchor="middle" '
        f'transform="rotate(-90 18 {fmt((_TOP + _BOTTOM) / 2)})" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="13" fill="{_INK}">'
        "Percentage</text>"
    )

    legend_y = 24.0
    parts.append(
        f'<rect x="{fmt(470)}" y="{fmt(legend_y - 8)}" width="16" height="12" '
        f'fill="#4a7ea8"/>'
    )
    parts.append(
        f'<text x="{fmt(492)}" y="{fmt(legend_y + 3)}" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="12" fill="{_INK}">'
        "MTD selection %</text>"
    )
    parts.append(
        f'<line x1="{fmt(600)}" y1="{fmt(legend_y - 2)}" x2="{fmt(624)}" '
        f'y2="{fmt(legend_y - 2)}" stroke="{_PRIOR}" stroke-width="2.2"/>'
    )
    parts.append(
        f'<text x="{fmt(630)}" y="{fmt(legend_y + 3)}" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="12" fill="{_INK}">'
        "DLT rate %</text>"
    )

    rates = ", ".join(f"{r:.2f}" for r in scenario["scenario"])
    caption = (
        f"Scenario {scenario_index + 1}: true DLT rates [{rates}]; "
        f"mean patients {scenario['mean_patients_total']:.2f}; "
        f"mean DLT rate {scenario['mean_dlt_rate_pct']:.1f}%"
    )
    parts.append(
        f'<text x="{fmt((_LEFT + _RIGHT) / 2)}" y="{fmt(_H - 12)}" text-anchor="middle" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="11" fill="{_MUTED}">'
        f"{escape(caption)}</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
