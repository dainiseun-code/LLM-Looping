#!/usr/bin/env python3
"""Publication-grade zero-dependency SVG figure generator for Stage 6 LLM-Looping results.

Generates:
1. `accuracy_vs_k.svg`: 4-tier held-out ladder (Near-OOD primary, In-Domain, Far-OOD GSM8K,
   Factual Control MMLU) across loop depths `k = 1..4` vs M2/M3/7B/13B/M1 reference lines.
2. `accuracy_vs_flops.svg`: Pooled Near-OOD accuracy vs log-scale forward compute
   (`GFLOPs/token` and `TFLOPs/problem`).
3. `boardgameqa_by_depth.svg`: Multi-hop rule-depth (`1, 2, 3`) breakdown on `BoardgameQA`.
4. `loop_probes_trajectories.svg`: Mechanistic per-loop hidden-state and early-exit logit-lens
   trajectories (`cos_sim_prev`, `norm_h`, `early_exit_kl_to_final`, `early_exit_entropy`)
   with learned stabilizer telemetry (`|alpha|`, `|beta|`, `||step_emb||/||h||`).
5. `figures_index.html`: Self-contained offline gallery combining all generated figures.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl

from llm_looping.config import M1_TEACHER_ID, REF_7B_ID, REF_13B_ID

_PALETTE: dict[str, str] = {
    "m5": "#1d4ed8",  # Cobalt blue (primary looped + distilled)
    "m5_k1": "#3b82f6",  # Bright blue (M5 k=1 comparison in depth chart)
    "m4_3shot": "#d97706",  # Warm amber (looped neutral 3-shot)
    "m4_0shot": "#f59e0b",  # Light amber (looped neutral 0-shot)
    "m3": "#dc2626",  # Crimson (standard 16L fine-tuned)
    "m2_3shot": "#475569",  # Slate (base 3-shot)
    "m2_0shot": "#94a3b8",  # Light slate (base 0-shot)
    "7b": "#0d9488",  # Teal (32L ref)
    "13b": "#7c3aed",  # Violet (40L ref)
    "m1": "#0f172a",  # Charcoal (32B 64L ceiling)
    "grid": "#e8eef5",
    "grid_v": "#f1f5f9",
    "axis": "#334155",
    "text": "#0f172a",
    "muted": "#64748b",
    "surface": "#f8fafc",
    "border": "#e2e8f0",
    "bg": "#ffffff",
}


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _svg_open(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', "
        "Helvetica, Arial, sans-serif; }",
        "  .title { font-size: 18px; font-weight: 700; fill: #0f172a; letter-spacing: -0.015em; }",
        "  .subtitle { font-size: 11.5px; fill: #475569; }",
        "  .panel-title { font-size: 13.5px; font-weight: 700; fill: #0f172a; "
        "letter-spacing: -0.01em; }",
        "  .axis-label { font-size: 11px; font-weight: 600; fill: #334155; }",
        "  .tick { font-size: 10.5px; fill: #475569; font-variant-numeric: tabular-nums; }",
        "  .tick-sub { font-size: 9.5px; fill: #64748b; font-variant-numeric: tabular-nums; }",
        "  .legend { font-size: 10.5px; fill: #1e293b; font-weight: 500; }",
        "  .legend-head { font-size: 10.5px; fill: #0f172a; font-weight: 700; }",
        "  .annot { font-size: 10px; font-weight: 600; font-variant-numeric: tabular-nums; }",
        "  .annot-halo { font-size: 10px; font-weight: 600; font-variant-numeric: tabular-nums; "
        "paint-order: stroke; stroke: #ffffff; stroke-width: 3.5px; stroke-linejoin: round; }",
        "  .micro { font-size: 9px; font-weight: 600; font-variant-numeric: tabular-nums; "
        "paint-order: stroke; stroke: #ffffff; stroke-width: 3px; stroke-linejoin: round; }",
        "  .callout-title { font-size: 9.5px; font-weight: 700; fill: #334155; }",
        "  .callout-item { font-size: 9.5px; font-weight: 600; "
        "font-variant-numeric: tabular-nums; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{_PALETTE["bg"]}" rx="10" />',
    ]


def _nice_ticks(
    vmin: float,
    vmax: float,
    target_n: int = 5,
    *,
    zero_floor: bool = False,
) -> tuple[float, float, list[float], str]:
    """Compute human-readable axis bounds, ticks, and number format (Wilkinson/Heckbert style)."""
    lo = 0.0 if zero_floor else vmin
    hi = vmax
    span = hi - lo
    if span <= 1e-12:
        span = max(abs(hi) * 0.2, 1.0)
        lo = 0.0 if zero_floor else hi - span / 2.0
        hi = lo + span

    raw_step = span / max(target_n - 1, 1)
    exp = math.floor(math.log10(raw_step))
    mag = 10.0**exp
    norm = raw_step / mag
    if norm <= 1.0:
        nice_step = 1.0 * mag
    elif norm <= 2.0:
        nice_step = 2.0 * mag
    elif norm <= 2.5:
        nice_step = 2.5 * mag
    elif norm <= 5.0:
        nice_step = 5.0 * mag
    else:
        nice_step = 10.0 * mag

    y_lo = math.floor(lo / nice_step + 1e-9) * nice_step
    if zero_floor and y_lo < 0.0:
        y_lo = 0.0
    y_hi = math.ceil(hi / nice_step - 1e-9) * nice_step
    if y_hi <= y_lo:
        y_hi = y_lo + nice_step

    ticks: list[float] = []
    cur = y_lo
    while cur <= y_hi + nice_step * 1e-6:
        ticks.append(0.0 if abs(cur) < 1e-12 else cur)
        cur += nice_step

    if nice_step >= 1.0:
        fmt = "{:.0f}"
    elif nice_step >= 0.1:
        fmt = "{:.1f}"
    elif nice_step >= 0.01:
        fmt = "{:.2f}"
    else:
        fmt = "{:.3f}"
    return y_lo, y_hi, ticks, fmt


def _resolve_vertical_labels(
    items: Sequence[tuple[float, str, str, str]],
    *,
    min_gap: float,
    y_min: float,
    y_max: float,
) -> list[tuple[float, float, str, str, str]]:
    """Resolve vertical overlaps among right-margin direct labels with bounded relaxation.

    Each input tuple is `(target_y, label, color, dash)`. Returns
    `(orig_y, placed_y, label, color, dash)` sorted top-to-bottom.
    """
    if not items:
        return []
    ordered = sorted(items, key=lambda t: t[0])
    ys = [max(y_min, min(y_max, t[0])) for t in ordered]
    n = len(ys)
    eff_gap = min(min_gap, (y_max - y_min) / max(n - 1, 1)) if n > 1 else min_gap

    for _ in range(12):
        # Push down overlaps
        for i in range(1, n):
            if ys[i] - ys[i - 1] < eff_gap:
                ys[i] = ys[i - 1] + eff_gap
        # Clamp bottom and push back up
        if ys[-1] > y_max:
            ys[-1] = y_max
            for i in range(n - 2, -1, -1):
                if ys[i + 1] - ys[i] < eff_gap:
                    ys[i] = ys[i + 1] - eff_gap
        # Clamp top
        if ys[0] < y_min:
            ys[0] = y_min
            for i in range(1, n):
                if ys[i] - ys[i - 1] < eff_gap:
                    ys[i] = ys[i - 1] + eff_gap

    return [
        (orig_y, py, label, color, dash)
        for (orig_y, label, color, dash), py in zip(ordered, ys, strict=True)
    ]


def _aggregate_seeds(leaderboard: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Average leaderboard rows across seeds for clean multi-seed plotting.

    Each (model_id, prompt_mode) curve is averaged over only the seeds present at every k on
    that curve, so a seed that exists at some k and not others cannot create a step in the line.
    """
    by_curve: dict[tuple[str, str], dict[int, set[int]]] = {}
    for row in leaderboard:
        ks = by_curve.setdefault((str(row["model_id"]), str(row["prompt_mode"])), {})
        ks.setdefault(int(row["loop_k"]), set()).add(int(row["seed"]))
    common_seeds: dict[tuple[str, str], set[int]] = {
        curve: set.intersection(*k_seeds.values()) for curve, k_seeds in by_curve.items()
    }

    grouped: dict[tuple[str, str, int], list[Mapping[str, Any]]] = {}
    for row in leaderboard:
        curve = (str(row["model_id"]), str(row["prompt_mode"]))
        if int(row["seed"]) not in common_seeds[curve]:
            continue
        key = (*curve, int(row["loop_k"]))
        grouped.setdefault(key, []).append(row)

    out: list[dict[str, Any]] = []
    for (mid, mode, k), rows in sorted(grouped.items()):
        avg_row: dict[str, Any] = {
            "model_id": mid,
            "prompt_mode": mode,
            "loop_k": k,
            "n_seeds": len(rows),
            "effective_layers": int(rows[0]["effective_layers"]),
            "gflops_per_token": float(rows[0]["gflops_per_token"]),
            "tflops_per_problem": sum(float(r["tflops_per_problem"]) for r in rows) / len(rows),
        }
        for metric in ("in_domain_acc", "near_ood_acc", "far_ood_acc", "control_acc"):
            vals = [float(r[metric]) for r in rows if r.get(metric) is not None]
            avg_row[metric] = (sum(vals) / len(vals)) if vals else None
            avg_row[f"{metric}_min"] = min(vals) if vals else None
            avg_row[f"{metric}_max"] = max(vals) if vals else None
        out.append(avg_row)
    return out


def _draw_linear_axes(
    parts: list[str],
    *,
    x0: float,
    y0: float,
    pw: float,
    ph: float,
    x_ticks: Sequence[tuple[float, str]],
    y_min: float,
    y_max: float,
    y_ticks: Sequence[float],
    x_label: str,
    y_label: str,
    panel_title: str = "",
    y_fmt: str = "{:.0f}%",
    x_subticks: Sequence[tuple[float, str]] | None = None,
    y_label_svg: str | None = None,
    y_label_offset: float = 46.0,
) -> None:
    if panel_title:
        parts.append(
            f'<text x="{x0:.1f}" y="{y0 - 12:.1f}" class="panel-title">{_esc(panel_title)}</text>'
        )

    y_span = max(y_max - y_min, 1e-9)
    # Horizontal gridlines & Y ticks
    for yv in y_ticks:
        py = y0 + ph - ((yv - y_min) / y_span) * ph
        if py < y0 - 1.0 or py > y0 + ph + 1.0:
            continue
        is_bottom = abs(py - (y0 + ph)) < 0.8
        if not is_bottom:
            parts.append(
                f'<line x1="{x0:.1f}" y1="{py:.1f}" x2="{x0 + pw:.1f}" y2="{py:.1f}" '
                f'stroke="{_PALETTE["grid"]}" stroke-width="1" />'
            )
        parts.append(
            f'<line x1="{x0 - 4:.1f}" y1="{py:.1f}" x2="{x0:.1f}" y2="{py:.1f}" '
            f'stroke="{_PALETTE["axis"]}" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{x0 - 8:.1f}" y="{py + 3.5:.1f}" text-anchor="end" class="tick">'
            f"{_esc(y_fmt.format(yv))}</text>"
        )

    # Vertical subtle step guides & X ticks
    for px, lbl in x_ticks:
        if abs(px - x0) > 1.0:
            parts.append(
                f'<line x1="{px:.1f}" y1="{y0:.1f}" x2="{px:.1f}" y2="{y0 + ph:.1f}" '
                f'stroke="{_PALETTE["grid_v"]}" stroke-width="1" />'
            )
        parts.append(
            f'<line x1="{px:.1f}" y1="{y0 + ph:.1f}" x2="{px:.1f}" y2="{y0 + ph + 4:.1f}" '
            f'stroke="{_PALETTE["axis"]}" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{px:.1f}" y="{y0 + ph + 17:.1f}" text-anchor="middle" class="tick">'
            f"{_esc(lbl)}</text>"
        )

    if x_subticks:
        for px, sub_lbl in x_subticks:
            parts.append(
                f'<text x="{px:.1f}" y="{y0 + ph + 29:.1f}" text-anchor="middle" '
                f'class="tick-sub">{_esc(sub_lbl)}</text>'
            )

    # Clean publication bottom & left spines (frameless top & right)
    parts.append(
        f'<line x1="{x0:.1f}" y1="{y0 + ph:.1f}" x2="{x0 + pw:.1f}" y2="{y0 + ph:.1f}" '
        f'stroke="{_PALETTE["axis"]}" stroke-width="1.25" />'
    )
    parts.append(
        f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y0 + ph:.1f}" '
        f'stroke="{_PALETTE["axis"]}" stroke-width="1.25" />'
    )

    x_lbl_y = y0 + ph + (46.0 if x_subticks else 35.0)
    parts.append(
        f'<text x="{x0 + pw / 2:.1f}" y="{x_lbl_y:.1f}" text-anchor="middle" '
        f'class="axis-label">{_esc(x_label)}</text>'
    )
    y_lbl_content = y_label_svg if y_label_svg is not None else _esc(y_label)
    parts.append(
        f'<text x="{x0 - y_label_offset:.1f}" y="{y0 + ph / 2:.1f}" text-anchor="middle" '
        f'class="axis-label" transform="rotate(-90 {x0 - y_label_offset:.1f} '
        f'{y0 + ph / 2:.1f})">{y_lbl_content}</text>'
    )


def render_accuracy_vs_k_svg(
    analysis: Mapping[str, Any],
    *,
    m2_id: str = "m2",
    m3_id: str = "m3",
    m4_id: str = "m4",
    m5_id: str = "m5",
) -> str:
    """Render 2x2 Accuracy vs Loop Depth `k` SVG across all 4 held-out evaluation tiers."""
    agg = _aggregate_seeds(analysis.get("leaderboard", []))
    width, height = 1160, 824
    parts = _svg_open(width, height, "Accuracy vs Loop Depth k across 4 Held-Out Tiers")
    parts.append(
        '<text x="36" y="34" class="title">'
        "Test-Time Loop Scaling: Accuracy vs. Loop Depth k (4-Tier Held-Out Ladder)</text>"
    )
    parts.append(
        '<text x="36" y="54" class="subtitle">'
        "Seed-averaged strict accuracy (%) across k = 1–4 for looped models (M5 0-shot, M4 3-shot "
        "&amp; 0-shot) against fixed-depth references.</text>"
    )

    tiers = [
        ("near_ood_acc", "Primary: Pooled Near-OOD (50% BBH + 50% ARC-C)"),
        ("in_domain_acc", "In-Domain (50% BoardgameQA + 50% TabFact)"),
        ("far_ood_acc", "Secondary: Far-OOD Math (GSM8K)"),
        ("control_acc", "Factual Control (Stratified MMLU)"),
    ]
    ks = sorted({int(r["loop_k"]) for r in agg if r["model_id"] in (m4_id, m5_id)}) or [1, 2, 3, 4]
    k_min, k_max = min(ks), max(ks)
    k_span = max(k_max - k_min, 1)

    pw, ph = 380.0, 236.0
    x_pad = 24.0
    origins = [(76.0, 102.0), (644.0, 102.0), (76.0, 444.0), (644.0, 444.0)]

    for (metric, panel_title), (x0, y0) in zip(tiers, origins, strict=True):

        def _x_pos(k_val: int, _x0: float = x0) -> float:
            usable = pw - 2.0 * x_pad
            return _x0 + x_pad + ((k_val - k_min) / k_span) * usable

        def _y_pos(acc_frac: float, _y0: float = y0) -> float:
            pct = max(0.0, min(100.0, acc_frac * 100.0))
            return _y0 + ph - (pct / 100.0) * ph

        x_ticks = [(_x_pos(k), f"k={k}") for k in ks]
        x_subticks = [(_x_pos(k), f"{8 + 8 * k}L") for k in ks]
        _draw_linear_axes(
            parts,
            x0=x0,
            y0=y0,
            pw=pw,
            ph=ph,
            x_ticks=x_ticks,
            x_subticks=x_subticks,
            y_min=0.0,
            y_max=100.0,
            y_ticks=(0.0, 20.0, 40.0, 60.0, 80.0, 100.0),
            x_label="Loop Depth k (effective layers)",
            y_label="Accuracy (%)",
            panel_title=panel_title,
        )

        # Reference horizontal lines + collision-resolved right-gutter direct labels
        ref_specs = [
            (M1_TEACHER_ID, "canonical", 1, _PALETTE["m1"], "M1 32B", "6,4"),
            (REF_13B_ID, "0shot", 1, _PALETTE["13b"], "13B", "5,4"),
            (REF_7B_ID, "0shot", 1, _PALETTE["7b"], "7B", "4,4"),
            (m3_id, "0shot", 1, _PALETTE["m3"], "M3", "6,3"),
            (m2_id, "3shot", 1, _PALETTE["m2_3shot"], "M2 3s", "2,3"),
        ]
        pending_refs: list[tuple[float, str, str, str]] = []
        for mid, mode, lk, color, label, dash in ref_specs:
            match = next(
                (
                    r
                    for r in agg
                    if r["model_id"] == mid and r["prompt_mode"] == mode and r["loop_k"] == lk
                ),
                None,
            )
            if match is None or match.get(metric) is None:
                continue
            val = float(match[metric])
            py = _y_pos(val)
            parts.append(
                f'<line x1="{x0:.1f}" y1="{py:.1f}" x2="{x0 + pw:.1f}" y2="{py:.1f}" '
                f'stroke="{color}" stroke-width="1.35" stroke-dasharray="{dash}" opacity="0.82" />'
            )
            pending_refs.append((py, f"{label} {100.0 * val:.1f}%", color, dash))

        resolved_refs = _resolve_vertical_labels(
            pending_refs, min_gap=13.5, y_min=y0 + 4.0, y_max=y0 + ph - 4.0
        )
        lbl_x = x0 + pw + 14.0
        for orig_y, placed_y, text_lbl, color, _ in resolved_refs:
            if abs(placed_y - orig_y) > 1.2:
                parts.append(
                    f'<polyline points="{x0 + pw + 1:.1f},{orig_y:.1f} '
                    f"{x0 + pw + 6:.1f},{orig_y:.1f} "
                    f'{x0 + pw + 11:.1f},{placed_y:.1f}" '
                    f'fill="none" stroke="{color}" stroke-width="0.9" opacity="0.55" />'
                )
            else:
                parts.append(
                    f'<line x1="{x0 + pw + 1:.1f}" y1="{orig_y:.1f}" '
                    f'x2="{x0 + pw + 10:.1f}" y2="{orig_y:.1f}" '
                    f'stroke="{color}" stroke-width="0.9" opacity="0.55" />'
                )
            parts.append(
                f'<text x="{lbl_x:.1f}" y="{placed_y + 3.5:.1f}" class="annot" '
                f'fill="{color}">{_esc(text_lbl)}</text>'
            )

        # Looped scaling curves: M4 (0-shot), M4 (3-shot), M5 (0-shot)
        curve_specs = [
            (m4_id, "0shot", _PALETTE["m4_0shot"], "3,3", 1.7, 3.4, 0.85),
            (m4_id, "3shot", _PALETTE["m4_3shot"], "6,3", 2.3, 4.4, 1.0),
            (m5_id, "0shot", _PALETTE["m5"], "", 2.7, 4.8, 1.0),
        ]
        for mid, mode, color, dash, stroke_w, radius, opacity in curve_specs:
            pts = sorted(
                (
                    r
                    for r in agg
                    if r["model_id"] == mid
                    and r["prompt_mode"] == mode
                    and r.get(metric) is not None
                ),
                key=lambda r: int(r["loop_k"]),
            )
            if not pts:
                continue
            coords = [(_x_pos(int(r["loop_k"])), _y_pos(float(r[metric]))) for r in pts]
            if len(coords) >= 2:
                poly = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in coords)
                dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
                parts.append(
                    f'<polyline points="{poly}" fill="none" stroke="{color}" '
                    f'stroke-width="{stroke_w:.1f}" stroke-opacity="{opacity:.2f}"{dash_attr} />'
                )
            for row, (cx, cy) in zip(pts, coords, strict=True):
                lo = row.get(f"{metric}_min")
                hi = row.get(f"{metric}_max")
                if row["n_seeds"] >= 2 and lo is not None and hi is not None:
                    ylo, yhi = _y_pos(float(lo)), _y_pos(float(hi))
                    parts.append(
                        f'<line x1="{cx:.1f}" y1="{ylo:.1f}" x2="{cx:.1f}" y2="{yhi:.1f}" '
                        f'stroke="{color}" stroke-width="1.6" />'
                    )
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" '
                    f'fill="{color}" fill-opacity="{opacity:.2f}" '
                    f'stroke="#ffffff" stroke-width="1.3" />'
                )

    # Bottom shared legend in a dedicated card with generous separation below X-axis titles
    leg_x, leg_y, leg_w, leg_h = 36.0, 750.0, width - 72.0, 56.0
    parts.append(
        f'<rect x="{leg_x:.1f}" y="{leg_y:.1f}" width="{leg_w:.1f}" height="{leg_h:.1f}" '
        f'fill="{_PALETTE["surface"]}" stroke="{_PALETTE["border"]}" stroke-width="1" rx="8" />'
    )
    legend_items = [
        (_PALETTE["m5"], "M5 Looped + CoT (0-shot)", "", True),
        (_PALETTE["m4_3shot"], "M4 Looped Neutral (3-shot)", "6,3", True),
        (_PALETTE["m4_0shot"], "M4 Looped Neutral (0-shot)", "3,3", True),
        (_PALETTE["m3"], "M3 Standard FT (16L, 0-shot)", "6,3", False),
        (_PALETTE["m2_3shot"], "M2 Base (3-shot)", "2,3", False),
        (_PALETTE["7b"], "7B-Instruct (32L, 0-shot)", "4,4", False),
        (_PALETTE["13b"], "13B-Instruct (40L, 0-shot)", "5,4", False),
        (_PALETTE["m1"], "M1 32B Ceiling (64L)", "6,4", False),
    ]
    col_w = (leg_w - 36.0) / 4.0
    for idx, (color, label, dash, has_dot) in enumerate(legend_items):
        cx = leg_x + 18.0 + (idx % 4) * col_w
        cy = leg_y + (22.0 if idx < 4 else 43.0)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{cx:.1f}" y1="{cy - 4:.1f}" x2="{cx + 24:.1f}" y2="{cy - 4:.1f}" '
            f'stroke="{color}" stroke-width="2.3"{dash_attr} />'
        )
        if has_dot:
            parts.append(
                f'<circle cx="{cx + 12:.1f}" cy="{cy - 4:.1f}" r="3.4" '
                f'fill="{color}" stroke="#ffffff" stroke-width="1.0" />'
            )
        parts.append(f'<text x="{cx + 31:.1f}" y="{cy:.1f}" class="legend">{_esc(label)}</text>')

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _boxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    pad: float = 5.0,
) -> bool:
    return not (a[2] + pad < b[0] or a[0] - pad > b[2] or a[3] + pad < b[1] or a[1] - pad > b[3])


def _place_callout_label(
    cx: float,
    cy: float,
    text: str,
    *,
    preferred_offsets: Sequence[tuple[float, float, str]],
    occupied: list[tuple[float, float, float, float]],
    bounds: tuple[float, float, float, float],
) -> tuple[float, float, str]:
    """Select the first collision-free `(tx, ty, anchor)` within `bounds` and register its box."""
    est_w = len(text) * 6.8 + 6.0
    est_h = 13.5
    bx0, by0, bx1, by1 = bounds

    def _box(tx: float, ty: float, anchor: str) -> tuple[float, float, float, float]:
        if anchor == "end":
            x1, x2 = tx - est_w, tx
        elif anchor == "middle":
            x1, x2 = tx - est_w / 2.0, tx + est_w / 2.0
        else:
            x1, x2 = tx, tx + est_w
        return (x1, ty - est_h + 2.5, x2, ty + 2.5)

    for dx, dy, anchor in preferred_offsets:
        tx, ty = cx + dx, cy + dy
        box = _box(tx, ty, anchor)
        if box[0] < bx0 + 2.0 or box[2] > bx1 - 2.0 or box[1] < by0 + 2.0 or box[3] > by1 - 2.0:
            continue
        if not any(_boxes_overlap(box, other) for other in occupied):
            occupied.append(box)
            return (tx, ty, anchor)

    dx, dy, anchor = preferred_offsets[0]
    tx = max(bx0 + 4.0, min(bx1 - 4.0, cx + dx))
    ty = max(by0 + 14.0, min(by1 - 4.0, cy + dy))
    occupied.append(_box(tx, ty, anchor))
    return (tx, ty, anchor)


def render_accuracy_vs_flops_svg(
    analysis: Mapping[str, Any],
    *,
    m2_id: str = "m2",
    m3_id: str = "m3",
    m4_id: str = "m4",
    m5_id: str = "m5",
) -> str:
    """Render Pooled Near-OOD Accuracy vs. Log-Scale Inference FLOPs."""
    agg = [
        r
        for r in _aggregate_seeds(analysis.get("leaderboard", []))
        if r.get("near_ood_acc") is not None
    ]
    width, height = 1140, 520
    parts = _svg_open(width, height, "Pooled Near-OOD Accuracy vs Forward FLOPs")
    parts.append(
        '<text x="36" y="34" class="title">'
        "Pooled Near-OOD Accuracy vs. Forward Compute (FLOPs)</text>"
    )
    parts.append(
        '<text x="36" y="54" class="subtitle">'
        "Left: Active linear forward compute (GFLOPs/token). Right: Mean total compute "
        "(TFLOPs/problem, incl. CoT length). Looped runs use matched 7.85M supervised tokens."
        "</text>"
    )

    panels = [
        ("gflops_per_token", "GFLOPs / Token (log scale)", "Near-OOD vs. Per-Token Compute", 76.0),
        (
            "tflops_per_problem",
            "TFLOPs / Problem (log scale)",
            "Near-OOD vs. Per-Problem Compute",
            632.0,
        ),
    ]
    pw, ph, y0 = 468.0, 310.0, 98.0

    for x_key, x_label, p_title, x0 in panels:
        x_vals = [float(r[x_key]) for r in agg if float(r[x_key]) > 0.0]
        if not x_vals:
            x_min_log, x_max_log = 0.0, 2.0
        else:
            x_min_log = math.floor(math.log10(min(x_vals)) * 4.0) / 4.0 - 0.14
            x_max_log = math.ceil(math.log10(max(x_vals)) * 4.0) / 4.0 + 0.14
        span_log = max(x_max_log - x_min_log, 0.5)

        def _x_log(
            val: float, _x0: float = x0, _xmin: float = x_min_log, _span: float = span_log
        ) -> float:
            return _x0 + ((math.log10(max(val, 1e-6)) - _xmin) / _span) * pw

        def _y_acc(acc_frac: float) -> float:
            pct = max(0.0, min(100.0, acc_frac * 100.0))
            return y0 + ph - (pct / 100.0) * ph

        tick_candidates = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
        x_ticks = [
            (_x_log(tv), f"{tv:g}")
            for tv in tick_candidates
            if x_min_log <= math.log10(tv) <= x_max_log
        ]
        if not x_ticks:
            mid = 10.0 ** ((x_min_log + x_max_log) / 2.0)
            x_ticks = [(_x_log(mid), f"{mid:.2g}")]

        _draw_linear_axes(
            parts,
            x0=x0,
            y0=y0,
            pw=pw,
            ph=ph,
            x_ticks=x_ticks,
            y_min=0.0,
            y_max=100.0,
            y_ticks=(0.0, 20.0, 40.0, 60.0, 80.0, 100.0),
            x_label=x_label,
            y_label="Pooled Near-OOD Accuracy (%)",
            panel_title=p_title,
        )

        occupied: list[tuple[float, float, float, float]] = []
        bounds = (x0, y0, x0 + pw, y0 + ph)

        # Pre-register marker hitboxes so labels stay clear of data points
        traj_series: list[tuple[str, str, str, str, str, list[dict[str, Any]]]] = []
        for mid, mode, color, dash, label in (
            (m4_id, "3shot", _PALETTE["m4_3shot"], "5,3", "M4 3s (k=1→4)"),
            (m5_id, "0shot", _PALETTE["m5"], "", "M5 (k=1→4)"),
        ):
            pts = sorted(
                (
                    r
                    for r in agg
                    if r["model_id"] == mid and r["prompt_mode"] == mode and float(r[x_key]) > 0
                ),
                key=lambda r: int(r["loop_k"]),
            )
            traj_series.append((mid, mode, color, dash, label, pts))
            for r in pts:
                mx = _x_log(float(r[x_key]))
                my = _y_acc(float(r["near_ood_acc"]))
                occupied.append((mx - 7.5, my - 7.5, mx + 7.5, my + 7.5))

        point_specs = [
            (m2_id, "3shot", 1, _PALETTE["m2_3shot"], "M2 3s"),
            (m3_id, "0shot", 1, _PALETTE["m3"], "M3"),
            (REF_7B_ID, "0shot", 1, _PALETTE["7b"], "7B (32L)"),
            (REF_13B_ID, "0shot", 1, _PALETTE["13b"], "13B (40L)"),
            (M1_TEACHER_ID, "canonical", 1, _PALETTE["m1"], "M1 32B"),
        ]
        matched_anchors: list[tuple[str, str, float, float, float]] = []
        for mid, mode, lk, color, label in point_specs:
            match = next(
                (
                    r
                    for r in agg
                    if r["model_id"] == mid
                    and r["prompt_mode"] == mode
                    and r["loop_k"] == lk
                    and float(r[x_key]) > 0
                ),
                None,
            )
            if match is None:
                continue
            mx = _x_log(float(match[x_key]))
            my = _y_acc(float(match["near_ood_acc"]))
            acc_pct = float(match["near_ood_acc"]) * 100.0
            matched_anchors.append((label, color, mx, my, acc_pct))
            occupied.append((mx - 7.5, my - 7.5, mx + 7.5, my + 7.5))

        # Draw looped trajectories (k=1..4; double ring highlights primary k=3)
        for mid, _, color, dash, series_lbl, pts in traj_series:
            if len(pts) >= 2:
                poly = " ".join(
                    f"{_x_log(float(r[x_key])):.1f},{_y_acc(float(r['near_ood_acc'])):.1f}"
                    for r in pts
                )
                dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
                parts.append(
                    f'<polyline points="{poly}" fill="none" stroke="{color}" '
                    f'stroke-width="2.4"{dash_attr} />'
                )
            for r in pts:
                cx = _x_log(float(r[x_key]))
                cy = _y_acc(float(r["near_ood_acc"]))
                lk = int(r["loop_k"])
                if lk == 3:
                    parts.append(
                        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.0" fill="none" '
                        f'stroke="{color}" stroke-width="1.3" opacity="0.6" />'
                    )
                rad = 5.0 if lk == 3 else 4.2
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{color}" '
                    f'stroke="#ffffff" stroke-width="1.2" />'
                )

            if pts:
                anchor_pt = pts[-1]
                ax = _x_log(float(anchor_pt[x_key]))
                ay = _y_acc(float(anchor_pt["near_ood_acc"]))
                if mid == m4_id:
                    prefs = [
                        (12.0, -6.0, "start"),
                        (12.0, -16.0, "start"),
                        (12.0, 4.0, "start"),
                        (0.0, -22.0, "middle"),
                        (-10.0, -18.0, "end"),
                    ]
                    ref_x, ref_y = ax, ay
                else:
                    prefs = [
                        (12.0, 6.0, "start"),
                        (12.0, 16.0, "start"),
                        (0.0, 22.0, "middle"),
                        (12.0, -12.0, "start"),
                        (0.0, 36.0, "middle"),
                    ]
                    ref_x, ref_y = ax, ay
                tx, ty, t_anchor = _place_callout_label(
                    ref_x,
                    ref_y,
                    series_lbl,
                    preferred_offsets=prefs,
                    occupied=occupied,
                    bounds=bounds,
                )
                if math.hypot(tx - ref_x, ty - ref_y) > 17.0:
                    parts.append(
                        f'<line x1="{ref_x:.1f}" y1="{ref_y:.1f}" '
                        f'x2="{tx:.1f}" y2="{ty - 3.0:.1f}" '
                        f'stroke="{color}" stroke-width="0.9" opacity="0.45" />'
                    )
                parts.append(
                    f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{t_anchor}" '
                    f'class="annot-halo" fill="{color}">{_esc(series_lbl)}</text>'
                )

        # Draw single-point anchors & non-overlapping labels
        for label, color, cx, cy, acc_pct in matched_anchors:
            parts.append(
                f'<rect x="{cx - 4.5:.1f}" y="{cy - 4.5:.1f}" width="9" height="9" rx="1.5" '
                f'fill="{color}" stroke="#ffffff" stroke-width="1.3" />'
            )
            full_lbl = f"{label} ({acc_pct:.1f}%)" if label != "M3" else f"M3 ({acc_pct:.1f}%)"
            if label == "M2 3s":
                prefs = [
                    (0.0, -16.0, "middle"),
                    (-10.0, -12.0, "end"),
                    (10.0, -12.0, "start"),
                    (-10.0, 4.0, "end"),
                    (0.0, -28.0, "middle"),
                ]
            elif label == "M3":
                prefs = [
                    (0.0, 20.0, "middle"),
                    (10.0, 18.0, "start"),
                    (-10.0, 16.0, "end"),
                    (0.0, 32.0, "middle"),
                    (10.0, 4.0, "start"),
                ]
            elif cx > x0 + pw - 115.0:
                prefs = [
                    (-10.0, 3.5, "end"),
                    (-10.0, -12.0, "end"),
                    (-10.0, 16.0, "end"),
                ]
            else:
                prefs = [
                    (10.0, 3.5, "start"),
                    (10.0, -12.0, "start"),
                    (-10.0, 3.5, "end"),
                    (10.0, 16.0, "start"),
                ]
            tx, ty, t_anchor = _place_callout_label(
                cx,
                cy,
                full_lbl,
                preferred_offsets=prefs,
                occupied=occupied,
                bounds=bounds,
            )
            if math.hypot(tx - cx, ty - cy) > 19.0:
                parts.append(
                    f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{tx:.1f}" y2="{ty - 3.0:.1f}" '
                    f'stroke="{color}" stroke-width="0.9" opacity="0.45" />'
                )
            parts.append(
                f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{t_anchor}" '
                f'class="annot-halo" fill="{color}">{_esc(full_lbl)}</text>'
            )

    # Bottom compact legend bar
    leg_x, leg_y, leg_w, leg_h = 36.0, 466.0, width - 72.0, 36.0
    parts.append(
        f'<rect x="{leg_x:.1f}" y="{leg_y:.1f}" width="{leg_w:.1f}" height="{leg_h:.1f}" '
        f'fill="{_PALETTE["surface"]}" stroke="{_PALETTE["border"]}" stroke-width="1" rx="8" />'
    )
    ly = leg_y + 22.0
    # Looped M5
    parts.append(
        f'<line x1="{leg_x + 18:.1f}" y1="{ly - 4:.1f}" x2="{leg_x + 42:.1f}" y2="{ly - 4:.1f}" '
        f'stroke="{_PALETTE["m5"]}" stroke-width="2.4" />'
    )
    parts.append(
        f'<circle cx="{leg_x + 30:.1f}" cy="{ly - 4:.1f}" r="4.0" fill="{_PALETTE["m5"]}" '
        f'stroke="#ffffff" stroke-width="1.1" />'
    )
    parts.append(
        f'<text x="{leg_x + 49:.1f}" y="{ly:.1f}" class="legend">'
        "M5 Looped + CoT (0-shot, k = 1 → 4)</text>"
    )
    # Looped M4
    x2 = leg_x + 286.0
    parts.append(
        f'<line x1="{x2:.1f}" y1="{ly - 4:.1f}" x2="{x2 + 24:.1f}" y2="{ly - 4:.1f}" '
        f'stroke="{_PALETTE["m4_3shot"]}" stroke-width="2.4" stroke-dasharray="5,3" />'
    )
    parts.append(
        f'<circle cx="{x2 + 12:.1f}" cy="{ly - 4:.1f}" r="4.0" fill="{_PALETTE["m4_3shot"]}" '
        f'stroke="#ffffff" stroke-width="1.1" />'
    )
    parts.append(
        f'<text x="{x2 + 31:.1f}" y="{ly:.1f}" class="legend">'
        "M4 Looped Neutral (3-shot, k = 1 → 4)</text>"
    )
    # Double ring = primary k=3
    x3 = leg_x + 584.0
    parts.append(
        f'<circle cx="{x3 + 8:.1f}" cy="{ly - 4:.1f}" r="6.8" fill="none" '
        f'stroke="{_PALETTE["axis"]}" stroke-width="1.3" opacity="0.6" />'
    )
    parts.append(
        f'<circle cx="{x3 + 8:.1f}" cy="{ly - 4:.1f}" r="4.4" fill="{_PALETTE["axis"]}" '
        f'stroke="#ffffff" stroke-width="1.1" />'
    )
    parts.append(
        f'<text x="{x3 + 21:.1f}" y="{ly:.1f}" class="legend">Primary depth (k = 3)</text>'
    )
    # Square = single-pass anchor
    x4 = leg_x + 786.0
    parts.append(
        f'<rect x="{x4:.1f}" y="{ly - 8.5:.1f}" width="9" height="9" rx="1.5" '
        f'fill="{_PALETTE["axis"]}" stroke="#ffffff" stroke-width="1.1" />'
    )
    parts.append(
        f'<text x="{x4 + 16:.1f}" y="{ly:.1f}" class="legend">Fixed-depth anchor (k = 1)</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_boardgameqa_depth_svg(
    analysis: Mapping[str, Any],
    *,
    m2_id: str = "m2",
    m3_id: str = "m3",
    m4_id: str = "m4",
    m5_id: str = "m5",
) -> str:
    """Render BoardgameQA Accuracy vs. Rule Depth (1, 2, 3) across key experimental arms."""
    depth_rows = analysis.get("boardgameqa_by_depth", [])
    width, height = 860, 444
    parts = _svg_open(width, height, "BoardgameQA Accuracy by Rule Depth (1, 2, 3)")
    parts.append(
        '<text x="36" y="34" class="title">BoardgameQA Test Accuracy by Reasoning Depth</text>'
    )
    parts.append(
        '<text x="36" y="54" class="subtitle">'
        "Seed-averaged strict accuracy across multi-hop rule depths 1, 2, and 3 "
        "(500-item held-out test set).</text>"
    )

    x0, y0, pw, ph = 76.0, 84.0, 504.0, 290.0
    x_pad = 44.0
    depths = (1, 2, 3)

    def _dx(d: int) -> float:
        return x0 + x_pad + ((d - 1) / 2.0) * (pw - 2.0 * x_pad)

    x_ticks = [(_dx(d), f"Depth {d}") for d in depths]
    _draw_linear_axes(
        parts,
        x0=x0,
        y0=y0,
        pw=pw,
        ph=ph,
        x_ticks=x_ticks,
        y_min=0.0,
        y_max=100.0,
        y_ticks=(0.0, 20.0, 40.0, 60.0, 80.0, 100.0),
        x_label="BoardgameQA Rule Depth",
        y_label="Accuracy (%)",
    )

    acc_map: dict[tuple[str, str, int, int], list[float]] = {}
    for r in depth_rows:
        key = (str(r["model_id"]), str(r["prompt_mode"]), int(r["loop_k"]), int(r["rule_depth"]))
        acc_map.setdefault(key, []).append(float(r["acc"]))

    series_specs = [
        (M1_TEACHER_ID, "3shot", 1, _PALETTE["m1"], "M1 32B (3s)", "6,4", 2.1),
        (REF_13B_ID, "0shot", 1, _PALETTE["13b"], "13B-Instruct", "5,4", 2.0),
        (REF_7B_ID, "0shot", 1, _PALETTE["7b"], "7B-Instruct", "4,4", 2.0),
        (m5_id, "0shot", 3, _PALETTE["m5"], "M5 (k=3, 0s)", "", 2.8),
        (m5_id, "0shot", 1, _PALETTE["m5_k1"], "M5 (k=1, 0s)", "3,3", 2.1),
        (m3_id, "0shot", 1, _PALETTE["m3"], "M3 (16L, 0s)", "6,3", 2.2),
        (m4_id, "3shot", 3, _PALETTE["m4_3shot"], "M4 (k=3, 3s)", "5,3", 2.2),
        (m2_id, "3shot", 1, _PALETTE["m2_3shot"], "M2 Base (3s)", "2,3", 2.0),
    ]

    pending_end_labels: list[tuple[float, str, str, str]] = []
    last_x = _dx(3)

    for mid, mode, lk, color, label, dash, stroke_w in series_specs:
        coords: list[tuple[float, float]] = []
        last_acc: float | None = None
        for d in depths:
            vals = acc_map.get((mid, mode, lk, d))
            if vals:
                mean_acc = sum(vals) / len(vals)
                cx = _dx(d)
                cy = y0 + ph - max(0.0, min(100.0, mean_acc * 100.0)) / 100.0 * ph
                coords.append((cx, cy))
                last_acc = mean_acc
        if not coords:
            continue
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        if len(coords) >= 2:
            poly = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in coords)
            parts.append(
                f'<polyline points="{poly}" fill="none" stroke="{color}" '
                f'stroke-width="{stroke_w:.1f}"{dash_attr} />'
            )
        rad = 4.6 if mid == m5_id and lk == 3 else 4.0
        for cx, cy in coords:
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{color}" '
                f'stroke="#ffffff" stroke-width="1.2" />'
            )
        if last_acc is not None:
            pending_end_labels.append(
                (coords[-1][1], f"{label}  {last_acc * 100.0:.1f}%", color, dash)
            )

    # Direct end-of-line labels sorted by Depth-3 accuracy with clean elbow connectors
    resolved_labels = _resolve_vertical_labels(
        pending_end_labels, min_gap=20.0, y_min=y0 + 10.0, y_max=y0 + ph - 4.0
    )
    swatch_x1 = x0 + pw + 18.0
    swatch_x2 = swatch_x1 + 20.0
    lbl_x = swatch_x2 + 8.0
    for orig_y, placed_y, label_txt, color, dash in resolved_labels:
        parts.append(
            f'<polyline points="{last_x + 7:.1f},{orig_y:.1f} '
            f"{x0 + pw + 2:.1f},{orig_y:.1f} "
            f'{swatch_x1 - 4:.1f},{placed_y:.1f}" '
            f'fill="none" stroke="{color}" stroke-width="0.95" opacity="0.45" />'
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{swatch_x1:.1f}" y1="{placed_y:.1f}" '
            f'x2="{swatch_x2:.1f}" y2="{placed_y:.1f}" '
            f'stroke="{color}" stroke-width="2.4"{dash_attr} />'
        )
        parts.append(
            f'<text x="{lbl_x:.1f}" y="{placed_y + 3.5:.1f}" class="annot" '
            f'fill="{color}">{_esc(label_txt)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _pretty_probe_model_name(model_id: str) -> str:
    low = model_id.lower()
    if low == "m2":
        return "M2 (Base)"
    if low == "m4":
        return "M4 (Looped Neutral)"
    if low == "m5":
        return "M5 (Looped CoT)"
    return model_id.upper()


def render_loop_probes_svg(probes_df: pl.DataFrame) -> str:
    """Render 2x2 mechanistic loop-probe trajectory figure from `loop_probes.parquet`."""
    width, height = 1120, 774
    parts = _svg_open(width, height, "Mechanistic Loop-Probe Trajectories")
    parts.append(
        '<text x="36" y="34" class="title">'
        "Mechanistic Activation Probes Across Loop Steps "
        '(h<tspan baseline-shift="super" font-size="72%">(1)</tspan>…'
        'h<tspan baseline-shift="super" font-size="72%">(k)</tspan>)</text>'
    )
    parts.append(
        '<text x="36" y="54" class="subtitle">'
        "Prompt-final hidden states and early-exit logit-lens trajectories across core loop passes."
        "</text>"
    )

    agg = (
        probes_df.group_by(["model_id", "loop_step"])
        .agg(
            pl.col("cos_sim_prev").mean().alias("cos_sim_prev"),
            pl.col("norm_h").mean().alias("norm_h"),
            pl.col("early_exit_kl_to_final").mean().alias("early_exit_kl_to_final"),
            pl.col("early_exit_entropy").mean().alias("early_exit_entropy"),
            pl.col("mean_abs_alpha").mean().alias("mean_abs_alpha"),
            pl.col("max_abs_alpha").mean().alias("max_abs_alpha"),
            pl.col("mean_abs_beta").mean().alias("mean_abs_beta"),
            pl.col("step_emb_norm_ratio").mean().alias("step_emb_norm_ratio"),
        )
        .sort(["model_id", "loop_step"])
    )

    models = sorted(str(m) for m in agg["model_id"].unique().to_list())
    steps = sorted(int(s) for s in agg["loop_step"].unique().to_list()) or [1, 2, 3, 4]
    s_min, s_max = min(steps), max(steps)
    s_span = max(s_max - s_min, 1)

    color_cycle = [_PALETTE["m2_3shot"], _PALETTE["m4_3shot"], _PALETTE["m5"], _PALETTE["7b"]]
    model_colors = {
        mid: (
            _PALETTE["m5"]
            if "m5" in mid.lower()
            else _PALETTE["m4_3shot"]
            if "m4" in mid.lower()
            else _PALETTE["m2_3shot"]
            if "m2" in mid.lower()
            else color_cycle[idx % len(color_cycle)]
        )
        for idx, mid in enumerate(models)
    }

    # Stabilizer telemetry bar (evenly spaced, clean Greek symbols)
    strip_x, strip_y, strip_w, strip_h = 36.0, 66.0, width - 72.0, 32.0
    parts.append(
        f'<rect x="{strip_x:.1f}" y="{strip_y:.1f}" width="{strip_w:.1f}" height="{strip_h:.1f}" '
        f'fill="{_PALETTE["surface"]}" stroke="{_PALETTE["border"]}" stroke-width="1" rx="7" />'
    )
    if models:
        seg_w = (strip_w - 28.0) / len(models)
        for idx, mid in enumerate(models):
            sub = agg.filter(pl.col("model_id") == mid)
            row0 = sub.row(0, named=True)
            sx = strip_x + 14.0 + idx * seg_w
            sy = strip_y + 20.0
            color = model_colors[mid]
            parts.append(f'<circle cx="{sx + 5:.1f}" cy="{sy - 3.5:.1f}" r="4.0" fill="{color}" />')
            short_m = mid.upper() if len(mid) <= 3 else mid
            stat_txt = (
                f"{short_m}: |α| = {float(row0['mean_abs_alpha']):.3f} "
                f"(max {float(row0['max_abs_alpha']):.3f}) · "
                f"|β| = {float(row0['mean_abs_beta']):.3f} · "
                f"‖s‖/‖h‖ = {float(row0['step_emb_norm_ratio']):.3f}"
            )
            parts.append(
                f'<text x="{sx + 14:.1f}" y="{sy:.1f}" class="legend">{_esc(stat_txt)}</text>'
            )

    panels: list[tuple[str, str, str, str]] = [
        (
            "cos_sim_prev",
            "Cosine Similarity",
            "Hidden-State Convergence",
            'cos(h<tspan baseline-shift="super" font-size="78%">(i)</tspan>, '
            'h<tspan baseline-shift="super" font-size="78%">(i−1)</tspan>)',
        ),
        (
            "norm_h",
            "Mean Norm",
            "Representation Norm Stability",
            'Mean ‖h<tspan baseline-shift="super" font-size="78%">(i)</tspan>‖'
            '<tspan baseline-shift="sub" font-size="78%">2</tspan>',
        ),
        (
            "early_exit_kl_to_final",
            "KL Divergence (nats)",
            "Early-Exit Logit-Lens KL",
            'D<tspan baseline-shift="sub" font-size="78%">KL</tspan>'
            '(p<tspan baseline-shift="sub" font-size="78%">final</tspan> ‖ '
            'p<tspan baseline-shift="sub" font-size="78%">i</tspan>) (nats)',
        ),
        (
            "early_exit_entropy",
            "Next-Token Entropy (nats)",
            "Early-Exit Predictive Entropy",
            'Entropy H(p<tspan baseline-shift="sub" font-size="78%">i</tspan>) (nats)',
        ),
    ]
    pw, ph = 446.0, 232.0
    x_pad = 30.0
    origins = [(86.0, 134.0), (632.0, 134.0), (86.0, 444.0), (632.0, 444.0)]

    for (col, y_lbl, p_title, y_lbl_svg), (x0, y0) in zip(panels, origins, strict=True):
        vals = [float(v) for v in agg[col].to_list()]
        vmin, vmax = (min(vals), max(vals)) if vals else (0.0, 1.0)
        if col == "cos_sim_prev":
            y_lo, y_hi = (0.0 if vmin >= 0.0 else max(-1.0, math.floor(vmin * 4.0) / 4.0)), 1.04
            y_ticks = [0.0, 0.25, 0.50, 0.75, 1.00]
            if y_lo < 0.0:
                y_ticks = [y_lo, *y_ticks]
            y_fmt = "{:.2f}"
        elif col == "early_exit_kl_to_final":
            pad = max((vmax - vmin) * 0.14, 0.002)
            y_lo, y_hi, y_ticks, y_fmt = _nice_ticks(0.0, vmax + pad, target_n=5, zero_floor=True)
        elif col == "early_exit_entropy":
            pad = max((vmax - vmin) * 0.12, 0.2)
            y_lo, y_hi, y_ticks, y_fmt = _nice_ticks(0.0, vmax + pad, target_n=6, zero_floor=True)
        else:
            pad = max((vmax - vmin) * 0.16, 0.2)
            y_lo, y_hi, y_ticks, y_fmt = _nice_ticks(vmin - pad, vmax + pad, target_n=5)

        def _sx(step_val: int, _x0: float = x0) -> float:
            usable = pw - 2.0 * x_pad
            return _x0 + x_pad + ((step_val - s_min) / s_span) * usable

        x_ticks = [(_sx(s), f"Step {s}") for s in steps]
        _draw_linear_axes(
            parts,
            x0=x0,
            y0=y0,
            pw=pw,
            ph=ph,
            x_ticks=x_ticks,
            y_min=y_lo,
            y_max=y_hi,
            y_ticks=y_ticks,
            x_label="Core Loop Step i",
            y_label=y_lbl,
            y_label_svg=y_lbl_svg,
            panel_title=p_title,
            y_fmt=y_fmt,
            y_label_offset=50.0,
        )

        y_span = max(y_hi - y_lo, 1e-9)
        for mid in models:
            sub = agg.filter(pl.col("model_id") == mid).sort("loop_step")
            color = model_colors[mid]
            coords = [
                (
                    _sx(int(r["loop_step"])),
                    y0 + ph - ((float(r[col]) - y_lo) / y_span) * ph,
                )
                for r in sub.iter_rows(named=True)
            ]
            if len(coords) >= 2:
                poly = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in coords)
                sw = 2.6 if "m5" in mid.lower() else 2.2
                parts.append(
                    f'<polyline points="{poly}" fill="none" stroke="{color}" '
                    f'stroke-width="{sw:.1f}" />'
                )
            for cx, cy in coords:
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.3" fill="{color}" '
                    f'stroke="#ffffff" stroke-width="1.3" />'
                )

        # Informative convergence callout box inside lower-right open space of Panel 1
        if col == "cos_sim_prev" and len(steps) >= 2:
            late = agg.filter(pl.col("loop_step") >= 2)
            if late.height > 0:
                box_w = 196.0
                box_h = 22.0 + 15.0 * len(models)
                bx = x0 + pw - box_w - 14.0
                by = y0 + ph - box_h - 14.0
                parts.append(
                    f'<rect x="{bx:.1f}" y="{by:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" '
                    f'fill="{_PALETTE["surface"]}" stroke="{_PALETTE["border"]}" '
                    f'stroke-width="1" rx="6" />'
                )
                parts.append(
                    f'<text x="{bx + 10:.1f}" y="{by + 15:.1f}" class="callout-title">'
                    "Mean cosine (Steps 2–4)</text>"
                )
                for m_idx, mid in enumerate(models):
                    m_sub = late.filter(pl.col("model_id") == mid)
                    if m_sub.height == 0:
                        continue
                    mean_raw = m_sub["cos_sim_prev"].mean()
                    if not isinstance(mean_raw, (int, float)):
                        continue
                    mean_c = float(mean_raw)
                    cy_row = by + 31.0 + m_idx * 15.0
                    c_col = model_colors[mid]
                    parts.append(
                        f'<text x="{bx + 10:.1f}" y="{cy_row:.1f}" class="callout-item" '
                        f'fill="{c_col}">{_esc(_pretty_probe_model_name(mid))}</text>'
                    )
                    parts.append(
                        f'<text x="{bx + box_w - 10:.1f}" y="{cy_row:.1f}" text-anchor="end" '
                        f'class="callout-item" fill="{c_col}">{mean_c:.5f}</text>'
                    )

    # Bottom shared legend with generous vertical breathing room
    leg_x, leg_y, leg_w, leg_h = 36.0, 726.0, width - 72.0, 34.0
    parts.append(
        f'<rect x="{leg_x:.1f}" y="{leg_y:.1f}" width="{leg_w:.1f}" height="{leg_h:.1f}" '
        f'fill="{_PALETTE["surface"]}" stroke="{_PALETTE["border"]}" stroke-width="1" rx="8" />'
    )
    step_leg = 220.0
    start_leg_x = width / 2.0 - (len(models) * step_leg) / 2.0 + 24.0
    for idx, mid in enumerate(models):
        cx = start_leg_x + idx * step_leg
        cy = leg_y + 21.0
        color = model_colors[mid]
        parts.append(
            f'<line x1="{cx:.1f}" y1="{cy - 4:.1f}" x2="{cx + 24:.1f}" y2="{cy - 4:.1f}" '
            f'stroke="{color}" stroke-width="2.6" />'
        )
        parts.append(
            f'<circle cx="{cx + 12:.1f}" cy="{cy - 4:.1f}" r="3.6" fill="{color}" '
            f'stroke="#ffffff" stroke-width="1.1" />'
        )
        parts.append(
            f'<text x="{cx + 31:.1f}" y="{cy:.1f}" class="legend">'
            f"{_esc(_pretty_probe_model_name(mid))}</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_figures_gallery_html(
    analysis: Mapping[str, Any],
    svg_files: Mapping[str, str],
) -> str:
    """Generate a self-contained offline HTML dashboard embedding all SVG figures."""
    near = analysis.get("primary_near_ood", {})
    verdict = near.get("iut_synergy_verdict", {}) if isinstance(near, Mapping) else {}
    badge = (
        f"IUT Final Passed: {verdict.get('final_iut_passed')} | "
        f"Gate 1: {verdict.get('gate1_passed')} | Gate 2: {verdict.get('gate2_passed')}"
        if verdict
        else "Stage 6 Visual Summary"
    )
    sections = []
    for title, svg_text in svg_files.items():
        sections.append(
            f'<section class="card"><h2>{_esc(title)}</h2>'
            f'<div class="svg-wrap">{svg_text}</div></section>'
        )
    return "\n".join(
        [
            "<!DOCTYPE html>",
            '<html lang="en"><head><meta charset="utf-8" />',
            "<title>LLM-Looping Stage 6 Results</title>",
            "<style>",
            "  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; "
            "background: #f1f5f9; color: #0f172a; margin: 24px auto; max-width: 1220px; "
            "padding: 0 16px; }",
            "  header { background: #0f172a; color: #f8fafc; padding: 20px 24px; "
            "border-radius: 10px; margin-bottom: 20px; }",
            "  header h1 { margin: 0 0 6px 0; font-size: 22px; }",
            "  .badge { display: inline-block; background: #1e293b; padding: 4px 10px; "
            "border-radius: 6px; font-size: 13px; }",
            "  .card { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; "
            "padding: 18px; margin-bottom: 20px; }",
            "  .card h2 { margin: 0 0 12px 0; font-size: 16px; color: #1e293b; }",
            "  .svg-wrap { overflow-x: auto; }",
            "  .svg-wrap svg { max-width: 100%; height: auto; display: block; }",
            "</style></head><body>",
            f"<header><h1>LLM-Looping — Stage 6 Figures &amp; Synergy Dashboard</h1>"
            f'<span class="badge">{_esc(badge)}</span></header>',
            *sections,
            "</body></html>",
        ]
    )


def generate_all_plots(
    *,
    analysis_json: Path,
    output_dir: Path,
    loop_probes_parquet: Path | None = None,
    m2_id: str = "m2",
    m3_id: str = "m3",
    m4_id: str = "m4",
    m5_id: str = "m5",
) -> dict[str, str]:
    """Generate all Stage 6 vector SVG plots and self-contained HTML gallery."""
    analysis: dict[str, Any] = json.loads(analysis_json.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}
    svgs_for_html: dict[str, str] = {}

    acc_k_svg = render_accuracy_vs_k_svg(
        analysis, m2_id=m2_id, m3_id=m3_id, m4_id=m4_id, m5_id=m5_id
    )
    acc_k_path = output_dir / "accuracy_vs_k.svg"
    acc_k_path.write_text(acc_k_svg, encoding="utf-8")
    generated["accuracy_vs_k"] = str(acc_k_path)
    svgs_for_html["Accuracy vs. Loop Depth k (4-Tier Ladder)"] = acc_k_svg

    flops_svg = render_accuracy_vs_flops_svg(
        analysis, m2_id=m2_id, m3_id=m3_id, m4_id=m4_id, m5_id=m5_id
    )
    flops_path = output_dir / "accuracy_vs_flops.svg"
    flops_path.write_text(flops_svg, encoding="utf-8")
    generated["accuracy_vs_flops"] = str(flops_path)
    svgs_for_html["Main Figure: Pooled Near-OOD Accuracy vs. Forward FLOPs"] = flops_svg

    if analysis.get("boardgameqa_by_depth"):
        bgqa_svg = render_boardgameqa_depth_svg(
            analysis, m2_id=m2_id, m3_id=m3_id, m4_id=m4_id, m5_id=m5_id
        )
        bgqa_path = output_dir / "boardgameqa_by_depth.svg"
        bgqa_path.write_text(bgqa_svg, encoding="utf-8")
        generated["boardgameqa_by_depth"] = str(bgqa_path)
        svgs_for_html["BoardgameQA Multi-Hop Accuracy by Rule Depth"] = bgqa_svg

    if loop_probes_parquet is not None and loop_probes_parquet.exists():
        probes_df = pl.read_parquet(loop_probes_parquet)
        if probes_df.height > 0:
            probes_svg = render_loop_probes_svg(probes_df)
            probes_path = output_dir / "loop_probes_trajectories.svg"
            probes_path.write_text(probes_svg, encoding="utf-8")
            generated["loop_probes_trajectories"] = str(probes_path)
            svgs_for_html["Mechanistic Activation Probes Across Loop Steps"] = probes_svg

    gallery_path = output_dir / "figures_index.html"
    gallery_path.write_text(render_figures_gallery_html(analysis, svgs_for_html), encoding="utf-8")
    generated["figures_index_html"] = str(gallery_path)
    return generated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Stage 6 SVG figures (Accuracy vs k, FLOPs, depth, loop probes)."
    )
    parser.add_argument(
        "--analysis-json",
        type=Path,
        required=True,
        help="Path to stage6_analysis_summary.json produced by scripts/analyze_evals.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write SVG figures and figures_index.html",
    )
    parser.add_argument(
        "--loop-probes",
        type=Path,
        default=None,
        help="Optional loop_probes.parquet for mechanistic probe trajectories figure",
    )
    parser.add_argument("--m2-id", default="m2", help="Model ID for M2 base student")
    parser.add_argument("--m3-id", default="m3", help="Model ID for M3 standard FT")
    parser.add_argument("--m4-id", default="m4", help="Model ID for M4 looped neutral")
    parser.add_argument("--m5-id", default="m5", help="Model ID for M5 looped CoT")
    args = parser.parse_args(argv)

    generated = generate_all_plots(
        analysis_json=args.analysis_json,
        output_dir=args.output_dir,
        loop_probes_parquet=args.loop_probes,
        m2_id=args.m2_id,
        m3_id=args.m3_id,
        m4_id=args.m4_id,
        m5_id=args.m5_id,
    )
    print(json.dumps(generated, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
