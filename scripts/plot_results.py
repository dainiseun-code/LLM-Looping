#!/usr/bin/env python3
"""Publication-grade zero-dependency SVG figure generator for Stage 6 LLM-Looping results.

Generates:
1. `accuracy_vs_k.svg`: 4-tier held-out ladder (Near-OOD primary, In-Domain, Far-OOD GSM8K,
   Factual Control MMLU) across loop depths `k = 1..4` vs M2/M3/7B/13B/M1 reference lines.
2. `accuracy_vs_flops.svg`: Main figure (`Plan Review.md` §8.1) plotting Pooled Near-OOD
   accuracy vs log-scale forward compute (`GFLOPs/token` and `TFLOPs/problem`).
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
    "m4_3shot": "#d97706",  # Warm amber (looped neutral 3-shot)
    "m4_0shot": "#f59e0b",  # Light amber (looped neutral 0-shot)
    "m3": "#dc2626",  # Crimson (standard 16L fine-tuned)
    "m2_3shot": "#475569",  # Slate (base 3-shot)
    "m2_0shot": "#94a3b8",  # Light slate (base 0-shot)
    "7b": "#0d9488",  # Teal (32L ref)
    "13b": "#7c3aed",  # Violet (40L ref)
    "m1": "#0f172a",  # Charcoal (32B 64L ceiling)
    "grid": "#e2e8f0",
    "axis": "#334155",
    "text": "#0f172a",
    "muted": "#64748b",
    "bg": "#ffffff",
}


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _svg_open(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .title { font-size: 16px; font-weight: 700; fill: #0f172a; }",
        "  .subtitle { font-size: 11px; fill: #475569; }",
        "  .panel-title { font-size: 13px; font-weight: 700; fill: #0f172a; }",
        "  .axis-label { font-size: 11px; font-weight: 600; fill: #334155; }",
        "  .tick { font-size: 10px; fill: #475569; }",
        "  .legend { font-size: 10.5px; fill: #1e293b; }",
        "  .annot { font-size: 9.5px; font-weight: 600; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{_PALETTE["bg"]}" rx="8" />',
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
    panel_title: str,
    y_fmt: str = "{:.0f}%",
) -> None:
    parts.append(
        f'<text x="{x0:.1f}" y="{y0 - 12:.1f}" class="panel-title">{_esc(panel_title)}</text>'
    )
    parts.append(
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
        f'fill="#f8fafc" stroke="{_PALETTE["grid"]}" stroke-width="1" />'
    )
    y_span = max(y_max - y_min, 1e-9)
    for yv in y_ticks:
        py = y0 + ph - ((yv - y_min) / y_span) * ph
        parts.append(
            f'<line x1="{x0:.1f}" y1="{py:.1f}" x2="{x0 + pw:.1f}" y2="{py:.1f}" '
            f'stroke="{_PALETTE["grid"]}" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{x0 - 7:.1f}" y="{py + 3.5:.1f}" text-anchor="end" class="tick">'
            f"{_esc(y_fmt.format(yv))}</text>"
        )
    for px, lbl in x_ticks:
        parts.append(
            f'<line x1="{px:.1f}" y1="{y0:.1f}" x2="{px:.1f}" y2="{y0 + ph:.1f}" '
            f'stroke="{_PALETTE["grid"]}" stroke-width="1" stroke-dasharray="2,3" />'
        )
        parts.append(
            f'<text x="{px:.1f}" y="{y0 + ph + 16:.1f}" text-anchor="middle" class="tick">'
            f"{_esc(lbl)}</text>"
        )
    # Axes borders
    parts.append(
        f'<line x1="{x0:.1f}" y1="{y0 + ph:.1f}" x2="{x0 + pw:.1f}" y2="{y0 + ph:.1f}" '
        f'stroke="{_PALETTE["axis"]}" stroke-width="1.3" />'
    )
    parts.append(
        f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y0 + ph:.1f}" '
        f'stroke="{_PALETTE["axis"]}" stroke-width="1.3" />'
    )
    parts.append(
        f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 34:.1f}" text-anchor="middle" '
        f'class="axis-label">{_esc(x_label)}</text>'
    )
    parts.append(
        f'<text x="{x0 - 40:.1f}" y="{y0 + ph / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 {x0 - 40:.1f} {y0 + ph / 2:.1f})">{_esc(y_label)}</text>'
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
    width, height = 1040, 740
    parts = _svg_open(width, height, "Accuracy vs Loop Depth k across 4 Held-Out Tiers")
    parts.append(
        '<text x="36" y="30" class="title">'
        "Test-Time Loop Scaling: Accuracy vs. Loop Depth k (4-Tier Held-Out Ladder)</text>"
    )
    parts.append(
        '<text x="36" y="48" class="subtitle">'
        "Seed-averaged accuracy (%) for M5 (0-shot) &amp; M4 (3-shot / 0-shot) across k = 1..4 "
        "vs. M2, M3 (16L), 7B (32L), 13B (40L), and M1 32B (64L ceiling).</text>"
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

    pw, ph = 420.0, 245.0
    origins = [(72.0, 96.0), (576.0, 96.0), (72.0, 412.0), (576.0, 412.0)]

    for (metric, panel_title), (x0, y0) in zip(tiers, origins, strict=True):
        x_ticks = [(x0 + ((k - k_min) / k_span) * pw, f"k={k}") for k in ks]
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
            x_label="Loop Depth k (effective layers = 4 + 8k + 4)",
            y_label="Accuracy (%)",
            panel_title=panel_title,
        )

        def _y_pos(acc_frac: float, _y0: float = y0) -> float:
            pct = max(0.0, min(100.0, acc_frac * 100.0))
            return _y0 + ph - (pct / 100.0) * ph

        def _x_pos(k_val: int, _x0: float = x0) -> float:
            return _x0 + ((k_val - k_min) / k_span) * pw

        # Reference horizontal lines (M1, 13B, 7B, M3, M2 3shot)
        ref_specs = [
            (M1_TEACHER_ID, "canonical", 1, _PALETTE["m1"], "M1 32B", "6,4"),
            (REF_13B_ID, "0shot", 1, _PALETTE["13b"], "13B", "5,4"),
            (REF_7B_ID, "0shot", 1, _PALETTE["7b"], "7B", "4,4"),
            (m3_id, "0shot", 1, _PALETTE["m3"], "M3 (16L)", "6,3"),
            (m2_id, "3shot", 1, _PALETTE["m2_3shot"], "M2 3s", "2,3"),
        ]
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
                f'stroke="{color}" stroke-width="1.35" stroke-dasharray="{dash}" opacity="0.85" />'
            )
            parts.append(
                f'<text x="{x0 + pw - 3:.1f}" y="{py - 3:.1f}" text-anchor="end" '
                f'class="annot" fill="{color}">{_esc(label)} {100.0 * val:.1f}%</text>'
            )

        # Looped scaling curves: M4 (3-shot), M4 (0-shot), M5 (0-shot)
        curve_specs = [
            (m4_id, "0shot", _PALETTE["m4_0shot"], "4,3", 2.0, 4.0),
            (m4_id, "3shot", _PALETTE["m4_3shot"], "6,3", 2.3, 4.5),
            (m5_id, "0shot", _PALETTE["m5"], "", 2.8, 5.0),
        ]
        for mid, mode, color, dash, stroke_w, radius in curve_specs:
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
                    f'stroke-width="{stroke_w:.1f}"{dash_attr} />'
                )
            for row, (cx, cy) in zip(pts, coords, strict=True):
                # Seed min-max whisker when >= 2 seeds exist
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
                    f'fill="{color}" stroke="#ffffff" stroke-width="1.2" />'
                )

    # Bottom shared legend
    legend_items = [
        (_PALETTE["m5"], "M5 Looped+CoT (0-shot)", ""),
        (_PALETTE["m4_3shot"], "M4 Looped Neutral (3-shot)", "6,3"),
        (_PALETTE["m4_0shot"], "M4 Looped Neutral (0-shot)", "4,3"),
        (_PALETTE["m3"], "M3 Standard FT (16L)", "6,3"),
        (_PALETTE["m2_3shot"], "M2 Base (3-shot)", "2,3"),
        (_PALETTE["7b"], "7B-Instruct (32L)", "4,4"),
        (_PALETTE["13b"], "13B-Instruct (40L)", "5,4"),
        (_PALETTE["m1"], "M1 32B Ceiling (64L)", "6,4"),
    ]
    lx, ly = 44.0, 716.0
    for idx, (color, label, dash) in enumerate(legend_items):
        cx = lx + (idx % 4) * 248.0
        cy = ly - (18.0 if idx < 4 else 0.0)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{cx:.1f}" y1="{cy - 4:.1f}" x2="{cx + 22:.1f}" y2="{cy - 4:.1f}" '
            f'stroke="{color}" stroke-width="2.4"{dash_attr} />'
        )
        parts.append(f'<text x="{cx + 28:.1f}" y="{cy:.1f}" class="legend">{_esc(label)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_accuracy_vs_flops_svg(
    analysis: Mapping[str, Any],
    *,
    m2_id: str = "m2",
    m3_id: str = "m3",
    m4_id: str = "m4",
    m5_id: str = "m5",
) -> str:
    """Render Main Figure: Pooled Near-OOD Accuracy vs. Log-Scale Inference FLOPs."""
    agg = [
        r
        for r in _aggregate_seeds(analysis.get("leaderboard", []))
        if r.get("near_ood_acc") is not None
    ]
    width, height = 1040, 460
    parts = _svg_open(width, height, "Pooled Near-OOD Accuracy vs Forward FLOPs")
    parts.append(
        '<text x="36" y="30" class="title">'
        "Main Figure: Pooled Near-OOD Accuracy vs. Forward Compute (FLOPs)</text>"
    )
    parts.append(
        '<text x="36" y="48" class="subtitle">'
        "Left: Active linear forward GFLOPs/token (2*N_active). Right: Mean TFLOPs/problem "
        "(incl. CoT length). Note: M4/M5 use matched tokens N (~1.5-2x M3 train FLOPs).</text>"
    )

    panels = [
        ("gflops_per_token", "GFLOPs / Token (log scale)", "Near-OOD vs. Per-Token Compute", 72.0),
        (
            "tflops_per_problem",
            "TFLOPs / Problem (log scale)",
            "Near-OOD vs. Per-Problem Compute",
            576.0,
        ),
    ]
    pw, ph, y0 = 420.0, 300.0, 92.0

    for x_key, x_label, p_title, x0 in panels:
        x_vals = [float(r[x_key]) for r in agg if float(r[x_key]) > 0.0]
        if not x_vals:
            x_min_log, x_max_log = 0.0, 2.0
        else:
            x_min_log = math.floor(math.log10(min(x_vals)) * 4.0) / 4.0 - 0.1
            x_max_log = math.ceil(math.log10(max(x_vals)) * 4.0) / 4.0 + 0.1
        span_log = max(x_max_log - x_min_log, 0.5)

        def _x_log(
            val: float, _x0: float = x0, _xmin: float = x_min_log, _span: float = span_log
        ) -> float:
            return _x0 + ((math.log10(max(val, 1e-6)) - _xmin) / _span) * pw

        def _y_acc(acc_frac: float) -> float:
            pct = max(0.0, min(100.0, acc_frac * 100.0))
            return y0 + ph - (pct / 100.0) * ph

        # Generate clean log10 ticks (1, 2, 5, 10, 20, 50, 100...)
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

        # Draw M5 (0shot) and M4 (3shot) trajectories
        for mid, mode, color, dash, prefix in (
            (m4_id, "3shot", _PALETTE["m4_3shot"], "5,3", "M4"),
            (m5_id, "0shot", _PALETTE["m5"], "", "M5"),
        ):
            pts = sorted(
                (
                    r
                    for r in agg
                    if r["model_id"] == mid and r["prompt_mode"] == mode and float(r[x_key]) > 0
                ),
                key=lambda r: int(r["loop_k"]),
            )
            if len(pts) >= 2:
                poly = " ".join(
                    f"{_x_log(float(r[x_key])):.1f},{_y_acc(float(r['near_ood_acc'])):.1f}"
                    for r in pts
                )
                dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
                parts.append(
                    f'<polyline points="{poly}" fill="none" stroke="{color}" '
                    f'stroke-width="2.5"{dash_attr} />'
                )
            for r in pts:
                cx = _x_log(float(r[x_key]))
                cy = _y_acc(float(r["near_ood_acc"]))
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.8" fill="{color}" '
                    f'stroke="#ffffff" stroke-width="1.2" />'
                )
                parts.append(
                    f'<text x="{cx + 6:.1f}" y="{cy - 5:.1f}" class="annot" fill="{color}">'
                    f"{prefix}(k={r['loop_k']})</text>"
                )

        # Draw single-point anchors (M2, M3, 7B, 13B, M1)
        point_specs = [
            (m2_id, "3shot", 1, _PALETTE["m2_3shot"], "M2 3s"),
            (m3_id, "0shot", 1, _PALETTE["m3"], "M3"),
            (REF_7B_ID, "0shot", 1, _PALETTE["7b"], "7B (32L)"),
            (REF_13B_ID, "0shot", 1, _PALETTE["13b"], "13B (40L)"),
            (M1_TEACHER_ID, "canonical", 1, _PALETTE["m1"], "M1 32B"),
        ]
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
            cx = _x_log(float(match[x_key]))
            cy = _y_acc(float(match["near_ood_acc"]))
            parts.append(
                f'<rect x="{cx - 4.5:.1f}" y="{cy - 4.5:.1f}" width="9" height="9" '
                f'fill="{color}" stroke="#ffffff" stroke-width="1.2" />'
            )
            anchor = "end" if cx > x0 + pw - 75 else "start"
            dx = -7.0 if anchor == "end" else 7.0
            parts.append(
                f'<text x="{cx + dx:.1f}" y="{cy + 3.5:.1f}" text-anchor="{anchor}" '
                f'class="annot" fill="{color}">{_esc(label)}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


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
    width, height = 760, 420
    parts = _svg_open(width, height, "BoardgameQA Accuracy by Rule Depth (1, 2, 3)")
    parts.append(
        '<text x="36" y="30" class="title">'
        "In-Domain Multi-Hop Scaling: BoardgameQA Accuracy by Rule Depth</text>"
    )
    parts.append(
        '<text x="36" y="48" class="subtitle">'
        "Seed-averaged accuracy across rule depths 1, 2, and 3 (500-item test set).</text>"
    )

    x0, y0, pw, ph = 72.0, 86.0, 500.0, 260.0
    depths = (1, 2, 3)
    x_ticks = [(x0 + ((d - 1) / 2.0) * pw, f"Depth {d}") for d in depths]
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
        panel_title="BoardgameQA Test Accuracy by Reasoning Depth",
    )

    # Average across seeds per (model_id, prompt_mode, loop_k, rule_depth)
    acc_map: dict[tuple[str, str, int, int], list[float]] = {}
    for r in depth_rows:
        key = (str(r["model_id"]), str(r["prompt_mode"]), int(r["loop_k"]), int(r["rule_depth"]))
        acc_map.setdefault(key, []).append(float(r["acc"]))

    series_specs = [
        (M1_TEACHER_ID, "3shot", 1, _PALETTE["m1"], "M1 32B (3s)", "6,4"),
        (REF_13B_ID, "0shot", 1, _PALETTE["13b"], "13B-Instruct", "5,4"),
        (REF_7B_ID, "0shot", 1, _PALETTE["7b"], "7B-Instruct", "4,4"),
        (m5_id, "0shot", 3, _PALETTE["m5"], "M5 (k=3, 0s)", ""),
        (m5_id, "0shot", 1, "#60a5fa", "M5 (k=1, 0s)", "3,3"),
        (m3_id, "0shot", 1, _PALETTE["m3"], "M3 (16L, 0s)", "6,3"),
        (m4_id, "3shot", 3, _PALETTE["m4_3shot"], "M4 (k=3, 3s)", "5,3"),
        (m2_id, "3shot", 1, _PALETTE["m2_3shot"], "M2 Base (3s)", "2,3"),
    ]
    ly = 104.0
    for mid, mode, lk, color, label, dash in series_specs:
        coords: list[tuple[float, float]] = []
        for d in depths:
            vals = acc_map.get((mid, mode, lk, d))
            if vals:
                mean_acc = sum(vals) / len(vals)
                cx = x0 + ((d - 1) / 2.0) * pw
                cy = y0 + ph - max(0.0, min(100.0, mean_acc * 100.0)) / 100.0 * ph
                coords.append((cx, cy))
        if not coords:
            continue
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        if len(coords) >= 2:
            poly = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in coords)
            parts.append(
                f'<polyline points="{poly}" fill="none" stroke="{color}" '
                f'stroke-width="2.2"{dash_attr} />'
            )
        for cx, cy in coords:
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.0" fill="{color}" '
                f'stroke="#ffffff" stroke-width="1.0" />'
            )
        # Right-side legend entry
        parts.append(
            f'<line x1="594" y1="{ly - 4:.1f}" x2="618" y2="{ly - 4:.1f}" '
            f'stroke="{color}" stroke-width="2.3"{dash_attr} />'
        )
        parts.append(f'<text x="624" y="{ly:.1f}" class="legend">{_esc(label)}</text>')
        ly += 24.0

    parts.append("</svg>")
    return "\n".join(parts)


def render_loop_probes_svg(probes_df: pl.DataFrame) -> str:
    """Render 2x2 mechanistic loop-probe trajectory figure from `loop_probes.parquet`."""
    width, height = 1040, 720
    parts = _svg_open(width, height, "Mechanistic Loop-Probe Trajectories")
    parts.append(
        '<text x="36" y="30" class="title">'
        "Mechanistic Activation Probes Across Loop Steps (h^(1) .. h^(k))</text>"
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

    # Subtitle summarizing learned stabilizers per model
    stab_bits: list[str] = []
    for mid in models:
        sub = agg.filter(pl.col("model_id") == mid)
        row0 = sub.row(0, named=True)
        stab_bits.append(
            f"{mid}: |a|={float(row0['mean_abs_alpha']):.3f} "
            f"(max {float(row0['max_abs_alpha']):.3f}), "
            f"|b|={float(row0['mean_abs_beta']):.3f}, "
            f"|step|/|h|={float(row0['step_emb_norm_ratio']):.3f}"
        )
    parts.append(f'<text x="36" y="48" class="subtitle">{_esc(" | ".join(stab_bits))}</text>')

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

    panels = [
        ("cos_sim_prev", "Cosine Sim cos(h^(i), h^(i-1))", "Hidden-State Convergence", "{:.2f}"),
        ("norm_h", "Mean ||h^(i)||_2", "Representation Norm Stability", "{:.1f}"),
        (
            "early_exit_kl_to_final",
            "KL(p_final || p_i) (nats)",
            "Early-Exit Logit-Lens KL",
            "{:.2f}",
        ),
        (
            "early_exit_entropy",
            "Next-Token Entropy H(p_i)",
            "Early-Exit Predictive Entropy",
            "{:.2f}",
        ),
    ]
    pw, ph = 420.0, 240.0
    origins = [(72.0, 94.0), (576.0, 94.0), (72.0, 404.0), (576.0, 404.0)]

    for (col, y_lbl, p_title, y_fmt), (x0, y0) in zip(panels, origins, strict=True):
        vals = [float(v) for v in agg[col].to_list()]
        vmin, vmax = (min(vals), max(vals)) if vals else (0.0, 1.0)
        if col == "cos_sim_prev":
            y_lo, y_hi = max(-1.0, min(0.0, vmin - 0.05)), 1.05
        else:
            pad = max((vmax - vmin) * 0.15, 0.05)
            y_lo, y_hi = max(0.0, vmin - pad), vmax + pad
        y_ticks = [y_lo + (y_hi - y_lo) * i / 4.0 for i in range(5)]
        x_ticks = [(x0 + ((s - s_min) / s_span) * pw, f"step {s}") for s in steps]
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
            panel_title=p_title,
            y_fmt=y_fmt,
        )

        y_span = max(y_hi - y_lo, 1e-9)
        for mid in models:
            sub = agg.filter(pl.col("model_id") == mid).sort("loop_step")
            color = model_colors[mid]
            coords = [
                (
                    x0 + ((int(r["loop_step"]) - s_min) / s_span) * pw,
                    y0 + ph - ((float(r[col]) - y_lo) / y_span) * ph,
                )
                for r in sub.iter_rows(named=True)
            ]
            if len(coords) >= 2:
                poly = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in coords)
                parts.append(
                    f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2.4" />'
                )
            for cx, cy in coords:
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{color}" '
                    f'stroke="#ffffff" stroke-width="1.2" />'
                )

    for idx, mid in enumerate(models):
        cx = 44.0 + idx * 180.0
        color = model_colors[mid]
        parts.append(
            f'<line x1="{cx:.1f}" y1="692" x2="{cx + 22:.1f}" y2="692" '
            f'stroke="{color}" stroke-width="2.6" />'
        )
        parts.append(f'<text x="{cx + 28:.1f}" y="696" class="legend">{_esc(mid)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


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
            "background: #f1f5f9; color: #0f172a; margin: 24px auto; max-width: 1120px; "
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
