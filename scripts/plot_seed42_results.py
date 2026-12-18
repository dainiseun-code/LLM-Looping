#!/usr/bin/env python3
"""Generate publication-grade Seed-42 raw accuracy SVG charts (X = Model, Y = Accuracy %).

Visual encoding (strictly consistent across all three charts):
- Colour = 6 locked raw benchmarks (`BoardgameQA`, `TabFact`, `BBH`, `ARC-Challenge`, `GSM8K`,
  `MMLU`)
- Alpha (fill opacity + crisp outline) = loop count `k` (`k = 1..4`)
- Shape = prompt type (`0shot` = circle, `3shot` = upward triangle)

Outputs:
1. `seed42_all_benchmarks_combined.svg`: All 6 benchmarks across all 7 Seed-42 models on one axes.
2. `seed42_faceted_by_benchmark.svg`: 2x3 small-multiples grid (one panel per benchmark, all 7
   models).
3. `seed42_1b_students_zoom.svg`: Focused zoom on the 4 experimental 1B arms (`M2`–`M5`) showing
   `k = 1..4` loop trajectories and exact value callouts.
4. `index.html`: Self-contained offline HTML gallery displaying all three charts.
"""

from __future__ import annotations

import argparse
import html
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from llm_looping.config import M1_TEACHER_ID, REF_7B_ID, REF_13B_ID, STAGE4_PRIMARY_SEED
from llm_looping.eval.runner import filter_locked_stage5_candidates

BENCHMARKS: tuple[tuple[str, str, str, str], ...] = (
    ("boardgameqa", "BoardgameQA", "In-Domain (n=500)", "#2563eb"),  # Cobalt blue
    ("tabfact", "TabFact", "In-Domain (n=1,000)", "#0d9488"),  # Teal
    ("bbh", "BBH", "Near-OOD (n=1,250)", "#ea580c"),  # Warm orange
    ("arc_challenge", "ARC-Challenge", "Near-OOD (n=1,172)", "#dc2626"),  # Crimson red
    ("gsm8k", "GSM8K", "Far-OOD (n=1,319)", "#7c3aed"),  # Violet
    ("mmlu", "MMLU", "Control (n=570)", "#334155"),  # Deep slate
)

MODELS_ALL: tuple[tuple[str, str, str], ...] = (
    ("m2", "M2", "1B Base (16L)"),
    ("m3", "M3", "1B Std FT (16L)"),
    ("m4", "M4", "1B Loop Neutral"),
    ("m5", "M5", "1B Loop FT"),
    (REF_7B_ID, "7B", "Ref 0-shot (32L)"),
    (REF_13B_ID, "13B", "Ref 0-shot (40L)"),
    (M1_TEACHER_ID, "32B (M1)", "Teacher (64L)"),
)

MODELS_1B: tuple[tuple[str, str, str], ...] = MODELS_ALL[:4]

ALPHA_BY_K: dict[int, float] = {
    1: 0.32,
    2: 0.56,
    3: 0.78,
    4: 1.00,
}

RADIUS_BY_K: dict[int, float] = {
    1: 5.0,
    2: 5.5,
    3: 6.0,
    4: 6.5,
}


@dataclass(frozen=True)
class PointRow:
    """One Seed-42 raw benchmark accuracy measurement."""

    model_id: str
    prompt_mode: str
    loop_k: int
    benchmark: str
    acc_pct: float
    n_items: int


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def extract_seed42_points(
    eval_df: pl.DataFrame,
    *,
    seed: int = STAGE4_PRIMARY_SEED,
    locked_only: bool = True,
) -> list[PointRow]:
    """Compute exact per-(model, prompt_mode, k, benchmark) accuracy (%) for Seed 42."""
    df = filter_locked_stage5_candidates(eval_df) if locked_only else eval_df
    df_s = df.filter(pl.col("seed") == seed)
    grouped = (
        df_s.group_by(["model_id", "prompt_mode", "loop_k", "benchmark"])
        .agg(
            [
                pl.len().alias("n_items"),
                (pl.col("is_correct").cast(pl.Float64).mean() * 100.0).alias("acc_pct"),
            ]
        )
        .sort(["model_id", "prompt_mode", "loop_k", "benchmark"])
    )
    out: list[PointRow] = []
    for row in grouped.iter_rows(named=True):
        out.append(
            PointRow(
                model_id=str(row["model_id"]),
                prompt_mode=str(row["prompt_mode"]),
                loop_k=int(row["loop_k"]),
                benchmark=str(row["benchmark"]),
                acc_pct=float(row["acc_pct"]),
                n_items=int(row["n_items"]),
            )
        )
    return out


def _svg_header(width: int, height: int, title: str) -> list[str]:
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
        "  .panel-sub { font-size: 10.5px; fill: #64748b; }",
        "  .axis-title { font-size: 11.5px; font-weight: 600; fill: #334155; }",
        "  .tick-y { font-size: 10.5px; fill: #475569; font-variant-numeric: tabular-nums; }",
        "  .tick-x { font-size: 11.5px; font-weight: 700; fill: #0f172a; }",
        "  .tick-x-sub { font-size: 9.5px; fill: #64748b; }",
        "  .legend-head { font-size: 10.5px; font-weight: 700; fill: #0f172a; }",
        "  .legend-item { font-size: 10.5px; fill: #334155; font-weight: 500; }",
        "  .val-label { font-size: 9.5px; font-weight: 600; font-variant-numeric: tabular-nums; "
        "paint-order: stroke; stroke: #ffffff; stroke-width: 3px; stroke-linejoin: round; }",
        "  .group-badge { font-size: 10px; font-weight: 700; "
        "fill: #475569; letter-spacing: 0.06em; }",
        "  .micro-badge { font-size: 8.5px; font-weight: 700; "
        "fill: #64748b; letter-spacing: 0.05em; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="10" />',
    ]


def _draw_marker(
    cx: float,
    cy: float,
    *,
    prompt_mode: str,
    color: str,
    loop_k: int,
    scale: float = 1.0,
    tooltip: str = "",
) -> str:
    """Draw a shape (circle for 0shot, triangle for 3shot) with k-based alpha and crisp outline."""
    alpha = ALPHA_BY_K.get(loop_k, 1.0)
    r = RADIUS_BY_K.get(loop_k, 5.5) * scale
    stroke_w = 1.45 if loop_k == 1 else 1.25
    title_el = f"<title>{_esc(tooltip)}</title>" if tooltip else ""

    if prompt_mode == "3shot":
        # Upward triangle centered at (cx, cy)
        h = r * 1.15
        w = r * 1.25
        pts = (
            f"{cx:.2f},{cy - h:.2f} "
            f"{cx - w:.2f},{cy + h * 0.85:.2f} "
            f"{cx + w:.2f},{cy + h * 0.85:.2f}"
        )
        return (
            f'<polygon points="{pts}" fill="{color}" fill-opacity="{alpha:.2f}" '
            f'stroke="{color}" stroke-opacity="0.95" stroke-width="{stroke_w:.2f}">'
            f"{title_el}</polygon>"
        )

    return (
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{color}" '
        f'fill-opacity="{alpha:.2f}" stroke="{color}" stroke-opacity="0.95" '
        f'stroke-width="{stroke_w:.2f}">{title_el}</circle>'
    )


def _draw_three_part_legend(
    x: float,
    y: float,
    width: float,
    *,
    include_benchmarks: bool = True,
    show_32b_note: bool = True,
) -> list[str]:
    """Render a crisp 3-channel legend box: Color (Benchmarks), Alpha (k), Shape (Prompt)."""
    h = 74 if include_benchmarks else 44
    out: list[str] = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{h}" '
        f'fill="#f8fafc" stroke="#e2e8f0" stroke-width="1" rx="8" />'
    ]

    if include_benchmarks:
        # Row 1: 6 Benchmark colors
        out.append(
            f'<text x="{x + 16:.1f}" y="{y + 24:.1f}" class="legend-head">Benchmark (Color):</text>'
        )
        bx = x + 150.0
        step = (width - 172.0) / len(BENCHMARKS)
        for _, label, _, color in BENCHMARKS:
            out.append(
                f'<rect x="{bx:.1f}" y="{y + 14.5:.1f}" width="10.5" height="10.5" '
                f'rx="2.5" fill="{color}" />'
            )
            out.append(
                f'<text x="{bx + 16:.1f}" y="{y + 23.5:.1f}" '
                f'class="legend-item">{_esc(label)}</text>'
            )
            bx += step

    row2_y = y + (54.0 if include_benchmarks else 26.0)
    # Row 2 left: Alpha (k-value)
    out.append(
        f'<text x="{x + 16:.1f}" y="{row2_y:.1f}" '
        f'class="legend-head">Loop Depth k (Opacity &amp; Size):</text>'
    )
    kx = x + 218.0
    for k_val in (1, 2, 3, 4):
        out.append(
            _draw_marker(kx, row2_y - 3.5, prompt_mode="0shot", color="#1e293b", loop_k=k_val)
        )
        out.append(
            f'<text x="{kx + 11:.1f}" y="{row2_y:.1f}" class="legend-item">'
            f"k={k_val} ({int(ALPHA_BY_K[k_val] * 100)}%)</text>"
        )
        kx += 90.0

    # Row 2 right: Shape (Prompt type)
    px = x + width * 0.54
    out.append(f'<text x="{px:.1f}" y="{row2_y:.1f}" class="legend-head">Prompt (Shape):</text>')
    sx = px + 106.0
    out.append(_draw_marker(sx, row2_y - 3.5, prompt_mode="0shot", color="#1e293b", loop_k=4))
    out.append(
        f'<text x="{sx + 12:.1f}" y="{row2_y:.1f}" class="legend-item">0-shot (Circle)</text>'
    )
    sx += 126.0
    out.append(_draw_marker(sx, row2_y - 3.5, prompt_mode="3shot", color="#1e293b", loop_k=4))
    tri_label = (
        "3-shot (Triangle; 32B uses 3-shot on BGQA)" if show_32b_note else "3-shot (Triangle)"
    )
    out.append(f'<text x="{sx + 12:.1f}" y="{row2_y:.1f}" class="legend-item">{tri_label}</text>')
    return out


def build_combined_chart(points: Sequence[PointRow]) -> str:
    """Chart 1: All 6 benchmarks across all 7 Seed-42 models on a single axes."""
    width, height = 1360, 760
    left, right, top, bottom = 74, 34, 174, 90
    plot_w = width - left - right
    plot_h = height - top - bottom

    out = _svg_header(width, height, "Seed 42 Raw Accuracy Across All 7 Models and 6 Benchmarks")
    out.append(
        '<text x="34" y="34" class="title">'
        "LLM-Looping (Seed 42) — Raw Accuracy Across All 7 Models and 6 Benchmarks</text>"
    )
    out.append(
        '<text x="34" y="54" class="subtitle">'
        "Strict Final Answer parser (0–100%). Within each model column, the 6 benchmarks occupy "
        "fixed left-to-right lanes; k = 1–4 steps left-to-right with increasing opacity.</text>"
    )
    out.extend(_draw_three_part_legend(34, 66, width - 68, include_benchmarks=True))

    def y_px(val: float) -> float:
        return top + plot_h * (1.0 - val / 100.0)

    # Background model bands & subtle student/reference divider
    n_models = len(MODELS_ALL)
    band_w = plot_w / n_models
    for idx, (_, label, sublabel) in enumerate(MODELS_ALL):
        bx = left + idx * band_w
        if idx % 2 == 1:
            out.append(
                f'<rect x="{bx:.1f}" y="{top}" width="{band_w:.1f}" height="{plot_h}" '
                f'fill="#f8fafc" />'
            )
        cx = bx + band_w / 2.0
        out.append(
            f'<text x="{cx:.1f}" y="{top + plot_h + 24}" text-anchor="middle" class="tick-x">'
            f"{_esc(label)}</text>"
        )
        out.append(
            f'<text x="{cx:.1f}" y="{top + plot_h + 40}" text-anchor="middle" class="tick-x-sub">'
            f"{_esc(sublabel)}</text>"
        )

    # Divider between 1B students (0..3) and larger zero-shot references (4..6)
    div_x = left + 4 * band_w
    out.append(
        f'<line x1="{div_x:.1f}" y1="{top - 22}" x2="{div_x:.1f}" y2="{top + plot_h + 46}" '
        f'stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="5,4" />'
    )
    out.append(
        f'<text x="{left + 2 * band_w:.1f}" y="{top - 12}" text-anchor="middle" '
        f'class="group-badge">1B STUDENT EXPERIMENTAL MATRIX (M2–M5)</text>'
    )
    out.append(
        f'<text x="{left + 5.5 * band_w:.1f}" y="{top - 12}" text-anchor="middle" '
        f'class="group-badge">LARGER PRETRAINED REFERENCES</text>'
    )

    # Horizontal grid lines & Y ticks
    for yv in range(0, 101, 10):
        yp = y_px(float(yv))
        stroke = "#334155" if yv == 0 else "#e8eef5"
        sw = 1.2 if yv == 0 else 0.9
        out.append(
            f'<line x1="{left}" y1="{yp:.1f}" x2="{left + plot_w}" y2="{yp:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}" />'
        )
        out.append(
            f'<line x1="{left - 4}" y1="{yp:.1f}" x2="{left}" y2="{yp:.1f}" '
            f'stroke="#334155" stroke-width="1" />'
        )
        out.append(
            f'<text x="{left - 10}" y="{yp + 3.5:.1f}" text-anchor="end" '
            f'class="tick-y">{yv}%</text>'
        )

    # Axes labels
    out.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" '
        f'stroke="#334155" stroke-width="1.2" />'
    )
    out.append(
        f'<text x="20" y="{top + plot_h / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 20 {top + plot_h / 2:.1f})" class="axis-title">'
        f"Raw Accuracy (%)</text>"
    )
    out.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" '
        f'class="axis-title">Model (Seed 42)</text>'
    )

    # Index lookups
    model_idx = {m[0]: i for i, m in enumerate(MODELS_ALL)}
    bench_idx = {b[0]: i for i, b in enumerate(BENCHMARKS)}
    bench_color = {b[0]: b[3] for b in BENCHMARKS}
    bench_label = {b[0]: b[1] for b in BENCHMARKS}

    # Group trajectories by (model_id, prompt_mode, benchmark) so k=1..4 can be linked cleanly
    grouped: dict[tuple[str, str, str], list[PointRow]] = {}
    for pt in points:
        if pt.model_id not in model_idx or pt.benchmark not in bench_idx:
            continue
        grouped.setdefault((pt.model_id, pt.prompt_mode, pt.benchmark), []).append(pt)

    lane_pad = 16.0
    usable_w = band_w - 2 * lane_pad
    lane_step = usable_w / len(BENCHMARKS)

    def x_for(pt: PointRow, ks_in_group: Sequence[int]) -> float:
        m_left = left + model_idx[pt.model_id] * band_w + lane_pad
        b_center = m_left + (bench_idx[pt.benchmark] + 0.5) * lane_step
        if len(ks_in_group) <= 1:
            return b_center
        k_pos = sorted(ks_in_group).index(pt.loop_k)
        k_span = min(14.0, lane_step * 0.52)
        frac = (k_pos / (len(ks_in_group) - 1)) - 0.5
        return b_center + frac * k_span

    # First draw thin connecting segments for multi-k trajectories
    for (m_id, mode, bench), grp in sorted(grouped.items()):
        if len(grp) <= 1:
            continue
        grp_sorted = sorted(grp, key=lambda p: p.loop_k)
        ks = [p.loop_k for p in grp_sorted]
        color = bench_color[bench]
        pts_str = " ".join(f"{x_for(p, ks):.2f},{y_px(p.acc_pct):.2f}" for p in grp_sorted)
        dash = ' stroke-dasharray="3,2"' if mode == "0shot" and m_id == "m4" else ""
        out.append(
            f'<polyline points="{pts_str}" fill="none" stroke="{color}" '
            f'stroke-opacity="0.55" stroke-width="1.3"{dash} />'
        )

    # Draw all markers (sorted by k ascending so darker higher-k markers sit cleanly on top)
    for (_, _, bench), grp in sorted(grouped.items()):
        grp_sorted = sorted(grp, key=lambda p: p.loop_k)
        ks = [p.loop_k for p in grp_sorted]
        color = bench_color[bench]
        for pt in grp_sorted:
            cx = x_for(pt, ks)
            cy = y_px(pt.acc_pct)
            tip = (
                f"{pt.model_id} | {bench_label[bench]} | {pt.prompt_mode} | "
                f"k={pt.loop_k}: {pt.acc_pct:.2f}% (n={pt.n_items})"
            )
            out.append(
                _draw_marker(
                    cx,
                    cy,
                    prompt_mode=pt.prompt_mode,
                    color=color,
                    loop_k=pt.loop_k,
                    scale=0.92,
                    tooltip=tip,
                )
            )

    # Helpful tiny annotation explaining 0-shot base models sitting on y=0%
    m2_cx = left + 0.5 * band_w
    m4_cx = left + 2.5 * band_w
    out.append(
        f'<text x="{m2_cx:.1f}" y="{y_px(4.2):.1f}" text-anchor="middle" '
        f'class="tick-x-sub">M2 0-shot: 0.0% (all 6)</text>'
    )
    out.append(
        f'<text x="{m4_cx:.1f}" y="{y_px(4.2):.1f}" text-anchor="middle" '
        f'class="tick-x-sub">M4 0-shot (k=1, 3): 0.0–0.4%</text>'
    )

    out.append("</svg>")
    return "\n".join(out) + "\n"


def build_faceted_chart(points: Sequence[PointRow]) -> str:
    """Chart 2: 2x3 small-multiples grid (one panel per benchmark, X = all 7 Seed-42 models)."""
    width, height = 1380, 860
    cols, rows = 3, 2
    outer_l, outer_r, outer_t, outer_b = 34, 34, 126, 48
    gap_x, gap_y = 32, 42
    panel_w = (width - outer_l - outer_r - (cols - 1) * gap_x) / cols
    panel_h = (height - outer_t - outer_b - (rows - 1) * gap_y) / rows

    out = _svg_header(width, height, "Seed 42 Raw Accuracy Faceted by Benchmark")
    out.append(
        '<text x="34" y="34" class="title">'
        "LLM-Looping (Seed 42) — Raw Accuracy by Benchmark (All 7 Models)</text>"
    )
    out.append(
        '<text x="34" y="54" class="subtitle">'
        "Each panel isolates one benchmark (Y = 0–100%, X = Model). "
        "Alpha encodes k=1..4; Circle = 0-shot, Triangle = 3-shot.</text>"
    )
    out.extend(_draw_three_part_legend(34, 66, width - 68, include_benchmarks=False))

    by_bench: dict[str, list[PointRow]] = {b[0]: [] for b in BENCHMARKS}
    for pt in points:
        if pt.benchmark in by_bench:
            by_bench[pt.benchmark].append(pt)

    model_idx = {m[0]: i for i, m in enumerate(MODELS_ALL)}
    short_x = ["M2", "M3", "M4", "M5", "7B", "13B", "32B"]

    for b_i, (b_key, b_label, b_sub, b_color) in enumerate(BENCHMARKS):
        col = b_i % cols
        row = b_i // cols
        px = outer_l + col * (panel_w + gap_x)
        py = outer_t + row * (panel_h + gap_y)

        # Panel frame
        out.append(
            f'<rect x="{px:.1f}" y="{py:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" '
            f'fill="#ffffff" stroke="#e2e8f0" stroke-width="1" rx="8" />'
        )
        # Benchmark color swatch + title
        out.append(
            f'<rect x="{px + 14:.1f}" y="{py + 15:.1f}" width="10" height="10" '
            f'rx="2.5" fill="{b_color}" />'
        )
        out.append(
            f'<text x="{px + 30:.1f}" y="{py + 24.5:.1f}" class="panel-title">'
            f"{_esc(b_label)}</text>"
        )
        out.append(
            f'<text x="{px + panel_w - 14:.1f}" y="{py + 24:.1f}" text-anchor="end" '
            f'class="panel-sub">{_esc(b_sub)}</text>'
        )

        in_l, in_r, in_t, in_b = px + 46, px + panel_w - 14, py + 48, py + panel_h - 32
        in_w = in_r - in_l
        in_h = in_b - in_t

        def y_map(val: float, top_y: float = in_t, span_h: float = in_h) -> float:
            return top_y + span_h * (1.0 - val / 100.0)

        # Y grid & ticks
        for yv in (0, 20, 40, 60, 80, 100):
            yp = y_map(float(yv))
            stroke = "#334155" if yv == 0 else "#edf2f7"
            sw = 1.1 if yv == 0 else 0.9
            out.append(
                f'<line x1="{in_l:.1f}" y1="{yp:.1f}" x2="{in_r:.1f}" y2="{yp:.1f}" '
                f'stroke="{stroke}" stroke-width="{sw}" />'
            )
            out.append(
                f'<text x="{in_l - 7:.1f}" y="{yp + 3.5:.1f}" text-anchor="end" '
                f'class="tick-y">{yv}%</text>'
            )
        out.append(
            f'<line x1="{in_l:.1f}" y1="{in_t:.1f}" x2="{in_l:.1f}" y2="{in_b:.1f}" '
            f'stroke="#334155" stroke-width="1.1" />'
        )

        # X slots + divider between 1B and 7B/13B/32B
        slot_w = in_w / len(MODELS_ALL)
        div_x = in_l + 4 * slot_w
        out.append(
            f'<line x1="{div_x:.1f}" y1="{in_t - 6:.1f}" x2="{div_x:.1f}" y2="{in_b:.1f}" '
            f'stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3" />'
        )
        out.append(
            f'<text x="{in_l + 2 * slot_w:.1f}" y="{in_t - 4:.1f}" text-anchor="middle" '
            f'class="micro-badge">1B MATRIX</text>'
        )
        out.append(
            f'<text x="{in_l + 5.5 * slot_w:.1f}" y="{in_t - 4:.1f}" text-anchor="middle" '
            f'class="micro-badge">REFS</text>'
        )
        for m_i, lbl in enumerate(short_x):
            cx = in_l + (m_i + 0.5) * slot_w
            out.append(
                f'<text x="{cx:.1f}" y="{in_b + 16:.1f}" text-anchor="middle" '
                f'class="tick-x" style="font-size: 10.5px;">{_esc(lbl)}</text>'
            )

        # Group points within benchmark by (model_id, prompt_mode)
        groups: dict[tuple[str, str], list[PointRow]] = {}
        for pt in by_bench[b_key]:
            if pt.model_id in model_idx:
                groups.setdefault((pt.model_id, pt.prompt_mode), []).append(pt)

        def x_pos(
            pt: PointRow, ks: Sequence[int], left_x: float = in_l, sw: float = slot_w
        ) -> float:
            center = left_x + (model_idx[pt.model_id] + 0.5) * sw
            if len(ks) <= 1:
                return center
            idx_k = sorted(ks).index(pt.loop_k)
            span = min(22.0, sw * 0.58)
            return center + ((idx_k / (len(ks) - 1)) - 0.5) * span

        # Lines first
        for (_, _), grp in sorted(groups.items()):
            if len(grp) <= 1:
                continue
            grp_s = sorted(grp, key=lambda p: p.loop_k)
            ks = [p.loop_k for p in grp_s]
            pts_str = " ".join(f"{x_pos(p, ks):.2f},{y_map(p.acc_pct):.2f}" for p in grp_s)
            out.append(
                f'<polyline points="{pts_str}" fill="none" stroke="{b_color}" '
                f'stroke-opacity="0.6" stroke-width="1.5" />'
            )

        # Markers + crisp value annotations for primary representative point per model
        for (m_id, mode), grp in sorted(groups.items()):
            grp_s = sorted(grp, key=lambda p: p.loop_k)
            ks = [p.loop_k for p in grp_s]
            for pt in grp_s:
                cx = x_pos(pt, ks)
                cy = y_map(pt.acc_pct)
                tip = f"{m_id} | {b_label} | {mode} | k={pt.loop_k}: {pt.acc_pct:.2f}%"
                out.append(
                    _draw_marker(
                        cx,
                        cy,
                        prompt_mode=mode,
                        color=b_color,
                        loop_k=pt.loop_k,
                        scale=0.95,
                        tooltip=tip,
                    )
                )

            # Annotate the primary point for each non-zero-base series without touching markers
            if m_id in ("m2", "m4") and mode == "0shot":
                continue
            rep = next((p for p in grp_s if p.loop_k == 3), grp_s[-1])
            hi_pt = max(grp_s, key=lambda p: p.acc_pct)
            lo_pt = min(grp_s, key=lambda p: p.acc_pct)
            rx = in_l + (model_idx[m_id] + 0.5) * slot_w
            label_y = (
                y_map(hi_pt.acc_pct) - 11.5 if hi_pt.acc_pct < 87.5 else y_map(lo_pt.acc_pct) + 17.5
            )
            out.append(
                f'<text x="{rx:.1f}" y="{label_y:.1f}" text-anchor="middle" '
                f'class="val-label" fill="{b_color}">{rep.acc_pct:.1f}%</text>'
            )

    out.append(
        f'<text x="{width / 2:.1f}" y="{height - 14}" text-anchor="middle" class="axis-title">'
        f"Model (Seed 42; labels show k=3 for M4/M5 and k=1 for single-pass models)</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def build_1b_zoom_chart(points: Sequence[PointRow]) -> str:
    """Chart 3: Zoomed view on the 4 experimental 1B arms (M2, M3, M4, M5; Y = 0–70%)."""
    width, height = 1440, 760
    left, right, top, bottom = 74, 34, 174, 88
    plot_w = width - left - right
    plot_h = height - top - bottom
    y_max = 70.0

    out = _svg_header(width, height, "Seed 42 1B Experimental Arms Zoom (M2, M3, M4, M5)")
    out.append(
        '<text x="34" y="34" class="title">'
        "LLM-Looping (Seed 42) — 1B Experimental Matrix Zoom (M2–M5, 0–70%)</text>"
    )
    out.append(
        '<text x="34" y="54" class="subtitle">'
        "Focused view of the 2×2 student arms with connected k = 1–4 loop trajectories and exact "
        "k = 1 → 3 callouts (strict parser).</text>"
    )
    out.extend(
        _draw_three_part_legend(34, 66, width - 68, include_benchmarks=True, show_32b_note=False)
    )

    def y_px(val: float) -> float:
        return top + plot_h * (1.0 - val / y_max)

    n_models = len(MODELS_1B)
    band_w = plot_w / n_models
    for idx, (_, label, sublabel) in enumerate(MODELS_1B):
        bx = left + idx * band_w
        if idx % 2 == 1:
            out.append(
                f'<rect x="{bx:.1f}" y="{top}" width="{band_w:.1f}" height="{plot_h}" '
                f'fill="#f8fafc" />'
            )
        if idx > 0:
            out.append(
                f'<line x1="{bx:.1f}" y1="{top - 20}" x2="{bx:.1f}" y2="{top + plot_h}" '
                f'stroke="#e2e8f0" stroke-width="1" />'
            )
        cx = bx + band_w / 2.0
        out.append(
            f'<text x="{cx:.1f}" y="{top + plot_h + 24}" text-anchor="middle" class="tick-x">'
            f"{_esc(label)}</text>"
        )
        out.append(
            f'<text x="{cx:.1f}" y="{top + plot_h + 40}" text-anchor="middle" class="tick-x-sub">'
            f"{_esc(sublabel)}</text>"
        )

    for yv in range(0, 71, 10):
        yp = y_px(float(yv))
        stroke = "#334155" if yv == 0 else "#e8eef5"
        sw = 1.2 if yv == 0 else 0.9
        out.append(
            f'<line x1="{left}" y1="{yp:.1f}" x2="{left + plot_w}" y2="{yp:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}" />'
        )
        out.append(
            f'<line x1="{left - 4}" y1="{yp:.1f}" x2="{left}" y2="{yp:.1f}" '
            f'stroke="#334155" stroke-width="1" />'
        )
        out.append(
            f'<text x="{left - 10}" y="{yp + 3.5:.1f}" text-anchor="end" '
            f'class="tick-y">{yv}%</text>'
        )

    out.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" '
        f'stroke="#334155" stroke-width="1.2" />'
    )
    out.append(
        f'<text x="20" y="{top + plot_h / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 20 {top + plot_h / 2:.1f})" class="axis-title">'
        f"Raw Accuracy (%)</text>"
    )
    out.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle" '
        f'class="axis-title">1B Model Arm (Seed 42)</text>'
    )

    model_idx = {m[0]: i for i, m in enumerate(MODELS_1B)}
    bench_idx = {b[0]: i for i, b in enumerate(BENCHMARKS)}
    bench_color = {b[0]: b[3] for b in BENCHMARKS}
    bench_label = {b[0]: b[1] for b in BENCHMARKS}

    grouped: dict[tuple[str, str, str], list[PointRow]] = {}
    for pt in points:
        if pt.model_id not in model_idx or pt.benchmark not in bench_idx:
            continue
        grouped.setdefault((pt.model_id, pt.prompt_mode, pt.benchmark), []).append(pt)

    lane_pad = 20.0
    usable_w = band_w - 2 * lane_pad
    lane_step = usable_w / len(BENCHMARKS)

    def x_for(pt: PointRow, ks: Sequence[int]) -> float:
        m_left = left + model_idx[pt.model_id] * band_w + lane_pad
        b_center = m_left + (bench_idx[pt.benchmark] + 0.5) * lane_step
        if len(ks) <= 1:
            return b_center
        k_pos = sorted(ks).index(pt.loop_k)
        k_span = min(24.0, lane_step * 0.62)
        return b_center + ((k_pos / (len(ks) - 1)) - 0.5) * k_span

    # Subtle lane separators + benchmark mini-labels at top of each model band
    short_b = ["BGQA", "TabF", "BBH", "ARC", "GSM", "MMLU"]
    for m_i in range(n_models):
        m_left = left + m_i * band_w + lane_pad
        for b_i, b_short in enumerate(short_b):
            bc = m_left + (b_i + 0.5) * lane_step
            out.append(
                f'<text x="{bc:.1f}" y="{top - 10}" text-anchor="middle" '
                f'class="val-label" fill="{BENCHMARKS[b_i][3]}">{b_short}</text>'
            )

    for (_, _, bench), grp in sorted(grouped.items()):
        if len(grp) <= 1:
            continue
        grp_s = sorted(grp, key=lambda p: p.loop_k)
        ks = [p.loop_k for p in grp_s]
        color = bench_color[bench]
        pts_str = " ".join(f"{x_for(p, ks):.2f},{y_px(p.acc_pct):.2f}" for p in grp_s)
        out.append(
            f'<polyline points="{pts_str}" fill="none" stroke="{color}" '
            f'stroke-opacity="0.65" stroke-width="1.6" />'
        )

    # Collect value labels per model band and stagger vertically when neighbors sit close
    pending_labels: dict[str, list[tuple[int, float, float, float, str, str]]] = {}
    for (m_id, mode, bench), grp in sorted(grouped.items()):
        grp_s = sorted(grp, key=lambda p: p.loop_k)
        ks = [p.loop_k for p in grp_s]
        color = bench_color[bench]
        for pt in grp_s:
            cx = x_for(pt, ks)
            cy = y_px(pt.acc_pct)
            tip = f"{m_id} | {bench_label[bench]} | {mode} | k={pt.loop_k}: {pt.acc_pct:.2f}%"
            out.append(
                _draw_marker(
                    cx,
                    cy,
                    prompt_mode=mode,
                    color=color,
                    loop_k=pt.loop_k,
                    scale=1.05,
                    tooltip=tip,
                )
            )

        if m_id in ("m2", "m4") and mode == "0shot":
            continue
        max_pt = max(grp_s, key=lambda p: p.acc_pct)
        min_pt = min(grp_s, key=lambda p: p.acc_pct)
        label_x = left + model_idx[m_id] * band_w + lane_pad + (bench_idx[bench] + 0.5) * lane_step
        if len(grp_s) == 1:
            txt = f"{grp_s[0].acc_pct:.1f}%"
        else:
            p1 = next((p for p in grp_s if p.loop_k == 1), grp_s[0])
            p3 = next((p for p in grp_s if p.loop_k == 3), grp_s[-1])
            txt = f"{p1.acc_pct:.1f}→{p3.acc_pct:.1f}"
        pending_labels.setdefault(m_id, []).append(
            (bench_idx[bench], label_x, y_px(max_pt.acc_pct), y_px(min_pt.acc_pct), color, txt)
        )

    for items in pending_labels.values():
        items.sort(key=lambda t: t[0])
        placed_y: list[float] = []
        for idx_i, (_, lx, y_hi, y_lo, color, txt) in enumerate(items):
            cand_y = y_hi - 13.5
            # If the immediately preceding lane placed a label within 20 px vertically,
            # place this lane cleanly below its lowest marker instead.
            if idx_i > 0 and abs(cand_y - placed_y[-1]) < 20.0:
                cand_y = y_lo + 21.5
            placed_y.append(cand_y)
            out.append(
                f'<text x="{lx:.1f}" y="{cand_y:.1f}" text-anchor="middle" '
                f'class="val-label" fill="{color}">{txt}</text>'
            )

    out.append(
        f'<text x="{left + 0.5 * band_w:.1f}" y="{y_px(3.2):.1f}" text-anchor="middle" '
        f'class="tick-x-sub">M2 0-shot: 0.0% across all 6 benchmarks</text>'
    )
    out.append(
        f'<text x="{left + 2.5 * band_w:.1f}" y="{y_px(3.2):.1f}" text-anchor="middle" '
        f'class="tick-x-sub">M4 0-shot (k=1, 3): 0.0–0.4%</text>'
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def build_gallery_html(svg_map: Mapping[str, str]) -> str:
    """Build a standalone offline HTML gallery embedding all three Seed-42 SVG charts."""
    sections: list[str] = []
    titles = [
        ("seed42_all_benchmarks_combined.svg", "1. All 7 Models × All 6 Benchmarks (Combined)"),
        ("seed42_faceted_by_benchmark.svg", "2. Small-Multiples Grid by Benchmark (All 7 Models)"),
        ("seed42_1b_students_zoom.svg", "3. 1B Experimental Matrix Zoom (M2–M5, k=1→3 labels)"),
    ]
    for fname, heading in titles:
        if fname in svg_map:
            sections.append(
                f'<section class="card"><h2>{_esc(heading)}</h2>'
                f'<div class="svg-wrap">{svg_map[fname]}</div></section>'
            )
    return "\n".join(
        [
            "<!doctype html>",
            '<html lang="en"><head><meta charset="utf-8">',
            "<title>LLM-Looping — Seed 42 Main Results Charts</title>",
            "<style>",
            "  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; "
            "background: #f1f5f9; color: #0f172a; margin: 0; padding: 24px; }",
            "  h1 { margin: 0 0 6px 0; font-size: 22px; }",
            "  p.lead { margin: 0 0 20px 0; color: #475569; font-size: 13.5px; }",
            "  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; "
            "padding: 18px; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(15,23,42,.06); }",
            "  .card h2 { margin: 0 0 12px 0; font-size: 15px; color: #1e293b; }",
            "  .svg-wrap svg { width: 100%; height: auto; display: block; }",
            "</style></head><body>",
            "<h1>LLM-Looping — Seed 42 Raw Accuracy Charts</h1>",
            '<p class="lead">Generated directly from locked <code>eval_predictions.parquet</code> '
            "(Seed 42 only). Color = Benchmark · Opacity = k (1–4) · Shape = Prompt "
            "(Circle 0-shot, Triangle 3-shot).</p>",
            *sections,
            "</body></html>",
            "",
        ]
    )


def generate_seed42_charts(
    eval_df: pl.DataFrame,
    output_dir: Path,
    *,
    seed: int = STAGE4_PRIMARY_SEED,
    locked_only: bool = True,
) -> dict[str, Path]:
    """Generate all three Seed-42 SVG charts plus `index.html` into `output_dir`."""
    points = extract_seed42_points(eval_df, seed=seed, locked_only=locked_only)
    output_dir.mkdir(parents=True, exist_ok=True)

    svgs: dict[str, str] = {
        "seed42_all_benchmarks_combined.svg": build_combined_chart(points),
        "seed42_faceted_by_benchmark.svg": build_faceted_chart(points),
        "seed42_1b_students_zoom.svg": build_1b_zoom_chart(points),
    }
    written: dict[str, Path] = {}
    for fname, content in svgs.items():
        path = output_dir / fname
        path.write_text(content, encoding="utf-8")
        written[fname] = path

    gallery_path = output_dir / "index.html"
    gallery_path.write_text(build_gallery_html(svgs), encoding="utf-8")
    written["index.html"] = gallery_path
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Seed-42 raw accuracy SVG charts (X = Model, Y = Accuracy %)."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("artifacts/stage6/eval_predictions.parquet"),
        help="Path to locked eval_predictions.parquet.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/figures"),
        help="Directory to write SVG charts and index.html.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=STAGE4_PRIMARY_SEED,
        help="Seed to filter (default: 42).",
    )
    args = parser.parse_args(argv)

    eval_df = pl.read_parquet(args.predictions)
    written = generate_seed42_charts(eval_df, args.output_dir, seed=args.seed)
    for name, path in sorted(written.items()):
        print(f"Wrote {name}: {path} ({path.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
