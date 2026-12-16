"""Unit tests for Seed-42 raw accuracy SVG chart generator."""

from __future__ import annotations

import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType

import polars as pl

from llm_looping.config import M1_TEACHER_ID, REF_7B_ID, REF_13B_ID


def _load_plot_script() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "plot_seed42_results.py"
    spec = importlib.util.spec_from_file_location("plot_seed42_results", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["plot_seed42_results"] = mod
    spec.loader.exec_module(mod)
    return mod


plot_s42 = _load_plot_script()


def _synthetic_eval_df() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    benches = ["boardgameqa", "tabfact", "bbh", "arc_challenge", "gsm8k", "mmlu"]
    runs = [
        ("m2", 42, "0shot", 1, 0),
        ("m2", 42, "3shot", 1, 1),
        ("m3", 42, "0shot", 1, 1),
        ("m3", 137, "0shot", 1, 0),  # Must be filtered out by Seed 42 selector
        ("m4", 42, "0shot", 1, 0),
        ("m4", 42, "0shot", 3, 0),
        ("m4", 42, "3shot", 1, 1),
        ("m4", 42, "3shot", 2, 1),
        ("m4", 42, "3shot", 3, 1),
        ("m4", 42, "3shot", 4, 1),
        ("m5", 42, "0shot", 1, 1),
        ("m5", 42, "0shot", 2, 1),
        ("m5", 42, "0shot", 3, 1),
        ("m5", 42, "0shot", 4, 1),
        ("m5", 137, "0shot", 3, 0),  # Must be filtered out
        (REF_7B_ID, 42, "0shot", 1, 1),
        (REF_13B_ID, 42, "0shot", 1, 1),
    ]
    for model_id, seed, mode, k, ok in runs:
        for b in benches:
            subtask = "boolean_expressions" if b == "bbh" else b
            rows.append(
                {
                    "item_id": f"{b}_1",
                    "benchmark": b,
                    "subtask": subtask,
                    "model_id": model_id,
                    "seed": seed,
                    "prompt_mode": mode,
                    "loop_k": k,
                    "is_correct": ok,
                }
            )
    # 32B uses 3shot on boardgameqa and 0shot on the other 5 benchmarks
    for b in benches:
        subtask = "boolean_expressions" if b == "bbh" else b
        rows.append(
            {
                "item_id": f"{b}_1",
                "benchmark": b,
                "subtask": subtask,
                "model_id": M1_TEACHER_ID,
                "seed": 42,
                "prompt_mode": "3shot" if b == "boardgameqa" else "0shot",
                "loop_k": 1,
                "is_correct": 1,
            }
        )
    return pl.DataFrame(rows)


def test_extract_seed42_points_excludes_seed137_and_keeps_all_96_points() -> None:
    df = _synthetic_eval_df()
    pts = plot_s42.extract_seed42_points(df, seed=42, locked_only=True)
    assert len(pts) == 16 * 6  # 16 Seed-42 runs x 6 benchmarks = 96 points
    assert all(p.acc_pct in {0.0, 100.0} for p in pts)
    bgqa_32b = [p for p in pts if p.model_id == M1_TEACHER_ID and p.benchmark == "boardgameqa"]
    assert len(bgqa_32b) == 1
    assert bgqa_32b[0].prompt_mode == "3shot"


def test_generate_seed42_charts_produces_valid_svgs_with_expected_encodings(tmp_path: Path) -> None:
    df = _synthetic_eval_df()
    written = plot_s42.generate_seed42_charts(df, tmp_path, seed=42, locked_only=True)
    expected = {
        "seed42_all_benchmarks_combined.svg",
        "seed42_faceted_by_benchmark.svg",
        "seed42_1b_students_zoom.svg",
        "index.html",
    }
    assert set(written.keys()) == expected

    ns = {"svg": "http://www.w3.org/2000/svg"}
    for svg_name in (
        "seed42_all_benchmarks_combined.svg",
        "seed42_faceted_by_benchmark.svg",
        "seed42_1b_students_zoom.svg",
    ):
        raw = written[svg_name].read_text(encoding="utf-8")
        root = ET.fromstring(raw)
        circles = root.findall(".//svg:circle", ns)
        polys = root.findall(".//svg:polygon", ns)
        assert len(circles) > 0  # 0-shot markers
        assert len(polys) > 0  # 3-shot markers
        opacities = {el.attrib.get("fill-opacity") for el in circles + polys}
        assert {"0.32", "0.56", "0.78", "1.00"}.issubset(opacities)

    # Exact data marker counts (including legend shapes: 5 circles + 1 polygon in legend)
    combined_root = ET.fromstring(
        written["seed42_all_benchmarks_combined.svg"].read_text(encoding="utf-8")
    )
    combined_markers = len(combined_root.findall(".//svg:circle", ns)) + len(
        combined_root.findall(".//svg:polygon", ns)
    )
    assert combined_markers == 96 + 6

    zoom_root = ET.fromstring(written["seed42_1b_students_zoom.svg"].read_text(encoding="utf-8"))
    zoom_markers = len(zoom_root.findall(".//svg:circle", ns)) + len(
        zoom_root.findall(".//svg:polygon", ns)
    )
    assert zoom_markers == 78 + 6

    html_text = written["index.html"].read_text(encoding="utf-8")
    assert "seed 42" in html_text.lower()
    assert "<svg" in html_text


def test_cli_main_runs_end_to_end(tmp_path: Path) -> None:
    pred_path = tmp_path / "preds.parquet"
    out_dir = tmp_path / "figs"
    _synthetic_eval_df().write_parquet(pred_path)
    rc = plot_s42.main(["--predictions", str(pred_path), "--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "seed42_all_benchmarks_combined.svg").is_file()
    assert (out_dir / "index.html").is_file()
