"""Unit and integration tests for Stage 6 analysis (IUT, evalscope) and SVG plotting."""

from __future__ import annotations

import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pytest

from llm_looping.config import (
    EVAL_PREDICTIONS_SCHEMA,
    LOOP_PROBES_SCHEMA,
    M1_TEACHER_ID,
    REF_7B_ID,
    REF_13B_ID,
    STAGE6_SESOI_PP,
)


def _load_script(stem: str) -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[stem] = mod
    spec.loader.exec_module(mod)
    return mod


analyze_evals = _load_script("analyze_evals")
plot_results = _load_script("plot_results")


def _build_synthetic_eval_df(
    *,
    n_per_bench: int = 80,
    m5_s137_k3_boost: int = 16,
    m4_s42_k3_boost: int = 0,
    include_m4_seed137: bool = False,
) -> pl.DataFrame:
    """Construct a complete multi-seed, multi-k Stage 5 eval frame across all 6 benchmarks."""
    rows: list[dict[str, object]] = []
    bench_meta = [
        ("in_domain", "boardgameqa", "BoardgameQA-Main-depth1", ("proved", "disproved", "unknown")),
        ("in_domain", "tabfact", "tabfact_complex", ("entailed", "refuted")),
        ("near_ood", "bbh", "navigate", ("Yes", "No")),
        ("near_ood", "arc_challenge", "arc_challenge", ("A", "B", "C", "D")),
        ("far_ood", "gsm8k", "gsm8k", ("42", "17")),
        ("control", "mmlu", "abstract_algebra", ("A", "B", "C", "D")),
    ]

    def _add_run(
        model_id: str,
        seed: int,
        prompt_mode: str,
        loop_k: int,
        correct_count: int,
        only_bench: str | None = None,
        exclude_bench: str | None = None,
    ) -> None:
        for tier, bench, sub, labels in bench_meta:
            if only_bench is not None and bench != only_bench:
                continue
            if exclude_bench is not None and bench == exclude_bench:
                continue
            for idx in range(n_per_bench):
                y_true = labels[idx % len(labels)]
                wrong = labels[(idx + 1) % len(labels)]
                is_right = 1 if idx < correct_count else 0
                pred = y_true if is_right else ("" if idx == n_per_bench - 1 else wrong)
                depth = ((idx % 3) + 1) if bench == "boardgameqa" else None
                rows.append(
                    {
                        "item_id": f"{bench}_{idx:04d}",
                        "tier": tier,
                        "benchmark": bench,
                        "subtask": sub,
                        "model_id": model_id,
                        "seed": seed,
                        "prompt_mode": prompt_mode,
                        "loop_k": loop_k,
                        "y_true": y_true,
                        "pred_raw": f"Final Answer: {pred}",
                        "pred_extracted": pred,
                        "is_correct": is_right,
                        "prompt_tokens": 120,
                        "gen_tokens": 80 + 10 * loop_k,
                        "rule_depth": depth,
                        "bgqa_subset": f"BoardgameQA-Main-depth{depth}" if depth else None,
                        "table_rows": 6 if bench == "tabfact" else None,
                        "mmlu_subject": "abstract_algebra" if bench == "mmlu" else None,
                    }
                )

    base_c = n_per_bench // 2  # 40 / 80 = 50%
    # Stage 1 ceiling & depth-matched references
    _add_run(M1_TEACHER_ID, 42, "3shot", 1, int(0.85 * n_per_bench), only_bench="boardgameqa")
    _add_run(M1_TEACHER_ID, 42, "0shot", 1, int(0.85 * n_per_bench), exclude_bench="boardgameqa")
    _add_run(REF_13B_ID, 42, "0shot", 1, int(0.75 * n_per_bench))
    _add_run(REF_7B_ID, 42, "0shot", 1, int(0.68 * n_per_bench))

    # M2 base (3shot + 0shot)
    _add_run("m2", 42, "3shot", 1, base_c - 8)
    _add_run("m2", 42, "0shot", 1, base_c - 20)

    # M3 standard 16L FT (Seed 42 + Seed 137)
    _add_run("m3", 42, "0shot", 1, base_c)
    _add_run("m3", 137, "0shot", 1, base_c)

    # M4 looped neutral (Seed 42 k=1..4 3shot + k=1,3 0shot)
    _add_run("m4", 42, "3shot", 1, base_c - 8)
    _add_run("m4", 42, "3shot", 2, base_c - 8)
    _add_run("m4", 42, "3shot", 3, base_c - 8 + m4_s42_k3_boost)
    _add_run("m4", 42, "3shot", 4, base_c - 8 + m4_s42_k3_boost)
    _add_run("m4", 42, "0shot", 1, base_c - 20)
    _add_run("m4", 42, "0shot", 3, base_c - 20)
    if include_m4_seed137:
        _add_run("m4", 137, "3shot", 1, base_c - 8)
        _add_run("m4", 137, "3shot", 3, base_c - 8 + m4_s42_k3_boost)

    # M5 looped CoT (Seed 42 k=1..4 + Seed 137 k=1,3)
    _add_run("m5", 42, "0shot", 1, base_c - 2)
    _add_run("m5", 42, "0shot", 2, base_c + 8)
    _add_run("m5", 42, "0shot", 3, base_c + 16)
    _add_run("m5", 42, "0shot", 4, base_c + 18)
    _add_run("m5", 137, "0shot", 1, base_c - 2)
    _add_run("m5", 137, "0shot", 3, base_c + m5_s137_k3_boost)

    return pl.DataFrame(rows, schema=EVAL_PREDICTIONS_SCHEMA)


def test_flops_and_effective_depth_parity() -> None:
    """Verify exact OLMo-2 depth parity (k=3==7B=32L, k=4==13B=40L) and FLOPs ordering."""
    assert analyze_evals.effective_layers_for_model("m3", loop_k=1) == 16
    assert analyze_evals.effective_layers_for_model("m5", loop_k=3) == 32
    assert analyze_evals.effective_layers_for_model(REF_7B_ID, loop_k=1) == 32
    assert analyze_evals.effective_layers_for_model("m5", loop_k=4) == 40
    assert analyze_evals.effective_layers_for_model(REF_13B_ID, loop_k=1) == 40
    assert analyze_evals.effective_layers_for_model(M1_TEACHER_ID, loop_k=1) == 64

    f_1b_k1 = analyze_evals.estimate_forward_gflops_per_token("m3", loop_k=1)
    f_1b_k3 = analyze_evals.estimate_forward_gflops_per_token("m5", loop_k=3)
    f_7b = analyze_evals.estimate_forward_gflops_per_token(REF_7B_ID, loop_k=1)
    f_13b = analyze_evals.estimate_forward_gflops_per_token(REF_13B_ID, loop_k=1)
    f_32b = analyze_evals.estimate_forward_gflops_per_token(M1_TEACHER_ID, loop_k=1)
    assert f_1b_k1 < f_1b_k3 < f_7b < f_13b < f_32b


def test_stage6_iut_pass_per_seed_failure_and_m4_trigger() -> None:
    """Verify full Stage 6 IUT synergy truth table, per-seed guard, and M4 Seed-137 trigger."""
    # Case 1: Clean multi-seed IUT PASS (with Seed-42-only M4 paired against 2-seed-averaged M5)
    df_pass = _build_synthetic_eval_df(m5_s137_k3_boost=14, m4_s42_k3_boost=0)
    rep = analyze_evals.analyze_eval_predictions(df_pass, n_resamples=1000, bootstrap_seed=42)
    near = rep["primary_near_ood"]
    assert near["iut_synergy_verdict"]["final_iut_passed"] is True
    assert near["iut_synergy_verdict"]["multi_seed_complete"] is True
    assert near["gate1_m5_k3_minus_m3"]["passed"] is True
    assert near["gate2_loop_scaling_contrast"]["passed"] is True
    assert near["gate2_loop_scaling_contrast"]["m4_seed137_present"] is False
    assert near["m4_seed137_conditional_trigger"]["triggered"] is False
    assert near["companion_m5_k1_minus_m3_draft_penalty"]["point_pp"] == pytest.approx(-2.5)
    assert near["secondary_0shot_2x2_interaction"]["point_pp"] > 0.0
    assert rep["secondary_far_ood_gsm8k"]["gate1_m5_k3_minus_m3"]["passed"] is True
    # M1 canonical row collapses 3shot BGQA + 0shot others into one complete row
    m1_lb = [r for r in rep["leaderboard"] if r["model_id"] == M1_TEACHER_ID]
    assert len(m1_lb) == 1
    assert m1_lb[0]["prompt_mode"] == "canonical"
    assert m1_lb[0]["in_domain_acc"] is not None
    assert m1_lb[0]["near_ood_acc"] is not None

    # Case 2: Seed 137 regresses below M3 while seed-avg CI stays > 0 -> MUST FAIL per-seed rule
    df_seed_fail = _build_synthetic_eval_df(m5_s137_k3_boost=-2, m4_s42_k3_boost=0)
    rep_sf = analyze_evals.analyze_eval_predictions(
        df_seed_fail, n_resamples=1000, bootstrap_seed=42
    )
    g1_sf = rep_sf["primary_near_ood"]["gate1_m5_k3_minus_m3"]
    assert g1_sf["ci_lower_gt_zero"] is True
    assert g1_sf["all_seeds_positive"] is False
    assert g1_sf["passed"] is False
    assert rep_sf["primary_near_ood"]["iut_synergy_verdict"]["final_iut_passed"] is False

    # Case 3: M4 scales strongly (+20 pp) -> conditional M4 Seed-137 triggers AND Gate 2 fails
    df_m4_trig = _build_synthetic_eval_df(m5_s137_k3_boost=14, m4_s42_k3_boost=16)
    rep_trig = analyze_evals.analyze_eval_predictions(
        df_m4_trig, n_resamples=1000, bootstrap_seed=42
    )
    assert rep_trig["primary_near_ood"]["m4_seed137_conditional_trigger"]["triggered"] is True
    assert rep_trig["primary_near_ood"]["gate1_m5_k3_minus_m3"]["passed"] is True
    assert rep_trig["primary_near_ood"]["gate2_loop_scaling_contrast"]["passed"] is False
    assert rep_trig["primary_near_ood"]["iut_synergy_verdict"]["final_iut_passed"] is False


def test_iut_requires_m4_seed137_when_trigger_fires() -> None:
    """Review fix 2: a fired M4 Seed-137 trigger blocks the final verdict until that seed exists."""
    df_trig = _build_synthetic_eval_df(m5_s137_k3_boost=14, m4_s42_k3_boost=4)
    near = analyze_evals.analyze_eval_predictions(df_trig, n_resamples=1000, bootstrap_seed=42)[
        "primary_near_ood"
    ]
    verdict = near["iut_synergy_verdict"]
    assert near["m4_seed137_conditional_trigger"]["triggered"] is True
    assert near["gate1_m5_k3_minus_m3"]["passed"] is True
    assert near["gate2_loop_scaling_contrast"]["passed"] is True
    assert verdict["m4_seed137_required"] is True
    assert verdict["m4_seed137_present"] is False
    assert verdict["multi_seed_complete"] is False
    assert verdict["final_iut_passed"] is False

    df_trig_s137 = _build_synthetic_eval_df(
        m5_s137_k3_boost=14, m4_s42_k3_boost=4, include_m4_seed137=True
    )
    near_s137 = analyze_evals.analyze_eval_predictions(
        df_trig_s137, n_resamples=1000, bootstrap_seed=42
    )["primary_near_ood"]
    verdict_s137 = near_s137["iut_synergy_verdict"]
    assert verdict_s137["m4_seed137_present"] is True
    assert verdict_s137["multi_seed_complete"] is True
    assert verdict_s137["final_iut_passed"] is True


def test_iut_fails_when_a_near_ood_benchmark_is_missing() -> None:
    """Review fix 3: dropping ARC must not silently re-weight Near-OOD to BBH-only and pass."""
    df = _build_synthetic_eval_df(m5_s137_k3_boost=14, m4_s42_k3_boost=0).filter(
        pl.col("benchmark") != "arc_challenge"
    )
    near = analyze_evals.analyze_eval_predictions(df, n_resamples=1000, bootstrap_seed=42)[
        "primary_near_ood"
    ]
    assert near["missing_benchmarks"] == ["arc_challenge"]
    assert near["gate1_m5_k3_minus_m3"]["passed"] is True
    assert near["iut_synergy_verdict"]["all_benchmarks_present"] is False
    assert near["iut_synergy_verdict"]["final_iut_passed"] is False


def test_partial_seed_is_excluded_instead_of_crashing() -> None:
    """Review fix 10: a seed missing one benchmark is left out; the report still builds."""
    df = _build_synthetic_eval_df(m5_s137_k3_boost=14, m4_s42_k3_boost=0)
    partial = df.filter(
        ~(
            (pl.col("model_id") == "m5")
            & (pl.col("seed") == 137)
            & (pl.col("loop_k") == 3)
            & (pl.col("benchmark") == "arc_challenge")
        )
    )
    rep = analyze_evals.analyze_eval_predictions(partial, n_resamples=500, bootstrap_seed=42)
    near = rep["primary_near_ood"]
    assert 137 not in near["gate1_m5_k3_minus_m3"]["seeds_used"]
    assert 42 in near["gate1_m5_k3_minus_m3"]["seeds_used"]
    assert near["iut_synergy_verdict"]["multi_seed_complete"] is False
    assert near["iut_synergy_verdict"]["final_iut_passed"] is False


def test_sesoi_classification_outcomes_boundaries_and_invalid_inputs() -> None:
    """decisions.md §1: classify each IUT contrast CI against the pre-registered 3 pp SESOI."""
    classify = analyze_evals.classify_against_sesoi
    assert pytest.approx(3.0) == STAGE6_SESOI_PP
    cases = [
        ((0.4, 5.0), "positive", False),
        ((0.1, 2.0), "positive", True),  # positive takes precedence over a small upper bound
        ((-4.0, -0.2), "negative", True),
        ((-1.6, 1.9), "bounded_null", True),
        ((-2.0, 4.5), "inconclusive", False),
        ((0.0, 2.9), "bounded_null", True),  # lower bound exactly 0 is not "> 0"
        ((-1.0, 0.0), "bounded_null", True),  # upper bound exactly 0 is not "< 0"
        ((-1.0, 3.0), "inconclusive", False),  # upper bound exactly at SESOI does not rule it out
    ]
    for (lo, hi), outcome, excludes in cases:
        got = classify(lo, hi, STAGE6_SESOI_PP)
        assert got["outcome"] == outcome, (lo, hi)
        assert got["excludes_gain_ge_sesoi"] is excludes, (lo, hi)
        assert got["sesoi_pp"] == pytest.approx(3.0)
    for bad in [(float("nan"), 1.0, 3.0), (-1.0, float("inf"), 3.0), (2.0, 1.0, 3.0)]:
        with pytest.raises(ValueError):
            classify(*bad)
    for bad_sesoi in (0.0, -3.0, float("nan")):
        with pytest.raises(ValueError):
            classify(-1.0, 1.0, bad_sesoi)


def test_sesoi_attached_to_near_ood_iut_contrasts_only() -> None:
    """Near-OOD IUT contrasts carry a SESOI classification consistent with their own CI."""
    df = _build_synthetic_eval_df(m5_s137_k3_boost=14, m4_s42_k3_boost=0)
    rep = analyze_evals.analyze_eval_predictions(df, n_resamples=1000, bootstrap_seed=42)
    near = rep["primary_near_ood"]
    verdict = near["iut_synergy_verdict"]
    for gate, verdict_key in (
        ("gate1_m5_k3_minus_m3", "gate1_sesoi_outcome"),
        ("gate2_loop_scaling_contrast", "gate2_sesoi_outcome"),
    ):
        g = near[gate]
        expected = analyze_evals.classify_against_sesoi(g["ci_low_pp"], g["ci_high_pp"], 3.0)
        assert g["sesoi"] == expected
        assert verdict[verdict_key] == expected["outcome"]
    # Synthetic gate-1 data is a clear pass, so its CI must classify as positive
    assert near["gate1_m5_k3_minus_m3"]["sesoi"]["outcome"] == "positive"
    # SESOI is pre-registered for Near-OOD only
    far = rep["secondary_far_ood_gsm8k"]
    assert "sesoi" not in far["gate1_m5_k3_minus_m3"]
    assert "gate1_sesoi_outcome" not in far.get("iut_synergy_verdict", {})


def test_exact_mcnemar_and_end_to_end_cli_evalscope_and_svg_plots(tmp_path: Path) -> None:
    """Verify exact McNemar test, scripts/analyze_evals.py (+ evalscope), and SVG/HTML plots."""
    a = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    b = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0], dtype=np.int64)
    mc = analyze_evals.exact_mcnemar_test(a, b)
    assert mc["rescued_b_only"] == 7
    assert mc["regressed_a_only"] == 0
    assert mc["mcnemar_exact_p"] == pytest.approx(2.0 * (0.5**7), rel=1e-9)

    df = _build_synthetic_eval_df(n_per_bench=40, m5_s137_k3_boost=8, m4_s42_k3_boost=0)
    pred_path = tmp_path / "eval_predictions.parquet"
    df.write_parquet(pred_path)

    analysis_json = tmp_path / "stage6_analysis.json"
    summary_md = tmp_path / "stage6_summary.md"
    evalscope_dir = tmp_path / "evalscope_reports"

    rc = analyze_evals.main(
        [
            "--predictions",
            str(pred_path),
            "--output-json",
            str(analysis_json),
            "--output-markdown",
            str(summary_md),
            "--evalscope-dir",
            str(evalscope_dir),
            "--resamples",
            "500",
        ]
    )
    assert rc == 0
    assert analysis_json.exists()
    assert summary_md.exists()

    payload = json.loads(analysis_json.read_text(encoding="utf-8"))
    if payload.get("evalscope", {}).get("executed"):
        artifacts = payload["evalscope"]["artifacts"]
        assert "all_benchmarks_correctness" in artifacts
        assert "boardgameqa_multiclass" in artifacts
        assert "tabfact_multiclass" in artifacts
        for entry in artifacts.values():
            assert Path(entry["html"]).exists()
            assert Path(entry["json"]).exists()

    # Build synthetic loop_probes.parquet and verify all 4 SVG figures + HTML gallery
    probe_rows = [
        {
            "item_id": f"p_{i}",
            "benchmark": "bbh",
            "model_id": mid,
            "seed": 42,
            "max_k": 4,
            "loop_step": step,
            "cos_sim_prev": 1.0 if mid == "m2" else 0.96 - 0.03 * step,
            "cos_sim_prelude": 0.90 - 0.04 * step,
            "norm_h": 12.0 + 0.3 * step,
            "delta_norm": 0.0 if mid == "m2" else 1.2 / step,
            "early_exit_top1_id": 10 + step,
            "early_exit_top1_prob": 0.4 + 0.1 * step,
            "early_exit_entropy": 2.5 - 0.3 * step,
            "early_exit_kl_to_final": 0.0 if step == 4 else 0.4 * (4 - step),
            "mean_abs_alpha": 0.0 if mid == "m2" else 0.18,
            "max_abs_alpha": 0.0 if mid == "m2" else 0.45,
            "mean_abs_beta": 0.0 if mid == "m2" else 0.05,
            "step_emb_norm_ratio": 0.0 if mid == "m2" else 0.08,
        }
        for mid in ("m2", "m4", "m5")
        for i in range(4)
        for step in (1, 2, 3, 4)
    ]
    probes_path = tmp_path / "loop_probes.parquet"
    pl.DataFrame(probe_rows, schema=LOOP_PROBES_SCHEMA).write_parquet(probes_path)

    fig_dir = tmp_path / "figures"
    rc_plot = plot_results.main(
        [
            "--analysis-json",
            str(analysis_json),
            "--output-dir",
            str(fig_dir),
            "--loop-probes",
            str(probes_path),
        ]
    )
    assert rc_plot == 0
    for svg_name in (
        "accuracy_vs_k.svg",
        "accuracy_vs_flops.svg",
        "boardgameqa_by_depth.svg",
        "loop_probes_trajectories.svg",
    ):
        svg_path = fig_dir / svg_name
        assert svg_path.exists()
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")
    gallery = (fig_dir / "figures_index.html").read_text(encoding="utf-8")
    assert "Accuracy vs. Loop Depth k" in gallery
    assert "Main Figure: Pooled Near-OOD Accuracy vs. Forward FLOPs" in gallery


def test_plot_curves_average_only_seeds_present_at_every_k() -> None:
    """Review fix 6: an extra seed at some k must not shift that curve's points at those k."""

    def _row(model_id: str, seed: int, k: int, acc: float) -> dict[str, object]:
        return {
            "model_id": model_id,
            "seed": seed,
            "prompt_mode": "0shot",
            "loop_k": k,
            "effective_layers": 8 + 8 * k,
            "gflops_per_token": 1.0 * k,
            "tflops_per_problem": 1.0 * k,
            "in_domain_acc": acc,
            "near_ood_acc": acc,
            "far_ood_acc": acc,
            "control_acc": acc,
        }

    leaderboard = [
        _row("m5", 42, 1, 0.50),
        _row("m5", 137, 1, 0.90),
        _row("m5", 42, 2, 0.60),
        _row("m3", 42, 1, 0.40),
        _row("m3", 137, 1, 0.44),
    ]
    agg = {(r["model_id"], r["loop_k"]): r for r in plot_results._aggregate_seeds(leaderboard)}
    assert agg[("m5", 1)]["n_seeds"] == 1
    assert agg[("m5", 1)]["near_ood_acc"] == pytest.approx(0.50)
    assert agg[("m5", 2)]["near_ood_acc"] == pytest.approx(0.60)
    # A single-k anchor keeps every seed it has.
    assert agg[("m3", 1)]["n_seeds"] == 2
    assert agg[("m3", 1)]["near_ood_acc"] == pytest.approx(0.42)


def test_parse_mcq_choices_and_failure_classification() -> None:
    """Verify A-G choice extraction, exact/fuzzy/body recovery, and SFT abstention buckets."""
    q_body = (
        "Which item is third?\nOptions:\n"
        "(A) trees\n(B) 4 times\n(C) True\n(D) mechanical heat\n(G) seventh item\n"
        "(H) out of range"
    )
    choices = analyze_evals.parse_mcq_choices(q_body, valid_choices="A,B,C,D,G")
    assert set(choices) == {"A", "B", "C", "D", "G"}
    assert choices["A"] == "trees"
    assert choices["G"] == "seventh item"

    # Exact option text match wins even when option text is literally "True"
    assert analyze_evals.classify_parse_failure(
        "Reasoning...\nFinal Answer: trees", gen_tokens=50, choices=choices
    ) == ("exact_option_text", "A")
    assert analyze_evals.classify_parse_failure(
        "Reasoning...\nFinal Answer: True", gen_tokens=50, choices=choices
    ) == ("exact_option_text", "C")

    # Genuine SFT abstention / domain leakage
    assert analyze_evals.classify_parse_failure(
        "No info.\nFinal Answer: unknown", gen_tokens=80, choices=choices
    ) == ("sft_abstention_leak", None)
    assert analyze_evals.classify_parse_failure(
        "Cannot tell.\nFinal Answer: not possible", gen_tokens=80, choices={}
    ) == ("sft_abstention_leak", None)

    # Fuzzy unique substring match vs ambiguous substring
    assert analyze_evals.classify_parse_failure(
        "It increases.\nFinal Answer: 4", gen_tokens=80, choices=choices
    ) == ("fuzzy_option_text", "B")
    ambig_choices = {"A": "chemical mechanical heat", "B": "mechanical heat chemical"}
    assert analyze_evals.classify_parse_failure(
        "Energy.\nFinal Answer: Mechanical", gen_tokens=80, choices=ambig_choices
    ) == ("other_unparseable", None)

    # Body-letter fallback when Final Answer tail is unparseable
    assert analyze_evals.classify_parse_failure(
        "The correct answer is (B).\nFinal Answer: Energy transfer",
        gen_tokens=80,
        choices=ambig_choices,
    ) == ("body_letter_fallback", "B")

    # Truncation vs missing delimiter
    assert analyze_evals.classify_parse_failure(
        "Still reasoning without delimiter", gen_tokens=1024, choices=choices
    ) == ("truncated_no_final", None)
    assert analyze_evals.classify_parse_failure(
        "Stopped early without delimiter", gen_tokens=120, choices=choices
    ) == ("no_final_delim", None)


def test_parse_failure_sensitivity_preserves_primary_and_computes_offline_contrasts(
    tmp_path: Path,
) -> None:
    """Offline option-text sensitivity never alters primary IUT and computes exact contrasts."""
    df = _build_synthetic_eval_df(n_per_bench=20, m5_s137_k3_boost=4, m4_s42_k3_boost=0)

    # Build candidates table with MCQ options for arc_challenge & mmlu
    cand_rows: list[dict[str, str]] = []
    for item_id, bench in (
        df.select(["item_id", "benchmark"]).unique().sort(["benchmark", "item_id"]).iter_rows()
    ):
        if bench in ("arc_challenge", "mmlu"):
            body = (
                "Question?\nOptions:\n"
                "(A) alpha choice\n(B) beta 4 times\n(C) gamma trees\n(D) delta rock\n"
            )
            vc = "A,B,C,D"
        else:
            body = "Non-MCQ question?"
            vc = ""
        cand_rows.append({"item_id": item_id, "question_body": body, "valid_choices": vc})
    cand_df = pl.DataFrame(cand_rows)

    # Inject 4 distinct parse failures into M3 Seed 42 on arc_challenge (rows 15..18, all wrong)
    # y_true cycles A, B, C, D by idx % 4: idx 16 -> A, idx 17 -> B, idx 18 -> C, idx 19 -> D
    opt_by_letter = {
        "A": "alpha choice",
        "B": "beta 4 times",
        "C": "gamma trees",
        "D": "delta rock",
    }

    def _patch_row(r: dict[str, object]) -> dict[str, object]:
        if (
            r["benchmark"] == "arc_challenge"
            and r["model_id"] == "m3"
            and r["seed"] == 42
            and r["loop_k"] == 1
        ):
            iid = str(r["item_id"])
            if iid == "arc_challenge_0016":  # exact option text -> correct (A)
                r = {
                    **r,
                    "pred_raw": f"Step 1.\nFinal Answer: {opt_by_letter['A']}",
                    "pred_extracted": "",
                    "is_correct": 0,
                }
            elif iid == "arc_challenge_0017":  # fuzzy option text -> correct (B)
                r = {
                    **r,
                    "pred_raw": "Step 1.\nFinal Answer: 4 times",
                    "pred_extracted": "",
                    "is_correct": 0,
                }
            elif iid == "arc_challenge_0018":  # body letter fallback -> correct (C)
                r = {
                    **r,
                    "pred_raw": "The correct answer is (C).\nFinal Answer: something weird",
                    "pred_extracted": "",
                    "is_correct": 0,
                }
            elif iid == "arc_challenge_0019":  # SFT abstention leak -> unrecoverable
                r = {
                    **r,
                    "pred_raw": "Not enough info.\nFinal Answer: unknown",
                    "pred_extracted": "",
                    "is_correct": 0,
                }
        return r

    patched_df = pl.DataFrame([_patch_row(r) for r in df.iter_rows(named=True)], schema=df.schema)

    rep_no_cand = analyze_evals.analyze_eval_predictions(
        patched_df, n_resamples=300, bootstrap_seed=42
    )
    rep_with_cand = analyze_evals.analyze_eval_predictions(
        patched_df, candidates_df=cand_df, n_resamples=300, bootstrap_seed=42
    )

    # Primary pre-registered endpoint is bit-for-bit identical
    assert rep_with_cand["primary_near_ood"] == rep_no_cand["primary_near_ood"]
    assert rep_no_cand["parse_failure_sensitivity"]["option_text_matching_enabled"] is False
    sens = rep_with_cand["parse_failure_sensitivity"]
    assert sens["option_text_matching_enabled"] is True

    m3_arc = next(
        r
        for r in sens["by_benchmark_run"]
        if r["benchmark"] == "arc_challenge"
        and r["model_id"] == "m3"
        and r["seed"] == 42
        and r["loop_k"] == 1
    )
    assert m3_arc["parse_fail_count"] == 4
    assert m3_arc["buckets"]["exact_option_text"] == 1
    assert m3_arc["buckets"]["fuzzy_option_text"] == 1
    assert m3_arc["buckets"]["body_letter_fallback"] == 1
    assert m3_arc["buckets"]["sft_abstention_leak"] == 1
    assert m3_arc["recovered_correct"] == {
        "exact_option_text": 1,
        "fuzzy_option_text": 1,
        "body_letter_fallback": 1,
    }
    assert m3_arc["option_text_exact_acc"] == pytest.approx(m3_arc["strict_acc"] + 1 / 20)
    assert m3_arc["option_text_all_acc"] == pytest.approx(m3_arc["strict_acc"] + 3 / 20)

    # Secondary Near-OOD Gate 1 shifts downward as M3 recovers 1 (exact) / 3 (all) ARC-C items
    strict_g1 = rep_with_cand["primary_near_ood"]["gate1_m5_k3_minus_m3"]["point_pp"]
    exact_g1 = sens["near_ood_option_text_exact"]["gate1_m5_k3_minus_m3"]["point_pp"]
    all_g1 = sens["near_ood_option_text_all"]["gate1_m5_k3_minus_m3"]["point_pp"]
    assert all_g1 < exact_g1 < strict_g1

    # End-to-end CLI with --candidates-parquet renders both secondary Markdown sections
    pred_path = tmp_path / "eval_predictions.parquet"
    cand_path = tmp_path / "candidates.parquet"
    out_json = tmp_path / "summary.json"
    out_md = tmp_path / "summary.md"
    patched_df.write_parquet(pred_path)
    cand_df.write_parquet(cand_path)
    rc = analyze_evals.main(
        [
            "--predictions",
            str(pred_path),
            "--candidates-parquet",
            str(cand_path),
            "--output-json",
            str(out_json),
            "--output-markdown",
            str(out_md),
            "--no-evalscope",
            "--resamples",
            "300",
        ]
    )
    assert rc == 0
    md_text = out_md.read_text(encoding="utf-8")
    assert "Secondary Offline Sensitivity — Option-Text-Resolved Near-OOD" in md_text
    assert "Parse-Failure Mode Decomposition (Secondary Diagnostic)" in md_text
