"""Unit tests for offline deterministic lenient re-scoring sensitivity analysis."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import polars as pl


def _load_rescore_script() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "rescore_lenient_sensitivity.py"
    spec = importlib.util.spec_from_file_location("rescore_lenient_sensitivity", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rescore_lenient_sensitivity"] = mod
    spec.loader.exec_module(mod)
    return mod


rescore = _load_rescore_script()


def _mcq_meta() -> object:
    return rescore.CandidateMeta(
        answer_type="mcq_letter",
        valid_choices=("A", "B", "C", "D"),
        choices={"A": "Oil", "B": "Coal", "C": "Trees", "D": "Natural gas"},
    )


def test_never_alters_strict_parsed_answer() -> None:
    out = rescore.extract_lenient_answer(
        "Reasoning...\nThe answer is (C).\nFinal Answer: A",
        strict_extracted="A",
        gen_tokens=20,
        meta=_mcq_meta(),
    )
    assert out.rule == "strict"
    assert out.extracted == "A"


def test_mcq_final_answer_option_text_and_abstention_blocking() -> None:
    meta = _mcq_meta()
    exact = rescore.extract_lenient_answer(
        "Trees regenerate.\nFinal Answer: trees",
        strict_extracted="",
        gen_tokens=30,
        meta=meta,
    )
    assert exact.rule == "option_text_exact"
    assert exact.extracted == "C"

    abstain = rescore.extract_lenient_answer(
        "We do not have enough info.\nFinal Answer: unknown",
        strict_extracted="",
        gen_tokens=30,
        meta=meta,
    )
    assert abstain.rule == "unrecoverable_sft_abstention"
    assert abstain.extracted == ""


def test_prose_mcq_clips_hallucinated_followup_and_rejects_lowercase_article() -> None:
    meta = _mcq_meta()
    # Hallucinated second question after \nQuestion: must be ignored.
    hallucinated = rescore.extract_lenient_answer(
        "Trees are renewable. So the answer is (C).\nQuestion: Pick a letter.\nA: (A)",
        strict_extracted="",
        gen_tokens=50,
        meta=meta,
    )
    assert hallucinated.rule == "prose_mcq_letter"
    assert hallucinated.extracted == "C"

    # Lowercase article "a" or "A renewable..." must NOT match option A.
    article = rescore.extract_lenient_answer(
        "Answer: A renewable resource grows back over time.",
        strict_extracted="",
        gen_tokens=25,
        meta=meta,
    )
    assert article.extracted == ""


def test_prose_gsm8k_hash_and_answer_cue_and_abstention_rejection() -> None:
    num_meta = rescore.CandidateMeta(answer_type="numeric", valid_choices=None, choices={})

    hashed = rescore.extract_lenient_answer(
        "Total is 60 + 180 + 126 = 366.\n#### 366\nThe answer is: 366",
        strict_extracted="",
        gen_tokens=40,
        meta=num_meta,
    )
    assert hashed.rule == "prose_gsm8k_hash"
    assert hashed.extracted == "366"

    cue = rescore.extract_lenient_answer(
        "She has 1 + 0.5 = 1.5 bolts.\nAnswer: 1.5",
        strict_extracted="",
        gen_tokens=30,
        meta=num_meta,
    )
    assert cue.rule == "prose_answer_cue"
    assert cue.extracted == "1.5"

    abstain = rescore.extract_lenient_answer(
        "Final Answer: not possible",
        strict_extracted="",
        gen_tokens=30,
        meta=num_meta,
    )
    assert abstain.rule == "unrecoverable_sft_abstention"
    assert abstain.extracted == ""


def test_prose_bool_rejects_negation_and_tracks_tabfact_synonyms_separately() -> None:
    tf_meta = rescore.CandidateMeta(answer_type="bool_tf", valid_choices=None, choices={})
    negated = rescore.extract_lenient_answer(
        "The answer is not true.",
        strict_extracted="",
        gen_tokens=12,
        meta=tf_meta,
    )
    assert negated.extracted == ""

    clean_tf = rescore.extract_lenient_answer(
        "False or True evaluates to True. So the answer is True.",
        strict_extracted="",
        gen_tokens=18,
        meta=tf_meta,
    )
    assert clean_tf.rule == "prose_answer_cue"
    assert clean_tf.extracted == "True"

    tab_meta = rescore.CandidateMeta(answer_type="tabfact_bin", valid_choices=None, choices={})
    exact_tab = rescore.extract_lenient_answer(
        "The table confirms it. Therefore the statement is entailed.",
        strict_extracted="",
        gen_tokens=20,
        meta=tab_meta,
    )
    assert exact_tab.rule == "prose_statement_cue"
    assert exact_tab.extracted == "entailed"

    syn_tab = rescore.extract_lenient_answer(
        "The statement is true.",
        strict_extracted="",
        gen_tokens=8,
        meta=tab_meta,
    )
    assert syn_tab.extracted == ""
    assert syn_tab.synonym_extracted == "entailed"
    assert syn_tab.synonym_rule == "tabfact_true_false_synonym"


def test_end_to_end_rescore_preserves_strict_and_formats_markdown() -> None:
    candidates_df = pl.DataFrame(
        {
            "item_id": ["arc_1", "gsm_1"],
            "answer_type": ["mcq_letter", "numeric"],
            "valid_choices": ["A,B,C,D", ""],
            "question_body": [
                "Which is renewable?\n(A) Oil\n(B) Coal\n(C) Trees\n(D) Gas",
                "What is 2 + 2?",
            ],
        }
    )
    eval_df = pl.DataFrame(
        {
            "item_id": ["arc_1", "gsm_1"],
            "tier": ["near_ood", "far_ood"],
            "benchmark": ["arc_challenge", "gsm8k"],
            "subtask": ["arc_challenge", "gsm8k"],
            "model_id": ["m2", "m2"],
            "seed": [42, 42],
            "prompt_mode": ["0shot", "0shot"],
            "loop_k": [1, 1],
            "y_true": ["C", "4"],
            "pred_raw": ["Therefore, the answer is (C).", "2 + 2 = 4.\n#### 4"],
            "pred_extracted": ["", ""],
            "is_correct": [0, 0],
            "gen_tokens": [12, 10],
        }
    )
    scored, summary = rescore.rescore_predictions_lenient(
        eval_df,
        candidates_df,
        locked_only=False,
        n_resamples=200,
    )
    assert scored["strict_is_correct"].to_list() == [0, 0]
    assert scored["lenient_is_correct"].to_list() == [1, 1]
    assert summary["runs"][0]["recovered_correct"] == 2
    md = rescore.format_lenient_report_markdown(summary)
    assert "Secondary Sensitivity Report" in md
    assert "0.00→100.00" in md


def test_rejects_numbered_followup_enumeration_and_oscillating_truncated_loops() -> None:
    meta = _mcq_meta()
    numbered = rescore.extract_lenient_answer(
        "Answer: Option C\nQuestion 2.\nPick another.\nAnswer: Option A",
        strict_extracted="",
        gen_tokens=60,
        meta=meta,
    )
    assert numbered.extracted == "C"

    enumerated = rescore.extract_lenient_answer(
        "(A) Answer: option A\n(B) Answer: option B\n(C) Answer: option C\n(D) Answer: option D\n",
        strict_extracted="",
        gen_tokens=40,
        meta=meta,
    )
    assert enumerated.extracted == ""

    tab_meta = rescore.CandidateMeta(answer_type="tabfact_bin", valid_choices=None, choices={})
    oscillating = rescore.extract_lenient_answer(
        "The statement is entailed.\nThe statement is refuted.\nThe statement is entailed.",
        strict_extracted="",
        gen_tokens=1024,
        meta=tab_meta,
    )
    assert oscillating.extracted == ""
    assert oscillating.rule == "unrecoverable_trunc_1024"


def test_cli_main_writes_summary_markdown_and_parquet(tmp_path: Path) -> None:
    cand_path = tmp_path / "cand.parquet"
    pred_path = tmp_path / "pred.parquet"
    out_dir = tmp_path / "out"
    pl.DataFrame(
        {
            "item_id": ["arc_1"],
            "answer_type": ["mcq_letter"],
            "valid_choices": ["A,B,C,D"],
            "question_body": ["Which is renewable?\n(A) Oil\n(B) Coal\n(C) Trees\n(D) Gas"],
        }
    ).write_parquet(cand_path)
    pl.DataFrame(
        {
            "item_id": ["arc_1"],
            "tier": ["near_ood"],
            "benchmark": ["arc_challenge"],
            "subtask": ["arc_challenge"],
            "model_id": ["m5"],
            "seed": [42],
            "prompt_mode": ["0shot"],
            "loop_k": [3],
            "y_true": ["C"],
            "pred_raw": ["Trees grow back.\nFinal Answer: trees"],
            "pred_extracted": [""],
            "is_correct": [0],
            "gen_tokens": [15],
        }
    ).write_parquet(pred_path)
    rc = rescore.main(
        [
            "--predictions",
            str(pred_path),
            "--candidates",
            str(cand_path),
            "--output-dir",
            str(out_dir),
            "--n-resamples",
            "100",
        ]
    )
    assert rc == 0
    assert (out_dir / "lenient_sensitivity_summary.json").is_file()
    assert (out_dir / "lenient_sensitivity_report.md").is_file()
    assert (out_dir / "lenient_predictions.parquet").is_file()


def test_multi_seed_m4_averaged_in_gate2_and_0shot_interaction_and_dynamic_headers() -> None:
    """Ensure multi-seed M4 (Seeds 42 & 137) is averaged in Gate 2, 0-shot 2x2, and headings."""
    candidates_df = pl.DataFrame(
        {
            "item_id": ["bbh_1", "arc_1"],
            "answer_type": ["bool_tf", "mcq_letter"],
            "valid_choices": ["", "A,B,C,D"],
            "question_body": [
                "Evaluate True and True.",
                "Which is renewable?\n(A) Oil\n(B) Coal\n(C) Trees\n(D) Gas",
            ],
        }
    )

    rows: list[dict[str, object]] = []

    def _add(model_id: str, seed: int, mode: str, k: int, bbh_ok: int, arc_ok: int) -> None:
        for item_id, bench, y_true, ok in (
            ("bbh_1", "bbh", "True", bbh_ok),
            ("arc_1", "arc_challenge", "C", arc_ok),
        ):
            is_base_0shot = mode == "0shot" and model_id in ("m2", "m4")
            ans = y_true if ok else ("False" if bench == "bbh" else "A")
            raw = f"The answer is {ans}." if is_base_0shot else f"Final Answer: {ans}"
            strict_ext = "" if is_base_0shot else ans
            rows.append(
                {
                    "item_id": item_id,
                    "tier": "near_ood",
                    "benchmark": bench,
                    "subtask": bench,
                    "model_id": model_id,
                    "seed": seed,
                    "prompt_mode": mode,
                    "loop_k": k,
                    "y_true": y_true,
                    "pred_raw": raw,
                    "pred_extracted": strict_ext,
                    "is_correct": 0 if strict_ext == "" else ok,
                    "gen_tokens": 12,
                }
            )

    _add("m2", 42, "0shot", 1, 0, 0)
    for s in (42, 137):
        _add("m3", s, "0shot", 1, 1, 0)
        _add("m5", s, "0shot", 1, 1, 0)
        _add("m5", s, "0shot", 3, 1, 1)
    # M4 3shot: s42 has +50pp loop gain (0/2 -> 1/2), s137 has 0pp (1/2 -> 1/2) -> mean +25pp
    _add("m4", 42, "3shot", 1, 0, 0)
    _add("m4", 42, "3shot", 3, 1, 0)
    _add("m4", 137, "3shot", 1, 1, 0)
    _add("m4", 137, "3shot", 3, 1, 0)
    # M4 0shot k=3: Seed 42 recovers 1/2 (50%), Seed 137 recovers 0/2 (0%) -> lenient mean 25%
    _add("m4", 42, "0shot", 3, 1, 0)
    _add("m4", 137, "0shot", 3, 0, 0)

    eval_df = pl.DataFrame(rows)
    _, summary = rescore.rescore_predictions_lenient(
        eval_df,
        candidates_df,
        locked_only=False,
        n_resamples=200,
    )
    lenient_c = summary["near_ood_contrasts"]["lenient"]
    assert lenient_c["m4_k3_minus_m4_k1_3shot"]["point_pp"] == 25.0
    assert lenient_c["gate2_loop_scaling_contrast"]["point_pp"] == 25.0
    assert lenient_c["secondary_0shot_2x2_interaction"]["m4_0shot_seeds"] == [42, 137]
    # (M5(3)=100% - M4_0shot(3)=25%) - (M3=50% - M2_0shot=0%) = 75% - 50% = +25 pp
    assert lenient_c["secondary_0shot_2x2_interaction"]["point_pp"] == 25.0

    md = rescore.format_lenient_report_markdown(summary)
    assert "(All 13 Runs)" in md
    assert "`26`-row `eval_predictions.parquet`" in md
    assert "All 19 Runs" not in md
    assert "110,409" not in md
