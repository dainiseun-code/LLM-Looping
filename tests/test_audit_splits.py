"""End-to-end CPU tests for scripts/audit_splits.py with real local splitlint."""

from __future__ import annotations

import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import polars as pl

from llm_looping.config import (
    CANDIDATE_ITEMS_SCHEMA,
    STAGE2_COT_SCHEMA,
    STAGE2_NEUTRAL_SCHEMA,
    STAGE2_VAL_PROMPTS_SCHEMA,
)

AUDIT_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_splits.py"


def _resolve_or_stub_splitlint(tmp_path: Path) -> Path:
    """Use real `splitlint` when available locally; fall back to a portable stub on bare hosts."""
    on_path = shutil.which("splitlint")
    if on_path:
        return Path(on_path)
    sibling = (
        Path(__file__).resolve().parents[2] / "ideas" / "splitlint" / ".venv" / "bin" / "splitlint"
    )
    if sibling.exists():
        return sibling
    stub = tmp_path / "splitlint_stub.py"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "import polars as pl\n"
        "df = pl.read_parquet(sys.argv[2])\n"
        "out = Path(sys.argv[sys.argv.index('--json') + 1])\n"
        "t_by_s = {\n"
        "    s: set(df.filter(pl.col('split') == s)['table_id'].drop_nulls().to_list())\n"
        "    for s in df['split'].unique().to_list()\n"
        "}\n"
        "splits = list(t_by_s)\n"
        "viol = int(any(t_by_s[a] & t_by_s[b]\n"
        "    for i, a in enumerate(splits) for b in splits[i + 1:]))\n"
        "status = 'fail' if viol else 'pass'\n"
        "payload = {\n"
        "    'schema_version': '1.0',\n"
        "    'metadata': {'tool_version': '2.0.0-stub'},\n"
        "    'verdict': {'status': status, 'counts': {\n"
        "        'confirmed_violation': viol, 'potential_risk': 0,\n"
        "        'not_run': 0, 'passed': 1 - viol,\n"
        "    }},\n"
        "}\n"
        "out.write_text(json.dumps(payload), encoding='utf-8')\n"
        "raise SystemExit(1 if viol else 0)\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return stub


def _make_clean_stage2_artifacts(tmp_path: Path) -> dict[str, Path]:
    # 4 BoardgameQA train rows + 4 TabFact train rows (exact 50/50, clean caps, unique tables)
    cot_rows: list[dict[str, object]] = [
        {
            "item_id": "bgqa_Main-depth1_train_0",
            "split": "train",
            "benchmark": "boardgameqa",
            "subtask": "BoardgameQA-Main-depth1",
            "answer_type": "bgqa_tri",
            "question_body": "Facts:\nFact 1: dog sees cat.\nRules:\nRule 1: a.\nQuestion: q0?",
            "prompt_text": "Question:\nFacts:\nFact 1: dog sees cat.\n\nReasoning:\n",
            "completion_text": "Rule 1 applies.\nFinal Answer: proved",
            "y_true": "proved",
            "pred_extracted": "proved",
            "is_correct": 1,
            "proof_passed": 1,
            "attempt_index": 0,
            "prompt_tokens": 10,
            "completion_tokens": 6,
            "total_tokens": 16,
            "rule_depth": 1,
            "bgqa_subset": "BoardgameQA-Main-depth1",
            "table_id": None,
            "table_rows": None,
            "table_num_overlap": None,
        },
        {
            "item_id": "bgqa_Main-depth1_train_1",
            "split": "train",
            "benchmark": "boardgameqa",
            "subtask": "BoardgameQA-Main-depth1",
            "answer_type": "bgqa_tri",
            "question_body": "Facts:\nFact 1: bird sees fish.\nRules:\nRule 1: b.\nQuestion: q1?",
            "prompt_text": "Question:\nFacts:\nFact 1: bird sees fish.\n\nReasoning:\n",
            "completion_text": "Rule 1 refutes.\nFinal Answer: disproved",
            "y_true": "disproved",
            "pred_extracted": "disproved",
            "is_correct": 1,
            "proof_passed": 1,
            "attempt_index": 0,
            "prompt_tokens": 11,
            "completion_tokens": 5,
            "total_tokens": 16,
            "rule_depth": 1,
            "bgqa_subset": "BoardgameQA-Main-depth1",
            "table_id": None,
            "table_rows": None,
            "table_num_overlap": None,
        },
        {
            "item_id": "bgqa_Main-depth1_train_2",
            "split": "train",
            "benchmark": "boardgameqa",
            "subtask": "BoardgameQA-Main-depth1",
            "answer_type": "bgqa_tri",
            "question_body": "Facts:\nFact 1: fox sees owl.\nRules:\nRule 1: c.\nQuestion: q2?",
            "prompt_text": "Question:\nFacts:\nFact 1: fox sees owl.\n\nReasoning:\n",
            "completion_text": "Not enough info.\nFinal Answer: unknown",
            "y_true": "unknown",
            "pred_extracted": "unknown",
            "is_correct": 1,
            "proof_passed": 1,
            "attempt_index": 0,
            "prompt_tokens": 9,
            "completion_tokens": 7,
            "total_tokens": 16,
            "rule_depth": 1,
            "bgqa_subset": "BoardgameQA-Main-depth1",
            "table_id": None,
            "table_rows": None,
            "table_num_overlap": None,
        },
        {
            "item_id": "bgqa_Main-depth2_train_3",
            "split": "train",
            "benchmark": "boardgameqa",
            "subtask": "BoardgameQA-Main-depth2",
            "answer_type": "bgqa_tri",
            "question_body": "Facts:\nFact 1: wolf sees bear.\nRules:\nRule 1: d.\nQuestion: q3?",
            "prompt_text": "Question:\nFacts:\nFact 1: wolf sees bear.\n\nReasoning:\n",
            "completion_text": "Rule 1 proves.\nFinal Answer: proved",
            "y_true": "proved",
            "pred_extracted": "proved",
            "is_correct": 1,
            "proof_passed": 1,
            "attempt_index": 0,
            "prompt_tokens": 10,
            "completion_tokens": 6,
            "total_tokens": 16,
            "rule_depth": 2,
            "bgqa_subset": "BoardgameQA-Main-depth2",
            "table_id": None,
            "table_rows": None,
            "table_num_overlap": None,
        },
        {
            "item_id": "tabfact_train_0",
            "split": "train",
            "benchmark": "tabfact",
            "subtask": "train",
            "answer_type": "tabfact_bin",
            "question_body": "Table:\na | 10\n\nStatement: a is 10",
            "prompt_text": "Question:\nTable:\na | 10\n\nStatement: a is 10\n\nReasoning:\n",
            "completion_text": "Row says 10.\nFinal Answer: entailed",
            "y_true": "entailed",
            "pred_extracted": "entailed",
            "is_correct": 1,
            "proof_passed": None,
            "attempt_index": 0,
            "prompt_tokens": 8,
            "completion_tokens": 5,
            "total_tokens": 13,
            "rule_depth": None,
            "bgqa_subset": None,
            "table_id": "tr_table_1",
            "table_rows": 2,
            "table_num_overlap": 1.0,
        },
        {
            "item_id": "tabfact_train_1",
            "split": "train",
            "benchmark": "tabfact",
            "subtask": "train",
            "answer_type": "tabfact_bin",
            "question_body": "Table:\nb | 20\n\nStatement: b is 30",
            "prompt_text": "Question:\nTable:\nb | 20\n\nStatement: b is 30\n\nReasoning:\n",
            "completion_text": "Row says 20 not 30.\nFinal Answer: refuted",
            "y_true": "refuted",
            "pred_extracted": "refuted",
            "is_correct": 1,
            "proof_passed": None,
            "attempt_index": 0,
            "prompt_tokens": 8,
            "completion_tokens": 6,
            "total_tokens": 14,
            "rule_depth": None,
            "bgqa_subset": None,
            "table_id": "tr_table_2",
            "table_rows": 2,
            "table_num_overlap": 0.5,
        },
    ]
    cot_train_path = tmp_path / "stage2_cot_train.parquet"
    pl.DataFrame(cot_rows, schema=STAGE2_COT_SCHEMA).write_parquet(cot_train_path)

    val_rows: list[dict[str, object]] = [
        {
            "item_id": "bgqa_Main-depth1_valid_50",
            "split": "val",
            "benchmark": "boardgameqa",
            "subtask": "BoardgameQA-Main-depth1",
            "answer_type": "bgqa_tri",
            "question_body": "Facts:\nFact 1: lion sees zebra.\nRules:\nRule 1: v.\nQuestion: v0?",
            "y_true": "proved",
            "prompt_0shot_plain": "p0_v0",
            "prompt_fewshot_plain": "p3_v0",
            "rule_depth": 1,
            "bgqa_subset": "BoardgameQA-Main-depth1",
            "table_id": None,
            "table_rows": None,
            "gold_proof": "Rule 1.",
        },
        {
            "item_id": "tabfact_valid_50",
            "split": "val",
            "benchmark": "tabfact",
            "subtask": "valid",
            "answer_type": "tabfact_bin",
            "question_body": "Table:\nc | 40\n\nStatement: c is 40",
            "y_true": "entailed",
            "prompt_0shot_plain": "p0_v1",
            "prompt_fewshot_plain": "p3_v1",
            "rule_depth": None,
            "bgqa_subset": None,
            "table_id": "val_table_1",
            "table_rows": 2,
            "gold_proof": None,
        },
    ]
    val_path = tmp_path / "stage2_val_prompts.parquet"
    pl.DataFrame(val_rows, schema=STAGE2_VAL_PROMPTS_SCHEMA).write_parquet(val_path)

    test_rows: list[dict[str, object]] = [
        {
            "item_id": "bgqa_Main-depth1_test_0",
            "tier": "in_domain",
            "benchmark": "boardgameqa",
            "subtask": "BoardgameQA-Main-depth1",
            "answer_type": "bgqa_tri",
            "valid_choices": "",
            "question_body": "Facts:\nFact 1: shark sees whale.\nRules:\nRule 1: t.\nQuestion: t0?",
            "y_true": "disproved",
            "prompt_0shot_plain": "p0",
            "prompt_0shot_chat": "pc",
            "prompt_fewshot_plain": "pf",
            "fewshot_mode": "3shot",
            "tokens_0shot_plain": 10,
            "tokens_0shot_chat": 12,
            "tokens_fewshot_plain": 20,
            "rule_depth": 1,
            "bgqa_subset": "BoardgameQA-Main-depth1",
            "table_id": None,
            "table_rows": None,
            "mmlu_subject": None,
        },
        {
            "item_id": "tabfact_complex_test_0",
            "tier": "in_domain",
            "benchmark": "tabfact",
            "subtask": "test_complex",
            "answer_type": "tabfact_bin",
            "valid_choices": "",
            "question_body": "Table:\nd | 99\n\nStatement: d is 99",
            "y_true": "refuted",
            "prompt_0shot_plain": "p0",
            "prompt_0shot_chat": "pc",
            "prompt_fewshot_plain": "pf",
            "fewshot_mode": "3shot",
            "tokens_0shot_plain": 10,
            "tokens_0shot_chat": 12,
            "tokens_fewshot_plain": 20,
            "rule_depth": None,
            "bgqa_subset": None,
            "table_id": "test_table_1",
            "table_rows": 2,
            "mmlu_subject": None,
        },
        {
            "item_id": "gsm8k_test_0",
            "tier": "far_ood",
            "benchmark": "gsm8k",
            "subtask": "gsm8k",
            "answer_type": "numeric",
            "valid_choices": "",
            "question_body": (
                "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi"
            ),
            "y_true": "42",
            "prompt_0shot_plain": "p0",
            "prompt_0shot_chat": "pc",
            "prompt_fewshot_plain": "pf",
            "fewshot_mode": "3shot",
            "tokens_0shot_plain": 10,
            "tokens_0shot_chat": 12,
            "tokens_fewshot_plain": 20,
            "rule_depth": None,
            "bgqa_subset": None,
            "table_id": None,
            "table_rows": None,
            "mmlu_subject": None,
        },
    ]
    test_path = tmp_path / "stage1_candidate_items.parquet"
    pl.DataFrame(test_rows, schema=CANDIDATE_ITEMS_SCHEMA).write_parquet(test_path)

    stage1_audit_path = tmp_path / "stage1_prompt_length_audit.json"
    stage1_audit_path.write_text(
        json.dumps(
            {
                "exemplar_provenance": {
                    "boardgameqa": [
                        {"source_id": "bgqa_Main-depth1_valid_12", "table_id": None},
                    ],
                    "tabfact": [
                        {"source_id": "tabfact_valid_12371", "table_id": "exemplar_table_1"},
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    cot_summary_path = tmp_path / "stage2_cot_summary.json"
    cot_summary_path.write_text(
        json.dumps(
            {
                "boardgameqa": {
                    "proof_validation": {
                        "wrong_label_false_pass_rate": 0.05,
                        "swapped_rule_false_pass_rate": 0.02,
                        "passed": True,
                    }
                },
                "acceptance_rates": {
                    "boardgameqa": {"overall": {"candidates": 4, "pass1_rate": 1.0}},
                    "tabfact": {"overall": {"candidates": 2, "pass1_rate": 1.0}},
                },
            }
        ),
        encoding="utf-8",
    )

    neu_rows: list[dict[str, object]] = []
    for idx, row in enumerate(cot_rows):
        p_j = int(str(row["prompt_tokens"]))
        c_j = int(str(row["completion_tokens"]))
        neu_rows.append(
            {
                "item_id": f"neutral_train_{idx:05d}",
                "matched_cot_item_id": str(row["item_id"]),
                "source_doc_id": f"fw_doc_{idx}",
                "input_ids": list(range(1, p_j + c_j + 1)),
                "prompt_tokens": p_j,
                "completion_tokens": c_j,
                "total_tokens": p_j + c_j,
                "text": f"clean educational passage number {idx} about geology and astronomy",
            }
        )
    neutral_path = tmp_path / "stage2_neutral_train.parquet"
    pl.DataFrame(neu_rows, schema=STAGE2_NEUTRAL_SCHEMA).write_parquet(neutral_path)

    return {
        "cot_train": cot_train_path,
        "val": val_path,
        "test": test_path,
        "stage1_audit": stage1_audit_path,
        "cot_summary": cot_summary_path,
        "neutral": neutral_path,
    }


def test_audit_splits_clean_pass_and_evalscope_badge_compatibility(tmp_path: Path) -> None:
    paths = _make_clean_stage2_artifacts(tmp_path)
    splitlint_bin = _resolve_or_stub_splitlint(tmp_path)
    out_json = tmp_path / "splitlint_audit.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(AUDIT_SCRIPT),
            "--cot-train",
            str(paths["cot_train"]),
            "--val-parquet",
            str(paths["val"]),
            "--test-candidates",
            str(paths["test"]),
            "--stage1-audit-json",
            str(paths["stage1_audit"]),
            "--cot-summary-json",
            str(paths["cot_summary"]),
            "--neutral-train",
            str(paths["neutral"]),
            "--splitlint-bin",
            str(splitlint_bin),
            "--output-json",
            str(out_json),
            "--no-adversarial",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    report = json.loads(out_json.read_text(encoding="utf-8"))

    # Verify top-level evalscope consumer-contract projection
    assert report["schema_version"] == "1.0"
    assert isinstance(report["metadata"]["tool_version"], str)
    assert report["verdict"]["status"] in ("pass", "warn", "fail")
    assert report["verdict"]["counts"]["confirmed_violation"] == 0

    audit = report["llm_looping_audit"]
    assert audit["all_hard_gates_passed"] is True
    assert audit["split_isolation"]["passed"] is True
    assert audit["split_isolation"]["exemplar_provenance_provided"] is True
    assert audit["stage2_caps_and_telemetry"]["passed"] is True
    assert (
        audit["stage2_caps_and_telemetry"]["tabfact"]["table_number_overlap"]["mean_overlap"]
        == 0.75
    )
    assert audit["boardgameqa_proof_validation"]["passed"] is True
    assert audit["rejection_sampling_acceptance_rates"]["boardgameqa"]["overall"]["candidates"] == 4
    assert audit["neutral_token_parity"]["passed"] is True
    assert audit["neutral_13gram_decontamination"]["passed"] is True


def test_audit_splits_fails_on_exemplar_leak_and_13gram_contamination(tmp_path: Path) -> None:
    paths = _make_clean_stage2_artifacts(tmp_path)
    splitlint_bin = _resolve_or_stub_splitlint(tmp_path)

    # Inject Stage 1 exemplar item_id into val and 13-gram GSM8K overlap into neutral text
    val_df = pl.read_parquet(paths["val"]).with_columns(
        pl.when(pl.col("benchmark") == "boardgameqa")
        .then(pl.lit("bgqa_Main-depth1_valid_12"))
        .otherwise(pl.col("item_id"))
        .alias("item_id")
    )
    val_df.write_parquet(paths["val"])

    neu_df = pl.read_parquet(paths["neutral"]).with_columns(
        pl.when(pl.col("item_id") == "neutral_train_00000")
        .then(
            pl.lit("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi extra")
        )
        .otherwise(pl.col("text"))
        .alias("text")
    )
    neu_df.write_parquet(paths["neutral"])

    out_json = tmp_path / "splitlint_audit_fail.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(AUDIT_SCRIPT),
            "--cot-train",
            str(paths["cot_train"]),
            "--val-parquet",
            str(paths["val"]),
            "--test-candidates",
            str(paths["test"]),
            "--stage1-audit-json",
            str(paths["stage1_audit"]),
            "--neutral-train",
            str(paths["neutral"]),
            "--splitlint-bin",
            str(splitlint_bin),
            "--output-json",
            str(out_json),
            "--no-adversarial",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    report = json.loads(out_json.read_text(encoding="utf-8"))
    audit = report["llm_looping_audit"]
    assert audit["all_hard_gates_passed"] is False
    assert audit["split_isolation"]["passed"] is False
    assert audit["split_isolation"]["overlaps"]["exemplar_id_in_val"] == 1
    assert audit["neutral_13gram_decontamination"]["passed"] is False
    assert audit["neutral_13gram_decontamination"]["contaminated_count"] == 1


def test_audit_splits_fails_on_table_id_overlap_across_splits(tmp_path: Path) -> None:
    paths = _make_clean_stage2_artifacts(tmp_path)
    splitlint_bin = _resolve_or_stub_splitlint(tmp_path)
    # Leak test_table_1 into train -> both splitlint entity_overlap AND isolation must fail!
    train_df = pl.read_parquet(paths["cot_train"]).with_columns(
        pl.when(pl.col("item_id") == "tabfact_train_0")
        .then(pl.lit("test_table_1"))
        .otherwise(pl.col("table_id"))
        .alias("table_id")
    )
    train_df.write_parquet(paths["cot_train"])

    out_json = tmp_path / "splitlint_audit_table_leak.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(AUDIT_SCRIPT),
            "--cot-train",
            str(paths["cot_train"]),
            "--val-parquet",
            str(paths["val"]),
            "--test-candidates",
            str(paths["test"]),
            "--stage1-audit-json",
            str(paths["stage1_audit"]),
            "--splitlint-bin",
            str(splitlint_bin),
            "--output-json",
            str(out_json),
            "--no-adversarial",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["verdict"]["counts"]["confirmed_violation"] >= 1
    assert report["llm_looping_audit"]["split_isolation"]["overlaps"]["table_id_train_test"] == 1
    assert report["llm_looping_audit"]["all_hard_gates_passed"] is False


def test_audit_splits_fails_non_vacuous_tabfact_cap_and_neutral_val_doc_overlap(
    tmp_path: Path,
) -> None:
    paths = _make_clean_stage2_artifacts(tmp_path)
    splitlint_bin = _resolve_or_stub_splitlint(tmp_path)
    # Drop all BoardgameQA train rows -> 0 BGQA, 2 TabFact must FAIL total_le_boardgameqa!
    tf_only = pl.read_parquet(paths["cot_train"]).filter(pl.col("benchmark") == "tabfact")
    tf_only.write_parquet(paths["cot_train"])

    # Create neutral_val sharing source_doc_id `fw_doc_0` with neutral_train -> must FAIL!
    neu_val = pl.DataFrame(
        [
            {
                "item_id": "neutral_val_00000",
                "matched_cot_item_id": "bgqa_Main-depth1_valid_50",
                "source_doc_id": "fw_doc_0",
                "input_ids": [1, 2, 3, 4, 5, 6],
                "prompt_tokens": 3,
                "completion_tokens": 3,
                "total_tokens": 6,
                "text": "clean validation passage without test overlap",
            }
        ],
        schema=STAGE2_NEUTRAL_SCHEMA,
    )
    neu_val_path = tmp_path / "stage2_neutral_val.parquet"
    neu_val.write_parquet(neu_val_path)

    out_json = tmp_path / "splitlint_audit_caps_neu_val.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(AUDIT_SCRIPT),
            "--cot-train",
            str(paths["cot_train"]),
            "--val-parquet",
            str(paths["val"]),
            "--test-candidates",
            str(paths["test"]),
            "--stage1-audit-json",
            str(paths["stage1_audit"]),
            "--neutral-train",
            str(paths["neutral"]),
            "--neutral-val",
            str(neu_val_path),
            "--splitlint-bin",
            str(splitlint_bin),
            "--output-json",
            str(out_json),
            "--no-adversarial",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    report = json.loads(out_json.read_text(encoding="utf-8"))
    audit = report["llm_looping_audit"]
    assert audit["stage2_caps_and_telemetry"]["tabfact"]["total_le_boardgameqa"] is False
    assert audit["stage2_caps_and_telemetry"]["passed"] is False
    assert audit["neutral_val_audit"]["train_val_source_doc_overlap"] == 1
    assert audit["neutral_val_audit"]["passed"] is False
    assert audit["all_hard_gates_passed"] is False
