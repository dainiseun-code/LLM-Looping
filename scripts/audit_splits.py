#!/usr/bin/env python3
"""Pre-training Stage 2 split hygiene audit wired to `splitlint`.

Runs `splitlint` on combined in-domain `train / val / test` tables, verifies strict
0-overlap isolation across `train / val / test` and logged Stage 1 validation exemplars
(`item_id`, `question_body`, `table_id`), validates Stage 2 cap & `"unknown"` parity
invariants, embeds rejection-sampling acceptance-rate shift, within-item BoardgameQA
proof-validation, and read-only TabFact table-number overlap telemetry, checks M4 neutral
train/val supervised-token parity, doc disjointness, and 13-gram test decontamination,
and exports an `evalscope`-compatible `splitlint_audit.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import polars as pl

from llm_looping.config import (
    DECONTAM_NGRAM_N,
    STAGE2_BGQA_CELL_CAP,
    STAGE2_TABFACT_CLASS_CAP,
    STAGE2_TABFACT_MAX_PER_TABLE,
)
from llm_looping.data.cot_gen import atomic_write_json, summarize_tabfact_num_overlap
from llm_looping.data.neutral_match import (
    check_ngram_decontamination,
    verify_neutral_token_parity,
)

_COMBINED_SCHEMA: dict[str, pl.DataType] = {
    "split": pl.Utf8(),
    "item_id": pl.Utf8(),
    "benchmark": pl.Utf8(),
    "subtask": pl.Utf8(),
    "question_body": pl.Utf8(),
    "y_true": pl.Utf8(),
    "rule_depth": pl.Int64(),
    "bgqa_subset": pl.Utf8(),
    "table_id": pl.Utf8(),
    "table_rows": pl.Int64(),
}


def _resolve_splitlint_bin(explicit: Path | None = None) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Configured splitlint binary does not exist: {explicit}")
        return explicit
    on_path = shutil.which("splitlint")
    if on_path:
        return Path(on_path)
    repo_root = Path(__file__).resolve().parents[1]
    sibling = repo_root.parent / "ideas" / "splitlint" / ".venv" / "bin" / "splitlint"
    if sibling.exists():
        return sibling
    raise FileNotFoundError(
        "Could not locate `splitlint` CLI binary on PATH or in sibling `ideas/splitlint/.venv`. "
        "Pass `--splitlint-bin /path/to/splitlint` or install `splitlint`."
    )


def _extract_exemplar_provenance(stage1_audit_json: Path | None) -> tuple[set[str], set[str]]:
    """Extract logged Stage 1 exemplar source_ids and non-null table_ids."""
    if stage1_audit_json is None or not stage1_audit_json.exists():
        return set(), set()
    payload = json.loads(stage1_audit_json.read_text(encoding="utf-8"))
    prov = payload.get("exemplar_provenance", {})
    source_ids: set[str] = set()
    table_ids: set[str] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, list):
            for entry in node:
                _walk(entry)
        elif isinstance(node, dict):
            if "source_id" in node and node["source_id"]:
                source_ids.add(str(node["source_id"]))
            if "table_id" in node and node["table_id"]:
                table_ids.add(str(node["table_id"]))
            for val in node.values():
                if isinstance(val, (dict, list)):
                    _walk(val)

    _walk(prov)
    return source_ids, table_ids


def _normalize_split_frame(df: pl.DataFrame, split_name: str) -> pl.DataFrame:
    cols: dict[str, pl.Series] = {}
    for col_name, dtype in _COMBINED_SCHEMA.items():
        if col_name == "split":
            cols[col_name] = pl.Series("split", [split_name] * df.height, dtype=pl.Utf8())
        elif col_name in df.columns:
            cols[col_name] = df[col_name].cast(dtype)
        else:
            cols[col_name] = pl.Series(col_name, [None] * df.height, dtype=dtype)
    return pl.DataFrame(cols, schema=_COMBINED_SCHEMA)


def _non_empty_set(df: pl.DataFrame, col: str) -> set[str]:
    if col not in df.columns or df.height == 0:
        return set()
    return {str(v).strip() for v in df[col].drop_nulls().to_list() if str(v).strip()}


def _within_split_duplicate_count(df: pl.DataFrame, col: str) -> int:
    if col not in df.columns or df.height == 0:
        return 0
    vals = [str(v).strip() for v in df[col].drop_nulls().to_list() if str(v).strip()]
    return len(vals) - len(set(vals))


def _check_split_isolation(
    *,
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    all_test_df: pl.DataFrame,
    exemplar_source_ids: set[str],
    exemplar_table_ids: set[str],
    exemplar_provenance_provided: bool,
) -> dict[str, Any]:
    tr_ids, va_ids, te_ids = (
        _non_empty_set(train_df, "item_id"),
        _non_empty_set(val_df, "item_id"),
        _non_empty_set(all_test_df, "item_id"),
    )
    tr_qs, va_qs, te_qs = (
        _non_empty_set(train_df, "question_body"),
        _non_empty_set(val_df, "question_body"),
        _non_empty_set(all_test_df, "question_body"),
    )
    tr_tids, va_tids, te_tids = (
        _non_empty_set(train_df, "table_id"),
        _non_empty_set(val_df, "table_id"),
        _non_empty_set(all_test_df, "table_id"),
    )

    counts = {
        "item_id_train_val": len(tr_ids & va_ids),
        "item_id_train_test": len(tr_ids & te_ids),
        "item_id_val_test": len(va_ids & te_ids),
        "question_body_train_val": len(tr_qs & va_qs),
        "question_body_train_test": len(tr_qs & te_qs),
        "question_body_val_test": len(va_qs & te_qs),
        "within_train_duplicate_question_bodies": _within_split_duplicate_count(
            train_df, "question_body"
        ),
        "table_id_train_val": len(tr_tids & va_tids),
        "table_id_train_test": len(tr_tids & te_tids),
        "table_id_val_test": len(va_tids & te_tids),
        "exemplar_id_in_train": len(tr_ids & exemplar_source_ids),
        "exemplar_id_in_val": len(va_ids & exemplar_source_ids),
        "exemplar_id_in_test": len(te_ids & exemplar_source_ids),
        "exemplar_table_in_train": len(tr_tids & exemplar_table_ids),
        "exemplar_table_in_val": len(va_tids & exemplar_table_ids),
        "exemplar_table_in_test": len(te_tids & exemplar_table_ids),
    }
    return {
        "overlaps": counts,
        "exemplar_provenance_provided": exemplar_provenance_provided,
        "exemplar_ids_checked": len(exemplar_source_ids),
        "exemplar_tables_checked": len(exemplar_table_ids),
        "passed": all(v == 0 for v in counts.values()),
    }


def _check_stage2_caps_and_telemetry(
    train_df: pl.DataFrame,
    *,
    bgqa_cell_cap: int = STAGE2_BGQA_CELL_CAP,
    tabfact_class_cap: int = STAGE2_TABFACT_CLASS_CAP,
    tabfact_max_per_table: int = STAGE2_TABFACT_MAX_PER_TABLE,
) -> dict[str, Any]:
    bgqa = train_df.filter(pl.col("benchmark") == "boardgameqa")
    tf = train_df.filter(pl.col("benchmark") == "tabfact")

    cell_counts: dict[tuple[int, str, str], int] = defaultdict(int)
    subsets: set[tuple[int, str]] = set()
    for row in bgqa.iter_rows(named=True):
        depth = int(row["rule_depth"])
        subset = str(row["bgqa_subset"])
        label = str(row["y_true"])
        cell_counts[(depth, subset, label)] += 1
        subsets.add((depth, subset))

    max_bgqa_cell = max(cell_counts.values(), default=0)
    unknown_parity_violations: list[dict[str, Any]] = []
    for depth, subset in sorted(subsets):
        n_p = cell_counts.get((depth, subset, "proved"), 0)
        n_d = cell_counts.get((depth, subset, "disproved"), 0)
        n_u = cell_counts.get((depth, subset, "unknown"), 0)
        max_allowed_u = min(bgqa_cell_cap, math.ceil(0.5 * (n_p + n_d)))
        if n_u > max_allowed_u:
            unknown_parity_violations.append(
                {
                    "rule_depth": depth,
                    "bgqa_subset": subset,
                    "proved": n_p,
                    "disproved": n_d,
                    "unknown": n_u,
                    "max_allowed_unknown": max_allowed_u,
                }
            )

    bgqa_label_counts = {
        str(r["y_true"]): int(r["n"])
        for r in bgqa.group_by("y_true").agg(pl.len().alias("n")).iter_rows(named=True)
    }
    bgqa_unknown_share = bgqa_label_counts.get("unknown", 0) / bgqa.height if bgqa.height else 0.0

    tf_label_counts = {
        str(r["y_true"]): int(r["n"])
        for r in tf.group_by("y_true").agg(pl.len().alias("n")).iter_rows(named=True)
    }
    max_tf_class = max(tf_label_counts.values(), default=0)
    if tf.height > 0:
        tf_table_max = max(
            int(r["n"])
            for r in tf.group_by("table_id").agg(pl.len().alias("n")).iter_rows(named=True)
        )
    else:
        tf_table_max = 0

    tf_le_bgqa = tf.height <= bgqa.height
    num_overlap_telemetry = summarize_tabfact_num_overlap(train_df)

    caps_passed = (
        max_bgqa_cell <= bgqa_cell_cap
        and len(unknown_parity_violations) == 0
        and max_tf_class <= tabfact_class_cap
        and tf_table_max <= tabfact_max_per_table
        and tf_le_bgqa
    )
    return {
        "boardgameqa": {
            "total_kept": bgqa.height,
            "label_counts": bgqa_label_counts,
            "unknown_share": bgqa_unknown_share,
            "max_cell_count": max_bgqa_cell,
            "cell_cap": bgqa_cell_cap,
            "unknown_parity_violations": unknown_parity_violations,
        },
        "tabfact": {
            "total_kept": tf.height,
            "label_counts": tf_label_counts,
            "max_class_count": max_tf_class,
            "class_cap": tabfact_class_cap,
            "max_per_table_id": tf_table_max,
            "max_per_table_cap": tabfact_max_per_table,
            "total_le_boardgameqa": tf_le_bgqa,
            "table_number_overlap": num_overlap_telemetry,
        },
        "passed": caps_passed,
    }


def _run_splitlint_cli(
    combined_df: pl.DataFrame,
    *,
    splitlint_bin: Path,
    output_html: Path | None = None,
    no_adversarial: bool = False,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="llm-looping-splitlint-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        combined_parquet = tmp_path / "combined_splits.parquet"
        splitlint_json = tmp_path / "splitlint_raw.json"
        combined_df.write_parquet(combined_parquet)

        cmd = [
            str(splitlint_bin),
            "audit",
            str(combined_parquet),
            "--split-col",
            "split",
            "--target-col",
            "y_true",
            "--entity-col",
            "table_id",
            "--entity-col",
            "question_body",
            "--exclude-col",
            "item_id",
            "--json",
            str(splitlint_json),
        ]
        if output_html is not None:
            output_html.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--html", str(output_html)])
        if no_adversarial:
            cmd.append("--no-adversarial")

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode not in (0, 1) or not splitlint_json.exists():
            raise RuntimeError(
                f"splitlint failed (exit={proc.returncode}): {proc.stderr.strip() or proc.stdout}"
            )
        report: dict[str, Any] = json.loads(splitlint_json.read_text(encoding="utf-8"))
        return report


def run_split_audit(
    *,
    cot_train_parquet: Path,
    val_parquet: Path,
    test_candidates_parquet: Path,
    output_json: Path,
    stage1_audit_json: Path | None = None,
    cot_summary_json: Path | None = None,
    cot_val_parquet: Path | None = None,
    neutral_train_parquet: Path | None = None,
    neutral_val_parquet: Path | None = None,
    output_html: Path | None = None,
    splitlint_bin: Path | None = None,
    no_adversarial: bool = False,
    decontam_ngram_n: int = DECONTAM_NGRAM_N,
) -> dict[str, Any]:
    """Execute full Stage 2 splitlint + LLM-Looping hygiene audit and write `output_json`."""
    train_df = pl.read_parquet(cot_train_parquet)
    val_df = pl.read_parquet(val_parquet)
    all_test_df = pl.read_parquet(test_candidates_parquet)
    in_domain_test_df = all_test_df.filter(pl.col("benchmark").is_in(["boardgameqa", "tabfact"]))

    combined = pl.concat(
        [
            _normalize_split_frame(train_df, "train"),
            _normalize_split_frame(val_df, "val"),
            _normalize_split_frame(in_domain_test_df, "test"),
        ],
        how="vertical",
    )

    resolved_bin = _resolve_splitlint_bin(splitlint_bin)
    report = _run_splitlint_cli(
        combined,
        splitlint_bin=resolved_bin,
        output_html=output_html,
        no_adversarial=no_adversarial,
    )

    ex_ids, ex_tables = _extract_exemplar_provenance(stage1_audit_json)
    isolation = _check_split_isolation(
        train_df=train_df,
        val_df=val_df,
        all_test_df=all_test_df,
        exemplar_source_ids=ex_ids,
        exemplar_table_ids=ex_tables,
        exemplar_provenance_provided=stage1_audit_json is not None and stage1_audit_json.exists(),
    )
    caps_report = _check_stage2_caps_and_telemetry(train_df)

    proof_validation: dict[str, Any] | None = None
    acceptance_rates: dict[str, Any] | None = None
    if cot_summary_json is not None and cot_summary_json.exists():
        summary_data = json.loads(cot_summary_json.read_text(encoding="utf-8"))
        proof_validation = summary_data.get("boardgameqa", {}).get("proof_validation")
        acceptance_rates = summary_data.get("acceptance_rates")

    all_test_texts = [str(q) for q in all_test_df["question_body"].to_list()]
    neutral_parity: dict[str, Any] | None = None
    decontam_dict: dict[str, Any] | None = None
    train_neutral_docs: set[str] = set()
    if neutral_train_parquet is not None:
        neutral_df = pl.read_parquet(neutral_train_parquet)
        train_neutral_docs = _non_empty_set(neutral_df, "source_doc_id")
        neutral_parity = verify_neutral_token_parity(train_df, neutral_df, raise_on_error=False)
        decontam_rep = check_ngram_decontamination(
            [str(t) for t in neutral_df["text"].to_list()],
            all_test_texts,
            n=decontam_ngram_n,
        )
        decontam_dict = decontam_rep.to_dict()

    neutral_val_audit: dict[str, Any] | None = None
    if neutral_val_parquet is not None:
        neu_val_df = pl.read_parquet(neutral_val_parquet)
        val_neutral_docs = _non_empty_set(neu_val_df, "source_doc_id")
        doc_overlap = len(train_neutral_docs & val_neutral_docs)
        val_decontam = check_ngram_decontamination(
            [str(t) for t in neu_val_df["text"].to_list()],
            all_test_texts,
            n=decontam_ngram_n,
        ).to_dict()
        val_parity: dict[str, Any] | None = None
        if cot_val_parquet is not None and cot_val_parquet.exists():
            val_parity = verify_neutral_token_parity(
                pl.read_parquet(cot_val_parquet), neu_val_df, raise_on_error=False
            )
        neutral_val_audit = {
            "train_val_source_doc_overlap": doc_overlap,
            "decontamination": val_decontam,
            "token_parity": val_parity,
            "passed": (
                doc_overlap == 0
                and bool(val_decontam["passed"])
                and (val_parity is None or bool(val_parity["passed"]))
            ),
        }

    verdict_counts = report.get("verdict", {}).get("counts", {})
    splitlint_confirmed = int(verdict_counts.get("confirmed_violation", 0))

    all_hard_gates_passed = (
        splitlint_confirmed == 0
        and bool(isolation["passed"])
        and bool(caps_report["passed"])
        and (neutral_parity is None or bool(neutral_parity["passed"]))
        and (decontam_dict is None or bool(decontam_dict["passed"]))
        and (neutral_val_audit is None or bool(neutral_val_audit["passed"]))
    )

    # Preserve top-level evalscope-compatible splitlint badge fields and attach project telemetry
    report["llm_looping_audit"] = {
        "split_isolation": isolation,
        "stage2_caps_and_telemetry": caps_report,
        "boardgameqa_proof_validation": proof_validation,
        "rejection_sampling_acceptance_rates": acceptance_rates,
        "neutral_token_parity": neutral_parity,
        "neutral_13gram_decontamination": decontam_dict,
        "neutral_val_audit": neutral_val_audit,
        "splitlint_confirmed_violations": splitlint_confirmed,
        "all_hard_gates_passed": all_hard_gates_passed,
    }

    atomic_write_json(report, output_json)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit Stage 2 train/val/test splits with splitlint and LLM-Looping invariants."
    )
    parser.add_argument("--cot-train", type=Path, required=True, help="stage2_cot_train.parquet")
    parser.add_argument(
        "--val-parquet",
        type=Path,
        required=True,
        help="stage2_val_prompts.parquet (or stage2_cot_val.parquet)",
    )
    parser.add_argument(
        "--test-candidates",
        type=Path,
        required=True,
        help="stage1_candidate_items.parquet",
    )
    parser.add_argument(
        "--stage1-audit-json",
        type=Path,
        default=None,
        help="stage1_prompt_length_audit.json (exemplar provenance check)",
    )
    parser.add_argument(
        "--cot-summary-json",
        type=Path,
        default=None,
        help="stage2_cot_summary.json (embeds proof validation & acceptance-rate shift)",
    )
    parser.add_argument(
        "--cot-val",
        type=Path,
        default=None,
        help="Optional stage2_cot_val.parquet for neutral-val parity verification",
    )
    parser.add_argument(
        "--neutral-train",
        type=Path,
        default=None,
        help="Optional stage2_neutral_train.parquet for parity + 13-gram decontamination",
    )
    parser.add_argument(
        "--neutral-val",
        type=Path,
        default=None,
        help="Optional stage2_neutral_val.parquet for doc disjointness + 13-gram check",
    )
    parser.add_argument(
        "--output-json", type=Path, required=True, help="Output splitlint_audit.json"
    )
    parser.add_argument("--output-html", type=Path, default=None, help="Optional HTML report path")
    parser.add_argument("--splitlint-bin", type=Path, default=None, help="Path to splitlint CLI")
    parser.add_argument(
        "--no-adversarial",
        action="store_true",
        help="Skip splitlint adversarial CV (diagnostic only)",
    )
    args = parser.parse_args(argv)

    report = run_split_audit(
        cot_train_parquet=args.cot_train,
        val_parquet=args.val_parquet,
        test_candidates_parquet=args.test_candidates,
        output_json=args.output_json,
        stage1_audit_json=args.stage1_audit_json,
        cot_summary_json=args.cot_summary_json,
        cot_val_parquet=args.cot_val,
        neutral_train_parquet=args.neutral_train,
        neutral_val_parquet=args.neutral_val,
        output_html=args.output_html,
        splitlint_bin=args.splitlint_bin,
        no_adversarial=args.no_adversarial,
    )
    audit = report["llm_looping_audit"]
    verdict = report["verdict"]
    print(
        f"splitlint verdict={verdict['status']} "
        f"(confirmed={verdict['counts']['confirmed_violation']}, "
        f"risk={verdict['counts']['potential_risk']}, passed={verdict['counts']['passed']}) | "
        f"all_hard_gates_passed={audit['all_hard_gates_passed']}"
    )
    return 0 if audit["all_hard_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
