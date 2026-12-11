"""Stage 2 M1 offline CoT generation, proof verification, depth-3 retries, and capping."""

from __future__ import annotations

import json
import math
import os
import random
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import polars as pl

from llm_looping.config import (
    BASE_1B_ID,
    DEFAULT_CACHE_DIR,
    DEFAULT_SEED,
    M1_TEACHER_ID,
    MAX_CONTEXT_TOKENS,
    MAX_NEW_TOKENS,
    STAGE2_BGQA_CELL_CAP,
    STAGE2_COT_SCHEMA,
    STAGE2_DEPTH3_MAX_RETRIES,
    STAGE2_RETRY_TEMPERATURE,
    STAGE2_RETRY_TOP_P,
    STAGE2_TABFACT_CANDIDATE_POOL_PER_CLASS,
    STAGE2_TABFACT_CLASS_CAP,
    STAGE2_TABFACT_MAX_PER_TABLE,
    STAGE2_VAL_PROMPTS_SCHEMA,
    TEMPERATURE,
    VAL_PER_TASK_SIZE,
)
from llm_looping.data.benchmarks import (
    BenchmarkItem,
    load_boardgameqa_stage2_splits,
    load_tabfact_stage2_splits,
)
from llm_looping.data.parsing import (
    extract_boardgameqa_citations,
    extract_final_answer,
    truncate_at_stop,
)
from llm_looping.data.prompts import (
    ChatTokenizer,
    WorkedExemplar,
    format_chat_zero_shot,
    format_plain_few_shot,
    format_plain_zero_shot,
)
from llm_looping.eval.vllm_backend import SamplingGenerationBackend, VLLMBackend

_PROBLEM_RULE_LINE_RE = re.compile(r"^Rule\s*(\d+)\s*:", re.IGNORECASE | re.MULTILINE)
_FINAL_ANSWER_LINE_RE = re.compile(
    r"final\s+answer(?:\*\*|\*|`)?[ \t]*:(?:\*\*|\*|`)?[ \t]*([^\n]*)",
    re.IGNORECASE,
)
_TRAILING_HEADER_RE = re.compile(r"(?:\n|^)[#*_`>\s:-]*$")
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")

_RAW_ATTEMPTS_SCHEMA: dict[str, pl.DataType] = {
    "item_id": pl.Utf8(),
    "attempt_index": pl.Int64(),
    "pred_raw": pl.Utf8(),
    "prompt_tokens_teacher": pl.Int64(),
    "gen_tokens_teacher": pl.Int64(),
}


class EncodingTokenizer(Protocol):
    """Minimal tokenizer protocol for exact Stage 2 / Stage 4 token counting."""

    eos_token_id: int | None

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...


@dataclass(frozen=True)
class ProofValidationReport:
    """Within-item false-pass validation report for the BoardgameQA proof checker."""

    wrong_label_total: int
    wrong_label_false_passes: int
    wrong_label_false_pass_rate: float
    parse_fail_non_unknown: int
    swapped_rule_eligible: int
    swapped_rule_skipped_no_distractor: int
    swapped_rule_false_passes: int
    swapped_rule_false_pass_rate: float
    max_wrong_label_false_pass_rate: float
    max_swapped_rule_false_pass_rate: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluatedAttempt:
    """Evaluated teacher CoT attempt on a single Stage 2 item."""

    item: BenchmarkItem
    split: str
    attempt_index: int
    pred_raw: str
    pred_extracted: str
    reasoning_body: str | None
    completion_text: str | None
    is_correct: int
    proof_passed: int | None
    table_num_overlap: float | None

    @property
    def accepted(self) -> bool:
        if self.is_correct != 1 or self.completion_text is None:
            return False
        if self.item.benchmark == "boardgameqa":
            return self.proof_passed == 1
        return True


def _atomic_write_parquet(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    df.write_parquet(tmp)
    tmp.replace(path)


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def tokenize_sft_example(
    prompt_text: str,
    completion_text: str,
    tokenizer: EncodingTokenizer,
    *,
    append_eos: bool = True,
) -> tuple[list[int], int, int]:
    """Tokenize `(prompt_text, completion_text)` without BPE boundary drift across `Reasoning:`."""
    prompt_ids = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    completion_ids = list(tokenizer.encode(completion_text, add_special_tokens=False))
    if append_eos and tokenizer.eos_token_id is not None:
        completion_ids.append(int(tokenizer.eos_token_id))
    return prompt_ids + completion_ids, len(prompt_ids), len(completion_ids)


def extract_boardgameqa_problem_rule_ids(question_body: str) -> set[int]:
    """Extract the exact set of rule IDs declared in a formatted BoardgameQA prompt."""
    return {int(match) for match in _PROBLEM_RULE_LINE_RE.findall(question_body)}


def clean_cot_completion(
    raw_text: str,
    *,
    answer_type: str,
    y_true: str,
    apply_stop_truncation: bool,
) -> tuple[str, str | None, str | None]:
    """Extract canonical label and construct clean `{reasoning}\\nFinal Answer: {y_true}`."""
    clipped = truncate_at_stop(raw_text) if apply_stop_truncation else raw_text
    pred = extract_final_answer(clipped, answer_type=answer_type, apply_stop_truncation=False)
    matches = list(_FINAL_ANSWER_LINE_RE.finditer(clipped))
    if not matches:
        return pred, None, None
    last = matches[-1]
    reasoning = clipped[: last.start()].strip()
    reasoning = _TRAILING_HEADER_RE.sub("", reasoning).strip()
    if not reasoning:
        return pred, None, None
    canonical_completion = f"{reasoning}\nFinal Answer: {y_true}" if pred == y_true else None
    return pred, reasoning, canonical_completion


def check_boardgameqa_proof(
    trace_text: str,
    gold_proof: str,
    y_true: str,
    *,
    override_gold_rules: set[int] | None = None,
    override_gold_facts: set[int] | None = None,
) -> bool:
    """Verify deterministic gold-proof Rule/Fact citation coverage (`unknown` exempt)."""
    if y_true == "unknown":
        return True
    gold_facts, gold_rules = extract_boardgameqa_citations(gold_proof)
    req_rules = gold_rules if override_gold_rules is None else override_gold_rules
    req_facts = gold_facts if override_gold_facts is None else override_gold_facts
    if not (req_rules or req_facts):
        return False
    trace_facts, trace_rules = extract_boardgameqa_citations(trace_text)
    return req_rules.issubset(trace_rules) and req_facts.issubset(trace_facts)


def _extract_normalized_numbers(text: str) -> set[str]:
    nums: set[str] = set()
    for raw in _NUMBER_TOKEN_RE.findall(text):
        cleaned = raw.replace(",", "")
        try:
            dec = Decimal(cleaned)
        except InvalidOperation:
            continue
        if dec == 0:
            nums.add("0")
        elif dec == dec.to_integral():
            nums.add(str(dec.to_integral()))
        else:
            nums.add(format(dec.normalize(), "f"))
    return nums


def compute_tabfact_table_number_overlap(question_body: str, cot_text: str) -> float | None:
    """Compute read-only fraction of numeric tokens in `cot_text` present in the source table."""
    table_start = question_body.find("Table:\n")
    stmt_start = question_body.find("\n\nStatement:")
    if table_start != -1 and stmt_start != -1 and stmt_start > table_start:
        table_block = question_body[table_start + len("Table:\n") : stmt_start]
    else:
        table_block = question_body
    cot_nums = _extract_normalized_numbers(cot_text)
    if not cot_nums:
        return None
    table_nums = _extract_normalized_numbers(table_block)
    return len(cot_nums & table_nums) / len(cot_nums)


def evaluate_attempt(
    item: BenchmarkItem,
    pred_raw: str,
    *,
    split: str,
    attempt_index: int,
    apply_stop_truncation: bool,
) -> EvaluatedAttempt:
    """Score a single raw teacher generation for exact label match, proof check, and telemetry."""
    pred_extracted, reasoning_body, completion_text = clean_cot_completion(
        pred_raw,
        answer_type=item.answer_type,
        y_true=item.y_true,
        apply_stop_truncation=apply_stop_truncation,
    )
    is_correct = int(pred_extracted == item.y_true and bool(pred_extracted))
    proof_passed: int | None = None
    table_num_overlap: float | None = None

    if item.benchmark == "boardgameqa":
        text_for_proof = (
            reasoning_body
            if reasoning_body is not None
            else (truncate_at_stop(pred_raw) if apply_stop_truncation else pred_raw)
        )
        ok = check_boardgameqa_proof(
            text_for_proof,
            item.gold_proof or "",
            item.y_true,
        )
        proof_passed = int(ok)
    elif item.benchmark == "tabfact":
        text_for_nums = reasoning_body if reasoning_body is not None else pred_raw
        table_num_overlap = compute_tabfact_table_number_overlap(item.question_body, text_for_nums)

    return EvaluatedAttempt(
        item=item,
        split=split,
        attempt_index=attempt_index,
        pred_raw=pred_raw,
        pred_extracted=pred_extracted,
        reasoning_body=reasoning_body,
        completion_text=completion_text,
        is_correct=is_correct,
        proof_passed=proof_passed,
        table_num_overlap=table_num_overlap,
    )


def validate_boardgameqa_proof_checker(
    attempts: Sequence[EvaluatedAttempt],
    *,
    seed: int = DEFAULT_SEED,
    max_wrong_label_false_pass_rate: float = 0.35,
    max_swapped_rule_false_pass_rate: float = 0.20,
    min_wrong_label_samples: int = 1,
    min_swapped_rule_samples: int = 1,
) -> ProofValidationReport:
    """Run within-item wrong-label and swapped-rule-ID false-pass checks before depth-3 retries."""
    bgqa_non_unknown = [
        att
        for att in sorted(attempts, key=lambda a: a.item.item_id)
        if att.item.benchmark == "boardgameqa" and att.item.y_true in {"proved", "disproved"}
    ]

    wrong_label_total = 0
    wrong_label_false_passes = 0
    parse_fail_non_unknown = 0
    for att in bgqa_non_unknown:
        if not att.pred_extracted:
            parse_fail_non_unknown += 1
            continue
        if att.pred_extracted != att.item.y_true:
            wrong_label_total += 1
            if att.proof_passed == 1:
                wrong_label_false_passes += 1

    wrong_rate = wrong_label_false_passes / wrong_label_total if wrong_label_total > 0 else 0.0

    rng = random.Random(seed)
    swapped_eligible = 0
    swapped_skipped = 0
    swapped_false_passes = 0
    for att in bgqa_non_unknown:
        if not att.accepted:
            continue
        _, gold_rules = extract_boardgameqa_citations(att.item.gold_proof or "")
        problem_rules = extract_boardgameqa_problem_rule_ids(att.item.question_body)
        distractor_rules = problem_rules - gold_rules
        if not gold_rules or not distractor_rules:
            swapped_skipped += 1
            continue
        swapped_eligible += 1
        swap_k = min(len(gold_rules), len(distractor_rules))
        to_remove = set(rng.sample(sorted(gold_rules), swap_k))
        to_add = set(rng.sample(sorted(distractor_rules), swap_k))
        swapped_rules = (gold_rules - to_remove) | to_add
        trace_text = att.reasoning_body if att.reasoning_body is not None else att.pred_raw
        if check_boardgameqa_proof(
            trace_text,
            att.item.gold_proof or "",
            att.item.y_true,
            override_gold_rules=swapped_rules,
        ):
            swapped_false_passes += 1

    swapped_rate = swapped_false_passes / swapped_eligible if swapped_eligible > 0 else 0.0
    passed = (
        wrong_label_total >= min_wrong_label_samples
        and swapped_eligible >= min_swapped_rule_samples
        and wrong_rate <= max_wrong_label_false_pass_rate
        and swapped_rate <= max_swapped_rule_false_pass_rate
    )
    return ProofValidationReport(
        wrong_label_total=wrong_label_total,
        wrong_label_false_passes=wrong_label_false_passes,
        wrong_label_false_pass_rate=wrong_rate,
        parse_fail_non_unknown=parse_fail_non_unknown,
        swapped_rule_eligible=swapped_eligible,
        swapped_rule_skipped_no_distractor=swapped_skipped,
        swapped_rule_false_passes=swapped_false_passes,
        swapped_rule_false_pass_rate=swapped_rate,
        max_wrong_label_false_pass_rate=max_wrong_label_false_pass_rate,
        max_swapped_rule_false_pass_rate=max_swapped_rule_false_pass_rate,
        passed=passed,
    )


def apply_boardgameqa_caps(
    accepted_attempts: Sequence[EvaluatedAttempt],
    *,
    cell_cap: int = STAGE2_BGQA_CELL_CAP,
    seed: int = DEFAULT_SEED,
) -> list[EvaluatedAttempt]:
    """Apply `160` per-`(depth, subset, label)` cap and per-subset `"unknown"` parity cap."""
    subset_depths: dict[str, int] = {}
    cells: dict[tuple[int, str, str], list[EvaluatedAttempt]] = defaultdict(list)

    for att in sorted(accepted_attempts, key=lambda a: a.item.item_id):
        if att.item.benchmark != "boardgameqa" or not att.accepted:
            continue
        depth = att.item.rule_depth
        subset = att.item.bgqa_subset
        if depth is None or subset is None:
            raise ValueError(f"BoardgameQA item {att.item.item_id!r} missing rule_depth/subset")
        prev_depth = subset_depths.get(subset)
        if prev_depth is not None and prev_depth != depth:
            raise ValueError(
                f"BoardgameQA subset {subset!r} maps to multiple depths: {prev_depth} vs {depth}"
            )
        subset_depths[subset] = depth
        cells[(depth, subset, att.item.y_true)].append(att)

    rng = random.Random(seed)
    kept: list[EvaluatedAttempt] = []
    for subset, depth in sorted(subset_depths.items()):
        capped_counts: dict[str, int] = {}
        for label in ("proved", "disproved"):
            pool = list(cells.get((depth, subset, label), ()))
            rng.shuffle(pool)
            chosen = pool[:cell_cap]
            capped_counts[label] = len(chosen)
            kept.extend(chosen)

        unk_pool = list(cells.get((depth, subset, "unknown"), ()))
        if unk_pool:
            rng.shuffle(unk_pool)
            parity_cap = math.ceil(0.5 * (capped_counts["proved"] + capped_counts["disproved"]))
            unk_cap = min(cell_cap, parity_cap)
            kept.extend(unk_pool[:unk_cap])

    return kept


def apply_tabfact_caps(
    accepted_attempts: Sequence[EvaluatedAttempt],
    *,
    max_per_class: int = STAGE2_TABFACT_CLASS_CAP,
    max_per_table: int = STAGE2_TABFACT_MAX_PER_TABLE,
    max_total: int | None = None,
    seed: int = DEFAULT_SEED,
) -> list[EvaluatedAttempt]:
    """Apply TabFact `<=3/table_id`, `3,000`/class, and total `<= BoardgameQA` yield caps."""
    total_cap = min(2 * max_per_class, max_total) if max_total is not None else 2 * max_per_class
    if total_cap <= 0:
        return []
    eff_per_class = min(max_per_class, math.ceil(total_cap / 2))

    rng = random.Random(seed)
    by_label: dict[str, list[EvaluatedAttempt]] = {"entailed": [], "refuted": []}
    for att in sorted(accepted_attempts, key=lambda a: a.item.item_id):
        if att.item.benchmark == "tabfact" and att.accepted and att.item.y_true in by_label:
            by_label[att.item.y_true].append(att)
    for lbl in ("entailed", "refuted"):
        rng.shuffle(by_label[lbl])

    kept: list[EvaluatedAttempt] = []
    class_counts = {"entailed": 0, "refuted": 0}
    table_counts: dict[str, int] = defaultdict(int)
    cursors = {"entailed": 0, "refuted": 0}
    labels = ("entailed", "refuted")

    while len(kept) < total_cap and any(class_counts[lbl] < eff_per_class for lbl in labels):
        progressed = False
        for lbl in labels:
            if len(kept) >= total_cap or class_counts[lbl] >= eff_per_class:
                continue
            pool = by_label[lbl]
            while cursors[lbl] < len(pool):
                cand = pool[cursors[lbl]]
                cursors[lbl] += 1
                tid = cand.item.table_id or ""
                if table_counts[tid] < max_per_table:
                    kept.append(cand)
                    class_counts[lbl] += 1
                    table_counts[tid] += 1
                    progressed = True
                    break
        if not progressed:
            break

    return kept


def _load_raw_attempts(path: Path) -> pl.DataFrame:
    if path.exists():
        return pl.read_parquet(path).select(list(_RAW_ATTEMPTS_SCHEMA.keys()))
    return pl.DataFrame(schema=_RAW_ATTEMPTS_SCHEMA)


def _run_chunked_generation(
    *,
    items: Sequence[BenchmarkItem],
    prompt_fn: Callable[[BenchmarkItem], str],
    raw_parquet: Path,
    attempt_index: int,
    chunk_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int | None,
    use_stop_sequences: bool,
    backend_factory: Callable[[], SamplingGenerationBackend],
    on_chunk_saved: Callable[[Path], None] | None = None,
) -> dict[str, str]:
    """Generate and persist raw outputs in resumable chunks keyed by `(item_id, attempt_index)`."""
    existing = _load_raw_attempts(raw_parquet)
    done_for_attempt = existing.filter(pl.col("attempt_index") == attempt_index)
    done_map: dict[str, str] = {
        str(row["item_id"]): str(row["pred_raw"]) for row in done_for_attempt.iter_rows(named=True)
    }

    pending = [it for it in items if it.item_id not in done_map]
    if pending:
        backend = backend_factory()
        for start in range(0, len(pending), chunk_size):
            batch = pending[start : start + chunk_size]
            prompts = [prompt_fn(it) for it in batch]
            outputs = backend.generate(
                prompts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                use_stop_sequences=use_stop_sequences,
            )
            new_rows: list[dict[str, object]] = []
            for item, out in zip(batch, outputs, strict=True):
                done_map[item.item_id] = out.text
                new_rows.append(
                    {
                        "item_id": item.item_id,
                        "attempt_index": attempt_index,
                        "pred_raw": out.text,
                        "prompt_tokens_teacher": out.prompt_tokens,
                        "gen_tokens_teacher": out.gen_tokens,
                    }
                )
            chunk_df = pl.DataFrame(new_rows, schema=_RAW_ATTEMPTS_SCHEMA)
            existing = pl.concat([existing, chunk_df], how="vertical")
            _atomic_write_parquet(existing, raw_parquet)
            if on_chunk_saved is not None:
                on_chunk_saved(raw_parquet)

    return {it.item_id: done_map[it.item_id] for it in items}


def _attempts_to_cot_dataframe(
    attempts: Sequence[EvaluatedAttempt],
    student_tokenizer: EncodingTokenizer,
) -> pl.DataFrame:
    """Convert accepted attempts into canonical 0-shot stripped `STAGE2_COT_SCHEMA` rows."""
    rows: list[dict[str, object]] = []
    for att in attempts:
        assert att.accepted and att.completion_text is not None
        prompt_text = format_plain_zero_shot(att.item.question_body)
        _, p_toks, c_toks = tokenize_sft_example(
            prompt_text,
            att.completion_text,
            student_tokenizer,
            append_eos=True,
        )
        rows.append(
            {
                "item_id": att.item.item_id,
                "split": att.split,
                "benchmark": att.item.benchmark,
                "subtask": att.item.subtask,
                "answer_type": att.item.answer_type,
                "question_body": att.item.question_body,
                "prompt_text": prompt_text,
                "completion_text": att.completion_text,
                "y_true": att.item.y_true,
                "pred_extracted": att.pred_extracted,
                "is_correct": att.is_correct,
                "proof_passed": att.proof_passed,
                "attempt_index": att.attempt_index,
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "total_tokens": p_toks + c_toks,
                "rule_depth": att.item.rule_depth,
                "bgqa_subset": att.item.bgqa_subset,
                "table_id": att.item.table_id,
                "table_rows": att.item.table_rows,
                "table_num_overlap": att.table_num_overlap,
            }
        )
    if not rows:
        return pl.DataFrame(schema=STAGE2_COT_SCHEMA)
    return pl.DataFrame(rows, schema=STAGE2_COT_SCHEMA)


def _build_val_prompts_dataframe(
    bgqa_val: Sequence[BenchmarkItem],
    tabfact_val: Sequence[BenchmarkItem],
    bgqa_exemplars: Sequence[WorkedExemplar],
    tabfact_exemplars: Sequence[WorkedExemplar],
) -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    for items, exemplars in ((bgqa_val, bgqa_exemplars), (tabfact_val, tabfact_exemplars)):
        for it in items:
            rows.append(
                {
                    "item_id": it.item_id,
                    "split": "val",
                    "benchmark": it.benchmark,
                    "subtask": it.subtask,
                    "answer_type": it.answer_type,
                    "question_body": it.question_body,
                    "y_true": it.y_true,
                    "prompt_0shot_plain": format_plain_zero_shot(it.question_body),
                    "prompt_fewshot_plain": format_plain_few_shot(
                        it.question_body, exemplars, num_shots=3
                    ),
                    "rule_depth": it.rule_depth,
                    "bgqa_subset": it.bgqa_subset,
                    "table_id": it.table_id,
                    "table_rows": it.table_rows,
                    "gold_proof": it.gold_proof,
                }
            )
    return pl.DataFrame(rows, schema=STAGE2_VAL_PROMPTS_SCHEMA)


def _length_percentiles(values: Sequence[int]) -> dict[str, int | float]:
    if not values:
        return {"n": 0, "min": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0, "sum": 0}
    arr = np.asarray(values, dtype=np.int64)
    return {
        "n": int(arr.size),
        "min": int(arr.min()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": int(arr.max()),
        "sum": int(arr.sum()),
    }


def _summarize_tabfact_num_overlap(df: pl.DataFrame) -> dict[str, Any]:
    tf = df.filter(pl.col("benchmark") == "tabfact")
    if tf.height == 0:
        return {
            "total_rows": 0,
            "rows_with_numbers": 0,
            "mean_overlap": None,
            "median_overlap": None,
        }
    non_null = tf.filter(pl.col("table_num_overlap").is_not_null())
    vals = [float(v) for v in non_null["table_num_overlap"].to_list()]
    return {
        "total_rows": tf.height,
        "rows_with_numbers": len(vals),
        "share_with_numbers": len(vals) / tf.height,
        "mean_overlap": float(np.mean(vals)) if vals else None,
        "median_overlap": float(np.median(vals)) if vals else None,
    }


def generate_stage2_cot(
    *,
    output_dir: Path,
    model_id: str = M1_TEACHER_ID,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    seed: int = DEFAULT_SEED,
    val_size_per_task: int = VAL_PER_TASK_SIZE,
    tabfact_pool_per_class: int = STAGE2_TABFACT_CANDIDATE_POOL_PER_CLASS,
    max_new_tokens: int = MAX_NEW_TOKENS,
    bgqa_cell_cap: int = STAGE2_BGQA_CELL_CAP,
    tabfact_class_cap: int = STAGE2_TABFACT_CLASS_CAP,
    tabfact_max_per_table: int = STAGE2_TABFACT_MAX_PER_TABLE,
    max_depth3_retries: int = STAGE2_DEPTH3_MAX_RETRIES,
    retry_temperature: float = STAGE2_RETRY_TEMPERATURE,
    retry_top_p: float = STAGE2_RETRY_TOP_P,
    max_wrong_label_false_pass_rate: float = 0.35,
    max_swapped_rule_false_pass_rate: float = 0.20,
    bgqa_chunk_size: int = 1000,
    tabfact_chunk_size: int = 2000,
    gpu_memory_utilization: float = 0.90,
    exclude_test_parquet: Path | None = None,
    on_chunk_saved: Callable[[Path], None] | None = None,
    backend: SamplingGenerationBackend | None = None,
    student_tokenizer: EncodingTokenizer | None = None,
    teacher_tokenizer: ChatTokenizer | None = None,
    bgqa_train_items: list[BenchmarkItem] | None = None,
    bgqa_val_items: list[BenchmarkItem] | None = None,
    bgqa_exemplars: list[WorkedExemplar] | None = None,
    tabfact_train_items: list[BenchmarkItem] | None = None,
    tabfact_val_items: list[BenchmarkItem] | None = None,
    tabfact_exemplars: list[WorkedExemplar] | None = None,
) -> dict[str, Any]:
    """Run resumable Stage 2 M1 offline CoT distillation, proof validation, retries, and capping."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw_attempts"

    excl_questions: set[str] = set()
    excl_tables: set[str] = set()
    if exclude_test_parquet is not None and exclude_test_parquet.exists():
        test_df = pl.read_parquet(exclude_test_parquet)
        if "question_body" in test_df.columns:
            excl_questions.update(str(q) for q in test_df["question_body"].to_list())
        if "table_id" in test_df.columns:
            excl_tables.update(str(t) for t in test_df["table_id"].drop_nulls().to_list() if str(t))

    if bgqa_train_items is None or bgqa_val_items is None or bgqa_exemplars is None:
        bgqa_train_items, bgqa_val_items, bgqa_exemplars = load_boardgameqa_stage2_splits(
            cache_dir=cache_dir,
            val_size=val_size_per_task,
            seed=seed,
            exclude_questions=excl_questions,
        )
    if tabfact_train_items is None or tabfact_val_items is None or tabfact_exemplars is None:
        tabfact_train_items, tabfact_val_items, tabfact_exemplars = load_tabfact_stage2_splits(
            val_size=val_size_per_task,
            train_pool_per_class=tabfact_pool_per_class,
            seed=seed,
            exclude_table_ids=excl_tables,
        )

    if student_tokenizer is None or teacher_tokenizer is None:
        from transformers import AutoTokenizer

        if student_tokenizer is None:
            student_tokenizer = cast(EncodingTokenizer, AutoTokenizer.from_pretrained(BASE_1B_ID))
        if teacher_tokenizer is None:
            teacher_tokenizer = cast(ChatTokenizer, AutoTokenizer.from_pretrained(model_id))

    assert student_tokenizer is not None and teacher_tokenizer is not None
    active_teacher_tok = teacher_tokenizer

    # Persist unfiltered 500-item val prompts right away (for epoch-to-epoch dev EM checks)
    val_prompts_df = _build_val_prompts_dataframe(
        bgqa_val_items, tabfact_val_items, bgqa_exemplars, tabfact_exemplars
    )
    val_prompts_path = output_dir / "stage2_val_prompts.parquet"
    _atomic_write_parquet(val_prompts_df, val_prompts_path)

    owns_backend = backend is None
    lazy_backend: list[SamplingGenerationBackend] = [backend] if backend is not None else []

    def _get_backend() -> SamplingGenerationBackend:
        if not lazy_backend:
            lazy_backend.append(
                VLLMBackend(
                    model_id=model_id,
                    enable_prefix_caching=True,
                    gpu_memory_utilization=gpu_memory_utilization,
                )
            )
        return lazy_backend[0]

    def _bgqa_teacher_prompt(it: BenchmarkItem) -> str:
        return format_plain_few_shot(it.question_body, bgqa_exemplars, num_shots=3)

    def _tabfact_teacher_prompt(it: BenchmarkItem) -> str:
        return format_chat_zero_shot(
            it.question_body, benchmark="tabfact", tokenizer=active_teacher_tok
        )

    def _filter_within_context(
        items: Sequence[BenchmarkItem],
        prompt_fn: Callable[[BenchmarkItem], str],
    ) -> tuple[list[BenchmarkItem], int]:
        max_prompt_tokens = MAX_CONTEXT_TOKENS - max_new_tokens
        kept_items: list[BenchmarkItem] = []
        skipped = 0
        for it in items:
            p_len = len(student_tokenizer.encode(prompt_fn(it), add_special_tokens=False))
            if p_len <= max_prompt_tokens:
                kept_items.append(it)
            else:
                skipped += 1
        return kept_items, skipped

    bgqa_train_items, bgqa_skipped_ctx = _filter_within_context(
        bgqa_train_items, _bgqa_teacher_prompt
    )
    tabfact_train_items, tf_skipped_ctx = _filter_within_context(
        tabfact_train_items, _tabfact_teacher_prompt
    )

    try:
        # 1. BoardgameQA Train Pass 1 (3-shot valid exemplars -> stripped to 0-shot on save)
        bgqa_p1_raw = _run_chunked_generation(
            items=bgqa_train_items,
            prompt_fn=_bgqa_teacher_prompt,
            raw_parquet=raw_dir / "bgqa_train_pass1.parquet",
            attempt_index=0,
            chunk_size=bgqa_chunk_size,
            max_new_tokens=max_new_tokens,
            temperature=TEMPERATURE,
            top_p=1.0,
            seed=seed,
            use_stop_sequences=True,
            backend_factory=_get_backend,
            on_chunk_saved=on_chunk_saved,
        )
        bgqa_p1_evals = [
            evaluate_attempt(
                it,
                bgqa_p1_raw[it.item_id],
                split="train",
                attempt_index=0,
                apply_stop_truncation=True,
            )
            for it in bgqa_train_items
        ]

        # 2. Within-item BoardgameQA proof-checker validation (gates depth-3 retries)
        proof_report = validate_boardgameqa_proof_checker(
            bgqa_p1_evals,
            seed=seed,
            max_wrong_label_false_pass_rate=max_wrong_label_false_pass_rate,
            max_swapped_rule_false_pass_rate=max_swapped_rule_false_pass_rate,
        )

        # 3. Gated depth-3 stochastic retries (failed depth-3 proved/disproved items only)
        bgqa_best_by_id: dict[str, EvaluatedAttempt] = {
            att.item.item_id: att for att in bgqa_p1_evals
        }
        depth3_retry_rescued = 0
        depth3_retry_ran = False
        if proof_report.passed and max_depth3_retries > 0:
            depth3_retry_ran = True
            for retry_idx in range(1, max_depth3_retries + 1):
                failed_d3 = [
                    it
                    for it in bgqa_train_items
                    if it.rule_depth == 3
                    and it.y_true in {"proved", "disproved"}
                    and not bgqa_best_by_id[it.item_id].accepted
                ]
                if not failed_d3:
                    break
                retry_raw = _run_chunked_generation(
                    items=failed_d3,
                    prompt_fn=_bgqa_teacher_prompt,
                    raw_parquet=raw_dir / "bgqa_train_retries.parquet",
                    attempt_index=retry_idx,
                    chunk_size=bgqa_chunk_size,
                    max_new_tokens=max_new_tokens,
                    temperature=retry_temperature,
                    top_p=retry_top_p,
                    seed=seed + retry_idx,
                    use_stop_sequences=True,
                    backend_factory=_get_backend,
                    on_chunk_saved=on_chunk_saved,
                )
                for it in failed_d3:
                    cand_eval = evaluate_attempt(
                        it,
                        retry_raw[it.item_id],
                        split="train",
                        attempt_index=retry_idx,
                        apply_stop_truncation=True,
                    )
                    if cand_eval.accepted:
                        bgqa_best_by_id[it.item_id] = cand_eval
                        depth3_retry_rescued += 1

        # 4. Apply BoardgameQA cell (160) & per-subset `"unknown"` parity caps
        bgqa_accepted_all = [att for att in bgqa_best_by_id.values() if att.accepted]
        bgqa_capped = apply_boardgameqa_caps(bgqa_accepted_all, cell_cap=bgqa_cell_cap, seed=seed)

        # 5. TabFact Train Pass 1 (strictly 1 greedy trace per prompt; never best-of-n)
        tf_p1_raw = _run_chunked_generation(
            items=tabfact_train_items,
            prompt_fn=_tabfact_teacher_prompt,
            raw_parquet=raw_dir / "tabfact_train_pass1.parquet",
            attempt_index=0,
            chunk_size=tabfact_chunk_size,
            max_new_tokens=max_new_tokens,
            temperature=TEMPERATURE,
            top_p=1.0,
            seed=seed,
            use_stop_sequences=False,
            backend_factory=_get_backend,
            on_chunk_saved=on_chunk_saved,
        )
        tf_p1_evals = [
            evaluate_attempt(
                it,
                tf_p1_raw[it.item_id],
                split="train",
                attempt_index=0,
                apply_stop_truncation=False,
            )
            for it in tabfact_train_items
        ]
        tf_accepted_all = [att for att in tf_p1_evals if att.accepted]
        tf_capped = apply_tabfact_caps(
            tf_accepted_all,
            max_per_class=tabfact_class_cap,
            max_per_table=tabfact_max_per_table,
            max_total=len(bgqa_capped),
            seed=seed,
        )

        # 6. Validation Split CoT traces (for overall and per-k val loss)
        bgqa_val_raw = _run_chunked_generation(
            items=bgqa_val_items,
            prompt_fn=_bgqa_teacher_prompt,
            raw_parquet=raw_dir / "val_bgqa_pass1.parquet",
            attempt_index=0,
            chunk_size=bgqa_chunk_size,
            max_new_tokens=max_new_tokens,
            temperature=TEMPERATURE,
            top_p=1.0,
            seed=seed,
            use_stop_sequences=True,
            backend_factory=_get_backend,
            on_chunk_saved=on_chunk_saved,
        )
        tf_val_raw = _run_chunked_generation(
            items=tabfact_val_items,
            prompt_fn=_tabfact_teacher_prompt,
            raw_parquet=raw_dir / "val_tabfact_pass1.parquet",
            attempt_index=0,
            chunk_size=tabfact_chunk_size,
            max_new_tokens=max_new_tokens,
            temperature=TEMPERATURE,
            top_p=1.0,
            seed=seed,
            use_stop_sequences=False,
            backend_factory=_get_backend,
            on_chunk_saved=on_chunk_saved,
        )
        val_evals = [
            evaluate_attempt(
                it,
                bgqa_val_raw[it.item_id],
                split="val",
                attempt_index=0,
                apply_stop_truncation=True,
            )
            for it in bgqa_val_items
        ] + [
            evaluate_attempt(
                it,
                tf_val_raw[it.item_id],
                split="val",
                attempt_index=0,
                apply_stop_truncation=False,
            )
            for it in tabfact_val_items
        ]
        val_accepted = [att for att in val_evals if att.accepted]
    finally:
        if owns_backend and lazy_backend:
            lazy_backend[0].close()

    # 7. Strip exemplars/chat wrapper -> canonical 0-shot Parquets tokenized with 1B student tok
    combined_train_attempts = list(bgqa_capped) + list(tf_capped)
    rng = random.Random(seed)
    rng.shuffle(combined_train_attempts)

    train_df = _attempts_to_cot_dataframe(combined_train_attempts, student_tokenizer)
    val_cot_df = _attempts_to_cot_dataframe(val_accepted, student_tokenizer)

    train_path = output_dir / "stage2_cot_train.parquet"
    val_cot_path = output_dir / "stage2_cot_val.parquet"
    _atomic_write_parquet(train_df, train_path)
    _atomic_write_parquet(val_cot_df, val_cot_path)

    # 8. Build rich summary JSON for Stage 2 & audit_splits.py
    bgqa_train_df = train_df.filter(pl.col("benchmark") == "boardgameqa")
    bgqa_label_counts = {
        str(r["y_true"]): int(r["n"])
        for r in bgqa_train_df.group_by("y_true").agg(pl.len().alias("n")).iter_rows(named=True)
    }
    bgqa_unknown_share = (
        bgqa_label_counts.get("unknown", 0) / bgqa_train_df.height
        if bgqa_train_df.height > 0
        else 0.0
    )
    tf_train_df = train_df.filter(pl.col("benchmark") == "tabfact")
    tf_label_counts = {
        str(r["y_true"]): int(r["n"])
        for r in tf_train_df.group_by("y_true").agg(pl.len().alias("n")).iter_rows(named=True)
    }

    summary: dict[str, Any] = {
        "teacher_model_id": model_id,
        "student_tokenizer_id": BASE_1B_ID,
        "seed": seed,
        "artifacts": {
            "stage2_cot_train": str(train_path),
            "stage2_cot_val": str(val_cot_path),
            "stage2_val_prompts": str(val_prompts_path),
        },
        "boardgameqa": {
            "train_candidates": len(bgqa_train_items),
            "skipped_over_context_limit": bgqa_skipped_ctx,
            "pass1_label_correct": sum(a.is_correct for a in bgqa_p1_evals),
            "pass1_accepted": sum(int(a.accepted) for a in bgqa_p1_evals),
            "depth3_retry_ran": depth3_retry_ran,
            "depth3_retry_rescued": depth3_retry_rescued,
            "pre_cap_accepted": len(bgqa_accepted_all),
            "post_cap_kept": bgqa_train_df.height,
            "label_counts": bgqa_label_counts,
            "unknown_share": bgqa_unknown_share,
            "proof_validation": proof_report.to_dict(),
        },
        "tabfact": {
            "train_candidates": len(tabfact_train_items),
            "skipped_over_context_limit": tf_skipped_ctx,
            "pass1_accepted": len(tf_accepted_all),
            "post_cap_kept": tf_train_df.height,
            "label_counts": tf_label_counts,
            "table_number_overlap": _summarize_tabfact_num_overlap(train_df),
        },
        "val": {
            "unfiltered_total": val_prompts_df.height,
            "verified_cot_total": val_cot_df.height,
            "verified_cot_by_benchmark": {
                str(r["benchmark"]): int(r["n"])
                for r in val_cot_df.group_by("benchmark")
                .agg(pl.len().alias("n"))
                .iter_rows(named=True)
            },
        },
        "train_token_stats": {
            "total_examples": train_df.height,
            "prompt_tokens": _length_percentiles(train_df["prompt_tokens"].to_list()),
            "completion_tokens": _length_percentiles(train_df["completion_tokens"].to_list()),
            "total_tokens": _length_percentiles(train_df["total_tokens"].to_list()),
            "supervised_token_budget_N": int(train_df["completion_tokens"].sum())
            if train_df.height > 0
            else 0,
        },
    }
    summary_path = output_dir / "stage2_cot_summary.json"
    _atomic_write_json(summary, summary_path)
    if on_chunk_saved is not None:
        on_chunk_saved(train_path)
    return summary
