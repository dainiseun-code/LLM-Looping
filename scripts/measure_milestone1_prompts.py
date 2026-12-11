"""Milestone 1 local audit: verify OLMo-2 configs/tokenizers, datasets, and prompt lengths.

Fetches ONLY `AutoTokenizer` and `AutoConfig` (never model weights) plus the 6 public benchmark
datasets, verifies BoardgameQA 15-subset single-depth & gold-proof invariants, measures exact
tokenized prompt lengths against OLMo-2's 4,096-token context window, auto-locks per-benchmark
few-shot count (`3shot` or `2shot`) so 0 items exceed 4,096 tokens with `MAX_NEW_TOKENS`,
and writes frozen `artifacts/stage1_candidates/stage1_candidate_items.parquet` +
`artifacts/stage1_candidates/stage1_prompt_length_audit.json`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from transformers import AutoConfig, AutoTokenizer

from llm_looping.config import (
    BASE_1B_ID,
    BBH_DATASET_REPO,
    BBH_DATASET_REVISION,
    CANDIDATE_ITEMS_SCHEMA,
    DEFAULT_FEW_SHOT_K,
    EXPECTED_1B_HIDDEN_SIZE,
    EXPECTED_1B_MAX_CONTEXT,
    EXPECTED_1B_NUM_LAYERS,
    EXPECTED_OLMO2_VOCAB_SIZE,
    M1_TEACHER_ID,
    MAX_CONTEXT_TOKENS,
    MAX_NEW_TOKENS,
    REF_7B_ID,
    REF_13B_ID,
    TABFACT_DATASET_REPO,
    TABFACT_DATASET_REVISION,
)
from llm_looping.data.benchmarks import (
    BenchmarkItem,
    inspect_boardgameqa_subsets,
    load_arc_challenge_test_and_exemplars,
    load_bbh_candidates_and_exemplars,
    load_boardgameqa_test_and_exemplars,
    load_gsm8k_test_and_exemplars,
    load_mmlu_test_and_exemplars,
    load_tabfact_test_complex_and_exemplars,
)
from llm_looping.data.prompts import (
    WorkedExemplar,
    format_chat_zero_shot,
    format_plain_few_shot,
    format_plain_zero_shot,
)


def _length_stats(lengths: list[int]) -> dict[str, int | float]:
    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "n": int(arr.size),
        "min": int(arr.min()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": int(arr.max()),
        "overflow_count": int(np.sum(arr + MAX_NEW_TOKENS > MAX_CONTEXT_TOKENS)),
    }


def _verify_olmo2_configs_and_tokenizers() -> tuple[Any, Any, dict[str, Any]]:
    cfg_1b = AutoConfig.from_pretrained(BASE_1B_ID)
    assert cfg_1b.max_position_embeddings == EXPECTED_1B_MAX_CONTEXT, (
        f"Expected {EXPECTED_1B_MAX_CONTEXT}, got {cfg_1b.max_position_embeddings}"
    )
    assert cfg_1b.num_hidden_layers == EXPECTED_1B_NUM_LAYERS, (
        f"Expected {EXPECTED_1B_NUM_LAYERS}, got {cfg_1b.num_hidden_layers}"
    )
    assert cfg_1b.hidden_size == EXPECTED_1B_HIDDEN_SIZE, (
        f"Expected {EXPECTED_1B_HIDDEN_SIZE}, got {cfg_1b.hidden_size}"
    )

    tok_1b = AutoTokenizer.from_pretrained(BASE_1B_ID)
    tok_7b = AutoTokenizer.from_pretrained(REF_7B_ID)
    tok_13b = AutoTokenizer.from_pretrained(REF_13B_ID)
    tok_32b = AutoTokenizer.from_pretrained(M1_TEACHER_ID)

    vocabs = {
        BASE_1B_ID: len(tok_1b),
        REF_7B_ID: len(tok_7b),
        REF_13B_ID: len(tok_13b),
        M1_TEACHER_ID: len(tok_32b),
    }
    assert cfg_1b.vocab_size == EXPECTED_OLMO2_VOCAB_SIZE, (
        f"Expected vocab_size {EXPECTED_OLMO2_VOCAB_SIZE}, got {cfg_1b.vocab_size}"
    )
    summary = {
        "base_1b_max_position_embeddings": int(cfg_1b.max_position_embeddings),
        "base_1b_num_hidden_layers": int(cfg_1b.num_hidden_layers),
        "base_1b_hidden_size": int(cfg_1b.hidden_size),
        "base_1b_vocab_size": int(cfg_1b.vocab_size),
        "tokenizer_lengths": vocabs,
    }
    return tok_1b, tok_13b, summary


def main() -> None:
    out_dir = Path("artifacts/stage1_candidates")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/4 Verifying OLMo-2 configs & tokenizers (no weights downloaded)...")
    tok_1b, tok_13b, model_meta = _verify_olmo2_configs_and_tokenizers()

    print("2/4 Verifying BoardgameQA 15 subsets & loading all 6 benchmark test splits...")
    bgqa_subsets = inspect_boardgameqa_subsets()
    bgqa_items, bgqa_ex = load_boardgameqa_test_and_exemplars()
    tf_items, tf_ex = load_tabfact_test_complex_and_exemplars()
    bbh_items, bbh_ex_map = load_bbh_candidates_and_exemplars()
    arc_items, arc_ex = load_arc_challenge_test_and_exemplars()
    gsm_items, gsm_ex = load_gsm8k_test_and_exemplars()
    mmlu_items, mmlu_ex = load_mmlu_test_and_exemplars()

    benchmark_groups: list[
        tuple[str, list[BenchmarkItem], list[WorkedExemplar] | dict[str, list[WorkedExemplar]]]
    ] = [
        ("boardgameqa", bgqa_items, bgqa_ex),
        ("tabfact", tf_items, tf_ex),
        ("bbh", bbh_items, bbh_ex_map),
        ("arc_challenge", arc_items, arc_ex),
        ("gsm8k", gsm_items, gsm_ex),
        ("mmlu", mmlu_items, mmlu_ex),
    ]

    print(
        f"3/4 Measuring tokenized prompt lengths & locking few-shot counts "
        f"(<= {MAX_CONTEXT_TOKENS} w/ {MAX_NEW_TOKENS} gen)..."
    )
    rows: list[dict[str, Any]] = []
    audit_by_benchmark: dict[str, Any] = {}
    locked_shots: dict[str, int] = {}
    exemplar_provenance: dict[str, Any] = {}

    for bench_name, items, ex_source in benchmark_groups:
        # Try DEFAULT_FEW_SHOT_K (3), stepping down to 2 if any item overflows context budget
        chosen_k = DEFAULT_FEW_SHOT_K
        fewshot_prompts: list[str] = []
        fewshot_lens: list[int] = []

        for candidate_k in (3, 2):
            cand_prompts = []
            for item in items:
                exs = ex_source[item.subtask] if isinstance(ex_source, dict) else ex_source
                cand_prompts.append(
                    format_plain_few_shot(item.question_body, exs, num_shots=candidate_k)
                )
            cand_lens = [len(tok_1b.encode(p, add_special_tokens=True)) for p in cand_prompts]
            if max(cand_lens) + MAX_NEW_TOKENS <= MAX_CONTEXT_TOKENS:
                chosen_k = candidate_k
                fewshot_prompts = cand_prompts
                fewshot_lens = cand_lens
                break
        else:
            raise RuntimeError(
                f"Benchmark {bench_name!r} still exceeds {MAX_CONTEXT_TOKENS} tokens with "
                f"max_new_tokens={MAX_NEW_TOKENS} even at 2-shot "
                f"(max prompt tokens={max(cand_lens)})."
            )

        locked_shots[bench_name] = chosen_k
        if isinstance(ex_source, dict):
            exemplar_provenance[bench_name] = {
                subtask: [
                    {"source_id": ex.source_id, "y_true": ex.y_true} for ex in ex_list[:chosen_k]
                ]
                for subtask, ex_list in sorted(ex_source.items())
            }
        else:
            exemplar_provenance[bench_name] = [
                {
                    "source_id": ex.source_id,
                    "table_id": ex.table_id,
                    "y_true": ex.y_true,
                }
                for ex in ex_source[:chosen_k]
            ]

        zero_plain_prompts = [format_plain_zero_shot(it.question_body) for it in items]
        zero_plain_lens = [
            len(tok_1b.encode(p, add_special_tokens=True)) for p in zero_plain_prompts
        ]

        zero_chat_prompts = [
            format_chat_zero_shot(it.question_body, benchmark=bench_name, tokenizer=tok_13b)
            for it in items
        ]
        zero_chat_lens = [
            len(tok_13b.encode(p, add_special_tokens=False)) for p in zero_chat_prompts
        ]

        if max(zero_plain_lens) + MAX_NEW_TOKENS > MAX_CONTEXT_TOKENS:
            raise RuntimeError(f"{bench_name} 0-shot plain overflows 4096!")
        if max(zero_chat_lens) + MAX_NEW_TOKENS > MAX_CONTEXT_TOKENS:
            raise RuntimeError(f"{bench_name} 0-shot chat overflows 4096!")

        audit_by_benchmark[bench_name] = {
            "count": len(items),
            "locked_fewshot_k": chosen_k,
            "0shot_plain": _length_stats(zero_plain_lens),
            "0shot_chat": _length_stats(zero_chat_lens),
            f"{chosen_k}shot_plain": _length_stats(fewshot_lens),
        }

        for item, p0, pc, pf, l0, lc, lf in zip(
            items,
            zero_plain_prompts,
            zero_chat_prompts,
            fewshot_prompts,
            zero_plain_lens,
            zero_chat_lens,
            fewshot_lens,
            strict=True,
        ):
            rows.append(
                {
                    "item_id": item.item_id,
                    "tier": item.tier,
                    "benchmark": item.benchmark,
                    "subtask": item.subtask,
                    "answer_type": item.answer_type,
                    "valid_choices": ",".join(item.valid_choices),
                    "question_body": item.question_body,
                    "y_true": item.y_true,
                    "prompt_0shot_plain": p0,
                    "prompt_0shot_chat": pc,
                    "prompt_fewshot_plain": pf,
                    "fewshot_mode": f"{chosen_k}shot",
                    "tokens_0shot_plain": l0,
                    "tokens_0shot_chat": lc,
                    "tokens_fewshot_plain": lf,
                    "rule_depth": item.rule_depth,
                    "bgqa_subset": item.bgqa_subset,
                    "table_id": item.table_id,
                    "table_rows": item.table_rows,
                    "mmlu_subject": item.mmlu_subject,
                }
            )

    df = pl.DataFrame(rows, schema=CANDIDATE_ITEMS_SCHEMA)
    parquet_path = out_dir / "stage1_candidate_items.parquet"
    df.write_parquet(parquet_path)

    # Depth distribution summary for BoardgameQA test sample
    depth_counts: dict[str, int] = defaultdict(int)
    for item in bgqa_items:
        depth_counts[f"depth_{item.rule_depth}"] += 1

    audit_report = {
        "model_metadata": model_meta,
        "dataset_provenance": {
            "bbh_repo": BBH_DATASET_REPO,
            "bbh_revision": BBH_DATASET_REVISION,
            "tabfact_repo": TABFACT_DATASET_REPO,
            "tabfact_revision": TABFACT_DATASET_REVISION,
        },
        "max_context_tokens": MAX_CONTEXT_TOKENS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "total_candidate_items": df.height,
        "locked_fewshot_k_by_benchmark": locked_shots,
        "exemplar_provenance": exemplar_provenance,
        "boardgameqa_subset_count": len(bgqa_subsets),
        "boardgameqa_test_depth_counts": dict(sorted(depth_counts.items())),
        "boardgameqa_subsets": bgqa_subsets,
        "benchmarks": audit_by_benchmark,
    }
    audit_path = out_dir / "stage1_prompt_length_audit.json"
    audit_path.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

    print(f"4/4 Done! Wrote {df.height} candidate items -> {parquet_path}")
    print(f"Audit report -> {audit_path}")
    for b, stats in audit_by_benchmark.items():
        k = stats["locked_fewshot_k"]
        fs = stats[f"{k}shot_plain"]
        print(
            f"  - {b:14s}: n={stats['count']:4d} | locked={k}shot | "
            f"max_0shot={stats['0shot_plain']['max']:4d} | "
            f"max_{k}shot={fs['max']:4d} | overflow={fs['overflow_count']}"
        )


if __name__ == "__main__":
    main()
