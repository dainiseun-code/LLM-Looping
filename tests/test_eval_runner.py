"""Unit tests for Stage 1 runner sharding, exact item-ID resume, and merge safety."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

from llm_looping.config import CANDIDATE_ITEMS_SCHEMA, MAX_NEW_TOKENS, TEMPERATURE
from llm_looping.eval.runner import (
    merge_stage1_shards,
    print_stage1_staircase_summary,
    rescore_stage1_predictions,
    run_stage1_baseline_eval,
    stage1_shard_path,
)
from llm_looping.eval.vllm_backend import GenerationOutput


class _FakeBackend:
    def __init__(self, responses: dict[str, str]) -> None:
        self.responses = responses
        self.calls: list[tuple[list[str], bool]] = []
        self.closed = False

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
        use_stop_sequences: bool = True,
    ) -> list[GenerationOutput]:
        del max_new_tokens, temperature
        prompt_list = list(prompts)
        self.calls.append((prompt_list, use_stop_sequences))
        return [
            GenerationOutput(
                text=self.responses[p],
                prompt_tokens=10,
                gen_tokens=5,
            )
            for p in prompt_list
        ]

    def close(self) -> None:
        self.closed = True


def _write_fake_candidates(path: Path) -> Path:
    rows = [
        {
            "item_id": "bgqa_1",
            "tier": "in_domain",
            "benchmark": "boardgameqa",
            "subtask": "BoardgameQA-Main-depth1",
            "answer_type": "bgqa_tri",
            "valid_choices": "",
            "question_body": "BGQA q1",
            "y_true": "proved",
            "prompt_0shot_plain": "p0_bgqa_1",
            "prompt_0shot_chat": "chat_bgqa_1",
            "prompt_fewshot_plain": "fs_bgqa_1",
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
            "item_id": "arc_1",
            "tier": "near_ood",
            "benchmark": "arc_challenge",
            "subtask": "arc_challenge",
            "answer_type": "mcq_letter",
            "valid_choices": "A,B,C,D",
            "question_body": "ARC q1",
            "y_true": "B",
            "prompt_0shot_plain": "p0_arc_1",
            "prompt_0shot_chat": "chat_arc_1",
            "prompt_fewshot_plain": "fs_arc_1",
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
    df = pl.DataFrame(rows, schema=CANDIDATE_ITEMS_SCHEMA)
    df.write_parquet(path)
    return path


def test_runner_chat_non_truncation_valid_choices_and_resume(tmp_path: Path) -> None:
    cand_path = _write_fake_candidates(tmp_path / "candidates.parquet")
    shards_dir = tmp_path / "shards"
    shard_13b = stage1_shard_path(
        shards_dir,
        model_id="allenai/OLMo-2-1124-13B-Instruct",
        prompt_mode="0shot_chat",
    )

    backend = _FakeBackend(
        {
            # Markdown divider before Final Answer must NOT be truncated in 0shot_chat
            "chat_bgqa_1": "Step 1: Fact 1.\n\n---\n\n**Final Answer**: proved",
            # Out-of-range letter E on A,B,C,D item must become parse failure ("")
            "chat_arc_1": "Final Answer: E",
        }
    )
    df1 = run_stage1_baseline_eval(
        candidates_parquet=cand_path,
        output_parquet=shard_13b,
        model_id="allenai/OLMo-2-1124-13B-Instruct",
        prompt_mode="0shot_chat",
        backend=backend,
    )
    assert len(backend.calls) == 2
    assert all(use_stops is False for _, use_stops in backend.calls)

    by_id = {row["item_id"]: row for row in df1.iter_rows(named=True)}
    assert by_id["bgqa_1"]["pred_extracted"] == "proved"
    assert by_id["bgqa_1"]["is_correct"] == 1
    assert by_id["arc_1"]["pred_extracted"] == ""
    assert by_id["arc_1"]["is_correct"] == 0

    # Resume with exact same item_ids must make 0 backend calls
    backend_resume = _FakeBackend({})
    df2 = run_stage1_baseline_eval(
        candidates_parquet=cand_path,
        output_parquet=shard_13b,
        model_id="allenai/OLMo-2-1124-13B-Instruct",
        prompt_mode="0shot_chat",
        backend=backend_resume,
    )
    assert backend_resume.calls == []
    assert df2.height == 2

    # Corrupting an item_id (same height, wrong item_id) must trigger re-evaluation of that slice
    corrupted = df2.with_columns(
        pl.when(pl.col("item_id") == "arc_1")
        .then(pl.lit("wrong_id"))
        .otherwise(pl.col("item_id"))
        .alias("item_id")
    )
    corrupted.write_parquet(shard_13b)

    backend_fix = _FakeBackend({"chat_arc_1": "Final Answer: B"})
    df3 = run_stage1_baseline_eval(
        candidates_parquet=cand_path,
        output_parquet=shard_13b,
        model_id="allenai/OLMo-2-1124-13B-Instruct",
        prompt_mode="0shot_chat",
        backend=backend_fix,
    )
    assert len(backend_fix.calls) == 1
    assert backend_fix.calls[0][0] == ["chat_arc_1"]
    fixed_arc = df3.filter(pl.col("item_id") == "arc_1").row(0, named=True)
    assert fixed_arc["pred_extracted"] == "B"
    assert fixed_arc["is_correct"] == 1


def test_merge_stage1_shards_and_duplicate_guard(tmp_path: Path) -> None:
    cand_path = _write_fake_candidates(tmp_path / "candidates.parquet")
    shards_dir = tmp_path / "shards"

    shard_13b = stage1_shard_path(
        shards_dir, model_id="allenai/OLMo-2-1124-13B-Instruct", prompt_mode="0shot_chat"
    )
    shard_1b = stage1_shard_path(
        shards_dir, model_id="allenai/OLMo-2-0425-1B", prompt_mode="fewshot"
    )

    run_stage1_baseline_eval(
        candidates_parquet=cand_path,
        output_parquet=shard_13b,
        model_id="allenai/OLMo-2-1124-13B-Instruct",
        prompt_mode="0shot_chat",
        backend=_FakeBackend(
            {"chat_bgqa_1": "Final Answer: proved", "chat_arc_1": "Final Answer: B"}
        ),
    )
    run_stage1_baseline_eval(
        candidates_parquet=cand_path,
        output_parquet=shard_1b,
        model_id="allenai/OLMo-2-0425-1B",
        prompt_mode="fewshot",
        backend=_FakeBackend(
            {"fs_bgqa_1": "Final Answer: proved\n\n---\n\nQuestion:", "fs_arc_1": "Final Answer: A"}
        ),
    )

    merged_path = tmp_path / "stage1_baseline_predictions.parquet"
    merged = merge_stage1_shards(shards_dir, merged_path)
    assert merged.height == 4
    assert set(merged["model_id"].to_list()) == {
        "allenai/OLMo-2-1124-13B-Instruct",
        "allenai/OLMo-2-0425-1B",
    }
    print_stage1_staircase_summary(merged_path)

    # Duplicate shard with overlapping keys must fail loudly
    dup_shard = shards_dir / "duplicate_copy.parquet"
    pl.read_parquet(shard_1b).write_parquet(dup_shard)
    with pytest.raises(RuntimeError, match="duplicate prediction rows"):
        merge_stage1_shards(shards_dir, merged_path)


def test_runner_benchmark_filter_overwrite_and_rescore(tmp_path: Path) -> None:
    cand_path = _write_fake_candidates(tmp_path / "candidates.parquet")
    shard_7b = stage1_shard_path(
        tmp_path / "shards",
        model_id="allenai/OLMo-2-1124-7B-Instruct",
        prompt_mode="0shot_chat",
    )

    # Initial full run with old-style failures on both items
    run_stage1_baseline_eval(
        candidates_parquet=cand_path,
        output_parquet=shard_7b,
        model_id="allenai/OLMo-2-1124-7B-Instruct",
        prompt_mode="0shot_chat",
        backend=_FakeBackend(
            {
                "chat_bgqa_1": "Final Answer: ANSWER",
                "chat_arc_1": "Step 4: Provide the final answer:\nFinal Answer: B",
            }
        ),
    )

    # Unknown benchmark must fail loudly
    with pytest.raises(ValueError, match="Unknown benchmark"):
        run_stage1_baseline_eval(
            candidates_parquet=cand_path,
            output_parquet=shard_7b,
            model_id="allenai/OLMo-2-1124-7B-Instruct",
            prompt_mode="0shot_chat",
            benchmarks=["nonexistent_bench"],
            backend=_FakeBackend({}),
        )

    # Overwrite only boardgameqa; arc_challenge must remain untouched
    backend_bgqa = _FakeBackend({"chat_bgqa_1": "Final Answer: proved"})
    df_updated = run_stage1_baseline_eval(
        candidates_parquet=cand_path,
        output_parquet=shard_7b,
        model_id="allenai/OLMo-2-1124-7B-Instruct",
        prompt_mode="0shot_chat",
        benchmarks=["boardgameqa"],
        overwrite=True,
        backend=backend_bgqa,
    )
    assert len(backend_bgqa.calls) == 1
    assert backend_bgqa.calls[0][0] == ["chat_bgqa_1"]
    by_id = {row["item_id"]: row for row in df_updated.iter_rows(named=True)}
    assert by_id["bgqa_1"]["pred_extracted"] == "proved"
    assert by_id["bgqa_1"]["is_correct"] == 1
    assert by_id["arc_1"]["pred_extracted"] == "B"
    assert by_id["arc_1"]["is_correct"] == 1

    # Simulate an older stale shard with empty pred_extracted and verify offline rescore fixes it
    stale = df_updated.with_columns(
        pl.lit("").alias("pred_extracted"),
        pl.lit(0, dtype=pl.Int64()).alias("is_correct"),
    )
    stale_path = tmp_path / "stale.parquet"
    stale.write_parquet(stale_path)
    rescored = rescore_stage1_predictions(
        candidates_parquet=cand_path,
        predictions_parquet=stale_path,
    )
    rescored_by_id = {row["item_id"]: row for row in rescored.iter_rows(named=True)}
    assert rescored_by_id["bgqa_1"]["pred_extracted"] == "proved"
    assert rescored_by_id["bgqa_1"]["is_correct"] == 1
    assert rescored_by_id["arc_1"]["pred_extracted"] == "B"
    assert rescored_by_id["arc_1"]["is_correct"] == 1

    # Unknown item_id during rescore must fail loudly
    bad = stale.with_columns(pl.lit("unknown_item").alias("item_id"))
    bad_path = tmp_path / "bad.parquet"
    bad.write_parquet(bad_path)
    with pytest.raises(ValueError, match="missing from"):
        rescore_stage1_predictions(
            candidates_parquet=cand_path,
            predictions_parquet=bad_path,
        )
