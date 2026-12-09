"""Unified evaluation runner with per-benchmark atomic Parquet checkpointing & staircase summary."""

from __future__ import annotations

from pathlib import Path

import polars as pl
from rich.console import Console
from rich.table import Table

from llm_looping.config import (
    BBH_ALL_CANDIDATES,
    DEFAULT_SEED,
    EVAL_PREDICTIONS_SCHEMA,
    MAX_NEW_TOKENS,
    TEMPERATURE,
)
from llm_looping.data.parsing import extract_final_answer, score_prediction
from llm_looping.eval.vllm_backend import VLLMBackend


def _load_existing_predictions(output_path: Path) -> pl.DataFrame:
    if output_path.exists():
        return pl.read_parquet(output_path)
    return pl.DataFrame(schema=EVAL_PREDICTIONS_SCHEMA)


def _atomic_write_parquet(df: pl.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp)
    tmp.replace(output_path)


def run_stage1_baseline_eval(
    *,
    candidates_parquet: Path,
    output_parquet: Path,
    model_id: str,
    prompt_mode: str,
    seed: int = DEFAULT_SEED,
    loop_k: int = 1,
    max_new_tokens: int = MAX_NEW_TOKENS,
    gpu_memory_utilization: float = 0.90,
) -> pl.DataFrame:
    """Evaluate `model_id` over frozen Stage 1 candidate items with per-slice resume."""
    if prompt_mode not in {"0shot_chat", "0shot", "fewshot"}:
        raise ValueError(f"Unsupported prompt_mode: {prompt_mode!r}")

    cand_df = pl.read_parquet(candidates_parquet)
    existing = _load_existing_predictions(output_parquet)

    prompt_col = {
        "0shot_chat": "prompt_0shot_chat",
        "0shot": "prompt_0shot_plain",
        "fewshot": "prompt_fewshot_plain",
    }[prompt_mode]
    recorded_mode_col = prompt_mode

    backend = VLLMBackend(
        model_id=model_id,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    use_stops = prompt_mode != "0shot_chat"

    slices = (
        cand_df.select(["benchmark", "subtask"])
        .unique()
        .sort(["benchmark", "subtask"])
        .iter_rows(named=True)
    )

    for sl in slices:
        bench = str(sl["benchmark"])
        subtask = str(sl["subtask"])
        sub_df = cand_df.filter((pl.col("benchmark") == bench) & (pl.col("subtask") == subtask))
        # Resolve exact recorded prompt_mode string (e.g. '3shot' or '2shot' for fewshot)
        if prompt_mode == "fewshot":
            eff_mode = str(sub_df["fewshot_mode"][0])
        elif prompt_mode == "0shot_chat":
            eff_mode = "0shot"
        else:
            eff_mode = recorded_mode_col

        already_done = (
            existing.filter(
                (pl.col("model_id") == model_id)
                & (pl.col("seed") == seed)
                & (pl.col("prompt_mode") == eff_mode)
                & (pl.col("loop_k") == loop_k)
                & (pl.col("benchmark") == bench)
                & (pl.col("subtask") == subtask)
            ).height
            == sub_df.height
        )
        if already_done:
            continue

        prompts = [str(p) for p in sub_df[prompt_col].to_list()]
        outputs = backend.generate(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=TEMPERATURE,
            use_stop_sequences=use_stops,
        )

        rows: list[dict[str, object]] = []
        for item_row, out in zip(sub_df.iter_rows(named=True), outputs, strict=True):
            ans_type = str(item_row["answer_type"])
            y_true = str(item_row["y_true"])
            extracted = extract_final_answer(out.text, answer_type=ans_type)
            correct = score_prediction(extracted, y_true, answer_type=ans_type)
            rows.append(
                {
                    "item_id": str(item_row["item_id"]),
                    "tier": str(item_row["tier"]),
                    "benchmark": bench,
                    "subtask": subtask,
                    "model_id": model_id,
                    "seed": seed,
                    "prompt_mode": eff_mode,
                    "loop_k": loop_k,
                    "y_true": y_true,
                    "pred_raw": out.text,
                    "pred_extracted": extracted,
                    "is_correct": correct,
                    "prompt_tokens": out.prompt_tokens,
                    "gen_tokens": out.gen_tokens,
                    "rule_depth": item_row["rule_depth"],
                    "bgqa_subset": item_row["bgqa_subset"],
                    "table_rows": item_row["table_rows"],
                    "mmlu_subject": item_row["mmlu_subject"],
                }
            )

        slice_df = pl.DataFrame(rows, schema=EVAL_PREDICTIONS_SCHEMA)
        # Drop any partial previous rows for this slice before concatenating
        existing = existing.filter(
            ~(
                (pl.col("model_id") == model_id)
                & (pl.col("seed") == seed)
                & (pl.col("prompt_mode") == eff_mode)
                & (pl.col("loop_k") == loop_k)
                & (pl.col("benchmark") == bench)
                & (pl.col("subtask") == subtask)
            )
        )
        existing = pl.concat([existing, slice_df], how="vertical")
        _atomic_write_parquet(existing, output_parquet)

    return existing


def print_stage1_staircase_summary(predictions_parquet: Path) -> None:
    """Print benchmark accuracies, BoardgameQA depth breakdown, and BBH 8-subtask ranking."""
    df = pl.read_parquet(predictions_parquet)
    console = Console()

    by_bench = (
        df.group_by(["benchmark", "model_id", "prompt_mode"])
        .agg(
            pl.col("is_correct").mean().alias("acc"),
            pl.len().alias("n"),
        )
        .sort(["benchmark", "model_id", "prompt_mode"])
    )
    tbl = Table(title="Stage 1 Baseline Accuracy by Benchmark")
    for col in ("Benchmark", "Model", "Mode", "N", "Accuracy"):
        tbl.add_column(col)
    for row in by_bench.iter_rows(named=True):
        tbl.add_row(
            str(row["benchmark"]),
            str(row["model_id"]),
            str(row["prompt_mode"]),
            str(row["n"]),
            f"{100.0 * float(row['acc']):.2f}%",
        )
    console.print(tbl)

    # BoardgameQA per-depth breakdown
    bgqa = df.filter(pl.col("benchmark") == "boardgameqa")
    if bgqa.height > 0:
        depth_tbl = Table(title="BoardgameQA Accuracy by Rule Depth")
        for col in ("Depth", "Model", "Mode", "N", "Accuracy"):
            depth_tbl.add_column(col)
        grouped = (
            bgqa.group_by(["rule_depth", "model_id", "prompt_mode"])
            .agg(pl.col("is_correct").mean().alias("acc"), pl.len().alias("n"))
            .sort(["rule_depth", "model_id", "prompt_mode"])
        )
        for row in grouped.iter_rows(named=True):
            depth_tbl.add_row(
                str(row["rule_depth"]),
                str(row["model_id"]),
                str(row["prompt_mode"]),
                str(row["n"]),
                f"{100.0 * float(row['acc']):.2f}%",
            )
        console.print(depth_tbl)

    # BBH 8-subtask headroom table
    bbh = df.filter(pl.col("benchmark") == "bbh")
    if bbh.height > 0:
        bbh_tbl = Table(title="BBH 8-Candidate Subtask Breakdown")
        for col in ("Subtask", "Model", "Mode", "Accuracy"):
            bbh_tbl.add_column(col)
        grouped_bbh = (
            bbh.group_by(["subtask", "model_id", "prompt_mode"])
            .agg(pl.col("is_correct").mean().alias("acc"))
            .sort(["subtask", "model_id", "prompt_mode"])
        )
        for row in grouped_bbh.iter_rows(named=True):
            if str(row["subtask"]) in BBH_ALL_CANDIDATES:
                bbh_tbl.add_row(
                    str(row["subtask"]),
                    str(row["model_id"]),
                    str(row["prompt_mode"]),
                    f"{100.0 * float(row['acc']):.2f}%",
                )
        console.print(bbh_tbl)
