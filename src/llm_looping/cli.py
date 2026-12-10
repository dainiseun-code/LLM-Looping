"""Thin Typer CLI entrypoint for LLM-Looping."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from llm_looping.config import DEFAULT_SEED, MAX_NEW_TOKENS
from llm_looping.eval.runner import (
    merge_stage1_shards,
    print_stage1_staircase_summary,
    rescore_stage1_predictions,
    run_stage1_baseline_eval,
    stage1_shard_path,
)

app = typer.Typer(help="LLM-Looping: Looped OLMo-2-1B retrofit & offline CoT distillation.")


@app.command("eval-baseline")
def eval_baseline(
    candidates_parquet: Annotated[
        Path, typer.Option(..., help="Path to frozen stage1_candidate_items.parquet")
    ],
    model_id: Annotated[str, typer.Option(..., help="Hugging Face model ID to evaluate")],
    output_parquet: Annotated[
        Path | None,
        typer.Option(help="Explicit output Parquet path for this run's shard"),
    ] = None,
    shards_dir: Annotated[
        Path | None,
        typer.Option(help="Directory where a unique per-run shard Parquet will be written"),
    ] = None,
    prompt_mode: Annotated[
        str, typer.Option(help="One of: 0shot_chat, 0shot, fewshot")
    ] = "0shot_chat",
    seed: Annotated[int, typer.Option(help="Seed tag for schema provenance")] = DEFAULT_SEED,
    max_new_tokens: Annotated[int, typer.Option(help="Max generated tokens")] = MAX_NEW_TOKENS,
    gpu_memory_utilization: Annotated[
        float, typer.Option(help="vLLM GPU memory utilization")
    ] = 0.90,
    benchmarks: Annotated[
        list[str] | None,
        typer.Option(
            "--benchmark",
            "-b",
            help="Optional benchmark name(s) to evaluate (repeatable); defaults to all",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Re-evaluate and replace existing slices instead of skipping via resume",
        ),
    ] = False,
) -> None:
    """Run Stage 1 baseline evaluation via vLLM and save per-run Parquet predictions."""
    if output_parquet is not None and shards_dir is not None:
        raise typer.BadParameter("Specify only one of --output-parquet or --shards-dir.")
    if output_parquet is not None:
        target_path = output_parquet
    elif shards_dir is not None:
        target_path = stage1_shard_path(
            shards_dir,
            model_id=model_id,
            prompt_mode=prompt_mode,
            seed=seed,
        )
    else:
        raise typer.BadParameter("Specify one of --output-parquet or --shards-dir.")
    run_stage1_baseline_eval(
        candidates_parquet=candidates_parquet,
        output_parquet=target_path,
        model_id=model_id,
        prompt_mode=prompt_mode,
        seed=seed,
        max_new_tokens=max_new_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        benchmarks=benchmarks,
        overwrite=overwrite,
    )
    print_stage1_staircase_summary(target_path)


@app.command("rescore-baseline")
def rescore_baseline(
    candidates_parquet: Annotated[
        Path, typer.Option(..., help="Path to frozen stage1_candidate_items.parquet")
    ],
    predictions_parquet: Annotated[
        Path, typer.Option(..., help="Path to shard or merged predictions Parquet to rescore")
    ],
    output_parquet: Annotated[
        Path | None,
        typer.Option(help="Optional output Parquet path (defaults to updating in place)"),
    ] = None,
    apply_stop_truncation: Annotated[
        bool | None,
        typer.Option(
            "--apply-stop-truncation/--no-apply-stop-truncation",
            help="Override stop-sequence truncation (defaults to auto: off for Instruct models)",
        ),
    ] = None,
) -> None:
    """Re-run strict answer extraction and scoring over saved pred_raw rows offline."""
    target = output_parquet if output_parquet is not None else predictions_parquet
    rescore_stage1_predictions(
        candidates_parquet=candidates_parquet,
        predictions_parquet=predictions_parquet,
        output_parquet=target,
        apply_stop_truncation=apply_stop_truncation,
    )
    print_stage1_staircase_summary(target)


@app.command("merge-baseline")
def merge_baseline(
    shards_dir: Annotated[
        Path, typer.Option(..., help="Directory containing per-run Stage 1 shard Parquets")
    ],
    output_parquet: Annotated[
        Path, typer.Option(..., help="Path to write merged stage1_baseline_predictions.parquet")
    ],
) -> None:
    """Merge per-run Stage 1 shard Parquets and print the staircase & parse-failure summary."""
    merge_stage1_shards(shards_dir=shards_dir, merged_output=output_parquet)
    print_stage1_staircase_summary(output_parquet)


@app.command("summarize-baseline")
def summarize_baseline(
    predictions_parquet: Annotated[
        Path, typer.Option(..., help="Path to stage1_baseline_predictions.parquet")
    ],
) -> None:
    """Print the Stage 1 headroom staircase, parse-failure rate, and BBH 8-subtask table."""
    print_stage1_staircase_summary(predictions_parquet)


if __name__ == "__main__":
    app()
