"""Thin Typer CLI entrypoint for LLM-Looping."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from llm_looping.config import DEFAULT_SEED, MAX_NEW_TOKENS
from llm_looping.eval.runner import print_stage1_staircase_summary, run_stage1_baseline_eval

app = typer.Typer(help="LLM-Looping: Looped OLMo-2-1B retrofit & offline CoT distillation.")


@app.command("eval-baseline")
def eval_baseline(
    candidates_parquet: Annotated[
        Path, typer.Option(..., help="Path to frozen stage1_candidate_items.parquet")
    ],
    output_parquet: Annotated[
        Path, typer.Option(..., help="Path to stage1_baseline_predictions.parquet")
    ],
    model_id: Annotated[str, typer.Option(..., help="Hugging Face model ID to evaluate")],
    prompt_mode: Annotated[
        str, typer.Option("0shot_chat", help="One of: 0shot_chat, 0shot, fewshot")
    ] = "0shot_chat",
    seed: Annotated[int, typer.Option(help="Seed tag for schema provenance")] = DEFAULT_SEED,
    max_new_tokens: Annotated[int, typer.Option(help="Max generated tokens")] = MAX_NEW_TOKENS,
    gpu_memory_utilization: Annotated[
        float, typer.Option(help="vLLM GPU memory utilization")
    ] = 0.90,
) -> None:
    """Run Stage 1 baseline evaluation via vLLM and save per-question Parquet predictions."""
    run_stage1_baseline_eval(
        candidates_parquet=candidates_parquet,
        output_parquet=output_parquet,
        model_id=model_id,
        prompt_mode=prompt_mode,
        seed=seed,
        max_new_tokens=max_new_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    print_stage1_staircase_summary(output_parquet)


@app.command("summarize-baseline")
def summarize_baseline(
    predictions_parquet: Annotated[
        Path, typer.Option(..., help="Path to stage1_baseline_predictions.parquet")
    ],
) -> None:
    """Print the Stage 1 headroom staircase and BBH 8-subtask table."""
    print_stage1_staircase_summary(predictions_parquet)


if __name__ == "__main__":
    app()
