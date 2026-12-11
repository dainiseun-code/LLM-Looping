"""Thin Typer CLI entrypoint for LLM-Looping."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from llm_looping.config import (
    DEFAULT_SEED,
    M1_TEACHER_ID,
    MAX_NEW_TOKENS,
    STAGE2_BGQA_CELL_CAP,
    STAGE2_DEPTH3_MAX_RETRIES,
    STAGE2_TABFACT_CLASS_CAP,
    STAGE2_TABFACT_MAX_PER_TABLE,
)
from llm_looping.data.cot_gen import generate_stage2_cot
from llm_looping.data.neutral_match import build_neutral_matched_corpus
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


@app.command("gen-cot")
def gen_cot(
    output_dir: Annotated[
        Path, typer.Option(..., help="Directory for Stage 2 CoT Parquets, raw chunks, and summary")
    ],
    model_id: Annotated[
        str, typer.Option(help="Teacher Hugging Face model ID (M1)")
    ] = M1_TEACHER_ID,
    exclude_test_parquet: Annotated[
        Path | None,
        typer.Option(help="Optional stage1_candidate_items.parquet for extra test exclusion"),
    ] = None,
    seed: Annotated[int, typer.Option(help="Deterministic stratification seed")] = DEFAULT_SEED,
    max_new_tokens: Annotated[int, typer.Option(help="Max generated tokens")] = MAX_NEW_TOKENS,
    bgqa_cell_cap: Annotated[
        int, typer.Option(help="Max verified BoardgameQA traces per (depth, subset, label)")
    ] = STAGE2_BGQA_CELL_CAP,
    tabfact_class_cap: Annotated[
        int, typer.Option(help="Max verified TabFact traces per class")
    ] = STAGE2_TABFACT_CLASS_CAP,
    tabfact_max_per_table: Annotated[
        int, typer.Option(help="Max verified TabFact traces per table_id")
    ] = STAGE2_TABFACT_MAX_PER_TABLE,
    max_depth3_retries: Annotated[
        int, typer.Option(help="Max stochastic retries on failed depth-3 proof-checked items")
    ] = STAGE2_DEPTH3_MAX_RETRIES,
    gpu_memory_utilization: Annotated[
        float, typer.Option(help="vLLM GPU memory utilization")
    ] = 0.90,
) -> None:
    """Run resumable Stage 2 M1 offline CoT distillation, proof checks, retries, and capping."""
    summary = generate_stage2_cot(
        output_dir=output_dir,
        model_id=model_id,
        exclude_test_parquet=exclude_test_parquet,
        seed=seed,
        max_new_tokens=max_new_tokens,
        bgqa_cell_cap=bgqa_cell_cap,
        tabfact_class_cap=tabfact_class_cap,
        tabfact_max_per_table=tabfact_max_per_table,
        max_depth3_retries=max_depth3_retries,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    typer.echo(json.dumps(summary, indent=2))


@app.command("prep-neutral")
def prep_neutral(
    cot_parquet: Annotated[
        Path, typer.Option(..., help="Path to verified stage2_cot_train.parquet (or val)")
    ],
    output_parquet: Annotated[
        Path, typer.Option(..., help="Output path for stage2_neutral_train.parquet (or val)")
    ],
    test_candidates_parquet: Annotated[
        Path | None,
        typer.Option(help="Path to stage1_candidate_items.parquet for 13-gram decontamination"),
    ] = None,
    exclude_neutral_parquet: Annotated[
        Path | None,
        typer.Option(
            help="Optional existing neutral Parquet whose source_doc_ids must be excluded (for val)"
        ),
    ] = None,
    seed: Annotated[int, typer.Option(help="Deterministic slice-offset seed")] = DEFAULT_SEED,
    split_tag: Annotated[str, typer.Option(help="Split tag for neutral item IDs")] = "train",
) -> None:
    """Build M4 FineWeb-Edu (P_j + C_j) length-matched neutral corpus with 13-gram filtering."""
    exclude_docs: set[str] = set()
    if exclude_neutral_parquet is not None:
        import polars as pl

        exclude_docs = {
            str(d) for d in pl.read_parquet(exclude_neutral_parquet)["source_doc_id"].to_list()
        }
    summary = build_neutral_matched_corpus(
        cot_parquet=cot_parquet,
        output_parquet=output_parquet,
        test_candidates_parquet=test_candidates_parquet,
        seed=seed,
        exclude_doc_ids=exclude_docs,
        split_tag=split_tag,
    )
    typer.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
