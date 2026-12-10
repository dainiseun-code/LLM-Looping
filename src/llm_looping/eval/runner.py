"""Unified evaluation runner with per-run Parquet sharding, item-ID resume & staircase summary."""

from __future__ import annotations

import os
import re
from collections.abc import Collection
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
from llm_looping.data.parsing import extract_final_answer, parse_valid_choices, score_prediction
from llm_looping.eval.vllm_backend import GenerationBackend, VLLMBackend

_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _slugify(value: str) -> str:
    return _SLUG_RE.sub("__", value.strip()).strip("_")


def stage1_shard_path(
    shards_dir: Path,
    *,
    model_id: str,
    prompt_mode: str,
    seed: int = DEFAULT_SEED,
    loop_k: int = 1,
) -> Path:
    """Return the unique per-run shard Parquet path so concurrent Colab sessions never collide."""
    model_slug = _slugify(model_id)
    mode_slug = _slugify(prompt_mode)
    return shards_dir / f"{model_slug}__{mode_slug}__seed{seed}__k{loop_k}.parquet"


def _load_existing_predictions(output_path: Path) -> pl.DataFrame:
    if output_path.exists():
        df = pl.read_parquet(output_path)
        missing_cols = set(EVAL_PREDICTIONS_SCHEMA) - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"Existing predictions Parquet {output_path} is missing columns: "
                f"{sorted(missing_cols)}"
            )
        return df.select(list(EVAL_PREDICTIONS_SCHEMA.keys()))
    return pl.DataFrame(schema=EVAL_PREDICTIONS_SCHEMA)


def _atomic_write_parquet(df: pl.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(f"{output_path.name}.{os.getpid()}.tmp")
    df.write_parquet(tmp)
    tmp.replace(output_path)


def _slice_mask(
    *,
    model_id: str,
    seed: int,
    eff_mode: str,
    loop_k: int,
    bench: str,
    subtask: str,
) -> pl.Expr:
    return (
        (pl.col("model_id") == model_id)
        & (pl.col("seed") == seed)
        & (pl.col("prompt_mode") == eff_mode)
        & (pl.col("loop_k") == loop_k)
        & (pl.col("benchmark") == bench)
        & (pl.col("subtask") == subtask)
    )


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
    benchmarks: Collection[str] | None = None,
    overwrite: bool = False,
    backend: GenerationBackend | None = None,
) -> pl.DataFrame:
    """Evaluate `model_id` over frozen Stage 1 candidate items with exact item-ID slice resume."""
    if prompt_mode not in {"0shot_chat", "0shot", "fewshot"}:
        raise ValueError(f"Unsupported prompt_mode: {prompt_mode!r}")

    cand_df = pl.read_parquet(candidates_parquet)
    if benchmarks is not None:
        requested = {b.strip() for b in benchmarks if b.strip()}
        if not requested:
            raise ValueError("benchmarks filter must contain at least one non-empty benchmark name")
        available = set(cand_df["benchmark"].unique().to_list())
        unknown = sorted(requested - available)
        if unknown:
            raise ValueError(
                f"Unknown benchmark(s) {unknown}; available benchmarks: {sorted(available)}"
            )
        cand_df = cand_df.filter(pl.col("benchmark").is_in(sorted(requested)))

    existing = _load_existing_predictions(output_parquet)

    prompt_col = {
        "0shot_chat": "prompt_0shot_chat",
        "0shot": "prompt_0shot_plain",
        "fewshot": "prompt_fewshot_plain",
    }[prompt_mode]

    use_stops = prompt_mode != "0shot_chat"
    slices = list(
        cand_df.select(["benchmark", "subtask"])
        .unique()
        .sort(["benchmark", "subtask"])
        .iter_rows(named=True)
    )

    # Check if any slice actually needs generation before spinning up vLLM
    pending_slices: list[tuple[str, str, str, pl.DataFrame, pl.Expr]] = []
    for sl in slices:
        bench = str(sl["benchmark"])
        subtask = str(sl["subtask"])
        sub_df = cand_df.filter((pl.col("benchmark") == bench) & (pl.col("subtask") == subtask))
        if prompt_mode == "fewshot":
            eff_mode = str(sub_df["fewshot_mode"][0])
        elif prompt_mode == "0shot_chat":
            eff_mode = "0shot"
        else:
            eff_mode = prompt_mode

        mask = _slice_mask(
            model_id=model_id,
            seed=seed,
            eff_mode=eff_mode,
            loop_k=loop_k,
            bench=bench,
            subtask=subtask,
        )
        if not overwrite:
            existing_slice = existing.filter(mask)
            expected_ids = set(sub_df["item_id"].to_list())
            existing_ids = set(existing_slice["item_id"].to_list())
            if existing_slice.height == sub_df.height and existing_ids == expected_ids:
                continue
        pending_slices.append((bench, subtask, eff_mode, sub_df, mask))

    if not pending_slices:
        return existing

    owns_backend = backend is None
    active_backend: GenerationBackend = (
        backend
        if backend is not None
        else VLLMBackend(
            model_id=model_id,
            gpu_memory_utilization=gpu_memory_utilization,
        )
    )

    try:
        for bench, subtask, eff_mode, sub_df, mask in pending_slices:
            prompts = [str(p) for p in sub_df[prompt_col].to_list()]
            outputs = active_backend.generate(
                prompts,
                max_new_tokens=max_new_tokens,
                temperature=TEMPERATURE,
                use_stop_sequences=use_stops,
            )

            rows: list[dict[str, object]] = []
            for item_row, out in zip(sub_df.iter_rows(named=True), outputs, strict=True):
                ans_type = str(item_row["answer_type"])
                y_true = str(item_row["y_true"])
                valid_choices = parse_valid_choices(
                    str(item_row["valid_choices"]) if item_row.get("valid_choices") else None
                )
                extracted = extract_final_answer(
                    out.text,
                    answer_type=ans_type,
                    apply_stop_truncation=use_stops,
                    valid_choices=valid_choices,
                )
                correct = score_prediction(
                    extracted,
                    y_true,
                    answer_type=ans_type,
                    valid_choices=valid_choices,
                )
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
            existing = existing.filter(~mask)
            existing = pl.concat([existing, slice_df], how="vertical")
            _atomic_write_parquet(existing, output_parquet)
    finally:
        if owns_backend:
            active_backend.close()

    return existing


def rescore_stage1_predictions(
    *,
    candidates_parquet: Path,
    predictions_parquet: Path,
    output_parquet: Path | None = None,
    apply_stop_truncation: bool | None = None,
) -> pl.DataFrame:
    """Re-run strict answer extraction and scoring over saved `pred_raw` rows offline."""
    pred_df = _load_existing_predictions(predictions_parquet)
    cand_df = pl.read_parquet(candidates_parquet).select(
        ["item_id", "answer_type", "valid_choices"]
    )
    cand_lookup: dict[str, tuple[str, tuple[str, ...] | None]] = {
        str(row["item_id"]): (
            str(row["answer_type"]),
            parse_valid_choices(str(row["valid_choices"]) if row.get("valid_choices") else None),
        )
        for row in cand_df.iter_rows(named=True)
    }

    missing_ids = sorted(set(pred_df["item_id"].to_list()) - set(cand_lookup))
    if missing_ids:
        raise ValueError(
            f"Predictions contain {len(missing_ids)} item_id(s) missing from "
            f"{candidates_parquet} (e.g. {missing_ids[:3]})."
        )

    new_extracted: list[str] = []
    new_correct: list[int] = []
    for row in pred_df.iter_rows(named=True):
        ans_type, valid_choices = cand_lookup[str(row["item_id"])]
        use_stops = (
            apply_stop_truncation
            if apply_stop_truncation is not None
            else ("instruct" not in str(row["model_id"]).lower())
        )
        extracted = extract_final_answer(
            str(row["pred_raw"]),
            answer_type=ans_type,
            apply_stop_truncation=use_stops,
            valid_choices=valid_choices,
        )
        correct = score_prediction(
            extracted,
            str(row["y_true"]),
            answer_type=ans_type,
            valid_choices=valid_choices,
        )
        new_extracted.append(extracted)
        new_correct.append(correct)

    rescored = pred_df.with_columns(
        pl.Series("pred_extracted", new_extracted, dtype=pl.Utf8()),
        pl.Series("is_correct", new_correct, dtype=pl.Int64()),
    ).select(list(EVAL_PREDICTIONS_SCHEMA.keys()))

    target = output_parquet if output_parquet is not None else predictions_parquet
    _atomic_write_parquet(rescored, target)
    return rescored


def merge_stage1_shards(shards_dir: Path, merged_output: Path) -> pl.DataFrame:
    """Merge per-run Stage 1 shard Parquets into one canonical predictions file without clobber."""
    shard_paths = sorted(p for p in shards_dir.glob("*.parquet") if p.is_file())
    if not shard_paths:
        raise FileNotFoundError(f"No shard Parquet files found in {shards_dir}")

    frames = [_load_existing_predictions(path) for path in shard_paths]
    merged = pl.concat(frames, how="vertical")
    key_cols = ["model_id", "seed", "prompt_mode", "loop_k", "item_id"]
    dup_count = merged.height - merged.unique(subset=key_cols).height
    if dup_count > 0:
        raise RuntimeError(
            f"Detected {dup_count} duplicate prediction rows across shards in {shards_dir} "
            f"(key={key_cols})."
        )
    merged = merged.sort(["model_id", "seed", "prompt_mode", "loop_k", "benchmark", "item_id"])
    _atomic_write_parquet(merged, merged_output)
    return merged


def _render_metric_table(
    console: Console,
    *,
    title: str,
    group_col: str,
    group_header: str,
    df: pl.DataFrame,
    include_n: bool = True,
    allowed_groups: set[str] | None = None,
) -> None:
    grouped = (
        df.group_by([group_col, "model_id", "prompt_mode"])
        .agg(
            pl.col("is_correct").mean().alias("acc"),
            (pl.col("pred_extracted") == "").mean().alias("parse_fail"),
            pl.len().alias("n"),
        )
        .sort([group_col, "model_id", "prompt_mode"])
    )
    tbl = Table(title=title)
    cols = [group_header, "Model", "Mode"]
    if include_n:
        cols.append("N")
    cols.extend(["Accuracy", "Parse Fail"])
    for col in cols:
        tbl.add_column(col)

    for row in grouped.iter_rows(named=True):
        group_val = str(row[group_col])
        if allowed_groups is not None and group_val not in allowed_groups:
            continue
        cells = [group_val, str(row["model_id"]), str(row["prompt_mode"])]
        if include_n:
            cells.append(str(row["n"]))
        cells.append(f"{100.0 * float(row['acc']):.2f}%")
        cells.append(f"{100.0 * float(row['parse_fail']):.2f}%")
        tbl.add_row(*cells)
    console.print(tbl)


def print_stage1_staircase_summary(predictions_parquet: Path) -> None:
    """Print benchmark accuracy, parse-failure rate, BoardgameQA depth, and BBH 8-subtask tables."""
    df = pl.read_parquet(predictions_parquet)
    console = Console()

    _render_metric_table(
        console,
        title="Stage 1 Baseline Accuracy & Parse Failure by Benchmark",
        group_col="benchmark",
        group_header="Benchmark",
        df=df,
    )

    bgqa = df.filter(pl.col("benchmark") == "boardgameqa")
    if bgqa.height > 0:
        _render_metric_table(
            console,
            title="BoardgameQA Accuracy & Parse Failure by Rule Depth",
            group_col="rule_depth",
            group_header="Depth",
            df=bgqa,
        )

    bbh = df.filter(pl.col("benchmark") == "bbh")
    if bbh.height > 0:
        _render_metric_table(
            console,
            title="BBH 8-Candidate Subtask Breakdown",
            group_col="subtask",
            group_header="Subtask",
            df=bbh,
            include_n=False,
            allowed_groups=set(BBH_ALL_CANDIDATES),
        )
