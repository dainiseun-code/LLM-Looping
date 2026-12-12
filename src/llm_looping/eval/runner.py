"""Unified evaluation runner with per-run Parquet sharding, item-ID resume & staircase summary."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Collection
from pathlib import Path

import polars as pl
from rich.console import Console
from rich.table import Table

from llm_looping.config import (
    BBH_ALL_CANDIDATES,
    BBH_LOCKED_SUBTASKS,
    DEFAULT_SEED,
    EVAL_PREDICTIONS_SCHEMA,
    LOCKED_STAGE5_BENCHMARKS,
    M1_TEACHER_ID,
    MAX_NEW_TOKENS,
    REF_7B_ID,
    REF_13B_ID,
    TEMPERATURE,
)
from llm_looping.data.parsing import extract_final_answer, parse_valid_choices, score_prediction
from llm_looping.eval.looped_backend import LoopedPyTorchBackend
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


def filter_locked_stage5_candidates(df: pl.DataFrame) -> pl.DataFrame:
    """Filter a candidate or prediction frame to the 6 locked benchmarks (5 locked BBH subtasks)."""
    locked_benches = list(LOCKED_STAGE5_BENCHMARKS)
    locked_bbh = list(BBH_LOCKED_SUBTASKS)
    return df.filter(
        pl.col("benchmark").is_in(locked_benches)
        & ((pl.col("benchmark") != "bbh") | pl.col("subtask").is_in(locked_bbh))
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
    locked_only: bool = False,
    overwrite: bool = False,
    backend: GenerationBackend | None = None,
) -> pl.DataFrame:
    """Evaluate `model_id` over frozen candidate items with exact item-ID slice resume."""
    if prompt_mode not in {"0shot_chat", "0shot", "fewshot"}:
        raise ValueError(f"Unsupported prompt_mode: {prompt_mode!r}")

    cand_df = pl.read_parquet(candidates_parquet)
    if locked_only:
        cand_df = filter_locked_stage5_candidates(cand_df)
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


STAGE5_PROVENANCE_SUFFIX = ".provenance.json"
# Trained looped arms: their checkpoints must carry learned loop stabilizers
LOOPED_ARM_IDS = frozenset({"m4", "m5"})


def stage5_provenance_path(output_parquet: Path) -> Path:
    """Return the sidecar JSON recording which checkpoint produced a Stage 5 shard."""
    return output_parquet.with_name(output_parquet.name + STAGE5_PROVENANCE_SUFFIX)


def _normalize_checkpoint_ref(checkpoint_path: str | Path) -> str:
    text = str(checkpoint_path)
    # Local directories are normalized; HF model IDs (e.g. `allenai/OLMo-2-0425-1B`) stay as-is
    return os.path.normpath(text) if os.path.isabs(text) or text.startswith(".") else text


def _atomic_write_json_text(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _check_and_write_stage5_provenance(
    output_parquet: Path,
    *,
    checkpoint_path: str | Path,
    model_id: str,
    prompt_mode: str,
    seed: int,
    loop_k: int,
    overwrite: bool,
) -> None:
    """Refuse to resume a shard produced by a different checkpoint; then record provenance.

    Shard names and resume keys carry model/mode/seed/k only, so without this check a run on a
    different checkpoint (another epoch, or a retrained model) would silently reuse old rows.
    """
    sidecar = stage5_provenance_path(output_parquet)
    payload = {
        "checkpoint_path": _normalize_checkpoint_ref(checkpoint_path),
        "model_id": model_id,
        "prompt_mode": prompt_mode,
        "seed": int(seed),
        "loop_k": int(loop_k),
    }
    if output_parquet.exists() and not overwrite:
        if not sidecar.exists():
            raise RuntimeError(
                f"{output_parquet} exists without a provenance record ({sidecar.name}), so the "
                "checkpoint that produced it is unknown. Re-run with overwrite=True "
                "(--overwrite) or write to a new shards directory."
            )
        recorded = json.loads(sidecar.read_text(encoding="utf-8"))
        if recorded != payload:
            raise RuntimeError(
                f"{output_parquet} was produced by {recorded}, not {payload}. Refusing to "
                "reuse its rows. Use a separate shards directory per checkpoint/epoch, or "
                "overwrite=True (--overwrite) to replace it."
            )
        return
    _atomic_write_json_text(payload, sidecar)


def run_stage5_looped_eval(
    *,
    candidates_parquet: Path,
    output_parquet: Path,
    checkpoint_path: str | Path,
    model_id: str,
    prompt_mode: str = "0shot",
    seed: int = DEFAULT_SEED,
    loop_k: int = 1,
    max_new_tokens: int = MAX_NEW_TOKENS,
    batch_size: int | None = None,
    stop_on_final_answer_newline: bool = False,
    bf16: bool = True,
    tokenizer_id_or_path: str | Path | None = None,
    benchmarks: Collection[str] | None = None,
    locked_only: bool = True,
    overwrite: bool = False,
    backend: GenerationBackend | None = None,
) -> pl.DataFrame:
    """Run Stage 5 unified PyTorch 1B evaluation (M2-M5) over locked held-out benchmarks."""
    if prompt_mode not in {"0shot", "fewshot"}:
        raise ValueError(
            f"Stage 5 1B models use plain-text prompt modes ('0shot' or 'fewshot'); "
            f"got {prompt_mode!r}."
        )
    _check_and_write_stage5_provenance(
        output_parquet,
        checkpoint_path=checkpoint_path,
        model_id=model_id,
        prompt_mode=prompt_mode,
        seed=seed,
        loop_k=loop_k,
        overwrite=overwrite,
    )
    owns_backend = backend is None
    active_backend: GenerationBackend
    if backend is not None:
        active_backend = backend
    else:
        import torch

        dtype = torch.bfloat16 if (bf16 and torch.cuda.is_available()) else torch.float32
        active_backend = LoopedPyTorchBackend(
            checkpoint_path,
            loop_k=loop_k,
            batch_size=batch_size,
            dtype=dtype,
            stop_on_final_answer_newline=stop_on_final_answer_newline,
            tokenizer_id_or_path=tokenizer_id_or_path,
            require_loop_stabilizers=model_id in LOOPED_ARM_IDS,
        )
    try:
        return run_stage1_baseline_eval(
            candidates_parquet=candidates_parquet,
            output_parquet=output_parquet,
            model_id=model_id,
            prompt_mode=prompt_mode,
            seed=seed,
            loop_k=loop_k,
            max_new_tokens=max_new_tokens,
            benchmarks=benchmarks,
            locked_only=locked_only,
            overwrite=overwrite,
            backend=active_backend,
        )
    finally:
        if owns_backend:
            active_backend.close()


def _extract_stage1_reference_rows(stage1_df: pl.DataFrame) -> pl.DataFrame:
    """Extract canonical Stage 1 ceiling/reference rows (M1 32B, 13B, 7B) on locked benchmarks."""
    locked = filter_locked_stage5_candidates(stage1_df)
    m1_rows = locked.filter(
        (pl.col("model_id") == M1_TEACHER_ID)
        & (
            ((pl.col("benchmark") == "boardgameqa") & (pl.col("prompt_mode") == "3shot"))
            | ((pl.col("benchmark") != "boardgameqa") & (pl.col("prompt_mode") == "0shot"))
        )
    )
    ref_rows = locked.filter(
        pl.col("model_id").is_in([REF_13B_ID, REF_7B_ID]) & (pl.col("prompt_mode") == "0shot")
    )
    return pl.concat([m1_rows, ref_rows], how="vertical")


def merge_stage5_eval_shards(
    shards_dir: Path,
    merged_output: Path,
    *,
    stage1_predictions_parquet: Path | None = None,
    locked_only: bool = True,
    candidates_parquet: Path | None = None,
) -> pl.DataFrame:
    """Merge Stage 5 1B shard Parquets (+ optional Stage 1 M1/13B/7B refs) into one file.

    Every Stage 5 run (model_id, seed, prompt_mode, loop_k) must cover exactly the expected item
    set: the (locked) candidate items when `candidates_parquet` is given, otherwise the union of
    items across all runs. Incomplete runs raise instead of reaching the IUT. Shard provenance
    sidecars are collected into `<merged_output>.provenance.json`.
    """
    shard_paths = sorted(p for p in shards_dir.glob("*.parquet") if p.is_file())
    if not shard_paths:
        raise FileNotFoundError(f"No shard Parquet files found in {shards_dir}")

    frames: list[pl.DataFrame] = []
    for path in shard_paths:
        df = _load_existing_predictions(path)
        if locked_only:
            df = filter_locked_stage5_candidates(df)
        frames.append(df)

    _check_stage5_run_completeness(
        pl.concat(frames, how="vertical"),
        candidates_parquet=candidates_parquet,
        locked_only=locked_only,
    )
    provenance = {
        p.name: (
            json.loads(stage5_provenance_path(p).read_text(encoding="utf-8"))
            if stage5_provenance_path(p).exists()
            else None
        )
        for p in shard_paths
    }

    if stage1_predictions_parquet is not None:
        stage1_df = _load_existing_predictions(stage1_predictions_parquet)
        ref_df = _extract_stage1_reference_rows(stage1_df)
        if ref_df.height > 0:
            frames.append(ref_df)

    merged = pl.concat(frames, how="vertical")
    key_cols = ["model_id", "seed", "prompt_mode", "loop_k", "item_id"]
    dup_count = merged.height - merged.unique(subset=key_cols).height
    if dup_count > 0:
        raise RuntimeError(
            f"Detected {dup_count} duplicate prediction rows across Stage 5 shards "
            f"(key={key_cols})."
        )
    merged = merged.sort(["model_id", "seed", "prompt_mode", "loop_k", "benchmark", "item_id"])
    _atomic_write_parquet(merged, merged_output)
    _atomic_write_json_text(provenance, stage5_provenance_path(merged_output))
    return merged


def _check_stage5_run_completeness(
    stage5_df: pl.DataFrame,
    *,
    candidates_parquet: Path | None,
    locked_only: bool,
) -> None:
    run_cols = ["model_id", "seed", "prompt_mode", "loop_k"]
    if candidates_parquet is not None:
        cand = pl.read_parquet(candidates_parquet)
        if locked_only:
            cand = filter_locked_stage5_candidates(cand)
        expected = set(cand["item_id"].to_list())
    else:
        expected = set(stage5_df["item_id"].to_list())
    problems: list[str] = []
    for key, grp in stage5_df.group_by(run_cols, maintain_order=True):
        got = set(grp["item_id"].to_list())
        if got != expected:
            run = dict(zip(run_cols, key, strict=True))
            problems.append(
                f"{run}: {len(got)} of {len(expected)} expected items "
                f"({len(expected - got)} missing, {len(got - expected)} unexpected)"
            )
    if problems:
        raise RuntimeError(
            "Incomplete Stage 5 runs (finish or re-run them before merging):\n  "
            + "\n  ".join(problems)
        )


def print_stage5_eval_summary(predictions_parquet: Path) -> None:
    """Print Stage 5 accuracy, parse-failure, and token summary grouped by model/seed/mode/k."""
    df = pl.read_parquet(predictions_parquet)
    console = Console()

    grouped = (
        df.group_by(["model_id", "seed", "prompt_mode", "loop_k", "benchmark"])
        .agg(
            pl.col("is_correct").mean().alias("acc"),
            (pl.col("pred_extracted") == "").mean().alias("parse_fail"),
            pl.col("gen_tokens").mean().alias("mean_gen_tok"),
            pl.len().alias("n"),
        )
        .sort(["benchmark", "model_id", "seed", "prompt_mode", "loop_k"])
    )
    tbl = Table(title="Stage 5 Evaluation Summary by Benchmark x (Model, Seed, Mode, k)")
    for col in ("Benchmark", "Model", "Seed", "Mode", "k", "N", "Accuracy", "Parse Fail", "GenTok"):
        tbl.add_column(col)
    for row in grouped.iter_rows(named=True):
        tbl.add_row(
            str(row["benchmark"]),
            str(row["model_id"]),
            str(row["seed"]),
            str(row["prompt_mode"]),
            str(row["loop_k"]),
            str(row["n"]),
            f"{100.0 * float(row['acc']):.2f}%",
            f"{100.0 * float(row['parse_fail']):.2f}%",
            f"{float(row['mean_gen_tok']):.1f}",
        )
    console.print(tbl)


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
