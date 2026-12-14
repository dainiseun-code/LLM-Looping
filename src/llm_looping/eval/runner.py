"""Unified evaluation runner with per-run Parquet sharding, item-ID resume & staircase summary."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import time
from collections.abc import Collection
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
from rich.console import Console
from rich.table import Table

from llm_looping.config import (
    BASE_1B_ID,
    BBH_ALL_CANDIDATES,
    BBH_LOCKED_SUBTASKS,
    DEFAULT_SEED,
    EVAL_PREDICTIONS_SCHEMA,
    LOCKED_STAGE5_BENCHMARKS,
    M1_TEACHER_ID,
    MAX_NEW_TOKENS,
    REF_7B_ID,
    REF_13B_ID,
    STAGE5_GENERATION_SEMANTICS_VERSION,
    STAGE5_MAX_KV_CACHE_GIB,
    STAGE5_STOP_CHECK_INTERVAL,
    TEMPERATURE,
)
from llm_looping.data.parsing import extract_final_answer, parse_valid_choices, score_prediction
from llm_looping.data.prompts import STOP_SEQUENCES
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


def _pending_waves(
    candidates: pl.DataFrame,
    existing: pl.DataFrame,
    *,
    model_id: str,
    seed: int,
    loop_k: int,
    mode: str,
    length_col: str,
    wave_size: int,
) -> list[tuple[str, str, pl.DataFrame, pl.Expr]]:
    if wave_size < 1:
        raise ValueError("wave_size must be positive")
    effective = pl.col("fewshot_mode") if mode == "fewshot" else pl.lit("0shot")
    expected = candidates.with_columns(
        effective.alias("prompt_mode"),
        pl.lit(model_id).alias("model_id"),
        pl.lit(seed, dtype=pl.Int64).alias("seed"),
        pl.lit(loop_k, dtype=pl.Int64).alias("loop_k"),
    )
    keys = [
        "item_id",
        "benchmark",
        "subtask",
        "prompt_mode",
        "model_id",
        "seed",
        "loop_k",
        "y_true",
    ]
    for frame in (expected, existing):
        if frame["item_id"].null_count() or frame["item_id"].n_unique() != frame.height:
            raise ValueError("Missing or duplicate Stage 5 item IDs")
    if existing.join(expected.select(keys), on=keys, how="anti").height:
        raise ValueError("Unexpected item IDs or incompatible Stage 5 row metadata")
    pending = expected.join(existing.select("item_id"), on="item_id", how="anti")
    waves = []
    pending = pending.sort(["benchmark", "prompt_mode", length_col, "item_id"])
    for group in pending.partition_by(["benchmark", "prompt_mode"], maintain_order=True):
        for wave in group.iter_slices(wave_size):
            # Each wave only contains unseen IDs; never replace completed subtasks.
            waves.append(
                (str(wave["benchmark"][0]), str(wave["prompt_mode"][0]), wave, pl.lit(False))
            )
    return waves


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
    wave_size: int | None = None,
) -> pl.DataFrame:
    """Evaluate `model_id` over frozen candidate items with exact item-ID slice resume."""
    if prompt_mode not in {"0shot_chat", "0shot", "fewshot"}:
        raise ValueError(f"Unsupported prompt_mode: {prompt_mode!r}")

    cand_df = pl.read_parquet(candidates_parquet)
    if locked_only:
        cand_df = filter_locked_stage5_candidates(cand_df)
    all_candidates = cand_df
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

    existing = (
        pl.DataFrame(schema=EVAL_PREDICTIONS_SCHEMA)
        if (overwrite and wave_size is not None)
        else _load_existing_predictions(output_parquet)
    )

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
    pending_slices: list[tuple[str, str, pl.DataFrame, pl.Expr]] = []
    if wave_size is not None:
        pending_slices = _pending_waves(
            all_candidates,
            existing,
            model_id=model_id,
            seed=seed,
            loop_k=loop_k,
            mode=prompt_mode,
            length_col=prompt_col.replace("prompt_", "tokens_", 1),
            wave_size=wave_size,
        )
        selected = set(cand_df["benchmark"])
        pending_slices = [w for w in pending_slices if w[0] in selected]
        slices = []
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
        pending_slices.append((bench, eff_mode, sub_df, mask))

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
        began = time.monotonic()
        total = sum(s[2].height for s in pending_slices)
        completed = generated = 0
        for number, (bench, eff_mode, sub_df, mask) in enumerate(pending_slices, 1):
            if wave_size:
                print(
                    f"[eval] {model_id} k={loop_k} {eff_mode} {bench} "
                    f"wave {number}/{len(pending_slices)}",
                    file=sys.stderr,
                )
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
                        "subtask": str(item_row["subtask"]),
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
            if wave_size:
                completed += len(outputs)
                generated += sum(o.gen_tokens for o in outputs)
                elapsed = max(1e-6, time.monotonic() - began)
                print(
                    f"[eval] {bench} saved={existing.height}/{all_candidates.height} "
                    f"elapsed={elapsed:.1f}s prompts/s={completed / elapsed:.2f} "
                    f"tokens/s={generated / elapsed:.1f} "
                    f"ETA={elapsed * (total - completed) / completed:.0f}s",
                    file=sys.stderr,
                )
                if number == len(pending_slices) or pending_slices[number][0] != bench:
                    done = existing.filter(pl.col("benchmark") == bench)
                    accuracy = done.select(pl.col("is_correct").mean()).item()
                    print(
                        f"[eval] {bench} n={done.height} accuracy={accuracy:.2%}", file=sys.stderr
                    )
        if wave_size and cand_df.join(existing, on="item_id", how="anti").height:
            raise RuntimeError("Incomplete Stage 5 wave coverage")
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


CHECKPOINT_MANIFEST_FILENAME = "checkpoint_sha256_manifest.json"
_MANIFEST_REHASH_MAX_BYTES = 16 * 1024 * 1024
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def resolve_artifact(
    ref: str | Path,
    *,
    revision: str | None = None,
    canonical_path: str | Path | None = None,
) -> tuple[str, str | dict[str, str]]:
    """Pin Hub downloads to immutable commits; verify/cache local checkpoint SHA-256 manifests."""
    path = Path(ref)
    if path.is_dir():
        asset_paths = [
            p
            for p in sorted(path.iterdir())
            if p.is_file()
            and p.name != CHECKPOINT_MANIFEST_FILENAME
            and p.suffix in {".json", ".bin", ".safetensors", ".pt", ".model", ".txt", ".jinja"}
        ]
        manifest_path = path / CHECKPOINT_MANIFEST_FILENAME
        cached_entries: dict[str, dict[str, Any]] = {}
        if manifest_path.exists():
            try:
                raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                if (
                    isinstance(raw, dict)
                    and raw.get("version") == 1
                    and isinstance(raw.get("files"), dict)
                ):
                    cached_entries = raw["files"]
            except (OSError, json.JSONDecodeError):
                cached_entries = {}

        new_entries: dict[str, dict[str, Any]] = {}
        digests: dict[str, str] = {}
        dirty = not manifest_path.exists() or set(cached_entries) != {p.name for p in asset_paths}
        for p in asset_paths:
            stat = p.stat()
            cached = cached_entries.get(p.name)
            reuse_cached = (
                isinstance(cached, dict)
                and stat.st_size > _MANIFEST_REHASH_MAX_BYTES
                and cached.get("size") == stat.st_size
                and cached.get("mtime_ns") == stat.st_mtime_ns
                and isinstance(cached.get("sha256"), str)
            )
            digest = (
                str(cached["sha256"]) if reuse_cached and cached is not None else file_sha256(p)
            )
            if (
                not isinstance(cached, dict)
                or cached.get("sha256") != digest
                or cached.get("size") != stat.st_size
                or cached.get("mtime_ns") != stat.st_mtime_ns
            ):
                dirty = True
            digests[p.name] = digest
            new_entries[p.name] = {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": digest,
            }
        if dirty:
            with contextlib.suppress(OSError):
                _atomic_write_json_text({"version": 1, "files": new_entries}, manifest_path)
        resolved_source = (
            _normalize_checkpoint_ref(canonical_path)
            if canonical_path is not None
            else str(path.resolve())
        )
        return resolved_source, digests
    if path.is_absolute() or str(ref).startswith("."):
        # Missing local paths fail at model load; never send them to the Hub.
        return str(path), {}
    if revision is not None and _HEX_SHA_RE.match(revision.strip()):
        return str(ref), revision.strip()
    from huggingface_hub import model_info

    sha = model_info(str(ref), revision=revision).sha
    if not sha:
        raise RuntimeError(f"Cannot resolve immutable revision for {ref}")
    return str(ref), sha


def _check_and_write_stage5_provenance(
    output_parquet: Path,
    *,
    checkpoint_path: str | Path,
    model_id: str,
    prompt_mode: str,
    seed: int,
    loop_k: int,
    overwrite: bool,
    compatibility: dict[str, Any],
    environment: dict[str, Any],
    record_session: bool = True,
) -> dict[str, Any]:
    """Refuse to resume a shard produced by a different checkpoint; then record provenance.

    Shard names and resume keys carry model/mode/seed/k only, so without this check a run on a
    different checkpoint (another epoch, or a retrained model) would silently reuse old rows.
    """
    sidecar = stage5_provenance_path(output_parquet)
    compatibility.update(
        {
            "checkpoint_path": _normalize_checkpoint_ref(checkpoint_path),
            "model_id": model_id,
            "prompt_mode": prompt_mode,
            "seed": int(seed),
            "loop_k": int(loop_k),
        }
    )
    sessions: list[dict[str, Any]] = []
    if output_parquet.exists() and not overwrite:
        if not sidecar.exists():
            raise RuntimeError(
                f"{output_parquet} exists without a provenance record ({sidecar.name}), so the "
                "checkpoint that produced it is unknown. Re-run with overwrite=True "
                "(--overwrite) or write to a new shards directory."
            )
        recorded = json.loads(sidecar.read_text(encoding="utf-8"))
        if recorded.get("compatibility") != compatibility or recorded.get("version") != 1:
            raise RuntimeError(
                f"{output_parquet} has incompatible provenance. Refusing to "
                "reuse its rows. Use a separate shards directory per checkpoint/epoch, or "
                "overwrite=True (--overwrite) to replace it."
            )
        sessions = recorded["sessions"]
        if not record_session:
            return recorded
        if sessions and sessions[-1]["environment"] != environment:
            print("[eval] resuming with a changed runtime environment", file=sys.stderr)
    if overwrite and output_parquet.exists():
        # Clear rows BEFORE publishing new provenance, even if interrupted mid-overwrite.
        _atomic_write_parquet(pl.DataFrame(schema=EVAL_PREDICTIONS_SCHEMA), output_parquet)
    sessions.append(
        {
            "start": datetime.now(UTC).isoformat(),
            "environment": environment,
            "initial_rows": _load_existing_predictions(output_parquet).height,
        }
    )
    payload = {
        "version": 1,
        "checkpoint_path": compatibility["checkpoint_path"],
        "compatibility": compatibility,
        "sessions": sessions,
    }
    _atomic_write_json_text(payload, sidecar)
    return payload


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
    max_kv_cache_gb: float | None = STAGE5_MAX_KV_CACHE_GIB,
    wave_size: int = 256,
    stop_on_final_answer_newline: bool = False,
    bf16: bool = True,
    compile_decode: bool = False,
    compile_dynamic: bool = False,
    stop_check_interval: int = STAGE5_STOP_CHECK_INTERVAL,
    tokenizer_id_or_path: str | Path | None = None,
    revision: str | None = None,
    canonical_checkpoint_path: str | Path | None = None,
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
    import torch

    if wave_size < 1:
        raise ValueError("wave_size must be positive")
    if overwrite and benchmarks is not None:
        raise ValueError("Use a separate output shard for a subset overwrite")
    dtype = torch.bfloat16 if (bf16 and torch.cuda.is_available()) else torch.float32
    if backend is None:
        source, model_id_hash = resolve_artifact(
            checkpoint_path,
            revision=revision,
            canonical_path=canonical_checkpoint_path,
        )
        load_ref = str(checkpoint_path) if Path(checkpoint_path).is_dir() else source
        tok = tokenizer_id_or_path or load_ref
        if (
            tokenizer_id_or_path is None
            and Path(load_ref).is_dir()
            and not any(
                (Path(load_ref) / name).exists()
                for name in ("tokenizer.json", "tokenizer_config.json")
            )
        ):
            tok = BASE_1B_ID
        tok_source, tok_hash = (
            (source, model_id_hash)
            if str(tok) == load_ref
            else resolve_artifact(tok, revision=revision if str(tok) == BASE_1B_ID else None)
        )
        tok_load_ref = str(tok) if Path(tok).is_dir() else tok_source
    else:
        source = _normalize_checkpoint_ref(
            canonical_checkpoint_path if canonical_checkpoint_path is not None else checkpoint_path
        )
        load_ref = source
        tok_source = str(tokenizer_id_or_path or source)
        tok_load_ref = tok_source
        model_id_hash = tok_hash = f"injected:{type(backend).__qualname__}"
    owns_backend = backend is None
    active_backend: GenerationBackend
    if backend is not None:
        active_backend = backend
    else:
        active_backend = LoopedPyTorchBackend(
            load_ref,
            loop_k=loop_k,
            batch_size=batch_size,
            max_kv_cache_gb=max_kv_cache_gb,
            dtype=dtype,
            stop_on_final_answer_newline=stop_on_final_answer_newline,
            tokenizer_id_or_path=tok_load_ref,
            revision=model_id_hash if isinstance(model_id_hash, str) else None,
            tokenizer_revision=tok_hash if isinstance(tok_hash, str) else None,
            require_loop_stabilizers=model_id in LOOPED_ARM_IDS,
            compile_decode=compile_decode,
            compile_dynamic=compile_dynamic,
            stop_check_interval=stop_check_interval,
        )
    candidate_hash = file_sha256(candidates_parquet)
    compat = {
        "checkpoint_fingerprint": model_id_hash,
        "tokenizer": tok_source,
        "tokenizer_fingerprint": tok_hash,
        "candidate_dataset_sha256": candidate_hash,
        "max_new_tokens": max_new_tokens,
        "stop_sequences": list(STOP_SEQUENCES),
        "stop_on_final_answer_newline": stop_on_final_answer_newline,
        "locked_only": locked_only,
        "inference_dtype": str(dtype),
        "generation_semantics_version": STAGE5_GENERATION_SEMANTICS_VERSION,
    }
    env = {
        "source_commit": os.getenv("LLM_LOOPING_SOURCE_COMMIT"),
        "torch": str(torch.__version__),
        "transformers": importlib.metadata.version("transformers"),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "batch_size": getattr(active_backend, "batch_size", batch_size),
        "wave_size": wave_size,
        "max_kv_cache_gib": max_kv_cache_gb,
        "static_kv_cache": bool(getattr(active_backend, "static_kv_cache", True)),
        "compile_decode": bool(getattr(active_backend, "compile_decode", compile_decode)),
        "compile_dynamic": bool(getattr(active_backend, "compile_dynamic", compile_dynamic)),
        "stop_check_interval": int(
            getattr(active_backend, "stop_check_interval", stop_check_interval)
        ),
    }
    # If the shard already covers every requested item with matching provenance, return
    # without mutating the sidecar (so parity input hashes stay stable across no-op reruns).
    if output_parquet.exists() and not overwrite:
        _check_and_write_stage5_provenance(
            output_parquet,
            checkpoint_path=source,
            model_id=model_id,
            prompt_mode=prompt_mode,
            seed=seed,
            loop_k=loop_k,
            overwrite=False,
            compatibility=dict(compat),
            environment=env,
            record_session=False,
        )
        cand_df = pl.read_parquet(candidates_parquet)
        if locked_only:
            cand_df = filter_locked_stage5_candidates(cand_df)
        all_candidates = cand_df
        if benchmarks is not None:
            requested = {b.strip() for b in benchmarks if b.strip()}
            if not requested:
                raise ValueError(
                    "benchmarks filter must contain at least one non-empty benchmark name"
                )
            available = set(cand_df["benchmark"].unique().to_list())
            unknown = sorted(requested - available)
            if unknown:
                raise ValueError(
                    f"Unknown benchmark(s) {unknown}; available benchmarks: {sorted(available)}"
                )
            cand_df = cand_df.filter(pl.col("benchmark").is_in(sorted(requested)))
        existing = _load_existing_predictions(output_parquet)
        length_col = "tokens_0shot_plain" if prompt_mode == "0shot" else "tokens_fewshot_plain"
        pending = _pending_waves(
            all_candidates,
            existing,
            model_id=model_id,
            seed=seed,
            loop_k=loop_k,
            mode=prompt_mode,
            length_col=length_col,
            wave_size=wave_size,
        )
        selected = set(cand_df["benchmark"])
        if not [w for w in pending if w[0] in selected]:
            return existing

    provenance = _check_and_write_stage5_provenance(
        output_parquet,
        checkpoint_path=source,
        model_id=model_id,
        prompt_mode=prompt_mode,
        seed=seed,
        loop_k=loop_k,
        overwrite=overwrite,
        compatibility=dict(compat),
        environment=env,
        record_session=True,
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
            wave_size=wave_size,
        )
    finally:
        if owns_backend:
            active_backend.close()
        provenance["sessions"][-1].update(
            end=datetime.now(UTC).isoformat(),
            saved_rows=_load_existing_predictions(output_parquet).height,
        )
        _atomic_write_json_text(provenance, stage5_provenance_path(output_parquet))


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
