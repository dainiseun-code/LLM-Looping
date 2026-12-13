"""Activation probe runner for per-loop cosine similarity, norm drift, and early-exit logits."""

from __future__ import annotations

import gc
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from llm_looping.config import (
    BASE_1B_ID,
    BBH_LOCKED_SUBTASKS,
    DEFAULT_SEED,
    LOCKED_STAGE5_BENCHMARKS,
    LOOP_PROBES_SCHEMA,
    STAGE5_PROBE_DEFAULT_MAX_K,
    STAGE5_PROBE_ITEMS_PER_BENCHMARK,
)
from llm_looping.models.looped_olmo2 import LoopedOLMo2, LoopPartition


@dataclass(frozen=True)
class ProbePrompt:
    """Pre-tokenized prompt item for mechanistic loop-trajectory probing."""

    item_id: str
    benchmark: str
    input_ids: Sequence[int]


def _collate_probe_batch(
    batch: Sequence[ProbePrompt],
    *,
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Right-pad a batch of tokenized prompts and return `(input_ids, mask, pos_ids, last_idxs)`."""
    max_len = max(len(item.input_ids) for item in batch)
    if max_len < 1:
        raise ValueError("ProbePrompt input_ids must be non-empty.")

    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    last_idxs: list[int] = []

    for row_idx, item in enumerate(batch):
        seq = list(item.input_ids)
        if not seq:
            raise ValueError(f"Empty input_ids for ProbePrompt {item.item_id!r}")
        seq_len = len(seq)
        input_ids[row_idx, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[row_idx, :seq_len] = 1
        last_idxs.append(seq_len - 1)

    position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
    return input_ids, attention_mask, position_ids, last_idxs


def _cosine_sim_1d(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(a.norm().item() * b.norm().item())
    if denom == 0.0:
        return 0.0
    return float(torch.dot(a, b).item() / denom)


def _atomic_write_parquet(df: pl.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(f"{output_path.name}.{os.getpid()}.tmp")
    df.write_parquet(tmp)
    tmp.replace(output_path)


def run_loop_probes(
    model: LoopedOLMo2,
    prompts: Sequence[ProbePrompt],
    *,
    model_id: str,
    seed: int = DEFAULT_SEED,
    max_k: int = 4,
    batch_size: int = 8,
    pad_token_id: int = 0,
    output_parquet: Path | None = None,
) -> pl.DataFrame:
    """Collect single-pass per-loop hidden-state and early-exit metrics into a Polars DataFrame.

    Evaluates each prompt's final non-pad token position across `loop_step = 1..max_k` in a
    single `num_loops=max_k` pass, projecting each `h^(i)` through `Coda -> norm -> lm_head`.
    """
    if max_k < 1:
        raise ValueError(f"max_k must be >= 1, got {max_k}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not prompts:
        empty = pl.DataFrame(schema=LOOP_PROBES_SCHEMA)
        if output_parquet is not None:
            _atomic_write_parquet(empty, output_parquet)
        return empty

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    stab_base = model.stabilizer_stats()
    step_emb_norm = stab_base["step_emb_norm"]

    ordered = sorted(range(len(prompts)), key=lambda i: len(prompts[i].input_ids))
    by_prompt: list[list[dict[str, object]]] = [[] for _ in prompts]
    try:
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                indices = ordered[start : start + batch_size]
                batch = [prompts[i] for i in indices]
                input_ids, attn_mask, pos_ids, last_idxs = _collate_probe_batch(
                    batch,
                    pad_token_id=pad_token_id,
                    device=device,
                )
                normed, _, prelude, hiddens = model.forward_hidden(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    num_loops=max_k,
                    use_cache=False,
                    return_loop_hiddens=True,
                )
                del normed
                assert prelude is not None and hiddens is not None
                last = torch.tensor(last_idxs, device=device)
                select = (torch.arange(len(batch), device=device), last)

                early_exit_logits = model.compute_early_exit_logits(
                    hiddens,
                    token_indices=last,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                )

                prelude_cpu = prelude[select].cpu().float()
                hiddens_cpu = [h[select].cpu().float() for h in hiddens]
                logits_cpu = [lg.cpu().float() for lg in early_exit_logits]
                del prelude, hiddens, early_exit_logits

                for b_idx, item in enumerate(batch):
                    e_vec = prelude_cpu[b_idx]
                    final_log_probs = F.log_softmax(logits_cpu[-1][b_idx], dim=-1)
                    final_probs = final_log_probs.exp()

                    prev_vec = e_vec
                    for step_idx, (h_tensor, lg_tensor) in enumerate(
                        zip(hiddens_cpu, logits_cpu, strict=True), start=1
                    ):
                        h_vec = h_tensor[b_idx]
                        norm_h = float(h_vec.norm().item())
                        delta_norm = float((h_vec - prev_vec).norm().item())
                        cos_prev = _cosine_sim_1d(h_vec, prev_vec)
                        cos_prelude = _cosine_sim_1d(h_vec, e_vec)

                        step_log_probs = F.log_softmax(lg_tensor[b_idx], dim=-1)
                        step_probs = step_log_probs.exp()
                        top1_prob, top1_id = step_probs.max(dim=-1)
                        entropy = float(-(step_probs * step_log_probs).sum().item())
                        kl_to_final = float(
                            (final_probs * (final_log_probs - step_log_probs))
                            .sum()
                            .clamp(min=0.0)
                            .item()
                        )
                        ratio = step_emb_norm / norm_h if norm_h > 0.0 else 0.0

                        by_prompt[indices[b_idx]].append(
                            {
                                "item_id": item.item_id,
                                "benchmark": item.benchmark,
                                "model_id": model_id,
                                "seed": seed,
                                "max_k": max_k,
                                "loop_step": step_idx,
                                "cos_sim_prev": cos_prev,
                                "cos_sim_prelude": cos_prelude,
                                "norm_h": norm_h,
                                "delta_norm": delta_norm,
                                "early_exit_top1_id": int(top1_id.item()),
                                "early_exit_top1_prob": float(top1_prob.item()),
                                "early_exit_entropy": entropy,
                                "early_exit_kl_to_final": kl_to_final,
                                "mean_abs_alpha": stab_base["mean_abs_alpha"],
                                "max_abs_alpha": stab_base["max_abs_alpha"],
                                "mean_abs_beta": stab_base["mean_abs_beta"],
                                "step_emb_norm_ratio": ratio,
                            }
                        )
                        prev_vec = h_vec
    finally:
        if was_training:
            model.train()

    df = pl.DataFrame([row for group in by_prompt for row in group], schema=LOOP_PROBES_SCHEMA)
    if output_parquet is not None:
        _atomic_write_parquet(df, output_parquet)
    return df


def select_stratified_probe_items(
    candidates_parquet: Path,
    *,
    items_per_benchmark: int = STAGE5_PROBE_ITEMS_PER_BENCHMARK,
    seed: int = DEFAULT_SEED,
    locked_only: bool = True,
) -> pl.DataFrame:
    """Deterministically sample a stratified ~100-200 prompt subset across locked benchmarks."""
    if items_per_benchmark < 1:
        raise ValueError(f"items_per_benchmark must be >= 1, got {items_per_benchmark}")

    cand_df = pl.read_parquet(candidates_parquet)
    if locked_only:
        cand_df = cand_df.filter(
            pl.col("benchmark").is_in(list(LOCKED_STAGE5_BENCHMARKS))
            & ((pl.col("benchmark") != "bbh") | pl.col("subtask").is_in(list(BBH_LOCKED_SUBTASKS)))
        )

    rng = random.Random(seed)
    selected_ids: list[str] = []
    benchmarks = sorted(str(b) for b in cand_df["benchmark"].unique().to_list())

    for bench in benchmarks:
        bench_df = cand_df.filter(pl.col("benchmark") == bench).sort("item_id")
        if bench_df.height <= items_per_benchmark:
            selected_ids.extend(str(x) for x in bench_df["item_id"].to_list())
            continue

        # Stratify by rule_depth for boardgameqa and by subtask otherwise (round-robin allocation)
        strata_col = "rule_depth" if bench == "boardgameqa" else "subtask"
        buckets: dict[str, list[str]] = {}
        for row in bench_df.select(["item_id", strata_col]).iter_rows(named=True):
            key = str(row[strata_col])
            buckets.setdefault(key, []).append(str(row["item_id"]))

        sorted_keys = sorted(buckets)
        for key in sorted_keys:
            rng.shuffle(buckets[key])
        # With more strata than items (MMLU: 57 subjects, 25 items), a fixed sorted order would
        # always pick the alphabetically first strata. Shuffle the stratum order (seeded) then.
        round_order = list(sorted_keys)
        if len(round_order) > items_per_benchmark:
            rng.shuffle(round_order)

        chosen: list[str] = []
        cursor = 0
        while len(chosen) < items_per_benchmark:
            progressed = False
            for key in round_order:
                bucket = buckets[key]
                if cursor < len(bucket) and len(chosen) < items_per_benchmark:
                    chosen.append(bucket[cursor])
                    progressed = True
            if not progressed:
                break
            cursor += 1
        selected_ids.extend(sorted(chosen))

    return cand_df.filter(pl.col("item_id").is_in(selected_ids)).sort(["benchmark", "item_id"])


def run_checkpoint_probes(
    *,
    checkpoint_path: str | Path | None = None,
    candidates_parquet: Path,
    output_parquet: Path,
    model_id: str,
    prompt_mode: str = "0shot",
    seed: int = DEFAULT_SEED,
    max_k: int = STAGE5_PROBE_DEFAULT_MAX_K,
    items_per_benchmark: int = STAGE5_PROBE_ITEMS_PER_BENCHMARK,
    batch_size: int = 8,
    bf16: bool = True,
    locked_only: bool = True,
    tokenizer_id_or_path: str | Path | None = None,
    partition: LoopPartition | None = None,
    model: LoopedOLMo2 | None = None,
    tokenizer: Any | None = None,
) -> pl.DataFrame:
    """Run stratified mechanistic loop probes for a saved checkpoint (or pre-loaded model)."""
    if prompt_mode not in {"0shot", "fewshot"}:
        raise ValueError(f"Unsupported probe prompt_mode: {prompt_mode!r}")
    if (model is None) != (tokenizer is None):
        raise ValueError("Provide both `model` and `tokenizer` together, or neither.")
    if model is None and checkpoint_path is None:
        raise ValueError("Provide either `checkpoint_path` or pre-loaded `(model, tokenizer)`.")

    probe_df = select_stratified_probe_items(
        candidates_parquet,
        items_per_benchmark=items_per_benchmark,
        seed=DEFAULT_SEED,
        locked_only=locked_only,
    )
    prompt_col = "prompt_0shot_plain" if prompt_mode == "0shot" else "prompt_fewshot_plain"

    owns_model = model is None
    active_model: LoopedOLMo2
    active_tokenizer: Any
    if model is not None and tokenizer is not None:
        active_model = model
        active_tokenizer = tokenizer
    else:
        assert checkpoint_path is not None
        ckpt_ref = str(checkpoint_path)
        tok_source = str(tokenizer_id_or_path) if tokenizer_id_or_path is not None else ckpt_ref
        if tokenizer_id_or_path is None:
            cand_dir = Path(ckpt_ref)
            if cand_dir.is_dir() and not (
                (cand_dir / "tokenizer.json").exists()
                or (cand_dir / "tokenizer_config.json").exists()
            ):
                tok_source = BASE_1B_ID
        active_tokenizer = AutoTokenizer.from_pretrained(tok_source)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if (bf16 and device.type == "cuda") else torch.float32
        active_model = LoopedOLMo2.from_pretrained(
            checkpoint_path,
            partition=partition,
            loop_gradient_checkpointing=False,
            torch_dtype=dtype,
            # Trained looped arms (m4/m5) must carry learned loop stabilizers
            require_loop_stabilizers=model_id in {"m4", "m5"},
        )
        active_model.to(device=device)
        active_model.eval()

    try:
        pad_id_raw = getattr(active_tokenizer, "pad_token_id", None)
        pad_id = (
            int(pad_id_raw)
            if isinstance(pad_id_raw, int)
            else int(getattr(active_model.config, "pad_token_id", 0) or 0)
        )
        probe_prompts = [
            ProbePrompt(
                item_id=str(row["item_id"]),
                benchmark=str(row["benchmark"]),
                input_ids=list(
                    active_tokenizer.encode(str(row[prompt_col]), add_special_tokens=False)
                ),
            )
            for row in probe_df.iter_rows(named=True)
        ]
        return run_loop_probes(
            active_model,
            probe_prompts,
            model_id=model_id,
            seed=seed,
            max_k=max_k,
            batch_size=batch_size,
            pad_token_id=pad_id,
            output_parquet=output_parquet,
        )
    finally:
        if owns_model:
            del active_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def merge_loop_probe_shards(shards_dir: Path, merged_output: Path) -> pl.DataFrame:
    """Merge per-model `loop_probes` shard Parquets without duplicates."""
    shard_paths = sorted(p for p in shards_dir.glob("*.parquet") if p.is_file())
    if not shard_paths:
        raise FileNotFoundError(f"No probe shard Parquet files found in {shards_dir}")
    frames = [pl.read_parquet(path).select(list(LOOP_PROBES_SCHEMA.keys())) for path in shard_paths]
    merged = pl.concat(frames, how="vertical")
    key_cols = ["model_id", "seed", "max_k", "item_id", "loop_step"]
    dup_count = merged.height - merged.unique(subset=key_cols).height
    if dup_count > 0:
        raise RuntimeError(
            f"Detected {dup_count} duplicate probe rows across shards in {shards_dir} "
            f"(key={key_cols})."
        )
    merged = merged.sort(["model_id", "seed", "benchmark", "item_id", "loop_step"])
    _atomic_write_parquet(merged, merged_output)
    return merged
