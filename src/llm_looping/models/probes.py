"""Activation probe runner for per-loop cosine similarity, norm drift, and early-exit logits."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import torch
import torch.nn.functional as F

from llm_looping.config import DEFAULT_SEED, LOOP_PROBES_SCHEMA
from llm_looping.models.looped_olmo2 import LoopedOLMo2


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

    rows: list[dict[str, object]] = []
    try:
        with torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start : start + batch_size]
                input_ids, attn_mask, pos_ids, last_idxs = _collate_probe_batch(
                    batch,
                    pad_token_id=pad_token_id,
                    device=device,
                )
                out = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    num_loops=max_k,
                    use_cache=False,
                    return_loop_hiddens=True,
                )
                assert out.prelude_hidden is not None
                assert out.loop_hiddens is not None

                early_exit_logits = model.compute_early_exit_logits(
                    out.loop_hiddens,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                )

                prelude_cpu = out.prelude_hidden.detach().float().cpu()
                hiddens_cpu = [h.detach().float().cpu() for h in out.loop_hiddens]
                logits_cpu = [lg.detach().float().cpu() for lg in early_exit_logits]

                for b_idx, item in enumerate(batch):
                    tok_idx = last_idxs[b_idx]
                    e_vec = prelude_cpu[b_idx, tok_idx]
                    final_log_probs = F.log_softmax(logits_cpu[-1][b_idx, tok_idx], dim=-1)
                    final_probs = final_log_probs.exp()

                    prev_vec = e_vec
                    for step_idx, (h_tensor, lg_tensor) in enumerate(
                        zip(hiddens_cpu, logits_cpu, strict=True), start=1
                    ):
                        h_vec = h_tensor[b_idx, tok_idx]
                        norm_h = float(h_vec.norm().item())
                        delta_norm = float((h_vec - prev_vec).norm().item())
                        cos_prev = _cosine_sim_1d(h_vec, prev_vec)
                        cos_prelude = _cosine_sim_1d(h_vec, e_vec)

                        step_log_probs = F.log_softmax(lg_tensor[b_idx, tok_idx], dim=-1)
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

                        rows.append(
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

    df = pl.DataFrame(rows, schema=LOOP_PROBES_SCHEMA)
    if output_parquet is not None:
        _atomic_write_parquet(df, output_parquet)
    return df
