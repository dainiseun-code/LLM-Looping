"""Matched fp32-master / bf16-autocast / AdamW8bit trainer and Milestone 3.5 pilot (Milestone 4)."""

from __future__ import annotations

import contextlib
import inspect
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoTokenizer, Olmo2ForCausalLM

from llm_looping.config import (
    BASE_1B_ID,
    MAX_NEW_TOKENS,
    PILOT_DATA_FRACTION,
    PILOT_MAX_GRAD_NORM_ABS,
    PILOT_MAX_GRAD_NORM_SPIKE_MULT,
    PILOT_MIN_MAX_ABS_ALPHA,
    PILOT_MIN_MEAN_ABS_ALPHA,
    PILOT_MIN_VAL_LOSS_GAIN,
    PILOT_TARGET_STEPS,
    STAGE4_ADAM_BETAS,
    STAGE4_ADAM_EPS,
    STAGE4_GRAD_ACCUM_STEPS,
    STAGE4_LOG_EVERY_STEPS,
    STAGE4_LR_ANCHOR_STEP,
    STAGE4_LR_BACKBONE,
    STAGE4_LR_GATE_A,
    STAGE4_MAX_GRAD_NORM,
    STAGE4_MAX_SEQ_LEN,
    STAGE4_MICRO_BATCH_SIZE,
    STAGE4_MIN_LR_RATIO,
    STAGE4_NUM_EPOCHS,
    STAGE4_PRIMARY_SEED,
    STAGE4_TRAIN_LOOP_KS,
    STAGE4_VAL_EVERY_EPOCHS,
    STAGE4_WARMUP_RATIO,
    STAGE4_WEIGHT_DECAY,
)
from llm_looping.data.cot_gen import EncodingTokenizer, atomic_write_json, tokenize_sft_example
from llm_looping.data.neutral_match import build_neutral_labels
from llm_looping.data.parsing import extract_final_answer, score_prediction, truncate_at_stop
from llm_looping.data.prompts import STOP_SEQUENCES
from llm_looping.models.kv_cache import PerLoopKVCache
from llm_looping.models.looped_olmo2 import LoopedOLMo2, LoopPartition
from llm_looping.train.checkpointing import (
    LATEST_CHECKPOINT_DIRNAME,
    TRAIN_METRICS_FILENAME,
    MetricsLogger,
    TrainingResumeState,
    find_latest_resume_checkpoint,
    load_resume_checkpoint,
    save_checkpoint,
)

ModelType = Literal["m3", "m4", "m5"]
VALID_MODEL_TYPES: tuple[ModelType, ...] = ("m3", "m4", "m5")
TRAIN_SUMMARY_FILENAME = "train_summary.json"
PILOT_REPORT_FILENAME = "pilot_report.json"


@dataclass(frozen=True)
class Stage4Example:
    """Single tokenized training/validation example with completion-only `-100` labels."""

    item_id: str
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    prompt_tokens: int
    supervised_tokens: int
    stratum: str


@dataclass(frozen=True)
class Stage4DatasetStats:
    """Audit counts for loaded Stage 4 examples after `max_seq_len` truncation."""

    total_rows_read: int
    kept_examples: int
    truncated_rows: int
    dropped_zero_supervised_rows: int
    total_tokens: int
    supervised_tokens: int


@dataclass(frozen=True)
class _TrainRunResult:
    """Internal typed result returned by `_train_with_loaded_components`."""

    summary: dict[str, Any]
    grad_norms: list[float]
    warmup_steps: int


@dataclass(frozen=True)
class TrainingConfig:
    """Matched Stage 4 training & Milestone 3.5 pilot hyperparameters."""

    model_type: ModelType
    output_dir: Path
    train_parquet: Path
    val_parquet: Path
    model_id_or_path: str = BASE_1B_ID
    metrics_path: Path | None = None
    val_prompts_parquet: Path | None = None
    seed: int = STAGE4_PRIMARY_SEED
    num_epochs: int = STAGE4_NUM_EPOCHS
    max_seq_len: int = STAGE4_MAX_SEQ_LEN
    micro_batch_size: int = STAGE4_MICRO_BATCH_SIZE
    grad_accum_steps: int = STAGE4_GRAD_ACCUM_STEPS
    lr_backbone: float = STAGE4_LR_BACKBONE
    lr_gate_a: float = STAGE4_LR_GATE_A
    lr_anchor_step: float = STAGE4_LR_ANCHOR_STEP
    weight_decay: float = STAGE4_WEIGHT_DECAY
    adam_betas: tuple[float, float] = STAGE4_ADAM_BETAS
    adam_eps: float = STAGE4_ADAM_EPS
    warmup_ratio: float = STAGE4_WARMUP_RATIO
    min_lr_ratio: float = STAGE4_MIN_LR_RATIO
    max_grad_norm: float = STAGE4_MAX_GRAD_NORM
    train_loop_ks: tuple[int, ...] = STAGE4_TRAIN_LOOP_KS
    val_every_epochs: float = STAGE4_VAL_EVERY_EPOCHS
    bf16: bool = True
    use_8bit_adam: bool | None = None
    gradient_checkpointing: bool = True
    pad_to_multiple_of: int = 8
    log_every_steps: int = STAGE4_LOG_EVERY_STEPS
    save_every_steps: int = 50
    save_epoch_checkpoints: bool = True
    resume: bool = True
    max_steps: int | None = None
    schedule_total_steps: int | None = None
    run_dev_em: bool = False
    dev_em_max_items: int = 100
    dev_em_max_new_tokens: int = MAX_NEW_TOKENS
    dev_em_loop_k: int = 3
    partition: LoopPartition | None = None


def _count_shifted_supervised(labels: Sequence[int]) -> int:
    if len(labels) <= 1:
        return 0
    return sum(1 for tok in labels[1:] if tok != -100)


def _truncate_and_build_example(
    *,
    item_id: str,
    input_ids: list[int],
    labels: list[int],
    prompt_len: int,
    max_seq_len: int,
    stratum: str,
) -> tuple[Stage4Example | None, bool]:
    """Truncate `(input_ids, labels)` to `max_seq_len` and drop zero-supervised rows."""
    was_truncated = len(input_ids) > max_seq_len
    if was_truncated:
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]
    sup_count = _count_shifted_supervised(labels)
    if sup_count == 0:
        return None, was_truncated
    example = Stage4Example(
        item_id=item_id,
        input_ids=tuple(int(t) for t in input_ids),
        labels=tuple(int(t) for t in labels),
        prompt_tokens=min(prompt_len, len(input_ids)),
        supervised_tokens=sup_count,
        stratum=stratum,
    )
    return example, was_truncated


def load_stage4_examples(
    parquet_path: Path,
    *,
    model_type: ModelType,
    max_seq_len: int = STAGE4_MAX_SEQ_LEN,
    tokenizer: EncodingTokenizer | None = None,
) -> tuple[list[Stage4Example], Stage4DatasetStats]:
    """Load Stage 2 CoT (`m3`/`m5`) or neutral (`m4`) Parquet into masked `Stage4Example`s."""
    if model_type not in VALID_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type {model_type!r}; expected one of {VALID_MODEL_TYPES}"
        )
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")
    if model_type in ("m3", "m5") and tokenizer is None:
        raise ValueError(f"tokenizer is required when loading CoT dataset for {model_type!r}")

    df = pl.read_parquet(parquet_path)
    examples: list[Stage4Example] = []
    truncated_rows = 0
    dropped_zero = 0
    total_tokens = 0
    supervised_tokens = 0

    for row in df.iter_rows(named=True):
        if model_type in ("m3", "m5"):
            assert tokenizer is not None
            raw_ids, prompt_len, _ = tokenize_sft_example(
                str(row["prompt_text"]),
                str(row["completion_text"]),
                tokenizer,
                append_eos=True,
            )
            labels = [-100] * prompt_len + list(raw_ids[prompt_len:])
            bench = str(row.get("benchmark", "cot"))
            depth = row.get("rule_depth")
            y_true = str(row.get("y_true", ""))
            stratum = f"{bench}:d{depth}:{y_true}" if depth is not None else f"{bench}:{y_true}"
        else:
            raw_ids = [int(t) for t in row["input_ids"]]
            prompt_len = int(row["prompt_tokens"])
            labels = build_neutral_labels(raw_ids, prompt_len)
            stratum = "neutral"

        example, was_truncated = _truncate_and_build_example(
            item_id=str(row["item_id"]),
            input_ids=raw_ids,
            labels=labels,
            prompt_len=prompt_len,
            max_seq_len=max_seq_len,
            stratum=stratum,
        )
        if was_truncated:
            truncated_rows += 1
        if example is None:
            dropped_zero += 1
            continue
        examples.append(example)
        total_tokens += len(example.input_ids)
        supervised_tokens += example.supervised_tokens

    stats = Stage4DatasetStats(
        total_rows_read=df.height,
        kept_examples=len(examples),
        truncated_rows=truncated_rows,
        dropped_zero_supervised_rows=dropped_zero,
        total_tokens=total_tokens,
        supervised_tokens=supervised_tokens,
    )
    return examples, stats


def select_stratified_pilot_subset(
    examples: Sequence[Stage4Example],
    *,
    fraction: float = PILOT_DATA_FRACTION,
    seed: int = STAGE4_PRIMARY_SEED,
) -> list[Stage4Example]:
    """Deterministically sample a stratified subset preserving benchmark/depth/label shares."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction == 1.0 or not examples:
        return list(examples)

    by_stratum: dict[str, list[Stage4Example]] = defaultdict(list)
    for ex in examples:
        by_stratum[ex.stratum].append(ex)

    rng = random.Random(seed)
    selected: list[Stage4Example] = []
    for stratum in sorted(by_stratum):
        bucket = list(by_stratum[stratum])
        rng.shuffle(bucket)
        take = max(1, round(len(bucket) * fraction))
        selected.extend(bucket[: min(take, len(bucket))])
    rng.shuffle(selected)
    return selected


def collate_stage4_batch(
    batch: Sequence[Stage4Example],
    *,
    pad_token_id: int,
    max_seq_len: int,
    device: torch.device,
    pad_to_multiple_of: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad a micro-batch of `Stage4Example`s with `-100` padding labels."""
    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    raw_max = max(len(ex.input_ids) for ex in batch)
    if pad_to_multiple_of > 1:
        padded_len = ((raw_max + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        padded_len = min(max_seq_len, padded_len)
    else:
        padded_len = raw_max
    padded_len = max(padded_len, raw_max)

    bsz = len(batch)
    input_ids = torch.full((bsz, padded_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, padded_len), dtype=torch.long, device=device)
    labels = torch.full((bsz, padded_len), -100, dtype=torch.long, device=device)

    for idx, ex in enumerate(batch):
        seq_len = len(ex.input_ids)
        input_ids[idx, :seq_len] = torch.tensor(ex.input_ids, dtype=torch.long, device=device)
        attention_mask[idx, :seq_len] = 1
        labels[idx, :seq_len] = torch.tensor(ex.labels, dtype=torch.long, device=device)

    position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
    return input_ids, attention_mask, position_ids, labels


def _collect_norm_param_ids(model: nn.Module) -> set[int]:
    norm_types: tuple[type[nn.Module], ...] = (nn.LayerNorm, nn.RMSNorm)
    norm_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, norm_types) or "norm" in type(mod).__name__.lower():
            for param in mod.parameters(recurse=False):
                norm_ids.add(id(param))
    return norm_ids


def build_optimizer_param_groups(
    model: nn.Module,
    *,
    lr_backbone: float = STAGE4_LR_BACKBONE,
    lr_gate_a: float = STAGE4_LR_GATE_A,
    lr_anchor_step: float = STAGE4_LR_ANCHOR_STEP,
    weight_decay: float = STAGE4_WEIGHT_DECAY,
) -> list[dict[str, Any]]:
    """Build Stage 4 parameter groups (3-group peak LRs, 0.0 decay on norms/biases/stabilizers)."""
    norm_param_ids = _collect_norm_param_ids(model)
    gate_a_params: list[nn.Parameter] = []
    anchor_step_params: list[nn.Parameter] = []
    backbone_decay_params: list[nn.Parameter] = []
    backbone_no_decay_params: list[nn.Parameter] = []

    stabilizer_ids: dict[int, str] = {}
    if isinstance(model, LoopedOLMo2):
        for stab_name, stab_param in model.stabilizer_parameters().items():
            stabilizer_ids[id(stab_param)] = stab_name

    seen_ids: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        matched_stab: str | None = stabilizer_ids.get(pid)
        if matched_stab == "loop_gate_a":
            gate_a_params.append(param)
        elif matched_stab in ("prelude_anchor_beta", "refinement_step_emb"):
            anchor_step_params.append(param)
        else:
            is_no_decay = (
                param.ndim < 2
                or name.endswith(".bias")
                or pid in norm_param_ids
                or "norm" in name.lower()
            )
            if is_no_decay:
                backbone_no_decay_params.append(param)
            else:
                backbone_decay_params.append(param)

    groups: list[dict[str, Any]] = []
    if gate_a_params:
        groups.append(
            {
                "group_name": "gate_a",
                "params": gate_a_params,
                "lr": lr_gate_a,
                "weight_decay": 0.0,
            }
        )
    if anchor_step_params:
        groups.append(
            {
                "group_name": "anchor_and_step",
                "params": anchor_step_params,
                "lr": lr_anchor_step,
                "weight_decay": 0.0,
            }
        )
    if backbone_decay_params:
        groups.append(
            {
                "group_name": "backbone_decay",
                "params": backbone_decay_params,
                "lr": lr_backbone,
                "weight_decay": weight_decay,
            }
        )
    if backbone_no_decay_params:
        groups.append(
            {
                "group_name": "backbone_no_decay",
                "params": backbone_no_decay_params,
                "lr": lr_backbone,
                "weight_decay": 0.0,
            }
        )
    if not groups:
        raise ValueError("Model has no trainable parameters.")
    return groups


def build_optimizer(
    model: nn.Module,
    *,
    lr_backbone: float = STAGE4_LR_BACKBONE,
    lr_gate_a: float = STAGE4_LR_GATE_A,
    lr_anchor_step: float = STAGE4_LR_ANCHOR_STEP,
    weight_decay: float = STAGE4_WEIGHT_DECAY,
    adam_betas: tuple[float, float] = STAGE4_ADAM_BETAS,
    adam_eps: float = STAGE4_ADAM_EPS,
    use_8bit_adam: bool = False,
) -> Optimizer:
    """Create AdamW8bit (CUDA) or standard AdamW (CPU) with locked Stage 4 param groups."""
    groups = build_optimizer_param_groups(
        model,
        lr_backbone=lr_backbone,
        lr_gate_a=lr_gate_a,
        lr_anchor_step=lr_anchor_step,
        weight_decay=weight_decay,
    )
    if use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise RuntimeError(
                "use_8bit_adam=True requires `bitsandbytes` (`pip install llm-looping[colab]`)."
            ) from exc
        opt: Any = bnb.optim.AdamW8bit(groups, betas=adam_betas, eps=adam_eps)
        return cast(Optimizer, opt)
    return torch.optim.AdamW(groups, betas=adam_betas, eps=adam_eps)


def compute_warmup_cosine_scale(
    step: int,
    *,
    total_steps: int,
    warmup_ratio: float = STAGE4_WARMUP_RATIO,
    min_lr_ratio: float = STAGE4_MIN_LR_RATIO,
) -> float:
    """Return LR multiplier for 0-indexed `step`: warmup then cosine decay to `min_lr_ratio`."""
    if total_steps <= 1:
        return 1.0
    warmup_steps = max(1, round(total_steps * warmup_ratio)) if warmup_ratio > 0.0 else 0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps + 1) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def build_warmup_cosine_scheduler(
    optimizer: Optimizer,
    *,
    total_steps: int,
    warmup_ratio: float = STAGE4_WARMUP_RATIO,
    min_lr_ratio: float = STAGE4_MIN_LR_RATIO,
) -> LambdaLR:
    """Build synchronized warmup + cosine decay scheduler scaling every param group equally."""
    return LambdaLR(
        optimizer,
        lr_lambda=lambda step: compute_warmup_cosine_scale(
            step,
            total_steps=total_steps,
            warmup_ratio=warmup_ratio,
            min_lr_ratio=min_lr_ratio,
        ),
    )


def compute_supervised_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, float, int]:
    """Compute fp32 shifted CE sum and valid count over non-`-100` tokens (safe at 0 tokens)."""
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid_count = int((shift_labels != -100).sum().item())
    if valid_count == 0:
        zero = shift_logits.sum() * 0.0
        return zero, 0.0, 0
    loss_sum = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="sum",
    )
    return loss_sum, float(loss_sum.detach().item()), valid_count


def compute_chunked_supervised_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head: nn.Module,
    *,
    chunk_size: int = 512,
    checkpoint_chunks: bool = True,
) -> tuple[torch.Tensor, float, int]:
    """Compute exact fp32 CE over supervised (`!= -100`) tokens without full `(B,T,V)` logits."""
    shift_hidden = hidden_states[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    valid_count = int(valid_mask.sum().item())
    if valid_count == 0:
        zero = shift_hidden.sum() * 0.0
        return zero, 0.0, 0

    valid_hidden = shift_hidden[valid_mask]
    valid_targets = shift_labels[valid_mask]
    use_ckpt = checkpoint_chunks and valid_hidden.requires_grad and torch.is_grad_enabled()

    def _chunk_ce(h_chunk: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
        chunk_logits: torch.Tensor = lm_head(h_chunk)
        return F.cross_entropy(chunk_logits.float(), t_chunk, reduction="sum")

    loss_sum: torch.Tensor | None = None
    for start in range(0, valid_count, chunk_size):
        end = min(start + chunk_size, valid_count)
        h_chunk = valid_hidden[start:end]
        t_chunk = valid_targets[start:end]
        if use_ckpt:
            part_any: Any = grad_checkpoint(_chunk_ce, h_chunk, t_chunk, use_reentrant=False)
            assert isinstance(part_any, torch.Tensor)
            part = part_any
        else:
            part = _chunk_ce(h_chunk, t_chunk)
        loss_sum = part if loss_sum is None else (loss_sum + part)

    assert loss_sum is not None
    return loss_sum, float(loss_sum.detach().item()), valid_count


def _autocast_context(device: torch.device, bf16: bool) -> contextlib.AbstractContextManager[Any]:
    if device.type == "cuda" and bf16:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _forward_model(
    model: nn.Module,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    labels: torch.Tensor,
    num_loops: int,
    capture_hidden_norm: bool = False,
    lm_head_chunk_size: int = 512,
) -> tuple[torch.Tensor, float, int, float | None]:
    """Run forward pass and return `(loss_sum_tensor, loss_sum_float, valid_tokens, h1_norm)`."""
    hidden_norm: float | None = None
    if isinstance(model, LoopedOLMo2):
        normed_hidden, _, _, loop_hiddens = model.forward_hidden(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            num_loops=num_loops,
            use_cache=False,
            return_loop_hiddens=capture_hidden_norm,
        )
        lm_head: nn.Module = model.base_model.lm_head
        if capture_hidden_norm and loop_hiddens is not None:
            mask_bool = attention_mask.bool()
            h1 = loop_hiddens[0].detach().float()
            selected = h1[mask_bool] if mask_bool.any() else h1.reshape(-1, h1.shape[-1])
            hidden_norm = float(selected.norm(dim=-1).mean().item())
    elif isinstance(model, Olmo2ForCausalLM):
        base_out = model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
        normed_hidden = base_out.last_hidden_state
        lm_head = model.lm_head
    else:
        raise TypeError(f"Unsupported model class: {type(model).__name__}")

    loss_sum_t, loss_sum_val, valid_tokens = compute_chunked_supervised_loss(
        normed_hidden,
        labels,
        lm_head,
        chunk_size=lm_head_chunk_size,
        checkpoint_chunks=model.training,
    )
    return loss_sum_t, loss_sum_val, valid_tokens, hidden_norm


def _extract_group_lrs(optimizer: Optimizer) -> dict[str, float | None]:
    by_name: dict[str, float] = {}
    for group in optimizer.param_groups:
        gname = str(group.get("group_name", ""))
        by_name[gname] = float(group["lr"])
    return {
        "lr_backbone": by_name.get("backbone_decay", by_name.get("backbone_no_decay")),
        "lr_gate_a": by_name.get("gate_a"),
        "lr_anchor_and_step": by_name.get("anchor_and_step"),
    }


def evaluate_val_losses(
    model: nn.Module,
    val_examples: Sequence[Stage4Example],
    *,
    pad_token_id: int,
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
    bf16: bool = True,
    pad_to_multiple_of: int = 8,
    eval_ks: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Evaluate exact token-weighted validation cross-entropy overall and per loop count `k`."""
    is_looped = isinstance(model, LoopedOLMo2)
    ks = tuple(eval_ks) if eval_ks is not None else (STAGE4_TRAIN_LOOP_KS if is_looped else (1,))
    if not is_looped:
        ks = (1,)

    was_training = model.training
    model.eval()
    per_k_loss: dict[int, float] = {}
    hidden_norm_sum = 0.0
    hidden_norm_batches = 0

    try:
        with torch.no_grad():
            for k in ks:
                loss_sum_total = 0.0
                valid_tokens_total = 0
                for start in range(0, len(val_examples), batch_size):
                    batch = val_examples[start : start + batch_size]
                    input_ids, attn_mask, pos_ids, labels = collate_stage4_batch(
                        batch,
                        pad_token_id=pad_token_id,
                        max_seq_len=max_seq_len,
                        device=device,
                        pad_to_multiple_of=pad_to_multiple_of,
                    )
                    capture_h = is_looped and k == ks[0]
                    with _autocast_context(device, bf16):
                        _, batch_sum, batch_valid, h_norm = _forward_model(
                            model,
                            input_ids=input_ids,
                            attention_mask=attn_mask,
                            position_ids=pos_ids,
                            labels=labels,
                            num_loops=k,
                            capture_hidden_norm=capture_h,
                        )
                    loss_sum_total += batch_sum
                    valid_tokens_total += batch_valid
                    if h_norm is not None:
                        hidden_norm_sum += h_norm
                        hidden_norm_batches += 1
                per_k_loss[k] = (
                    loss_sum_total / float(valid_tokens_total)
                    if valid_tokens_total > 0
                    else float("nan")
                )
    finally:
        if was_training:
            model.train()

    mean_val_loss = (
        sum(per_k_loss.values()) / float(len(per_k_loss)) if per_k_loss else float("nan")
    )
    result: dict[str, Any] = {
        "val_loss": mean_val_loss,
        "val_loss_k1": per_k_loss.get(1),
        "val_loss_k2": per_k_loss.get(2),
        "val_loss_k3": per_k_loss.get(3),
    }
    if isinstance(model, LoopedOLMo2):
        avg_h_norm = hidden_norm_sum / float(hidden_norm_batches) if hidden_norm_batches else None
        result.update(model.stabilizer_stats(hidden_norm=avg_h_norm))
    return result


def _greedy_generate_single(
    model: nn.Module,
    *,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    eos_token_id: int | None,
    device: torch.device,
    bf16: bool,
    num_loops: int,
    tokenizer: Any | None = None,
    stop_sequences: Sequence[str] = (),
) -> list[int]:
    """Deterministic single-item greedy decoding with KV cache and optional stop strings."""
    if not prompt_ids:
        return []
    is_looped = isinstance(model, LoopedOLMo2)
    if not is_looped and not isinstance(model, Olmo2ForCausalLM):
        raise TypeError(f"Unsupported model class for greedy generation: {type(model).__name__}")

    kv_cache: Any = PerLoopKVCache() if is_looped else None
    cache_kwarg = (
        "cache"
        if not is_looped and "cache" in inspect.signature(model.forward).parameters
        else "past_key_values"
    )
    generated: list[int] = []
    cur_ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        with _autocast_context(device, bf16):
            if is_looped:
                out = model(
                    input_ids=cur_ids,
                    num_loops=num_loops,
                    kv_cache=kv_cache,
                    use_cache=True,
                )
                logits = out.logits
            else:
                fwd_kwargs: dict[str, Any] = {"input_ids": cur_ids, "use_cache": True}
                if kv_cache is not None:
                    fwd_kwargs[cache_kwarg] = kv_cache
                base_out = model(**fwd_kwargs)
                kv_cache = getattr(base_out, "past_key_values", None)
                if kv_cache is None:
                    kv_cache = getattr(base_out, "cache", None)
                logits = base_out.logits

        next_tok = int(logits[0, -1].argmax(dim=-1).item())
        if eos_token_id is not None and next_tok == eos_token_id:
            break
        generated.append(next_tok)
        if stop_sequences and tokenizer is not None:
            decoded_tail = str(tokenizer.decode(generated[-16:], skip_special_tokens=True))
            if any(stop in decoded_tail for stop in stop_sequences):
                break
        cur_ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)

    return generated


def evaluate_dev_exact_match(
    model: nn.Module,
    *,
    val_prompts_parquet: Path,
    tokenizer: Any,
    model_type: ModelType,
    device: torch.device,
    bf16: bool = True,
    max_items: int = 100,
    max_new_tokens: int = MAX_NEW_TOKENS,
    loop_k: int = 3,
    seed: int = STAGE4_PRIMARY_SEED,
) -> dict[str, Any]:
    """Run overfitting sensitivity check on unfiltered Stage 2 val prompts.

    Enforces `docs/decisions.md` §6: `0-shot` prompts for `M3`/`M5`, `3-shot` for `M4`.
    """
    df = pl.read_parquet(val_prompts_parquet)
    prompt_col = "prompt_fewshot_plain" if model_type == "m4" else "prompt_0shot_plain"
    prompt_mode = "3shot" if model_type == "m4" else "0shot"
    apply_stop = model_type == "m4"
    effective_k = loop_k if isinstance(model, LoopedOLMo2) else 1

    rows = df.to_dicts()
    if max_items > 0 and max_items < len(rows):
        by_bench: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_bench[str(row["benchmark"])].append(row)
        rng = random.Random(seed)
        sampled: list[dict[str, Any]] = []
        per_bench = max(1, max_items // max(1, len(by_bench)))
        for bench in sorted(by_bench):
            bucket = list(by_bench[bench])
            rng.shuffle(bucket)
            sampled.extend(bucket[:per_bench])
        rows = sampled[:max_items]

    was_training = model.training
    model.eval()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    by_bench_correct: dict[str, int] = defaultdict(int)
    by_bench_total: dict[str, int] = defaultdict(int)
    parse_fails = 0
    stop_seqs: Sequence[str] = STOP_SEQUENCES if apply_stop else ()

    try:
        with torch.no_grad():
            for row in rows:
                prompt_text = str(row[prompt_col])
                prompt_ids = list(tokenizer.encode(prompt_text, add_special_tokens=False))
                gen_ids = _greedy_generate_single(
                    model,
                    prompt_ids=prompt_ids,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=int(eos_id) if eos_id is not None else None,
                    device=device,
                    bf16=bf16,
                    num_loops=effective_k,
                    tokenizer=tokenizer,
                    stop_sequences=stop_seqs,
                )
                raw_text = str(tokenizer.decode(gen_ids, skip_special_tokens=True))
                clipped = truncate_at_stop(raw_text) if apply_stop else raw_text
                pred = extract_final_answer(
                    clipped,
                    answer_type=str(row["answer_type"]),
                    apply_stop_truncation=False,
                )
                if not pred:
                    parse_fails += 1
                bench = str(row["benchmark"])
                by_bench_total[bench] += 1
                if score_prediction(pred, str(row["y_true"]), answer_type=str(row["answer_type"])):
                    by_bench_correct[bench] += 1
    finally:
        if was_training:
            model.train()

    total_n = sum(by_bench_total.values())
    total_correct = sum(by_bench_correct.values())
    out: dict[str, Any] = {
        "dev_em_prompt_mode": prompt_mode,
        "dev_em_loop_k": effective_k,
        "dev_em_n": total_n,
        "dev_em_overall": total_correct / float(total_n) if total_n else 0.0,
        "dev_parse_fail_rate": parse_fails / float(total_n) if total_n else 0.0,
    }
    for bench in sorted(by_bench_total):
        out[f"dev_em_{bench}"] = by_bench_correct[bench] / float(by_bench_total[bench])
    return out


def _iter_epoch_step_windows(
    examples: Sequence[Stage4Example],
    *,
    epoch_idx: int,
    seed: int,
    micro_batch_size: int,
    grad_accum_steps: int,
) -> list[list[list[Stage4Example]]]:
    """Deterministic per-epoch micro-batch windows grouped by optimizer step."""
    order = list(range(len(examples)))
    epoch_rng = random.Random(seed * 1_000_003 + epoch_idx)
    epoch_rng.shuffle(order)

    microbatches: list[list[Stage4Example]] = [
        [examples[i] for i in order[start : start + micro_batch_size]]
        for start in range(0, len(order), micro_batch_size)
    ]
    return [
        microbatches[start : start + grad_accum_steps]
        for start in range(0, len(microbatches), grad_accum_steps)
    ]


def _compute_mid_epoch_val_steps(steps_in_epoch: int, val_every_epochs: float) -> set[int]:
    """Return 1-indexed intra-epoch step counts where intermediate validation should run."""
    if steps_in_epoch <= 1 or val_every_epochs <= 0.0 or val_every_epochs >= 1.0:
        return set()
    targets: set[int] = set()
    frac = val_every_epochs
    while frac < 1.0 - 1e-9:
        step_pos = round(frac * steps_in_epoch)
        if 1 <= step_pos < steps_in_epoch:
            targets.add(step_pos)
        frac += val_every_epochs
    return targets


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def enable_backbone_checkpointing(base_model: Olmo2ForCausalLM) -> None:
    """Enable non-reentrant activation checkpointing across transformers v4 & v5."""
    act_fn = getattr(base_model, "activation_checkpointing_enable", None)
    if act_fn is not None:
        act_fn(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )


def _instantiate_model(cfg: TrainingConfig, device: torch.device) -> nn.Module:
    base_model = Olmo2ForCausalLM.from_pretrained(cfg.model_id_or_path, dtype=torch.float32)
    base_model.config.use_cache = False
    if cfg.model_type == "m3":
        if cfg.gradient_checkpointing:
            enable_backbone_checkpointing(base_model)
        nn.Module.to(base_model, device=device)
        return base_model

    looped = LoopedOLMo2(
        base_model,
        partition=cfg.partition,
        loop_gradient_checkpointing=cfg.gradient_checkpointing,
    )
    nn.Module.to(looped, device=device)
    return looped


def evaluate_pilot_gates(
    *,
    final_val_metrics: dict[str, Any],
    grad_norms: Sequence[float],
    warmup_steps: int,
    had_non_finite: bool = False,
    min_mean_abs_alpha: float = PILOT_MIN_MEAN_ABS_ALPHA,
    min_max_abs_alpha: float = PILOT_MIN_MAX_ABS_ALPHA,
    min_val_loss_gain: float = PILOT_MIN_VAL_LOSS_GAIN,
    max_grad_norm_abs: float = PILOT_MAX_GRAD_NORM_ABS,
    max_grad_norm_spike_mult: float = PILOT_MAX_GRAD_NORM_SPIKE_MULT,
) -> dict[str, Any]:
    """Evaluate the 4 Milestone 3.5 M5 stabilizer pilot gates (`implementation-plan.md` §3D)."""
    mean_alpha = float(final_val_metrics.get("mean_abs_alpha", 0.0))
    max_alpha = float(final_val_metrics.get("max_abs_alpha", 0.0))
    val_k1 = float(final_val_metrics.get("val_loss_k1", float("nan")))
    val_k3 = float(final_val_metrics.get("val_loss_k3", float("nan")))
    val_gain = val_k1 - val_k3 if math.isfinite(val_k1) and math.isfinite(val_k3) else float("nan")

    finite_grads = all(math.isfinite(g) for g in grad_norms) and len(grad_norms) > 0
    max_grad = max(grad_norms) if finite_grads else float("inf")
    post_warmup = (
        list(grad_norms[warmup_steps:]) if len(grad_norms) > warmup_steps else list(grad_norms)
    )
    median_post = statistics.median(post_warmup) if finite_grads and post_warmup else float("inf")
    spike_limit = min(max_grad_norm_abs, max_grad_norm_spike_mult * max(1.0, median_post))
    max_post = max(post_warmup) if finite_grads and post_warmup else float("inf")

    mean_alpha_ok = math.isfinite(mean_alpha) and mean_alpha >= min_mean_abs_alpha
    max_alpha_ok = math.isfinite(max_alpha) and max_alpha >= min_max_abs_alpha
    val_margin_ok = math.isfinite(val_gain) and val_gain >= min_val_loss_gain
    no_spikes_ok = (
        not had_non_finite
        and finite_grads
        and max_grad <= max_grad_norm_abs
        and max_post <= spike_limit
    )

    all_passed = mean_alpha_ok and max_alpha_ok and val_margin_ok and no_spikes_ok
    extend_recommended = mean_alpha_ok and max_alpha_ok and no_spikes_ok and not val_margin_ok

    return {
        "mean_abs_alpha": mean_alpha,
        "max_abs_alpha": max_alpha,
        "mean_abs_beta": final_val_metrics.get("mean_abs_beta"),
        "step_emb_norm_ratio": final_val_metrics.get("step_emb_norm_ratio"),
        "val_loss_k1": val_k1,
        "val_loss_k3": val_k3,
        "val_loss_gain_k3_vs_k1": val_gain,
        "max_grad_norm": max_grad,
        "median_post_warmup_grad_norm": median_post,
        "grad_norm_spike_limit": spike_limit,
        "thresholds": {
            "min_mean_abs_alpha": min_mean_abs_alpha,
            "min_max_abs_alpha": min_max_abs_alpha,
            "min_val_loss_gain": min_val_loss_gain,
            "max_grad_norm_abs": max_grad_norm_abs,
            "max_grad_norm_spike_mult": max_grad_norm_spike_mult,
        },
        "gates": {
            "mean_abs_alpha_passed": mean_alpha_ok,
            "max_abs_alpha_passed": max_alpha_ok,
            "val_loss_margin_passed": val_margin_ok,
            "no_grad_norm_spikes": no_spikes_ok,
        },
        "all_gates_passed": all_passed,
        "extend_to_300_recommended": extend_recommended,
    }


def _train_with_loaded_components(
    cfg: TrainingConfig,
    *,
    model: nn.Module,
    tokenizer: Any | None,
    train_examples: Sequence[Stage4Example],
    train_stats: Stage4DatasetStats,
    val_examples: Sequence[Stage4Example],
    val_stats: Stage4DatasetStats,
    device: torch.device,
) -> _TrainRunResult:
    if not train_examples:
        raise ValueError("Training dataset is empty after max_seq_len filtering.")
    if cfg.run_dev_em and cfg.val_prompts_parquet is None:
        raise ValueError("run_dev_em=True requires val_prompts_parquet to be set.")

    pad_token_id = int(
        getattr(tokenizer, "pad_token_id", None)
        or getattr(getattr(model, "config", None), "pad_token_id", None)
        or 0
    )
    is_looped = isinstance(model, LoopedOLMo2)
    use_8bit = cfg.use_8bit_adam if cfg.use_8bit_adam is not None else (device.type == "cuda")

    steps_per_epoch = math.ceil(
        math.ceil(len(train_examples) / cfg.micro_batch_size) / cfg.grad_accum_steps
    )
    raw_total_steps = steps_per_epoch * cfg.num_epochs
    target_stop_step = (
        min(raw_total_steps, cfg.max_steps) if cfg.max_steps is not None else raw_total_steps
    )
    schedule_total_steps = (
        cfg.schedule_total_steps if cfg.schedule_total_steps is not None else raw_total_steps
    )

    _seed_everything(cfg.seed)
    k_sampler_rng = random.Random(cfg.seed + 17)

    optimizer = build_optimizer(
        model,
        lr_backbone=cfg.lr_backbone,
        lr_gate_a=cfg.lr_gate_a,
        lr_anchor_step=cfg.lr_anchor_step,
        weight_decay=cfg.weight_decay,
        adam_betas=cfg.adam_betas,
        adam_eps=cfg.adam_eps,
        use_8bit_adam=use_8bit,
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_steps=schedule_total_steps,
        warmup_ratio=cfg.warmup_ratio,
        min_lr_ratio=cfg.min_lr_ratio,
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    resolved_metrics_path = (
        cfg.metrics_path
        if cfg.metrics_path is not None
        else (cfg.output_dir / TRAIN_METRICS_FILENAME)
    )
    metrics_logger = MetricsLogger(resolved_metrics_path)

    start_epoch = 0
    start_step_in_epoch = 0
    global_step = 0
    supervised_tokens_seen = 0
    cumulative_k_counts: dict[str, int] = (
        {str(k): 0 for k in cfg.train_loop_ks} if is_looped else {"1": 0}
    )
    grad_norms_history: list[float] = []
    had_non_finite = False
    latest_val_metrics: dict[str, Any] = {}
    epoch_val_history: list[dict[str, Any]] = []
    resumed_from: str | None = None

    if cfg.resume:
        resume_dir = find_latest_resume_checkpoint(cfg.output_dir)
        if resume_dir is not None:
            loaded_state = load_resume_checkpoint(
                checkpoint_dir=resume_dir,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                k_sampler_rng=k_sampler_rng,
                device=device,
            )
            if loaded_state.model_type != cfg.model_type:
                raise ValueError(
                    f"Resume checkpoint model_type={loaded_state.model_type!r} != "
                    f"configured {cfg.model_type!r}"
                )
            if loaded_state.seed != cfg.seed:
                raise ValueError(
                    f"Resume checkpoint seed={loaded_state.seed} != configured {cfg.seed}"
                )
            if loaded_state.total_steps != schedule_total_steps:
                raise ValueError(
                    f"Resume checkpoint total_steps={loaded_state.total_steps} != "
                    f"configured schedule_total_steps={schedule_total_steps}"
                )
            start_epoch = loaded_state.epoch
            start_step_in_epoch = loaded_state.next_step_in_epoch
            global_step = loaded_state.global_step
            supervised_tokens_seen = loaded_state.supervised_tokens_seen
            cumulative_k_counts.update(loaded_state.cumulative_k_counts)
            grad_norms_history = list(loaded_state.grad_norms_history)
            had_non_finite = loaded_state.had_non_finite
            latest_val_metrics = dict(loaded_state.latest_val_metrics)
            epoch_val_history = list(loaded_state.epoch_val_history)
            resumed_from = str(resume_dir)

    # Exact token-weighted windowed train-loss accumulators
    win_loss_sum = 0.0
    win_valid_tokens = 0
    win_k_loss_sum: dict[int, float] = defaultdict(float)
    win_k_valid_tokens: dict[int, int] = defaultdict(int)
    win_k_counts: dict[str, int] = defaultdict(int)

    def _make_state(ep: int, next_step_idx: int) -> TrainingResumeState:
        return TrainingResumeState(
            model_type=cfg.model_type,
            seed=cfg.seed,
            epoch=ep,
            next_step_in_epoch=next_step_idx,
            global_step=global_step,
            total_steps=schedule_total_steps,
            supervised_tokens_seen=supervised_tokens_seen,
            cumulative_k_counts=dict(cumulative_k_counts),
            grad_norms_history=list(grad_norms_history),
            had_non_finite=had_non_finite,
            latest_val_metrics=dict(latest_val_metrics),
            epoch_val_history=list(epoch_val_history),
        )

    def _save_latest_checkpoint(ep: int, next_step_idx: int) -> None:
        save_checkpoint(
            checkpoint_dir=cfg.output_dir / LATEST_CHECKPOINT_DIRNAME,
            model=model,
            resume_state=_make_state(ep, next_step_idx),
            optimizer=optimizer,
            scheduler=scheduler,
            k_sampler_rng=k_sampler_rng,
            tokenizer=tokenizer,
            val_metrics=latest_val_metrics or None,
            include_resume_state=True,
        )

    def _run_val_and_log(
        ep_display: int,
        ep_fraction: float,
        *,
        include_dev_em: bool = False,
    ) -> dict[str, Any]:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        val_rec: dict[str, Any] = {
            "record_type": "val",
            "model_type": cfg.model_type,
            "seed": cfg.seed,
            "step": global_step,
            "epoch": ep_display,
            "epoch_fraction": round(ep_fraction, 4),
        }
        if val_examples:
            val_metrics = evaluate_val_losses(
                model,
                val_examples,
                pad_token_id=pad_token_id,
                max_seq_len=cfg.max_seq_len,
                batch_size=cfg.micro_batch_size,
                device=device,
                bf16=cfg.bf16,
                pad_to_multiple_of=cfg.pad_to_multiple_of,
            )
            val_rec.update(val_metrics)
        if (
            include_dev_em
            and cfg.run_dev_em
            and cfg.val_prompts_parquet is not None
            and tokenizer is not None
        ):
            dev_em = evaluate_dev_exact_match(
                model,
                val_prompts_parquet=cfg.val_prompts_parquet,
                tokenizer=tokenizer,
                model_type=cfg.model_type,
                device=device,
                bf16=cfg.bf16,
                max_items=cfg.dev_em_max_items,
                max_new_tokens=cfg.dev_em_max_new_tokens,
                loop_k=cfg.dev_em_loop_k,
                seed=cfg.seed,
            )
            val_rec.update(dev_em)
        metrics_logger.log(val_rec)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        val_k1 = val_rec.get("val_loss_k1")
        val_k3 = val_rec.get("val_loss_k3")
        alpha_m = val_rec.get("mean_abs_alpha")
        print(
            f"[val] {cfg.model_type} step={global_step}/{target_stop_step} "
            f"ep={ep_fraction:.2f} val_k1={val_k1} val_k3={val_k3} mean|a|={alpha_m}",
            flush=True,
        )
        return val_rec

    model.train()
    stop_requested = global_step >= target_stop_step

    for epoch_idx in range(start_epoch, cfg.num_epochs):
        if stop_requested:
            break
        windows = _iter_epoch_step_windows(
            train_examples,
            epoch_idx=epoch_idx,
            seed=cfg.seed,
            micro_batch_size=cfg.micro_batch_size,
            grad_accum_steps=cfg.grad_accum_steps,
        )
        step_offset = start_step_in_epoch if epoch_idx == start_epoch else 0
        if step_offset >= len(windows):
            continue
        mid_epoch_val_steps = _compute_mid_epoch_val_steps(len(windows), cfg.val_every_epochs)

        for win_idx in range(step_offset, len(windows)):
            if global_step >= target_stop_step:
                stop_requested = True
                break

            window = windows[win_idx]
            window_valid_tokens = sum(ex.supervised_tokens for mb in window for ex in mb)
            optimizer.zero_grad(set_to_none=True)
            should_log_step = (global_step + 1) % max(1, cfg.log_every_steps) == 0 or (
                global_step + 1
            ) == target_stop_step
            step_hidden_norm: float | None = None

            for mb_idx, mb_examples in enumerate(window):
                k = k_sampler_rng.choice(cfg.train_loop_ks) if is_looped else 1
                input_ids, attn_mask, pos_ids, labels = collate_stage4_batch(
                    mb_examples,
                    pad_token_id=pad_token_id,
                    max_seq_len=cfg.max_seq_len,
                    device=device,
                    pad_to_multiple_of=cfg.pad_to_multiple_of,
                )
                capture_h = is_looped and should_log_step and mb_idx == len(window) - 1
                with _autocast_context(device, cfg.bf16):
                    mb_loss_sum_t, mb_loss_sum_val, mb_valid, h_norm = _forward_model(
                        model,
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        position_ids=pos_ids,
                        labels=labels,
                        num_loops=k,
                        capture_hidden_norm=capture_h,
                    )
                if h_norm is not None:
                    step_hidden_norm = h_norm

                if mb_valid > 0 and window_valid_tokens > 0:
                    if not math.isfinite(mb_loss_sum_val):
                        had_non_finite = True
                    # Exact token-weighted effective-batch CE: sum(loss_i) / sum(valid_tokens_i)
                    (mb_loss_sum_t / float(window_valid_tokens)).backward()
                    win_loss_sum += mb_loss_sum_val
                    win_valid_tokens += mb_valid
                    win_k_loss_sum[k] += mb_loss_sum_val
                    win_k_valid_tokens[k] += mb_valid
                    supervised_tokens_seen += mb_valid

                k_key = str(k)
                cumulative_k_counts[k_key] = cumulative_k_counts.get(k_key, 0) + 1
                win_k_counts[k_key] += 1

            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            grad_norm_val = float(grad_norm_t.detach().item())
            if not math.isfinite(grad_norm_val):
                had_non_finite = True
            grad_norms_history.append(grad_norm_val)

            group_lrs = _extract_group_lrs(optimizer)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1

            next_ep = epoch_idx + 1 if (win_idx + 1) >= len(windows) else epoch_idx
            next_win = 0 if (win_idx + 1) >= len(windows) else (win_idx + 1)
            epoch_fraction = float(epoch_idx) + float(win_idx + 1) / float(len(windows))

            if should_log_step:
                train_rec: dict[str, Any] = {
                    "record_type": "train",
                    "model_type": cfg.model_type,
                    "seed": cfg.seed,
                    "step": global_step,
                    "epoch": epoch_idx + 1,
                    "epoch_fraction": round(epoch_fraction, 4),
                    "train_loss": (
                        win_loss_sum / float(win_valid_tokens)
                        if win_valid_tokens > 0
                        else float("nan")
                    ),
                    "train_loss_k1": (
                        win_k_loss_sum[1] / float(win_k_valid_tokens[1])
                        if win_k_valid_tokens[1] > 0
                        else None
                    ),
                    "train_loss_k2": (
                        win_k_loss_sum[2] / float(win_k_valid_tokens[2])
                        if win_k_valid_tokens[2] > 0
                        else None
                    ),
                    "train_loss_k3": (
                        win_k_loss_sum[3] / float(win_k_valid_tokens[3])
                        if win_k_valid_tokens[3] > 0
                        else None
                    ),
                    "grad_norm": grad_norm_val,
                    "supervised_tokens_seen": supervised_tokens_seen,
                    "window_k_counts": dict(win_k_counts),
                    "cumulative_k_counts": dict(cumulative_k_counts),
                    **group_lrs,
                }
                if isinstance(model, LoopedOLMo2):
                    train_rec.update(model.stabilizer_stats(hidden_norm=step_hidden_norm))
                metrics_logger.log(train_rec)
                print(
                    f"[train] {cfg.model_type} step={global_step}/{target_stop_step} "
                    f"loss={train_rec['train_loss']:.4f} grad={grad_norm_val:.3f} "
                    f"mean|a|={train_rec.get('mean_abs_alpha')}",
                    flush=True,
                )
                win_loss_sum = 0.0
                win_valid_tokens = 0
                win_k_loss_sum.clear()
                win_k_valid_tokens.clear()
                win_k_counts.clear()

            is_epoch_end = (win_idx + 1) == len(windows)
            is_mid_epoch_val = (win_idx + 1) in mid_epoch_val_steps and not is_epoch_end
            is_final_target = global_step >= target_stop_step

            if is_mid_epoch_val and not is_final_target:
                latest_val_metrics = _run_val_and_log(
                    epoch_idx + 1,
                    epoch_fraction,
                    include_dev_em=False,
                )

            if is_epoch_end:
                latest_val_metrics = _run_val_and_log(
                    epoch_idx + 1,
                    float(epoch_idx + 1),
                    include_dev_em=True,
                )
                epoch_val_history.append(latest_val_metrics)
                if cfg.save_epoch_checkpoints:
                    save_checkpoint(
                        checkpoint_dir=cfg.output_dir / f"epoch_{epoch_idx + 1}",
                        model=model,
                        resume_state=_make_state(next_ep, next_win),
                        tokenizer=tokenizer,
                        val_metrics=latest_val_metrics,
                        include_resume_state=False,
                    )
                _save_latest_checkpoint(next_ep, next_win)
            elif is_final_target or (
                cfg.save_every_steps > 0 and global_step % cfg.save_every_steps == 0
            ):
                if is_final_target:
                    latest_val_metrics = _run_val_and_log(
                        epoch_idx + 1,
                        epoch_fraction,
                        include_dev_em=False,
                    )
                _save_latest_checkpoint(next_ep, next_win)

            if is_final_target:
                stop_requested = True
                break

    if not latest_val_metrics and val_examples:
        latest_val_metrics = _run_val_and_log(
            max(1, start_epoch),
            float(global_step) / float(max(1, steps_per_epoch)),
            include_dev_em=False,
        )

    summary: dict[str, Any] = {
        "model_type": cfg.model_type,
        "model_id_or_path": cfg.model_id_or_path,
        "seed": cfg.seed,
        "device": str(device),
        "bf16_autocast": bool(device.type == "cuda" and cfg.bf16),
        "use_8bit_adam": use_8bit,
        "max_seq_len": cfg.max_seq_len,
        "num_epochs": cfg.num_epochs,
        "micro_batch_size": cfg.micro_batch_size,
        "grad_accum_steps": cfg.grad_accum_steps,
        "effective_batch_size": cfg.micro_batch_size * cfg.grad_accum_steps,
        "global_step": global_step,
        "target_stop_step": target_stop_step,
        "schedule_total_steps": schedule_total_steps,
        "supervised_tokens_seen": supervised_tokens_seen,
        "cumulative_k_counts": cumulative_k_counts,
        "resumed_from": resumed_from,
        "had_non_finite": had_non_finite,
        "train_dataset_stats": asdict(train_stats),
        "val_dataset_stats": asdict(val_stats),
        "final_val_metrics": latest_val_metrics,
        "epoch_val_history": epoch_val_history,
        "grad_norms_count": len(grad_norms_history),
        "grad_norms_max": max(grad_norms_history) if grad_norms_history else 0.0,
        "metrics_jsonl": str(resolved_metrics_path),
    }
    atomic_write_json(summary, cfg.output_dir / TRAIN_SUMMARY_FILENAME)
    warmup_steps = (
        max(1, round(schedule_total_steps * cfg.warmup_ratio))
        if schedule_total_steps > 1 and cfg.warmup_ratio > 0.0
        else 0
    )
    return _TrainRunResult(
        summary=summary,
        grad_norms=grad_norms_history,
        warmup_steps=warmup_steps,
    )


def run_training(
    cfg: TrainingConfig,
    *,
    model: nn.Module | None = None,
    tokenizer: Any | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run matched Stage 4 training (`M3`, `M4`, or `M5`) with atomic Drive-safe checkpointing."""
    resolved_device = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    resolved_tokenizer = tokenizer
    # Load tokenizer for all arms (including M4) so saved epoch checkpoints carry tokenizer files
    if resolved_tokenizer is None and (
        model is None or cfg.model_type in ("m3", "m5") or cfg.run_dev_em
    ):
        resolved_tokenizer = AutoTokenizer.from_pretrained(cfg.model_id_or_path)

    train_examples, train_stats = load_stage4_examples(
        cfg.train_parquet,
        model_type=cfg.model_type,
        max_seq_len=cfg.max_seq_len,
        tokenizer=resolved_tokenizer,
    )
    val_examples, val_stats = load_stage4_examples(
        cfg.val_parquet,
        model_type=cfg.model_type,
        max_seq_len=cfg.max_seq_len,
        tokenizer=resolved_tokenizer,
    )

    resolved_model = model if model is not None else _instantiate_model(cfg, resolved_device)
    nn.Module.to(resolved_model, device=resolved_device)

    result = _train_with_loaded_components(
        cfg,
        model=resolved_model,
        tokenizer=resolved_tokenizer,
        train_examples=train_examples,
        train_stats=train_stats,
        val_examples=val_examples,
        val_stats=val_stats,
        device=resolved_device,
    )
    return result.summary


def run_stabilizer_pilot(
    *,
    output_dir: Path,
    train_parquet: Path,
    val_parquet: Path,
    model_id_or_path: str = BASE_1B_ID,
    metrics_path: Path | None = None,
    seed: int = STAGE4_PRIMARY_SEED,
    target_steps: int = PILOT_TARGET_STEPS,
    data_fraction: float = PILOT_DATA_FRACTION,
    max_seq_len: int = STAGE4_MAX_SEQ_LEN,
    micro_batch_size: int = STAGE4_MICRO_BATCH_SIZE,
    grad_accum_steps: int = STAGE4_GRAD_ACCUM_STEPS,
    bf16: bool = True,
    use_8bit_adam: bool | None = None,
    gradient_checkpointing: bool = True,
    log_every_steps: int = STAGE4_LOG_EVERY_STEPS,
    save_every_steps: int = 50,
    resume: bool = True,
    partition: LoopPartition | None = None,
    model: LoopedOLMo2 | None = None,
    tokenizer: Any | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run Milestone 3.5 ~150-step M5 stabilizer pilot and evaluate all 4 pass gates."""
    resolved_device = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    resolved_tokenizer = (
        tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(model_id_or_path)
    )

    full_train_examples, full_train_stats = load_stage4_examples(
        train_parquet,
        model_type="m5",
        max_seq_len=max_seq_len,
        tokenizer=resolved_tokenizer,
    )
    val_examples, val_stats = load_stage4_examples(
        val_parquet,
        model_type="m5",
        max_seq_len=max_seq_len,
        tokenizer=resolved_tokenizer,
    )

    # Size the 3-group LR schedule to the full 3-epoch Stage 4 horizon (plan §3D)
    full_steps_per_epoch = math.ceil(
        math.ceil(len(full_train_examples) / micro_batch_size) / grad_accum_steps
    )
    full_schedule_steps = full_steps_per_epoch * STAGE4_NUM_EPOCHS

    pilot_examples = select_stratified_pilot_subset(
        full_train_examples,
        fraction=data_fraction,
        seed=seed,
    )
    pilot_steps_per_epoch = math.ceil(
        math.ceil(len(pilot_examples) / micro_batch_size) / grad_accum_steps
    )
    pilot_epochs = max(
        STAGE4_NUM_EPOCHS,
        math.ceil(target_steps / max(1, pilot_steps_per_epoch)),
    )
    pilot_train_stats = Stage4DatasetStats(
        total_rows_read=full_train_stats.total_rows_read,
        kept_examples=len(pilot_examples),
        truncated_rows=full_train_stats.truncated_rows,
        dropped_zero_supervised_rows=full_train_stats.dropped_zero_supervised_rows,
        total_tokens=sum(len(ex.input_ids) for ex in pilot_examples),
        supervised_tokens=sum(ex.supervised_tokens for ex in pilot_examples),
    )

    cfg = TrainingConfig(
        model_type="m5",
        output_dir=output_dir,
        train_parquet=train_parquet,
        val_parquet=val_parquet,
        model_id_or_path=model_id_or_path,
        metrics_path=metrics_path,
        seed=seed,
        num_epochs=pilot_epochs,
        max_seq_len=max_seq_len,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        bf16=bf16,
        use_8bit_adam=use_8bit_adam,
        gradient_checkpointing=gradient_checkpointing,
        log_every_steps=log_every_steps,
        save_every_steps=save_every_steps,
        save_epoch_checkpoints=False,
        resume=resume,
        max_steps=target_steps,
        schedule_total_steps=full_schedule_steps,
        partition=partition,
    )

    resolved_model = model if model is not None else _instantiate_model(cfg, resolved_device)
    nn.Module.to(resolved_model, device=resolved_device)

    result = _train_with_loaded_components(
        cfg,
        model=resolved_model,
        tokenizer=resolved_tokenizer,
        train_examples=pilot_examples,
        train_stats=pilot_train_stats,
        val_examples=val_examples,
        val_stats=val_stats,
        device=resolved_device,
    )
    summary = result.summary
    gate_report = evaluate_pilot_gates(
        final_val_metrics=cast(dict[str, Any], summary["final_val_metrics"]),
        grad_norms=result.grad_norms,
        warmup_steps=result.warmup_steps,
        had_non_finite=bool(summary["had_non_finite"]),
    )
    report: dict[str, Any] = {
        "target_steps": target_steps,
        "data_fraction": data_fraction,
        "pilot_examples": len(pilot_examples),
        "full_train_examples": len(full_train_examples),
        "full_schedule_steps": full_schedule_steps,
        "global_step": summary["global_step"],
        **gate_report,
        "train_summary_path": str(output_dir / TRAIN_SUMMARY_FILENAME),
    }
    atomic_write_json(report, output_dir / PILOT_REPORT_FILENAME)
    return report
