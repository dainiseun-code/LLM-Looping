"""Matched fp32-master / bf16-autocast / AdamW8bit trainer and Milestone 3.5 pilot (Milestone 4)."""

from __future__ import annotations

import contextlib
import inspect
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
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
    PILOT_ALPHA_ACTIVE_PATH_EPS,
    PILOT_DATA_FRACTION,
    PILOT_INCREMENT_COS_DELTA_STEPS,
    PILOT_MAX_GRAD_NORM_ABS,
    PILOT_MAX_GRAD_NORM_SPIKE_MULT,
    PILOT_MIN_ALPHA_PATH_EFFICIENCY,
    PILOT_MIN_ALPHA_RETENTION_RATIO,
    PILOT_MIN_FRAC_ACTIVE_CHANNELS,
    PILOT_MIN_MAX_ABS_ALPHA,
    PILOT_MIN_MEAN_ABS_ALPHA,
    PILOT_MIN_VAL_LOSS_GAIN,
    PILOT_PREOPEN_TARGET_STEPS,
    PILOT_TARGET_STEPS,
    PILOT_VAL_EVERY_STEPS,
    PROBE_DEFAULT_INIT_GATE_AS,
    PROBE_MAX_EFFECTIVE_KICK,
    PROBE_MIN_CORE_GRAD_SHIFT,
    PROBE_NUM_GRAD_DRAWS,
    STAGE4_ADAM_BETAS,
    STAGE4_ADAM_EPS,
    STAGE4_GATE_FREEZE_STEPS,
    STAGE4_GATE_RAMP_STEPS,
    STAGE4_GRAD_ACCUM_STEPS,
    STAGE4_INIT_GATE_A,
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
    STAGE4_VAL_EVERY_STEPS,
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
PROBE_REPORT_FILENAME = "probe_gate_init.json"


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
    alpha_snapshots: list[tuple[int, torch.Tensor]]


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
    val_every_steps: int = STAGE4_VAL_EVERY_STEPS
    init_gate_a: float = STAGE4_INIT_GATE_A
    gate_freeze_steps: int = STAGE4_GATE_FREEZE_STEPS
    gate_ramp_steps: int = STAGE4_GATE_RAMP_STEPS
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


def gate_lr_scale(
    step: int,
    *,
    freeze_steps: int,
    ramp_steps: int,
    total_steps: int,
    warmup_ratio: float = STAGE4_WARMUP_RATIO,
    min_lr_ratio: float = STAGE4_MIN_LR_RATIO,
) -> float:
    """Return LR multiplier for `gate_a` (0.0 while frozen; linear ramp + cosine after).

    Used identically by both `LambdaLR` and the gradient freeze mask (`scale == 0.0`) so the
    unfreeze boundary is off-by-one-safe. Reduces to `compute_warmup_cosine_scale` when
    `freeze_steps <= 0`.
    """
    if freeze_steps <= 0:
        return compute_warmup_cosine_scale(
            step,
            total_steps=total_steps,
            warmup_ratio=warmup_ratio,
            min_lr_ratio=min_lr_ratio,
        )
    if step < freeze_steps:
        return 0.0
    post_step = step - freeze_steps
    post_total = max(1, total_steps - freeze_steps)
    if post_total <= 1:
        return 1.0
    eff_ramp = min(max(0, ramp_steps), post_total)
    if eff_ramp > 0 and post_step < eff_ramp:
        return float(post_step + 1) / float(eff_ramp)
    decay_steps = max(1, post_total - eff_ramp)
    progress = min(1.0, max(0.0, float(post_step - eff_ramp + 1) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def build_warmup_cosine_scheduler(
    optimizer: Optimizer,
    *,
    total_steps: int,
    warmup_ratio: float = STAGE4_WARMUP_RATIO,
    min_lr_ratio: float = STAGE4_MIN_LR_RATIO,
    gate_freeze_steps: int = STAGE4_GATE_FREEZE_STEPS,
    gate_ramp_steps: int = STAGE4_GATE_RAMP_STEPS,
    expect_gate_group: bool | None = None,
) -> LambdaLR:
    """Build per-group warmup + cosine decay scheduler (supporting gate freeze/unfreeze)."""

    def _standard_fn(step: int) -> float:
        return compute_warmup_cosine_scale(
            step,
            total_steps=total_steps,
            warmup_ratio=warmup_ratio,
            min_lr_ratio=min_lr_ratio,
        )

    def _gate_fn(step: int) -> float:
        return gate_lr_scale(
            step,
            freeze_steps=gate_freeze_steps,
            ramp_steps=gate_ramp_steps,
            total_steps=total_steps,
            warmup_ratio=warmup_ratio,
            min_lr_ratio=min_lr_ratio,
        )

    by_group_name: dict[str, Callable[[int], float]] = {
        "gate_a": _gate_fn,
        "anchor_and_step": _standard_fn,
        "backbone_decay": _standard_fn,
        "backbone_no_decay": _standard_fn,
    }
    group_names: list[str] = []
    lr_lambdas: list[Callable[[int], float]] = []
    for idx, group in enumerate(optimizer.param_groups):
        raw_name = group.get("group_name")
        if not isinstance(raw_name, str) or raw_name not in by_group_name:
            raise ValueError(
                f"Optimizer param_group[{idx}] has missing/unknown group_name={raw_name!r}; "
                f"expected one of {sorted(by_group_name)}."
            )
        group_names.append(raw_name)
        lr_lambdas.append(by_group_name[raw_name])

    has_gate = "gate_a" in group_names
    if expect_gate_group is not None and has_gate != expect_gate_group:
        raise ValueError(
            f"Expected gate_a param group={expect_gate_group}, but optimizer groups={group_names}"
        )
    return LambdaLR(optimizer, lr_lambda=lr_lambdas)


def compute_alpha_delta_rms(alpha: torch.Tensor, *, init_gate_a: float) -> float:
    """Return RMS movement of `alpha = tanh(a)` away from its initial `tanh(init_gate_a)`."""
    alpha_f = alpha.detach().float()
    alpha0 = math.tanh(float(init_gate_a))
    return float(((alpha_f - alpha0) ** 2).mean().sqrt().item())


def compute_alpha_path_metrics(
    snapshots: Sequence[tuple[int, torch.Tensor]],
    *,
    freeze_steps: int = 0,
    active_path_eps: float = PILOT_ALPHA_ACTIVE_PATH_EPS,
    increment_delta_steps: int = PILOT_INCREMENT_COS_DELTA_STEPS,
) -> dict[str, Any]:
    """Compute per-channel post-unfreeze path efficiency and disjoint-increment cosine.

    For post-unfreeze snapshots `t_0 ... t_K` (starting at `t_0 >= freeze_steps`):
        `net_j  = |α_j(t_K) − α_j(t_0)|`
        `path_j = Σ_k |α_j(t_k) − α_j(t_{k−1})|`
        `eff_j  = net_j / path_j` over active channels (`path_j > active_path_eps`)
    """
    dedup: dict[int, torch.Tensor] = {}
    for step_idx, snap in snapshots:
        if step_idx >= freeze_steps:
            dedup[int(step_idx)] = snap.detach().cpu().float()
    ordered_steps = sorted(dedup)
    post_snaps = [dedup[s] for s in ordered_steps]

    if len(post_snaps) < 2:
        return {
            "alpha_path_efficiency": None,
            "frac_active_channels": 0.0,
            "num_post_unfreeze_intervals": 0,
            "alpha_increment_cos": None,
            "alpha_increment_delta_steps": None,
        }

    net = (post_snaps[-1] - post_snaps[0]).abs()
    path = torch.zeros_like(net)
    for idx in range(1, len(post_snaps)):
        path = path + (post_snaps[idx] - post_snaps[idx - 1]).abs()

    active_mask = path > active_path_eps
    frac_active = float(active_mask.float().mean().item())
    path_eff = (
        float((net[active_mask] / path[active_mask]).mean().item())
        if bool(active_mask.any())
        else 0.0
    )

    inc_cos: float | None = None
    inc_delta_used: int | None = None
    t_now = ordered_steps[-1]
    t_mid = t_now - increment_delta_steps
    t_prev = t_now - 2 * increment_delta_steps
    if t_mid in dedup and t_prev in dedup:
        d1 = dedup[t_mid] - dedup[t_prev]
        d2 = dedup[t_now] - dedup[t_mid]
        inc_delta_used = increment_delta_steps
    elif len(post_snaps) >= 3:
        d1 = post_snaps[-2] - post_snaps[-3]
        d2 = post_snaps[-1] - post_snaps[-2]
        inc_delta_used = ordered_steps[-1] - ordered_steps[-2]
    else:
        d1 = None
        d2 = None

    if d1 is not None and d2 is not None:
        n1 = float(d1.norm().item())
        n2 = float(d2.norm().item())
        if n1 > 1e-12 and n2 > 1e-12:
            inc_cos = float(F.cosine_similarity(d1.unsqueeze(0), d2.unsqueeze(0)).item())

    return {
        "alpha_path_efficiency": path_eff,
        "frac_active_channels": frac_active,
        "num_post_unfreeze_intervals": len(post_snaps) - 1,
        "alpha_increment_cos": inc_cos,
        "alpha_increment_delta_steps": inc_delta_used,
    }


def _pairwise_cosine_mean(vectors: Sequence[torch.Tensor]) -> float | None:
    """Return mean pairwise cosine similarity across `>= 2` vectors (computed in fp32)."""
    if len(vectors) < 2:
        return None
    cos_vals: list[float] = []
    for i in range(len(vectors)):
        vi = vectors[i].float()
        ni = float(vi.norm().item())
        if ni <= 1e-12:
            continue
        for j in range(i + 1, len(vectors)):
            vj = vectors[j].float()
            nj = float(vj.norm().item())
            if nj <= 1e-12:
                continue
            cos_vals.append(float(torch.dot(vi, vj).item() / (ni * nj)))
    if not cos_vals:
        return None
    return float(sum(cos_vals) / float(len(cos_vals)))


def _build_effective_batch_draws(
    examples: Sequence[Stage4Example],
    *,
    num_draws: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    seed: int,
) -> list[list[list[Stage4Example]]]:
    """Build `num_draws` deterministic effective-batch micro-batch windows (wrapping if tiny)."""
    if not examples or num_draws <= 0:
        return []
    eff_bsz = micro_batch_size * grad_accum_steps
    rng = random.Random(seed)
    pool: list[Stage4Example] = []
    needed = num_draws * eff_bsz
    while len(pool) < needed:
        order = list(examples)
        rng.shuffle(order)
        pool.extend(order)

    draws: list[list[list[Stage4Example]]] = []
    for d in range(num_draws):
        chunk = pool[d * eff_bsz : (d + 1) * eff_bsz]
        mbs = [
            chunk[start : start + micro_batch_size]
            for start in range(0, len(chunk), micro_batch_size)
        ]
        draws.append(mbs)
    return draws


def _accumulate_draw_gradients(
    model: LoopedOLMo2,
    window: Sequence[Sequence[Stage4Example]],
    *,
    num_loops: int,
    pad_token_id: int,
    max_seq_len: int,
    device: torch.device,
    bf16: bool,
    pad_to_multiple_of: int = 8,
    capture_core_grad: bool = False,
) -> dict[str, Any]:
    """Run one token-weighted effective-batch backward pass matching training accumulation."""
    model.zero_grad(set_to_none=True)
    window_valid_tokens = sum(ex.supervised_tokens for mb in window for ex in mb)
    loss_sum_total = 0.0
    valid_total = 0
    for mb_examples in window:
        input_ids, attn_mask, pos_ids, labels = collate_stage4_batch(
            mb_examples,
            pad_token_id=pad_token_id,
            max_seq_len=max_seq_len,
            device=device,
            pad_to_multiple_of=pad_to_multiple_of,
        )
        with _autocast_context(device, bf16):
            mb_loss_sum_t, mb_loss_sum_val, mb_valid, _ = _forward_model(
                model,
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                labels=labels,
                num_loops=num_loops,
                capture_hidden_norm=False,
            )
        if mb_valid > 0 and window_valid_tokens > 0:
            (mb_loss_sum_t / float(window_valid_tokens)).backward()
            loss_sum_total += mb_loss_sum_val
            valid_total += mb_valid

    sq_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            sq_norm += float(p.grad.detach().float().pow(2).sum().item())
    total_grad_norm = math.sqrt(sq_norm)

    gate_grad = (
        model.loop_gate_a.grad.detach().cpu().float().clone()
        if model.loop_gate_a.grad is not None
        else torch.zeros_like(model.loop_gate_a, device="cpu", dtype=torch.float32)
    )
    beta_grad_norm = (
        float(model.prelude_anchor_beta.grad.detach().float().norm().item())
        if model.prelude_anchor_beta.grad is not None
        else 0.0
    )
    step_grad_norm = (
        float(model.refinement_step_emb.grad.detach().float().norm().item())
        if model.refinement_step_emb.grad is not None
        else 0.0
    )

    core_grad: torch.Tensor | None = None
    if capture_core_grad:
        core_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        parts = [
            p.grad.detach().to(device="cpu", dtype=core_dtype).reshape(-1)
            for p in model.core.parameters()
            if p.grad is not None
        ]
        core_grad = torch.cat(parts) if parts else torch.empty(0, dtype=core_dtype)

    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "loss": loss_sum_total / float(valid_total) if valid_total > 0 else float("nan"),
        "total_grad_norm": total_grad_norm,
        "gate_grad": gate_grad,
        "beta_grad_norm": beta_grad_norm,
        "step_emb_grad_norm": step_grad_norm,
        "core_grad": core_grad,
    }


def measure_gate_grad_coherence(
    model: LoopedOLMo2,
    train_examples: Sequence[Stage4Example],
    *,
    pad_token_id: int,
    max_seq_len: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    device: torch.device,
    bf16: bool = True,
    pad_to_multiple_of: int = 8,
    num_loops: int = 3,
    num_draws: int = PROBE_NUM_GRAD_DRAWS,
    seed: int = STAGE4_PRIMARY_SEED,
) -> dict[str, Any]:
    """Measure 4-draw cross-batch `g_a` cosine coherence without mutating model weights."""
    draws = _build_effective_batch_draws(
        train_examples,
        num_draws=num_draws,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        seed=seed + 9_973,
    )
    if not draws:
        return {
            "num_draws": 0,
            "num_loops": num_loops,
            "gate_grad_cos": None,
            "gate_grad_mean": None,
            "gate_grad_std": None,
            "gate_grad_norm": None,
            "gate_grad_frac_pos": None,
            "gate_grad_frac_neg": None,
        }

    was_training = model.training
    model.train()
    gate_grads: list[torch.Tensor] = []
    try:
        for window in draws:
            res = _accumulate_draw_gradients(
                model,
                window,
                num_loops=num_loops,
                pad_token_id=pad_token_id,
                max_seq_len=max_seq_len,
                device=device,
                bf16=bf16,
                pad_to_multiple_of=pad_to_multiple_of,
                capture_core_grad=False,
            )
            gate_grads.append(cast(torch.Tensor, res["gate_grad"]))
    finally:
        model.zero_grad(set_to_none=True)
        if not was_training:
            model.eval()

    return {
        "num_draws": len(gate_grads),
        "num_loops": num_loops,
        "gate_grad_cos": _pairwise_cosine_mean(gate_grads),
        "gate_grad_mean": float(sum(float(g.mean().item()) for g in gate_grads) / len(gate_grads)),
        "gate_grad_std": float(sum(float(g.std().item()) for g in gate_grads) / len(gate_grads)),
        "gate_grad_norm": float(sum(float(g.norm().item()) for g in gate_grads) / len(gate_grads)),
        "gate_grad_frac_pos": float(
            sum(float((g > 0.0).float().mean().item()) for g in gate_grads) / len(gate_grads)
        ),
        "gate_grad_frac_neg": float(
            sum(float((g < 0.0).float().mean().item()) for g in gate_grads) / len(gate_grads)
        ),
    }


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
    init_gate_a: float = STAGE4_INIT_GATE_A,
    gate_freeze_steps: int = STAGE4_GATE_FREEZE_STEPS,
    gate_ramp_steps: int = STAGE4_GATE_RAMP_STEPS,
    gate_lr_peak: float = STAGE4_LR_GATE_A,
    alpha_path_metrics: dict[str, Any] | None = None,
    final_gate_grad_stats: dict[str, Any] | None = None,
    require_path_efficiency: bool | None = None,
    min_mean_abs_alpha: float = PILOT_MIN_MEAN_ABS_ALPHA,
    min_max_abs_alpha: float = PILOT_MIN_MAX_ABS_ALPHA,
    min_val_loss_gain: float = PILOT_MIN_VAL_LOSS_GAIN,
    min_alpha_path_efficiency: float = PILOT_MIN_ALPHA_PATH_EFFICIENCY,
    min_frac_active_channels: float = PILOT_MIN_FRAC_ACTIVE_CHANNELS,
    min_alpha_retention_ratio: float = PILOT_MIN_ALPHA_RETENTION_RATIO,
    max_grad_norm_abs: float = PILOT_MAX_GRAD_NORM_ABS,
    max_grad_norm_spike_mult: float = PILOT_MAX_GRAD_NORM_SPIKE_MULT,
) -> dict[str, Any]:
    """Evaluate Milestone 3.5 M5 stabilizer pilot gates (legacy `a=0` & pre-open paths)."""
    mean_abs_alpha = float(final_val_metrics.get("mean_abs_alpha", 0.0))
    max_abs_alpha = float(final_val_metrics.get("max_abs_alpha", 0.0))
    val_k1 = float(final_val_metrics.get("val_loss_k1", float("nan")))
    val_k3 = float(final_val_metrics.get("val_loss_k3", float("nan")))
    val_gain = val_k1 - val_k3 if math.isfinite(val_k1) and math.isfinite(val_k3) else float("nan")

    path_m = alpha_path_metrics or {}
    path_eff = path_m.get("alpha_path_efficiency", final_val_metrics.get("alpha_path_efficiency"))
    frac_active = float(
        path_m.get("frac_active_channels", final_val_metrics.get("frac_active_channels", 0.0))
    )
    inc_cos = path_m.get("alpha_increment_cos", final_val_metrics.get("alpha_increment_cos"))
    inc_delta = path_m.get(
        "alpha_increment_delta_steps", final_val_metrics.get("alpha_increment_delta_steps")
    )
    num_intervals = int(
        path_m.get(
            "num_post_unfreeze_intervals",
            final_val_metrics.get("num_post_unfreeze_intervals", 0),
        )
    )

    finite_grads = all(math.isfinite(g) for g in grad_norms) and len(grad_norms) > 0
    max_grad = max(grad_norms) if finite_grads else float("inf")
    post_warmup = (
        list(grad_norms[warmup_steps:]) if len(grad_norms) > warmup_steps else list(grad_norms)
    )
    median_post = statistics.median(post_warmup) if finite_grads and post_warmup else float("inf")
    spike_limit = min(max_grad_norm_abs, max_grad_norm_spike_mult * max(1.0, median_post))
    max_post = max(post_warmup) if finite_grads and post_warmup else float("inf")

    val_margin_ok = math.isfinite(val_gain) and val_gain >= min_val_loss_gain
    no_spikes_ok = (
        not had_non_finite
        and finite_grads
        and max_grad <= max_grad_norm_abs
        and max_post <= spike_limit
    )

    use_preopen_gates = (
        require_path_efficiency if require_path_efficiency is not None else (init_gate_a != 0.0)
    )
    alpha_retention_floor = max(
        min_mean_abs_alpha, min_alpha_retention_ratio * abs(math.tanh(float(init_gate_a)))
    )

    if use_preopen_gates:
        alpha_retained_ok = (
            math.isfinite(mean_abs_alpha) and mean_abs_alpha >= alpha_retention_floor
        )
        frac_active_ok = math.isfinite(frac_active) and frac_active >= min_frac_active_channels
        path_eff_ok = (
            path_eff is not None
            and math.isfinite(float(path_eff))
            and float(path_eff) >= min_alpha_path_efficiency
        )
        gates: dict[str, bool] = {
            "alpha_retained_passed": alpha_retained_ok,
            "frac_active_channels_passed": frac_active_ok,
            "alpha_path_efficiency_passed": path_eff_ok,
            "val_loss_margin_passed": val_margin_ok,
            "no_grad_norm_spikes": no_spikes_ok,
        }
        all_passed = all(gates.values())
        extend_recommended = (
            alpha_retained_ok
            and frac_active_ok
            and path_eff_ok
            and no_spikes_ok
            and not val_margin_ok
        )
        thresholds: dict[str, Any] = {
            "min_mean_abs_alpha": min_mean_abs_alpha,
            "alpha_retention_floor": alpha_retention_floor,
            "min_frac_active_channels": min_frac_active_channels,
            "min_alpha_path_efficiency": min_alpha_path_efficiency,
            "min_val_loss_gain": min_val_loss_gain,
            "max_grad_norm_abs": max_grad_norm_abs,
            "max_grad_norm_spike_mult": max_grad_norm_spike_mult,
        }
    else:
        mean_alpha_ok = math.isfinite(mean_abs_alpha) and mean_abs_alpha >= min_mean_abs_alpha
        max_alpha_ok = math.isfinite(max_abs_alpha) and max_abs_alpha >= min_max_abs_alpha
        gates = {
            "mean_abs_alpha_passed": mean_alpha_ok,
            "max_abs_alpha_passed": max_alpha_ok,
            "val_loss_margin_passed": val_margin_ok,
            "no_grad_norm_spikes": no_spikes_ok,
        }
        all_passed = mean_alpha_ok and max_alpha_ok and val_margin_ok and no_spikes_ok
        extend_recommended = mean_alpha_ok and max_alpha_ok and no_spikes_ok and not val_margin_ok
        thresholds = {
            "min_mean_abs_alpha": min_mean_abs_alpha,
            "min_max_abs_alpha": min_max_abs_alpha,
            "min_val_loss_gain": min_val_loss_gain,
            "max_grad_norm_abs": max_grad_norm_abs,
            "max_grad_norm_spike_mult": max_grad_norm_spike_mult,
        }

    return {
        "init_gate_a": float(init_gate_a),
        "gate_freeze_steps": int(gate_freeze_steps),
        "gate_ramp_steps": int(gate_ramp_steps),
        "gate_lr_peak": float(gate_lr_peak),
        "mean_alpha": final_val_metrics.get("mean_alpha"),
        "mean_abs_alpha": mean_abs_alpha,
        "max_abs_alpha": max_abs_alpha,
        "frac_pos_alpha": final_val_metrics.get("frac_pos_alpha"),
        "alpha_mean_abs_ratio": final_val_metrics.get("alpha_mean_abs_ratio"),
        "alpha_delta_rms": final_val_metrics.get("alpha_delta_rms"),
        "alpha_path_efficiency": path_eff,
        "frac_active_channels": frac_active,
        "num_post_unfreeze_intervals": num_intervals,
        "alpha_increment_cos": inc_cos,
        "alpha_increment_delta_steps": inc_delta,
        "final_gate_grad_cos": (
            final_gate_grad_stats.get("gate_grad_cos")
            if final_gate_grad_stats is not None
            else None
        ),
        "final_gate_grad_stats": final_gate_grad_stats,
        "mean_abs_beta": final_val_metrics.get("mean_abs_beta"),
        "step_emb_norm_ratio": final_val_metrics.get("step_emb_norm_ratio"),
        "val_loss_k1": val_k1,
        "val_loss_k3": val_k3,
        "val_loss_gain_k3_vs_k1": val_gain,
        "max_grad_norm": max_grad,
        "median_post_warmup_grad_norm": median_post,
        "grad_norm_spike_limit": spike_limit,
        "thresholds": thresholds,
        "gates": gates,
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
    if cfg.gate_freeze_steps < 0:
        raise ValueError(f"gate_freeze_steps must be >= 0, got {cfg.gate_freeze_steps}")
    if cfg.gate_ramp_steps < 0:
        raise ValueError(f"gate_ramp_steps must be >= 0, got {cfg.gate_ramp_steps}")
    if cfg.val_every_steps < 0:
        raise ValueError(f"val_every_steps must be >= 0, got {cfg.val_every_steps}")

    pad_token_id = int(
        getattr(tokenizer, "pad_token_id", None)
        or getattr(getattr(model, "config", None), "pad_token_id", None)
        or 0
    )
    is_looped = isinstance(model, LoopedOLMo2)
    if (cfg.init_gate_a != 0.0 or cfg.gate_freeze_steps > 0) and (
        cfg.model_type == "m3" or not is_looped
    ):
        raise ValueError(
            "init_gate_a and gate_freeze_steps are only supported for looped models (m4/m5), "
            f"got model_type={cfg.model_type!r} ({type(model).__name__})."
        )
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

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = find_latest_resume_checkpoint(cfg.output_dir) if cfg.resume else None
    # Pre-open loop_gate_a ONLY on fresh looped start, before optimizer construction
    if resume_dir is None and is_looped and cfg.init_gate_a != 0.0:
        assert isinstance(model, LoopedOLMo2)
        with torch.no_grad():
            model.loop_gate_a.fill_(float(cfg.init_gate_a))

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
        gate_freeze_steps=cfg.gate_freeze_steps if is_looped else 0,
        gate_ramp_steps=cfg.gate_ramp_steps,
        expect_gate_group=is_looped,
    )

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
    alpha_snapshots: list[tuple[int, torch.Tensor]] = []
    resumed_from: str | None = None

    if resume_dir is not None:
        loaded_state = load_resume_checkpoint(
            checkpoint_dir=resume_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            k_sampler_rng=k_sampler_rng,
            device=device,
            alpha_snapshots_out=alpha_snapshots,
        )
        if loaded_state.model_type != cfg.model_type:
            raise ValueError(
                f"Resume checkpoint model_type={loaded_state.model_type!r} != "
                f"configured {cfg.model_type!r}"
            )
        if loaded_state.seed != cfg.seed:
            raise ValueError(f"Resume checkpoint seed={loaded_state.seed} != configured {cfg.seed}")
        if loaded_state.total_steps != schedule_total_steps:
            raise ValueError(
                f"Resume checkpoint total_steps={loaded_state.total_steps} != "
                f"configured schedule_total_steps={schedule_total_steps}"
            )
        if not math.isclose(loaded_state.init_gate_a, cfg.init_gate_a, abs_tol=1e-9):
            raise ValueError(
                f"Resume checkpoint init_gate_a={loaded_state.init_gate_a} != "
                f"configured {cfg.init_gate_a}"
            )
        if loaded_state.gate_freeze_steps != cfg.gate_freeze_steps:
            raise ValueError(
                f"Resume checkpoint gate_freeze_steps={loaded_state.gate_freeze_steps} != "
                f"configured {cfg.gate_freeze_steps}"
            )
        if cfg.gate_freeze_steps > 0 and loaded_state.gate_ramp_steps != cfg.gate_ramp_steps:
            raise ValueError(
                f"Resume checkpoint gate_ramp_steps={loaded_state.gate_ramp_steps} != "
                f"configured {cfg.gate_ramp_steps}"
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
    elif isinstance(model, LoopedOLMo2) and cfg.gate_freeze_steps == 0:
        alpha_snapshots.append((0, model.alpha.detach().cpu().float()))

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
            init_gate_a=float(cfg.init_gate_a),
            gate_freeze_steps=int(cfg.gate_freeze_steps),
            gate_ramp_steps=int(cfg.gate_ramp_steps),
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
            alpha_snapshots=alpha_snapshots,
        )

    def _is_gate_frozen_at(step_idx: int) -> bool:
        if not is_looped or cfg.gate_freeze_steps <= 0:
            return False
        return (
            gate_lr_scale(
                step_idx,
                freeze_steps=cfg.gate_freeze_steps,
                ramp_steps=cfg.gate_ramp_steps,
                total_steps=schedule_total_steps,
                warmup_ratio=cfg.warmup_ratio,
                min_lr_ratio=cfg.min_lr_ratio,
            )
            == 0.0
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
            "alpha_frozen": _is_gate_frozen_at(max(0, global_step - 1)),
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
        if isinstance(model, LoopedOLMo2):
            alpha_now = model.alpha.detach().cpu().float()
            alpha_snapshots.append((global_step, alpha_now))
            val_rec["alpha_delta_rms"] = compute_alpha_delta_rms(
                alpha_now, init_gate_a=cfg.init_gate_a
            )
            val_rec.update(
                compute_alpha_path_metrics(
                    alpha_snapshots,
                    freeze_steps=cfg.gate_freeze_steps,
                )
            )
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
        path_eff = val_rec.get("alpha_path_efficiency")
        print(
            f"[val] {cfg.model_type} step={global_step}/{target_stop_step} "
            f"ep={ep_fraction:.2f} val_k1={val_k1} val_k3={val_k3} "
            f"mean|a|={alpha_m} path_eff={path_eff} frozen={val_rec['alpha_frozen']}",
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

            alpha_frozen_now = _is_gate_frozen_at(global_step)
            if alpha_frozen_now and isinstance(model, LoopedOLMo2):
                model.loop_gate_a.grad = None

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

            # Capture exact unfreeze-boundary snapshot t_0 when exiting gate freeze
            if (
                isinstance(model, LoopedOLMo2)
                and cfg.gate_freeze_steps > 0
                and global_step == cfg.gate_freeze_steps
            ):
                alpha_snapshots.append((global_step, model.alpha.detach().cpu().float()))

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
                    "alpha_frozen": alpha_frozen_now,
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
                    train_rec["alpha_delta_rms"] = compute_alpha_delta_rms(
                        model.alpha, init_gate_a=cfg.init_gate_a
                    )
                metrics_logger.log(train_rec)
                print(
                    f"[train] {cfg.model_type} step={global_step}/{target_stop_step} "
                    f"loss={train_rec['train_loss']:.4f} grad={grad_norm_val:.3f} "
                    f"mean|a|={train_rec.get('mean_abs_alpha')} frozen={alpha_frozen_now}",
                    flush=True,
                )
                win_loss_sum = 0.0
                win_valid_tokens = 0
                win_k_loss_sum.clear()
                win_k_valid_tokens.clear()
                win_k_counts.clear()

            is_epoch_end = (win_idx + 1) == len(windows)
            is_final_target = global_step >= target_stop_step
            use_step_val = cfg.val_every_steps > 0
            is_step_val = use_step_val and (global_step % cfg.val_every_steps == 0)
            is_mid_epoch_val = (
                (not use_step_val) and ((win_idx + 1) in mid_epoch_val_steps) and not is_epoch_end
            )

            if is_epoch_end:
                should_val_on_epoch_end = (
                    (not use_step_val)
                    or is_step_val
                    or is_final_target
                    or cfg.save_epoch_checkpoints
                    or cfg.run_dev_em
                )
                if should_val_on_epoch_end:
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
                        val_metrics=latest_val_metrics or None,
                        include_resume_state=False,
                    )
                _save_latest_checkpoint(next_ep, next_win)
            else:
                if is_step_val or is_mid_epoch_val or is_final_target:
                    latest_val_metrics = _run_val_and_log(
                        epoch_idx + 1,
                        epoch_fraction,
                        include_dev_em=False,
                    )
                if is_final_target or (
                    cfg.save_every_steps > 0 and global_step % cfg.save_every_steps == 0
                ):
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
        "init_gate_a": float(cfg.init_gate_a),
        "gate_freeze_steps": int(cfg.gate_freeze_steps),
        "gate_ramp_steps": int(cfg.gate_ramp_steps),
        "gate_lr_peak": float(cfg.lr_gate_a) if is_looped else None,
        "val_every_steps": int(cfg.val_every_steps),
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
        alpha_snapshots=alpha_snapshots,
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
    target_steps: int | None = None,
    data_fraction: float = PILOT_DATA_FRACTION,
    max_seq_len: int = STAGE4_MAX_SEQ_LEN,
    micro_batch_size: int = STAGE4_MICRO_BATCH_SIZE,
    grad_accum_steps: int = STAGE4_GRAD_ACCUM_STEPS,
    lr_gate_a: float = STAGE4_LR_GATE_A,
    init_gate_a: float = STAGE4_INIT_GATE_A,
    gate_freeze_steps: int = STAGE4_GATE_FREEZE_STEPS,
    gate_ramp_steps: int = STAGE4_GATE_RAMP_STEPS,
    val_every_steps: int = PILOT_VAL_EVERY_STEPS,
    bf16: bool = True,
    use_8bit_adam: bool | None = None,
    gradient_checkpointing: bool = True,
    log_every_steps: int = STAGE4_LOG_EVERY_STEPS,
    save_every_steps: int = 50,
    resume: bool = True,
    measure_final_gate_grad_cos: bool = True,
    num_grad_draws: int = PROBE_NUM_GRAD_DRAWS,
    partition: LoopPartition | None = None,
    model: LoopedOLMo2 | None = None,
    tokenizer: Any | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run Milestone 3.5 M5 stabilizer pilot and evaluate pass gates (legacy & pre-open)."""
    resolved_target_steps = (
        target_steps
        if target_steps is not None
        else (PILOT_PREOPEN_TARGET_STEPS if init_gate_a != 0.0 else PILOT_TARGET_STEPS)
    )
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
        math.ceil(resolved_target_steps / max(1, pilot_steps_per_epoch)),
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
        lr_gate_a=lr_gate_a,
        init_gate_a=init_gate_a,
        gate_freeze_steps=gate_freeze_steps,
        gate_ramp_steps=gate_ramp_steps,
        val_every_steps=val_every_steps,
        bf16=bf16,
        use_8bit_adam=use_8bit_adam,
        gradient_checkpointing=gradient_checkpointing,
        log_every_steps=log_every_steps,
        save_every_steps=save_every_steps,
        save_epoch_checkpoints=False,
        resume=resume,
        max_steps=resolved_target_steps,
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
    path_metrics = compute_alpha_path_metrics(
        result.alpha_snapshots,
        freeze_steps=gate_freeze_steps,
    )
    final_gate_grad_stats: dict[str, Any] | None = None
    if measure_final_gate_grad_cos and isinstance(resolved_model, LoopedOLMo2) and pilot_examples:
        pad_id = int(
            getattr(resolved_tokenizer, "pad_token_id", None)
            or getattr(getattr(resolved_model, "config", None), "pad_token_id", None)
            or 0
        )
        final_gate_grad_stats = measure_gate_grad_coherence(
            resolved_model,
            pilot_examples,
            pad_token_id=pad_id,
            max_seq_len=max_seq_len,
            micro_batch_size=micro_batch_size,
            grad_accum_steps=grad_accum_steps,
            device=resolved_device,
            bf16=bf16,
            pad_to_multiple_of=cfg.pad_to_multiple_of,
            num_loops=3,
            num_draws=num_grad_draws,
            seed=seed,
        )

    gate_report = evaluate_pilot_gates(
        final_val_metrics=cast(dict[str, Any], summary["final_val_metrics"]),
        grad_norms=result.grad_norms,
        warmup_steps=result.warmup_steps,
        had_non_finite=bool(summary["had_non_finite"]),
        init_gate_a=init_gate_a,
        gate_freeze_steps=gate_freeze_steps,
        gate_ramp_steps=gate_ramp_steps,
        gate_lr_peak=lr_gate_a,
        alpha_path_metrics=path_metrics,
        final_gate_grad_stats=final_gate_grad_stats,
    )
    report: dict[str, Any] = {
        "target_steps": resolved_target_steps,
        "data_fraction": data_fraction,
        "val_every_steps": val_every_steps,
        "pilot_examples": len(pilot_examples),
        "full_train_examples": len(full_train_examples),
        "full_schedule_steps": full_schedule_steps,
        "global_step": summary["global_step"],
        **gate_report,
        "train_summary_path": str(output_dir / TRAIN_SUMMARY_FILENAME),
    }
    atomic_write_json(report, output_dir / PILOT_REPORT_FILENAME)
    return report


def probe_gate_init(
    *,
    output_path: Path,
    train_parquet: Path,
    val_parquet: Path,
    model_id_or_path: str = BASE_1B_ID,
    init_gate_as: Sequence[float] = PROBE_DEFAULT_INIT_GATE_AS,
    probe_ks: Sequence[int] = (2, 3),
    num_grad_draws: int = PROBE_NUM_GRAD_DRAWS,
    seed: int = STAGE4_PRIMARY_SEED,
    max_seq_len: int = STAGE4_MAX_SEQ_LEN,
    micro_batch_size: int = STAGE4_MICRO_BATCH_SIZE,
    grad_accum_steps: int = STAGE4_GRAD_ACCUM_STEPS,
    bf16: bool = True,
    gradient_checkpointing: bool = True,
    val_max_items: int = 0,
    delta_ratio_max_items: int = 32,
    partition: LoopPartition | None = None,
    model: LoopedOLMo2 | None = None,
    tokenizer: Any | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Read-only step-0 probe sweeping `a_init` across `k=1..3` losses, kicks, and 4-draw grads."""
    resolved_device = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    resolved_tokenizer = (
        tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(model_id_or_path)
    )
    train_examples, _ = load_stage4_examples(
        train_parquet,
        model_type="m5",
        max_seq_len=max_seq_len,
        tokenizer=resolved_tokenizer,
    )
    val_examples, _ = load_stage4_examples(
        val_parquet,
        model_type="m5",
        max_seq_len=max_seq_len,
        tokenizer=resolved_tokenizer,
    )
    if val_max_items > 0 and len(val_examples) > val_max_items:
        rng = random.Random(seed)
        val_copy = list(val_examples)
        rng.shuffle(val_copy)
        val_examples = val_copy[:val_max_items]

    if model is not None:
        resolved_model = model
    else:
        base_model = Olmo2ForCausalLM.from_pretrained(model_id_or_path, dtype=torch.float32)
        base_model.config.use_cache = False
        resolved_model = LoopedOLMo2(
            base_model,
            partition=partition,
            loop_gradient_checkpointing=gradient_checkpointing,
        )
    nn.Module.to(resolved_model, device=resolved_device)

    pad_id = int(
        getattr(resolved_tokenizer, "pad_token_id", None)
        or getattr(getattr(resolved_model, "config", None), "pad_token_id", None)
        or 0
    )
    orig_gate_a = resolved_model.loop_gate_a.detach().clone()
    orig_beta = resolved_model.prelude_anchor_beta.detach().clone()
    orig_step = resolved_model.refinement_step_emb.detach().clone()

    draws = _build_effective_batch_draws(
        train_examples,
        num_draws=num_grad_draws,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        seed=seed + 13_337,
    )
    delta_subset = val_examples[: min(len(val_examples), max(1, delta_ratio_max_items))]
    ks_tuple = tuple(sorted({int(k) for k in probe_ks if int(k) >= 2}))
    max_probe_k = max(ks_tuple) if ks_tuple else 3

    try:
        with torch.no_grad():
            resolved_model.loop_gate_a.zero_()
            resolved_model.prelude_anchor_beta.zero_()
            resolved_model.refinement_step_emb.zero_()

        # 1. Baseline k=1 val loss and k=1 Core gradients (invariant across a_init)
        k1_val_metrics = evaluate_val_losses(
            resolved_model,
            val_examples,
            pad_token_id=pad_id,
            max_seq_len=max_seq_len,
            batch_size=micro_batch_size,
            device=resolved_device,
            bf16=bf16,
            eval_ks=(1,),
        )
        val_loss_k1 = float(k1_val_metrics["val_loss_k1"])

        resolved_model.train()
        k1_core_grads: list[torch.Tensor] = []
        k1_core_norms: list[float] = []
        k1_total_grad_norms: list[float] = []
        for window in draws:
            res_k1 = _accumulate_draw_gradients(
                resolved_model,
                window,
                num_loops=1,
                pad_token_id=pad_id,
                max_seq_len=max_seq_len,
                device=resolved_device,
                bf16=bf16,
                capture_core_grad=True,
            )
            cg = cast(torch.Tensor, res_k1["core_grad"])
            k1_core_grads.append(cg)
            k1_core_norms.append(float(cg.float().norm().item()))
            k1_total_grad_norms.append(float(res_k1["total_grad_norm"]))

        # 2. Sweep each candidate init_gate_a
        results_by_a: list[dict[str, Any]] = []
        for a_val in init_gate_as:
            a_f = float(a_val)
            alpha_f = math.tanh(a_f)
            with torch.no_grad():
                resolved_model.loop_gate_a.fill_(a_f)

            # 2a. Val losses at k in ks_tuple
            val_m = evaluate_val_losses(
                resolved_model,
                val_examples,
                pad_token_id=pad_id,
                max_seq_len=max_seq_len,
                batch_size=micro_batch_size,
                device=resolved_device,
                bf16=bf16,
                eval_ks=ks_tuple,
            )
            val_by_k: dict[int, float] = {1: val_loss_k1}
            for k in ks_tuple:
                val_by_k[k] = float(val_m.get(f"val_loss_k{k}", float("nan")))

            # 2b. Residual delta ratio & effective kick on Passes 2..max_probe_k
            resolved_model.eval()
            delta_sums: dict[int, float] = defaultdict(float)
            kick_sums: dict[int, float] = defaultdict(float)
            delta_batches = 0
            with torch.no_grad():
                for start in range(0, len(delta_subset), micro_batch_size):
                    batch = delta_subset[start : start + micro_batch_size]
                    in_ids, attn_m, pos_ids, _ = collate_stage4_batch(
                        batch,
                        pad_token_id=pad_id,
                        max_seq_len=max_seq_len,
                        device=resolved_device,
                    )
                    with _autocast_context(resolved_device, bf16):
                        ratios = resolved_model.measure_loop_delta_ratios(
                            input_ids=in_ids,
                            attention_mask=attn_m,
                            position_ids=pos_ids,
                            num_loops=max_probe_k,
                        )
                    for pass_idx, (d_ratio, eff_kick) in ratios.items():
                        delta_sums[pass_idx] += d_ratio
                        kick_sums[pass_idx] += eff_kick
                    delta_batches += 1

            pass_perturbation: dict[str, dict[str, float]] = {}
            for pass_idx in range(2, max_probe_k + 1):
                denom = float(max(1, delta_batches))
                pass_perturbation[f"pass_{pass_idx}"] = {
                    "delta_ratio": delta_sums[pass_idx] / denom,
                    "effective_kick": kick_sums[pass_idx] / denom,
                }

            # 2c. 4-draw gradient diagnostics at each k in ks_tuple
            resolved_model.train()
            per_k_grads: dict[str, dict[str, Any]] = {}
            for k in ks_tuple:
                gate_grads: list[torch.Tensor] = []
                core_diffs: list[torch.Tensor] = []
                shift_ratios: list[float] = []
                cos_to_k1: list[float] = []
                beta_norms: list[float] = []
                step_norms: list[float] = []
                total_norms: list[float] = []

                for draw_idx, window in enumerate(draws):
                    res_k = _accumulate_draw_gradients(
                        resolved_model,
                        window,
                        num_loops=k,
                        pad_token_id=pad_id,
                        max_seq_len=max_seq_len,
                        device=resolved_device,
                        bf16=bf16,
                        capture_core_grad=True,
                    )
                    gate_grads.append(cast(torch.Tensor, res_k["gate_grad"]))
                    beta_norms.append(float(res_k["beta_grad_norm"]))
                    step_norms.append(float(res_k["step_emb_grad_norm"]))
                    total_norms.append(float(res_k["total_grad_norm"]))

                    cg_k = cast(torch.Tensor, res_k["core_grad"]).float()
                    cg_1 = k1_core_grads[draw_idx].float()
                    diff = cg_k - cg_1
                    norm_1 = max(1e-12, k1_core_norms[draw_idx])
                    norm_k = max(1e-12, float(cg_k.norm().item()))
                    shift_ratios.append(float(diff.norm().item() / norm_1))
                    cos_to_k1.append(float(torch.dot(cg_k, cg_1).item() / (norm_k * norm_1)))
                    core_diffs.append(
                        diff.to(
                            dtype=torch.bfloat16
                            if resolved_device.type == "cuda"
                            else torch.float32
                        )
                    )

                n_draws_actual = max(1, len(gate_grads))
                per_k_grads[f"k{k}"] = {
                    "val_loss": val_by_k[k],
                    "val_gap_vs_k1": val_by_k[k] - val_loss_k1,
                    "gate_grad_cos": _pairwise_cosine_mean(gate_grads),
                    "gate_grad_mean": float(
                        sum(float(g.mean().item()) for g in gate_grads) / n_draws_actual
                    ),
                    "gate_grad_std": float(
                        sum(float(g.std().item()) for g in gate_grads) / n_draws_actual
                    ),
                    "gate_grad_norm": float(
                        sum(float(g.norm().item()) for g in gate_grads) / n_draws_actual
                    ),
                    "gate_grad_frac_pos": float(
                        sum(float((g > 0.0).float().mean().item()) for g in gate_grads)
                        / n_draws_actual
                    ),
                    "gate_grad_frac_neg": float(
                        sum(float((g < 0.0).float().mean().item()) for g in gate_grads)
                        / n_draws_actual
                    ),
                    "core_grad_shift_ratio": float(sum(shift_ratios) / n_draws_actual),
                    "core_grad_cos_to_k1": float(sum(cos_to_k1) / n_draws_actual),
                    "core_diff_cross_batch_cos": _pairwise_cosine_mean(core_diffs),
                    "beta_grad_norm": float(sum(beta_norms) / n_draws_actual),
                    "step_emb_grad_norm": float(sum(step_norms) / n_draws_actual),
                    "total_grad_norm": float(sum(total_norms) / n_draws_actual),
                }

            loss_seq = [val_by_k[1]] + [val_by_k[k] for k in ks_tuple]
            all_finite = all(math.isfinite(x) for x in loss_seq) and all(
                math.isfinite(float(per_k_grads[f"k{k}"]["total_grad_norm"])) for k in ks_tuple
            )
            monotone_nondecreasing = all_finite and all(
                loss_seq[i] <= loss_seq[i + 1] + 1e-12 for i in range(len(loss_seq) - 1)
            )
            max_kick = max(
                (v["effective_kick"] for v in pass_perturbation.values()),
                default=0.0,
            )
            k3_stats = per_k_grads.get("k3") or per_k_grads.get(f"k{max_probe_k}", {})
            qualifies = (
                a_f > 0.0
                and all_finite
                and max_kick <= PROBE_MAX_EFFECTIVE_KICK
                and float(k3_stats.get("core_grad_shift_ratio", 0.0)) >= PROBE_MIN_CORE_GRAD_SHIFT
                and (k3_stats.get("core_diff_cross_batch_cos") or 0.0) > 0.0
                and (k3_stats.get("gate_grad_cos") or 0.0) > 0.0
                and float(k3_stats.get("total_grad_norm", float("inf"))) <= PILOT_MAX_GRAD_NORM_ABS
            )

            row_entry: dict[str, Any] = {
                "init_gate_a": a_f,
                "alpha_init": alpha_f,
                "val_loss_k1": val_loss_k1,
                "val_loss_k2": val_by_k.get(2),
                "val_loss_k3": val_by_k.get(3),
                "val_gap_k2_vs_k1": (val_by_k[2] - val_loss_k1) if 2 in val_by_k else None,
                "val_gap_k3_vs_k1": (val_by_k[3] - val_loss_k1) if 3 in val_by_k else None,
                "monotone_nondecreasing": monotone_nondecreasing,
                "all_finite": all_finite,
                "max_effective_kick": max_kick,
                "pass_perturbation": pass_perturbation,
                "per_k": per_k_grads,
                "qualifies": qualifies,
            }
            results_by_a.append(row_entry)
            print(
                f"[probe] a={a_f:.3f} (alpha={alpha_f:.4f}) "
                f"val_k1={val_loss_k1:.4f} k2={val_by_k.get(2)} k3={val_by_k.get(3)} "
                f"max_kick={max_kick:.3f} "
                f"core_shift_k3={k3_stats.get('core_grad_shift_ratio')} "
                f"core_cos_k3={k3_stats.get('core_diff_cross_batch_cos')} "
                f"gate_cos_k3={k3_stats.get('gate_grad_cos')} qualifies={qualifies}",
                flush=True,
            )
    finally:
        with torch.no_grad():
            resolved_model.loop_gate_a.copy_(orig_gate_a)
            resolved_model.prelude_anchor_beta.copy_(orig_beta)
            resolved_model.refinement_step_emb.copy_(orig_step)
        resolved_model.zero_grad(set_to_none=True)

    qualifying = [r for r in results_by_a if r["qualifies"]]
    qualifying.sort(key=lambda r: float(r["init_gate_a"]))
    best = qualifying[0] if qualifying else None
    suggested_lr_gate_a = STAGE4_LR_GATE_A
    if best is not None:
        best_k3 = best["per_k"].get("k3") or best["per_k"].get(f"k{max_probe_k}", {})
        g_cos = best_k3.get("gate_grad_cos") or 0.0
        g_mean = best_k3.get("gate_grad_mean") or 0.0
        if g_cos >= 0.30 and g_mean > 0.0:
            suggested_lr_gate_a = 1e-3

    report: dict[str, Any] = {
        "model_id_or_path": model_id_or_path,
        "seed": seed,
        "num_val_examples": len(val_examples),
        "num_delta_ratio_examples": len(delta_subset),
        "num_grad_draws": num_grad_draws,
        "micro_batch_size": micro_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "val_loss_k1": val_loss_k1,
        "k1_mean_total_grad_norm": float(
            sum(k1_total_grad_norms) / max(1, len(k1_total_grad_norms))
        ),
        "selection_criteria": {
            "min_core_grad_shift_ratio": PROBE_MIN_CORE_GRAD_SHIFT,
            "max_effective_kick": PROBE_MAX_EFFECTIVE_KICK,
            "require_core_diff_cross_batch_cos_gt_0": True,
            "require_gate_grad_cos_gt_0": True,
            "max_grad_norm_abs": PILOT_MAX_GRAD_NORM_ABS,
            "pick_rule": "smallest qualifying a_init > 0",
        },
        "recommended_init_gate_a": best["init_gate_a"] if best is not None else None,
        "suggested_lr_gate_a": suggested_lr_gate_a if best is not None else None,
        "results": results_by_a,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report, output_path)
    return report
