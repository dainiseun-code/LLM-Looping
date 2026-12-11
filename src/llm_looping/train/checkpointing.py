"""Epoch checkpointing, atomic resume state, and train_metrics.jsonl logging (Milestone 4)."""

from __future__ import annotations

import json
import os
import random
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from transformers import Olmo2ForCausalLM

from llm_looping.data.cot_gen import atomic_write_json
from llm_looping.models.looped_olmo2 import LoopedOLMo2

CHECKPOINT_META_FILENAME = "checkpoint_meta.json"
RESUME_STATE_FILENAME = "resume_state.pt"
LATEST_CHECKPOINT_DIRNAME = "latest"
TRAIN_METRICS_FILENAME = "train_metrics.jsonl"


@dataclass
class TrainingResumeState:
    """Exact progress cursor and telemetry required for deterministic checkpoint resume."""

    model_type: str
    seed: int
    epoch: int
    next_step_in_epoch: int
    global_step: int
    total_steps: int
    supervised_tokens_seen: int
    cumulative_k_counts: dict[str, int] = field(default_factory=dict)
    grad_norms_history: list[float] = field(default_factory=list)
    had_non_finite: bool = False
    latest_val_metrics: dict[str, Any] = field(default_factory=dict)
    epoch_val_history: list[dict[str, Any]] = field(default_factory=list)
    init_gate_a: float = 0.0
    gate_freeze_steps: int = 0
    gate_ramp_steps: int = 0


class MetricsLogger:
    """Append-only, flush-safe JSONL writer/reader for `train_metrics.jsonl`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any]) -> None:
        """Append one JSON record and flush immediately so Colab disconnects lose no logs."""
        line = json.dumps(record, sort_keys=True) + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())

    def read_all(self) -> list[dict[str, Any]]:
        """Read all JSONL metric records logged so far."""
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        for raw in self.path.read_text(encoding="utf-8").splitlines():
            stripped = raw.strip()
            if stripped:
                records.append(json.loads(stripped))
        return records


def capture_rng_states(*, k_sampler_rng: random.Random) -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU/CUDA, and dedicated loop-`k` RNG states."""
    cuda_states: list[torch.Tensor] | None = None
    if torch.cuda.is_available():
        cuda_states = [s.detach().cpu() for s in torch.cuda.get_rng_state_all()]
    return {
        "python_random": random.getstate(),
        "numpy_random": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().detach().cpu(),
        "torch_cuda": cuda_states,
        "k_sampler_rng": k_sampler_rng.getstate(),
    }


def restore_rng_states(
    rng_bundle: dict[str, Any],
    *,
    k_sampler_rng: random.Random,
) -> None:
    """Restore all captured RNG states in place."""
    random.setstate(rng_bundle["python_random"])
    np.random.set_state(rng_bundle["numpy_random"])
    torch_cpu_state = rng_bundle["torch_cpu"]
    if isinstance(torch_cpu_state, torch.Tensor):
        torch.set_rng_state(torch_cpu_state.to(dtype=torch.uint8, device="cpu"))
    cuda_states = rng_bundle.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.to(dtype=torch.uint8, device="cpu") for s in cuda_states])
    k_sampler_rng.setstate(rng_bundle["k_sampler_rng"])


def _save_model_weights(
    model: nn.Module,
    target_dir: Path,
    *,
    tokenizer: Any | None = None,
) -> None:
    if isinstance(model, (LoopedOLMo2, Olmo2ForCausalLM)):
        model.save_pretrained(target_dir)
    else:
        raise TypeError(f"Unsupported model class for checkpoint saving: {type(model).__name__}")
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(target_dir)


def _atomic_replace_dir(stage_dir: Path, final_dir: Path) -> None:
    """Atomically swap a fully written staging directory into `final_dir`."""
    backup_dir: Path | None = None
    if final_dir.exists():
        backup_dir = final_dir.with_name(f"{final_dir.name}.{os.getpid()}.bak")
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        final_dir.rename(backup_dir)
    try:
        stage_dir.rename(final_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not final_dir.exists():
            backup_dir.rename(final_dir)
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)


def save_checkpoint(
    *,
    checkpoint_dir: Path,
    model: nn.Module,
    resume_state: TrainingResumeState,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    k_sampler_rng: random.Random | None = None,
    tokenizer: Any | None = None,
    val_metrics: dict[str, Any] | None = None,
    include_resume_state: bool = True,
    alpha_snapshots: list[tuple[int, torch.Tensor]] | None = None,
) -> Path:
    """Atomically save model weights, metadata, and optional full optimizer/RNG resume state."""
    checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = checkpoint_dir.with_name(f".{checkpoint_dir.name}.{os.getpid()}.tmp")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        _save_model_weights(model, stage_dir, tokenizer=tokenizer)

        meta: dict[str, Any] = {
            **asdict(resume_state),
            "include_resume_state": include_resume_state,
            "val_metrics": val_metrics,
        }
        atomic_write_json(meta, stage_dir / CHECKPOINT_META_FILENAME)

        if include_resume_state:
            if optimizer is None or scheduler is None:
                raise ValueError(
                    "optimizer and scheduler are required when include_resume_state=True"
                )
            if k_sampler_rng is None:
                raise ValueError("k_sampler_rng is required when include_resume_state=True")
            payload: dict[str, Any] = {
                "resume_state": asdict(resume_state),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "rng_states": capture_rng_states(k_sampler_rng=k_sampler_rng),
                "alpha_snapshots": [
                    (int(step_idx), snap.detach().cpu().float())
                    for step_idx, snap in (alpha_snapshots or [])
                ],
            }
            torch.save(payload, stage_dir / RESUME_STATE_FILENAME)

        _atomic_replace_dir(stage_dir, checkpoint_dir)
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        raise

    return checkpoint_dir


def find_latest_resume_checkpoint(output_dir: Path) -> Path | None:
    """Locate the most recent resumable checkpoint under `output_dir` (if any)."""
    latest = output_dir / LATEST_CHECKPOINT_DIRNAME
    if (latest / RESUME_STATE_FILENAME).exists():
        return latest

    epoch_dirs: list[tuple[int, Path]] = []
    if output_dir.exists():
        for child in output_dir.iterdir():
            if child.is_dir() and child.name.startswith("epoch_"):
                suffix = child.name.removeprefix("epoch_")
                if suffix.isdigit() and (child / RESUME_STATE_FILENAME).exists():
                    epoch_dirs.append((int(suffix), child))
    if not epoch_dirs:
        return None
    epoch_dirs.sort(key=lambda pair: pair[0])
    return epoch_dirs[-1][1]


def _move_optimizer_state_to_device(optimizer: Optimizer, device: torch.device) -> None:
    """Move optimizer state tensors to `device`, preserving PyTorch AdamW CPU scalar `step`."""
    for state in optimizer.state.values():
        if not isinstance(state, dict):
            continue
        for key, val in list(state.items()):
            if not isinstance(val, torch.Tensor):
                continue
            if key == "step" and val.ndim == 0:
                state[key] = val.to(device="cpu")
            else:
                state[key] = val.to(device=device)


def load_resume_checkpoint(
    *,
    checkpoint_dir: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    k_sampler_rng: random.Random,
    device: torch.device,
    alpha_snapshots_out: list[tuple[int, torch.Tensor]] | None = None,
) -> TrainingResumeState:
    """Restore model weights, stabilizers, optimizer, scheduler, and exact RNG states."""
    resume_file = checkpoint_dir / RESUME_STATE_FILENAME
    if not resume_file.exists():
        raise FileNotFoundError(f"Missing resume state file: {resume_file}")

    # Load model weights & stabilizers into live instance so optimizer parameter refs survive
    if isinstance(model, LoopedOLMo2):
        reloaded = LoopedOLMo2.from_pretrained(
            checkpoint_dir,
            partition=model.partition,
            loop_gradient_checkpointing=model.loop_gradient_checkpointing,
            torch_dtype=torch.float32,
        )
        model.load_state_dict(reloaded.state_dict(), strict=True)
    elif isinstance(model, Olmo2ForCausalLM):
        reloaded_base = Olmo2ForCausalLM.from_pretrained(
            str(checkpoint_dir),
            dtype=torch.float32,
        )
        model.load_state_dict(reloaded_base.state_dict(), strict=True)
    else:
        raise TypeError(f"Unsupported model class for resume: {type(model).__name__}")
    nn.Module.to(model, device=device)

    payload: dict[str, Any] = torch.load(
        resume_file,
        map_location="cpu",
        weights_only=False,
    )
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    _move_optimizer_state_to_device(optimizer, device)
    scheduler.load_state_dict(payload["scheduler_state_dict"])
    restore_rng_states(payload["rng_states"], k_sampler_rng=k_sampler_rng)
    if alpha_snapshots_out is not None:
        alpha_snapshots_out.clear()
        for step_idx, snap in payload.get("alpha_snapshots", []):
            if isinstance(snap, torch.Tensor):
                alpha_snapshots_out.append((int(step_idx), snap.detach().cpu().float()))

    raw_state = payload["resume_state"]
    return TrainingResumeState(
        model_type=str(raw_state["model_type"]),
        seed=int(raw_state["seed"]),
        epoch=int(raw_state["epoch"]),
        next_step_in_epoch=int(raw_state["next_step_in_epoch"]),
        global_step=int(raw_state["global_step"]),
        total_steps=int(raw_state["total_steps"]),
        supervised_tokens_seen=int(raw_state["supervised_tokens_seen"]),
        cumulative_k_counts={
            str(k): int(v) for k, v in raw_state.get("cumulative_k_counts", {}).items()
        },
        grad_norms_history=[float(x) for x in raw_state.get("grad_norms_history", [])],
        had_non_finite=bool(raw_state.get("had_non_finite", False)),
        latest_val_metrics=dict(raw_state.get("latest_val_metrics", {})),
        epoch_val_history=list(raw_state.get("epoch_val_history", [])),
        init_gate_a=float(raw_state.get("init_gate_a", 0.0)),
        gate_freeze_steps=int(raw_state.get("gate_freeze_steps", 0)),
        gate_ramp_steps=int(raw_state.get("gate_ramp_steps", 0)),
    )
