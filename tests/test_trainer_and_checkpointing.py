"""Fast CPU fp32 tests for Milestone 4 trainer, 3-group optimizer, pilot, and checkpointing."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, Olmo2Config, Olmo2ForCausalLM

from llm_looping.models.looped_olmo2 import LoopedOLMo2, LoopPartition
from llm_looping.train.checkpointing import (
    CHECKPOINT_META_FILENAME,
    LATEST_CHECKPOINT_DIRNAME,
    RESUME_STATE_FILENAME,
    MetricsLogger,
    TrainingResumeState,
    find_latest_resume_checkpoint,
    load_resume_checkpoint,
    save_checkpoint,
)


def _tiny_olmo2_config(
    *,
    num_hidden_layers: int = 8,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_attention_heads: int = 4,
    vocab_size: int = 128,
) -> Olmo2Config:
    return Olmo2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_attention_heads,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=1,
    )


def _make_tiny_looped(
    seed: int = 42,
    *,
    num_hidden_layers: int = 8,
    partition: LoopPartition | None = None,
) -> tuple[Olmo2ForCausalLM, LoopedOLMo2]:
    torch.manual_seed(seed)
    cfg = _tiny_olmo2_config(num_hidden_layers=num_hidden_layers)
    base = AutoModelForCausalLM.from_config(cfg)
    assert isinstance(base, Olmo2ForCausalLM)
    base.float()
    part = partition if partition is not None else LoopPartition(2, 4, 2)
    looped = LoopedOLMo2(base, partition=part, loop_gradient_checkpointing=False).to(
        dtype=torch.float32
    )
    return base, looped


def test_metrics_logger_roundtrip(tmp_path: Path) -> None:
    """MetricsLogger writes flush-safe JSONL records and reads them back cleanly."""
    log_path = tmp_path / "train_metrics.jsonl"
    logger = MetricsLogger(log_path)
    assert logger.read_all() == []

    logger.log({"record_type": "train", "step": 1, "train_loss": 2.5})
    logger.log({"record_type": "val", "step": 5, "val_loss_k1": 2.1, "val_loss_k3": 2.0})

    records = logger.read_all()
    assert len(records) == 2
    assert records[0]["step"] == 1
    assert records[1]["val_loss_k3"] == 2.0


def test_checkpoint_save_and_resume_state_roundtrip_looped_and_base(tmp_path: Path) -> None:
    """save_checkpoint + load_resume_checkpoint restore weights, stabilizers, opt, sched, RNG."""
    _, model_a = _make_tiny_looped(seed=11)
    with torch.no_grad():
        model_a.loop_gate_a.fill_(0.25)
        model_a.prelude_anchor_beta.fill_(-0.08)
        model_a.refinement_step_emb.fill_(0.05)

    opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-3)
    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, lr_lambda=lambda s: 1.0 / (s + 1))

    # Run 1 optimizer step so optimizer momentum buffers are populated
    inp = torch.randint(2, 128, (2, 8), dtype=torch.long)
    out = model_a(input_ids=inp, labels=inp, num_loops=2)
    assert out.loss is not None
    out.loss.backward()
    opt_a.step()
    sched_a.step()
    opt_a.zero_grad()

    k_rng_a = random.Random(101)
    shuf_rng_a = random.Random(202)
    _ = [k_rng_a.choice((1, 2, 3)) for _ in range(5)]
    _ = shuf_rng_a.random()
    random.seed(303)
    np.random.seed(404)
    torch.manual_seed(505)

    state = TrainingResumeState(
        model_type="m5",
        seed=42,
        epoch=1,
        next_microbatch_idx=4,
        global_step=1,
        total_steps=10,
        supervised_tokens_seen=128,
        cumulative_k_counts={"1": 1, "2": 2, "3": 1},
        grad_norms_history=[0.85],
    )
    ckpt_dir = tmp_path / LATEST_CHECKPOINT_DIRNAME
    save_checkpoint(
        checkpoint_dir=ckpt_dir,
        model=model_a,
        resume_state=state,
        optimizer=opt_a,
        scheduler=sched_a,
        k_sampler_rng=k_rng_a,
        shuffle_rng=shuf_rng_a,
        val_metrics={"val_loss_k1": 2.3},
        include_resume_state=True,
    )

    assert (ckpt_dir / CHECKPOINT_META_FILENAME).exists()
    assert (ckpt_dir / RESUME_STATE_FILENAME).exists()
    assert find_latest_resume_checkpoint(tmp_path) == ckpt_dir
    meta = json.loads((ckpt_dir / CHECKPOINT_META_FILENAME).read_text(encoding="utf-8"))
    assert meta["val_metrics"]["val_loss_k1"] == 2.3

    # Expected next random draws from A right after save
    expected_k = [k_rng_a.choice((1, 2, 3)) for _ in range(6)]
    expected_shuf = shuf_rng_a.random()
    expected_py = random.random()
    expected_np = float(np.random.rand())
    expected_torch = float(torch.rand(1).item())

    # Reload into a freshly initialized model_b with different initial weights
    _, model_b = _make_tiny_looped(seed=999)
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-3)
    sched_b = torch.optim.lr_scheduler.LambdaLR(opt_b, lr_lambda=lambda s: 1.0 / (s + 1))
    k_rng_b = random.Random(1)
    shuf_rng_b = random.Random(2)

    restored = load_resume_checkpoint(
        checkpoint_dir=ckpt_dir,
        model=model_b,
        optimizer=opt_b,
        scheduler=sched_b,
        k_sampler_rng=k_rng_b,
        shuffle_rng=shuf_rng_b,
        device=torch.device("cpu"),
    )
    assert restored == state
    assert [k_rng_b.choice((1, 2, 3)) for _ in range(6)] == expected_k
    assert shuf_rng_b.random() == expected_shuf
    assert random.random() == expected_py
    assert float(np.random.rand()) == expected_np
    assert float(torch.rand(1).item()) == expected_torch

    with torch.no_grad():
        logits_a = model_a(input_ids=inp, num_loops=3).logits
        logits_b = model_b(input_ids=inp, num_loops=3).logits
    assert (logits_a - logits_b).abs().max().item() < 1e-6

    # Verify M3 standard Olmo2ForCausalLM epoch checkpoint save (without resume_state)
    base_m3, _ = _make_tiny_looped(seed=55)
    m3_dir = tmp_path / "m3" / "epoch_1"
    save_checkpoint(
        checkpoint_dir=m3_dir,
        model=base_m3,
        resume_state=TrainingResumeState(
            model_type="m3",
            seed=42,
            epoch=1,
            next_microbatch_idx=0,
            global_step=3,
            total_steps=9,
            supervised_tokens_seen=96,
        ),
        include_resume_state=False,
    )
    assert (m3_dir / CHECKPOINT_META_FILENAME).exists()
    assert not (m3_dir / RESUME_STATE_FILENAME).exists()
    reloaded_m3 = Olmo2ForCausalLM.from_pretrained(str(m3_dir), dtype=torch.float32)
    with torch.no_grad():
        assert (
            base_m3(input_ids=inp).logits - reloaded_m3(input_ids=inp).logits
        ).abs().max() < 1e-6
