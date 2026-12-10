"""Fast CPU fp32 invariant unit tests for LoopedOLMo2 (tiny dummy Olmo2Config)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, Olmo2Config, Olmo2ForCausalLM

from llm_looping.models.looped_olmo2 import LoopedOLMo2, LoopPartition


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
        max_position_embeddings=128,
        pad_token_id=0,
    )


def _make_tiny_model(
    seed: int = 42,
    *,
    num_hidden_layers: int = 8,
    partition: LoopPartition | None = None,
    loop_gradient_checkpointing: bool = False,
) -> tuple[Olmo2ForCausalLM, LoopedOLMo2]:
    torch.manual_seed(seed)
    cfg = _tiny_olmo2_config(num_hidden_layers=num_hidden_layers)
    base = AutoModelForCausalLM.from_config(cfg)
    assert isinstance(base, Olmo2ForCausalLM)
    base.float()
    base.eval()
    part = partition if partition is not None else LoopPartition(2, 4, 2)
    looped = LoopedOLMo2(
        base,
        partition=part,
        loop_gradient_checkpointing=loop_gradient_checkpointing,
    ).to(dtype=torch.float32)
    looped.eval()
    return base, looped


def test_step0_pretrained_identity_across_k_fp32() -> None:
    """Invariant 1: Step-0 LoopedOLMo2 matches unmodified Olmo2ForCausalLM (< 1e-6) for k=1..4."""
    base, looped = _make_tiny_model(seed=7, num_hidden_layers=16, partition=LoopPartition(4, 8, 4))
    torch.manual_seed(11)
    input_ids = torch.randint(1, 128, (2, 12), dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :4] = -100

    with torch.no_grad():
        ref_out = base(input_ids=input_ids, labels=labels)
        for k in (1, 2, 3, 4):
            out = looped(input_ids=input_ids, labels=labels, num_loops=k)
            max_diff = (out.logits - ref_out.logits).abs().max().item()
            assert max_diff < 1e-6, f"k={k} logits max_abs_diff={max_diff}"
            assert out.loss is not None and ref_out.loss is not None
            loss_diff = (out.loss - ref_out.loss).abs().item()
            assert loss_diff < 1e-6, f"k={k} loss diff={loss_diff}"


def test_two_step_stabilizer_gradient_wakeup_fp32() -> None:
    """Invariant 2: Step 1 wakes `a` while `beta`/`step_emb` stay 0; Step 2 wakes both."""
    _, looped = _make_tiny_model(seed=13)
    looped.train()
    torch.manual_seed(17)
    input_ids = torch.randint(1, 128, (2, 10), dtype=torch.long)
    labels = input_ids.clone()

    # Step 1 (a = 0, beta = 0, step_emb = 0, k = 3)
    looped.zero_grad()
    out1 = looped(input_ids=input_ids, labels=labels, num_loops=3)
    assert out1.loss is not None
    out1.loss.backward()

    assert looped.loop_gate_a.grad is not None
    assert looped.loop_gate_a.grad.abs().max().item() > 0.0
    assert looped.prelude_anchor_beta.grad is not None
    assert looped.prelude_anchor_beta.grad.abs().max().item() == 0.0
    assert looped.refinement_step_emb.grad is not None
    assert looped.refinement_step_emb.grad.abs().max().item() == 0.0

    # Apply one optimizer step to `a` so alpha = tanh(a) != 0
    with torch.no_grad():
        looped.loop_gate_a.sub_(0.5 * looped.loop_gate_a.grad)
    assert looped.alpha.abs().max().item() > 0.0

    # Step 2 (a != 0, k = 3): both beta and step_emb must now receive non-zero gradients
    looped.zero_grad()
    out2 = looped(input_ids=input_ids, labels=labels, num_loops=3)
    assert out2.loss is not None
    out2.loss.backward()

    assert looped.prelude_anchor_beta.grad is not None
    assert looped.prelude_anchor_beta.grad.abs().max().item() > 0.0
    assert looped.refinement_step_emb.grad is not None
    assert looped.refinement_step_emb.grad.abs().max().item() > 0.0


def test_unbounded_signed_tanh_gate_and_k1_untouched() -> None:
    """Verify alpha = tanh(a) allows negative channels and k=1 does not use stabilizers."""
    _, looped = _make_tiny_model(seed=19)
    with torch.no_grad():
        looped.loop_gate_a.fill_(-0.75)
        looped.prelude_anchor_beta.fill_(0.2)
        looped.refinement_step_emb.fill_(0.1)

    assert (looped.alpha < 0.0).all()
    assert torch.allclose(looped.alpha, torch.tanh(torch.full_like(looped.loop_gate_a, -0.75)))

    looped.train()
    looped.zero_grad()
    input_ids = torch.randint(1, 128, (2, 8), dtype=torch.long)
    out_k1 = looped(input_ids=input_ids, labels=input_ids, num_loops=1)
    assert out_k1.loss is not None
    out_k1.loss.backward()
    assert looped.loop_gate_a.grad is None
    assert looped.prelude_anchor_beta.grad is None
    assert looped.refinement_step_emb.grad is None


def test_per_loop_gradient_checkpointing_parity_and_extrapolation() -> None:
    """Gradient checkpointing must match non-checkpointed logits and grads in fp32."""
    _, looped_no_ckpt = _make_tiny_model(seed=23, loop_gradient_checkpointing=False)
    _, looped_ckpt = _make_tiny_model(seed=23, loop_gradient_checkpointing=True)

    with torch.no_grad():
        torch.manual_seed(29)
        a_init = torch.randn_like(looped_no_ckpt.loop_gate_a) * 0.3
        beta_init = torch.randn_like(looped_no_ckpt.prelude_anchor_beta) * 0.1
        step_init = torch.randn_like(looped_no_ckpt.refinement_step_emb) * 0.1
        for model in (looped_no_ckpt, looped_ckpt):
            model.loop_gate_a.copy_(a_init)
            model.prelude_anchor_beta.copy_(beta_init)
            model.refinement_step_emb.copy_(step_init)

    torch.manual_seed(31)
    input_ids = torch.randint(1, 128, (2, 9), dtype=torch.long)
    labels = input_ids.clone()

    looped_no_ckpt.train()
    looped_ckpt.train()
    out_a = looped_no_ckpt(input_ids=input_ids, labels=labels, num_loops=3)
    out_b = looped_ckpt(input_ids=input_ids, labels=labels, num_loops=3)
    assert out_a.loss is not None and out_b.loss is not None
    assert (out_a.logits - out_b.logits).abs().max().item() < 1e-6
    out_a.loss.backward()
    out_b.loss.backward()

    for name in ("loop_gate_a", "prelude_anchor_beta", "refinement_step_emb"):
        g_a = looped_no_ckpt.stabilizer_parameters()[name].grad
        g_b = looped_ckpt.stabilizer_parameters()[name].grad
        assert g_a is not None and g_b is not None
        assert (g_a - g_b).abs().max().item() < 1e-6

    # Extrapolation to k=5, 6 with single shared refinement step embedding
    looped_no_ckpt.eval()
    with torch.no_grad():
        for k_extrap in (5, 6):
            out_ext = looped_no_ckpt(
                input_ids=input_ids, num_loops=k_extrap, return_loop_hiddens=True
            )
            assert torch.isfinite(out_ext.logits).all()
            assert out_ext.loop_hiddens is not None
            assert len(out_ext.loop_hiddens) == k_extrap


def test_partition_validation_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Validate partition errors, stabilizer parameter count, and save/load parity."""
    cfg = _tiny_olmo2_config(num_hidden_layers=8)
    base = AutoModelForCausalLM.from_config(cfg)
    assert isinstance(base, Olmo2ForCausalLM)
    base.float()
    with pytest.raises(ValueError, match="LoopPartition sum"):
        LoopedOLMo2(base, partition=LoopPartition(4, 8, 4))

    _, looped = _make_tiny_model(seed=37)
    stab_param_count = sum(p.numel() for p in looped.stabilizer_parameters().values())
    assert stab_param_count == 3 * int(looped.config.hidden_size)

    with torch.no_grad():
        torch.manual_seed(41)
        looped.loop_gate_a.copy_(torch.randn_like(looped.loop_gate_a) * 0.4)
        looped.prelude_anchor_beta.copy_(torch.randn_like(looped.prelude_anchor_beta) * 0.15)
        looped.refinement_step_emb.copy_(torch.randn_like(looped.refinement_step_emb) * 0.15)

    ckpt_dir = tmp_path / "looped_ckpt"
    looped.save_pretrained(ckpt_dir)
    reloaded = LoopedOLMo2.from_pretrained(ckpt_dir, torch_dtype=torch.float32)
    reloaded.eval()

    input_ids = torch.randint(1, 128, (2, 10), dtype=torch.long)
    with torch.no_grad():
        orig = looped(input_ids=input_ids, num_loops=4).logits
        restored = reloaded(input_ids=input_ids, num_loops=4).logits
    assert (orig - restored).abs().max().item() < 1e-6

    stats = reloaded.stabilizer_stats(hidden_norm=2.0)
    assert stats["mean_abs_alpha"] > 0.0
    assert stats["max_abs_alpha"] >= stats["mean_abs_alpha"]
    assert stats["step_emb_norm_ratio"] > 0.0
