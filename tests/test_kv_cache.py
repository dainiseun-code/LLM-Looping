"""Fast CPU fp32 parity tests for PerLoopKVCache autoregressive decoding."""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, Olmo2Config, Olmo2ForCausalLM

from llm_looping.models.kv_cache import PerLoopKVCache
from llm_looping.models.looped_olmo2 import LoopedOLMo2, LoopPartition


def _make_nonzero_looped_model(seed: int = 101) -> LoopedOLMo2:
    torch.manual_seed(seed)
    cfg = Olmo2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        pad_token_id=0,
    )
    base = AutoModelForCausalLM.from_config(cfg)
    assert isinstance(base, Olmo2ForCausalLM)
    base.float()
    model = LoopedOLMo2(base, partition=LoopPartition(2, 4, 2)).to(dtype=torch.float32)
    with torch.no_grad():
        model.loop_gate_a.copy_(torch.randn_like(model.loop_gate_a) * 0.45)
        model.prelude_anchor_beta.copy_(torch.randn_like(model.prelude_anchor_beta) * 0.2)
        model.refinement_step_emb.copy_(torch.randn_like(model.refinement_step_emb) * 0.2)
    model.eval()
    return model


@pytest.mark.parametrize("num_loops", [1, 2, 3, 4])
def test_per_loop_kv_cache_autoregressive_parity_fp32(num_loops: int) -> None:
    """Invariant 3: Prefill + step-by-step cached decoding matches full recomputation (< 1e-5)."""
    model = _make_nonzero_looped_model(seed=100 + num_loops)
    torch.manual_seed(200 + num_loops)
    full_ids = torch.randint(1, 128, (2, 11), dtype=torch.long)
    prompt_len = 6

    with torch.no_grad():
        ref_logits = model(input_ids=full_ids, num_loops=num_loops, use_cache=False).logits

        # Prefill prompt_len tokens
        cache = PerLoopKVCache()
        prefill_out = model(
            input_ids=full_ids[:, :prompt_len],
            num_loops=num_loops,
            kv_cache=cache,
            use_cache=True,
        )
        assert prefill_out.kv_cache is cache
        assert cache.get_seq_length() == prompt_len
        expected_slots = (
            model.partition.prelude_layers
            + num_loops * model.partition.core_layers
            + model.partition.coda_layers
        )
        assert cache.num_populated_slots == expected_slots

        prefill_diff = (prefill_out.logits - ref_logits[:, :prompt_len, :]).abs().max().item()
        assert prefill_diff < 1e-5, f"k={num_loops} prefill diff={prefill_diff}"

        # Decode remaining tokens one by one using PerLoopKVCache
        for pos in range(prompt_len, full_ids.shape[1]):
            step_out = model(
                input_ids=full_ids[:, pos : pos + 1],
                num_loops=num_loops,
                kv_cache=cache,
                use_cache=True,
            )
            step_diff = (step_out.logits[:, 0, :] - ref_logits[:, pos, :]).abs().max().item()
            assert step_diff < 1e-5, f"k={num_loops} pos={pos} step diff={step_diff}"
            assert cache.get_seq_length() == pos + 1

        # Verify distinct core loop steps hold distinct cached K/V states when k >= 2
        if num_loops >= 2:
            k1, _ = cache.get_slot(layer_idx=model.partition.core_start, loop_step=1)
            k2, _ = cache.get_slot(layer_idx=model.partition.core_start, loop_step=2)
            assert (k1 - k2).abs().max().item() > 1e-4


def test_per_loop_kv_cache_left_padded_batch_and_eviction() -> None:
    """Verify left-padded batched decoding + dynamic `batch_select_indices` eviction parity."""
    model = _make_nonzero_looped_model(seed=303)
    num_loops = 3

    # Sequence 0 has 2 left pad tokens; sequence 1 has no padding
    prompt_ids = torch.tensor(
        [
            [0, 0, 5, 12, 19, 27],
            [7, 14, 21, 28, 35, 42],
        ],
        dtype=torch.long,
    )
    prompt_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    prompt_pos = (prompt_mask.cumsum(dim=-1) - 1).clamp(min=0)

    next_tok = torch.tensor([[55], [66]], dtype=torch.long)
    next_mask = torch.cat([prompt_mask, torch.ones((2, 1), dtype=torch.long)], dim=-1)
    next_pos = prompt_pos[:, -1:] + 1

    full_ids = torch.cat([prompt_ids, next_tok], dim=-1)
    full_pos = torch.cat([prompt_pos, next_pos], dim=-1)

    with torch.no_grad():
        ref_full = model(
            input_ids=full_ids,
            attention_mask=next_mask,
            position_ids=full_pos,
            num_loops=num_loops,
            use_cache=False,
        ).logits

        cache = PerLoopKVCache()
        model(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            position_ids=prompt_pos,
            num_loops=num_loops,
            kv_cache=cache,
            use_cache=True,
        )
        step1 = model(
            input_ids=next_tok,
            attention_mask=next_mask,
            position_ids=next_pos,
            num_loops=num_loops,
            kv_cache=cache,
            use_cache=True,
        ).logits
        diff_step1 = (step1[:, 0, :] - ref_full[:, -1, :]).abs().max().item()
        assert diff_step1 < 1e-5, f"left-padded decode diff={diff_step1}"

        # Evict sequence 1 (keep sequence 0 only) and decode one more token
        keep = torch.tensor([0], dtype=torch.long)
        cache.batch_select_indices(keep)
        tok2 = torch.tensor([[77]], dtype=torch.long)
        mask2 = torch.cat([next_mask[:1], torch.ones((1, 1), dtype=torch.long)], dim=-1)
        pos2 = next_pos[:1] + 1
        step2 = model(
            input_ids=tok2,
            attention_mask=mask2,
            position_ids=pos2,
            num_loops=num_loops,
            kv_cache=cache,
            use_cache=True,
        ).logits

        seq0_full_ids = torch.cat([full_ids[:1], tok2], dim=-1)
        seq0_full_pos = torch.cat([full_pos[:1], pos2], dim=-1)
        ref_seq0 = model(
            input_ids=seq0_full_ids,
            attention_mask=mask2,
            position_ids=seq0_full_pos,
            num_loops=num_loops,
            use_cache=False,
        ).logits
        diff_evict = (step2[:, 0, :] - ref_seq0[:, -1, :]).abs().max().item()
        assert diff_evict < 1e-5, f"post-eviction decode diff={diff_evict}"
