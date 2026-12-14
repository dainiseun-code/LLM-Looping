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


@pytest.mark.parametrize("fixed_shape", [False, True])
@pytest.mark.parametrize("num_loops", [1, 2, 3, 4])
def test_static_per_loop_kv_cache_autoregressive_parity_fp32(
    num_loops: int,
    fixed_shape: bool,
) -> None:
    """Static-buffer PerLoopKVCache (eager & fixed_shape) matches DynamicCache & full recompute."""
    model = _make_nonzero_looped_model(seed=400 + num_loops)
    torch.manual_seed(500 + num_loops)
    full_ids = torch.randint(1, 128, (2, 11), dtype=torch.long)
    prompt_len = 6
    max_cache_len = 16

    with torch.no_grad():
        ref_logits = model(input_ids=full_ids, num_loops=num_loops, use_cache=False).logits

        dyn_cache = PerLoopKVCache()
        static_cache = PerLoopKVCache(max_cache_len=max_cache_len, fixed_shape=fixed_shape)
        assert static_cache.is_static is True
        assert static_cache.fixed_shape is fixed_shape

        prefill_cpos = torch.arange(prompt_len, dtype=torch.long) if fixed_shape else None
        dyn_prefill = model(
            input_ids=full_ids[:, :prompt_len],
            num_loops=num_loops,
            kv_cache=dyn_cache,
            use_cache=True,
        )
        stat_prefill = model(
            input_ids=full_ids[:, :prompt_len],
            cache_position=prefill_cpos,
            num_loops=num_loops,
            kv_cache=static_cache,
            use_cache=True,
        )
        assert static_cache.get_seq_length() == prompt_len
        assert static_cache.slot_keys() == dyn_cache.slot_keys()
        assert static_cache.num_populated_slots == dyn_cache.num_populated_slots
        assert (stat_prefill.logits - ref_logits[:, :prompt_len, :]).abs().max().item() < 1e-5
        if not fixed_shape:
            assert (stat_prefill.logits - dyn_prefill.logits).abs().max().item() == 0.0

        for pos in range(prompt_len, full_ids.shape[1]):
            cpos = torch.tensor([pos], dtype=torch.long) if fixed_shape else None
            dyn_step = model(
                input_ids=full_ids[:, pos : pos + 1],
                num_loops=num_loops,
                kv_cache=dyn_cache,
                use_cache=True,
            )
            stat_step = model(
                input_ids=full_ids[:, pos : pos + 1],
                cache_position=cpos,
                num_loops=num_loops,
                kv_cache=static_cache,
                use_cache=True,
            )
            assert static_cache.get_seq_length() == pos + 1
            step_diff = (stat_step.logits[:, 0, :] - ref_logits[:, pos, :]).abs().max().item()
            assert step_diff < 1e-5, f"k={num_loops} fixed={fixed_shape} pos={pos} diff={step_diff}"
            if not fixed_shape:
                # Eager static-buffer views must be bit-exact with DynamicCache
                assert (stat_step.logits - dyn_step.logits).abs().max().item() == 0.0

        # Verify get_slot() returns valid :cur_len tokens by default and full buffer with raw=True
        k_valid, v_valid = static_cache.get_slot(layer_idx=0, loop_step=0)
        k_dyn, v_dyn = dyn_cache.get_slot(layer_idx=0, loop_step=0)
        assert k_valid.shape == k_dyn.shape == (2, 4, full_ids.shape[1], 8)
        assert v_valid.shape == v_dyn.shape == (2, 4, full_ids.shape[1], 8)
        assert (k_valid - k_dyn).abs().max().item() < 1e-5
        k_raw, v_raw = static_cache.get_slot(layer_idx=0, loop_step=0, raw=True)
        assert k_raw.shape == (2, 4, max_cache_len, 8)
        assert v_raw.shape == (2, 4, max_cache_len, 8)

        # Verify reset_positions preserves static backing tensor address without stale KV leakage
        if fixed_shape:
            ptr_before = k_raw.data_ptr()
            static_cache.reset_positions()
            assert static_cache.get_seq_length() == 0
            assert static_cache.num_populated_slots == 0
            assert static_cache.slot_keys() == []
            alt_ids = torch.randint(1, 128, (2, 8), dtype=torch.long)
            alt_ref = model(input_ids=alt_ids, num_loops=num_loops, use_cache=False).logits
            model(
                input_ids=alt_ids[:, :5],
                cache_position=torch.arange(5, dtype=torch.long),
                num_loops=num_loops,
                kv_cache=static_cache,
                use_cache=True,
            )
            k_after_raw, _ = static_cache.get_slot(layer_idx=0, loop_step=0, raw=True)
            assert k_after_raw.data_ptr() == ptr_before
            for pos in range(5, alt_ids.shape[1]):
                out_reuse = model(
                    input_ids=alt_ids[:, pos : pos + 1],
                    cache_position=torch.tensor([pos], dtype=torch.long),
                    num_loops=num_loops,
                    kv_cache=static_cache,
                    use_cache=True,
                )
                reuse_diff = (out_reuse.logits[:, 0, :] - alt_ref[:, pos, :]).abs().max().item()
                assert reuse_diff < 1e-5, f"reuse diff={reuse_diff}"

        static_cache.reset()
        assert static_cache.get_seq_length() == 0
        assert static_cache.num_populated_slots == 0
        assert static_cache.slot_keys() == []


@pytest.mark.parametrize("fixed_shape", [False, True])
def test_static_per_loop_kv_cache_left_padded_eviction_and_validation(fixed_shape: bool) -> None:
    """Verify static-buffer left-padded decode, eviction, overflow checks, and validation."""
    model = _make_nonzero_looped_model(seed=606)
    num_loops = 3
    max_cache_len = 16

    prompt_ids = torch.tensor([[0, 0, 5, 12, 19, 27], [7, 14, 21, 28, 35, 42]], dtype=torch.long)
    prompt_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    prompt_pos = (prompt_mask.cumsum(dim=-1) - 1).clamp(min=0)
    next_tok = torch.tensor([[55], [66]], dtype=torch.long)
    next_mask = torch.cat([prompt_mask, torch.ones((2, 1), dtype=torch.long)], dim=-1)
    next_pos = prompt_pos[:, -1:] + 1
    tok2 = torch.tensor([[77]], dtype=torch.long)
    mask2 = torch.cat([next_mask[:1], torch.ones((1, 1), dtype=torch.long)], dim=-1)
    pos2 = next_pos[:1] + 1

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
        ref_seq0 = model(
            input_ids=torch.cat([full_ids[:1], tok2], dim=-1),
            attention_mask=mask2,
            position_ids=torch.cat([full_pos[:1], pos2], dim=-1),
            num_loops=num_loops,
            use_cache=False,
        ).logits

        cache = PerLoopKVCache(max_cache_len=max_cache_len, fixed_shape=fixed_shape)
        if fixed_shape:
            static_mask = torch.zeros((2, max_cache_len), dtype=torch.long)
            static_mask[:, :6] = prompt_mask
            model(
                input_ids=prompt_ids,
                attention_mask=static_mask,
                position_ids=prompt_pos,
                cache_position=torch.arange(6, dtype=torch.long),
                num_loops=num_loops,
                kv_cache=cache,
                use_cache=True,
            )
            static_mask[:, 6] = 1
            step1 = model(
                input_ids=next_tok,
                attention_mask=static_mask,
                position_ids=next_pos,
                cache_position=torch.tensor([6], dtype=torch.long),
                num_loops=num_loops,
                kv_cache=cache,
                use_cache=True,
            ).logits
            assert (step1[:, 0, :] - ref_full[:, -1, :]).abs().max().item() < 1e-5

            cache.batch_select_indices(torch.tensor([0], dtype=torch.long))
            static_mask0 = static_mask[:1].clone()
            static_mask0[:, 7] = 1
            step2 = model(
                input_ids=tok2,
                attention_mask=static_mask0,
                position_ids=pos2,
                cache_position=torch.tensor([7], dtype=torch.long),
                num_loops=num_loops,
                kv_cache=cache,
                use_cache=True,
            ).logits
            assert (step2[:, 0, :] - ref_seq0[:, -1, :]).abs().max().item() < 1e-5
        else:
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
            assert (step1[:, 0, :] - ref_full[:, -1, :]).abs().max().item() < 1e-5

            cache.batch_select_indices(torch.tensor([0], dtype=torch.long))
            step2 = model(
                input_ids=tok2,
                attention_mask=mask2,
                position_ids=pos2,
                num_loops=num_loops,
                kv_cache=cache,
                use_cache=True,
            ).logits
            assert (step2[:, 0, :] - ref_seq0[:, -1, :]).abs().max().item() < 1e-5
            k_slot, _ = cache.get_slot(layer_idx=0, loop_step=0)
            assert k_slot.shape == (1, 4, 8, 8)

    with pytest.raises(ValueError, match="max_cache_len"):
        PerLoopKVCache(max_cache_len=0)
    with pytest.raises(ValueError, match="fixed_shape=True"):
        PerLoopKVCache(fixed_shape=True)
    tiny_cache = PerLoopKVCache(max_cache_len=4, fixed_shape=fixed_shape)
    with pytest.raises(ValueError, match="overflow|out of bounds"):
        model(input_ids=prompt_ids, num_loops=1, kv_cache=tiny_cache, use_cache=True)


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
def test_fast_single_token_causal_mask_matches_transformers(attn_impl: str) -> None:
    """Verify fast 4D single-token decode mask matches `create_causal_mask` exactly in fp32."""
    from transformers.masking_utils import create_causal_mask

    from llm_looping.models.looped_olmo2 import _build_causal_mask

    torch.manual_seed(707)
    cfg = Olmo2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        pad_token_id=0,
    )
    base = AutoModelForCausalLM.from_config(cfg, attn_implementation=attn_impl)
    assert isinstance(base, Olmo2ForCausalLM)
    base.float().eval()
    model = LoopedOLMo2(base, partition=LoopPartition(2, 4, 2)).float().eval()

    prompt_ids = torch.tensor([[0, 0, 5, 12, 19, 27], [7, 14, 21, 28, 35, 42]], dtype=torch.long)
    prompt_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    prompt_pos = (prompt_mask.cumsum(dim=-1) - 1).clamp(min=0)
    next_tok = torch.tensor([[55], [66]], dtype=torch.long)
    next_mask = torch.cat([prompt_mask, torch.ones((2, 1), dtype=torch.long)], dim=-1)
    next_pos = prompt_pos[:, -1:] + 1

    with torch.no_grad():
        # Dynamic / eager static decode mask vs transformers create_causal_mask
        dyn_cache = PerLoopKVCache()
        model(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            position_ids=prompt_pos,
            num_loops=2,
            kv_cache=dyn_cache,
            use_cache=True,
        )
        embeds = model.base_model.model.embed_tokens(next_tok)
        fast_mask = _build_causal_mask(
            config=model.config,
            inputs_embeds=embeds,
            attention_mask=next_mask,
            cache=dyn_cache.cache_for_prelude_coda(),
            position_ids=next_pos,
        )
        ref_mask = create_causal_mask(
            config=model.config,
            inputs_embeds=embeds,
            attention_mask=next_mask,
            cache=dyn_cache.cache_for_prelude_coda(),
            position_ids=next_pos,
        )
        assert fast_mask is not None and ref_mask is not None
        assert fast_mask.shape == ref_mask.shape
        assert fast_mask.dtype == ref_mask.dtype
        assert torch.equal(fast_mask, ref_mask)

        # Fixed-shape decode mask parity vs full recomputation on both sdpa and eager
        static_cache = PerLoopKVCache(max_cache_len=16, fixed_shape=True)
        static_mask = torch.zeros((2, 16), dtype=torch.long)
        static_mask[:, :6] = prompt_mask
        model(
            input_ids=prompt_ids,
            attention_mask=static_mask,
            position_ids=prompt_pos,
            cache_position=torch.arange(6, dtype=torch.long),
            num_loops=2,
            kv_cache=static_cache,
            use_cache=True,
        )
        static_mask[:, 6] = 1
        out_static = model(
            input_ids=next_tok,
            attention_mask=static_mask,
            position_ids=next_pos,
            cache_position=torch.tensor([6], dtype=torch.long),
            num_loops=2,
            kv_cache=static_cache,
            use_cache=True,
        ).logits
        out_ref = model(
            input_ids=torch.cat([prompt_ids, next_tok], dim=-1),
            attention_mask=next_mask,
            position_ids=torch.cat([prompt_pos, next_pos], dim=-1),
            num_loops=2,
            use_cache=False,
        ).logits[:, -1:, :]
        assert (out_static - out_ref).abs().max().item() < 1e-5


@pytest.mark.parametrize("num_loops", [1, 3])
def test_fixed_shape_decode_fullgraph_torch_compile_no_recompiles(num_loops: int) -> None:
    """Verify fixed-shape decode traces cleanly with fullgraph=True and 1 compile across steps."""
    model = _make_nonzero_looped_model(seed=808 + num_loops)
    max_cache_len = 16
    compile_calls = 0

    def _counting_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
        del example_inputs
        nonlocal compile_calls
        compile_calls += 1
        return gm.forward

    def _step(
        cur_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        pos_ids: torch.Tensor,
        cache_pos: torch.Tensor,
        kv_cache: PerLoopKVCache,
    ) -> torch.Tensor:
        out = model(
            input_ids=cur_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            cache_position=cache_pos,
            num_loops=num_loops,
            kv_cache=kv_cache,
            use_cache=True,
            logits_to_keep=1,
        )
        return out.logits[:, -1, :].argmax(dim=-1)

    compiled_step = torch.compile(_step, backend=_counting_backend, fullgraph=True)
    prompt = torch.tensor([[0, 0, 5, 10, 15], [6, 12, 18, 24, 30]], dtype=torch.long)
    mask = torch.zeros((2, max_cache_len), dtype=torch.long)
    mask[0, 2:5] = 1
    mask[1, 0:5] = 1
    pos = (mask[:, :5].cumsum(-1) - 1).clamp(min=0)
    cache = PerLoopKVCache(max_cache_len=max_cache_len, fixed_shape=True)

    with torch.inference_mode():
        prefill = model(
            input_ids=prompt,
            attention_mask=mask,
            position_ids=pos,
            cache_position=torch.arange(5, dtype=torch.long),
            num_loops=num_loops,
            kv_cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        nxt = prefill.logits[:, -1, :].argmax(dim=-1)
        last_pos = pos[:, -1:].clone()
        cur_ids = nxt.unsqueeze(-1).clone()
        cpos = torch.tensor([4], dtype=torch.long)
        for step_idx in range(5):
            cpos.add_(1)
            last_pos.add_(1)
            mask[:, 5 + step_idx] = 1
            nxt = compiled_step(cur_ids, mask, last_pos, cpos, cache).clone()
            cur_ids.copy_(nxt.unsqueeze(-1))

    assert compile_calls == 1
    assert cache.get_seq_length() == 10
