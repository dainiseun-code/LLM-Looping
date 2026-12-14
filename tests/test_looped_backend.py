"""Fast CPU fp32 unit tests for LoopedPyTorchBackend, stop/eviction parity, and vLLM parity."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
from transformers import AutoModelForCausalLM, Olmo2Config, Olmo2ForCausalLM
from typer.testing import CliRunner

from llm_looping.cli import app
from llm_looping.config import (
    CANDIDATE_ITEMS_SCHEMA,
    EVAL_PREDICTIONS_SCHEMA,
    LOOP_PROBES_SCHEMA,
    M1_TEACHER_ID,
    REF_7B_ID,
    REF_13B_ID,
)
from llm_looping.eval.looped_backend import (
    LoopedPyTorchBackend,
    check_stop_condition,
    default_batch_size_for_k,
    kv_batch_bytes,
    verify_vllm_parity,
)
from llm_looping.eval.runner import (
    filter_locked_stage5_candidates,
    merge_stage5_eval_shards,
    run_stage1_baseline_eval,
    run_stage5_looped_eval,
    stage5_provenance_path,
)
from llm_looping.eval.vllm_backend import GenerationOutput
from llm_looping.models.looped_olmo2 import LoopedOLMo2, LoopPartition
from llm_looping.models.probes import (
    merge_loop_probe_shards,
    run_checkpoint_probes,
    select_stratified_probe_items,
)


class _FakeTokenTokenizer:
    """Deterministic whitespace/token-ID tokenizer for fast CPU fp32 decoding tests."""

    def __init__(
        self,
        *,
        vocab_size: int = 128,
        pad_token_id: int = 0,
        eos_token_id: int = 1,
        token_overrides: dict[int, str] | None = None,
    ) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self._id_to_piece: dict[int, str] = {tok_id: f" t{tok_id}" for tok_id in range(vocab_size)}
        self._id_to_piece[pad_token_id] = ""
        self._id_to_piece[eos_token_id] = ""
        if token_overrides:
            self._id_to_piece.update(token_overrides)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if not text:
            return []
        ids: list[int] = []
        for idx, token in enumerate(text.split()):
            if token.isdigit():
                val = int(token)
                ids.append(max(2, min(self.vocab_size - 1, val)))
            else:
                hashed = sum((i + 1) * ord(ch) for i, ch in enumerate(token)) + idx * 7
                ids.append(2 + (hashed % (self.vocab_size - 2)))
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        pieces: list[str] = []
        for tok in token_ids:
            tid = int(tok)
            if skip_special_tokens and tid in (self.pad_token_id, self.eos_token_id):
                continue
            pieces.append(self._id_to_piece.get(tid, f" t{tid}"))
        return "".join(pieces)


def _make_tiny_olmo2(
    *,
    seed: int = 42,
    nonzero_stabilizers: bool = False,
    vocab_size: int = 128,
) -> tuple[Olmo2ForCausalLM, LoopedOLMo2]:
    torch.manual_seed(seed)
    cfg = Olmo2Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
    )
    base = AutoModelForCausalLM.from_config(cfg)
    assert isinstance(base, Olmo2ForCausalLM)
    base.float()
    base.eval()
    looped = LoopedOLMo2(base, partition=LoopPartition(2, 4, 2)).float()
    if nonzero_stabilizers:
        with torch.no_grad():
            looped.loop_gate_a.copy_(torch.randn_like(looped.loop_gate_a) * 0.45)
            looped.prelude_anchor_beta.copy_(torch.randn_like(looped.prelude_anchor_beta) * 0.2)
            looped.refinement_step_emb.copy_(torch.randn_like(looped.refinement_step_emb) * 0.2)
    looped.eval()
    return base, looped


def test_projection_and_probe_positions() -> None:
    from llm_looping.models.kv_cache import PerLoopKVCache
    from llm_looping.models.probes import ProbePrompt, run_loop_probes

    base, model = _make_tiny_olmo2(nonzero_stabilizers=True)
    ids = torch.tensor([[3, 4, 5], [2, 3, 4]])
    for k in (1, 3):
        full = model(ids, num_loops=k, return_loop_hiddens=True)
        for cached in (True, False):
            sliced = model(
                ids,
                num_loops=k,
                use_cache=cached,
                kv_cache=PerLoopKVCache() if cached else None,
                logits_to_keep=1,
            )
            torch.testing.assert_close(sliced.logits, full.logits[:, -1:], atol=1e-6, rtol=0)
        assert full.loop_hiddens is not None
        all_steps = model.compute_early_exit_logits(full.loop_hiddens)
        subset = model.compute_early_exit_logits(
            full.loop_hiddens, token_indices=torch.tensor([2, 1])
        )
        for expected, actual in zip(all_steps, subset, strict=True):
            torch.testing.assert_close(actual, expected[[0, 1], [2, 1]], atol=1e-6, rtol=0)
    with pytest.raises(ValueError):
        model(ids, labels=ids, logits_to_keep=1)
    with pytest.raises(ValueError):
        model(ids, logits_to_keep=-1)
    shapes: list[torch.Size] = []
    hook = base.lm_head.register_forward_pre_hook(lambda _, args: shapes.append(args[0].shape))
    prompts = [ProbePrompt("long", "bbh", [2, 3, 4]), ProbePrompt("short", "bbh", [3])]
    df = run_loop_probes(
        model=model, prompts=prompts, model_id="m5", seed=42, max_k=3, batch_size=2, pad_token_id=0
    )
    assert df["item_id"].to_list() == ["long"] * 3 + ["short"] * 3
    assert shapes == [(2, 32)] * 3
    shapes.clear()
    LoopedPyTorchBackend(model=model, tokenizer=_FakeTokenTokenizer()).generate(
        ["2 3", "3"], max_new_tokens=2
    )
    assert shapes and all(shape[1] == 1 for shape in shapes)
    hook.remove()


def test_kv_limits_and_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    assert kv_batch_bytes([100, 3900], 4096, 1024, 2) == 2 * (3900 + 1024) * 2
    for k, cap in enumerate((25, 16, 12, 10), 1):
        per = 2 * 16 * 128 * 2 * (8 + 8 * k)
        assert kv_batch_bytes([2531] * cap, 4096, 1024, per) <= 11 * 2**30
        assert kv_batch_bytes([2531] * (cap + 1), 4096, 1024, per) > 11 * 2**30
    _, model = _make_tiny_olmo2()
    backend = LoopedPyTorchBackend(model=model, tokenizer=_FakeTokenTokenizer())
    prompts = ["3 5", "4", "6", "2 4 5"]
    expected = backend.generate(prompts, max_new_tokens=2)
    original = backend._generate_batch
    attempts: list[int] = []

    def fail(*args: Any, **kwargs: Any) -> list[GenerationOutput]:
        attempts.append(len(args[2]))
        if attempts[-1] > 1:
            raise torch.cuda.OutOfMemoryError()
        return original(*args, **kwargs)

    monkeypatch.setattr(backend, "_generate_batch", fail)
    assert backend.generate(prompts, max_new_tokens=2) == expected
    assert attempts == [4, 2, 1, 1, 1, 1]
    backend.set_loop_k(2)
    assert backend._pack(model, [1, 2], 2) == 2

    def fatal(*args: Any, **kwargs: Any) -> list[GenerationOutput]:
        raise torch.cuda.OutOfMemoryError()

    monkeypatch.setattr(backend, "_generate_batch", fatal)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="singleton"):
        backend.generate(["4"])


def test_mixed_precision_cache_budget() -> None:
    _, model = _make_tiny_olmo2()
    model.base_model.bfloat16()
    assert model.loop_gate_a.dtype == torch.float32
    # 2 prompts x 4 physical tokens x K/V x 32 hidden x 2 bytes x 8 layers.
    backend = LoopedPyTorchBackend(
        model=model, tokenizer=_FakeTokenTokenizer(), max_kv_cache_gb=8192 / 2**30
    )
    assert backend._pack(model, [2, 2, 2], 2) == 2


def test_hf_diagnostic_and_matched_coverage(tmp_path: Path) -> None:
    from llm_looping.eval.parity import compare_hf_batch, manifest, validate_coverage

    _, model = _make_tiny_olmo2()
    prompts = ["3 4 5", "4 5"]
    reports = compare_hf_batch(model, _FakeTokenTokenizer(), prompts, {p: [] for p in prompts}, 3)
    for report in reports:
        assert report["hf_text_match"] and report["hf_divergence"] is None
        assert report["first_logit_max_abs"] < 1e-6
        assert report["cache_max_abs"] < 1e-5 and report["padding_max_abs"] < 1e-5
    items = pl.read_parquet(_write_mixed_candidates(tmp_path / "sample.parquet"))
    both = manifest(items).with_columns(pl.lit(42).alias("seed"), pl.lit(1).alias("loop_k"))
    validate_coverage(items, both)
    for broken in (
        both.slice(1),
        pl.concat([both.slice(1), both.tail(1)]),
        both.with_columns(pl.lit("other").alias("benchmark")),
    ):
        with pytest.raises(ValueError, match="unique matched"):
            validate_coverage(items, broken)


def test_default_batch_size_and_stop_conditions() -> None:
    """Verify k-capped batch sizes and stop-string / Final-Answer-newline cutoff rules."""
    assert default_batch_size_for_k(1) == 32
    assert default_batch_size_for_k(2) == 32
    assert default_batch_size_for_k(3) == 24
    assert default_batch_size_for_k(4) == 16
    assert default_batch_size_for_k(6) <= 16
    with pytest.raises(ValueError, match="loop_k"):
        default_batch_size_for_k(0)

    # Standard stop sequence cuts strictly before the stop string
    trig, clipped = check_stop_condition(
        "Step 1.\nFinal Answer: proved\n\nQuestion: next",
        stop_sequences=("\n\nQuestion:", "\n\n---"),
        stop_on_final_answer_newline=False,
    )
    assert trig is True
    assert clipped == "Step 1.\nFinal Answer: proved"

    # Final Answer newline trigger preserves the answer line and drops trailing newline/text
    trig_fa, clipped_fa = check_stop_condition(
        "Step 1.\nFinal Answer: proved\nTrailing ramble",
        stop_sequences=("\n\nQuestion:", "\n\n---"),
        stop_on_final_answer_newline=True,
    )
    assert trig_fa is True
    assert clipped_fa == "Step 1.\nFinal Answer: proved"

    # Empty `Final Answer:\n` must NOT trigger before the answer on the next line arrives
    trig_empty, text_empty = check_stop_condition(
        "Step 1.\nFinal Answer:\n",
        stop_sequences=("\n\nQuestion:", "\n\n---"),
        stop_on_final_answer_newline=True,
    )
    assert trig_empty is False
    assert text_empty == "Step 1.\nFinal Answer:\n"

    # Earliest stop wins when stop string appears before Final Answer
    trig_early, clipped_early = check_stop_condition(
        "Partial\n\n---\nFinal Answer: B\n",
        stop_sequences=("\n\nQuestion:", "\n\n---"),
        stop_on_final_answer_newline=True,
    )
    assert trig_early is True
    assert clipped_early == "Partial"


def test_looped_backend_matches_hf_model_generate_at_k1_fp32() -> None:
    """CONSTRAINTS invariant: k=1 greedy decoding matches HuggingFace model.generate exactly."""
    base, looped = _make_tiny_olmo2(seed=7, nonzero_stabilizers=False)
    tok = _FakeTokenTokenizer()
    prompts = [
        "10 20 30",
        "5 15 25 35 45 55",
        "7 14 21 28",
        "9 18 27 36 45",
    ]
    max_new = 10

    # Reference outputs from unmodified Olmo2ForCausalLM.generate (single-prompt greedy)
    ref_texts: list[str] = []
    ref_gen_lens: list[int] = []
    with torch.no_grad():
        for prompt in prompts:
            ids = tok.encode(prompt, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long)
            mask = torch.ones_like(inp)
            gen_ids = base.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=0,
                eos_token_id=1,
            )
            new_tokens = [int(t) for t in gen_ids[0, len(ids) :].tolist()]
            # Match EOS exclusion (stop before EOS token if generated)
            if 1 in new_tokens:
                new_tokens = new_tokens[: new_tokens.index(1)]
            ref_texts.append(tok.decode(new_tokens, skip_special_tokens=True))
            ref_gen_lens.append(len(new_tokens))

    for batch_size in (1, 2, 4):
        backend = LoopedPyTorchBackend(
            loop_k=1,
            batch_size=batch_size,
            stop_on_final_answer_newline=False,
            model=looped,
            tokenizer=tok,
        )
        outs = backend.generate(prompts, max_new_tokens=max_new, use_stop_sequences=False)
        assert len(outs) == len(prompts)
        for idx, out in enumerate(outs):
            assert out.text == ref_texts[idx], f"batch={batch_size} prompt={idx} text mismatch"
            assert out.gen_tokens == ref_gen_lens[idx]
            assert out.prompt_tokens == len(tok.encode(prompts[idx]))


@pytest.mark.parametrize("loop_k", [1, 3])
def test_looped_backend_stop_and_dynamic_eviction_parity_across_batch_sizes(loop_k: int) -> None:
    """CONSTRAINTS invariant: stop-string + EOS dynamic eviction is invariant to batch size."""
    _, looped = _make_tiny_olmo2(seed=202 + loop_k, nonzero_stabilizers=True)
    prompts = [
        "3 9 15",
        "4 8 12 16 20 24 28",
        "6 12 18 24",
        "11 22 33 44 55",
        "13 26 39 52 65 78",
    ]
    max_new = 9

    # Roll out raw token trajectories with no stops to identify actual predicted tokens per prompt,
    # then assign EOS / `\n\n---` / `Final Answer: proved\n` to distinct prompt trajectories so
    # different prompts finish at distinct steps and exercise dynamic KV-cache eviction.
    probe_tok = _FakeTokenTokenizer(eos_token_id=1)
    probe_backend = LoopedPyTorchBackend(
        loop_k=loop_k,
        batch_size=1,
        stop_on_final_answer_newline=False,
        model=looped,
        tokenizer=probe_tok,
    )
    raw_outs = probe_backend.generate(prompts, max_new_tokens=max_new, use_stop_sequences=False)
    trajectories = [[int(part[1:]) for part in out.text.split()] for out in raw_outs]

    # Pick distinct tokens from distinct prompts' trajectories so EOS, stop-string, and
    # `Final Answer: ...\n` all fire cleanly at different steps across the batch.
    fa_tok = trajectories[2][2]
    stop_tok = next(
        (t for t in trajectories[1][1:6] if t != fa_tok and t not in trajectories[2][:2]),
        99,
    )
    eos_tok = next(
        (
            t
            for t in trajectories[0][1:6]
            if t not in (fa_tok, stop_tok) and t not in trajectories[2][:2]
        ),
        1,
    )

    stop_tok_obj = _FakeTokenTokenizer(
        eos_token_id=eos_tok,
        token_overrides={
            stop_tok: "\n\n---\nignored",
            fa_tok: "\nFinal Answer: proved\nextra",
        },
    )

    ref_backend = LoopedPyTorchBackend(
        loop_k=loop_k,
        batch_size=1,
        stop_on_final_answer_newline=True,
        model=looped,
        tokenizer=stop_tok_obj,
    )
    ref_outs = ref_backend.generate(prompts, max_new_tokens=max_new, use_stop_sequences=True)
    # Confirm multiple distinct stopping lengths were actually triggered (exercising eviction)
    assert len({out.gen_tokens for out in ref_outs}) >= 2
    assert any(out.gen_tokens < max_new for out in ref_outs)
    assert any("Final Answer: proved" in out.text for out in ref_outs)
    assert all("\n\n---" not in out.text for out in ref_outs)
    assert all("extra" not in out.text for out in ref_outs)

    for batch_size in (2, 3, 5):
        batched_backend = LoopedPyTorchBackend(
            loop_k=loop_k,
            batch_size=batch_size,
            stop_on_final_answer_newline=True,
            model=looped,
            tokenizer=stop_tok_obj,
        )
        batched_outs = batched_backend.generate(
            prompts, max_new_tokens=max_new, use_stop_sequences=True
        )
        assert batched_outs == ref_outs, f"Parity mismatch at loop_k={loop_k}, batch={batch_size}"


def test_looped_backend_runner_integration_canonical_schema(tmp_path: Path) -> None:
    """Verify LoopedPyTorchBackend integrates with runner and produces EVAL_PREDICTIONS_SCHEMA."""
    _, looped = _make_tiny_olmo2(seed=33, nonzero_stabilizers=True)
    # Force all non-special tokens to emit a clean Final Answer so extraction succeeds
    overrides = {tid: "\nFinal Answer: proved\n" for tid in range(2, 128)}
    tok = _FakeTokenTokenizer(token_overrides=overrides)
    backend = LoopedPyTorchBackend(
        loop_k=3,
        batch_size=2,
        model=looped,
        tokenizer=tok,
    )

    cand_rows = [
        {
            "item_id": "bgqa_1",
            "tier": "in_domain",
            "benchmark": "boardgameqa",
            "subtask": "BoardgameQA-Main-depth1",
            "answer_type": "bgqa_tri",
            "valid_choices": "",
            "question_body": "Fact 1. Rule 1.",
            "y_true": "proved",
            "prompt_0shot_plain": "10 20 30",
            "prompt_0shot_chat": "10 20 30",
            "prompt_fewshot_plain": "10 20 30 40 50",
            "fewshot_mode": "3shot",
            "tokens_0shot_plain": 3,
            "tokens_0shot_chat": 3,
            "tokens_fewshot_plain": 5,
            "rule_depth": 1,
            "bgqa_subset": "BoardgameQA-Main-depth1",
            "table_id": None,
            "table_rows": None,
            "mmlu_subject": None,
        },
        {
            "item_id": "bgqa_2",
            "tier": "in_domain",
            "benchmark": "boardgameqa",
            "subtask": "BoardgameQA-Main-depth1",
            "answer_type": "bgqa_tri",
            "valid_choices": "",
            "question_body": "Fact 2. Rule 2.",
            "y_true": "disproved",
            "prompt_0shot_plain": "12 24 36 48",
            "prompt_0shot_chat": "12 24 36 48",
            "prompt_fewshot_plain": "12 24 36 48 60",
            "fewshot_mode": "3shot",
            "tokens_0shot_plain": 4,
            "tokens_0shot_chat": 4,
            "tokens_fewshot_plain": 5,
            "rule_depth": 1,
            "bgqa_subset": "BoardgameQA-Main-depth1",
            "table_id": None,
            "table_rows": None,
            "mmlu_subject": None,
        },
    ]
    cand_path = tmp_path / "candidates.parquet"
    pl.DataFrame(cand_rows, schema=CANDIDATE_ITEMS_SCHEMA).write_parquet(cand_path)
    out_path = tmp_path / "m5_s42_k3.parquet"

    df = run_stage1_baseline_eval(
        candidates_parquet=cand_path,
        output_parquet=out_path,
        model_id="m5",
        prompt_mode="0shot",
        seed=42,
        loop_k=3,
        max_new_tokens=6,
        backend=backend,
    )
    assert out_path.exists()
    reloaded = pl.read_parquet(out_path)
    assert reloaded.schema == EVAL_PREDICTIONS_SCHEMA
    assert df.equals(reloaded)
    assert reloaded.height == 2
    assert set(reloaded["loop_k"].to_list()) == {3}
    assert set(reloaded["pred_extracted"].to_list()) == {"proved"}
    by_id = {r["item_id"]: r for r in reloaded.iter_rows(named=True)}
    assert by_id["bgqa_1"]["is_correct"] == 1
    assert by_id["bgqa_2"]["is_correct"] == 0


def test_looped_backend_validation_and_set_loop_k() -> None:
    """Verify strict greedy-only validation, context checks, and dynamic set_loop_k sizing."""
    _, looped = _make_tiny_olmo2(seed=11)
    tok = _FakeTokenTokenizer()
    backend = LoopedPyTorchBackend(loop_k=1, max_context_tokens=16, model=looped, tokenizer=tok)
    assert backend.batch_size == 32

    backend.set_loop_k(4)
    assert backend.loop_k == 4
    assert backend.batch_size == 16

    with pytest.raises(ValueError, match="temperature=0.0"):
        backend.generate(["10 20"], temperature=0.7)
    with pytest.raises(ValueError, match="0 tokens"):
        backend.generate([""])
    with pytest.raises(ValueError, match="max_context_tokens"):
        backend.generate([" ".join(str(i + 5) for i in range(20))], max_new_tokens=4)


def _make_parity_frame(
    *,
    model_id: str,
    prompt_mode: str,
    preds: Sequence[str],
    truths: Sequence[str],
) -> pl.DataFrame:
    rows = [
        {
            "item_id": f"item_{i}",
            "tier": "near_ood",
            "benchmark": "bbh" if i % 2 == 0 else "arc_challenge",
            "subtask": "navigate" if i % 2 == 0 else "arc_challenge",
            "model_id": model_id,
            "seed": 42,
            "prompt_mode": prompt_mode,
            "loop_k": 1,
            "y_true": y_t,
            "pred_raw": f"Final Answer: {p}",
            "pred_extracted": p,
            "is_correct": int(p == y_t),
            "prompt_tokens": 10,
            "gen_tokens": 5,
            "rule_depth": None,
            "bgqa_subset": None,
            "table_rows": None,
            "mmlu_subject": None,
        }
        for i, (p, y_t) in enumerate(zip(preds, truths, strict=True))
    ]
    return pl.DataFrame(rows, schema=EVAL_PREDICTIONS_SCHEMA)


def test_verify_vllm_parity_gates() -> None:
    """Verify <= 1.0 pp acc diff and >= 97% exact-answer agreement per mode and overall."""
    n = 100
    truths = ["A" if i % 2 == 0 else "B" for i in range(n)]
    vllm_preds = list(truths)
    # 98% agreement, 1.0 pp accuracy diff -> PASS
    pt_preds_pass = list(truths)
    pt_preds_pass[0] = "C"  # wrong (acc -1 pp)
    pt_preds_pass[1] = "B"  # same as truth? truth[1] is "B", change to "C" would be -2 pp
    # Instead flip 1 wrong -> wrong with different label? Make index 1 wrong in both vllm & pt
    vllm_preds[1] = "C"
    pt_preds_pass[1] = "D"  # disagrees on extracted answer, both wrong -> 98% agree, -1.0 pp diff

    pt_df = pl.concat(
        [
            _make_parity_frame(
                model_id="m2", prompt_mode="3shot", preds=pt_preds_pass, truths=truths
            ),
            _make_parity_frame(model_id="m2", prompt_mode="0shot", preds=vllm_preds, truths=truths),
        ]
    )
    vllm_df = pl.concat(
        [
            _make_parity_frame(
                model_id="allenai/OLMo-2-0425-1B",
                prompt_mode="3shot",
                preds=vllm_preds,
                truths=truths,
            ),
            _make_parity_frame(
                model_id="allenai/OLMo-2-0425-1B",
                prompt_mode="0shot",
                preds=vllm_preds,
                truths=truths,
            ),
        ]
    )

    rep_pass = verify_vllm_parity(pt_df, vllm_df, pytorch_model_id="m2")
    assert rep_pass.passed is True
    assert rep_pass.n_items == 200
    assert rep_pass.per_prompt_mode["3shot"]["exact_answer_agreement"] == pytest.approx(0.98)
    assert rep_pass.per_prompt_mode["3shot"]["abs_acc_diff_pp"] == pytest.approx(1.0)

    # 3shot drops to 96% agreement while 0shot is 100% -> overall 98%, MUST FAIL because 3shot < 97%
    pt_preds_fail = list(pt_preds_pass)
    pt_preds_fail[2] = "C"
    pt_preds_fail[3] = "D"
    pt_fail_df = pl.concat(
        [
            _make_parity_frame(
                model_id="m2", prompt_mode="3shot", preds=pt_preds_fail, truths=truths
            ),
            _make_parity_frame(model_id="m2", prompt_mode="0shot", preds=vllm_preds, truths=truths),
        ]
    )
    rep_fail = verify_vllm_parity(pt_fail_df, vllm_df, pytorch_model_id="m2")
    assert rep_fail.passed is False
    assert rep_fail.per_prompt_mode["3shot"]["passed"] is False
    assert rep_fail.per_prompt_mode["0shot"]["passed"] is True


def _write_mixed_candidates(path: Path) -> Path:
    rows = [
        {
            "item_id": "bgqa_d1_1",
            "tier": "in_domain",
            "benchmark": "boardgameqa",
            "subtask": "BoardgameQA-Main-depth1",
            "answer_type": "bgqa_tri",
            "valid_choices": "",
            "question_body": "BGQA depth1",
            "y_true": "proved",
            "prompt_0shot_plain": "10 20 30",
            "prompt_0shot_chat": "10 20 30",
            "prompt_fewshot_plain": "10 20 30 40",
            "fewshot_mode": "3shot",
            "tokens_0shot_plain": 3,
            "tokens_0shot_chat": 3,
            "tokens_fewshot_plain": 4,
            "rule_depth": 1,
            "bgqa_subset": "BoardgameQA-Main-depth1",
            "table_id": None,
            "table_rows": None,
            "mmlu_subject": None,
        },
        {
            "item_id": "bgqa_d3_1",
            "tier": "in_domain",
            "benchmark": "boardgameqa",
            "subtask": "BoardgameQA-Main-depth3",
            "answer_type": "bgqa_tri",
            "valid_choices": "",
            "question_body": "BGQA depth3",
            "y_true": "disproved",
            "prompt_0shot_plain": "11 21 31",
            "prompt_0shot_chat": "11 21 31",
            "prompt_fewshot_plain": "11 21 31 41",
            "fewshot_mode": "3shot",
            "tokens_0shot_plain": 3,
            "tokens_0shot_chat": 3,
            "tokens_fewshot_plain": 4,
            "rule_depth": 3,
            "bgqa_subset": "BoardgameQA-Main-depth3",
            "table_id": None,
            "table_rows": None,
            "mmlu_subject": None,
        },
        {
            "item_id": "bbh_locked_1",
            "tier": "near_ood",
            "benchmark": "bbh",
            "subtask": "navigate",
            "answer_type": "bool_yn",
            "valid_choices": "",
            "question_body": "BBH locked",
            "y_true": "Yes",
            "prompt_0shot_plain": "12 22 32",
            "prompt_0shot_chat": "12 22 32",
            "prompt_fewshot_plain": "12 22 32 42",
            "fewshot_mode": "3shot",
            "tokens_0shot_plain": 3,
            "tokens_0shot_chat": 3,
            "tokens_fewshot_plain": 4,
            "rule_depth": None,
            "bgqa_subset": None,
            "table_id": None,
            "table_rows": None,
            "mmlu_subject": None,
        },
        {
            "item_id": "bbh_dropped_1",
            "tier": "near_ood",
            "benchmark": "bbh",
            "subtask": "dyck_languages",
            "answer_type": "dyck",
            "valid_choices": "",
            "question_body": "BBH dropped candidate",
            "y_true": ") ]",
            "prompt_0shot_plain": "13 23 33",
            "prompt_0shot_chat": "13 23 33",
            "prompt_fewshot_plain": "13 23 33 43",
            "fewshot_mode": "3shot",
            "tokens_0shot_plain": 3,
            "tokens_0shot_chat": 3,
            "tokens_fewshot_plain": 4,
            "rule_depth": None,
            "bgqa_subset": None,
            "table_id": None,
            "table_rows": None,
            "mmlu_subject": None,
        },
        {
            "item_id": "arc_1",
            "tier": "near_ood",
            "benchmark": "arc_challenge",
            "subtask": "arc_challenge",
            "answer_type": "mcq_letter",
            "valid_choices": "A,B,C,D",
            "question_body": "ARC q1",
            "y_true": "A",
            "prompt_0shot_plain": "14 24 34",
            "prompt_0shot_chat": "14 24 34",
            "prompt_fewshot_plain": "14 24 34 44",
            "fewshot_mode": "3shot",
            "tokens_0shot_plain": 3,
            "tokens_0shot_chat": 3,
            "tokens_fewshot_plain": 4,
            "rule_depth": None,
            "bgqa_subset": None,
            "table_id": None,
            "table_rows": None,
            "mmlu_subject": None,
        },
    ]
    pl.DataFrame(rows, schema=CANDIDATE_ITEMS_SCHEMA).write_parquet(path)
    return path


def test_stage5_locked_filter_merge_probes_and_cli(tmp_path: Path) -> None:
    """Verify locked BBH filtering, Stage 5 merge with Stage 1 refs, checkpoint probes, and CLI."""
    cand_path = _write_mixed_candidates(tmp_path / "candidates.parquet")
    filtered = filter_locked_stage5_candidates(pl.read_parquet(cand_path))
    assert "bbh_dropped_1" not in set(filtered["item_id"].to_list())
    assert set(filtered["item_id"].to_list()) == {"bgqa_d1_1", "bgqa_d3_1", "bbh_locked_1", "arc_1"}

    _, looped = _make_tiny_olmo2(seed=77, nonzero_stabilizers=True)
    tok = _FakeTokenTokenizer(
        token_overrides={tid: "\nFinal Answer: proved\n" for tid in range(2, 128)}
    )
    backend = LoopedPyTorchBackend(loop_k=1, batch_size=2, model=looped, tokenizer=tok)

    shards_dir = tmp_path / "stage5_shards"
    m2_shard = shards_dir / "m2__0shot__seed42__k1.parquet"
    df_m2 = run_stage5_looped_eval(
        candidates_parquet=cand_path,
        output_parquet=m2_shard,
        checkpoint_path="unused",
        model_id="m2",
        prompt_mode="0shot",
        seed=42,
        loop_k=1,
        max_new_tokens=4,
        locked_only=True,
        backend=backend,
    )
    assert df_m2.height == 4
    assert "bbh_dropped_1" not in set(df_m2["item_id"].to_list())

    # Build a Stage 1 reference parquet containing M1 (0shot+3shot BGQA), 13B, 7B, and vLLM 1B
    stage1_rows: list[dict[str, object]] = []
    for mid, modes in (
        (M1_TEACHER_ID, ("0shot", "3shot")),
        (REF_13B_ID, ("0shot",)),
        (REF_7B_ID, ("0shot",)),
        ("allenai/OLMo-2-0425-1B", ("0shot",)),
    ):
        for mode in modes:
            for item_id, bench, sub, y_t in (
                ("bgqa_d1_1", "boardgameqa", "BoardgameQA-Main-depth1", "proved"),
                ("bgqa_d3_1", "boardgameqa", "BoardgameQA-Main-depth3", "disproved"),
                ("bbh_locked_1", "bbh", "navigate", "Yes"),
                ("bbh_dropped_1", "bbh", "dyck_languages", ") ]"),
                ("arc_1", "arc_challenge", "arc_challenge", "A"),
            ):
                if mid == M1_TEACHER_ID and mode == "3shot" and bench != "boardgameqa":
                    continue
                pred_ext = "proved" if mid == "allenai/OLMo-2-0425-1B" else y_t
                stage1_rows.append(
                    {
                        "item_id": item_id,
                        "tier": "in_domain" if bench == "boardgameqa" else "near_ood",
                        "benchmark": bench,
                        "subtask": sub,
                        "model_id": mid,
                        "seed": 42,
                        "prompt_mode": mode,
                        "loop_k": 1,
                        "y_true": y_t,
                        "pred_raw": f"Final Answer: {pred_ext}",
                        "pred_extracted": pred_ext
                        if bench == "boardgameqa" or mid != "allenai/OLMo-2-0425-1B"
                        else "",
                        "is_correct": int(
                            (
                                pred_ext
                                if bench == "boardgameqa" or mid != "allenai/OLMo-2-0425-1B"
                                else ""
                            )
                            == y_t
                        ),
                        "prompt_tokens": 3,
                        "gen_tokens": 4,
                        "rule_depth": 1
                        if item_id == "bgqa_d1_1"
                        else (3 if item_id == "bgqa_d3_1" else None),
                        "bgqa_subset": sub if bench == "boardgameqa" else None,
                        "table_rows": None,
                        "mmlu_subject": None,
                    }
                )
    stage1_path = tmp_path / "stage1_baseline_predictions.parquet"
    pl.DataFrame(stage1_rows, schema=EVAL_PREDICTIONS_SCHEMA).write_parquet(stage1_path)

    # Merge Stage 5 shards + Stage 1 references -> M1 must use 3shot BGQA & 0shot others; no vLLM 1B
    merged_path = tmp_path / "eval_predictions.parquet"
    merged = merge_stage5_eval_shards(
        shards_dir,
        merged_path,
        stage1_predictions_parquet=stage1_path,
        locked_only=True,
    )
    assert "allenai/OLMo-2-0425-1B" not in set(merged["model_id"].to_list())
    assert "bbh_dropped_1" not in set(merged["item_id"].to_list())
    m1_rows = merged.filter(pl.col("model_id") == M1_TEACHER_ID)
    assert m1_rows.height == 4
    assert set(m1_rows.filter(pl.col("benchmark") == "boardgameqa")["prompt_mode"].to_list()) == {
        "3shot"
    }
    assert set(m1_rows.filter(pl.col("benchmark") != "boardgameqa")["prompt_mode"].to_list()) == {
        "0shot"
    }

    # Stratified probe selection + checkpoint probe run + probe shard merge
    probe_sel = select_stratified_probe_items(cand_path, items_per_benchmark=2, seed=42)
    assert "bbh_dropped_1" not in set(probe_sel["item_id"].to_list())
    assert probe_sel.height == 4

    probe_dir = tmp_path / "probe_shards"
    p_m2 = probe_dir / "m2.parquet"
    p_m5 = probe_dir / "m5.parquet"
    df_p2 = run_checkpoint_probes(
        candidates_parquet=cand_path,
        output_parquet=p_m2,
        model_id="m2",
        seed=42,
        max_k=3,
        items_per_benchmark=2,
        batch_size=2,
        model=looped,
        tokenizer=tok,
    )
    df_p5 = run_checkpoint_probes(
        candidates_parquet=cand_path,
        output_parquet=p_m5,
        model_id="m5",
        seed=42,
        max_k=3,
        items_per_benchmark=2,
        batch_size=2,
        model=looped,
        tokenizer=tok,
    )
    assert df_p2.schema == LOOP_PROBES_SCHEMA
    assert df_p5.height == 4 * 3

    merged_probes_path = tmp_path / "loop_probes.parquet"
    merged_probes = merge_loop_probe_shards(probe_dir, merged_probes_path)
    assert merged_probes.height == 24

    # CLI smoke tests: check-parity (PASS), merge-evals, merge-probes
    runner = CliRunner()
    parity_json = tmp_path / "parity.json"
    res_parity = runner.invoke(
        app,
        [
            "check-parity",
            "--vllm-parquet",
            str(stage1_path),
            "--pytorch-shards-dir",
            str(shards_dir),
            "--pytorch-model-id",
            "m2",
            "--output-json",
            str(parity_json),
        ],
    )
    assert res_parity.exit_code == 0, res_parity.output
    assert parity_json.exists()

    res_merge_evals = runner.invoke(
        app,
        [
            "merge-evals",
            "--shards-dir",
            str(shards_dir),
            "--output-parquet",
            str(tmp_path / "cli_eval.parquet"),
            "--stage1-predictions",
            str(stage1_path),
        ],
    )
    assert res_merge_evals.exit_code == 0, res_merge_evals.output

    res_merge_probes = runner.invoke(
        app,
        [
            "merge-probes",
            "--shards-dir",
            str(probe_dir),
            "--output-parquet",
            str(tmp_path / "cli_probes.parquet"),
        ],
    )
    assert res_merge_probes.exit_code == 0, res_merge_probes.output


def test_deterministic_iut_stratified_paired_bootstrap() -> None:
    """CONSTRAINTS invariant: deterministic 50/50 stratified paired bootstrap & IUT gates."""
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import analyze_evals

    # Unequal stratum sizes (120 BBH vs 60 ARC-C) to verify exact 50/50 weighting vs unweighted
    bbh_diff = np.array([1.0] * 12 + [0.0] * 108, dtype=np.float64)  # +10.0 pp
    arc_diff = np.array([1.0] * 18 + [0.0] * 42, dtype=np.float64)  # +30.0 pp
    res1 = analyze_evals.stratified_paired_bootstrap(
        {"bbh": bbh_diff, "arc_challenge": arc_diff},
        {"bbh": 0.5, "arc_challenge": 0.5},
        n_resamples=2000,
        seed=42,
    )
    res2 = analyze_evals.stratified_paired_bootstrap(
        {"bbh": bbh_diff, "arc_challenge": arc_diff},
        {"bbh": 0.5, "arc_challenge": 0.5},
        n_resamples=2000,
        seed=42,
    )
    assert res1 == res2
    # Equal 50/50 benchmark mean = (10 + 30)/2 = 20.0 pp (unweighted would be 30/180 = 16.67 pp)
    assert res1.point_pp == pytest.approx(20.0, abs=1e-9)
    assert res1.ci_low_pp > 0.0
    assert res1.ci_low_pp < res1.point_pp < res1.ci_high_pp
    assert res1.n_items == 180
    assert res1.strata_counts == {"arc_challenge": 60, "bbh": 120}


def test_stage5_default_stop_policy_matches_stage1_vllm_extraction() -> None:
    """Review fix 1: default Stage 5 decoding must score like the Stage 1 vLLM references.

    vLLM never stopped at `Final Answer:` and the extractor reads the LAST Final Answer line, so
    the default early-stop policy must be off for the backend, the runner, and the CLI.
    """
    import inspect

    from llm_looping.cli import eval_looped
    from llm_looping.data.parsing import extract_final_answer
    from llm_looping.data.prompts import STOP_SEQUENCES

    assert (
        inspect.signature(LoopedPyTorchBackend.__init__)
        .parameters["stop_on_final_answer_newline"]
        .default
        is False
    )
    assert (
        inspect.signature(run_stage5_looped_eval).parameters["stop_on_final_answer_newline"].default
        is False
    )
    assert inspect.signature(eval_looped).parameters["stop_on_final_answer"].default is False

    texts = [
        "To find the final answer: A looks tempting.\nIt is not.\nFinal Answer: (C)\n",
        "Final Answer: (B)\nWait, re-checking gives C.\nFinal Answer: (C)\n",
    ]
    for text in texts:
        reference = extract_final_answer(text, "mcq_letter")  # Stage 1 vLLM scoring path
        assert reference == "C"
        _, default_text = check_stop_condition(
            text, stop_sequences=STOP_SEQUENCES, stop_on_final_answer_newline=False
        )
        assert extract_final_answer(default_text, "mcq_letter") == reference
        # The opt-in early stop keeps the first Final Answer line, which differs here
        _, early_text = check_stop_condition(
            text, stop_sequences=STOP_SEQUENCES, stop_on_final_answer_newline=True
        )
        assert extract_final_answer(early_text, "mcq_letter") != reference


def test_verify_vllm_parity_requires_benchmark_coverage_and_per_benchmark_agreement() -> None:
    """Review fix 9: one benchmark cannot pass alone, and no benchmark may drift below 97%."""
    n = 200
    truths = ["A"] * n
    ref = _make_parity_frame(
        model_id="allenai/OLMo-2-0425-1B", prompt_mode="3shot", preds=truths, truths=truths
    )
    pt_ok = _make_parity_frame(model_id="m2", prompt_mode="3shot", preds=truths, truths=truths)

    full = verify_vllm_parity(
        pt_ok, ref, pytorch_model_id="m2", required_benchmarks=("bbh", "arc_challenge")
    )
    assert full.passed is True
    assert full.missing_benchmarks == ()

    # Only BBH rows were evaluated: every PyTorch row matches, but ARC is missing -> FAIL
    bbh_only = pt_ok.filter(pl.col("benchmark") == "bbh")
    partial = verify_vllm_parity(
        bbh_only, ref, pytorch_model_id="m2", required_benchmarks=("bbh", "arc_challenge")
    )
    assert partial.missing_benchmarks == ("arc_challenge",)
    assert partial.passed is False

    # BBH disagrees on 4/100 items (96%) while overall agreement is 98% and both
    # predictions stay wrong-vs-wrong (accuracy unchanged) -> per-benchmark gate FAILS
    preds = list(truths)
    ref_preds = list(truths)
    for i in (0, 2, 4, 6):  # even indices are BBH rows
        preds[i] = "B"
        ref_preds[i] = "C"
    ref_drift = _make_parity_frame(
        model_id="allenai/OLMo-2-0425-1B", prompt_mode="3shot", preds=ref_preds, truths=truths
    )
    pt_drift = _make_parity_frame(model_id="m2", prompt_mode="3shot", preds=preds, truths=truths)
    drift = verify_vllm_parity(pt_drift, ref_drift, pytorch_model_id="m2")
    assert drift.exact_answer_agreement == pytest.approx(0.98)
    assert drift.abs_acc_diff_pp == pytest.approx(0.0)
    assert drift.per_benchmark["bbh"]["exact_answer_agreement"] == pytest.approx(0.96)
    assert drift.per_benchmark_agreement_passed is False
    assert drift.passed is False


class _CountingFakeBackend:
    """Deterministic GenerationBackend stub that records how many prompts it generated."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        use_stop_sequences: bool = True,
    ) -> list[GenerationOutput]:
        self.calls += len(prompts)
        return [GenerationOutput(text="Final Answer: proved", prompt_tokens=3, gen_tokens=4)] * len(
            prompts
        )

    def close(self) -> None:
        return None


def test_wave_resume_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Interruptible(_CountingFakeBackend):
        interrupt = True

        def generate(self, prompts: Sequence[str], **kwargs: Any) -> list[GenerationOutput]:
            if self.calls == 1 and self.interrupt:
                raise InterruptedError
            return super().generate(prompts, **kwargs)

    cand = _write_mixed_candidates(tmp_path / "cand.parquet")
    shard = tmp_path / "shard.parquet"
    backend = Interruptible()

    def run(limit: int = 10) -> pl.DataFrame:
        return run_stage5_looped_eval(
            candidates_parquet=cand,
            output_parquet=shard,
            checkpoint_path="unused",
            model_id="m2",
            wave_size=1,
            backend=backend,
            max_new_tokens=limit,
            benchmarks=["boardgameqa"],
        )

    with pytest.raises(InterruptedError):
        run()
    assert pl.read_parquet(shard).height == 1
    backend.interrupt = False
    monkeypatch.setenv("LLM_LOOPING_SOURCE_COMMIT", "next")
    result = run()
    assert result.height == backend.calls == 2
    assert result["subtask"].n_unique() == 2
    assert len(json.loads(stage5_provenance_path(shard).read_text())["sessions"]) == 2
    with pytest.raises(RuntimeError, match="incompatible"):
        run(11)
    pl.concat([result, result]).write_parquet(shard)
    with pytest.raises(ValueError, match="duplicate"):
        run()
    result.with_columns(pl.lit("wrong").alias("subtask")).write_parquet(shard)
    with pytest.raises(ValueError, match="metadata"):
        run()


def test_stage5_shard_provenance_blocks_cross_checkpoint_reuse(tmp_path: Path) -> None:
    """Review fix 5: a shard is never silently reused for a different checkpoint/epoch."""
    cand = _write_mixed_candidates(tmp_path / "cand.parquet")
    shard = tmp_path / "shards" / "m5__0shot__seed42__k3.parquet"
    common: dict[str, Any] = {
        "candidates_parquet": cand,
        "output_parquet": shard,
        "model_id": "m5",
        "prompt_mode": "0shot",
        "seed": 42,
        "loop_k": 3,
    }
    first = _CountingFakeBackend()
    df1 = run_stage5_looped_eval(
        checkpoint_path="/ckpt/m5/seed_42/epoch_3", backend=first, **common
    )
    assert first.calls == df1.height > 0
    sidecar = stage5_provenance_path(shard)
    assert sidecar.exists()

    # Same checkpoint -> resume; nothing regenerated
    again = _CountingFakeBackend()
    run_stage5_looped_eval(checkpoint_path="/ckpt/m5/seed_42/epoch_3", backend=again, **common)
    assert again.calls == 0

    # Different epoch into the same shard -> refuse instead of returning epoch_3 rows
    other = _CountingFakeBackend()
    with pytest.raises(RuntimeError, match="Refusing to reuse"):
        run_stage5_looped_eval(checkpoint_path="/ckpt/m5/seed_42/epoch_1", backend=other, **common)
    assert other.calls == 0

    # Explicit overwrite regenerates everything and records the new checkpoint
    over = _CountingFakeBackend()
    run_stage5_looped_eval(
        checkpoint_path="/ckpt/m5/seed_42/epoch_1", backend=over, overwrite=True, **common
    )
    assert over.calls == df1.height
    assert "epoch_1" in sidecar.read_text(encoding="utf-8")

    # A shard with no provenance record (unknown checkpoint) is not resumed either
    sidecar.unlink()
    with pytest.raises(RuntimeError, match="without a provenance record"):
        run_stage5_looped_eval(
            checkpoint_path="/ckpt/m5/seed_42/epoch_1", backend=_CountingFakeBackend(), **common
        )


def test_merge_stage5_requires_complete_runs_and_records_provenance(tmp_path: Path) -> None:
    """Review fix 4: an interrupted run (missing items) cannot reach the IUT via merge."""
    cand = _write_mixed_candidates(tmp_path / "cand.parquet")
    shards = tmp_path / "shards"
    for model_id, k in (("m5", 1), ("m5", 3)):
        run_stage5_looped_eval(
            candidates_parquet=cand,
            output_parquet=shards / f"{model_id}__0shot__seed42__k{k}.parquet",
            checkpoint_path=f"/ckpt/{model_id}/seed_42/epoch_3",
            model_id=model_id,
            prompt_mode="0shot",
            seed=42,
            loop_k=k,
            backend=_CountingFakeBackend(),
        )
    merged_path = tmp_path / "eval_predictions.parquet"
    merged = merge_stage5_eval_shards(shards, merged_path, candidates_parquet=cand)
    n_locked = filter_locked_stage5_candidates(pl.read_parquet(cand)).height
    assert merged.height == 2 * n_locked
    prov = json.loads(stage5_provenance_path(merged_path).read_text(encoding="utf-8"))
    assert prov["m5__0shot__seed42__k3.parquet"]["checkpoint_path"] == "/ckpt/m5/seed_42/epoch_3"

    # Drop one benchmark from the k=3 run, as an interrupted Colab session would leave it
    k3 = shards / "m5__0shot__seed42__k3.parquet"
    k3_df = pl.read_parquet(k3)
    dropped_bench = str(k3_df["benchmark"][0])
    k3_df.filter(pl.col("benchmark") != dropped_bench).write_parquet(k3)
    with pytest.raises(RuntimeError, match="Incomplete Stage 5 runs"):
        merge_stage5_eval_shards(shards, merged_path, candidates_parquet=cand)
    # Without candidates the union of items is the reference, which still catches it
    with pytest.raises(RuntimeError, match="Incomplete Stage 5 runs"):
        merge_stage5_eval_shards(shards, merged_path)


def test_probe_selection_spreads_mmlu_across_subjects(tmp_path: Path) -> None:
    """Review fix 7: with 57 subjects and 25 items, probes must not take the first 25 A-Z."""
    subjects = [f"subject_{i:02d}" for i in range(57)]
    rows = []
    for subj in subjects:
        for j in range(2):
            rows.append(
                {
                    "item_id": f"mmlu_{subj}_{j}",
                    "tier": "control",
                    "benchmark": "mmlu",
                    "subtask": subj,
                    "answer_type": "mcq_letter",
                    "valid_choices": "A,B,C,D",
                    "question_body": f"{subj} {j}",
                    "y_true": "A",
                    "prompt_0shot_plain": "10 20",
                    "prompt_0shot_chat": "10 20",
                    "prompt_fewshot_plain": "10 20 30",
                    "fewshot_mode": "3shot",
                    "tokens_0shot_plain": 2,
                    "tokens_0shot_chat": 2,
                    "tokens_fewshot_plain": 3,
                    "rule_depth": None,
                    "bgqa_subset": None,
                    "table_id": None,
                    "table_rows": None,
                    "mmlu_subject": subj,
                }
            )
    cand = tmp_path / "mmlu_cand.parquet"
    pl.DataFrame(rows, schema=CANDIDATE_ITEMS_SCHEMA).write_parquet(cand)

    picked = select_stratified_probe_items(cand, items_per_benchmark=25, seed=42)
    picked_subjects = picked["subtask"].to_list()
    assert len(picked_subjects) == 25
    assert len(set(picked_subjects)) == 25  # one item per subject, no subject twice
    assert set(picked_subjects) != set(subjects[:25])  # not the alphabetical prefix
    assert any(subjects.index(s) >= 25 for s in picked_subjects)
    # Deterministic for a fixed seed
    again = select_stratified_probe_items(cand, items_per_benchmark=25, seed=42)
    assert again["item_id"].to_list() == picked["item_id"].to_list()


def test_trained_looped_checkpoint_requires_stabilizer_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review fix 8: an M4/M5 checkpoint without loop stabilizers must not load as if k=1."""
    import llm_looping.eval.runner as runner_mod
    from llm_looping.models.looped_olmo2 import LOOP_STABILIZERS_FILENAME

    _, looped = _make_tiny_olmo2(seed=7, nonzero_stabilizers=True)
    ckpt = tmp_path / "m5_epoch_3"
    looped.save_pretrained(ckpt)
    assert (ckpt / LOOP_STABILIZERS_FILENAME).exists()
    LoopedOLMo2.from_pretrained(
        ckpt, partition=looped.partition, require_loop_stabilizers=True
    )  # present -> loads

    (ckpt / LOOP_STABILIZERS_FILENAME).unlink()
    with pytest.raises(FileNotFoundError, match=LOOP_STABILIZERS_FILENAME):
        LoopedOLMo2.from_pretrained(ckpt, partition=looped.partition, require_loop_stabilizers=True)
    # M2/M3 style loads (no stabilizers expected) still work without the file
    plain = LoopedOLMo2.from_pretrained(ckpt, partition=looped.partition)
    assert float(plain.loop_gate_a.detach().abs().max()) == 0.0

    # The Stage 5 runner requests the check for m4/m5 only
    seen: dict[str, bool] = {}

    class _RecordingBackend(_CountingFakeBackend):
        def __init__(self, *_args: object, **kwargs: object) -> None:
            super().__init__()
            seen[str(len(seen))] = bool(kwargs["require_loop_stabilizers"])

    monkeypatch.setattr(runner_mod, "LoopedPyTorchBackend", _RecordingBackend)
    cand = _write_mixed_candidates(tmp_path / "cand.parquet")
    for i, model_id in enumerate(("m2", "m3", "m4", "m5")):
        run_stage5_looped_eval(
            candidates_parquet=cand,
            output_parquet=tmp_path / "shards" / f"{model_id}.parquet",
            checkpoint_path=f"/ckpt/{model_id}",
            model_id=model_id,
            prompt_mode="0shot",
        )
        assert seen[str(i)] is (model_id in {"m4", "m5"})


def test_singleton_over_budget_warning_and_non_oom_propagation(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify singleton budget warning fires and unrelated exceptions bypass OOM backoff."""
    _, model = _make_tiny_olmo2()
    # Tiny KV limit (~1 byte) forces singleton warning while still admitting size=1.
    backend = LoopedPyTorchBackend(
        model=model, tokenizer=_FakeTokenTokenizer(), max_kv_cache_gb=1 / 2**30
    )
    assert backend._pack(model, [4, 5], 2) == 1
    assert "singleton prompt=4" in capsys.readouterr().err

    calls = 0

    def explode(*_args: Any, **_kwargs: Any) -> list[GenerationOutput]:
        nonlocal calls
        calls += 1
        raise RuntimeError("non-oom failure")

    monkeypatch.setattr(backend, "_generate_batch", explode)
    with pytest.raises(RuntimeError, match="non-oom failure"):
        backend.generate(["3 4", "5 6"], max_new_tokens=2)
    assert calls == 1


def test_overwrite_recovery_noop_resume_and_local_checkpoint_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify interrupted overwrite clears stale rows, no-op resume keeps sidecar stable,
    and local checkpoints create/verify a cached SHA-256 manifest with canonical paths."""
    from llm_looping.eval.runner import CHECKPOINT_MANIFEST_FILENAME, resolve_artifact

    cand = _write_mixed_candidates(tmp_path / "cand.parquet")
    shard = tmp_path / "shards" / "m2__0shot__seed42__k1.parquet"
    sidecar = stage5_provenance_path(shard)

    first = _CountingFakeBackend()
    df1 = run_stage5_looped_eval(
        candidates_parquet=cand,
        output_parquet=shard,
        checkpoint_path="/ckpt/m2",
        model_id="m2",
        prompt_mode="0shot",
        max_new_tokens=10,
        wave_size=2,
        backend=first,
    )
    assert df1.height == 4
    sidecar_before = sidecar.read_text(encoding="utf-8")

    # No-op resume on a completed shard must NOT rewrite/mutate .provenance.json
    monkeypatch.setenv("LLM_LOOPING_SOURCE_COMMIT", "different-commit")
    noop = _CountingFakeBackend()
    df_noop = run_stage5_looped_eval(
        candidates_parquet=cand,
        output_parquet=shard,
        checkpoint_path="/ckpt/m2",
        model_id="m2",
        prompt_mode="0shot",
        max_new_tokens=10,
        wave_size=2,
        backend=noop,
    )
    assert noop.calls == 0
    assert df_noop.height == 4
    assert sidecar.read_text(encoding="utf-8") == sidecar_before

    # Interrupted overwrite clears stale rows BEFORE publishing new provenance
    class _ToggleFailBackend(_CountingFakeBackend):
        should_fail = True

        def generate(self, prompts: Sequence[str], **kwargs: Any) -> list[GenerationOutput]:
            if self.should_fail:
                raise InterruptedError("stop mid-overwrite")
            return super().generate(prompts, **kwargs)

    toggle = _ToggleFailBackend()
    with pytest.raises(InterruptedError, match="stop mid-overwrite"):
        run_stage5_looped_eval(
            candidates_parquet=cand,
            output_parquet=shard,
            checkpoint_path="/ckpt/m2",
            model_id="m2",
            prompt_mode="0shot",
            max_new_tokens=11,
            wave_size=2,
            overwrite=True,
            backend=toggle,
        )
    assert pl.read_parquet(shard).height == 0
    assert json.loads(sidecar.read_text(encoding="utf-8"))["compatibility"]["max_new_tokens"] == 11

    # Resume after interrupted overwrite with changed env warns to stderr and finishes cleanly
    monkeypatch.setenv("LLM_LOOPING_SOURCE_COMMIT", "resumed-commit")
    toggle.should_fail = False
    df2 = run_stage5_looped_eval(
        candidates_parquet=cand,
        output_parquet=shard,
        checkpoint_path="/ckpt/m2",
        model_id="m2",
        prompt_mode="0shot",
        max_new_tokens=11,
        wave_size=2,
        overwrite=False,
        backend=toggle,
    )
    assert df2.height == 4 and toggle.calls == 4
    assert "changed runtime environment" in capsys.readouterr().err

    # Local checkpoint manifest creation, reuse, tamper detection, and canonical staging path
    ckpt_dir = tmp_path / "ssd_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text('{"hidden_size": 32}\n', encoding="utf-8")
    (ckpt_dir / "model.safetensors").write_bytes(b"weights-v1")
    src1, digest1 = resolve_artifact(ckpt_dir, canonical_path="/drive/checkpoints/m5/epoch_3")
    assert src1 == "/drive/checkpoints/m5/epoch_3"
    assert isinstance(digest1, dict) and set(digest1) == {"config.json", "model.safetensors"}
    assert (ckpt_dir / CHECKPOINT_MANIFEST_FILENAME).exists()
    src2, digest2 = resolve_artifact(ckpt_dir, canonical_path="/drive/checkpoints/m5/epoch_3")
    assert src2 == src1 and digest2 == digest1
    (ckpt_dir / "config.json").write_text('{"hidden_size": 64}\n', encoding="utf-8")
    _, digest3 = resolve_artifact(ckpt_dir)
    assert isinstance(digest3, dict) and digest3["config.json"] != digest1["config.json"]

    # Immutable 40-char HF revision pin returns directly without hitting the Hub
    sha = "a" * 40
    assert resolve_artifact("allenai/OLMo-2-0425-1B", revision=sha) == (
        "allenai/OLMo-2-0425-1B",
        sha,
    )


def test_check_parity_cli_invalidates_stale_pass_and_vllm_stop_prefix(tmp_path: Path) -> None:
    """Verify check-parity invalidates a stale passing report on error and handles vLLM
    stripped stop tokens without reporting a false token divergence."""
    from llm_looping.eval.parity import compare_hf_batch

    cand = _write_mixed_candidates(tmp_path / "cand.parquet")
    vllm_pq = tmp_path / "vllm.parquet"
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    _make_parity_frame(
        model_id="allenai/OLMo-2-0425-1B", prompt_mode="0shot", preds=["A"], truths=["A"]
    ).write_parquet(vllm_pq)
    _make_parity_frame(model_id="m2", prompt_mode="0shot", preds=["A"], truths=["A"]).write_parquet(
        shards_dir / "m2__0shot__seed42__k1.parquet"
    )

    report_path = tmp_path / "parity.json"
    report_path.write_text(json.dumps({"passed": True}), encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "check-parity",
            "--candidates-parquet",
            str(cand),
            "--vllm-parquet",
            str(vllm_pq),
            "--pytorch-shards-dir",
            str(shards_dir),
            "--output-json",
            str(report_path),
        ],
    )
    assert res.exit_code != 0
    invalidated = json.loads(report_path.read_text(encoding="utf-8"))
    assert invalidated["passed"] is False

    # vLLM stripping the stop-triggering token(s) when clipped text matches is not a divergence
    _, model = _make_tiny_olmo2(seed=29)
    probe_tok = _FakeTokenTokenizer()
    raw_out = LoopedPyTorchBackend(model=model, tokenizer=probe_tok).generate(
        ["3 4 5"], max_new_tokens=4, use_stop_sequences=False
    )[0]
    stop_tok_id = next(t for t in raw_out.token_ids[1:] if t != raw_out.token_ids[0])
    stop_tok = _FakeTokenTokenizer(token_overrides={stop_tok_id: "\n\n---\nignored"})
    looped_out = LoopedPyTorchBackend(model=model, tokenizer=stop_tok).generate(
        ["3 4 5"], max_new_tokens=4, use_stop_sequences=True
    )[0]
    assert len(looped_out.token_ids) >= 2
    assert looped_out.token_ids[-1] == stop_tok_id
    stripped_vllm_ids = list(looped_out.token_ids[:-1])
    reports = compare_hf_batch(
        model,
        stop_tok,
        ["3 4 5"],
        {"3 4 5": stripped_vllm_ids},
        4,
        reference_texts={"3 4 5": looped_out.text},
    )
    assert reports[0]["vllm_text_match"] is True
    assert reports[0]["vllm_divergence"] is None


def test_two_tier_parity_gate_hf_and_vllm_statistical_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Option 1 two-tier parity gate: Tier-1 native HF + Tier-2 vLLM McNemar/acc/correct."""
    import llm_looping.eval.parity as parity_mod
    from llm_looping.config import LOCKED_STAGE5_BENCHMARKS
    from llm_looping.eval.parity import parity_inputs, verify_hf_diagnostic
    from llm_looping.eval.runner import file_sha256

    # 1. McNemar directional bias check fails even when abs_acc_diff <= 1.0 pp and exact >= 99%
    n = 2000
    truths = ["A"] * n
    ref_preds = list(truths)
    pt_preds = list(truths)
    # 10 unidirectional BBH flips (pt wrong, vllm right): -1.0 pp on BBH, -0.5 pp overall,
    # 99.5% agreement, but exact two-sided McNemar p = 2/2^10 = 0.00195 < 0.01 -> FAIL
    for idx in range(0, 20, 2):
        pt_preds[idx] = "B"
    ref_df = _make_parity_frame(
        model_id="allenai/OLMo-2-0425-1B", prompt_mode="3shot", preds=ref_preds, truths=truths
    )
    pt_bias_df = _make_parity_frame(
        model_id="m2", prompt_mode="3shot", preds=pt_preds, truths=truths
    )
    biased = verify_vllm_parity(
        pt_bias_df,
        ref_df,
        pytorch_model_id="m2",
        max_acc_diff_pp=1.0,
        min_exact_agreement=0.90,
        min_correct_agreement=0.95,
        min_overall_correct_agreement=0.97,
        min_mcnemar_p=0.01,
        enforce_per_benchmark_acc_diff=True,
    )
    assert biased.abs_acc_diff_pp <= 1.0
    assert biased.mcnemar_p < 0.01
    assert biased.mcnemar_passed is False
    assert biased.passed is False

    # 2. Per-benchmark acc drift (+2 pp BBH, -2 pp ARC -> 0 pp overall) FAILS when enforced
    pt_cancel = list(truths)
    ref_cancel = list(truths)
    for idx in range(0, 40, 2):  # 20 BBH items: pt right, vllm wrong (+2.0 pp BBH)
        ref_cancel[idx] = "B"
    for idx in range(1, 41, 2):  # 20 ARC items: pt wrong, vllm right (-2.0 pp ARC)
        pt_cancel[idx] = "B"
    cancel_rep = verify_vllm_parity(
        _make_parity_frame(model_id="m2", prompt_mode="3shot", preds=pt_cancel, truths=truths),
        _make_parity_frame(
            model_id="allenai/OLMo-2-0425-1B", prompt_mode="3shot", preds=ref_cancel, truths=truths
        ),
        pytorch_model_id="m2",
        max_acc_diff_pp=1.0,
        min_exact_agreement=0.90,
        min_correct_agreement=0.95,
        min_overall_correct_agreement=0.97,
        min_mcnemar_p=0.01,
        enforce_per_benchmark_acc_diff=True,
    )
    assert cancel_rep.abs_acc_diff_pp == pytest.approx(0.0)
    assert cancel_rep.per_benchmark_acc_passed is False
    assert cancel_rep.passed is False

    # 3. Symmetric both-wrong open-ended diffs (92% exact, 99% is_correct, p=1.0) PASSES two-tier
    n_small = 200
    truths_s = ["A"] * n_small
    ref_s = list(truths_s)
    pt_s = list(truths_s)
    for idx in range(16):  # 8% both-wrong different answers (8 BBH + 8 ARC)
        ref_s[idx] = "B"
        pt_s[idx] = "C"
    # Plus 2 balanced flips (1 pt+, 1 vllm+) -> 99% is_correct_agreement, 91% exact, mcnemar_p=1.0
    ref_s[20] = "B"
    pt_s[21] = "B"
    sym_rep = verify_vllm_parity(
        _make_parity_frame(model_id="m2", prompt_mode="3shot", preds=pt_s, truths=truths_s),
        _make_parity_frame(
            model_id="allenai/OLMo-2-0425-1B", prompt_mode="3shot", preds=ref_s, truths=truths_s
        ),
        pytorch_model_id="m2",
        max_acc_diff_pp=1.0,
        min_exact_agreement=0.90,
        min_correct_agreement=0.95,
        min_overall_correct_agreement=0.97,
        min_mcnemar_p=0.01,
        enforce_per_benchmark_acc_diff=True,
    )
    assert sym_rep.exact_answer_agreement == pytest.approx(0.91)
    assert sym_rep.is_correct_agreement == pytest.approx(0.99)
    assert sym_rep.mcnemar_p == pytest.approx(1.0)
    assert sym_rep.passed is True

    # 4. Tier-1 verify_hf_diagnostic() + portable parity_inputs()
    cand_a = tmp_path / "dir_a" / "stage1_candidate_items.parquet"
    ref_a = tmp_path / "dir_a" / "m2_vllm_matched_1024.parquet"
    diag_a = tmp_path / "dir_a" / "m2_hf_diagnostic.json"
    s0_a = tmp_path / "dir_a" / "m2__0shot__seed42__k1.parquet"
    sf_a = tmp_path / "dir_a" / "m2__fewshot__seed42__k1.parquet"
    cand_a.parent.mkdir()
    cand_a.write_bytes(b"cand")
    ref_a.write_bytes(b"ref")
    s0_a.write_bytes(b"s0")
    sf_a.write_bytes(b"sf")
    rev = "a" * 40
    stage5_provenance_path(ref_a).write_text(json.dumps({"revision": rev}), encoding="utf-8")
    stage5_provenance_path(s0_a).write_text(json.dumps({"ok": 1}), encoding="utf-8")
    stage5_provenance_path(sf_a).write_text(json.dumps({"ok": 2}), encoding="utf-8")

    def _make_diag_cases(*, hf_diffs: int = 8, max_logit: float = 0.0) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        idx = 0
        for bench in LOCKED_STAGE5_BENCHMARKS:
            for mode in ("0shot", "3shot"):
                for j in range(25):
                    rows.append(
                        {
                            "item_id": f"{bench}_{mode}_{j}",
                            "benchmark": bench,
                            "prompt_mode": mode,
                            "first_logit_max_abs": max_logit if idx == 0 else 0.0,
                            "looped_answer": "A",
                            "hf_answer": "B" if idx < hf_diffs else "A",
                        }
                    )
                    idx += 1
        return rows

    diag_payload = {
        "revision": rev,
        "source_commit": "b" * 40,
        "generation_semantics_version": 1,
        "candidate_dataset_sha256": file_sha256(cand_a),
        "cases": _make_diag_cases(hf_diffs=8, max_logit=0.0),
    }
    diag_a.write_text(json.dumps(diag_payload), encoding="utf-8")
    hf_ok = verify_hf_diagnostic(cand_a, ref_a, diag_a)
    assert hf_ok["passed"] is True
    assert hf_ok["max_first_logit_abs"] == 0.0
    assert hf_ok["hf_exact_agreement"] == pytest.approx(292 / 300)

    # Portable parity_inputs uses filenames, so copying to dir_b yields identical fingerprints
    dir_b = tmp_path / "dir_b"
    dir_b.mkdir()
    for src in (
        cand_a,
        ref_a,
        stage5_provenance_path(ref_a),
        diag_a,
        s0_a,
        stage5_provenance_path(s0_a),
        sf_a,
        stage5_provenance_path(sf_a),
    ):
        (dir_b / src.name).write_bytes(src.read_bytes())
    fp_a = parity_inputs(cand_a, ref_a, [sf_a, s0_a], diagnostic=diag_a)
    fp_b = parity_inputs(
        dir_b / cand_a.name,
        dir_b / ref_a.name,
        [dir_b / s0_a.name, dir_b / sf_a.name],
        diagnostic=dir_b / diag_a.name,
    )
    assert fp_a == fp_b
    assert diag_a.name in fp_a

    # Nonzero logit diff fails Tier 1
    diag_bad_logit = tmp_path / "diag_bad_logit.json"
    diag_bad_logit.write_text(
        json.dumps({**diag_payload, "cases": _make_diag_cases(hf_diffs=0, max_logit=0.01)}),
        encoding="utf-8",
    )
    assert verify_hf_diagnostic(cand_a, ref_a, diag_bad_logit)["passed"] is False

    # < 97% HF agreement fails Tier 1
    diag_bad_acc = tmp_path / "diag_bad_acc.json"
    diag_bad_acc.write_text(
        json.dumps({**diag_payload, "cases": _make_diag_cases(hf_diffs=12, max_logit=0.0)}),
        encoding="utf-8",
    )
    assert verify_hf_diagnostic(cand_a, ref_a, diag_bad_acc)["passed"] is False

    # Revision mismatch raises ValueError
    diag_bad_rev = tmp_path / "diag_bad_rev.json"
    diag_bad_rev.write_text(json.dumps({**diag_payload, "revision": "c" * 40}), encoding="utf-8")
    with pytest.raises(ValueError, match="revision"):
        verify_hf_diagnostic(cand_a, ref_a, diag_bad_rev)

    # 5. CLI check-parity --hf-diagnostic-json enforces both tiers jointly
    cli_shards = tmp_path / "cli_shards"
    cli_shards.mkdir()
    _make_parity_frame(
        model_id="m2", prompt_mode="3shot", preds=pt_s, truths=truths_s
    ).write_parquet(cli_shards / "m2__fewshot__seed42__k1.parquet")
    _make_parity_frame(
        model_id="allenai/OLMo-2-0425-1B", prompt_mode="3shot", preds=ref_s, truths=truths_s
    ).write_parquet(ref_a)

    monkeypatch.setattr(parity_mod, "validate_full_run", lambda *_a, **_kw: fp_a)
    runner = CliRunner()
    out_pass = tmp_path / "two_tier_pass.json"
    res_ok = runner.invoke(
        app,
        [
            "check-parity",
            "--candidates-parquet",
            str(cand_a),
            "--vllm-parquet",
            str(ref_a),
            "--hf-diagnostic-json",
            str(diag_a),
            "--pytorch-shards-dir",
            str(cli_shards),
            "--output-json",
            str(out_pass),
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    saved_ok = json.loads(out_pass.read_text(encoding="utf-8"))
    assert saved_ok["protocol"] == "two_tier_v1"
    assert saved_ok["passed"] is True
    assert saved_ok["hf_diagnostic"]["passed"] is True

    # Tier-1 failure fails CLI even when Tier-2 passes
    out_fail = tmp_path / "two_tier_fail.json"
    res_bad = runner.invoke(
        app,
        [
            "check-parity",
            "--candidates-parquet",
            str(cand_a),
            "--vllm-parquet",
            str(ref_a),
            "--hf-diagnostic-json",
            str(diag_bad_logit),
            "--pytorch-shards-dir",
            str(cli_shards),
            "--output-json",
            str(out_fail),
        ],
    )
    assert res_bad.exit_code == 1
    saved_bad = json.loads(out_fail.read_text(encoding="utf-8"))
    assert saved_bad["vllm_passed"] is True
    assert saved_bad["hf_diagnostic"]["passed"] is False
    assert saved_bad["passed"] is False


def test_fixed_shape_decode_parity_vs_hf_and_eager_across_k() -> None:
    """Fixed-shape static-KV decode matches HF model.generate at k=1 and eager across k=1..4."""
    base, looped_zero = _make_tiny_olmo2(seed=51, nonzero_stabilizers=False)
    tok = _FakeTokenTokenizer()
    prompts = [
        "10 20 30",
        "5 15 25 35 45 55",
        "7 14 21 28",
        "9 18 27 36 45",
    ]
    max_new = 10

    # 1. Parity vs native HF model.generate at k=1
    ref_texts: list[str] = []
    with torch.no_grad():
        for prompt in prompts:
            ids = tok.encode(prompt, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long)
            gen_ids = base.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=0,
                eos_token_id=1,
            )
            new_tokens = [int(t) for t in gen_ids[0, len(ids) :].tolist()]
            if 1 in new_tokens:
                new_tokens = new_tokens[: new_tokens.index(1)]
            ref_texts.append(tok.decode(new_tokens, skip_special_tokens=True))

    backend_k1 = LoopedPyTorchBackend(loop_k=1, batch_size=4, model=looped_zero, tokenizer=tok)
    encoded = [tok.encode(p, add_special_tokens=False) for p in prompts]
    fixed_k1 = backend_k1._generate_batch_fixed_shape(
        looped_zero,
        tok,
        encoded,
        max_new_tokens=max_new,
        use_stop_sequences=False,
        eos_token_ids=frozenset({1}),
        pad_token_id=0,
        reuse_cache=False,
    )
    assert [o.text for o in fixed_k1] == ref_texts

    # 2. Parity vs eager LoopedPyTorchBackend across k=1..4 with nonzero stabilizers + stops
    _, looped_nz = _make_tiny_olmo2(seed=52, nonzero_stabilizers=True)
    probe_outs = LoopedPyTorchBackend(
        loop_k=3, batch_size=1, model=looped_nz, tokenizer=tok
    ).generate(prompts, max_new_tokens=max_new, use_stop_sequences=False)
    stop_tok = probe_outs[1].token_ids[2]
    eos_tok = next(t for t in probe_outs[0].token_ids[1:5] if t != stop_tok)
    stop_tokenizer = _FakeTokenTokenizer(
        eos_token_id=eos_tok,
        token_overrides={stop_tok: "\n\n---\ntrailing"},
    )

    for k in (1, 2, 3, 4):
        eager_backend = LoopedPyTorchBackend(
            loop_k=k, batch_size=2, model=looped_nz, tokenizer=stop_tokenizer
        )
        eager_outs = eager_backend.generate(
            prompts, max_new_tokens=max_new, use_stop_sequences=True
        )

        # Exercise fixed-shape decode across two consecutive 2-item batches (testing cache reuse!)
        fixed_backend = LoopedPyTorchBackend(
            loop_k=k, batch_size=2, model=looped_nz, tokenizer=stop_tokenizer
        )
        enc_stop = [stop_tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        fixed_outs: list[GenerationOutput] = []
        for start in (0, 2):
            fixed_outs.extend(
                fixed_backend._generate_batch_fixed_shape(
                    looped_nz,
                    stop_tokenizer,
                    enc_stop[start : start + 2],
                    max_new_tokens=max_new,
                    use_stop_sequences=True,
                    eos_token_ids=frozenset({eos_tok, 1}),
                    pad_token_id=0,
                    reuse_cache=True,
                )
            )
        fixed_backend.close()
        assert fixed_outs == eager_outs, f"fixed-shape parity mismatch at k={k}"


def test_bucketed_pack_kv_cache_budget_under_compile_decode() -> None:
    """Verify 512-token bucketing in bucket_cache_len, kv_batch_bytes, and _pack()."""
    from llm_looping.eval.looped_backend import bucket_cache_len

    assert bucket_cache_len(1, 4096) == 512
    assert bucket_cache_len(512, 4096) == 512
    assert bucket_cache_len(513, 4096) == 1024
    assert bucket_cache_len(3555, 4096) == 3584
    assert bucket_cache_len(3585, 4096) == 4096
    assert bucket_cache_len(4096, 4096) == 4096
    assert bucket_cache_len(12, 16) == 16  # clamped to small max_context_tokens
    assert bucket_cache_len(4500, 4096) == 4500  # never truncates below physical length

    # Unbucketed vs 512-bucketed bytes on L4 1B geometry (2600 + 1024 = 3624 -> bucket 4096)
    per_k1 = 2 * 16 * 128 * 2 * (8 + 8 * 1)
    assert kv_batch_bytes([2600] * 23, 4096, 1024, per_k1) <= 11 * 2**30
    assert kv_batch_bytes([2600] * 23, 4096, 1024, per_k1, bucket_size=512) > 11 * 2**30
    assert kv_batch_bytes([2600] * 20, 4096, 1024, per_k1, bucket_size=512) <= 11 * 2**30

    _, model = _make_tiny_olmo2(seed=53)
    # Tiny model: 8 layers (k=1), 4 heads, head_dim=8, fp32 (4 B) -> 2048 B/token.
    # prompt_len=4, max_new=4: physical=8 (16 KiB/item); bucketed to context=64 (128 KiB/item).
    # Budget = 256 KiB -> unbucketed packs all 4, bucketed packs strictly 2.
    budget_gib = (2 * 64 * 2048) / 2**30
    eager_backend = LoopedPyTorchBackend(
        model=model,
        tokenizer=_FakeTokenTokenizer(),
        batch_size=4,
        max_context_tokens=64,
        max_kv_cache_gb=budget_gib,
        compile_decode=False,
    )
    compiled_backend = LoopedPyTorchBackend(
        model=model,
        tokenizer=_FakeTokenTokenizer(),
        batch_size=4,
        max_context_tokens=64,
        max_kv_cache_gb=budget_gib,
        compile_decode=True,
    )
    assert eager_backend._pack(model, [4, 4, 4, 4], 4) == 4
    assert compiled_backend._pack(model, [4, 4, 4, 4], 4) == 2


def test_tail_window_stop_detection_differential_synthetic_and_olmo2() -> None:
    """Differential test: tail-window incremental stop matches full-prefix check at every step."""
    from transformers import AutoTokenizer

    from llm_looping.data.prompts import STOP_SEQUENCES
    from llm_looping.eval.looped_backend import check_incremental_stop

    class _CountingDecoder:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.eos_token_id = getattr(inner, "eos_token_id", 1)
            self.pad_token_id = getattr(inner, "pad_token_id", 0)
            self.total_tokens_decoded = 0

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            return list(self._inner.encode(text, add_special_tokens=add_special_tokens))

        def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
            self.total_tokens_decoded += len(token_ids)
            return str(self._inner.decode(token_ids, skip_special_tokens=skip_special_tokens))

    def _assert_stepwise_equivalence(
        tok: Any,
        token_ids: Sequence[int],
        *,
        stop_sequences: Sequence[str],
        stop_on_final_answer_newline: bool,
    ) -> None:
        for end in range(1, len(token_ids) + 1):
            prefix = token_ids[:end]
            full_text = str(tok.decode(prefix, skip_special_tokens=True))
            ref_trig, ref_clip = check_stop_condition(
                full_text,
                stop_sequences=stop_sequences,
                stop_on_final_answer_newline=stop_on_final_answer_newline,
            )
            inc_trig, inc_clip = check_incremental_stop(
                prefix,
                tok,
                stop_sequences=stop_sequences,
                stop_on_final_answer_newline=stop_on_final_answer_newline,
            )
            assert inc_trig is ref_trig, f"step={end} trigger mismatch ({inc_trig} vs {ref_trig})"
            if ref_trig:
                assert inc_clip == ref_clip
                break

    # 1. Synthetic multi-token stop split, long prefix, and O(window) decode work check
    split_tok = _FakeTokenTokenizer(
        token_overrides={
            50: "\n",
            51: "Quest",
            52: "ion",
            53: ":",
            54: "---",
            55: " Final Answer: proved\n",
            56: " \u2603\U0001f680",  # multi-byte UTF-8 symbols
        }
    )
    counting_tok = _CountingDecoder(split_tok)
    long_seq = [10 + (i % 20) for i in range(60)] + [56, 50, 50, 51, 52, 53, 15]
    _assert_stepwise_equivalence(
        counting_tok,
        long_seq,
        stop_sequences=STOP_SEQUENCES,
        stop_on_final_answer_newline=False,
    )
    # Also verify total tokens decoded across a 100-token non-stopping stream is strictly < O(T^2)
    counting_no_stop = _CountingDecoder(split_tok)
    no_stop_seq = [10 + (i % 20) for i in range(100)]
    for end in range(1, len(no_stop_seq) + 1):
        trig, _ = check_incremental_stop(
            no_stop_seq[:end],
            counting_no_stop,
            stop_sequences=STOP_SEQUENCES,
            stop_on_final_answer_newline=False,
        )
        assert trig is False
    # Full O(T^2) decode would decode 100*101/2 = 5,050 tokens; tail window (32) decodes ~2,704
    assert counting_no_stop.total_tokens_decoded < 3000

    # stop_on_final_answer_newline=True remains 100% exact across long prefixes
    fa_seq = [10 + (i % 20) for i in range(50)] + [55, 12]
    _assert_stepwise_equivalence(
        split_tok,
        fa_seq,
        stop_sequences=STOP_SEQUENCES,
        stop_on_final_answer_newline=True,
    )

    # 2. Real cached OLMo-2-0425-1B tokenizer (synthetic edge cases + parity parquet outputs)
    real_tok: Any | None = None
    try:
        real_tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B", local_files_only=True)
    except OSError:
        real_tok = None

    if real_tok is not None:
        # Synthetic OLMo-2 BPE edge cases: multi-byte UTF-8 straddling window, split newlines,
        # long custom stop strings, and multi-token stop sequences.
        synthetic_texts = [
            " ".join(f"step{i}" for i in range(45)) + "\n\nQuestion: What is 2+2?",
            " ".join(f"word{i}" for i in range(30))
            + " café 🚀 日本語 résumé "
            + "x " * 15
            + "\n\n---\nnext",
            " ".join(f"item{i}" for i in range(38)) + "\n\nQuestion:\nFinal Answer: yes",
            " ".join(f"line{i}" for i in range(40)) + "\n--- not a stop yet\n\n---\ntrailing",
        ]
        for text in synthetic_texts:
            ids = list(real_tok.encode(text, add_special_tokens=False))
            assert len(ids) > 35
            _assert_stepwise_equivalence(
                real_tok,
                ids,
                stop_sequences=STOP_SEQUENCES,
                stop_on_final_answer_newline=False,
            )

        # Sample real generated outputs from artifacts/stage5_parity/m2_vllm_matched_1024.parquet
        parity_parquet = (
            Path(__file__).resolve().parents[1]
            / "artifacts"
            / "stage5_parity"
            / "m2_vllm_matched_1024.parquet"
        )
        if parity_parquet.exists():
            parity_df = pl.read_parquet(parity_parquet)
            long_samples = (
                parity_df.filter(pl.col("gen_tokens") >= 48)
                .sort(["benchmark", "item_id"])
                .group_by("benchmark", maintain_order=True)
                .head(4)["pred_raw"]
                .to_list()
            )
            assert len(long_samples) >= 4
            for idx, raw_text in enumerate(long_samples):
                suffix = STOP_SEQUENCES[idx % len(STOP_SEQUENCES)] + " extra"
                ids = list(real_tok.encode(str(raw_text) + suffix, add_special_tokens=False))
                # Cap prefix length to keep CPU differential test fast while still > 32 tail window
                if len(ids) > 120:
                    ids = ids[-120:]
                _assert_stepwise_equivalence(
                    real_tok,
                    ids,
                    stop_sequences=STOP_SEQUENCES,
                    stop_on_final_answer_newline=False,
                )


def test_compile_decode_fallbacks_provenance_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CPU & CUDA compile fallbacks, provenance audit metadata, and CLI flags."""
    import inspect

    from llm_looping.cli import check_hf_parity, eval_looped

    # 1. Defaults are opt-in (False) everywhere
    assert (
        inspect.signature(LoopedPyTorchBackend.__init__).parameters["compile_decode"].default
        is False
    )
    assert inspect.signature(run_stage5_looped_eval).parameters["compile_decode"].default is False
    assert inspect.signature(eval_looped).parameters["compile_decode"].default is False
    assert inspect.signature(check_hf_parity).parameters["compile_decode"].default is False

    _, model = _make_tiny_olmo2(seed=61, nonzero_stabilizers=True)
    tok = _FakeTokenTokenizer()
    prompts = ["3 5 7", "4 6", "8 10 12 14", "5 9 13", "7 11"]

    ref_outs = LoopedPyTorchBackend(
        loop_k=2, batch_size=2, model=model, tokenizer=tok, compile_decode=False
    ).generate(prompts, max_new_tokens=6)

    # 2. compile_decode=True on CPU warns once and matches eager outputs cleanly
    cpu_compiled = LoopedPyTorchBackend(
        loop_k=2, batch_size=2, model=model, tokenizer=tok, compile_decode=True
    )
    cpu_outs = cpu_compiled.generate(prompts, max_new_tokens=6)
    err_cpu = capsys.readouterr().err
    assert "requires CUDA" in err_cpu
    assert cpu_outs == ref_outs

    # 3. Simulated CUDA compiled path: full batches (bsz=2) compile once, odd remainder runs eager
    compile_calls = 0

    def _counting_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
        del example_inputs
        nonlocal compile_calls
        compile_calls += 1
        return gm.forward

    real_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **_kw: real_compile(fn, backend=_counting_backend, fullgraph=True),
    )
    sim_cuda = LoopedPyTorchBackend(
        loop_k=2, batch_size=2, model=model, tokenizer=tok, compile_decode=True
    )
    monkeypatch.setattr(sim_cuda, "_can_use_compiled_decode", lambda: True)
    sim_outs = sim_cuda.generate(prompts, max_new_tokens=6)
    assert sim_outs == ref_outs
    assert compile_calls == 1  # Compiled once for bsz=2, odd remainder (bsz=1) ran eagerly!
    sim_cuda.close()
    assert not sim_cuda._compiled_decode_steps

    # 4. Simulated CUDA compile runtime failure falls back to eager static-KV without crashing
    def _boom_compile(fn: Any, **_kw: Any) -> Any:
        def _bad_step(*_a: Any, **_k: Any) -> torch.Tensor:
            raise RuntimeError("simulated inductor compile failure")

        del fn
        return _bad_step

    monkeypatch.setattr(torch, "compile", _boom_compile)
    fail_backend = LoopedPyTorchBackend(
        loop_k=2, batch_size=2, model=model, tokenizer=tok, compile_decode=True
    )
    monkeypatch.setattr(fail_backend, "_can_use_compiled_decode", lambda: True)
    fallback_outs = fail_backend.generate(prompts, max_new_tokens=6)
    err_fail = capsys.readouterr().err
    assert "compile_decode failed" in err_fail
    assert fail_backend._compile_failed is True
    assert fallback_outs == ref_outs

    # 5. Provenance records static_kv_cache and compile_decode in session env (not hard compat)
    cand = _write_mixed_candidates(tmp_path / "cand.parquet")
    shard = tmp_path / "m2__0shot__seed42__k1.parquet"
    b1 = _CountingFakeBackend()
    run_stage5_looped_eval(
        candidates_parquet=cand,
        output_parquet=shard,
        checkpoint_path="/ckpt/m2",
        model_id="m2",
        prompt_mode="0shot",
        wave_size=2,
        compile_decode=False,
        benchmarks=["boardgameqa"],
        backend=b1,
    )
    prov1 = json.loads(stage5_provenance_path(shard).read_text(encoding="utf-8"))
    assert "static_kv_cache" not in prov1["compatibility"]
    assert "compile_decode" not in prov1["compatibility"]
    assert prov1["sessions"][-1]["environment"]["static_kv_cache"] is True
    assert prov1["sessions"][-1]["environment"]["compile_decode"] is False

    # Resuming the same shard with compile_decode=True succeeds seamlessly (audit-only env diff)
    b2 = _CountingFakeBackend()
    df_resumed = run_stage5_looped_eval(
        candidates_parquet=cand,
        output_parquet=shard,
        checkpoint_path="/ckpt/m2",
        model_id="m2",
        prompt_mode="0shot",
        wave_size=2,
        compile_decode=True,
        backend=b2,
    )
    assert df_resumed.height == 4
    assert b2.calls == 2  # Only the 2 remaining non-boardgameqa items generated
    prov2 = json.loads(stage5_provenance_path(shard).read_text(encoding="utf-8"))
    assert prov2["sessions"][-1]["environment"]["compile_decode"] is True

    # 6. CLI exposes --compile-decode / --no-compile-decode on eval-looped and check-hf-parity
    runner = CliRunner()
    for subcmd in ("eval-looped", "check-hf-parity"):
        help_res = runner.invoke(
            app,
            [subcmd, "--help"],
            env={"COLUMNS": "200", "NO_COLOR": "1"},
        )
        assert help_res.exit_code == 0, help_res.output
        assert "--compile-decode" in help_res.output
        assert "--no-compile-decode" in help_res.output


def test_stop_check_interval_exact_parity_and_heterogeneous_budgets() -> None:
    """Multi-step batched stop checking matches interval=1 bit-for-bit across all stop paths."""
    _, model = _make_tiny_olmo2(seed=71, nonzero_stabilizers=True)
    prompts = [
        "3 9 15",
        "4 8 12 16 20 24 28 32 36 40",
        "6 12 18 24",
        "11 22 33 44 55",
        "13 26 39 52 65 78",
    ]
    max_new = 12

    with pytest.raises(ValueError, match="stop_check_interval"):
        LoopedPyTorchBackend(model=model, tokenizer=_FakeTokenTokenizer(), stop_check_interval=0)

    # Probe raw trajectories so EOS, stop-string, and Final Answer fire at staggered steps.
    probe_tok = _FakeTokenTokenizer(eos_token_id=1)
    raw_outs = LoopedPyTorchBackend(
        loop_k=3, batch_size=1, stop_check_interval=1, model=model, tokenizer=probe_tok
    ).generate(prompts, max_new_tokens=max_new, use_stop_sequences=False)
    trajectories = [list(out.token_ids) for out in raw_outs]
    fa_tok = trajectories[2][2]
    stop_tok = next(t for t in trajectories[3][3:8] if t != fa_tok)
    eos_tok = next(t for t in trajectories[0][1:7] if t not in (fa_tok, stop_tok))
    tok = _FakeTokenTokenizer(
        eos_token_id=eos_tok,
        token_overrides={
            stop_tok: "\n\n---\ntrailing",
            fa_tok: "\nFinal Answer: proved\nextra",
        },
    )

    for loop_k in (1, 3):
        for stop_on_fa in (False, True):
            # Tight max_context_tokens=14 forces prompt[1] (len 10) to hit budget=4 mid-chunk!
            ref = LoopedPyTorchBackend(
                loop_k=loop_k,
                batch_size=5,
                max_context_tokens=14,
                stop_on_final_answer_newline=stop_on_fa,
                stop_check_interval=1,
                model=model,
                tokenizer=tok,
            ).generate(prompts, max_new_tokens=max_new, use_stop_sequences=True)
            assert ref[1].gen_tokens <= 4
            for interval in (3, 8, 16):
                batched = LoopedPyTorchBackend(
                    loop_k=loop_k,
                    batch_size=5,
                    max_context_tokens=14,
                    stop_on_final_answer_newline=stop_on_fa,
                    stop_check_interval=interval,
                    model=model,
                    tokenizer=tok,
                ).generate(prompts, max_new_tokens=max_new, use_stop_sequences=True)
                assert batched == ref, (
                    f"interval={interval} mismatch at k={loop_k}, stop_on_fa={stop_on_fa}"
                )


def test_compile_dynamic_parity_eviction_fallbacks_provenance_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dynamic compiled static-KV decode parity, eviction, bounded compiles, and CLI."""
    import inspect

    from llm_looping.cli import check_hf_parity, eval_looped

    # 1. Opt-in defaults and mutual exclusion with fixed-shape compile_decode
    assert (
        inspect.signature(LoopedPyTorchBackend.__init__).parameters["compile_dynamic"].default
        is False
    )
    assert inspect.signature(run_stage5_looped_eval).parameters["compile_dynamic"].default is False
    assert inspect.signature(eval_looped).parameters["compile_dynamic"].default is False
    assert inspect.signature(check_hf_parity).parameters["compile_dynamic"].default is False

    _, model = _make_tiny_olmo2(seed=72, nonzero_stabilizers=True)
    tok = _FakeTokenTokenizer()
    with pytest.raises(ValueError, match="compile_decode.*compile_dynamic"):
        LoopedPyTorchBackend(model=model, tokenizer=tok, compile_decode=True, compile_dynamic=True)

    prompts = [
        "3 5 7",
        "4 6",
        "8 10 12 14",
        "5 9 13",
        "7 11 15 19 23",
        "9 13 17",
        "12 16 20 24",
    ]
    probe = LoopedPyTorchBackend(
        loop_k=3, batch_size=1, stop_check_interval=1, model=model, tokenizer=tok
    ).generate(prompts, max_new_tokens=10, use_stop_sequences=False)
    eos_tok = probe[0].token_ids[2]
    stop_tok = next(t for t in probe[2].token_ids[3:8] if t != eos_tok)
    stop_tok_obj = _FakeTokenTokenizer(
        eos_token_id=eos_tok,
        token_overrides={stop_tok: "\n\nQuestion:\nextra"},
    )

    ref_outs = LoopedPyTorchBackend(
        loop_k=3,
        batch_size=3,
        stop_check_interval=4,
        model=model,
        tokenizer=stop_tok_obj,
        compile_dynamic=False,
    ).generate(prompts, max_new_tokens=10, use_stop_sequences=True)

    # 2. CPU fallback warns once and matches eager bit-for-bit
    cpu_dyn = LoopedPyTorchBackend(
        loop_k=3,
        batch_size=3,
        stop_check_interval=4,
        model=model,
        tokenizer=stop_tok_obj,
        compile_dynamic=True,
    )
    assert cpu_dyn.generate(prompts, max_new_tokens=10, use_stop_sequences=True) == ref_outs
    assert "compile_dynamic=True requires CUDA" in capsys.readouterr().err

    # 3. Simulated CUDA dynamic compile across varied batches (3, 3, 1) + eviction + fullgraph=True
    compile_calls = 0

    def _counting_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
        del example_inputs
        nonlocal compile_calls
        compile_calls += 1
        return gm.forward

    real_compile = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **_kw: real_compile(fn, backend=_counting_backend, dynamic=True, fullgraph=True),
    )
    sim_dyn = LoopedPyTorchBackend(
        loop_k=3,
        batch_size=3,
        stop_check_interval=4,
        model=model,
        tokenizer=stop_tok_obj,
        compile_dynamic=True,
    )
    monkeypatch.setattr(sim_dyn, "_can_use_compiled_decode", lambda: True)
    sim_outs = sim_dyn.generate(prompts, max_new_tokens=10, use_stop_sequences=True)
    assert sim_outs == ref_outs
    # Varying batch sizes (3 -> evicted -> 1), prompt lengths, and kv lengths compile <= 4 graphs
    assert 1 <= compile_calls <= 4
    sim_dyn.close()
    assert not sim_dyn._compiled_dynamic_steps

    # 4. Runtime failure falls back cleanly to eager static-KV without corrupting outputs
    def _boom_compile(fn: Any, **_kw: Any) -> Any:
        def _bad_step(*_a: Any, **_k: Any) -> torch.Tensor:
            raise RuntimeError("simulated dynamic inductor failure")

        del fn
        return _bad_step

    monkeypatch.setattr(torch, "compile", _boom_compile)
    fail_dyn = LoopedPyTorchBackend(
        loop_k=3,
        batch_size=3,
        stop_check_interval=4,
        model=model,
        tokenizer=stop_tok_obj,
        compile_dynamic=True,
    )
    monkeypatch.setattr(fail_dyn, "_can_use_compiled_decode", lambda: True)
    fallback_outs = fail_dyn.generate(prompts, max_new_tokens=10, use_stop_sequences=True)
    assert "compile_dynamic failed" in capsys.readouterr().err
    assert fail_dyn._compile_dynamic_failed is True
    assert fallback_outs == ref_outs

    # 5. Provenance records compile_dynamic & stop_check_interval in audit env (not hard compat)
    cand = _write_mixed_candidates(tmp_path / "cand_dyn.parquet")
    shard = tmp_path / "m2__0shot__seed42__k1.parquet"
    b1 = _CountingFakeBackend()
    run_stage5_looped_eval(
        candidates_parquet=cand,
        output_parquet=shard,
        checkpoint_path="/ckpt/m2",
        model_id="m2",
        prompt_mode="0shot",
        wave_size=2,
        compile_dynamic=False,
        stop_check_interval=1,
        benchmarks=["boardgameqa"],
        backend=b1,
    )
    prov1 = json.loads(stage5_provenance_path(shard).read_text(encoding="utf-8"))
    assert "compile_dynamic" not in prov1["compatibility"]
    assert "stop_check_interval" not in prov1["compatibility"]
    assert prov1["sessions"][-1]["environment"]["compile_dynamic"] is False
    assert prov1["sessions"][-1]["environment"]["stop_check_interval"] == 1

    b2 = _CountingFakeBackend()
    df_resumed = run_stage5_looped_eval(
        candidates_parquet=cand,
        output_parquet=shard,
        checkpoint_path="/ckpt/m2",
        model_id="m2",
        prompt_mode="0shot",
        wave_size=2,
        compile_dynamic=True,
        stop_check_interval=8,
        backend=b2,
    )
    assert df_resumed.height == 4
    assert b2.calls == 2
    prov2 = json.loads(stage5_provenance_path(shard).read_text(encoding="utf-8"))
    assert prov2["sessions"][-1]["environment"]["compile_dynamic"] is True
    assert prov2["sessions"][-1]["environment"]["stop_check_interval"] == 8

    # 6. CLI exposes --compile-dynamic / --no-compile-dynamic and --stop-check-interval
    runner = CliRunner()
    for subcmd in ("eval-looped", "check-hf-parity"):
        help_res = runner.invoke(
            app,
            [subcmd, "--help"],
            env={"COLUMNS": "200", "NO_COLOR": "1"},
        )
        assert help_res.exit_code == 0, help_res.output
        assert "--compile-dynamic" in help_res.output
        assert "--no-compile-dynamic" in help_res.output
        assert "--stop-check-interval" in help_res.output
