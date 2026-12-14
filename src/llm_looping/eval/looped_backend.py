"""Unified PyTorch greedy generation backend for M2-M5 across k = 1..4+ (Milestone 5).

Implements batched left-padded greedy decoding using `LoopedOLMo2` and `PerLoopKVCache`
with length-sorted batching, dynamic batch-size capping by `k`, stop-string + early
`Final Answer: ...\\n` detection, dynamic sequence eviction via
`PerLoopKVCache.batch_select_indices`, and Milestone 5 `k = 1` vLLM parity verification.
"""

from __future__ import annotations

import gc
import math
import re
import sys
import time
from collections.abc import Callable, Collection, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import polars as pl
import torch
from transformers import AutoTokenizer

from llm_looping.config import (
    BASE_1B_ID,
    MAX_CONTEXT_TOKENS,
    MAX_NEW_TOKENS,
    STAGE5_BATCH_SIZE_BY_K,
    STAGE5_MAX_KV_CACHE_GIB,
    STAGE5_PARITY_MAX_ACC_DIFF_PP,
    STAGE5_PARITY_MIN_EXACT_AGREEMENT,
    STAGE5_STOP_CHECK_INTERVAL,
    TEMPERATURE,
)
from llm_looping.data.prompts import STOP_SEQUENCES
from llm_looping.eval.vllm_backend import GenerationOutput
from llm_looping.models.kv_cache import PerLoopKVCache
from llm_looping.models.looped_olmo2 import LoopedOLMo2, LoopPartition

# Bucket multiple for fixed-shape static KV caches under `compile_decode=True`.
COMPILE_CACHE_BUCKET_SIZE = 512

DecodeStepFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, PerLoopKVCache],
    torch.Tensor,
]
DynamicDecodeStepFn = Callable[
    [torch.Tensor, torch.Tensor | None, torch.Tensor, PerLoopKVCache],
    torch.Tensor,
]


def _mark_dynamic_dim(tensor: torch.Tensor, dim: int) -> None:
    """Hint TorchDynamo that `tensor.shape[dim]` varies symbolically (requires size >= 2)."""
    if tensor.shape[dim] < 2:
        return
    dynamo = getattr(torch, "_dynamo", None)
    mark_dynamic = getattr(dynamo, "mark_dynamic", None)
    if callable(mark_dynamic):
        mark_dynamic(tensor, dim)


# Matches `Final Answer: <non-empty span>\n` (never triggers on empty `Final Answer:\n`
# so multi-line `Final Answer:\nproved\n` outputs are not cut off prematurely).
_FINAL_ANSWER_NEWLINE_RE = re.compile(
    r"final\s+answer(?:\*\*|\*|`)?[ \t]*:(?:\*\*|\*|`)?[ \t]*[^\n]*\S[^\n]*\n",
    re.IGNORECASE,
)


class DecodeTokenizer(Protocol):
    """Minimal tokenizer protocol for batched greedy decoding in PyTorch."""

    @property
    def eos_token_id(self) -> int | list[int] | None: ...

    @property
    def pad_token_id(self) -> int | None: ...

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str: ...


def default_batch_size_for_k(loop_k: int) -> int:
    """Return L4-safe eval batch size capped dynamically by loop depth `k`."""
    if loop_k < 1:
        raise ValueError(f"loop_k must be >= 1, got {loop_k}")
    if loop_k in STAGE5_BATCH_SIZE_BY_K:
        return STAGE5_BATCH_SIZE_BY_K[loop_k]
    return max(4, min(16, 64 // loop_k))


def check_stop_condition(
    text: str,
    *,
    stop_sequences: Sequence[str],
    stop_on_final_answer_newline: bool,
) -> tuple[bool, str]:
    """Return `(triggered, truncated_text)` at the earliest stop string or `Final Answer:` EOL."""
    cutoffs: list[int] = []
    for stop in stop_sequences:
        if not stop:
            continue
        idx = text.find(stop)
        if idx != -1:
            cutoffs.append(idx)

    if stop_on_final_answer_newline:
        match = _FINAL_ANSWER_NEWLINE_RE.search(text)
        if match is not None:
            # Keep `Final Answer: <answer>`, drop the trailing newline and anything after.
            cutoffs.append(match.end() - 1)

    if not cutoffs:
        return False, text
    return True, text[: min(cutoffs)]


def _resolve_eos_token_ids(
    tokenizer: DecodeTokenizer,
    model: LoopedOLMo2,
) -> frozenset[int]:
    """Collect all valid EOS token IDs from tokenizer and model config."""
    ids: set[int] = set()
    for raw in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(model.config, "eos_token_id", None),
    ):
        if isinstance(raw, int):
            ids.add(raw)
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for item in raw:
                if isinstance(item, int):
                    ids.add(item)
    return frozenset(ids)


def _resolve_pad_token_id(
    tokenizer: DecodeTokenizer,
    model: LoopedOLMo2,
    eos_token_ids: frozenset[int],
) -> int:
    """Resolve a deterministic pad token ID matching tokenizer / model config."""
    tok_pad = getattr(tokenizer, "pad_token_id", None)
    if isinstance(tok_pad, int):
        return tok_pad
    cfg_pad = getattr(model.config, "pad_token_id", None)
    if isinstance(cfg_pad, int):
        return cfg_pad
    if eos_token_ids:
        return min(eos_token_ids)
    return 0


def stop_tail_window_tokens(stop_sequences: Sequence[str]) -> int:
    """Return safe trailing token window size for incremental stop-string detection."""
    max_stop_bytes = max(
        (len(stop.encode("utf-8")) for stop in stop_sequences if stop),
        default=0,
    )
    return max(32, max_stop_bytes + 16)


def check_incremental_stop(
    token_ids: Sequence[int],
    tokenizer: DecodeTokenizer,
    *,
    stop_sequences: Sequence[str],
    stop_on_final_answer_newline: bool,
    tail_window: int | None = None,
) -> tuple[bool, str | None]:
    """Check stop condition on growing `token_ids` using a verified tail window.

    When `stop_on_final_answer_newline=False`, decodes only the trailing `tail_window`
    tokens first and confirms any hit with one full-prefix decode for exact clipping.
    When `stop_on_final_answer_newline=True`, runs full-prefix decoding to stay 100% exact.
    """
    if not stop_on_final_answer_newline:
        if not any(stop_sequences):
            return False, None
        window = tail_window if tail_window is not None else stop_tail_window_tokens(stop_sequences)
        if len(token_ids) > window:
            tail_text = str(tokenizer.decode(token_ids[-window:], skip_special_tokens=True))
            tail_hit, _ = check_stop_condition(
                tail_text,
                stop_sequences=stop_sequences,
                stop_on_final_answer_newline=False,
            )
            if not tail_hit:
                return False, None
    full_text = str(tokenizer.decode(token_ids, skip_special_tokens=True))
    triggered, clipped = check_stop_condition(
        full_text,
        stop_sequences=stop_sequences,
        stop_on_final_answer_newline=stop_on_final_answer_newline,
    )
    if triggered:
        return True, clipped
    return False, None


def bucket_cache_len(
    physical_len: int,
    max_context_tokens: int,
    *,
    bucket_size: int = COMPILE_CACHE_BUCKET_SIZE,
) -> int:
    """Round `physical_len` up to a multiple of `bucket_size`, clamped to `max_context_tokens`."""
    if physical_len < 1:
        raise ValueError(f"physical_len must be >= 1, got {physical_len}")
    if bucket_size < 1:
        raise ValueError(f"bucket_size must be >= 1, got {bucket_size}")
    if physical_len >= max_context_tokens:
        return physical_len
    rounded = ((physical_len + bucket_size - 1) // bucket_size) * bucket_size
    return min(max_context_tokens, rounded)


def kv_batch_bytes(
    lengths: Sequence[int],
    context: int,
    max_new: int,
    per_token: int,
    *,
    bucket_size: int | None = None,
) -> int:
    """Eviction removes rows, not the surviving shorter rows' left padding."""
    if max(lengths) > context:
        raise ValueError(f"Prompt length {max(lengths)} exceeds max_context_tokens={context}.")
    physical = max(lengths) + min(max(0, max_new), context - min(lengths))
    if bucket_size is not None:
        physical = bucket_cache_len(physical, context, bucket_size=bucket_size)
    return len(lengths) * physical * per_token


class LoopedPyTorchBackend:
    """Unified PyTorch greedy generation backend for M2, M3, M4, and M5 across `k = 1..4+`."""

    def __init__(
        self,
        model_id_or_path: str | Path | None = None,
        *,
        loop_k: int = 1,
        batch_size: int | None = None,
        max_kv_cache_gb: float | None = STAGE5_MAX_KV_CACHE_GIB,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
        max_context_tokens: int = MAX_CONTEXT_TOKENS,
        stop_on_final_answer_newline: bool = False,
        stop_sequences: Sequence[str] | None = None,
        partition: LoopPartition | None = None,
        tokenizer_id_or_path: str | Path | None = None,
        revision: str | None = None,
        tokenizer_revision: str | None = None,
        model: LoopedOLMo2 | None = None,
        tokenizer: DecodeTokenizer | None = None,
        require_loop_stabilizers: bool = False,
        compile_decode: bool = False,
        compile_dynamic: bool = False,
        stop_check_interval: int = STAGE5_STOP_CHECK_INTERVAL,
    ) -> None:
        if loop_k < 1:
            raise ValueError(f"loop_k must be >= 1, got {loop_k}")
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if stop_check_interval < 1:
            raise ValueError(f"stop_check_interval must be >= 1, got {stop_check_interval}")
        if compile_decode and compile_dynamic:
            raise ValueError("Cannot enable both `compile_decode` and `compile_dynamic` together.")
        if max_kv_cache_gb is not None and (
            not math.isfinite(max_kv_cache_gb) or max_kv_cache_gb <= 0
        ):
            raise ValueError("max_kv_cache_gb must be finite and positive")
        self.kv_limit = None if max_kv_cache_gb is None else int(max_kv_cache_gb * 2**30)
        self._retry_caps: dict[tuple[int, int], int] = {}
        if max_context_tokens < 2:
            raise ValueError(f"max_context_tokens must be >= 2, got {max_context_tokens}")
        if (model is None) != (tokenizer is None):
            raise ValueError("Provide both `model` and `tokenizer` together, or neither.")
        if model is None and model_id_or_path is None:
            raise ValueError(
                "Provide either `model_id_or_path` or a pre-loaded `(model, tokenizer)`."
            )

        self.model_id_or_path = (
            Path(model_id_or_path) if isinstance(model_id_or_path, Path) else model_id_or_path
        )
        self.tokenizer_id_or_path = tokenizer_id_or_path
        self.revision = revision
        self.tokenizer_revision = tokenizer_revision
        self.loop_k = loop_k
        self._explicit_batch_size = batch_size
        self.batch_size = batch_size if batch_size is not None else default_batch_size_for_k(loop_k)
        self.max_context_tokens = max_context_tokens
        self.stop_on_final_answer_newline = stop_on_final_answer_newline
        self.require_loop_stabilizers = require_loop_stabilizers
        self.stop_sequences: tuple[str, ...] = (
            tuple(STOP_SEQUENCES) if stop_sequences is None else tuple(stop_sequences)
        )
        self.partition = partition
        self.static_kv_cache = True
        self.compile_decode = compile_decode
        self.compile_dynamic = compile_dynamic
        self.stop_check_interval = stop_check_interval
        self._stop_tail_window = stop_tail_window_tokens(self.stop_sequences)
        self._compiled_decode_steps: dict[int, DecodeStepFn] = {}
        self._compiled_dynamic_steps: dict[int, DynamicDecodeStepFn] = {}
        self._reusable_fixed_cache: tuple[tuple[int, int, int], PerLoopKVCache] | None = None
        self._compile_failed = False
        self._compile_dynamic_failed = False
        self._warned_cpu_compile = False

        self._owns_model = model is None
        self._model: LoopedOLMo2 | None = model
        self._tokenizer: DecodeTokenizer | None = tokenizer

        if device is not None:
            self._device = torch.device(device)
        elif model is not None:
            self._device = next(model.parameters()).device
        else:
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if dtype is not None:
            self._dtype: torch.dtype | None = dtype
        elif model is not None:
            self._dtype = next(model.parameters()).dtype
        else:
            self._dtype = torch.bfloat16 if self._device.type == "cuda" else torch.float32

    def set_loop_k(self, loop_k: int, *, batch_size: int | None = None) -> None:
        """Update active loop depth `k` (and dynamically adjust default batch size)."""
        if loop_k < 1:
            raise ValueError(f"loop_k must be >= 1, got {loop_k}")
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if loop_k != self.loop_k:
            self._release_reusable_cache()
        self.loop_k = loop_k
        if batch_size is not None:
            self._explicit_batch_size = batch_size
            self.batch_size = batch_size
        elif self._explicit_batch_size is not None:
            self.batch_size = self._explicit_batch_size
        else:
            self.batch_size = default_batch_size_for_k(loop_k)

    def _can_use_compiled_decode(self) -> bool:
        return self._device.type == "cuda"

    def _release_reusable_cache(self) -> None:
        if self._reusable_fixed_cache is not None:
            _, cached = self._reusable_fixed_cache
            cached.reset()
            self._reusable_fixed_cache = None

    def _acquire_fixed_cache(
        self,
        *,
        bsz: int,
        max_cache_len: int,
        loop_k: int,
    ) -> PerLoopKVCache:
        key = (bsz, max_cache_len, loop_k)
        if self._reusable_fixed_cache is not None:
            cached_key, cached = self._reusable_fixed_cache
            if cached_key == key:
                cached.reset_positions()
                return cached
            cached.reset()
            self._reusable_fixed_cache = None
        fresh = PerLoopKVCache(max_cache_len=max_cache_len, fixed_shape=True)
        self._reusable_fixed_cache = (key, fresh)
        return fresh

    @staticmethod
    def _make_eager_decode_step(model: LoopedOLMo2, loop_k: int) -> DecodeStepFn:
        def _decode_step(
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
                num_loops=loop_k,
                kv_cache=kv_cache,
                use_cache=True,
                logits_to_keep=1,
            )
            return out.logits[:, -1, :].argmax(dim=-1)

        return _decode_step

    def _get_compiled_decode_step(self, model: LoopedOLMo2, loop_k: int) -> DecodeStepFn:
        cached = self._compiled_decode_steps.get(loop_k)
        if cached is not None:
            return cached
        eager_fn = self._make_eager_decode_step(model, loop_k)
        compiled = cast(DecodeStepFn, torch.compile(eager_fn, mode="reduce-overhead"))
        self._compiled_decode_steps[loop_k] = compiled
        return compiled

    @staticmethod
    def _make_dynamic_eager_decode_step(model: LoopedOLMo2, loop_k: int) -> DynamicDecodeStepFn:
        def _dynamic_decode_step(
            cur_ids: torch.Tensor,
            attn_mask: torch.Tensor | None,
            pos_ids: torch.Tensor,
            kv_cache: PerLoopKVCache,
        ) -> torch.Tensor:
            out = model(
                input_ids=cur_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                num_loops=loop_k,
                kv_cache=kv_cache,
                use_cache=True,
                logits_to_keep=1,
            )
            return out.logits[:, -1, :].argmax(dim=-1)

        return _dynamic_decode_step

    def _get_compiled_dynamic_decode_step(
        self, model: LoopedOLMo2, loop_k: int
    ) -> DynamicDecodeStepFn:
        cached = self._compiled_dynamic_steps.get(loop_k)
        if cached is not None:
            return cached
        eager_fn = self._make_dynamic_eager_decode_step(model, loop_k)
        compiled = cast(
            DynamicDecodeStepFn,
            torch.compile(eager_fn, mode="default", dynamic=True),
        )
        self._compiled_dynamic_steps[loop_k] = compiled
        return compiled

    def _ensure_loaded(self) -> tuple[LoopedOLMo2, DecodeTokenizer]:
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer

        assert self.model_id_or_path is not None
        model_ref = str(self.model_id_or_path)
        tok_source = (
            str(self.tokenizer_id_or_path) if self.tokenizer_id_or_path is not None else model_ref
        )
        if self.tokenizer_id_or_path is None:
            candidate_dir = Path(model_ref)
            if candidate_dir.is_dir() and not (
                (candidate_dir / "tokenizer.json").exists()
                or (candidate_dir / "tokenizer_config.json").exists()
            ):
                tok_source = BASE_1B_ID

        tokenizer: Any = AutoTokenizer.from_pretrained(tok_source, revision=self.tokenizer_revision)
        model = LoopedOLMo2.from_pretrained(
            self.model_id_or_path,
            partition=self.partition,
            loop_gradient_checkpointing=False,
            torch_dtype=self._dtype,
            revision=self.revision,
            require_loop_stabilizers=self.require_loop_stabilizers,
        )
        model.to(device=self._device)
        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        return model, tokenizer

    def _finalize_outputs(
        self,
        *,
        bsz: int,
        prompt_lens: Sequence[int],
        generated_ids: Sequence[list[int]],
        finished_texts: Sequence[str | None],
        tokenizer: DecodeTokenizer,
        use_stop_sequences: bool,
    ) -> list[GenerationOutput]:
        outputs: list[GenerationOutput] = []
        for idx in range(bsz):
            final_text = finished_texts[idx]
            if final_text is None:
                decoded = str(tokenizer.decode(generated_ids[idx], skip_special_tokens=True))
                if use_stop_sequences:
                    _, decoded = check_stop_condition(
                        decoded,
                        stop_sequences=self.stop_sequences,
                        stop_on_final_answer_newline=self.stop_on_final_answer_newline,
                    )
                final_text = decoded
            outputs.append(
                GenerationOutput(
                    text=final_text,
                    prompt_tokens=prompt_lens[idx],
                    gen_tokens=len(generated_ids[idx]),
                    token_ids=tuple(generated_ids[idx]),
                )
            )
        return outputs

    def _generate_batch_eager(
        self,
        model: LoopedOLMo2,
        tokenizer: DecodeTokenizer,
        batch_prompt_ids: Sequence[list[int]],
        *,
        max_new_tokens: int,
        use_stop_sequences: bool,
        eos_token_ids: frozenset[int],
        pad_token_id: int,
        dynamic_decode_step_fn: DynamicDecodeStepFn | None = None,
    ) -> list[GenerationOutput]:
        """Run left-padded greedy decoding with static KV buffers, eviction & batched stop sync."""
        bsz = len(batch_prompt_ids)
        prompt_lens = [len(ids) for ids in batch_prompt_ids]
        max_prompt_len = max(prompt_lens)
        if max_prompt_len > self.max_context_tokens:
            raise ValueError(
                f"Prompt length {max_prompt_len} exceeds max_context_tokens="
                f"{self.max_context_tokens}."
            )

        if max_new_tokens <= 0:
            return [
                GenerationOutput(text="", prompt_tokens=plen, gen_tokens=0) for plen in prompt_lens
            ]

        per_item_token_budget = [
            min(max_new_tokens, self.max_context_tokens - plen) for plen in prompt_lens
        ]
        max_steps = max(per_item_token_budget, default=0)
        if max_steps <= 0:
            return [
                GenerationOutput(text="", prompt_tokens=plen, gen_tokens=0) for plen in prompt_lens
            ]

        device = self._device
        max_cache_len = max_prompt_len + max_steps
        generated_ids: list[list[int]] = [[] for _ in range(bsz)]
        finished_texts: list[str | None] = [None] * bsz
        active_slots: list[int] = [idx for idx in range(bsz) if per_item_token_budget[idx] > 0]
        for idx in range(bsz):
            if per_item_token_budget[idx] <= 0:
                finished_texts[idx] = ""

        has_left_pad = any(prompt_lens[slot] < max_prompt_len for slot in active_slots)
        self._release_reusable_cache()
        kv_cache = PerLoopKVCache(max_cache_len=max_cache_len, fixed_shape=False)
        use_dynamic_compiled = dynamic_decode_step_fn is not None
        step_fn = (
            dynamic_decode_step_fn
            if dynamic_decode_step_fn is not None
            else self._make_dynamic_eager_decode_step(model, self.loop_k)
        )

        with torch.inference_mode(), ExitStack() as cleanup:
            cleanup.callback(kv_cache.reset)
            prefill_ids = torch.full(
                (bsz, max_prompt_len), pad_token_id, dtype=torch.long, device=device
            )
            attn_mask_buf = torch.ones((bsz, max_cache_len), dtype=torch.long, device=device)
            for row_idx, ids in enumerate(batch_prompt_ids):
                seq_len = len(ids)
                start = max_prompt_len - seq_len
                prefill_ids[row_idx, start:] = torch.tensor(ids, dtype=torch.long, device=device)
                if start > 0:
                    attn_mask_buf[row_idx, :start] = 0
            pos_ids = (attn_mask_buf[:, :max_prompt_len].cumsum(dim=-1) - 1).clamp(min=0)
            last_pos = pos_ids[:, -1:].clone()

            if len(active_slots) < bsz:
                keep0 = torch.tensor(active_slots, dtype=torch.long, device=device)
                prefill_ids = prefill_ids.index_select(0, keep0)
                attn_mask_buf = attn_mask_buf.index_select(0, keep0)
                pos_ids = pos_ids.index_select(0, keep0)
                last_pos = last_pos.index_select(0, keep0)

            prefill_out = model(
                logits_to_keep=1,
                input_ids=prefill_ids,
                attention_mask=attn_mask_buf[:, :max_prompt_len],
                position_ids=pos_ids,
                num_loops=self.loop_k,
                kv_cache=kv_cache,
                use_cache=True,
            )
            next_tokens = prefill_out.logits[:, -1, :].argmax(dim=-1)
            del prefill_out

            decode_mask_buf = attn_mask_buf.bool()
            del attn_mask_buf
            if use_dynamic_compiled:
                kv_cache.mark_dynamic()

            pending_tokens: list[torch.Tensor] = []
            last_sync_step = -1
            min_active_budget = min(per_item_token_budget[slot] for slot in active_slots)

            for step in range(max_steps):
                pending_tokens.append(next_tokens)
                should_sync = (
                    (step - last_sync_step) >= self.stop_check_interval
                    or step + 1 >= max_steps
                    or step + 1 >= min_active_budget
                )
                if should_sync:
                    if len(pending_tokens) == 1:
                        token_chunks = [[int(tok)] for tok in pending_tokens[0].tolist()]
                    else:
                        token_chunks = torch.stack(pending_tokens, dim=1).tolist()
                    pending_tokens.clear()
                    last_sync_step = step

                    keep_local_indices: list[int] = []
                    next_active_slots: list[int] = []

                    for local_idx, slot in enumerate(active_slots):
                        finished = False
                        for tok_id_raw in token_chunks[local_idx]:
                            tok_id = int(tok_id_raw)
                            if tok_id in eos_token_ids:
                                finished_texts[slot] = str(
                                    tokenizer.decode(generated_ids[slot], skip_special_tokens=True)
                                )
                                finished = True
                                break

                            generated_ids[slot].append(tok_id)
                            if use_stop_sequences:
                                triggered, clipped = check_incremental_stop(
                                    generated_ids[slot],
                                    tokenizer,
                                    stop_sequences=self.stop_sequences,
                                    stop_on_final_answer_newline=self.stop_on_final_answer_newline,
                                    tail_window=self._stop_tail_window,
                                )
                                if triggered:
                                    assert clipped is not None
                                    finished_texts[slot] = clipped
                                    finished = True
                                    break

                            if len(generated_ids[slot]) >= per_item_token_budget[slot]:
                                finished_texts[slot] = str(
                                    tokenizer.decode(generated_ids[slot], skip_special_tokens=True)
                                )
                                finished = True
                                break

                        if not finished:
                            keep_local_indices.append(local_idx)
                            next_active_slots.append(slot)

                    if not keep_local_indices or step + 1 >= max_steps:
                        break

                    if len(keep_local_indices) < len(active_slots):
                        keep_tensor = torch.tensor(
                            keep_local_indices, dtype=torch.long, device=device
                        )
                        kv_cache.batch_select_indices(keep_tensor)
                        decode_mask_buf = decode_mask_buf.index_select(0, keep_tensor)
                        last_pos = last_pos.index_select(0, keep_tensor)
                        next_tokens = next_tokens.index_select(0, keep_tensor)
                        active_slots = next_active_slots
                        has_left_pad = any(
                            prompt_lens[slot] < max_prompt_len for slot in active_slots
                        )
                        min_active_budget = min(
                            per_item_token_budget[slot] for slot in active_slots
                        )

                cur_ids = next_tokens.unsqueeze(-1)
                cur_kv_len = max_prompt_len + step + 1
                last_pos = last_pos + 1
                step_attn_mask = decode_mask_buf[:, :cur_kv_len] if has_left_pad else None
                if use_dynamic_compiled:
                    _mark_dynamic_dim(cur_ids, 0)
                    _mark_dynamic_dim(last_pos, 0)
                    if step_attn_mask is not None:
                        _mark_dynamic_dim(step_attn_mask, 0)
                        _mark_dynamic_dim(step_attn_mask, 1)

                next_tokens = step_fn(cur_ids, step_attn_mask, last_pos, kv_cache)

        return self._finalize_outputs(
            bsz=bsz,
            prompt_lens=prompt_lens,
            generated_ids=generated_ids,
            finished_texts=finished_texts,
            tokenizer=tokenizer,
            use_stop_sequences=use_stop_sequences,
        )

    def _generate_batch_fixed_shape(
        self,
        model: LoopedOLMo2,
        tokenizer: DecodeTokenizer,
        batch_prompt_ids: Sequence[list[int]],
        *,
        max_new_tokens: int,
        use_stop_sequences: bool,
        eos_token_ids: frozenset[int],
        pad_token_id: int,
        decode_step_fn: DecodeStepFn | None = None,
        reuse_cache: bool = True,
    ) -> list[GenerationOutput]:
        """Run fixed-shape static-KV greedy decoding (compatible with CUDA-graph torch.compile)."""
        bsz = len(batch_prompt_ids)
        prompt_lens = [len(ids) for ids in batch_prompt_ids]
        max_prompt_len = max(prompt_lens)
        if max_prompt_len > self.max_context_tokens:
            raise ValueError(
                f"Prompt length {max_prompt_len} exceeds max_context_tokens="
                f"{self.max_context_tokens}."
            )

        if max_new_tokens <= 0:
            return [
                GenerationOutput(text="", prompt_tokens=plen, gen_tokens=0) for plen in prompt_lens
            ]

        per_item_token_budget = [
            min(max_new_tokens, self.max_context_tokens - plen) for plen in prompt_lens
        ]
        max_steps = max(per_item_token_budget, default=0)
        if max_steps <= 0:
            return [
                GenerationOutput(text="", prompt_tokens=plen, gen_tokens=0) for plen in prompt_lens
            ]

        device = self._device
        physical_len = max_prompt_len + max_steps
        max_cache_len = bucket_cache_len(physical_len, self.max_context_tokens)

        prefill_ids = torch.full(
            (bsz, max_prompt_len), pad_token_id, dtype=torch.long, device=device
        )
        attn_mask = torch.zeros((bsz, max_cache_len), dtype=torch.long, device=device)
        for row_idx, ids in enumerate(batch_prompt_ids):
            seq_len = len(ids)
            start = max_prompt_len - seq_len
            prefill_ids[row_idx, start:] = torch.tensor(ids, dtype=torch.long, device=device)
            attn_mask[row_idx, start:max_prompt_len] = 1
        pos_ids = (attn_mask[:, :max_prompt_len].cumsum(dim=-1) - 1).clamp(min=0)
        last_pos = pos_ids[:, -1:].clone()
        prefill_cache_pos = torch.arange(max_prompt_len, dtype=torch.long, device=device)

        generated_ids: list[list[int]] = [[] for _ in range(bsz)]
        finished_texts: list[str | None] = [None] * bsz
        active_slots: list[int] = [idx for idx in range(bsz) if per_item_token_budget[idx] > 0]
        for idx in range(bsz):
            if per_item_token_budget[idx] <= 0:
                finished_texts[idx] = ""

        step_fn = (
            decode_step_fn
            if decode_step_fn is not None
            else self._make_eager_decode_step(model, self.loop_k)
        )
        mark_step = getattr(torch.compiler, "cudagraph_mark_step_begin", None)

        with torch.inference_mode(), ExitStack() as cleanup:
            if reuse_cache:
                kv_cache = self._acquire_fixed_cache(
                    bsz=bsz,
                    max_cache_len=max_cache_len,
                    loop_k=self.loop_k,
                )
            else:
                kv_cache = PerLoopKVCache(max_cache_len=max_cache_len, fixed_shape=True)
                cleanup.callback(kv_cache.reset)

            prefill_out = model(
                logits_to_keep=1,
                input_ids=prefill_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                cache_position=prefill_cache_pos,
                num_loops=self.loop_k,
                kv_cache=kv_cache,
                use_cache=True,
            )
            next_tokens = prefill_out.logits[:, -1, :].argmax(dim=-1)
            del prefill_out

            cur_ids = torch.empty((bsz, 1), dtype=torch.long, device=device)
            cache_pos = torch.tensor([max_prompt_len - 1], dtype=torch.long, device=device)

            for step in range(max_steps):
                next_token_list = next_tokens.tolist()
                next_active_slots: list[int] = []

                for slot in active_slots:
                    tok_id = int(next_token_list[slot])
                    if tok_id in eos_token_ids:
                        finished_texts[slot] = str(
                            tokenizer.decode(generated_ids[slot], skip_special_tokens=True)
                        )
                        continue

                    generated_ids[slot].append(tok_id)
                    if use_stop_sequences:
                        triggered, clipped = check_incremental_stop(
                            generated_ids[slot],
                            tokenizer,
                            stop_sequences=self.stop_sequences,
                            stop_on_final_answer_newline=self.stop_on_final_answer_newline,
                            tail_window=self._stop_tail_window,
                        )
                        if triggered:
                            assert clipped is not None
                            finished_texts[slot] = clipped
                            continue

                    if len(generated_ids[slot]) >= per_item_token_budget[slot]:
                        finished_texts[slot] = str(
                            tokenizer.decode(generated_ids[slot], skip_special_tokens=True)
                        )
                        continue

                    next_active_slots.append(slot)

                active_slots = next_active_slots
                if not active_slots or step + 1 >= max_steps:
                    break

                cur_ids.copy_(next_tokens.unsqueeze(-1))
                last_pos.add_(1).clamp_(max=self.max_context_tokens - 1)
                cache_pos.add_(1)
                attn_mask[:, max_prompt_len + step] = 1

                if callable(mark_step):
                    mark_step()
                raw_next = step_fn(cur_ids, attn_mask, last_pos, cache_pos, kv_cache)
                next_tokens = raw_next.clone()

        return self._finalize_outputs(
            bsz=bsz,
            prompt_lens=prompt_lens,
            generated_ids=generated_ids,
            finished_texts=finished_texts,
            tokenizer=tokenizer,
            use_stop_sequences=use_stop_sequences,
        )

    def _generate_batch(
        self,
        model: LoopedOLMo2,
        tokenizer: DecodeTokenizer,
        batch_prompt_ids: Sequence[list[int]],
        *,
        max_new_tokens: int,
        use_stop_sequences: bool,
        eos_token_ids: frozenset[int],
        pad_token_id: int,
        allow_compiled: bool = False,
    ) -> list[GenerationOutput]:
        """Dispatch to compiled fixed-shape decode (CUDA opt-in) or eager static-KV decode."""
        if self.compile_decode and not self._compile_failed:
            if not self._can_use_compiled_decode():
                if not self._warned_cpu_compile:
                    print(
                        f"[eval] compile_decode=True requires CUDA; falling back to eager "
                        f"static-KV decode on {self._device.type}",
                        file=sys.stderr,
                    )
                    self._warned_cpu_compile = True
            elif allow_compiled and max_new_tokens > 0:
                prompt_lens = [len(ids) for ids in batch_prompt_ids]
                max_prompt_len = max(prompt_lens)
                if max_prompt_len <= self.max_context_tokens:
                    budgets = [
                        min(max_new_tokens, self.max_context_tokens - plen) for plen in prompt_lens
                    ]
                    max_steps = max(budgets, default=0)
                    if (
                        max_steps > 0
                        and all(budget > 0 for budget in budgets)
                        and max_prompt_len + max_steps <= self.max_context_tokens
                    ):
                        try:
                            step_fn = self._get_compiled_decode_step(model, self.loop_k)
                            return self._generate_batch_fixed_shape(
                                model,
                                tokenizer,
                                batch_prompt_ids,
                                max_new_tokens=max_new_tokens,
                                use_stop_sequences=use_stop_sequences,
                                eos_token_ids=eos_token_ids,
                                pad_token_id=pad_token_id,
                                decode_step_fn=step_fn,
                                reuse_cache=True,
                            )
                        except torch.cuda.OutOfMemoryError:
                            self._release_reusable_cache()
                            raise
                        except Exception as exc:
                            self._compile_failed = True
                            self._compiled_decode_steps.clear()
                            self._release_reusable_cache()
                            print(
                                f"[eval] compile_decode failed ({type(exc).__name__}: {exc}); "
                                "falling back to eager static-KV decode",
                                file=sys.stderr,
                            )

        if self.compile_dynamic and not self._compile_dynamic_failed:
            if not self._can_use_compiled_decode():
                if not self._warned_cpu_compile:
                    print(
                        f"[eval] compile_dynamic=True requires CUDA; falling back to eager "
                        f"static-KV decode on {self._device.type}",
                        file=sys.stderr,
                    )
                    self._warned_cpu_compile = True
            elif max_new_tokens > 0:
                try:
                    dynamic_step_fn = self._get_compiled_dynamic_decode_step(model, self.loop_k)
                    return self._generate_batch_eager(
                        model,
                        tokenizer,
                        batch_prompt_ids,
                        max_new_tokens=max_new_tokens,
                        use_stop_sequences=use_stop_sequences,
                        eos_token_ids=eos_token_ids,
                        pad_token_id=pad_token_id,
                        dynamic_decode_step_fn=dynamic_step_fn,
                    )
                except torch.cuda.OutOfMemoryError:
                    raise
                except Exception as exc:
                    self._compile_dynamic_failed = True
                    self._compiled_dynamic_steps.clear()
                    print(
                        f"[eval] compile_dynamic failed ({type(exc).__name__}: {exc}); "
                        "falling back to eager static-KV decode",
                        file=sys.stderr,
                    )

        return self._generate_batch_eager(
            model,
            tokenizer,
            batch_prompt_ids,
            max_new_tokens=max_new_tokens,
            use_stop_sequences=use_stop_sequences,
            eos_token_ids=eos_token_ids,
            pad_token_id=pad_token_id,
        )

    def _pack(self, model: LoopedOLMo2, lengths: list[int], max_new: int) -> int:
        cfg, part = model.config, model.partition
        slots = part.prelude_layers + self.loop_k * part.core_layers + part.coda_layers
        dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        heads = cfg.num_key_value_heads or cfg.num_attention_heads
        # Wrapper stabilizers remain fp32 even with a bf16 backbone.
        kv_size = next(model.base_model.parameters()).element_size()
        per_token = 2 * heads * dim * kv_size * slots
        bucket_size = (
            COMPILE_CACHE_BUCKET_SIZE if self.compile_decode and not self._compile_failed else None
        )
        cap = self.batch_size
        for n, length in enumerate(lengths, 1):
            needed = kv_batch_bytes(
                lengths[:n],
                self.max_context_tokens,
                max_new,
                per_token,
                bucket_size=bucket_size,
            )
            cap = min(cap, self._retry_caps.get((self.loop_k, length // 512), cap))
            if n > cap:
                return n - 1
            if self.kv_limit is not None and needed > self.kv_limit:
                if n == 1:
                    print(
                        f"[eval] singleton prompt={length} KV={needed} > budget={self.kv_limit}",
                        file=sys.stderr,
                    )
                return max(1, n - 1)
        return len(lengths)

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
        use_stop_sequences: bool = True,
    ) -> list[GenerationOutput]:
        """Run deterministic batched greedy generation across `prompts` at `self.loop_k`."""
        if temperature != 0.0:
            raise ValueError(
                f"LoopedPyTorchBackend supports strictly deterministic greedy decoding "
                f"(temperature=0.0), got temperature={temperature}."
            )
        if not prompts:
            return []

        model, tokenizer = self._ensure_loaded()
        was_training = model.training
        model.eval()
        eos_token_ids = _resolve_eos_token_ids(tokenizer, model)
        pad_token_id = _resolve_pad_token_id(tokenizer, model, eos_token_ids)

        encoded_prompts: list[list[int]] = []
        for idx, prompt in enumerate(prompts):
            ids = list(tokenizer.encode(prompt, add_special_tokens=False))
            if not ids:
                raise ValueError(f"Prompt at index {idx} tokenized to 0 tokens.")
            encoded_prompts.append(ids)

        # Sort by tokenized prompt length to minimize left-padding waste, then restore order.
        order = sorted(range(len(encoded_prompts)), key=lambda i: (len(encoded_prompts[i]), i))
        results: list[GenerationOutput | None] = [None] * len(encoded_prompts)

        start = 0
        cuda = self._device.type == "cuda"
        try:
            while start < len(order):
                window = order[start : start + self.batch_size]
                size = self._pack(model, [len(encoded_prompts[i]) for i in window], max_new_tokens)
                chunk_indices = window[:size]
                chunk_ids = [encoded_prompts[i] for i in chunk_indices]
                longest = len(chunk_ids[-1])
                full_packed_batch = size == self.batch_size or size < len(window)
                if cuda:
                    torch.cuda.reset_peak_memory_stats(self._device)
                began = time.monotonic()
                try:
                    chunk_outs = self._generate_batch(
                        model,
                        tokenizer,
                        chunk_ids,
                        max_new_tokens=max_new_tokens,
                        use_stop_sequences=use_stop_sequences,
                        eos_token_ids=eos_token_ids,
                        pad_token_id=pad_token_id,
                        allow_compiled=full_packed_batch,
                    )
                except torch.cuda.OutOfMemoryError:
                    chunk_outs = None
                elapsed = max(time.monotonic() - began, 1e-9)
                info = (
                    f"[eval] {self.model_id_or_path} k={self.loop_k} "
                    f"wave={start}:{start + size}/{len(order)} "
                    f"bsz={size} prompt={longest} max_new={max_new_tokens} elapsed={elapsed:.2f}s"
                )
                if cuda:
                    allocated = torch.cuda.max_memory_allocated(self._device) / 2**30
                    reserved = torch.cuda.max_memory_reserved(self._device) / 2**30
                    info += f" peak_allocated={allocated:.2f}GiB peak_reserved={reserved:.2f}GiB"
                if chunk_outs is None:
                    # The traceback must release the failed frame before allocator cleanup.
                    self._release_reusable_cache()
                    gc.collect()
                    torch.cuda.empty_cache()
                    if size == 1:
                        raise torch.cuda.OutOfMemoryError(
                            f"{info} singleton CUDA OOM; KV budget={self.kv_limit} bytes"
                        )
                    cap = size // 2
                    print(f"{info} CUDA OOM; retry cap={cap}", file=sys.stderr)
                    for ids in chunk_ids:
                        key = (self.loop_k, len(ids) // 512)
                        self._retry_caps[key] = min(cap, self._retry_caps.get(key, cap))
                    continue
                generated = sum(o.gen_tokens for o in chunk_outs)
                print(
                    f"{info} max_gen={max(o.gen_tokens for o in chunk_outs)} "
                    f"tokens/s={generated / elapsed:.1f}",
                    file=sys.stderr,
                )
                for orig_idx, out in zip(chunk_indices, chunk_outs, strict=True):
                    results[orig_idx] = out
                start += size
        finally:
            self._release_reusable_cache()
            if was_training:
                model.train()

        return [out for out in results if out is not None]

    def close(self) -> None:
        """Release owned model, compiled decode graphs, and tokenizer references."""
        self._compiled_decode_steps.clear()
        self._compiled_dynamic_steps.clear()
        self._release_reusable_cache()
        if not self._owns_model:
            return
        self._model = None
        self._tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@dataclass(frozen=True)
class ParityCheckReport:
    """Milestone 5 exit-gate report comparing PyTorch `k=1` vs matched `vLLM` predictions."""

    n_items: int
    pytorch_accuracy: float
    vllm_accuracy: float
    acc_diff_pp: float
    abs_acc_diff_pp: float
    exact_answer_agreement: float
    is_correct_agreement: float
    max_acc_diff_pp: float
    min_exact_agreement: float
    per_prompt_mode: dict[str, dict[str, Any]]
    per_benchmark: dict[str, dict[str, Any]]
    passed: bool
    missing_benchmarks: tuple[str, ...] = ()
    per_benchmark_agreement_passed: bool = True
    mcnemar_p: float = 1.0
    min_correct_agreement: float | None = None
    min_overall_correct_agreement: float | None = None
    min_mcnemar_p: float | None = None
    per_benchmark_acc_passed: bool = True
    mcnemar_passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_items": self.n_items,
            "pytorch_accuracy": self.pytorch_accuracy,
            "vllm_accuracy": self.vllm_accuracy,
            "acc_diff_pp": self.acc_diff_pp,
            "abs_acc_diff_pp": self.abs_acc_diff_pp,
            "exact_answer_agreement": self.exact_answer_agreement,
            "is_correct_agreement": self.is_correct_agreement,
            "mcnemar_p": self.mcnemar_p,
            "max_acc_diff_pp": self.max_acc_diff_pp,
            "min_exact_agreement": self.min_exact_agreement,
            "min_correct_agreement": self.min_correct_agreement,
            "min_overall_correct_agreement": self.min_overall_correct_agreement,
            "min_mcnemar_p": self.min_mcnemar_p,
            "per_prompt_mode": self.per_prompt_mode,
            "per_benchmark": self.per_benchmark,
            "missing_benchmarks": list(self.missing_benchmarks),
            "per_benchmark_agreement_passed": self.per_benchmark_agreement_passed,
            "per_benchmark_acc_passed": self.per_benchmark_acc_passed,
            "mcnemar_passed": self.mcnemar_passed,
            "passed": self.passed,
        }


def _series_mean(series: pl.Series) -> float:
    val = series.mean()
    return 0.0 if val is None else float(cast(float | int, val))


def _mcnemar_exact_p(pt_only: int, vllm_only: int) -> float:
    """Return exact two-sided binomial McNemar p-value on discordant correctness flips."""
    n = pt_only + vllm_only
    if n == 0:
        return 1.0
    k = min(pt_only, vllm_only)
    log_half = math.log(0.5) * n
    log_n_fact = math.lgamma(n + 1)
    tail = sum(
        math.exp(log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half)
        for i in range(k + 1)
    )
    return min(1.0, 2.0 * tail)


def _compute_parity_slice(
    joined: pl.DataFrame,
    *,
    max_acc_diff_pp: float,
    min_exact_agreement: float,
    min_correct_agreement: float | None = None,
    min_mcnemar_p: float | None = None,
) -> dict[str, Any]:
    n_items = joined.height
    pt_acc = _series_mean(joined["is_correct_pt"])
    vllm_acc = _series_mean(joined["is_correct_vllm"])
    acc_diff_pp = (pt_acc - vllm_acc) * 100.0
    abs_acc_diff_pp = abs(acc_diff_pp)
    exact_agree = _series_mean(joined["pred_extracted_pt"] == joined["pred_extracted_vllm"])
    correct_agree = _series_mean(joined["is_correct_pt"] == joined["is_correct_vllm"])
    pt_only = int(((joined["is_correct_pt"] == 1) & (joined["is_correct_vllm"] == 0)).sum())
    vllm_only = int(((joined["is_correct_pt"] == 0) & (joined["is_correct_vllm"] == 1)).sum())
    mcnemar_p = _mcnemar_exact_p(pt_only, vllm_only)
    passed = (
        abs_acc_diff_pp <= max_acc_diff_pp + 1e-12
        and exact_agree + 1e-12 >= min_exact_agreement
        and (min_correct_agreement is None or correct_agree + 1e-12 >= min_correct_agreement)
        and (min_mcnemar_p is None or mcnemar_p + 1e-12 >= min_mcnemar_p)
    )
    return {
        "n_items": n_items,
        "pytorch_accuracy": pt_acc,
        "vllm_accuracy": vllm_acc,
        "acc_diff_pp": acc_diff_pp,
        "abs_acc_diff_pp": abs_acc_diff_pp,
        "exact_answer_agreement": exact_agree,
        "is_correct_agreement": correct_agree,
        "pt_only_correct": pt_only,
        "vllm_only_correct": vllm_only,
        "mcnemar_p": mcnemar_p,
        "passed": passed,
    }


def verify_vllm_parity(
    pytorch_df: pl.DataFrame,
    vllm_df: pl.DataFrame,
    *,
    pytorch_model_id: str | None = None,
    vllm_model_id: str = BASE_1B_ID,
    max_acc_diff_pp: float = STAGE5_PARITY_MAX_ACC_DIFF_PP,
    min_exact_agreement: float = STAGE5_PARITY_MIN_EXACT_AGREEMENT,
    min_correct_agreement: float | None = None,
    min_overall_correct_agreement: float | None = None,
    min_mcnemar_p: float | None = None,
    enforce_per_benchmark_acc_diff: bool = False,
    required_benchmarks: Collection[str] | None = None,
) -> ParityCheckReport:
    """Verify Milestone 5 `M2 (k=1)` PyTorch parity against Stage 1/matched `vLLM` predictions.

    Requires BOTH overall and every evaluated `prompt_mode` slice to satisfy:
    - `abs(pytorch_acc - vllm_acc) <= max_acc_diff_pp` (default `1.0` percentage point),
    - `exact_answer_agreement >= min_exact_agreement` (default `0.97` single-tier; `0.90` two-tier),
    - optionally `is_correct_agreement >= min_overall_correct_agreement / min_correct_agreement`,
    - optionally two-sided exact McNemar `p >= min_mcnemar_p` (no directional engine bias).

    Every benchmark slice must meet the agreement thresholds (and accuracy diff when
    `enforce_per_benchmark_acc_diff=True`), and when `required_benchmarks` is given, each must
    be present in the PyTorch rows.
    """
    pt = pytorch_df.filter(pl.col("loop_k") == 1)
    if pytorch_model_id is not None:
        pt = pt.filter(pl.col("model_id") == pytorch_model_id)
    if pt.height == 0:
        raise ValueError("No k=1 rows found in pytorch_df for parity verification.")

    ref = vllm_df.filter((pl.col("model_id") == vllm_model_id) & (pl.col("loop_k") == 1))
    if ref.height == 0:
        raise ValueError(f"No k=1 rows found in vllm_df for model_id={vllm_model_id!r}.")

    key_cols = ["item_id", "prompt_mode"]
    if pt.unique(subset=key_cols).height != pt.height:
        raise ValueError(f"Duplicate {key_cols} keys in pytorch_df; filter to one model_id/seed.")
    if ref.unique(subset=key_cols).height != ref.height:
        raise ValueError(f"Duplicate {key_cols} keys in vllm_df for model_id={vllm_model_id!r}.")

    joined = pt.select(
        [
            "item_id",
            "prompt_mode",
            "benchmark",
            pl.col("pred_extracted").alias("pred_extracted_pt"),
            pl.col("is_correct").alias("is_correct_pt"),
        ]
    ).join(
        ref.select(
            [
                "item_id",
                "prompt_mode",
                pl.col("pred_extracted").alias("pred_extracted_vllm"),
                pl.col("is_correct").alias("is_correct_vllm"),
            ]
        ),
        on=key_cols,
        how="inner",
    )
    if joined.height == 0:
        raise ValueError(
            "Zero overlapping (item_id, prompt_mode) rows between pytorch_df and vllm_df."
        )
    if joined.height != pt.height:
        raise ValueError(
            f"Incomplete parity overlap: pytorch_df had {pt.height} rows, but only "
            f"{joined.height} matched vllm_df."
        )

    overall_min_correct = (
        min_overall_correct_agreement
        if min_overall_correct_agreement is not None
        else min_correct_agreement
    )
    overall = _compute_parity_slice(
        joined,
        max_acc_diff_pp=max_acc_diff_pp,
        min_exact_agreement=min_exact_agreement,
        min_correct_agreement=overall_min_correct,
        min_mcnemar_p=min_mcnemar_p,
    )

    per_prompt_mode: dict[str, dict[str, Any]] = {}
    for mode in sorted(joined["prompt_mode"].unique().to_list()):
        mode_df = joined.filter(pl.col("prompt_mode") == mode)
        per_prompt_mode[str(mode)] = _compute_parity_slice(
            mode_df,
            max_acc_diff_pp=max_acc_diff_pp,
            min_exact_agreement=min_exact_agreement,
            min_correct_agreement=min_correct_agreement,
            min_mcnemar_p=min_mcnemar_p,
        )

    per_benchmark: dict[str, dict[str, Any]] = {}
    for bench in sorted(joined["benchmark"].unique().to_list()):
        bench_df = joined.filter(pl.col("benchmark") == bench)
        per_benchmark[str(bench)] = _compute_parity_slice(
            bench_df,
            max_acc_diff_pp=max_acc_diff_pp,
            min_exact_agreement=min_exact_agreement,
            min_correct_agreement=min_correct_agreement,
            min_mcnemar_p=min_mcnemar_p,
        )

    missing = tuple(
        sorted(set(required_benchmarks or ()) - {str(b) for b in joined["benchmark"].unique()})
    )
    bench_agreement_ok = all(
        float(stats["exact_answer_agreement"]) + 1e-12 >= min_exact_agreement
        and (
            min_correct_agreement is None
            or float(stats["is_correct_agreement"]) + 1e-12 >= min_correct_agreement
        )
        for stats in per_benchmark.values()
    )
    bench_acc_ok = all(
        float(stats["abs_acc_diff_pp"]) <= max_acc_diff_pp + 1e-12
        for stats in per_benchmark.values()
    )
    mcnemar_ok = min_mcnemar_p is None or (
        float(overall["mcnemar_p"]) + 1e-12 >= min_mcnemar_p
        and all(
            float(stats["mcnemar_p"]) + 1e-12 >= min_mcnemar_p
            for stats in (*per_prompt_mode.values(), *per_benchmark.values())
        )
    )
    passed = (
        bool(overall["passed"])
        and all(bool(stats["passed"]) for stats in per_prompt_mode.values())
        and bench_agreement_ok
        and (bench_acc_ok if enforce_per_benchmark_acc_diff else True)
        and mcnemar_ok
        and not missing
    )
    return ParityCheckReport(
        n_items=int(overall["n_items"]),
        pytorch_accuracy=float(overall["pytorch_accuracy"]),
        vllm_accuracy=float(overall["vllm_accuracy"]),
        acc_diff_pp=float(overall["acc_diff_pp"]),
        abs_acc_diff_pp=float(overall["abs_acc_diff_pp"]),
        exact_answer_agreement=float(overall["exact_answer_agreement"]),
        is_correct_agreement=float(overall["is_correct_agreement"]),
        max_acc_diff_pp=max_acc_diff_pp,
        min_exact_agreement=min_exact_agreement,
        per_prompt_mode=per_prompt_mode,
        per_benchmark=per_benchmark,
        passed=passed,
        missing_benchmarks=missing,
        per_benchmark_agreement_passed=bench_agreement_ok,
        mcnemar_p=float(overall["mcnemar_p"]),
        min_correct_agreement=min_correct_agreement,
        min_overall_correct_agreement=overall_min_correct,
        min_mcnemar_p=min_mcnemar_p,
        per_benchmark_acc_passed=bench_acc_ok,
        mcnemar_passed=mcnemar_ok,
    )
