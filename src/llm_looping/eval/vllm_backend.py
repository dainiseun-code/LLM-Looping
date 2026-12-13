"""Lazy-imported vLLM backend for deterministic greedy generation (M1 13B, 7B, Step 1)."""

from __future__ import annotations

import gc
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from llm_looping.config import MAX_CONTEXT_TOKENS, MAX_NEW_TOKENS, TEMPERATURE
from llm_looping.data.prompts import STOP_SEQUENCES


@dataclass(frozen=True)
class GenerationOutput:
    """Single prompt generation output with exact token counts."""

    text: str
    prompt_tokens: int
    gen_tokens: int
    token_ids: tuple[int, ...] = field(default=(), compare=False, repr=False)


class GenerationBackend(Protocol):
    """Protocol implemented by generation backends (vLLM, PyTorch, and test fakes)."""

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
        use_stop_sequences: bool = True,
    ) -> list[GenerationOutput]: ...

    def close(self) -> None: ...


class SamplingGenerationBackend(Protocol):
    """Generation backend protocol supporting stochastic top_p / seed for depth-3 retries."""

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
        top_p: float = 1.0,
        seed: int | None = None,
        use_stop_sequences: bool = True,
    ) -> list[GenerationOutput]: ...

    def close(self) -> None: ...


class _VLLMCompletionOutput(Protocol):
    text: str
    token_ids: Sequence[int] | None


class _VLLMRequestOutput(Protocol):
    prompt_token_ids: Sequence[int] | None
    outputs: Sequence[_VLLMCompletionOutput]


class _VLLMEngine(Protocol):
    def generate(
        self,
        prompts: list[str],
        sampling_params: Any,
    ) -> Sequence[_VLLMRequestOutput]: ...


class VLLMBackend:
    """Thin wrapper around vLLM's offline batch LLM engine (lazy-imported for Mac safety)."""

    def __init__(
        self,
        model_id: str,
        *,
        dtype: str = "bfloat16",
        max_model_len: int = MAX_CONTEXT_TOKENS,
        enable_prefix_caching: bool = True,
        gpu_memory_utilization: float = 0.90,
        tensor_parallel_size: int = 1,
    ) -> None:
        self.model_id = model_id
        self.dtype = dtype
        self.max_model_len = max_model_len
        self.enable_prefix_caching = enable_prefix_caching
        self.gpu_memory_utilization = gpu_memory_utilization
        self.tensor_parallel_size = tensor_parallel_size
        self._llm: _VLLMEngine | None = None

    def _ensure_loaded(self) -> _VLLMEngine:
        if self._llm is None:
            from vllm import LLM

            engine: _VLLMEngine = LLM(
                model=self.model_id,
                dtype=self.dtype,
                max_model_len=self.max_model_len,
                enable_prefix_caching=self.enable_prefix_caching,
                gpu_memory_utilization=self.gpu_memory_utilization,
                tensor_parallel_size=self.tensor_parallel_size,
            )
            self._llm = engine
        return self._llm

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
        top_p: float = 1.0,
        seed: int | None = None,
        use_stop_sequences: bool = True,
    ) -> list[GenerationOutput]:
        """Run batched generation over `prompts` (greedy when `temperature == 0.0`)."""
        from vllm import SamplingParams

        llm = self._ensure_loaded()
        stop = STOP_SEQUENCES if use_stop_sequences else None
        eff_top_p = 1.0 if temperature == 0.0 else top_p
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=eff_top_p,
            max_tokens=max_new_tokens,
            stop=stop,
            seed=seed,
        )
        raw_outputs = llm.generate(list(prompts), sampling_params)
        results: list[GenerationOutput] = []
        for req_out in raw_outputs:
            prompt_toks = len(req_out.prompt_token_ids) if req_out.prompt_token_ids else 0
            cand = req_out.outputs[0]
            gen_toks = len(cand.token_ids) if cand.token_ids else 0
            results.append(
                GenerationOutput(
                    text=cand.text,
                    prompt_tokens=prompt_toks,
                    gen_tokens=gen_toks,
                )
            )
        return results

    def close(self) -> None:
        """Release vLLM engine references and CUDA cache cleanly."""
        if self._llm is None:
            return
        engine_obj: Any = self._llm
        llm_engine = getattr(engine_obj, "llm_engine", None)
        engine_core = getattr(llm_engine, "engine_core", None)
        shutdown = getattr(engine_core, "shutdown", None)
        if callable(shutdown):
            shutdown()
        self._llm = None
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel

            destroy_model_parallel()
        except ImportError:
            pass
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
