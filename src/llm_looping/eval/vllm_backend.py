"""Lazy-imported vLLM backend for deterministic greedy generation (M1 13B, 7B, Step 1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from llm_looping.config import MAX_CONTEXT_TOKENS, MAX_NEW_TOKENS, TEMPERATURE
from llm_looping.data.prompts import STOP_SEQUENCES


@dataclass(frozen=True)
class GenerationOutput:
    """Single prompt generation output with exact token counts."""

    text: str
    prompt_tokens: int
    gen_tokens: int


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
        self._llm: object | None = None

    def _ensure_loaded(self) -> object:
        if self._llm is None:
            from vllm import LLM

            self._llm = LLM(
                model=self.model_id,
                dtype=self.dtype,
                max_model_len=self.max_model_len,
                enable_prefix_caching=self.enable_prefix_caching,
                gpu_memory_utilization=self.gpu_memory_utilization,
                tensor_parallel_size=self.tensor_parallel_size,
            )
        return self._llm

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
        use_stop_sequences: bool = True,
    ) -> list[GenerationOutput]:
        """Run batched deterministic greedy generation over `prompts`."""
        from vllm import SamplingParams

        llm = self._ensure_loaded()
        stop = STOP_SEQUENCES if use_stop_sequences else None
        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_new_tokens,
            stop=stop,
        )
        raw_outputs = llm.generate(list(prompts), sampling_params)  # type: ignore[attr-defined]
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
