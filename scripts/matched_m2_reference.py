"""Run only in a separate vLLM runtime. No historical Stage 1 output is updated."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import polars as pl
from transformers import AutoTokenizer

from llm_looping.config import BASE_1B_ID, DEFAULT_SEED, MAX_CONTEXT_TOKENS, MAX_NEW_TOKENS
from llm_looping.data.cot_gen import atomic_write_json
from llm_looping.data.prompts import STOP_SEQUENCES
from llm_looping.eval.parity import diagnostic_items, prompt_digest, validate_coverage
from llm_looping.eval.runner import (
    file_sha256,
    filter_locked_stage5_candidates,
    resolve_artifact,
    run_stage1_baseline_eval,
    stage5_provenance_path,
)
from llm_looping.eval.vllm_backend import GenerationOutput


class MatchedReference:
    def __init__(self, revision: str, sample: bool) -> None:
        from vllm import LLM

        self.tokenizer = AutoTokenizer.from_pretrained(BASE_1B_ID, revision=revision)
        self.engine = LLM(
            model=BASE_1B_ID,
            revision=revision,
            tokenizer_revision=revision,
            dtype="bfloat16",
            max_model_len=MAX_CONTEXT_TOKENS,
            seed=DEFAULT_SEED,
            generation_config="vllm",
        )
        self.sample = sample
        self.tokens: dict[str, list[int]] = {}

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = 0.0,
        use_stop_sequences: bool = True,
    ) -> list[GenerationOutput]:
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=temperature,
            max_tokens=max_new_tokens,
            stop=list(STOP_SEQUENCES) if use_stop_sequences else None,
        )
        inputs: list[Any] = [
            {"prompt_token_ids": self.tokenizer.encode(p, add_special_tokens=False)}
            for p in prompts
        ]
        results = []
        for p, request, response in zip(
            prompts, inputs, self.engine.generate(inputs, params), strict=True
        ):
            if list(response.prompt_token_ids or []) != request["prompt_token_ids"]:
                raise ValueError("vLLM changed prompt tokens")
            out = response.outputs[0]
            if self.sample:
                self.tokens[p] = list(out.token_ids)
            results.append(
                GenerationOutput(out.text, len(request["prompt_token_ids"]), len(out.token_ids))
            )
        return results

    def close(self) -> None:
        del self.engine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drive-root", type=Path, default=Path("/content/drive/MyDrive/llm-looping")
    )
    parser.add_argument("--full", action="store_true", help="Generate both complete locked modes")
    args = parser.parse_args()
    candidates = args.drive_root / "data/stage1_candidates/stage1_candidate_items.parquet"
    directory = args.drive_root / "results/parity"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ("m2_vllm_matched_1024.parquet" if args.full else "m2_vllm_sample.parquet")
    items = (
        filter_locked_stage5_candidates(pl.read_parquet(candidates))
        if args.full
        else diagnostic_items(candidates)
    )
    if args.full:
        report = json.loads((directory / "m2_hf_diagnostic.json").read_text())
        if (
            report["candidate_dataset_sha256"] != file_sha256(candidates)
            or report["sample_sha256"] != file_sha256(directory / "m2_vllm_sample.parquet")
            or len(report["cases"]) != 300
        ):
            raise ValueError("Stale or incomplete diagnostic; rerun Notebook 04 Cell 2A")
        revision = report["revision"]
    else:
        _, revision = resolve_artifact(BASE_1B_ID)
    if not isinstance(revision, str):
        raise ValueError("Expected a Hub revision")
    backend = MatchedReference(revision, not args.full)
    with TemporaryDirectory() as temp:
        source = Path(temp) / "items.parquet"
        items.write_parquet(source)
        frames = [
            run_stage1_baseline_eval(
                candidates_parquet=source,
                output_parquet=Path(temp) / f"{mode}.parquet",
                model_id=BASE_1B_ID,
                prompt_mode=mode,
                backend=backend,
                wave_size=256,
            )
            for mode in ("fewshot", "0shot")
        ]
    predictions = pl.concat(frames)
    validate_coverage(items, predictions)
    tmp = target.with_suffix(".tmp")
    predictions.write_parquet(tmp)
    tmp.replace(target)
    atomic_write_json(
        {
            "candidate_dataset_sha256": file_sha256(candidates),
            "reference_sha256": file_sha256(target),
            "sample": not args.full,
            "model_id": BASE_1B_ID,
            "revision": revision,
            "max_new_tokens": MAX_NEW_TOKENS,
            "stop_sequences": list(STOP_SEQUENCES),
            "prompt_ids_sha256": prompt_digest(items, backend.tokenizer),
            "sample_tokens": backend.tokens,
        },
        stage5_provenance_path(target),
    )
    backend.close()
    print(f"Saved {predictions.height} rows: {target}")


if __name__ == "__main__":
    main()
