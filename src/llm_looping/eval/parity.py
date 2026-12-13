"""Matched M2 reference, diagnostic manifest and full coverage checks."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, cast

import polars as pl
import torch
from transformers import AutoTokenizer

from llm_looping.config import (
    BASE_1B_ID,
    DEFAULT_SEED,
    LOCKED_STAGE5_BENCHMARKS,
    MAX_CONTEXT_TOKENS,
    MAX_NEW_TOKENS,
    STAGE5_GENERATION_SEMANTICS_VERSION,
)
from llm_looping.data.parsing import extract_final_answer, parse_valid_choices
from llm_looping.data.prompts import STOP_SEQUENCES
from llm_looping.eval.looped_backend import (
    DecodeTokenizer,
    LoopedPyTorchBackend,
    check_stop_condition,
)
from llm_looping.eval.runner import (
    file_sha256,
    filter_locked_stage5_candidates,
    stage5_provenance_path,
)
from llm_looping.models.kv_cache import PerLoopKVCache
from llm_looping.models.looped_olmo2 import LoopedOLMo2
from llm_looping.models.probes import select_stratified_probe_items


def diagnostic_items(candidates: Path) -> pl.DataFrame:
    sample = select_stratified_probe_items(candidates)
    # Include the longest prompt in each mode, even if they are different items.
    table = pl.read_parquet(candidates).filter(pl.col("benchmark") == "tabfact")
    longest = pl.concat(
        [
            table.sort([column, "item_id"], descending=[True, False]).head(1)
            for column in ("tokens_fewshot_plain", "tokens_0shot_plain")
        ]
    )
    tables = pl.concat([longest, sample.filter(pl.col("benchmark") == "tabfact")])
    result = pl.concat(
        [
            sample.filter(pl.col("benchmark") != "tabfact"),
            tables.unique("item_id", maintain_order=True).head(25),
        ]
    )
    if result.height != 150 or result.group_by("benchmark").len()["len"].min() != 25:
        raise ValueError("Expected 25 diagnostic items per locked benchmark")
    return result.sort(["benchmark", "item_id"])


def manifest(items: pl.DataFrame) -> pl.DataFrame:
    return pl.concat(
        [
            items.select(
                "item_id",
                "benchmark",
                "subtask",
                "y_true",
                mode.alias("prompt_mode"),
                pl.col(f"prompt_{name}_plain").alias("prompt"),
            )
            for name, mode in (("0shot", pl.lit("0shot")), ("fewshot", pl.col("fewshot_mode")))
        ]
    ).sort(["prompt_mode", "item_id"])


def validate_coverage(items: pl.DataFrame, predictions: pl.DataFrame) -> None:
    keys = ["item_id", "prompt_mode", "benchmark", "subtask", "y_true"]
    expected = manifest(items).select(keys)
    if (
        predictions.height != expected.height
        or predictions.unique(["item_id", "prompt_mode"]).height != expected.height
        or expected.join(predictions, on=keys, how="anti").height
        or set(predictions["seed"]) != {DEFAULT_SEED}
        or set(predictions["loop_k"]) != {1}
    ):
        raise ValueError(f"Expected exactly {expected.height} unique matched M2 item/mode rows")


def prompt_digest(items: pl.DataFrame, tokenizer: Any) -> str:
    digest = hashlib.sha256()
    for prompt in manifest(items)["prompt"]:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) + MAX_NEW_TOKENS > MAX_CONTEXT_TOKENS:
            raise ValueError("Prompt plus generation allowance exceeds locked context")
        digest.update(json.dumps(ids).encode())
    return digest.hexdigest()


def parity_inputs(candidates: Path, reference: Path, paths: list[Path]) -> dict[str, str]:
    inputs = [candidates, reference, stage5_provenance_path(reference)]
    if len(paths) != 2:
        raise ValueError("Expected one M2 shard per prompt mode")
    for path in paths:
        inputs.extend([path, stage5_provenance_path(path)])
    return {str(p): file_sha256(p) for p in inputs}


def validate_reference(
    candidates: Path, reference: Path, *, sample: bool
) -> tuple[pl.DataFrame, str]:
    metadata = json.loads(stage5_provenance_path(reference).read_text())
    if (
        metadata["candidate_dataset_sha256"] != file_sha256(candidates)
        or metadata["reference_sha256"] != file_sha256(reference)
        or metadata["sample"] != sample
        or metadata["model_id"] != BASE_1B_ID
        or metadata["max_new_tokens"] != MAX_NEW_TOKENS
        or metadata["stop_sequences"] != list(STOP_SEQUENCES)
    ):
        raise ValueError("Mismatched reference settings, candidates or prediction file")
    items = (
        diagnostic_items(candidates)
        if sample
        else filter_locked_stage5_candidates(pl.read_parquet(candidates))
    )
    if not sample and (
        items.height != 5811 or set(items["benchmark"]) != set(LOCKED_STAGE5_BENCHMARKS)
    ):
        raise ValueError("Expected 5,811 locked candidates across six benchmarks")
    revision = str(metadata["revision"])
    tokenizer = AutoTokenizer.from_pretrained(BASE_1B_ID, revision=revision)
    if prompt_digest(items, tokenizer) != metadata["prompt_ids_sha256"]:
        raise ValueError("Prompt token IDs differ from vLLM reference")
    return items, revision


def validate_full_run(
    candidates: Path, reference: Path, paths: list[Path], pt: pl.DataFrame, ref: pl.DataFrame
) -> dict[str, str]:
    items, revision = validate_reference(candidates, reference, sample=False)
    for path in paths:
        saved = json.loads(stage5_provenance_path(path).read_text())["compatibility"]
        required = {
            "checkpoint_path": BASE_1B_ID,
            "seed": DEFAULT_SEED,
            "model_id": "m2",
            "loop_k": 1,
            "locked_only": True,
            "checkpoint_fingerprint": revision,
            "tokenizer": BASE_1B_ID,
            "tokenizer_fingerprint": revision,
            "candidate_dataset_sha256": file_sha256(candidates),
            "inference_dtype": "torch.bfloat16",
            "stop_on_final_answer_newline": False,
            "max_new_tokens": MAX_NEW_TOKENS,
            "stop_sequences": list(STOP_SEQUENCES),
            "generation_semantics_version": STAGE5_GENERATION_SEMANTICS_VERSION,
        }
        if any(saved.get(key) != value for key, value in required.items()):
            raise ValueError(f"Incompatible M2 shard: {path}")
    validate_coverage(items, pt)
    validate_coverage(items, ref)
    return parity_inputs(candidates, reference, paths)


def _clip(tokens: list[int], tokenizer: Any, eos: set[int]) -> tuple[list[int], str]:
    """Apply the same first stop/EOS boundary to native HF and vLLM token streams."""
    for n, tok in enumerate(tokens):
        if tok in eos:
            tokens = tokens[:n]
            break
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    stopped, clipped = check_stop_condition(
        text, stop_sequences=STOP_SEQUENCES, stop_on_final_answer_newline=False
    )
    if stopped:
        for end in range(1, len(tokens) + 1):
            hit, cut = check_stop_condition(
                tokenizer.decode(tokens[:end], skip_special_tokens=True),
                stop_sequences=STOP_SEQUENCES,
                stop_on_final_answer_newline=False,
            )
            if hit:
                return tokens[:end], cut
    return tokens, clipped


def _divergence(
    model: LoopedOLMo2, ids: torch.Tensor, actual: list[int], other: list[int]
) -> dict[str, Any] | None:
    if actual == other:
        return None
    first = next(
        (i for i, (a, b) in enumerate(zip(actual, other, strict=False)) if a != b),
        min(len(actual), len(other)),
    )
    prefix = torch.cat([ids, ids.new_tensor([actual[:first]])], dim=1)
    scores = model(prefix, logits_to_keep=1).logits[0, -1].float().topk(2)
    return {
        "index": first,
        "looped": actual[first : first + 1],
        "other": other[first : first + 1],
        "replay_top2": scores.indices.tolist(),
        "replay_margin": float(scores.values.diff().abs().item()),
    }


@torch.inference_mode()
def compare_hf_batch(
    model: LoopedOLMo2,
    tokenizer: Any,
    prompts: list[str],
    reference: dict[str, list[int]],
    limit: int,
) -> list[dict[str, Any]]:
    """Compare native, cached and padded paths without retaining full vocabulary traces."""
    device = next(model.parameters()).device
    encoded = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    width = max(map(len, encoded))
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    ids = torch.full((len(prompts), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(encoded):
        ids[i, -len(row) :] = ids.new_tensor(row)
        mask[i, -len(row) :] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    backend = LoopedPyTorchBackend(model=model, tokenizer=tokenizer)
    outputs = backend.generate(prompts, max_new_tokens=limit)
    native: Any = model.base_model
    first = native(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits[
        :, -1
    ]
    padded = model(ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits[:, -1]
    generated = native.generate(
        input_ids=ids,
        attention_mask=mask,
        do_sample=False,
        max_new_tokens=limit,
        pad_token_id=pad,
        use_cache=True,
    )[:, width:].tolist()
    eos = {tokenizer.eos_token_id, model.config.eos_token_id}
    details = []
    for i, (prompt, out) in enumerate(zip(prompts, outputs, strict=True)):
        single = ids[i : i + 1, -len(encoded[i]) :]
        cache = PerLoopKVCache()
        unpadded = model(single, use_cache=True, kv_cache=cache, logits_to_keep=1).logits[:, -1]
        token = unpadded.argmax(-1, keepdim=True)
        step = model(token, use_cache=True, kv_cache=cache, logits_to_keep=1).logits
        cache.reset()
        full = model(torch.cat([single, token], dim=1), logits_to_keep=1).logits
        hf, hf_text = _clip(generated[i], tokenizer, eos)
        vllm, _ = _clip(reference[prompt], tokenizer, eos)
        actual = list(out.token_ids)
        details.append(
            {
                "first_logit_max_abs": float((first[i] - padded[i]).abs().max()),
                "padding_max_abs": float((unpadded - padded[i]).abs().max()),
                "cache_max_abs": float((step - full).abs().max()),
                "hf_text_match": out.text == hf_text,
                "looped_text": out.text,
                "hf_text": hf_text,
                "hf_divergence": _divergence(model, single, actual, hf),
                "vllm_divergence": _divergence(model, single, actual, vllm),
                "generated": len(actual),
            }
        )
    return details


def hf_diagnostic(candidates: Path, reference: Path) -> dict[str, Any]:
    items, revision = validate_reference(candidates, reference, sample=True)
    predictions = pl.read_parquet(reference)
    validate_coverage(items, predictions)
    tokens = json.loads(stage5_provenance_path(reference).read_text())["sample_tokens"]
    tokenizer = AutoTokenizer.from_pretrained(BASE_1B_ID, revision=revision)
    model = LoopedOLMo2.from_pretrained(BASE_1B_ID, revision=revision, torch_dtype=torch.bfloat16)
    model.cuda().eval()
    # Exercise the actual cache planner on the longest TabFact wave, outside production shards.
    long_prompts = (
        pl.read_parquet(candidates)
        .filter(pl.col("benchmark") == "tabfact")
        .sort("tokens_fewshot_plain", descending=True)["prompt_fewshot_plain"]
        .head(32)
    )
    backend = LoopedPyTorchBackend(model=model, tokenizer=cast(DecodeTokenizer, tokenizer))
    for k in (1, 2, 3, 4):
        backend.set_loop_k(k)
        backend.generate(long_prompts.to_list(), max_new_tokens=MAX_NEW_TOKENS)
    cases = (
        manifest(items)
        .join(items.select("item_id", "answer_type", "valid_choices"), on="item_id")
        .join(
            predictions.select("item_id", "prompt_mode", "pred_extracted"),
            on=["item_id", "prompt_mode"],
        )
        .sort(pl.col("prompt").str.len_chars())
    )
    rows = []
    for group in cases.iter_slices(8):
        batch = compare_hf_batch(
            model, tokenizer, group["prompt"].to_list(), tokens, MAX_NEW_TOKENS
        )
        for item, report in zip(group.iter_rows(named=True), batch, strict=True):
            for engine in ("looped", "hf"):
                report[f"{engine}_answer"] = extract_final_answer(
                    report.pop(f"{engine}_text"),
                    item["answer_type"],
                    valid_choices=parse_valid_choices(item["valid_choices"]),
                )
            rows.append(
                {
                    "item_id": item["item_id"],
                    "benchmark": item["benchmark"],
                    "prompt_mode": item["prompt_mode"],
                    "vllm_answer": item["pred_extracted"],
                    **report,
                }
            )
        print(f"HF diagnostics {len(rows)}/{cases.height}", flush=True)
    return {
        "revision": revision,
        "source_commit": os.getenv("LLM_LOOPING_SOURCE_COMMIT"),
        "candidate_dataset_sha256": file_sha256(candidates),
        "sample_sha256": file_sha256(reference),
        "cases": rows,
        "hf_text_matches": sum(r["hf_text_match"] for r in rows),
        "hf_answer_matches": sum(r["looped_answer"] == r["hf_answer"] for r in rows),
        "vllm_answer_matches": sum(r["looped_answer"] == r["vllm_answer"] for r in rows),
        "hf_token_matches": sum(r["hf_divergence"] is None for r in rows),
        "vllm_token_matches": sum(r["vllm_divergence"] is None for r in rows),
    }
