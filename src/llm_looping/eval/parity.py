"""Matched M2 reference, diagnostic manifest and full coverage checks."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, cast

import polars as pl
import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from llm_looping.config import (
    BASE_1B_ID,
    DEFAULT_SEED,
    LOCKED_STAGE5_BENCHMARKS,
    MAX_CONTEXT_TOKENS,
    MAX_NEW_TOKENS,
    STAGE5_GENERATION_SEMANTICS_VERSION,
    STAGE5_PARITY_HF_MAX_FIRST_LOGIT_ABS,
    STAGE5_PARITY_HF_MIN_EXACT_AGREEMENT,
    STAGE5_STOP_CHECK_INTERVAL,
)
from llm_looping.data.parsing import extract_final_answer, parse_valid_choices
from llm_looping.data.prompts import STOP_SEQUENCES
from llm_looping.eval.looped_backend import (
    DecodeTokenizer,
    LoopedPyTorchBackend,
    _resolve_eos_token_ids,
    check_stop_condition,
)
from llm_looping.eval.runner import (
    file_sha256,
    filter_locked_stage5_candidates,
    stage5_provenance_path,
)
from llm_looping.models.kv_cache import PerLoopKVCache
from llm_looping.models.looped_olmo2 import LoopedOLMo2
from llm_looping.models.probes import (
    ProbePrompt,
    run_loop_probes,
    select_stratified_probe_items,
)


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


def parity_inputs(
    candidates: Path,
    reference: Path,
    paths: list[Path],
    *,
    diagnostic: Path | None = None,
) -> dict[str, str]:
    inputs: list[Path] = [candidates, reference, stage5_provenance_path(reference)]
    if diagnostic is not None:
        inputs.append(diagnostic)
    if len(paths) != 2:
        raise ValueError("Expected one M2 shard per prompt mode")
    for path in sorted(paths, key=lambda p: p.name):
        inputs.extend([path, stage5_provenance_path(path)])
    result: dict[str, str] = {}
    for p in inputs:
        if p.name in result:
            raise ValueError(f"Duplicate parity input filename: {p.name}")
        result[p.name] = file_sha256(p)
    return result


def verify_hf_diagnostic(
    candidates: Path,
    reference: Path,
    diagnostic_path: Path,
    *,
    max_first_logit_abs: float = STAGE5_PARITY_HF_MAX_FIRST_LOGIT_ABS,
    min_hf_exact_agreement: float = STAGE5_PARITY_HF_MIN_EXACT_AGREEMENT,
) -> dict[str, Any]:
    """Validate Tier-1 native HF identity (`LoopedOLMo2(k=1)` vs `Olmo2ForCausalLM`)."""
    ref_meta = json.loads(stage5_provenance_path(reference).read_text(encoding="utf-8"))
    diag = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    expected_cand_sha = file_sha256(candidates)
    if diag.get("candidate_dataset_sha256") != expected_cand_sha:
        raise ValueError("HF diagnostic candidate_dataset_sha256 does not match candidates file")
    expected_revision = str(ref_meta["revision"])
    if diag.get("revision") != expected_revision:
        raise ValueError("HF diagnostic revision does not match vLLM reference revision")
    semantics_version = int(diag.get("generation_semantics_version", 1))
    if semantics_version != STAGE5_GENERATION_SEMANTICS_VERSION:
        raise ValueError(
            f"HF diagnostic generation_semantics_version={semantics_version} != "
            f"{STAGE5_GENERATION_SEMANTICS_VERSION}"
        )
    cases = diag.get("cases")
    if not isinstance(cases, list) or len(cases) != 300:
        raise ValueError(
            f"HF diagnostic must contain exactly 300 stratified cases; got "
            f"{len(cases) if isinstance(cases, list) else type(cases).__name__}"
        )
    counts: dict[tuple[str, str], int] = {}
    for case in cases:
        key = (str(case["benchmark"]), str(case["prompt_mode"]))
        counts[key] = counts.get(key, 0) + 1
    for bench in LOCKED_STAGE5_BENCHMARKS:
        for mode in ("0shot", "3shot"):
            if counts.get((bench, mode), 0) != 25:
                raise ValueError(
                    f"HF diagnostic missing stratified coverage for ({bench}, {mode}): "
                    f"got {counts.get((bench, mode), 0)}, expected 25"
                )
    observed_max_logit = max(float(case["first_logit_max_abs"]) for case in cases)
    hf_matches = sum(1 for case in cases if case["looped_answer"] == case["hf_answer"])
    hf_exact_agreement = hf_matches / len(cases)
    passed = (
        observed_max_logit <= max_first_logit_abs + 1e-12
        and hf_exact_agreement + 1e-12 >= min_hf_exact_agreement
    )
    return {
        "n_cases": len(cases),
        "revision": expected_revision,
        "source_commit": diag.get("source_commit"),
        "generation_semantics_version": semantics_version,
        "max_first_logit_abs": observed_max_logit,
        "max_first_logit_abs_limit": max_first_logit_abs,
        "hf_answer_matches": hf_matches,
        "hf_exact_agreement": hf_exact_agreement,
        "min_hf_exact_agreement": min_hf_exact_agreement,
        "passed": passed,
    }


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
    candidates: Path,
    reference: Path,
    paths: list[Path],
    pt: pl.DataFrame,
    ref: pl.DataFrame,
    *,
    diagnostic: Path | None = None,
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
    return parity_inputs(candidates, reference, paths, diagnostic=diagnostic)


def _clip(tokens: list[int], tokenizer: Any, eos: frozenset[int]) -> tuple[list[int], str]:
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
    *,
    reference_texts: dict[str, str] | None = None,
    compile_decode: bool = False,
    compile_dynamic: bool = False,
    stop_check_interval: int = STAGE5_STOP_CHECK_INTERVAL,
    backend: LoopedPyTorchBackend | None = None,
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
    active_backend = (
        backend
        if backend is not None
        else LoopedPyTorchBackend(
            model=model,
            tokenizer=tokenizer,
            batch_size=len(prompts) if compile_decode and prompts else None,
            compile_decode=compile_decode,
            compile_dynamic=compile_dynamic,
            stop_check_interval=stop_check_interval,
        )
    )
    outputs = active_backend.generate(prompts, max_new_tokens=limit)
    native: Any = model.base_model
    first = native(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits[
        :, -1
    ]
    padded = model(ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits[:, -1]
    gen_kwargs: dict[str, Any] = {
        "input_ids": ids,
        "attention_mask": mask,
        "do_sample": False,
        "max_new_tokens": limit,
        "pad_token_id": pad,
        "use_cache": True,
    }
    if isinstance(tokenizer, PreTrainedTokenizerBase):
        gen_kwargs["stop_strings"] = list(STOP_SEQUENCES)
        gen_kwargs["tokenizer"] = tokenizer
    generated = native.generate(**gen_kwargs)[:, width:].tolist()
    eos = _resolve_eos_token_ids(tokenizer, model)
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
        vllm, vllm_text = _clip(reference[prompt], tokenizer, eos)
        expected_vllm_text = reference_texts[prompt] if reference_texts is not None else vllm_text
        actual = list(out.token_ids)
        # vLLM with include_stop_str_in_output=False may omit the stop token(s) that
        # LoopedPyTorchBackend retains in `actual`; do not report a false divergence if
        # clipped text matches and `vllm` is an exact prefix of `actual`.
        vllm_text_match = out.text == expected_vllm_text
        if vllm_text_match and len(vllm) <= len(actual) and actual[: len(vllm)] == vllm:
            vllm_div = None
        else:
            vllm_div = _divergence(model, single, actual, vllm)
        details.append(
            {
                "first_logit_max_abs": float((first[i] - padded[i]).abs().max()),
                "padding_max_abs": float((unpadded - padded[i]).abs().max()),
                "cache_max_abs": float((step - full).abs().max()),
                "hf_text_match": out.text == hf_text,
                "vllm_text_match": vllm_text_match,
                "looped_text": out.text,
                "hf_text": hf_text,
                "hf_divergence": _divergence(model, single, actual, hf),
                "vllm_divergence": vllm_div,
                "generated": len(actual),
            }
        )
    return details


def hf_diagnostic(
    candidates: Path,
    reference: Path,
    *,
    compile_decode: bool = False,
    compile_dynamic: bool = False,
    stop_check_interval: int = STAGE5_STOP_CHECK_INTERVAL,
) -> dict[str, Any]:
    items, revision = validate_reference(candidates, reference, sample=True)
    predictions = pl.read_parquet(reference)
    validate_coverage(items, predictions)
    tokens = json.loads(stage5_provenance_path(reference).read_text())["sample_tokens"]
    tokenizer = AutoTokenizer.from_pretrained(BASE_1B_ID, revision=revision)
    model = LoopedOLMo2.from_pretrained(BASE_1B_ID, revision=revision, torch_dtype=torch.bfloat16)
    model.cuda().eval()
    device = next(model.parameters()).device
    # Exercise the actual cache planner on the longest TabFact wave, outside production shards.
    tabfact = pl.read_parquet(candidates).filter(pl.col("benchmark") == "tabfact")
    long_prompts = (
        tabfact.sort("tokens_fewshot_plain", descending=True)["prompt_fewshot_plain"]
        .head(32)
        .to_list()
    )
    backend = LoopedPyTorchBackend(
        model=model,
        tokenizer=cast(DecodeTokenizer, tokenizer),
        compile_decode=compile_decode,
        compile_dynamic=compile_dynamic,
        stop_check_interval=stop_check_interval,
    )
    try:
        stress_k: dict[str, dict[str, Any]] = {}
        for k in (1, 2, 3, 4):
            backend.set_loop_k(k)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.monotonic()
            outs = backend.generate(long_prompts, max_new_tokens=MAX_NEW_TOKENS)
            stress_k[f"k{k}"] = {
                "n_prompts": len(outs),
                "max_prompt_tokens": max(o.prompt_tokens for o in outs),
                "max_gen_tokens": max(o.gen_tokens for o in outs),
                "elapsed_s": round(time.monotonic() - t0, 2),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
            }
        # Also exercise Cell 7's right-padded activation probe path on longest TabFact 0-shot items.
        probe_rows = (
            tabfact.sort("tokens_0shot_plain", descending=True)
            .select(["item_id", "benchmark", "prompt_0shot_plain"])
            .head(16)
        )
        probe_prompts = [
            ProbePrompt(
                item_id=str(row["item_id"]),
                benchmark=str(row["benchmark"]),
                input_ids=list(
                    tokenizer.encode(str(row["prompt_0shot_plain"]), add_special_tokens=False)
                ),
            )
            for row in probe_rows.iter_rows(named=True)
        ]
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.monotonic()
        probe_df = run_loop_probes(
            model,
            probe_prompts,
            model_id="m2_stress",
            seed=DEFAULT_SEED,
            max_k=4,
            batch_size=8,
            pad_token_id=pad_id,
            output_parquet=None,
        )
        probe_stress = {
            "n_prompts": len(probe_prompts),
            "max_prompt_tokens": max(len(p.input_ids) for p in probe_prompts),
            "max_k": 4,
            "rows": probe_df.height,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
        }
        cases = (
            manifest(items)
            .join(items.select("item_id", "answer_type", "valid_choices"), on="item_id")
            .join(
                predictions.select("item_id", "prompt_mode", "pred_raw", "pred_extracted"),
                on=["item_id", "prompt_mode"],
            )
            .sort(pl.col("prompt").str.len_chars())
        )
        ref_texts = {
            str(r["prompt"]): str(r["pred_raw"])
            for r in cases.select(["prompt", "pred_raw"]).iter_rows(named=True)
        }
        backend.set_loop_k(1, batch_size=8)
        rows = []
        for group in cases.iter_slices(8):
            batch = compare_hf_batch(
                model,
                tokenizer,
                group["prompt"].to_list(),
                tokens,
                MAX_NEW_TOKENS,
                reference_texts=ref_texts,
                compile_decode=compile_decode,
                compile_dynamic=compile_dynamic,
                stop_check_interval=stop_check_interval,
                backend=backend,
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
    finally:
        backend.close()
    return {
        "revision": revision,
        "source_commit": os.getenv("LLM_LOOPING_SOURCE_COMMIT"),
        "generation_semantics_version": STAGE5_GENERATION_SEMANTICS_VERSION,
        "compile_decode": compile_decode,
        "compile_dynamic": compile_dynamic,
        "stop_check_interval": stop_check_interval,
        "candidate_dataset_sha256": file_sha256(candidates),
        "sample_sha256": file_sha256(reference),
        "stress_k": stress_k,
        "probe_stress": probe_stress,
        "cases": rows,
        "hf_text_matches": sum(r["hf_text_match"] for r in rows),
        "vllm_text_matches": sum(r["vllm_text_match"] for r in rows),
        "hf_answer_matches": sum(r["looped_answer"] == r["hf_answer"] for r in rows),
        "vllm_answer_matches": sum(r["looped_answer"] == r["vllm_answer"] for r in rows),
        "hf_token_matches": sum(r["hf_divergence"] is None for r in rows),
        "vllm_token_matches": sum(r["vllm_divergence"] is None for r in rows),
    }
