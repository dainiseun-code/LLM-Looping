"""Modal cloud runner for Stage 2 M1 (32B) offline CoT distillation & M4 neutral matching.

Runs `llm_looping.data.cot_gen.generate_stage2_cot` on a single 80 GB+ Modal GPU
(`H100` -> `A100-80GB` fallback) with chunked, resumable Volume v2 commits after every
1,000-item BoardgameQA / 2,000-item TabFact chunk, followed by a CPU-only Modal task for
`HuggingFaceFW/fineweb-edu` `sample-10BT` `(P_j + C_j)` matching and 13-gram decontamination.

Note: Top-level imports use only stdlib + `modal` so this script works with a globally
installed `modal` CLI (outside the repo `.venv`).

Usage:
    modal run scripts/modal_stage2_cot.py --smoke           # ~2-3 min isolated end-to-end check
    modal run --detach scripts/modal_stage2_cot.py          # full Stage 2 run (~1.5-3h)
    modal run --detach scripts/modal_stage2_cot.py --skip-cot
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
LOCAL_CANDIDATES = REPO_ROOT / "artifacts" / "stage1_candidates" / "stage1_candidate_items.parquet"
LOCAL_STAGE2_COT_DIR = REPO_ROOT / "artifacts" / "stage2_cot"
LOCAL_STAGE2_NEUTRAL_DIR = REPO_ROOT / "artifacts" / "stage2_neutral"
LOCAL_SMOKE_ROOT = REPO_ROOT / "artifacts" / "stage2_smoke"

DEFAULT_MODEL_ID = "allenai/OLMo-2-0325-32B-Instruct"
SEED = 42
REMOTE_CANDIDATES_REL = "inputs/stage1_candidate_items.parquet"
REMOTE_COT_DIR_REL = "stage2_cot"
REMOTE_NEUTRAL_DIR_REL = "stage2_neutral"
REMOTE_SMOKE_COT_REL = "stage2_smoke/cot"
REMOTE_SMOKE_NEUTRAL_REL = "stage2_smoke/neutral"

RESULTS_VOL_NAME = "llm-looping-results"
HF_CACHE_VOL_NAME = "llm-looping-hf-cache"
VLLM_CACHE_VOL_NAME = "llm-looping-vllm-cache"
FLASHINFER_CACHE_VOL_NAME = "llm-looping-flashinfer-cache"

app = modal.App("llm-looping-stage2-cot")

hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOL_NAME, create_if_missing=True, version=2)
vllm_cache_vol = modal.Volume.from_name(VLLM_CACHE_VOL_NAME, create_if_missing=True, version=2)
flashinfer_cache_vol = modal.Volume.from_name(
    FLASHINFER_CACHE_VOL_NAME, create_if_missing=True, version=2
)
results_vol = modal.Volume.from_name(RESULTS_VOL_NAME, create_if_missing=True, version=2)

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.9.0-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .uv_pip_install(
        "vllm>=0.8.0",
        "datasets>=3.0",
        "huggingface-hub>=0.26",
        "polars>=1.12",
        "pyarrow>=17.0",
        "pyyaml>=6.0",
        "typer>=0.12",
        "rich>=13.8",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONPATH": "/app/src",
        }
    )
    .add_local_dir(SRC_DIR, remote_path="/app/src")
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "transformers>=4.48",
        "datasets>=3.0",
        "huggingface-hub>=0.26",
        "polars>=1.12",
        "pyarrow>=17.0",
        "numpy>=1.26",
        "pyyaml>=6.0",
        "typer>=0.12",
        "rich>=13.8",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONPATH": "/app/src",
        }
    )
    .add_local_dir(SRC_DIR, remote_path="/app/src")
)


def _select_smoke_slices(
    bgqa_train: list[Any],
    bgqa_val: list[Any],
    tf_train: list[Any],
    tf_val: list[Any],
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    """Pick 30 BGQA train (10/depth across Main-depth1..3), 20 TabFact train, and 10 val."""
    bg_tr_smoke: list[Any] = []
    for depth in (1, 2, 3):
        subset_name = f"BoardgameQA-Main-depth{depth}"
        for lbl, quota in (("proved", 4), ("disproved", 4), ("unknown", 2)):
            matches = [
                it for it in bgqa_train if it.bgqa_subset == subset_name and it.y_true == lbl
            ]
            bg_tr_smoke.extend(matches[:quota])

    bg_val_smoke = bgqa_val[:5]
    tf_tr_smoke = [it for it in tf_train if it.y_true == "entailed"][:10] + [
        it for it in tf_train if it.y_true == "refuted"
    ][:10]
    tf_val_smoke = [it for it in tf_val if it.y_true == "entailed"][:3] + [
        it for it in tf_val if it.y_true == "refuted"
    ][:2]
    return bg_tr_smoke, bg_val_smoke, tf_tr_smoke, tf_val_smoke


@app.function(
    image=vllm_image,
    gpu=["H100", "A100-80GB"],
    timeout=6 * 60 * 60,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
        "/root/.cache/flashinfer": flashinfer_cache_vol,
        "/results": results_vol,
    },
)
def run_stage2_cot(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    seed: int = SEED,
    max_depth3_retries: int = 3,
    bgqa_chunk_size: int = 1000,
    tabfact_chunk_size: int = 2000,
    gpu_memory_utilization: float = 0.90,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run chunked, resumable Stage 2 M1 CoT distillation on Modal H100/A100-80GB."""
    if "/app/src" not in sys.path:
        sys.path.insert(0, "/app/src")

    from typing import cast

    import polars as pl
    from transformers import AutoTokenizer

    from llm_looping.config import BASE_1B_ID, MAX_CONTEXT_TOKENS, MAX_NEW_TOKENS
    from llm_looping.data.benchmarks import (
        load_boardgameqa_stage2_splits,
        load_tabfact_stage2_splits,
    )
    from llm_looping.data.cot_gen import EncodingTokenizer, generate_stage2_cot
    from llm_looping.data.prompts import ChatTokenizer, format_chat_zero_shot

    results_vol.reload()

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"Modal GPU: {smi.stdout.strip() or 'unknown'} (smoke={smoke})", flush=True)

    candidates_path = Path("/results") / REMOTE_CANDIDATES_REL
    if not candidates_path.exists():
        raise FileNotFoundError(f"Missing uploaded candidates Parquet: {candidates_path}")

    out_dir = Path("/results") / (REMOTE_SMOKE_COT_REL if smoke else REMOTE_COT_DIR_REL)
    cache_dir = Path("/results") / "cache"

    def _commit_chunk(saved_path: Path) -> None:
        results_vol.commit()
        print(f"Committed Stage 2 chunk -> {saved_path}", flush=True)

    smoke_kwargs: dict[str, Any] = {}
    if smoke:
        # Exercise full real dataset downloads, caching, and split/context filters before slicing
        test_df = pl.read_parquet(candidates_path)
        excl_questions = {str(q) for q in test_df["question_body"].to_list()}
        excl_tables = {str(t) for t in test_df["table_id"].drop_nulls().to_list() if str(t)}
        tok_1b = cast(EncodingTokenizer, AutoTokenizer.from_pretrained(BASE_1B_ID))
        tok_32b = cast(ChatTokenizer, AutoTokenizer.from_pretrained(model_id))
        max_prompt = MAX_CONTEXT_TOKENS - MAX_NEW_TOKENS

        def _tf_fits(it: Any) -> bool:
            if len(it.question_body.encode("utf-8")) <= max_prompt - 128:
                return True
            p = format_chat_zero_shot(it.question_body, benchmark="tabfact", tokenizer=tok_32b)
            return len(tok_1b.encode(p, add_special_tokens=False)) <= max_prompt

        bg_tr, bg_va, bg_ex = load_boardgameqa_stage2_splits(
            cache_dir=cache_dir,
            seed=seed,
            exclude_questions=excl_questions,
        )
        tf_tr, tf_va, tf_ex = load_tabfact_stage2_splits(
            seed=seed,
            exclude_table_ids=excl_tables,
            item_filter=_tf_fits,
        )
        bg_tr_s, bg_va_s, tf_tr_s, tf_va_s = _select_smoke_slices(bg_tr, bg_va, tf_tr, tf_va)
        print(
            f"Smoke slices ready: bgqa_train={len(bg_tr_s)}, bgqa_val={len(bg_va_s)}, "
            f"tabfact_train={len(tf_tr_s)}, tabfact_val={len(tf_va_s)}",
            flush=True,
        )
        smoke_kwargs = {
            "student_tokenizer": tok_1b,
            "teacher_tokenizer": tok_32b,
            "bgqa_train_items": bg_tr_s,
            "bgqa_val_items": bg_va_s,
            "bgqa_exemplars": bg_ex,
            "tabfact_train_items": tf_tr_s,
            "tabfact_val_items": tf_va_s,
            "tabfact_exemplars": tf_ex,
        }
        bgqa_chunk_size = 15
        tabfact_chunk_size = 10
        max_depth3_retries = min(max_depth3_retries, 2)

    try:
        summary = generate_stage2_cot(
            output_dir=out_dir,
            model_id=model_id,
            cache_dir=cache_dir,
            seed=seed,
            max_depth3_retries=max_depth3_retries,
            bgqa_chunk_size=bgqa_chunk_size,
            tabfact_chunk_size=tabfact_chunk_size,
            gpu_memory_utilization=gpu_memory_utilization,
            exclude_test_parquet=candidates_path,
            on_chunk_saved=_commit_chunk,
            **smoke_kwargs,
        )
    finally:
        results_vol.commit()
        hf_cache_vol.commit()
        vllm_cache_vol.commit()
        flashinfer_cache_vol.commit()

    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=cpu_image,
    timeout=60 * 60,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/results": results_vol,
    },
)
def run_stage2_neutral(*, seed: int = SEED, smoke: bool = False) -> dict[str, Any]:
    """Build M4 FineWeb-Edu (P_j + C_j) length-matched train & val neutral Parquets on CPU."""
    if "/app/src" not in sys.path:
        sys.path.insert(0, "/app/src")

    import polars as pl

    from llm_looping.data.neutral_match import build_neutral_matched_corpus

    results_vol.reload()

    cot_dir = Path("/results") / (REMOTE_SMOKE_COT_REL if smoke else REMOTE_COT_DIR_REL)
    neu_dir = Path("/results") / (REMOTE_SMOKE_NEUTRAL_REL if smoke else REMOTE_NEUTRAL_DIR_REL)
    candidates_path = Path("/results") / REMOTE_CANDIDATES_REL

    cot_train = cot_dir / "stage2_cot_train.parquet"
    cot_val = cot_dir / "stage2_cot_val.parquet"
    if not cot_train.exists():
        raise FileNotFoundError(f"Missing Stage 2 CoT train Parquet: {cot_train}")

    neu_train = neu_dir / "stage2_neutral_train.parquet"
    train_summary = build_neutral_matched_corpus(
        cot_parquet=cot_train,
        output_parquet=neu_train,
        test_candidates_parquet=candidates_path if candidates_path.exists() else None,
        seed=seed,
        split_tag="train",
    )

    used_train_docs = set(pl.read_parquet(neu_train)["source_doc_id"].to_list())
    val_summary: dict[str, Any] | None = None
    if cot_val.exists():
        neu_val = neu_dir / "stage2_neutral_val.parquet"
        val_summary = build_neutral_matched_corpus(
            cot_parquet=cot_val,
            output_parquet=neu_val,
            test_candidates_parquet=candidates_path if candidates_path.exists() else None,
            seed=seed + 1,
            exclude_doc_ids=used_train_docs,
            split_tag="val",
        )

    combined = {"train": train_summary, "val": val_summary}
    summary_path = neu_dir / "stage2_neutral_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    results_vol.commit()
    hf_cache_vol.commit()
    print(json.dumps(combined, indent=2), flush=True)
    return combined


@app.function(
    image=cpu_image,
    timeout=7 * 60 * 60,
)
def run_stage2_pipeline(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    seed: int = SEED,
    max_depth3_retries: int = 3,
    bgqa_chunk_size: int = 1000,
    tabfact_chunk_size: int = 2000,
    gpu_memory_utilization: float = 0.90,
    skip_cot: bool = False,
    skip_neutral: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """Server-side orchestrator so `modal run --detach` runs GPU CoT -> CPU neutral unattended."""
    result: dict[str, Any] = {}
    if not skip_cot:
        result["cot"] = run_stage2_cot.remote(
            model_id=model_id,
            seed=seed,
            max_depth3_retries=max_depth3_retries,
            bgqa_chunk_size=bgqa_chunk_size,
            tabfact_chunk_size=tabfact_chunk_size,
            gpu_memory_utilization=gpu_memory_utilization,
            smoke=smoke,
        )
    if not skip_neutral:
        result["neutral"] = run_stage2_neutral.remote(seed=seed, smoke=smoke)
    return result


def _download_from_results_vol(remote_rel: str, local_dest: Path) -> None:
    local_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_dest.with_suffix(local_dest.suffix + ".tmp")
    with tmp.open("wb") as fh:
        for chunk in results_vol.read_file(remote_rel):
            fh.write(chunk)
    tmp.replace(local_dest)
    print(f"Downloaded {remote_rel} -> {local_dest}")


@app.local_entrypoint()
def main(
    model_id: str = DEFAULT_MODEL_ID,
    seed: int = SEED,
    max_depth3_retries: int = 3,
    bgqa_chunk_size: int = 1000,
    tabfact_chunk_size: int = 2000,
    gpu_memory_utilization: float = 0.90,
    skip_cot: bool = False,
    skip_neutral: bool = False,
    smoke: bool = False,
) -> None:
    """Upload frozen Stage 1 candidates, run server-side Stage 2 pipeline, and download outputs."""
    if not LOCAL_CANDIDATES.exists():
        raise FileNotFoundError(
            f"Missing frozen Stage 1 candidates Parquet: {LOCAL_CANDIDATES}. "
            "Run `.venv/bin/python scripts/measure_milestone1_prompts.py` first."
        )

    remote_cot_rel = REMOTE_SMOKE_COT_REL if smoke else REMOTE_COT_DIR_REL
    remote_neu_rel = REMOTE_SMOKE_NEUTRAL_REL if smoke else REMOTE_NEUTRAL_DIR_REL
    local_cot_dir = (LOCAL_SMOKE_ROOT / "cot") if smoke else LOCAL_STAGE2_COT_DIR
    local_neu_dir = (LOCAL_SMOKE_ROOT / "neutral") if smoke else LOCAL_STAGE2_NEUTRAL_DIR

    print(f"Uploading {LOCAL_CANDIDATES.name} -> modal volume '{RESULTS_VOL_NAME}'...")
    with results_vol.batch_upload(force=True) as batch:
        batch.put_file(str(LOCAL_CANDIDATES), f"/{REMOTE_CANDIDATES_REL}")

    print(
        "Tip: if running detached, download finished Stage 2 outputs once complete with:\n"
        f"  modal volume get {RESULTS_VOL_NAME} {remote_cot_rel} {local_cot_dir.parent}/\n"
        f"  modal volume get {RESULTS_VOL_NAME} {remote_neu_rel} {local_neu_dir.parent}/"
    )

    run_stage2_pipeline.remote(
        model_id=model_id,
        seed=seed,
        max_depth3_retries=max_depth3_retries,
        bgqa_chunk_size=bgqa_chunk_size,
        tabfact_chunk_size=tabfact_chunk_size,
        gpu_memory_utilization=gpu_memory_utilization,
        skip_cot=skip_cot,
        skip_neutral=skip_neutral,
        smoke=smoke,
    )

    if not skip_cot:
        for fname in (
            "stage2_cot_train.parquet",
            "stage2_cot_val.parquet",
            "stage2_val_prompts.parquet",
            "stage2_cot_summary.json",
        ):
            _download_from_results_vol(f"{remote_cot_rel}/{fname}", local_cot_dir / fname)

    if not skip_neutral:
        for fname in (
            "stage2_neutral_train.parquet",
            "stage2_neutral_val.parquet",
            "stage2_neutral_summary.json",
        ):
            _download_from_results_vol(f"{remote_neu_rel}/{fname}", local_neu_dir / fname)
