"""Modal cloud runner for Stage 2 M1 (32B) offline CoT distillation & M4 neutral matching.

Runs `llm_looping.data.cot_gen.generate_stage2_cot` on a single 80 GB+ Modal GPU
(`H100` -> `A100-80GB` fallback) with chunked, resumable Volume v2 commits after every
1,000-item BoardgameQA / 2,000-item TabFact chunk, followed by a CPU-only Modal task for
`HuggingFaceFW/fineweb-edu` `sample-10BT` `(P_j + C_j)` matching and 13-gram decontamination.

Note: Top-level imports use only stdlib + `modal` so this script works with a globally
installed `modal` CLI (outside the repo `.venv`).

Usage:
    modal run --detach scripts/modal_stage2_cot.py
    modal run --detach scripts/modal_stage2_cot.py --skip-cot   # neutral matching only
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

DEFAULT_MODEL_ID = "allenai/OLMo-2-0325-32B-Instruct"
SEED = 42
REMOTE_CANDIDATES_REL = "inputs/stage1_candidate_items.parquet"
REMOTE_COT_DIR_REL = "stage2_cot"
REMOTE_NEUTRAL_DIR_REL = "stage2_neutral"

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
) -> dict[str, Any]:
    """Run chunked, resumable Stage 2 M1 CoT distillation on Modal H100/A100-80GB."""
    if "/app/src" not in sys.path:
        sys.path.insert(0, "/app/src")

    from llm_looping.data.cot_gen import generate_stage2_cot

    results_vol.reload()

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"Modal GPU: {smi.stdout.strip() or 'unknown'}", flush=True)

    candidates_path = Path("/results") / REMOTE_CANDIDATES_REL
    if not candidates_path.exists():
        raise FileNotFoundError(f"Missing uploaded candidates Parquet: {candidates_path}")

    out_dir = Path("/results") / REMOTE_COT_DIR_REL
    cache_dir = Path("/results") / "cache"

    def _commit_chunk(saved_path: Path) -> None:
        results_vol.commit()
        print(f"Committed Stage 2 chunk -> {saved_path}", flush=True)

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
def run_stage2_neutral(*, seed: int = SEED) -> dict[str, Any]:
    """Build M4 FineWeb-Edu (P_j + C_j) length-matched train & val neutral Parquets on CPU."""
    if "/app/src" not in sys.path:
        sys.path.insert(0, "/app/src")

    import polars as pl

    from llm_looping.data.neutral_match import build_neutral_matched_corpus

    results_vol.reload()

    cot_dir = Path("/results") / REMOTE_COT_DIR_REL
    neu_dir = Path("/results") / REMOTE_NEUTRAL_DIR_REL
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
        )
    if not skip_neutral:
        result["neutral"] = run_stage2_neutral.remote(seed=seed)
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
) -> None:
    """Upload frozen Stage 1 candidates, run server-side Stage 2 pipeline, and download outputs."""
    if not LOCAL_CANDIDATES.exists():
        raise FileNotFoundError(
            f"Missing frozen Stage 1 candidates Parquet: {LOCAL_CANDIDATES}. "
            "Run `.venv/bin/python scripts/measure_milestone1_prompts.py` first."
        )

    print(f"Uploading {LOCAL_CANDIDATES.name} -> modal volume '{RESULTS_VOL_NAME}'...")
    with results_vol.batch_upload(force=True) as batch:
        batch.put_file(str(LOCAL_CANDIDATES), f"/{REMOTE_CANDIDATES_REL}")

    print(
        "Tip: if running detached, download finished Stage 2 outputs once complete with:\n"
        f"  modal volume get {RESULTS_VOL_NAME} {REMOTE_COT_DIR_REL} "
        f"{LOCAL_STAGE2_COT_DIR.parent}/\n"
        f"  modal volume get {RESULTS_VOL_NAME} {REMOTE_NEUTRAL_DIR_REL} "
        f"{LOCAL_STAGE2_NEUTRAL_DIR.parent}/"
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
    )

    if not skip_cot:
        for fname in (
            "stage2_cot_train.parquet",
            "stage2_cot_val.parquet",
            "stage2_val_prompts.parquet",
            "stage2_cot_summary.json",
        ):
            _download_from_results_vol(
                f"{REMOTE_COT_DIR_REL}/{fname}",
                LOCAL_STAGE2_COT_DIR / fname,
            )

    if not skip_neutral:
        for fname in (
            "stage2_neutral_train.parquet",
            "stage2_neutral_val.parquet",
            "stage2_neutral_summary.json",
        ):
            _download_from_results_vol(
                f"{REMOTE_NEUTRAL_DIR_REL}/{fname}",
                LOCAL_STAGE2_NEUTRAL_DIR / fname,
            )
