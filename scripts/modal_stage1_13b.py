"""Modal cloud runner for Stage 1 Instruct baselines (13B / 32B) via offline vLLM batching.

Runs our exact `llm_looping.eval.runner.run_stage1_baseline_eval` (offline vLLM batching,
deterministic greedy decoding, `max_new_tokens=1024`) on a single 80 GB+ Modal GPU
(`H100` -> `A100-80GB` fallback, so both `13B` and `32B` fit in unquantized `bfloat16`),
caching Hugging Face weights and vLLM/FlashInfer kernels in persistent Modal Volumes v2.

Note: Top-level imports use only stdlib + `modal` so this script works with a globally
installed `modal` CLI (outside the repo `.venv`).

Usage:
    modal run --detach scripts/modal_stage1_13b.py
    modal run --detach scripts/modal_stage1_13b.py \
        --model-id allenai/OLMo-2-0325-32B-Instruct \
        --benchmarks boardgameqa,tabfact
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
LOCAL_CANDIDATES = REPO_ROOT / "artifacts" / "stage1_candidates" / "stage1_candidate_items.parquet"
LOCAL_SHARDS_DIR = REPO_ROOT / "artifacts" / "stage1_shards"

DEFAULT_MODEL_ID = "allenai/OLMo-2-1124-13B-Instruct"
DEFAULT_PROMPT_MODE = "0shot_chat"
SEED = 42
REMOTE_CANDIDATES_REL = "inputs/stage1_candidate_items.parquet"

RESULTS_VOL_NAME = "llm-looping-results"
HF_CACHE_VOL_NAME = "llm-looping-hf-cache"
VLLM_CACHE_VOL_NAME = "llm-looping-vllm-cache"
FLASHINFER_CACHE_VOL_NAME = "llm-looping-flashinfer-cache"

ALL_BENCHMARKS: tuple[str, ...] = (
    "arc_challenge",
    "bbh",
    "boardgameqa",
    "gsm8k",
    "mmlu",
    "tabfact",
)

_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _shard_filename(model_id: str, prompt_mode: str = DEFAULT_PROMPT_MODE, seed: int = SEED) -> str:
    model_slug = _SLUG_RE.sub("__", model_id.strip()).strip("_")
    mode_slug = _SLUG_RE.sub("__", prompt_mode.strip()).strip("_")
    return f"{model_slug}__{mode_slug}__seed{seed}__k1.parquet"


app = modal.App("llm-looping-stage1-13b")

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


@app.function(
    image=vllm_image,
    gpu=["H100", "A100-80GB"],
    timeout=3 * 60 * 60,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
        "/root/.cache/flashinfer": flashinfer_cache_vol,
        "/results": results_vol,
    },
)
def run_stage1_13b(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
    benchmarks: list[str] | None = None,
    overwrite: bool = False,
    gpu_memory_utilization: float = 0.90,
) -> str:
    """Run Stage 1 baseline evaluation inside Modal and commit per benchmark."""
    if "/app/src" not in sys.path:
        sys.path.insert(0, "/app/src")

    from llm_looping.config import MAX_NEW_TOKENS
    from llm_looping.eval.runner import (
        print_stage1_staircase_summary,
        run_stage1_baseline_eval,
        stage1_shard_path,
    )
    from llm_looping.eval.vllm_backend import VLLMBackend

    results_vol.reload()

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"Modal GPU: {smi.stdout.strip() or 'unknown'}")

    candidates_path = Path("/results") / REMOTE_CANDIDATES_REL
    if not candidates_path.exists():
        raise FileNotFoundError(f"Missing uploaded candidates Parquet: {candidates_path}")

    shards_dir = Path("/results/stage1_shards")
    shard_path = stage1_shard_path(
        shards_dir,
        model_id=model_id,
        prompt_mode=prompt_mode,
        seed=SEED,
    )
    target_benchmarks = list(benchmarks) if benchmarks else list(ALL_BENCHMARKS)
    print(
        f"Starting {model_id} ({prompt_mode}, max_new_tokens={MAX_NEW_TOKENS}, "
        f"benchmarks={target_benchmarks}, overwrite={overwrite})"
    )

    backend = VLLMBackend(
        model_id=model_id,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    try:
        for bench in target_benchmarks:
            print(f"\n=== Evaluating {model_id} on benchmark={bench} ===", flush=True)
            run_stage1_baseline_eval(
                candidates_parquet=candidates_path,
                output_parquet=shard_path,
                model_id=model_id,
                prompt_mode=prompt_mode,
                seed=SEED,
                max_new_tokens=MAX_NEW_TOKENS,
                gpu_memory_utilization=gpu_memory_utilization,
                benchmarks=[bench],
                overwrite=overwrite,
                backend=backend,
            )
            results_vol.commit()
            print(f"Committed benchmark={bench} -> {shard_path}", flush=True)
    finally:
        backend.close()
        results_vol.commit()
        hf_cache_vol.commit()
        vllm_cache_vol.commit()
        flashinfer_cache_vol.commit()

    print_stage1_staircase_summary(shard_path)
    return f"stage1_shards/{shard_path.name}"


@app.local_entrypoint()
def main(
    model_id: str = DEFAULT_MODEL_ID,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
    benchmarks: str = "",
    overwrite: bool = False,
    gpu_memory_utilization: float = 0.90,
) -> None:
    """Upload frozen Stage 1 candidates, run evaluation on Modal, and download the shard."""
    if not LOCAL_CANDIDATES.exists():
        raise FileNotFoundError(
            f"Missing frozen candidates Parquet: {LOCAL_CANDIDATES}. "
            "Run `.venv/bin/python scripts/measure_milestone1_prompts.py` first."
        )

    bench_list = [b.strip() for b in benchmarks.split(",") if b.strip()] or None
    shard_name = _shard_filename(model_id, prompt_mode=prompt_mode)
    remote_shard_rel = f"stage1_shards/{shard_name}"

    print(f"Uploading {LOCAL_CANDIDATES.name} -> modal volume '{RESULTS_VOL_NAME}'...")
    with results_vol.batch_upload(force=True) as batch:
        batch.put_file(str(LOCAL_CANDIDATES), f"/{REMOTE_CANDIDATES_REL}")

    print(
        "Tip: if you detach or close your laptop, pull the shard once finished with:\n"
        f"  modal volume get {RESULTS_VOL_NAME} {remote_shard_rel} {LOCAL_SHARDS_DIR}/"
    )
    shard_rel = run_stage1_13b.remote(
        model_id=model_id,
        prompt_mode=prompt_mode,
        benchmarks=bench_list,
        overwrite=overwrite,
        gpu_memory_utilization=gpu_memory_utilization,
    )

    LOCAL_SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    local_out = LOCAL_SHARDS_DIR / Path(shard_rel).name
    tmp_out = local_out.with_suffix(local_out.suffix + ".tmp")
    with tmp_out.open("wb") as fh:
        for chunk in results_vol.read_file(shard_rel):
            fh.write(chunk)
    tmp_out.replace(local_out)
    print(f"Downloaded finished {model_id} shard -> {local_out}")
