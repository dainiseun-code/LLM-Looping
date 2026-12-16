"""Stage 4: independent M3/M5 replicas on Modal L4s, with shared immutable inputs.

    modal run scripts/modal_stage4_train.py --prepare-only
    modal run --detach scripts/modal_stage4_train.py --only m5:42 --resume-only

Do not launch a second writer for an active model/seed. Outputs are in the
llm-looping-stage4 Volume under checkpoints/<model>/seed_<seed>/ and logs/.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
INPUT = Path("/inputs")
OUTPUT = Path("/stage4")
BASE = "allenai/OLMo-2-0425-1B"
REVISION = "a1847dff35000b4271fa70afc5db10fd29fedbdf"
FILES = (
    "pilot_report.json",
    "splitlint_audit.json",
    "stage2_cot/stage2_cot_train.parquet",
    "stage2_cot/stage2_cot_val.parquet",
    "stage2_cot/stage2_val_prompts.parquet",
)
JOBS = [(model, seed) for model in ("m3", "m5") for seed in (42, 137)]
CPU_LIMIT = 1.25
MEMORY_GIB = 16

app = modal.App("llm-looping-stage4")
cache = modal.Volume.from_name("llm-looping-hf-cache")
results = modal.Volume.from_name("llm-looping-stage4", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.14.0",
        "transformers==5.25.1",
        "bitsandbytes==0.51.0",
        "accelerate>=1.2.0",
        "datasets>=3.0",
        "polars==2.2.0",
        "pyarrow>=17.0",
        "pyyaml>=6.0",
        "typer>=0.12",
        "rich>=13.8",
    )
    .env(
        {
            "PYTHONPATH": "/app/src",
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(ROOT / "src", remote_path="/app/src")
)
for filename in FILES:
    image = image.add_local_file(ROOT / "artifacts" / filename, str(INPUT / filename))


def check_inputs(directory: Path) -> dict[str, str]:
    pilot = json.loads((directory / "pilot_report.json").read_text())
    audit = json.loads((directory / "splitlint_audit.json").read_text())
    if audit["llm_looping_audit"]["all_hard_gates_passed"] is not True:
        raise ValueError("Stage 2 data audit failed")
    expected = {
        "global_step": 300,
        "target_steps": 300,
        "init_gate_a": 0.05,
        "gate_freeze_steps": 150,
        "gate_ramp_steps": 25,
        "gate_lr_peak": 1e-3,
    }
    if pilot["all_gates_passed"] is not True or any(pilot[k] != v for k, v in expected.items()):
        raise ValueError("Expected the completed, passing M5 pre-open pilot")
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in FILES}


@app.function(
    image=image,
    volumes={"/root/.cache/huggingface": cache, "/stage4": results},
    timeout=600,
    cpu=(1, 2),
    memory=(2048, 8192),
)
def prepare(hashes: dict[str, str]) -> str:
    """Resolve the model once on CPU and verify inputs before allocating GPUs."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from llm_looping.train.trainer import load_stage4_examples

    if check_inputs(INPUT) != hashes:
        raise ValueError("Input hashes differ from local artifacts")
    snapshot = snapshot_download(
        BASE, revision=REVISION, allow_patterns=["*.json", "*.safetensors", "tokenizer*"]
    )
    if not list(Path(snapshot).glob("*.safetensors")):
        raise FileNotFoundError(f"No weights found at {snapshot}")
    cache.commit()
    _, stats = load_stage4_examples(
        INPUT / "stage2_cot/stage2_cot_train.parquet",
        model_type="m3",
        tokenizer=AutoTokenizer.from_pretrained(snapshot),
    )
    if (stats.kept_examples, stats.supervised_tokens) != (11269, 2617525):
        raise ValueError(f"Unexpected post-truncation budget: {stats}")
    manifest = {"base": BASE, "revision": REVISION, "sha256": hashes}
    path = OUTPUT / "inputs.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Stage 4 Volume belongs to different inputs")
    path.write_text(json.dumps(manifest, indent=2))
    results.commit()
    print(f"Verified {snapshot}: {stats}", flush=True)
    return str(snapshot)


def training_command(model: str, seed: int, snapshot: str) -> list[str]:
    if (model, seed) not in JOBS:
        raise ValueError(f"Unsupported job: {model}:{seed}")
    data = INPUT / "stage2_cot"
    command = [
        sys.executable,
        "-m",
        "llm_looping.cli",
        "train",
        "--model-type",
        model,
        "--model-id",
        snapshot,
        "--seed",
        str(seed),
        "--output-dir",
        str(OUTPUT / "checkpoints" / model / f"seed_{seed}"),
        "--metrics-path",
        str(OUTPUT / "logs" / f"{model}_s{seed}_train_metrics.jsonl"),
        "--train-parquet",
        str(data / "stage2_cot_train.parquet"),
        "--val-parquet",
        str(data / "stage2_cot_val.parquet"),
        "--val-prompts-parquet",
        str(data / "stage2_val_prompts.parquet"),
        "--num-epochs",
        "3",
        "--max-seq-len",
        "1536",
        "--val-every-steps",
        "100" if model == "m5" else "0",
        "--run-dev-em",
        "--dev-em-max-items",
        "100",
        "--resume",
    ]
    if model == "m5":
        command.extend(
            [
                "--init-gate-a",
                "0.05",
                "--gate-freeze-steps",
                "150",
                "--gate-ramp-steps",
                "25",
                "--lr-gate-a",
                "1e-3",
            ]
        )
    return command


def verify_resume(out: Path, model: str, seed: int) -> int:
    """Do not silently start from scratch when a resume was requested."""
    latest = out / "latest"
    meta = json.loads((latest / "checkpoint_meta.json").read_text())
    if (
        (meta["model_type"], meta["seed"]) != (model, seed)
        or not meta["include_resume_state"]
        or meta["had_non_finite"]
        or not 0 < meta["global_step"] < meta["total_steps"] == 1059
        or not (latest / "resume_state.pt").is_file()
        or not list(latest.glob("*.safetensors"))
        or (model == "m5" and not (latest / "loop_stabilizers.pt").is_file())
    ):
        raise ValueError(f"Missing or unsuitable resume checkpoint: {latest}")
    return int(meta["global_step"])


@app.function(
    image=image,
    gpu="L4",
    # Weights use the explicit read-only snapshot path. Transformers also
    # downloads activation kernels at model.train(), requiring local writes.
    env={"HF_HOME": "/root/.cache/stage4-hf", "HF_HUB_CACHE": "/root/.cache/stage4-hf/hub"},
    cpu=(1, CPU_LIMIT),
    memory=(8192, MEMORY_GIB * 1024),
    max_containers=4,
    single_use_containers=True,
    timeout=8 * 60 * 60,  # Allow for all three epochs and their generation-based dev checks.
    volumes={
        "/root/.cache/huggingface": cache.with_mount_options(read_only=True),
        "/stage4": results,
    },
)
def train(model: str, seed: int, snapshot: str, resume_only: bool) -> str:
    """Run one seed to completion, restoring a verified checkpoint on resume."""
    label = f"{model}:{seed}"
    out = OUTPUT / "checkpoints" / model / f"seed_{seed}"
    if resume_only:
        cursor = verify_resume(out, model, seed)
        print(f"{label} resuming from step {cursor}", flush=True)
        # The previous process logged beyond the durable cursor. Preserve the
        # original log and keep only committed steps in the active series.
        log = OUTPUT / "logs" / f"{model}_s{seed}_train_metrics.jsonl"
        lines = log.read_text().splitlines(keepends=True)
        committed = [line for line in lines if json.loads(line)["step"] <= cursor]
        if len(committed) < len(lines):
            backup = log.with_suffix(f".before-{time.time_ns()}.jsonl")
            backup.write_text("".join(lines))
            temp = log.with_suffix(".tmp")
            temp.write_text("".join(committed))
            temp.replace(log)
    start = time.monotonic()
    command = training_command(model, seed, snapshot)
    try:
        with subprocess.Popen(
            command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        ) as proc:
            assert proc.stdout is not None
            first: tuple[int, float] | None = None
            for line in proc.stdout:
                print(f"{label} {line}", end="", flush=True)
                match = re.search(r"\[train\] \w+ step=(\d+)/(\d+)", line)
                if not match:
                    continue
                step, total = map(int, match.groups())
                now = time.monotonic()
                if first is None:
                    first = (step, now)
                elif step % 50 == 0:
                    per_step = (now - first[1]) / (step - first[0])
                    projected = now - start + (total - step) * per_step
                    print(
                        f"{label} step={step} {per_step:.2f}s/step, projected "
                        f"{projected / 3600:.2f}h excluding unobserved overhead",
                        flush=True,
                    )
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, command)
        summary = json.loads((out / "train_summary.json").read_text())
        if (
            summary["global_step"] != 1059
            or summary["supervised_tokens_seen"] != 3 * 2617525
            or summary["had_non_finite"]
            or len(summary["epoch_val_history"]) != 3
        ):
            raise RuntimeError(f"{label} failed completion checks")
        for epoch in range(1, 4):
            path = out / f"epoch_{epoch}"
            if not list(path.glob("*.safetensors")) or (
                model == "m5" and not (path / "loop_stabilizers.pt").is_file()
            ):
                raise FileNotFoundError(f"Incomplete checkpoint: {path}")
        return f"{label} verified in {(time.monotonic() - start) / 3600:.2f}h"
    finally:
        results.commit()


def launch(jobs: list[tuple[str, int]], snapshot: str, resume_only: bool) -> None:
    calls = {}
    for model, seed in jobs:
        call = train.spawn(model, seed, snapshot, resume_only)
        calls[model, seed] = call
        print(f"{model}:{seed} submitted: {call.object_id}", flush=True)
    failed = []
    for job, call in calls.items():
        try:
            print(call.get(), flush=True)
        except Exception as exc:
            failed.append(job)
            print(f"{job} failed: {exc}", flush=True)
    if failed:
        raise RuntimeError(f"Check logs for {failed}")


@app.local_entrypoint()
def main(prepare_only: bool = False, only: str = "", resume_only: bool = False) -> None:
    requested = only.split(",") if only else []
    jobs = [(m, s) for m, s in JOBS if f"{m}:{s}" in requested]
    if not prepare_only and (not jobs or len(jobs) != len(requested)):
        raise ValueError("Specify unique model:seed jobs with --only")
    snapshot = prepare.remote(check_inputs(ROOT / "artifacts"))
    if prepare_only:
        return
    launch(jobs, snapshot, resume_only)
