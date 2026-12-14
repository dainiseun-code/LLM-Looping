"""Thin Typer CLI entrypoint for LLM-Looping."""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from llm_looping.config import (
    BASE_1B_ID,
    CONTROL_BENCHMARKS,
    DEFAULT_SEED,
    FAR_OOD_BENCHMARKS,
    IN_DOMAIN_BENCHMARKS,
    M1_TEACHER_ID,
    MAX_NEW_TOKENS,
    NEAR_OOD_BENCHMARKS,
    PILOT_DATA_FRACTION,
    PILOT_VAL_EVERY_STEPS,
    PROBE_DEFAULT_INIT_GATE_AS,
    PROBE_NUM_GRAD_DRAWS,
    STAGE2_BGQA_CELL_CAP,
    STAGE2_DEPTH3_MAX_RETRIES,
    STAGE2_TABFACT_CLASS_CAP,
    STAGE2_TABFACT_MAX_PER_TABLE,
    STAGE4_GATE_FREEZE_STEPS,
    STAGE4_GATE_RAMP_STEPS,
    STAGE4_GRAD_ACCUM_STEPS,
    STAGE4_INIT_GATE_A,
    STAGE4_LOG_EVERY_STEPS,
    STAGE4_LR_ANCHOR_STEP,
    STAGE4_LR_BACKBONE,
    STAGE4_LR_GATE_A,
    STAGE4_MAX_GRAD_NORM,
    STAGE4_MAX_SEQ_LEN,
    STAGE4_MICRO_BATCH_SIZE,
    STAGE4_MIN_LR_RATIO,
    STAGE4_NUM_EPOCHS,
    STAGE4_PRIMARY_SEED,
    STAGE4_VAL_EVERY_STEPS,
    STAGE4_WARMUP_RATIO,
    STAGE4_WEIGHT_DECAY,
    STAGE5_MAX_KV_CACHE_GIB,
    STAGE5_PARITY_HF_MAX_FIRST_LOGIT_ABS,
    STAGE5_PARITY_HF_MIN_EXACT_AGREEMENT,
    STAGE5_PARITY_MAX_ACC_DIFF_PP,
    STAGE5_PARITY_MIN_EXACT_AGREEMENT,
    STAGE5_PARITY_VLLM_MIN_CORRECT_AGREEMENT,
    STAGE5_PARITY_VLLM_MIN_EXACT_AGREEMENT,
    STAGE5_PARITY_VLLM_MIN_MCNEMAR_P,
    STAGE5_PARITY_VLLM_MIN_OVERALL_CORRECT_AGREEMENT,
    STAGE5_PROBE_DEFAULT_MAX_K,
    STAGE5_PROBE_ITEMS_PER_BENCHMARK,
    STAGE5_STOP_CHECK_INTERVAL,
)
from llm_looping.data.cot_gen import atomic_write_json, generate_stage2_cot
from llm_looping.data.neutral_match import build_neutral_matched_corpus
from llm_looping.eval.looped_backend import verify_vllm_parity
from llm_looping.eval.runner import (
    merge_stage1_shards,
    merge_stage5_eval_shards,
    print_stage1_staircase_summary,
    print_stage5_eval_summary,
    rescore_stage1_predictions,
    run_stage1_baseline_eval,
    run_stage5_looped_eval,
    stage1_shard_path,
)
from llm_looping.models.probes import merge_loop_probe_shards, run_checkpoint_probes
from llm_looping.train.trainer import (
    TrainingConfig,
    probe_gate_init,
    run_stabilizer_pilot,
    run_training,
)

app = typer.Typer(help="LLM-Looping: Looped OLMo-2-1B retrofit & offline CoT distillation.")


class ModelArm(StrEnum):
    """Supported Stage 4 trainable model arms."""

    m3 = "m3"
    m4 = "m4"
    m5 = "m5"


@app.command("eval-baseline")
def eval_baseline(
    candidates_parquet: Annotated[
        Path, typer.Option(..., help="Path to frozen stage1_candidate_items.parquet")
    ],
    model_id: Annotated[str, typer.Option(..., help="Hugging Face model ID to evaluate")],
    output_parquet: Annotated[
        Path | None,
        typer.Option(help="Explicit output Parquet path for this run's shard"),
    ] = None,
    shards_dir: Annotated[
        Path | None,
        typer.Option(help="Directory where a unique per-run shard Parquet will be written"),
    ] = None,
    prompt_mode: Annotated[
        str, typer.Option(help="One of: 0shot_chat, 0shot, fewshot")
    ] = "0shot_chat",
    seed: Annotated[int, typer.Option(help="Seed tag for schema provenance")] = DEFAULT_SEED,
    max_new_tokens: Annotated[int, typer.Option(help="Max generated tokens")] = MAX_NEW_TOKENS,
    gpu_memory_utilization: Annotated[
        float, typer.Option(help="vLLM GPU memory utilization")
    ] = 0.90,
    benchmarks: Annotated[
        list[str] | None,
        typer.Option(
            "--benchmark",
            "-b",
            help="Optional benchmark name(s) to evaluate (repeatable); defaults to all",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Re-evaluate and replace existing slices instead of skipping via resume",
        ),
    ] = False,
) -> None:
    """Run Stage 1 baseline evaluation via vLLM and save per-run Parquet predictions."""
    if output_parquet is not None and shards_dir is not None:
        raise typer.BadParameter("Specify only one of --output-parquet or --shards-dir.")
    if output_parquet is not None:
        target_path = output_parquet
    elif shards_dir is not None:
        target_path = stage1_shard_path(
            shards_dir,
            model_id=model_id,
            prompt_mode=prompt_mode,
            seed=seed,
        )
    else:
        raise typer.BadParameter("Specify one of --output-parquet or --shards-dir.")
    run_stage1_baseline_eval(
        candidates_parquet=candidates_parquet,
        output_parquet=target_path,
        model_id=model_id,
        prompt_mode=prompt_mode,
        seed=seed,
        max_new_tokens=max_new_tokens,
        gpu_memory_utilization=gpu_memory_utilization,
        benchmarks=benchmarks,
        overwrite=overwrite,
    )
    print_stage1_staircase_summary(target_path)


@app.command("rescore-baseline")
def rescore_baseline(
    candidates_parquet: Annotated[
        Path, typer.Option(..., help="Path to frozen stage1_candidate_items.parquet")
    ],
    predictions_parquet: Annotated[
        Path, typer.Option(..., help="Path to shard or merged predictions Parquet to rescore")
    ],
    output_parquet: Annotated[
        Path | None,
        typer.Option(help="Optional output Parquet path (defaults to updating in place)"),
    ] = None,
    apply_stop_truncation: Annotated[
        bool | None,
        typer.Option(
            "--apply-stop-truncation/--no-apply-stop-truncation",
            help="Override stop-sequence truncation (defaults to auto: off for Instruct models)",
        ),
    ] = None,
) -> None:
    """Re-run strict answer extraction and scoring over saved pred_raw rows offline."""
    target = output_parquet if output_parquet is not None else predictions_parquet
    rescore_stage1_predictions(
        candidates_parquet=candidates_parquet,
        predictions_parquet=predictions_parquet,
        output_parquet=target,
        apply_stop_truncation=apply_stop_truncation,
    )
    print_stage1_staircase_summary(target)


@app.command("merge-baseline")
def merge_baseline(
    shards_dir: Annotated[
        Path, typer.Option(..., help="Directory containing per-run Stage 1 shard Parquets")
    ],
    output_parquet: Annotated[
        Path, typer.Option(..., help="Path to write merged stage1_baseline_predictions.parquet")
    ],
) -> None:
    """Merge per-run Stage 1 shard Parquets and print the staircase & parse-failure summary."""
    merge_stage1_shards(shards_dir=shards_dir, merged_output=output_parquet)
    print_stage1_staircase_summary(output_parquet)


@app.command("summarize-baseline")
def summarize_baseline(
    predictions_parquet: Annotated[
        Path, typer.Option(..., help="Path to stage1_baseline_predictions.parquet")
    ],
) -> None:
    """Print the Stage 1 headroom staircase, parse-failure rate, and BBH 8-subtask table."""
    print_stage1_staircase_summary(predictions_parquet)


@app.command("gen-cot")
def gen_cot(
    output_dir: Annotated[
        Path, typer.Option(..., help="Directory for Stage 2 CoT Parquets, raw chunks, and summary")
    ],
    model_id: Annotated[
        str, typer.Option(help="Teacher Hugging Face model ID (M1)")
    ] = M1_TEACHER_ID,
    exclude_test_parquet: Annotated[
        Path | None,
        typer.Option(help="Optional stage1_candidate_items.parquet for extra test exclusion"),
    ] = None,
    seed: Annotated[int, typer.Option(help="Deterministic stratification seed")] = DEFAULT_SEED,
    max_new_tokens: Annotated[int, typer.Option(help="Max generated tokens")] = MAX_NEW_TOKENS,
    bgqa_cell_cap: Annotated[
        int, typer.Option(help="Max verified BoardgameQA traces per (depth, subset, label)")
    ] = STAGE2_BGQA_CELL_CAP,
    tabfact_class_cap: Annotated[
        int, typer.Option(help="Max verified TabFact traces per class")
    ] = STAGE2_TABFACT_CLASS_CAP,
    tabfact_max_per_table: Annotated[
        int, typer.Option(help="Max verified TabFact traces per table_id")
    ] = STAGE2_TABFACT_MAX_PER_TABLE,
    max_depth3_retries: Annotated[
        int, typer.Option(help="Max stochastic retries on failed depth-3 proof-checked items")
    ] = STAGE2_DEPTH3_MAX_RETRIES,
    gpu_memory_utilization: Annotated[
        float, typer.Option(help="vLLM GPU memory utilization")
    ] = 0.90,
) -> None:
    """Run resumable Stage 2 M1 offline CoT distillation, proof checks, retries, and capping."""
    summary = generate_stage2_cot(
        output_dir=output_dir,
        model_id=model_id,
        exclude_test_parquet=exclude_test_parquet,
        seed=seed,
        max_new_tokens=max_new_tokens,
        bgqa_cell_cap=bgqa_cell_cap,
        tabfact_class_cap=tabfact_class_cap,
        tabfact_max_per_table=tabfact_max_per_table,
        max_depth3_retries=max_depth3_retries,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    typer.echo(json.dumps(summary, indent=2))


@app.command("prep-neutral")
def prep_neutral(
    cot_parquet: Annotated[
        Path, typer.Option(..., help="Path to verified stage2_cot_train.parquet (or val)")
    ],
    output_parquet: Annotated[
        Path, typer.Option(..., help="Output path for stage2_neutral_train.parquet (or val)")
    ],
    test_candidates_parquet: Annotated[
        Path | None,
        typer.Option(help="Path to stage1_candidate_items.parquet for 13-gram decontamination"),
    ] = None,
    exclude_neutral_parquet: Annotated[
        Path | None,
        typer.Option(
            help="Optional existing neutral Parquet whose source_doc_ids must be excluded (for val)"
        ),
    ] = None,
    seed: Annotated[int, typer.Option(help="Deterministic slice-offset seed")] = DEFAULT_SEED,
    split_tag: Annotated[str, typer.Option(help="Split tag for neutral item IDs")] = "train",
) -> None:
    """Build M4 FineWeb-Edu (P_j + C_j) length-matched neutral corpus with 13-gram filtering."""
    exclude_docs: set[str] = set()
    if exclude_neutral_parquet is not None:
        import polars as pl

        exclude_docs = {
            str(d) for d in pl.read_parquet(exclude_neutral_parquet)["source_doc_id"].to_list()
        }
    summary = build_neutral_matched_corpus(
        cot_parquet=cot_parquet,
        output_parquet=output_parquet,
        test_candidates_parquet=test_candidates_parquet,
        seed=seed,
        exclude_doc_ids=exclude_docs,
        split_tag=split_tag,
    )
    typer.echo(json.dumps(summary, indent=2))


@app.command("probe-gate-init")
def probe_gate_init_cmd(
    output_path: Annotated[
        Path, typer.Option(..., help="Output JSON path for probe_gate_init.json")
    ],
    train_parquet: Annotated[
        Path, typer.Option(..., help="Path to verified stage2_cot_train.parquet")
    ],
    val_parquet: Annotated[Path, typer.Option(..., help="Path to verified stage2_cot_val.parquet")],
    model_id: Annotated[str, typer.Option(help="Base student HF model ID or path")] = BASE_1B_ID,
    init_gate_as: Annotated[
        str,
        typer.Option(help="Comma-separated candidate a_init values to sweep"),
    ] = ",".join(str(x) for x in PROBE_DEFAULT_INIT_GATE_AS),
    num_grad_draws: Annotated[
        int, typer.Option(help="Independent effective-batch gradient draws per (a_init, k)")
    ] = PROBE_NUM_GRAD_DRAWS,
    seed: Annotated[int, typer.Option(help="Random seed")] = STAGE4_PRIMARY_SEED,
    max_seq_len: Annotated[int, typer.Option(help="Max sequence length")] = STAGE4_MAX_SEQ_LEN,
    micro_batch_size: Annotated[
        int, typer.Option(help="Per-step micro-batch size")
    ] = STAGE4_MICRO_BATCH_SIZE,
    grad_accum_steps: Annotated[
        int, typer.Option(help="Gradient accumulation steps (matches training)")
    ] = STAGE4_GRAD_ACCUM_STEPS,
    bf16: Annotated[
        bool, typer.Option("--bf16/--no-bf16", help="Use bf16 autocast on CUDA")
    ] = True,
    gradient_checkpointing: Annotated[
        bool,
        typer.Option(
            "--gradient-checkpointing/--no-gradient-checkpointing",
            help="Enable per-loop gradient checkpointing",
        ),
    ] = True,
    val_max_items: Annotated[
        int, typer.Option(help="Optional cap on val items (0 = evaluate all val items)")
    ] = 0,
) -> None:
    """Run read-only step-0 gate-init probe sweeping a_init across k=1..3 losses, kicks & grads."""
    parsed_as = tuple(float(tok.strip()) for tok in init_gate_as.split(",") if tok.strip())
    if not parsed_as:
        raise typer.BadParameter("--init-gate-as must contain at least one numeric value.")
    report = probe_gate_init(
        output_path=output_path,
        train_parquet=train_parquet,
        val_parquet=val_parquet,
        model_id_or_path=model_id,
        init_gate_as=parsed_as,
        num_grad_draws=num_grad_draws,
        seed=seed,
        max_seq_len=max_seq_len,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        bf16=bf16,
        gradient_checkpointing=gradient_checkpointing,
        val_max_items=val_max_items,
    )
    typer.echo(json.dumps(report, indent=2))


@app.command("pilot")
def pilot(
    output_dir: Annotated[
        Path, typer.Option(..., help="Directory for Milestone 3.5 pilot checkpoints & report")
    ],
    train_parquet: Annotated[
        Path, typer.Option(..., help="Path to verified stage2_cot_train.parquet")
    ],
    val_parquet: Annotated[Path, typer.Option(..., help="Path to verified stage2_cot_val.parquet")],
    metrics_path: Annotated[
        Path | None,
        typer.Option(help="Optional JSONL path for train_metrics (defaults to output_dir)"),
    ] = None,
    model_id: Annotated[str, typer.Option(help="Base student HF model ID or path")] = BASE_1B_ID,
    seed: Annotated[int, typer.Option(help="Random seed")] = STAGE4_PRIMARY_SEED,
    target_steps: Annotated[
        int | None,
        typer.Option(help="Target optimizer steps (default: 300 if init_gate_a!=0 else 150)"),
    ] = None,
    data_fraction: Annotated[
        float, typer.Option(help="Stratified subset fraction for pilot (default: 1.0 = full train)")
    ] = PILOT_DATA_FRACTION,
    max_seq_len: Annotated[int, typer.Option(help="Max sequence length")] = STAGE4_MAX_SEQ_LEN,
    micro_batch_size: Annotated[
        int, typer.Option(help="Per-step micro-batch size")
    ] = STAGE4_MICRO_BATCH_SIZE,
    grad_accum_steps: Annotated[
        int, typer.Option(help="Gradient accumulation steps")
    ] = STAGE4_GRAD_ACCUM_STEPS,
    lr_gate_a: Annotated[float, typer.Option(help="Loop gate `a` peak LR")] = STAGE4_LR_GATE_A,
    init_gate_a: Annotated[
        float, typer.Option(help="Trainer-side pre-open value for loop_gate_a (0.0 = default)")
    ] = STAGE4_INIT_GATE_A,
    gate_freeze_steps: Annotated[
        int, typer.Option(help="Optimizer steps to freeze loop_gate_a before unfreezing")
    ] = STAGE4_GATE_FREEZE_STEPS,
    gate_ramp_steps: Annotated[
        int, typer.Option(help="Linear ramp steps for loop_gate_a after unfreeze")
    ] = STAGE4_GATE_RAMP_STEPS,
    val_every_steps: Annotated[
        int, typer.Option(help="Steps between pilot validations (0 = epoch-fraction cadence)")
    ] = PILOT_VAL_EVERY_STEPS,
    bf16: Annotated[
        bool, typer.Option("--bf16/--no-bf16", help="Use bf16 autocast on CUDA")
    ] = True,
    use_8bit_adam: Annotated[
        bool | None,
        typer.Option(
            "--use-8bit-adam/--no-use-8bit-adam",
            help="Use bitsandbytes AdamW8bit (auto: True on CUDA, False on CPU)",
        ),
    ] = None,
    gradient_checkpointing: Annotated[
        bool,
        typer.Option(
            "--gradient-checkpointing/--no-gradient-checkpointing",
            help="Enable per-loop gradient checkpointing",
        ),
    ] = True,
    log_every_steps: Annotated[
        int, typer.Option(help="Steps between train_metrics.jsonl logs")
    ] = STAGE4_LOG_EVERY_STEPS,
    save_every_steps: Annotated[
        int, typer.Option(help="Steps between atomic latest/ resume checkpoints")
    ] = 50,
    resume: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Resume from output_dir/latest if present"),
    ] = True,
    measure_final_gate_grad_cos: Annotated[
        bool,
        typer.Option(
            "--measure-final-gate-grad-cos/--no-measure-final-gate-grad-cos",
            help="Measure 4-draw final k=3 gate_grad_cos diagnostic",
        ),
    ] = True,
) -> None:
    """Run Milestone 3.5 M5 stabilizer pilot and print the pass-gate report."""
    report = run_stabilizer_pilot(
        output_dir=output_dir,
        train_parquet=train_parquet,
        val_parquet=val_parquet,
        model_id_or_path=model_id,
        metrics_path=metrics_path,
        seed=seed,
        target_steps=target_steps,
        data_fraction=data_fraction,
        max_seq_len=max_seq_len,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        lr_gate_a=lr_gate_a,
        init_gate_a=init_gate_a,
        gate_freeze_steps=gate_freeze_steps,
        gate_ramp_steps=gate_ramp_steps,
        val_every_steps=val_every_steps,
        bf16=bf16,
        use_8bit_adam=use_8bit_adam,
        gradient_checkpointing=gradient_checkpointing,
        log_every_steps=log_every_steps,
        save_every_steps=save_every_steps,
        resume=resume,
        measure_final_gate_grad_cos=measure_final_gate_grad_cos,
    )
    typer.echo(json.dumps(report, indent=2))


@app.command("train")
def train(
    model_type: Annotated[
        ModelArm, typer.Option(..., help="Model arm to train: m3 (standard FT), m4 (neutral), m5")
    ],
    output_dir: Annotated[
        Path, typer.Option(..., help="Output directory for epoch checkpoints and metrics")
    ],
    train_parquet: Annotated[
        Path, typer.Option(..., help="Stage 2 train Parquet (CoT for m3/m5, neutral for m4)")
    ],
    val_parquet: Annotated[
        Path, typer.Option(..., help="Stage 2 val Parquet (CoT for m3/m5, neutral for m4)")
    ],
    metrics_path: Annotated[
        Path | None,
        typer.Option(help="Optional JSONL path for train_metrics (defaults to output_dir)"),
    ] = None,
    val_prompts_parquet: Annotated[
        Path | None,
        typer.Option(help="Optional stage2_val_prompts.parquet for epoch dev-EM checks"),
    ] = None,
    model_id: Annotated[str, typer.Option(help="Base student HF model ID or path")] = BASE_1B_ID,
    seed: Annotated[int, typer.Option(help="Random seed (42 or 137)")] = STAGE4_PRIMARY_SEED,
    num_epochs: Annotated[int, typer.Option(help="Number of epochs")] = STAGE4_NUM_EPOCHS,
    max_seq_len: Annotated[int, typer.Option(help="Max sequence length")] = STAGE4_MAX_SEQ_LEN,
    micro_batch_size: Annotated[
        int, typer.Option(help="Per-step micro-batch size")
    ] = STAGE4_MICRO_BATCH_SIZE,
    grad_accum_steps: Annotated[
        int, typer.Option(help="Gradient accumulation steps")
    ] = STAGE4_GRAD_ACCUM_STEPS,
    lr_backbone: Annotated[float, typer.Option(help="Backbone peak LR")] = STAGE4_LR_BACKBONE,
    lr_gate_a: Annotated[float, typer.Option(help="Loop gate `a` peak LR")] = STAGE4_LR_GATE_A,
    lr_anchor_step: Annotated[
        float, typer.Option(help="Anchor `beta` & `step_emb` peak LR")
    ] = STAGE4_LR_ANCHOR_STEP,
    weight_decay: Annotated[
        float, typer.Option(help="Backbone 2D weight decay")
    ] = STAGE4_WEIGHT_DECAY,
    warmup_ratio: Annotated[
        float, typer.Option(help="Linear warmup fraction")
    ] = STAGE4_WARMUP_RATIO,
    min_lr_ratio: Annotated[
        float, typer.Option(help="Cosine min LR fraction of peak")
    ] = STAGE4_MIN_LR_RATIO,
    max_grad_norm: Annotated[
        float, typer.Option(help="Gradient clipping norm")
    ] = STAGE4_MAX_GRAD_NORM,
    init_gate_a: Annotated[
        float, typer.Option(help="Trainer-side pre-open value for loop_gate_a (looped only)")
    ] = STAGE4_INIT_GATE_A,
    gate_freeze_steps: Annotated[
        int, typer.Option(help="Steps to freeze loop_gate_a before unfreezing (looped only)")
    ] = STAGE4_GATE_FREEZE_STEPS,
    gate_ramp_steps: Annotated[
        int, typer.Option(help="Linear ramp steps for loop_gate_a after unfreeze")
    ] = STAGE4_GATE_RAMP_STEPS,
    val_every_steps: Annotated[
        int, typer.Option(help="Steps between validations (0 = 0.5-epoch cadence)")
    ] = STAGE4_VAL_EVERY_STEPS,
    bf16: Annotated[
        bool, typer.Option("--bf16/--no-bf16", help="Use bf16 autocast on CUDA")
    ] = True,
    use_8bit_adam: Annotated[
        bool | None,
        typer.Option(
            "--use-8bit-adam/--no-use-8bit-adam",
            help="Use bitsandbytes AdamW8bit (auto: True on CUDA, False on CPU)",
        ),
    ] = None,
    gradient_checkpointing: Annotated[
        bool,
        typer.Option(
            "--gradient-checkpointing/--no-gradient-checkpointing",
            help="Enable gradient checkpointing",
        ),
    ] = True,
    log_every_steps: Annotated[
        int, typer.Option(help="Steps between train_metrics.jsonl logs")
    ] = STAGE4_LOG_EVERY_STEPS,
    save_every_steps: Annotated[
        int, typer.Option(help="Steps between atomic latest/ resume checkpoints")
    ] = 50,
    resume: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Resume from output_dir/latest if present"),
    ] = True,
    max_steps: Annotated[
        int | None, typer.Option(help="Optional early-stop optimizer step cap")
    ] = None,
    run_dev_em: Annotated[
        bool,
        typer.Option(
            "--run-dev-em/--no-run-dev-em",
            help="Run epoch dev exact-match check (requires --val-prompts-parquet)",
        ),
    ] = False,
    dev_em_max_items: Annotated[
        int, typer.Option(help="Max stratified val items for dev-EM check")
    ] = 100,
    dev_em_loop_k: Annotated[int, typer.Option(help="Loop depth k for looped dev-EM check")] = 3,
) -> None:
    """Run matched Stage 4 full fine-tuning for M3, M4, or M5 with Drive-safe resume."""
    cfg = TrainingConfig(
        model_type=model_type.value,
        output_dir=output_dir,
        train_parquet=train_parquet,
        val_parquet=val_parquet,
        metrics_path=metrics_path,
        val_prompts_parquet=val_prompts_parquet,
        model_id_or_path=model_id,
        seed=seed,
        num_epochs=num_epochs,
        max_seq_len=max_seq_len,
        micro_batch_size=micro_batch_size,
        grad_accum_steps=grad_accum_steps,
        lr_backbone=lr_backbone,
        lr_gate_a=lr_gate_a,
        lr_anchor_step=lr_anchor_step,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        min_lr_ratio=min_lr_ratio,
        max_grad_norm=max_grad_norm,
        init_gate_a=init_gate_a,
        gate_freeze_steps=gate_freeze_steps,
        gate_ramp_steps=gate_ramp_steps,
        val_every_steps=val_every_steps,
        bf16=bf16,
        use_8bit_adam=use_8bit_adam,
        gradient_checkpointing=gradient_checkpointing,
        log_every_steps=log_every_steps,
        save_every_steps=save_every_steps,
        resume=resume,
        max_steps=max_steps,
        run_dev_em=run_dev_em,
        dev_em_max_items=dev_em_max_items,
        dev_em_loop_k=dev_em_loop_k,
    )
    summary = run_training(cfg)
    typer.echo(json.dumps(summary, indent=2))


@app.command("eval-looped")
def eval_looped(
    candidates_parquet: Annotated[
        Path, typer.Option(..., help="Path to frozen stage1_candidate_items.parquet")
    ],
    checkpoint: Annotated[
        str, typer.Option(..., help="HF model ID (e.g. OLMo-2-0425-1B) or local checkpoint dir")
    ],
    model_id: Annotated[
        str, typer.Option(..., help="Canonical schema model tag (e.g. m2, m3, m4, m5)")
    ],
    output_parquet: Annotated[
        Path | None,
        typer.Option(help="Explicit output Parquet path for this run's shard"),
    ] = None,
    shards_dir: Annotated[
        Path | None,
        typer.Option(help="Directory where a unique per-run shard Parquet will be written"),
    ] = None,
    prompt_mode: Annotated[
        str, typer.Option(help="Plain-text prompt mode: 0shot or fewshot")
    ] = "0shot",
    seed: Annotated[int, typer.Option(help="Checkpoint seed tag (42 or 137)")] = DEFAULT_SEED,
    loop_k: Annotated[int, typer.Option(help="Number of looped Core passes (k >= 1)")] = 1,
    max_new_tokens: Annotated[int, typer.Option(help="Max generated tokens")] = MAX_NEW_TOKENS,
    batch_size: Annotated[
        int | None,
        typer.Option(help="Eval batch size (defaults to L4 k-capped size: 32/32/24/16)"),
    ] = None,
    max_kv_cache_gb: Annotated[
        float, typer.Option(help="KV budget per batch in GiB")
    ] = STAGE5_MAX_KV_CACHE_GIB,
    wave_size: Annotated[int, typer.Option(min=1, help="Items per atomic checkpoint")] = 256,
    stop_on_final_answer: Annotated[
        bool,
        typer.Option(
            "--stop-on-final-answer/--no-stop-on-final-answer",
            help=(
                "Evict sequence early on newline after the first non-empty `Final Answer: ...` "
                "line. Off by default: Stage 1 vLLM references never stopped early, and the "
                "answer extractor reads the LAST Final Answer line."
            ),
        ),
    ] = False,
    locked_only: Annotated[
        bool,
        typer.Option(
            "--locked-only/--all-candidates",
            help="Evaluate only the 6 locked benchmarks (5 locked BBH subtasks, 5,811 items)",
        ),
    ] = True,
    bf16: Annotated[
        bool, typer.Option("--bf16/--no-bf16", help="Use bfloat16 weights on CUDA")
    ] = True,
    compile_decode: Annotated[
        bool,
        typer.Option(
            "--compile-decode/--no-compile-decode",
            help="Enable opt-in torch.compile(mode='reduce-overhead') CUDA-graph decode on CUDA",
        ),
    ] = False,
    compile_dynamic: Annotated[
        bool,
        typer.Option(
            "--compile-dynamic/--no-compile-dynamic",
            help=(
                "Enable opt-in torch.compile(mode='default', dynamic=True) on static-KV decode "
                "with dynamic mid-batch eviction on CUDA"
            ),
        ),
    ] = False,
    stop_check_interval: Annotated[
        int,
        typer.Option(
            min=1,
            help="Decode steps between batched CPU EOS/stop checks (exact trimming preserved)",
        ),
    ] = STAGE5_STOP_CHECK_INTERVAL,
    tokenizer_path: Annotated[
        str | None,
        typer.Option(help="Optional tokenizer HF ID or directory override"),
    ] = None,
    revision: Annotated[
        str | None,
        typer.Option(help="Optional immutable Hugging Face commit SHA/revision pin"),
    ] = None,
    canonical_checkpoint_path: Annotated[
        str | None,
        typer.Option(help="Optional canonical checkpoint path when staged on local SSD"),
    ] = None,
    benchmarks: Annotated[
        list[str] | None,
        typer.Option(
            "--benchmark",
            "-b",
            help="Optional benchmark name(s) to evaluate (repeatable); defaults to all locked",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Re-evaluate and replace existing slices instead of skipping via resume",
        ),
    ] = False,
) -> None:
    """Run unified Stage 5 PyTorch greedy evaluation for M2-M5 at any loop depth k."""
    if output_parquet is not None and shards_dir is not None:
        raise typer.BadParameter("Specify only one of --output-parquet or --shards-dir.")
    if output_parquet is not None:
        target_path = output_parquet
    elif shards_dir is not None:
        target_path = stage1_shard_path(
            shards_dir,
            model_id=model_id,
            prompt_mode=prompt_mode,
            seed=seed,
            loop_k=loop_k,
        )
    else:
        raise typer.BadParameter("Specify one of --output-parquet or --shards-dir.")

    run_stage5_looped_eval(
        candidates_parquet=candidates_parquet,
        output_parquet=target_path,
        checkpoint_path=checkpoint,
        model_id=model_id,
        prompt_mode=prompt_mode,
        seed=seed,
        loop_k=loop_k,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        max_kv_cache_gb=max_kv_cache_gb,
        wave_size=wave_size,
        stop_on_final_answer_newline=stop_on_final_answer,
        bf16=bf16,
        compile_decode=compile_decode,
        compile_dynamic=compile_dynamic,
        stop_check_interval=stop_check_interval,
        tokenizer_id_or_path=tokenizer_path,
        revision=revision,
        canonical_checkpoint_path=canonical_checkpoint_path,
        benchmarks=benchmarks,
        locked_only=locked_only,
        overwrite=overwrite,
    )
    print_stage5_eval_summary(target_path)


@app.command("check-hf-parity")
def check_hf_parity(
    candidates_parquet: Annotated[Path, typer.Option(...)],
    vllm_parquet: Annotated[Path, typer.Option(...)],
    output_json: Annotated[Path, typer.Option(...)],
    compile_decode: Annotated[
        bool,
        typer.Option(
            "--compile-decode/--no-compile-decode",
            help="Validate opt-in torch.compile(mode='reduce-overhead') decode parity against HF",
        ),
    ] = False,
    compile_dynamic: Annotated[
        bool,
        typer.Option(
            "--compile-dynamic/--no-compile-dynamic",
            help="Validate opt-in torch.compile(mode='default', dynamic=True) decode parity vs HF",
        ),
    ] = False,
    stop_check_interval: Annotated[
        int,
        typer.Option(
            min=1,
            help="Decode steps between batched CPU EOS/stop checks",
        ),
    ] = STAGE5_STOP_CHECK_INTERVAL,
) -> None:
    """Diagnose native HF vs looped vs matched vLLM on the frozen 300-case sample."""
    from llm_looping.eval.parity import hf_diagnostic

    report = hf_diagnostic(
        candidates_parquet,
        vllm_parquet,
        compile_decode=compile_decode,
        compile_dynamic=compile_dynamic,
        stop_check_interval=stop_check_interval,
    )
    atomic_write_json(report, output_json)
    typer.echo(json.dumps({k: v for k, v in report.items() if k != "cases"}))


@app.command("check-parity")
def check_parity(
    vllm_parquet: Annotated[
        Path, typer.Option(..., help="Path to Stage 1/matched vLLM predictions Parquet")
    ],
    candidates_parquet: Annotated[
        Path | None, typer.Option(help="Enforce full matched Stage 5 parity")
    ] = None,
    hf_diagnostic_json: Annotated[
        Path | None,
        typer.Option(
            help="Phase 2A native HF diagnostic JSON (enables formal Two-Tier Parity Gate)"
        ),
    ] = None,
    pytorch_parquets: Annotated[
        list[Path] | None,
        typer.Option("--pytorch-parquet", help="PyTorch M2 k=1 shard Parquet path (repeatable)"),
    ] = None,
    pytorch_shards_dir: Annotated[
        Path | None,
        typer.Option(help="Directory of PyTorch shards (filtered by --pytorch-model-id)"),
    ] = None,
    pytorch_model_id: Annotated[
        str, typer.Option(help="Model tag in PyTorch predictions to check")
    ] = "m2",
    vllm_model_id: Annotated[
        str, typer.Option(help="Model ID in vLLM reference predictions")
    ] = BASE_1B_ID,
    max_acc_diff_pp: Annotated[
        float, typer.Option(help="Max allowed accuracy difference in percentage points")
    ] = STAGE5_PARITY_MAX_ACC_DIFF_PP,
    min_exact_agreement: Annotated[
        float | None,
        typer.Option(
            help="Min exact extracted-answer agreement (0..1; default 0.90 two-tier, 0.97 legacy)"
        ),
    ] = None,
    min_correct_agreement: Annotated[
        float | None,
        typer.Option(
            help="Min per-mode/per-benchmark is_correct agreement (default 0.95 two-tier)"
        ),
    ] = None,
    min_overall_correct_agreement: Annotated[
        float | None,
        typer.Option(help="Min overall is_correct agreement (default 0.97 two-tier)"),
    ] = None,
    min_mcnemar_p: Annotated[
        float | None,
        typer.Option(help="Min exact two-sided McNemar p-value (default 0.01 two-tier)"),
    ] = None,
    min_hf_exact_agreement: Annotated[
        float, typer.Option(help="Tier-1 min exact-answer agreement vs native HF generate()")
    ] = STAGE5_PARITY_HF_MIN_EXACT_AGREEMENT,
    max_hf_first_logit_abs: Annotated[
        float, typer.Option(help="Tier-1 max abs first-token logit diff vs native HF")
    ] = STAGE5_PARITY_HF_MAX_FIRST_LOGIT_ABS,
    output_json: Annotated[
        Path | None, typer.Option(help="Optional path to save parity_report.json")
    ] = None,
) -> None:
    """Verify Milestone 5 M2 (k=1) PyTorch vs matched vLLM (+ optional Tier-1 native HF) gate."""
    import polars as pl

    two_tier = hf_diagnostic_json is not None
    if two_tier and candidates_parquet is None:
        raise typer.BadParameter("--hf-diagnostic-json requires --candidates-parquet.")

    eff_min_exact = (
        min_exact_agreement
        if min_exact_agreement is not None
        else (
            STAGE5_PARITY_VLLM_MIN_EXACT_AGREEMENT
            if two_tier
            else STAGE5_PARITY_MIN_EXACT_AGREEMENT
        )
    )
    eff_min_correct = (
        min_correct_agreement
        if min_correct_agreement is not None
        else (STAGE5_PARITY_VLLM_MIN_CORRECT_AGREEMENT if two_tier else None)
    )
    eff_min_overall_correct = (
        min_overall_correct_agreement
        if min_overall_correct_agreement is not None
        else (STAGE5_PARITY_VLLM_MIN_OVERALL_CORRECT_AGREEMENT if two_tier else None)
    )
    eff_min_mcnemar_p = (
        min_mcnemar_p
        if min_mcnemar_p is not None
        else (STAGE5_PARITY_VLLM_MIN_MCNEMAR_P if two_tier else None)
    )

    paths: list[Path] = list(pytorch_parquets or ())
    if output_json is not None and candidates_parquet is not None:
        atomic_write_json({"passed": False, "reason": "Incomplete validation"}, output_json)
    if pytorch_shards_dir is not None:
        pattern = f"{pytorch_model_id}__*.parquet" if candidates_parquet else "*.parquet"
        paths.extend(sorted(p for p in pytorch_shards_dir.glob(pattern) if p.is_file()))
    if not paths:
        raise typer.BadParameter("Specify --pytorch-parquet (repeatable) or --pytorch-shards-dir.")

    pt_df = pl.concat([pl.read_parquet(p) for p in paths], how="vertical")
    vllm_df = pl.read_parquet(vllm_parquet)
    hf_summary: dict[str, object] | None = None
    if candidates_parquet is not None:
        from llm_looping.eval.parity import validate_full_run, verify_hf_diagnostic

        if set(pt_df["model_id"]) != {pytorch_model_id} or set(vllm_df["model_id"]) != {
            vllm_model_id
        }:
            raise typer.BadParameter("Matched parity requires M2-only inputs")
        fingerprints = validate_full_run(
            candidates_parquet, vllm_parquet, paths, pt_df, vllm_df, diagnostic=hf_diagnostic_json
        )
        if hf_diagnostic_json is not None:
            hf_summary = verify_hf_diagnostic(
                candidates_parquet,
                vllm_parquet,
                hf_diagnostic_json,
                max_first_logit_abs=max_hf_first_logit_abs,
                min_hf_exact_agreement=min_hf_exact_agreement,
            )
    report = verify_vllm_parity(
        pt_df,
        vllm_df,
        pytorch_model_id=pytorch_model_id,
        vllm_model_id=vllm_model_id,
        max_acc_diff_pp=max_acc_diff_pp,
        min_exact_agreement=eff_min_exact,
        min_correct_agreement=eff_min_correct,
        min_overall_correct_agreement=eff_min_overall_correct,
        min_mcnemar_p=eff_min_mcnemar_p,
        enforce_per_benchmark_acc_diff=two_tier,
        # Every locked benchmark present in the vLLM reference must also be in the PyTorch run
        required_benchmarks=sorted(
            set(vllm_df.filter(pl.col("model_id") == vllm_model_id)["benchmark"].to_list())
            & {
                *IN_DOMAIN_BENCHMARKS,
                *NEAR_OOD_BENCHMARKS,
                *FAR_OOD_BENCHMARKS,
                *CONTROL_BENCHMARKS,
            }
        ),
    )
    payload = report.to_dict()
    if candidates_parquet is not None:
        payload["inputs"] = fingerprints
    if hf_summary is not None:
        payload["protocol"] = "two_tier_v1"
        payload["hf_diagnostic"] = hf_summary
        payload["vllm_passed"] = report.passed
        payload["passed"] = bool(report.passed and bool(hf_summary["passed"]))
    if output_json is not None:
        atomic_write_json(payload, output_json)
    typer.echo(json.dumps(payload, indent=2))
    if not payload["passed"]:
        raise typer.Exit(code=1)


@app.command("merge-evals")
def merge_evals(
    shards_dir: Annotated[
        Path, typer.Option(..., help="Directory containing Stage 5 1B shard Parquets")
    ],
    output_parquet: Annotated[
        Path, typer.Option(..., help="Output path for canonical eval_predictions.parquet")
    ],
    stage1_predictions: Annotated[
        Path | None,
        typer.Option(
            help="Optional stage1_baseline_predictions.parquet to append M1/13B/7B references"
        ),
    ] = None,
    locked_only: Annotated[
        bool,
        typer.Option(
            "--locked-only/--all-candidates",
            help="Filter merged rows to the 6 locked benchmarks (5 locked BBH subtasks)",
        ),
    ] = True,
    candidates_parquet: Annotated[
        Path | None,
        typer.Option(
            help="Frozen stage1_candidate_items.parquet; every run must cover its locked items"
        ),
    ] = None,
) -> None:
    """Merge Stage 5 1B evaluation shards (+ optional Stage 1 references) into one Parquet."""
    merge_stage5_eval_shards(
        shards_dir=shards_dir,
        merged_output=output_parquet,
        stage1_predictions_parquet=stage1_predictions,
        locked_only=locked_only,
        candidates_parquet=candidates_parquet,
    )
    print_stage5_eval_summary(output_parquet)


@app.command("probe")
def probe_cmd(
    candidates_parquet: Annotated[
        Path, typer.Option(..., help="Path to frozen stage1_candidate_items.parquet")
    ],
    checkpoint: Annotated[
        str, typer.Option(..., help="HF model ID or local LoopedOLMo2 checkpoint directory")
    ],
    model_id: Annotated[str, typer.Option(..., help="Canonical model tag (e.g. m2, m4, m5)")],
    output_parquet: Annotated[
        Path, typer.Option(..., help="Output Parquet path for this model's loop_probes shard")
    ],
    prompt_mode: Annotated[
        str, typer.Option(help="Plain-text prompt mode: 0shot or fewshot")
    ] = "0shot",
    seed: Annotated[int, typer.Option(help="Checkpoint seed tag")] = DEFAULT_SEED,
    max_k: Annotated[int, typer.Option(help="Max loop depth k to probe")] = (
        STAGE5_PROBE_DEFAULT_MAX_K
    ),
    items_per_benchmark: Annotated[
        int, typer.Option(help="Stratified prompts per locked benchmark (default 25 -> 150 total)")
    ] = STAGE5_PROBE_ITEMS_PER_BENCHMARK,
    batch_size: Annotated[int, typer.Option(help="Probe forward batch size")] = 8,
    bf16: Annotated[
        bool, typer.Option("--bf16/--no-bf16", help="Use bfloat16 weights on CUDA")
    ] = True,
    tokenizer_path: Annotated[
        str | None, typer.Option(help="Optional tokenizer HF ID or directory override")
    ] = None,
) -> None:
    """Collect single-pass per-loop hidden-state and early-exit activation probes."""
    df = run_checkpoint_probes(
        checkpoint_path=checkpoint,
        candidates_parquet=candidates_parquet,
        output_parquet=output_parquet,
        model_id=model_id,
        prompt_mode=prompt_mode,
        seed=seed,
        max_k=max_k,
        items_per_benchmark=items_per_benchmark,
        batch_size=batch_size,
        bf16=bf16,
        tokenizer_id_or_path=tokenizer_path,
    )
    typer.echo(
        json.dumps(
            {
                "output_parquet": str(output_parquet),
                "model_id": model_id,
                "seed": seed,
                "max_k": max_k,
                "rows": df.height,
                "prompts": df["item_id"].n_unique(),
            },
            indent=2,
        )
    )


@app.command("merge-probes")
def merge_probes(
    shards_dir: Annotated[
        Path, typer.Option(..., help="Directory containing per-model loop_probes shard Parquets")
    ],
    output_parquet: Annotated[
        Path, typer.Option(..., help="Output path for canonical loop_probes.parquet")
    ],
) -> None:
    """Merge per-model loop_probes shard Parquets into one canonical loop_probes.parquet."""
    merged = merge_loop_probe_shards(shards_dir=shards_dir, merged_output=output_parquet)
    typer.echo(
        json.dumps(
            {
                "output_parquet": str(output_parquet),
                "rows": merged.height,
                "models": sorted(str(m) for m in merged["model_id"].unique().to_list()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    app()
