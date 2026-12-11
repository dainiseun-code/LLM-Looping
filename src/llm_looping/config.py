"""Canonical model, dataset, decoding, and schema configuration for LLM-Looping."""

from __future__ import annotations

from pathlib import Path

import polars as pl

# Locked AllenAI OLMo-2 model family IDs (docs/decisions.md §1–2)
M1_TEACHER_ID = "allenai/OLMo-2-0325-32B-Instruct"
REF_13B_ID = "allenai/OLMo-2-1124-13B-Instruct"
REF_7B_ID = "allenai/OLMo-2-1124-7B-Instruct"
BASE_1B_ID = "allenai/OLMo-2-0425-1B"

# Expected OLMo-2-0425-1B geometry (verified in Milestone 1 prompt audit)
EXPECTED_1B_MAX_CONTEXT = 4096
EXPECTED_1B_NUM_LAYERS = 16
EXPECTED_1B_HIDDEN_SIZE = 2048
EXPECTED_OLMO2_VOCAB_SIZE = 100352

# Locked Stage 1 & Stage 5 deterministic greedy decoding settings
TEMPERATURE = 0.0
DO_SAMPLE = False
MAX_NEW_TOKENS = 1024
MAX_CONTEXT_TOKENS = 4096
DEFAULT_FEW_SHOT_K = 3
DEFAULT_SEED = 42

# Locked held-out test sizes
BOARDGAMEQA_TEST_SIZE = 500
TABFACT_TEST_COMPLEX_SIZE = 1000
MMLU_ITEMS_PER_SUBJECT = 10  # 57 subjects x 10 = 570
VAL_PER_TASK_SIZE = 250  # 500 total

# Locked Stage 2 CoT distillation & neutral-matching constants (docs/decisions.md §4)
STAGE2_BGQA_CELL_CAP = 160  # max per (depth, subset, label) cell
STAGE2_TABFACT_CLASS_CAP = 3000  # max per class (6,000 max, further capped <= BoardgameQA total)
STAGE2_TABFACT_MAX_PER_TABLE = 3  # max verified traces per TabFact table_id
STAGE2_TABFACT_CANDIDATE_POOL_PER_CLASS = 5000  # oversampled greedy 1-pass candidate pool
STAGE2_DEPTH3_MAX_RETRIES = 3  # stochastic retries on failed depth-3 proof-checked items only
STAGE2_RETRY_TEMPERATURE = 0.7
STAGE2_RETRY_TOP_P = 0.9
FINEWEB_EDU_DATASET_REPO = "HuggingFaceFW/fineweb-edu"
FINEWEB_EDU_SUBSET = "sample-10BT"
DECONTAM_NGRAM_N = 13

# Locked Stage 4 matched training & Milestone 3.5 pilot hyperparameters (docs/decisions.md §6)
STAGE4_MAX_SEQ_LEN = 1536  # locked from Stage 2 verified prompt + CoT p99 = 1,445
STAGE4_NUM_EPOCHS = 3
STAGE4_MICRO_BATCH_SIZE = 2
STAGE4_GRAD_ACCUM_STEPS = 16  # effective_batch_size = 32
STAGE4_LR_BACKBONE = 2e-5
STAGE4_LR_GATE_A = 2e-3
STAGE4_LR_ANCHOR_STEP = 5e-4
STAGE4_WEIGHT_DECAY = 0.01
STAGE4_ADAM_BETAS: tuple[float, float] = (0.9, 0.95)
STAGE4_ADAM_EPS = 1e-8
STAGE4_WARMUP_RATIO = 0.05
STAGE4_MIN_LR_RATIO = 0.10
STAGE4_MAX_GRAD_NORM = 1.0
STAGE4_TRAIN_LOOP_KS: tuple[int, ...] = (1, 2, 3)
STAGE4_PRIMARY_SEED = 42
STAGE4_SECOND_SEED = 137
STAGE4_LOG_EVERY_STEPS = 10
STAGE4_VAL_EVERY_EPOCHS = 0.5

# Milestone 3.5 M5 stabilizer pilot gate thresholds (docs/implementation-plan.md §3D)
PILOT_TARGET_STEPS = 150
PILOT_DATA_FRACTION = 0.15
PILOT_MIN_MEAN_ABS_ALPHA = 0.02
PILOT_MIN_MAX_ABS_ALPHA = 0.05
PILOT_MIN_VAL_LOSS_GAIN = 0.01
PILOT_MAX_GRAD_NORM_ABS = 50.0
PILOT_MAX_GRAD_NORM_SPIKE_MULT = 10.0

# Locked dataset provenance (no silent fallbacks)
BBH_DATASET_REPO = "maveriq/bigbenchhard"
BBH_DATASET_REVISION = "a493490a030bfe06c7baa2db022263afbfa04cfb"
TABFACT_DATASET_REPO = "wenhu/tab_fact"
TABFACT_DATASET_REVISION = "refs/convert/parquet"

# BBH candidate algorithmic subtasks (4 default + 4 backup; finalized at Step 1 lock)
BBH_DEFAULT_SUBTASKS: tuple[str, ...] = (
    "tracking_shuffled_objects_five_objects",
    "logical_deduction_five_objects",
    "boolean_expressions",
    "navigate",
)
BBH_BACKUP_SUBTASKS: tuple[str, ...] = (
    "tracking_shuffled_objects_seven_objects",
    "logical_deduction_seven_objects",
    "web_of_lies",
    "dyck_languages",
)
BBH_ALL_CANDIDATES: tuple[str, ...] = BBH_DEFAULT_SUBTASKS + BBH_BACKUP_SUBTASKS
# Final 5 non-collapsed BBH subtasks locked after Step 1 baseline sweep (1,250 items total)
BBH_LOCKED_SUBTASKS: tuple[str, ...] = (
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "navigate",
    "web_of_lies",
    "boolean_expressions",
)

BBH_ANSWER_TYPES: dict[str, str] = {
    "tracking_shuffled_objects_five_objects": "mcq_letter",
    "logical_deduction_five_objects": "mcq_letter",
    "boolean_expressions": "bool_tf",
    "navigate": "bool_yn",
    "tracking_shuffled_objects_seven_objects": "mcq_letter",
    "logical_deduction_seven_objects": "mcq_letter",
    "web_of_lies": "bool_yn",
    "dyck_languages": "dyck",
}

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "llm_looping"

# Canonical per-question evaluation schema (docs/implementation-plan.md §3B)
EVAL_PREDICTIONS_SCHEMA: dict[str, pl.DataType] = {
    "item_id": pl.Utf8(),
    "tier": pl.Utf8(),
    "benchmark": pl.Utf8(),
    "subtask": pl.Utf8(),
    "model_id": pl.Utf8(),
    "seed": pl.Int64(),
    "prompt_mode": pl.Utf8(),
    "loop_k": pl.Int64(),
    "y_true": pl.Utf8(),
    "pred_raw": pl.Utf8(),
    "pred_extracted": pl.Utf8(),
    "is_correct": pl.Int64(),
    "prompt_tokens": pl.Int64(),
    "gen_tokens": pl.Int64(),
    "rule_depth": pl.Int64(),
    "bgqa_subset": pl.Utf8(),
    "table_rows": pl.Int64(),
    "mmlu_subject": pl.Utf8(),
}

# Candidate items schema written by Milestone 1 audit & consumed by Colab Stage 1 baseline runner
CANDIDATE_ITEMS_SCHEMA: dict[str, pl.DataType] = {
    "item_id": pl.Utf8(),
    "tier": pl.Utf8(),
    "benchmark": pl.Utf8(),
    "subtask": pl.Utf8(),
    "answer_type": pl.Utf8(),
    "valid_choices": pl.Utf8(),
    "question_body": pl.Utf8(),
    "y_true": pl.Utf8(),
    "prompt_0shot_plain": pl.Utf8(),
    "prompt_0shot_chat": pl.Utf8(),
    "prompt_fewshot_plain": pl.Utf8(),
    "fewshot_mode": pl.Utf8(),
    "tokens_0shot_plain": pl.Int64(),
    "tokens_0shot_chat": pl.Int64(),
    "tokens_fewshot_plain": pl.Int64(),
    "rule_depth": pl.Int64(),
    "bgqa_subset": pl.Utf8(),
    "table_id": pl.Utf8(),
    "table_rows": pl.Int64(),
    "mmlu_subject": pl.Utf8(),
}

# Canonical per-(prompt, loop_step) activation probe schema (docs/decisions.md §4, plan §3E)
LOOP_PROBES_SCHEMA: dict[str, pl.DataType] = {
    "item_id": pl.Utf8(),
    "benchmark": pl.Utf8(),
    "model_id": pl.Utf8(),
    "seed": pl.Int64(),
    "max_k": pl.Int64(),
    "loop_step": pl.Int64(),
    "cos_sim_prev": pl.Float64(),
    "cos_sim_prelude": pl.Float64(),
    "norm_h": pl.Float64(),
    "delta_norm": pl.Float64(),
    "early_exit_top1_id": pl.Int64(),
    "early_exit_top1_prob": pl.Float64(),
    "early_exit_entropy": pl.Float64(),
    "early_exit_kl_to_final": pl.Float64(),
    "mean_abs_alpha": pl.Float64(),
    "max_abs_alpha": pl.Float64(),
    "mean_abs_beta": pl.Float64(),
    "step_emb_norm_ratio": pl.Float64(),
}

# Stage 2 verified 0-shot CoT training & validation traces (M3/M5; exemplars stripped)
STAGE2_COT_SCHEMA: dict[str, pl.DataType] = {
    "item_id": pl.Utf8(),
    "split": pl.Utf8(),
    "benchmark": pl.Utf8(),
    "subtask": pl.Utf8(),
    "answer_type": pl.Utf8(),
    "question_body": pl.Utf8(),
    "prompt_text": pl.Utf8(),
    "completion_text": pl.Utf8(),
    "y_true": pl.Utf8(),
    "pred_extracted": pl.Utf8(),
    "is_correct": pl.Int64(),
    "proof_passed": pl.Int64(),
    "attempt_index": pl.Int64(),
    "prompt_tokens": pl.Int64(),
    "completion_tokens": pl.Int64(),
    "total_tokens": pl.Int64(),
    "rule_depth": pl.Int64(),
    "bgqa_subset": pl.Utf8(),
    "table_id": pl.Utf8(),
    "table_rows": pl.Int64(),
    "table_num_overlap": pl.Float64(),
}

# Stage 2 unfiltered 500-item validation prompts (250 BoardgameQA + 250 TabFact) for dev EM checks
STAGE2_VAL_PROMPTS_SCHEMA: dict[str, pl.DataType] = {
    "item_id": pl.Utf8(),
    "split": pl.Utf8(),
    "benchmark": pl.Utf8(),
    "subtask": pl.Utf8(),
    "answer_type": pl.Utf8(),
    "question_body": pl.Utf8(),
    "y_true": pl.Utf8(),
    "prompt_0shot_plain": pl.Utf8(),
    "prompt_fewshot_plain": pl.Utf8(),
    "rule_depth": pl.Int64(),
    "bgqa_subset": pl.Utf8(),
    "table_id": pl.Utf8(),
    "table_rows": pl.Int64(),
    "gold_proof": pl.Utf8(),
}

# Stage 2 M4 FineWeb-Edu (P_j + C_j) length-matched neutral corpus schema
STAGE2_NEUTRAL_SCHEMA: dict[str, pl.DataType] = {
    "item_id": pl.Utf8(),
    "matched_cot_item_id": pl.Utf8(),
    "source_doc_id": pl.Utf8(),
    "input_ids": pl.List(pl.Int64()),
    "prompt_tokens": pl.Int64(),
    "completion_tokens": pl.Int64(),
    "total_tokens": pl.Int64(),
    "text": pl.Utf8(),
}
