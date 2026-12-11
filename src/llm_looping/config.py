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
