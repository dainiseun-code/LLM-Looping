"""Fast CPU fp32 tests for Milestone 4 trainer, 3-group optimizer, pilot, and checkpointing."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
from transformers import AutoModelForCausalLM, Olmo2Config, Olmo2ForCausalLM
from typer.testing import CliRunner

from llm_looping.cli import app as cli_app
from llm_looping.config import (
    STAGE2_COT_SCHEMA,
    STAGE2_NEUTRAL_SCHEMA,
    STAGE2_VAL_PROMPTS_SCHEMA,
    STAGE4_LR_ANCHOR_STEP,
    STAGE4_LR_BACKBONE,
    STAGE4_LR_GATE_A,
    STAGE4_WEIGHT_DECAY,
)
from llm_looping.models.looped_olmo2 import LoopedOLMo2, LoopPartition
from llm_looping.train.checkpointing import (
    CHECKPOINT_META_FILENAME,
    LATEST_CHECKPOINT_DIRNAME,
    RESUME_STATE_FILENAME,
    TRAIN_METRICS_FILENAME,
    MetricsLogger,
    TrainingResumeState,
    find_latest_resume_checkpoint,
    load_resume_checkpoint,
    save_checkpoint,
)
from llm_looping.train.trainer import (
    PILOT_REPORT_FILENAME,
    PROBE_REPORT_FILENAME,
    TRAIN_SUMMARY_FILENAME,
    TrainingConfig,
    _forward_model,
    build_optimizer,
    build_optimizer_param_groups,
    build_warmup_cosine_scheduler,
    compute_alpha_delta_rms,
    compute_alpha_path_metrics,
    compute_chunked_supervised_loss,
    compute_supervised_loss,
    compute_warmup_cosine_scale,
    enable_backbone_checkpointing,
    evaluate_dev_exact_match,
    evaluate_pilot_gates,
    gate_lr_scale,
    load_stage4_examples,
    probe_gate_init,
    run_stabilizer_pilot,
    run_training,
)


class _WordHashTokenizer:
    """Deterministic tiny whitespace tokenizer for fast CPU tests (no HF download)."""

    pad_token_id: int = 0
    eos_token_id: int | None = 1

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self._id_to_word: dict[int, str] = {0: "<pad>", 1: "<eos>"}
        self._word_to_id: dict[str, int] = {"<pad>": 0, "<eos>": 1}
        self._next_id = 2

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for tok in text.split():
            if tok not in self._word_to_id:
                tid = self._next_id
                self._next_id = 2 + ((self._next_id - 1) % (self.vocab_size - 2))
                self._word_to_id[tok] = tid
                self._id_to_word[tid] = tok
            ids.append(self._word_to_id[tok])
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        words: list[str] = []
        for tid in token_ids:
            if skip_special_tokens and tid in (self.pad_token_id, self.eos_token_id):
                continue
            words.append(self._id_to_word.get(int(tid), f"tok{tid}"))
        return " ".join(words)


def _tiny_olmo2_config(
    *,
    num_hidden_layers: int = 8,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_attention_heads: int = 4,
    vocab_size: int = 128,
) -> Olmo2Config:
    return Olmo2Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_attention_heads,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=1,
    )


def _make_tiny_looped(
    seed: int = 42,
    *,
    num_hidden_layers: int = 8,
    partition: LoopPartition | None = None,
    loop_gradient_checkpointing: bool = False,
) -> tuple[Olmo2ForCausalLM, LoopedOLMo2]:
    torch.manual_seed(seed)
    cfg = _tiny_olmo2_config(num_hidden_layers=num_hidden_layers)
    base = AutoModelForCausalLM.from_config(cfg)
    assert isinstance(base, Olmo2ForCausalLM)
    base.float()
    base.config.use_cache = False
    part = partition if partition is not None else LoopPartition(2, 4, 2)
    looped = LoopedOLMo2(
        base,
        partition=part,
        loop_gradient_checkpointing=loop_gradient_checkpointing,
    ).to(dtype=torch.float32)
    return base, looped


def _write_synthetic_stage2_parquets(
    root: Path,
    tokenizer: _WordHashTokenizer,
    *,
    n_train: int = 12,
    n_val: int = 4,
) -> dict[str, Path]:
    """Write minimal valid Stage 2 CoT, Neutral, and Val-Prompt Parquets with exact token parity."""
    assert tokenizer.eos_token_id is not None
    eos_id = tokenizer.eos_token_id
    cot_train_rows: list[dict[str, object]] = []
    neutral_train_rows: list[dict[str, object]] = []

    for i in range(n_train):
        bench = "boardgameqa" if i % 2 == 0 else "tabfact"
        label = "proved" if bench == "boardgameqa" else "entailed"
        prompt = f"Problem {i} rule check alpha beta gamma Reasoning:"
        completion = f"Step {i} chain deduction Final Answer: {label}"
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(completion, add_special_tokens=False) + [eos_id]
        cot_train_rows.append(
            {
                "item_id": f"{bench}_tr_{i}",
                "split": "train",
                "benchmark": bench,
                "subtask": "BoardgameQA-Main-depth2" if bench == "boardgameqa" else "tabfact:train",
                "answer_type": "boardgameqa" if bench == "boardgameqa" else "tabfact",
                "question_body": f"Question {i}",
                "prompt_text": prompt,
                "completion_text": completion,
                "y_true": label,
                "pred_extracted": label,
                "is_correct": 1,
                "proof_passed": 1,
                "attempt_index": 0,
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(c_ids),
                "total_tokens": len(p_ids) + len(c_ids),
                "rule_depth": 2 if bench == "boardgameqa" else None,
                "bgqa_subset": "BoardgameQA-Main-depth2" if bench == "boardgameqa" else None,
                "table_id": None if bench == "boardgameqa" else f"t_{i}",
                "table_rows": None if bench == "boardgameqa" else 4,
                "table_num_overlap": None if bench == "boardgameqa" else 1.0,
            }
        )
        neutral_ids = [((i * 7 + t) % 100) + 5 for t in range(len(p_ids) + len(c_ids))]
        neutral_train_rows.append(
            {
                "item_id": f"neutral_train_{i}",
                "matched_cot_item_id": f"{bench}_tr_{i}",
                "source_doc_id": f"doc_tr_{i}",
                "input_ids": neutral_ids,
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(c_ids),
                "total_tokens": len(neutral_ids),
                "text": f"neutral text {i}",
            }
        )

    cot_val_rows: list[dict[str, object]] = []
    neutral_val_rows: list[dict[str, object]] = []
    val_prompt_rows: list[dict[str, object]] = []
    for i in range(n_val):
        bench = "boardgameqa" if i % 2 == 0 else "tabfact"
        label = "proved" if bench == "boardgameqa" else "entailed"
        prompt = f"Val {i} rule check Reasoning:"
        fewshot = f"Example 1 Final Answer: {label}\n{prompt}"
        completion = f"Val step {i} Final Answer: {label}"
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(completion, add_special_tokens=False) + [eos_id]
        cot_val_rows.append(
            {
                "item_id": f"{bench}_va_{i}",
                "split": "val",
                "benchmark": bench,
                "subtask": "BoardgameQA-Main-depth2" if bench == "boardgameqa" else "tabfact:val",
                "answer_type": "boardgameqa" if bench == "boardgameqa" else "tabfact",
                "question_body": f"Val Question {i}",
                "prompt_text": prompt,
                "completion_text": completion,
                "y_true": label,
                "pred_extracted": label,
                "is_correct": 1,
                "proof_passed": 1,
                "attempt_index": 0,
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(c_ids),
                "total_tokens": len(p_ids) + len(c_ids),
                "rule_depth": 2 if bench == "boardgameqa" else None,
                "bgqa_subset": "BoardgameQA-Main-depth2" if bench == "boardgameqa" else None,
                "table_id": None if bench == "boardgameqa" else f"vt_{i}",
                "table_rows": None if bench == "boardgameqa" else 4,
                "table_num_overlap": None if bench == "boardgameqa" else 1.0,
            }
        )
        neutral_ids = [((i * 11 + t) % 100) + 5 for t in range(len(p_ids) + len(c_ids))]
        neutral_val_rows.append(
            {
                "item_id": f"neutral_val_{i}",
                "matched_cot_item_id": f"{bench}_va_{i}",
                "source_doc_id": f"doc_va_{i}",
                "input_ids": neutral_ids,
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(c_ids),
                "total_tokens": len(neutral_ids),
                "text": f"neutral val text {i}",
            }
        )
        val_prompt_rows.append(
            {
                "item_id": f"{bench}_va_{i}",
                "split": "val",
                "benchmark": bench,
                "subtask": "BoardgameQA-Main-depth2" if bench == "boardgameqa" else "tabfact:val",
                "answer_type": "boardgameqa" if bench == "boardgameqa" else "tabfact",
                "question_body": f"Val Question {i}",
                "y_true": label,
                "prompt_0shot_plain": prompt,
                "prompt_fewshot_plain": fewshot,
                "rule_depth": 2 if bench == "boardgameqa" else None,
                "bgqa_subset": "BoardgameQA-Main-depth2" if bench == "boardgameqa" else None,
                "table_id": None if bench == "boardgameqa" else f"vt_{i}",
                "table_rows": None if bench == "boardgameqa" else 4,
                "gold_proof": "Fact 1." if bench == "boardgameqa" else None,
            }
        )

    paths = {
        "cot_train": root / "stage2_cot_train.parquet",
        "cot_val": root / "stage2_cot_val.parquet",
        "neutral_train": root / "stage2_neutral_train.parquet",
        "neutral_val": root / "stage2_neutral_val.parquet",
        "val_prompts": root / "stage2_val_prompts.parquet",
    }
    pl.DataFrame(cot_train_rows, schema=STAGE2_COT_SCHEMA).write_parquet(paths["cot_train"])
    pl.DataFrame(cot_val_rows, schema=STAGE2_COT_SCHEMA).write_parquet(paths["cot_val"])
    pl.DataFrame(neutral_train_rows, schema=STAGE2_NEUTRAL_SCHEMA).write_parquet(
        paths["neutral_train"]
    )
    pl.DataFrame(neutral_val_rows, schema=STAGE2_NEUTRAL_SCHEMA).write_parquet(paths["neutral_val"])
    pl.DataFrame(val_prompt_rows, schema=STAGE2_VAL_PROMPTS_SCHEMA).write_parquet(
        paths["val_prompts"]
    )
    return paths


def test_metrics_logger_roundtrip(tmp_path: Path) -> None:
    """MetricsLogger writes flush-safe JSONL records and reads them back cleanly."""
    log_path = tmp_path / "train_metrics.jsonl"
    logger = MetricsLogger(log_path)
    assert logger.read_all() == []

    logger.log({"record_type": "train", "step": 1, "train_loss": 2.5})
    logger.log({"record_type": "val", "step": 5, "val_loss_k1": 2.1, "val_loss_k3": 2.0})

    records = logger.read_all()
    assert len(records) == 2
    assert records[0]["step"] == 1
    assert records[1]["val_loss_k3"] == 2.0


def test_checkpoint_save_and_resume_state_roundtrip_looped_and_base(tmp_path: Path) -> None:
    """save_checkpoint + load_resume_checkpoint restore weights, stabilizers, opt, sched, RNG."""
    _, model_a = _make_tiny_looped(seed=11)
    with torch.no_grad():
        model_a.loop_gate_a.fill_(0.25)
        model_a.prelude_anchor_beta.fill_(-0.08)
        model_a.refinement_step_emb.fill_(0.05)

    opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-3)
    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, lr_lambda=lambda s: 1.0 / (s + 1))

    inp = torch.randint(2, 128, (2, 8), dtype=torch.long)
    out = model_a(input_ids=inp, labels=inp, num_loops=2)
    assert out.loss is not None
    out.loss.backward()
    opt_a.step()
    sched_a.step()
    opt_a.zero_grad()

    k_rng_a = random.Random(101)
    _ = [k_rng_a.choice((1, 2, 3)) for _ in range(5)]
    random.seed(303)
    np.random.seed(404)
    torch.manual_seed(505)

    state = TrainingResumeState(
        model_type="m5",
        seed=42,
        epoch=1,
        next_step_in_epoch=4,
        global_step=1,
        total_steps=10,
        supervised_tokens_seen=128,
        cumulative_k_counts={"1": 1, "2": 2, "3": 1},
        grad_norms_history=[0.85],
        had_non_finite=False,
        latest_val_metrics={"val_loss_k1": 2.3},
        epoch_val_history=[{"epoch": 1, "val_loss_k1": 2.3}],
    )
    ckpt_dir = tmp_path / LATEST_CHECKPOINT_DIRNAME
    save_checkpoint(
        checkpoint_dir=ckpt_dir,
        model=model_a,
        resume_state=state,
        optimizer=opt_a,
        scheduler=sched_a,
        k_sampler_rng=k_rng_a,
        val_metrics={"val_loss_k1": 2.3},
        include_resume_state=True,
    )

    assert (ckpt_dir / CHECKPOINT_META_FILENAME).exists()
    assert (ckpt_dir / RESUME_STATE_FILENAME).exists()
    assert find_latest_resume_checkpoint(tmp_path) == ckpt_dir
    meta = json.loads((ckpt_dir / CHECKPOINT_META_FILENAME).read_text(encoding="utf-8"))
    assert meta["val_metrics"]["val_loss_k1"] == 2.3

    expected_k = [k_rng_a.choice((1, 2, 3)) for _ in range(6)]
    expected_py = random.random()
    expected_np = float(np.random.rand())
    expected_torch = float(torch.rand(1).item())

    _, model_b = _make_tiny_looped(seed=999)
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-3)
    sched_b = torch.optim.lr_scheduler.LambdaLR(opt_b, lr_lambda=lambda s: 1.0 / (s + 1))
    k_rng_b = random.Random(1)

    restored = load_resume_checkpoint(
        checkpoint_dir=ckpt_dir,
        model=model_b,
        optimizer=opt_b,
        scheduler=sched_b,
        k_sampler_rng=k_rng_b,
        device=torch.device("cpu"),
    )
    assert restored == state
    assert [k_rng_b.choice((1, 2, 3)) for _ in range(6)] == expected_k
    assert random.random() == expected_py
    assert float(np.random.rand()) == expected_np
    assert float(torch.rand(1).item()) == expected_torch

    with torch.no_grad():
        logits_a = model_a(input_ids=inp, num_loops=3).logits
        logits_b = model_b(input_ids=inp, num_loops=3).logits
    assert (logits_a - logits_b).abs().max().item() < 1e-6

    base_m3, _ = _make_tiny_looped(seed=55)
    m3_dir = tmp_path / "m3" / "epoch_1"
    save_checkpoint(
        checkpoint_dir=m3_dir,
        model=base_m3,
        resume_state=TrainingResumeState(
            model_type="m3",
            seed=42,
            epoch=1,
            next_step_in_epoch=0,
            global_step=3,
            total_steps=9,
            supervised_tokens_seen=96,
        ),
        include_resume_state=False,
    )
    assert (m3_dir / CHECKPOINT_META_FILENAME).exists()
    assert not (m3_dir / RESUME_STATE_FILENAME).exists()
    reloaded_m3 = Olmo2ForCausalLM.from_pretrained(str(m3_dir), dtype=torch.float32)
    with torch.no_grad():
        assert (
            base_m3(input_ids=inp).logits - reloaded_m3(input_ids=inp).logits
        ).abs().max() < 1e-6


def test_three_group_optimizer_lrs_weight_decay_and_schedule() -> None:
    """CONSTRAINTS invariant: 3-group peak LRs, 0.0 decay on norms/biases/stabilizers, 5% warmup."""
    base, looped = _make_tiny_looped(seed=7)
    groups = build_optimizer_param_groups(looped)
    by_name = {g["group_name"]: g for g in groups}

    assert set(by_name) == {"gate_a", "anchor_and_step", "backbone_decay", "backbone_no_decay"}
    assert by_name["gate_a"]["lr"] == pytest.approx(STAGE4_LR_GATE_A)
    assert by_name["gate_a"]["weight_decay"] == 0.0
    assert by_name["anchor_and_step"]["lr"] == pytest.approx(STAGE4_LR_ANCHOR_STEP)
    assert by_name["anchor_and_step"]["weight_decay"] == 0.0
    assert by_name["backbone_decay"]["lr"] == pytest.approx(STAGE4_LR_BACKBONE)
    assert by_name["backbone_decay"]["weight_decay"] == pytest.approx(STAGE4_WEIGHT_DECAY)
    assert by_name["backbone_no_decay"]["lr"] == pytest.approx(STAGE4_LR_BACKBONE)
    assert by_name["backbone_no_decay"]["weight_decay"] == 0.0

    # Verify exact parameter assignment with zero overlap and full coverage
    gate_ids = {id(p) for p in by_name["gate_a"]["params"]}
    anchor_ids = {id(p) for p in by_name["anchor_and_step"]["params"]}
    decay_ids = {id(p) for p in by_name["backbone_decay"]["params"]}
    no_decay_ids = {id(p) for p in by_name["backbone_no_decay"]["params"]}

    assert gate_ids == {id(looped.loop_gate_a)}
    assert anchor_ids == {id(looped.prelude_anchor_beta), id(looped.refinement_step_emb)}
    all_assigned = gate_ids | anchor_ids | decay_ids | no_decay_ids
    expected_trainable = {id(p) for p in looped.parameters() if p.requires_grad}
    assert all_assigned == expected_trainable
    assert len(gate_ids) + len(anchor_ids) + len(decay_ids) + len(no_decay_ids) == len(all_assigned)

    # Every norm parameter and every 1D/bias parameter must have weight_decay == 0.0
    for name, param in looped.named_parameters():
        if "norm" in name.lower() or name.endswith(".bias") or param.ndim < 2:
            assert id(param) not in decay_ids, f"{name} erroneously received weight decay"

    # M3 standard backbone must only produce backbone_decay and backbone_no_decay
    m3_groups = {g["group_name"]: g for g in build_optimizer_param_groups(base)}
    assert set(m3_groups) == {"backbone_decay", "backbone_no_decay"}

    # Warmup (5%) + cosine decay to 10% across all groups proportionally
    total_steps = 100
    assert compute_warmup_cosine_scale(0, total_steps=total_steps) == pytest.approx(0.2)
    assert compute_warmup_cosine_scale(4, total_steps=total_steps) == pytest.approx(1.0)
    assert compute_warmup_cosine_scale(99, total_steps=total_steps) == pytest.approx(0.1)

    opt = build_optimizer(looped, use_8bit_adam=False)
    sched = build_warmup_cosine_scheduler(opt, total_steps=total_steps)
    # Step 0 starts at 0.2 * peak; after 4 steps reaches peak; at step 99 reaches 0.1 * peak
    assert opt.param_groups[0]["lr"] == pytest.approx(0.2 * STAGE4_LR_GATE_A)
    for _ in range(4):
        opt.step()
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(STAGE4_LR_GATE_A)
    assert opt.param_groups[1]["lr"] == pytest.approx(STAGE4_LR_ANCHOR_STEP)
    assert opt.param_groups[2]["lr"] == pytest.approx(STAGE4_LR_BACKBONE)
    for _ in range(95):
        opt.step()
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.1 * STAGE4_LR_GATE_A)
    assert opt.param_groups[1]["lr"] == pytest.approx(0.1 * STAGE4_LR_ANCHOR_STEP)
    assert opt.param_groups[2]["lr"] == pytest.approx(0.1 * STAGE4_LR_BACKBONE)


def test_completion_only_masking_token_parity_and_zero_supervised_guard(tmp_path: Path) -> None:
    """CONSTRAINTS invariant: -100 masking on M3/M5 & M4 matches supervised tokens & avoids NaN."""
    tok = _WordHashTokenizer()
    paths = _write_synthetic_stage2_parquets(tmp_path, tok, n_train=8, n_val=2)

    cot_exs, cot_stats = load_stage4_examples(
        paths["cot_train"], model_type="m5", max_seq_len=64, tokenizer=tok
    )
    neu_exs, neu_stats = load_stage4_examples(
        paths["neutral_train"], model_type="m4", max_seq_len=64
    )
    assert cot_stats.kept_examples == neu_stats.kept_examples == 8
    assert cot_stats.supervised_tokens == neu_stats.supervised_tokens
    for c_ex, n_ex in zip(cot_exs, neu_exs, strict=True):
        assert len(c_ex.input_ids) == len(n_ex.input_ids)
        assert c_ex.prompt_tokens == n_ex.prompt_tokens
        assert c_ex.supervised_tokens == n_ex.supervised_tokens
        assert all(lbl == -100 for lbl in c_ex.labels[: c_ex.prompt_tokens])
        assert all(lbl != -100 for lbl in c_ex.labels[c_ex.prompt_tokens :])
        assert all(lbl == -100 for lbl in n_ex.labels[: n_ex.prompt_tokens])
        assert all(lbl != -100 for lbl in n_ex.labels[n_ex.prompt_tokens :])

    # Truncating below prompt_tokens drops zero-supervised rows cleanly identically for CoT & M4
    _, cot_trunc = load_stage4_examples(
        paths["cot_train"], model_type="m5", max_seq_len=4, tokenizer=tok
    )
    _, neu_trunc = load_stage4_examples(paths["neutral_train"], model_type="m4", max_seq_len=4)
    assert cot_trunc.dropped_zero_supervised_rows == 8
    assert neu_trunc.dropped_zero_supervised_rows == 8

    # Direct loss helper must never return NaN even when all labels are -100
    logits = torch.randn(2, 6, 32, requires_grad=True)
    all_masked = torch.full((2, 6), -100, dtype=torch.long)
    loss, loss_sum, valid = compute_supervised_loss(logits, all_masked)
    assert valid == 0
    assert loss_sum == 0.0
    assert torch.isfinite(loss)
    assert float(loss.item()) == 0.0


def test_training_uniform_k_sampling_metrics_jsonl_and_exact_resume_parity(tmp_path: Path) -> None:
    """CONSTRAINTS invariant: uniform k in {1,2,3}, stabilizer logging, exact save/resume parity."""
    tok = _WordHashTokenizer()
    paths = _write_synthetic_stage2_parquets(tmp_path, tok, n_train=16, n_val=4)

    # 1. Continuous 2-epoch M5 run (16 examples / micro_batch=2 / grad_accum=2 => 4 steps/epoch)
    _, model_cont = _make_tiny_looped(seed=42, loop_gradient_checkpointing=True)
    cont_dir = tmp_path / "m5_continuous"
    cfg_cont = TrainingConfig(
        model_type="m5",
        output_dir=cont_dir,
        train_parquet=paths["cot_train"],
        val_parquet=paths["cot_val"],
        seed=42,
        num_epochs=2,
        max_seq_len=64,
        micro_batch_size=2,
        grad_accum_steps=2,
        bf16=False,
        use_8bit_adam=False,
        gradient_checkpointing=True,
        log_every_steps=1,
        save_every_steps=2,
        save_epoch_checkpoints=True,
        resume=False,
        partition=LoopPartition(2, 4, 2),
    )
    summary_cont = run_training(
        cfg_cont, model=model_cont, tokenizer=tok, device=torch.device("cpu")
    )

    assert summary_cont["global_step"] == 8
    assert (cont_dir / TRAIN_SUMMARY_FILENAME).exists()
    assert (cont_dir / "epoch_1" / CHECKPOINT_META_FILENAME).exists()
    assert (cont_dir / "epoch_2" / CHECKPOINT_META_FILENAME).exists()

    # Check uniform k sampling visited k in {1, 2, 3}
    k_counts = summary_cont["cumulative_k_counts"]
    assert set(k_counts.keys()) == {"1", "2", "3"}
    assert sum(k_counts.values()) == 16  # 8 optimizer steps x 2 micro-batches
    assert all(count >= 1 for count in k_counts.values())

    # Check train_metrics.jsonl stabilizer logging & 0.5-epoch val logs
    records = MetricsLogger(cont_dir / TRAIN_METRICS_FILENAME).read_all()
    train_recs = [r for r in records if r["record_type"] == "train"]
    val_recs = [r for r in records if r["record_type"] == "val"]
    assert len(train_recs) == 8
    assert len(val_recs) == 4  # 0.5, 1.0, 1.5, 2.0 epochs
    for rec in train_recs:
        assert "mean_abs_alpha" in rec
        assert "max_abs_alpha" in rec
        assert "mean_abs_beta" in rec
        assert "step_emb_norm_ratio" in rec
        assert math.isfinite(rec["step_emb_norm_ratio"])
        assert rec["lr_gate_a"] > rec["lr_anchor_and_step"] > rec["lr_backbone"] > 0.0
    for rec in val_recs:
        assert math.isfinite(rec["val_loss_k1"])
        assert math.isfinite(rec["val_loss_k2"])
        assert math.isfinite(rec["val_loss_k3"])
        assert math.isfinite(rec["step_emb_norm_ratio"])

    # Stabilizers must actually wake up after 8 steps
    assert summary_cont["final_val_metrics"]["mean_abs_alpha"] > 0.0

    # 2. Interrupted mid-epoch run (stop at step 3, reload into fresh model, resume to step 8)
    split_dir = tmp_path / "m5_resumed"
    _, model_part1 = _make_tiny_looped(seed=42, loop_gradient_checkpointing=True)
    cfg_part1 = TrainingConfig(
        model_type="m5",
        output_dir=split_dir,
        train_parquet=paths["cot_train"],
        val_parquet=paths["cot_val"],
        seed=42,
        num_epochs=2,
        max_seq_len=64,
        micro_batch_size=2,
        grad_accum_steps=2,
        bf16=False,
        use_8bit_adam=False,
        gradient_checkpointing=True,
        log_every_steps=1,
        save_every_steps=10,
        save_epoch_checkpoints=True,
        resume=False,
        max_steps=3,
        partition=LoopPartition(2, 4, 2),
    )
    summary_p1 = run_training(
        cfg_part1, model=model_part1, tokenizer=tok, device=torch.device("cpu")
    )
    assert summary_p1["global_step"] == 3

    _, model_part2 = _make_tiny_looped(seed=999, loop_gradient_checkpointing=True)
    cfg_part2 = TrainingConfig(
        model_type="m5",
        output_dir=split_dir,
        train_parquet=paths["cot_train"],
        val_parquet=paths["cot_val"],
        seed=42,
        num_epochs=2,
        max_seq_len=64,
        micro_batch_size=2,
        grad_accum_steps=2,
        bf16=False,
        use_8bit_adam=False,
        gradient_checkpointing=True,
        log_every_steps=1,
        save_every_steps=10,
        save_epoch_checkpoints=True,
        resume=True,
        max_steps=None,
        partition=LoopPartition(2, 4, 2),
    )
    summary_p2 = run_training(
        cfg_part2, model=model_part2, tokenizer=tok, device=torch.device("cpu")
    )
    assert summary_p2["global_step"] == 8
    assert summary_p2["resumed_from"] is not None
    assert summary_p2["cumulative_k_counts"] == summary_cont["cumulative_k_counts"]
    assert summary_p2["supervised_tokens_seen"] == summary_cont["supervised_tokens_seen"]

    # Exact weight & stabilizer parity (< 1e-6) between continuous and mid-epoch-resumed runs
    for (name_a, param_a), (name_b, param_b) in zip(
        model_cont.named_parameters(), model_part2.named_parameters(), strict=True
    ):
        assert name_a == name_b
        diff = (param_a.detach() - param_b.detach()).abs().max().item()
        assert diff < 1e-6, f"Resume parity mismatch on {name_a}: max_abs_diff={diff}"


def test_m3_standard_and_m4_neutral_training_plus_dev_em(tmp_path: Path) -> None:
    """Verify M3 (standard 16L, k=1, 0shot dev-EM) and M4 (looped neutral, 3shot dev-EM)."""
    tok = _WordHashTokenizer()
    paths = _write_synthetic_stage2_parquets(tmp_path, tok, n_train=8, n_val=2)

    base_m3, _ = _make_tiny_looped(seed=21)
    enable_backbone_checkpointing(base_m3)
    m3_dir = tmp_path / "m3_run"
    summary_m3 = run_training(
        TrainingConfig(
            model_type="m3",
            output_dir=m3_dir,
            train_parquet=paths["cot_train"],
            val_parquet=paths["cot_val"],
            val_prompts_parquet=paths["val_prompts"],
            seed=42,
            num_epochs=1,
            max_seq_len=64,
            micro_batch_size=2,
            grad_accum_steps=2,
            bf16=False,
            use_8bit_adam=False,
            gradient_checkpointing=True,
            log_every_steps=1,
            run_dev_em=True,
            dev_em_max_items=2,
            dev_em_max_new_tokens=6,
        ),
        model=base_m3,
        tokenizer=tok,
        device=torch.device("cpu"),
    )
    assert summary_m3["cumulative_k_counts"] == {"1": 4}
    assert summary_m3["final_val_metrics"]["val_loss_k2"] is None
    assert summary_m3["final_val_metrics"]["dev_em_prompt_mode"] == "0shot"

    _, model_m4 = _make_tiny_looped(seed=22)
    m4_dir = tmp_path / "m4_run"
    summary_m4 = run_training(
        TrainingConfig(
            model_type="m4",
            output_dir=m4_dir,
            train_parquet=paths["neutral_train"],
            val_parquet=paths["neutral_val"],
            seed=42,
            num_epochs=1,
            max_seq_len=64,
            micro_batch_size=2,
            grad_accum_steps=2,
            bf16=False,
            use_8bit_adam=False,
            gradient_checkpointing=False,
            log_every_steps=1,
            partition=LoopPartition(2, 4, 2),
        ),
        model=model_m4,
        tokenizer=None,
        device=torch.device("cpu"),
    )
    assert summary_m4["supervised_tokens_seen"] == summary_m3["supervised_tokens_seen"]
    assert math.isfinite(summary_m4["final_val_metrics"]["val_loss_k3"])

    # Direct dev-EM check for M4 enforces 3shot prompting
    dev_m4 = evaluate_dev_exact_match(
        model_m4,
        val_prompts_parquet=paths["val_prompts"],
        tokenizer=tok,
        model_type="m4",
        device=torch.device("cpu"),
        bf16=False,
        max_items=2,
        max_new_tokens=6,
        loop_k=3,
    )
    assert dev_m4["dev_em_prompt_mode"] == "3shot"
    assert dev_m4["dev_em_loop_k"] == 3
    assert dev_m4["dev_em_n"] == 2


def test_milestone35_pilot_runner_and_gate_logic(tmp_path: Path) -> None:
    """Verify Milestone 3.5 pilot full-horizon LR schedule, report export, and gate verdicts."""
    tok = _WordHashTokenizer()
    paths = _write_synthetic_stage2_parquets(tmp_path, tok, n_train=20, n_val=4)
    _, model = _make_tiny_looped(seed=33)

    pilot_dir = tmp_path / "pilot_m5"
    report = run_stabilizer_pilot(
        output_dir=pilot_dir,
        train_parquet=paths["cot_train"],
        val_parquet=paths["cot_val"],
        seed=42,
        target_steps=4,
        data_fraction=0.5,
        max_seq_len=64,
        micro_batch_size=2,
        grad_accum_steps=2,
        bf16=False,
        use_8bit_adam=False,
        gradient_checkpointing=False,
        log_every_steps=1,
        save_every_steps=2,
        resume=False,
        partition=LoopPartition(2, 4, 2),
        model=model,
        tokenizer=tok,
        device=torch.device("cpu"),
    )
    assert (pilot_dir / PILOT_REPORT_FILENAME).exists()
    assert report["global_step"] == 4
    # Full 3-epoch horizon on 20 examples (20/2=10 mbs -> 5 steps/epoch * 3 = 15 steps)
    assert report["full_schedule_steps"] == 15
    # decisions.md §6: only stability gates block; val margin & path efficiency are reported
    assert set(report["gates"]) == {
        "alpha_retained_passed",
        "frac_active_channels_passed",
        "no_grad_norm_spikes",
    }
    assert set(report["reported_checks"]) == {"val_loss_margin_met", "alpha_path_efficiency_met"}
    assert "extend_to_300_recommended" not in report

    # Unit-test gate verdict truth table directly
    active = {"frac_active_channels": 1.0, "alpha_path_efficiency": 0.9}
    passed = evaluate_pilot_gates(
        final_val_metrics={
            "mean_abs_alpha": 0.04,
            "max_abs_alpha": 0.12,
            "val_loss_k1": 1.50,
            "val_loss_k3": 1.48,
        },
        grad_norms=[1.2, 1.1, 0.9, 1.0, 0.95],
        warmup_steps=1,
        alpha_path_metrics=active,
    )
    assert passed["all_gates_passed"] is True
    assert passed["reported_checks"] == {
        "val_loss_margin_met": True,
        "alpha_path_efficiency_met": True,
    }

    # A k3-vs-k1 margin below 0.01 is reported but no longer blocks Stage 4
    lagging_loss = evaluate_pilot_gates(
        final_val_metrics={
            "mean_abs_alpha": 0.04,
            "max_abs_alpha": 0.12,
            "val_loss_k1": 1.50,
            "val_loss_k3": 1.495,
        },
        grad_norms=[1.2, 1.1, 0.9, 1.0, 0.95],
        warmup_steps=1,
        alpha_path_metrics=active,
    )
    assert lagging_loss["all_gates_passed"] is True
    assert lagging_loss["reported_checks"]["val_loss_margin_met"] is False

    spike = evaluate_pilot_gates(
        final_val_metrics={
            "mean_abs_alpha": 0.04,
            "max_abs_alpha": 0.12,
            "val_loss_k1": 1.50,
            "val_loss_k3": 1.45,
        },
        grad_norms=[1.2, 1.0, 1.1, 25.0, 1.0],
        warmup_steps=1,
        alpha_path_metrics=active,
    )
    assert spike["gates"]["no_grad_norm_spikes"] is False
    assert spike["all_gates_passed"] is False
    assert spike["gates"]["alpha_retained_passed"] is True


def test_stability_only_pilot_gates_regression_and_failures() -> None:
    """decisions.md §6: stability gates block; val margin and path efficiency are reported only."""
    # Values from the 2026-12-11 Colab L4 a_init=0.05 / lr_gate_a=1e-3 pilot_report.json, which
    # failed under the old 5-gate rule (margin 0.0009 < 0.01, path_eff 0.466 < 0.65).
    real_val = {
        "mean_abs_alpha": 0.05034499987959862,
        "max_abs_alpha": 0.08303932845592499,
        "val_loss_k1": 0.29998145720352426,
        "val_loss_k3": 0.2990855460160259,
    }
    real_path = {
        "alpha_path_efficiency": 0.4659903049468994,
        "frac_active_channels": 1.0,
        "num_post_unfreeze_intervals": 6,
        "alpha_increment_cos": 0.08614109456539154,
        "alpha_increment_delta_steps": 50,
    }
    real_grads = [7.004746913909912] + [1.0333269834518433] * 20
    kwargs: dict[str, Any] = {
        "grad_norms": real_grads,
        "warmup_steps": 1,
        "init_gate_a": 0.05,
        "gate_freeze_steps": 150,
    }
    real = evaluate_pilot_gates(final_val_metrics=real_val, alpha_path_metrics=real_path, **kwargs)
    assert real["thresholds"]["alpha_retention_floor"] == pytest.approx(0.02497918747893999)
    assert real["gates"] == {
        "alpha_retained_passed": True,
        "frac_active_channels_passed": True,
        "no_grad_norm_spikes": True,
    }
    assert real["reported_checks"] == {
        "val_loss_margin_met": False,
        "alpha_path_efficiency_met": False,
    }
    assert real["all_gates_passed"] is True
    assert real["alpha_path_efficiency"] == pytest.approx(0.4659903049468994)
    assert real["val_loss_gain_k3_vs_k1"] == pytest.approx(0.0008959111874983772)

    # Gate closed below the retention floor 0.5 * tanh(0.05) -> blocks
    closed = evaluate_pilot_gates(
        final_val_metrics={**real_val, "mean_abs_alpha": 0.024},
        alpha_path_metrics=real_path,
        **kwargs,
    )
    assert closed["gates"]["alpha_retained_passed"] is False
    assert closed["all_gates_passed"] is False

    # a_init=0: retention floor falls back to the 0.02 absolute minimum
    legacy = evaluate_pilot_gates(
        final_val_metrics={**real_val, "mean_abs_alpha": 0.019},
        alpha_path_metrics=real_path,
        grad_norms=real_grads,
        warmup_steps=1,
    )
    assert legacy["thresholds"]["alpha_retention_floor"] == pytest.approx(0.02)
    assert legacy["all_gates_passed"] is False

    # Fewer than 50% active channels -> blocks; missing path metrics count as 0% active
    sparse = evaluate_pilot_gates(
        final_val_metrics=real_val,
        alpha_path_metrics={**real_path, "frac_active_channels": 0.3},
        **kwargs,
    )
    assert sparse["gates"]["frac_active_channels_passed"] is False
    assert sparse["all_gates_passed"] is False
    no_path = evaluate_pilot_gates(final_val_metrics=real_val, **kwargs)
    assert no_path["all_gates_passed"] is False
    assert no_path["reported_checks"]["alpha_path_efficiency_met"] is False

    # Non-finite loss or grad -> blocks
    nan_run = evaluate_pilot_gates(
        final_val_metrics=real_val, alpha_path_metrics=real_path, had_non_finite=True, **kwargs
    )
    assert nan_run["gates"]["no_grad_norm_spikes"] is False
    assert nan_run["all_gates_passed"] is False
    nan_grad = evaluate_pilot_gates(
        final_val_metrics=real_val,
        alpha_path_metrics=real_path,
        **{**kwargs, "grad_norms": [*real_grads, float("nan")]},
    )
    assert nan_grad["all_gates_passed"] is False

    # NaN val losses are reported as an unmet margin but do not block on their own
    nan_val = evaluate_pilot_gates(
        final_val_metrics={**real_val, "val_loss_k3": float("nan")},
        alpha_path_metrics=real_path,
        **kwargs,
    )
    assert nan_val["reported_checks"]["val_loss_margin_met"] is False
    assert nan_val["all_gates_passed"] is True


def test_completed_preopen_pilot_rerun_rescores_without_training(tmp_path: Path) -> None:
    """Re-running a finished pre-open pilot with resume=True re-scores it from saved state.

    This is the Colab path for re-scoring an existing pilot_report.json under new gate rules.
    """
    tok = _WordHashTokenizer()
    paths = _write_synthetic_stage2_parquets(tmp_path, tok, n_train=20, n_val=4)
    pilot_dir = tmp_path / "pilot_m5_preopen"
    metrics = tmp_path / "pilot_metrics.jsonl"

    def _run(model: LoopedOLMo2) -> dict[str, Any]:
        return run_stabilizer_pilot(
            output_dir=pilot_dir,
            train_parquet=paths["cot_train"],
            val_parquet=paths["cot_val"],
            metrics_path=metrics,
            seed=42,
            target_steps=6,
            data_fraction=1.0,
            max_seq_len=64,
            micro_batch_size=2,
            grad_accum_steps=2,
            init_gate_a=0.05,
            gate_freeze_steps=2,
            gate_ramp_steps=1,
            lr_gate_a=1e-3,
            val_every_steps=2,
            bf16=False,
            use_8bit_adam=False,
            gradient_checkpointing=False,
            log_every_steps=1,
            save_every_steps=2,
            resume=True,
            measure_final_gate_grad_cos=False,
            partition=LoopPartition(2, 4, 2),
            model=model,
            tokenizer=tok,
            device=torch.device("cpu"),
        )

    first = _run(_make_tiny_looped(seed=33)[1])
    n_records = len(MetricsLogger(metrics).read_all())
    assert first["global_step"] == 6
    assert first["num_post_unfreeze_intervals"] >= 2

    second = _run(_make_tiny_looped(seed=999)[1])
    assert len(MetricsLogger(metrics).read_all()) == n_records
    assert second["global_step"] == 6
    for key in (
        "gates",
        "reported_checks",
        "all_gates_passed",
        "alpha_path_efficiency",
        "frac_active_channels",
        "num_post_unfreeze_intervals",
        "mean_abs_alpha",
        "val_loss_k1",
        "val_loss_k3",
    ):
        assert second[key] == first[key], key
    saved = json.loads((pilot_dir / PILOT_REPORT_FILENAME).read_text(encoding="utf-8"))
    assert saved["gates"] == second["gates"]
    assert "extend_to_300_recommended" not in saved


def test_cli_pilot_and_train_subcommands_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Typer `pilot` and `train` CLI commands end-to-end on tiny CPU models."""
    import llm_looping.train.trainer as trainer_mod

    runner = CliRunner()
    assert runner.invoke(cli_app, ["pilot", "--help"]).exit_code == 0
    assert runner.invoke(cli_app, ["train", "--help"]).exit_code == 0

    tok = _WordHashTokenizer()
    paths = _write_synthetic_stage2_parquets(tmp_path, tok, n_train=8, n_val=2)

    bad = runner.invoke(
        cli_app,
        [
            "train",
            "--model-type",
            "m9",
            "--output-dir",
            str(tmp_path / "bad"),
            "--train-parquet",
            str(paths["cot_train"]),
            "--val-parquet",
            str(paths["cot_val"]),
        ],
    )
    assert bad.exit_code != 0

    def _fake_instantiate(cfg: TrainingConfig, device: torch.device) -> torch.nn.Module:
        base, looped = _make_tiny_looped(seed=cfg.seed)
        target: torch.nn.Module = base if cfg.model_type == "m3" else looped
        torch.nn.Module.to(target, device=device)
        return target

    monkeypatch.setattr(trainer_mod, "_instantiate_model", _fake_instantiate)
    monkeypatch.setattr(trainer_mod.AutoTokenizer, "from_pretrained", lambda _id: tok)

    pilot_out = tmp_path / "cli_pilot"
    res_pilot = runner.invoke(
        cli_app,
        [
            "pilot",
            "--output-dir",
            str(pilot_out),
            "--train-parquet",
            str(paths["cot_train"]),
            "--val-parquet",
            str(paths["cot_val"]),
            "--target-steps",
            "2",
            "--data-fraction",
            "1.0",
            "--max-seq-len",
            "64",
            "--micro-batch-size",
            "2",
            "--grad-accum-steps",
            "2",
            "--no-bf16",
            "--no-use-8bit-adam",
            "--no-gradient-checkpointing",
            "--log-every-steps",
            "1",
        ],
    )
    assert res_pilot.exit_code == 0, res_pilot.output
    assert (pilot_out / PILOT_REPORT_FILENAME).exists()

    train_out = tmp_path / "cli_train_m4"
    res_train = runner.invoke(
        cli_app,
        [
            "train",
            "--model-type",
            "m4",
            "--output-dir",
            str(train_out),
            "--train-parquet",
            str(paths["neutral_train"]),
            "--val-parquet",
            str(paths["neutral_val"]),
            "--num-epochs",
            "1",
            "--max-seq-len",
            "64",
            "--micro-batch-size",
            "2",
            "--grad-accum-steps",
            "2",
            "--no-bf16",
            "--no-use-8bit-adam",
            "--no-gradient-checkpointing",
            "--log-every-steps",
            "1",
        ],
    )
    assert res_train.exit_code == 0, res_train.output
    assert (train_out / TRAIN_SUMMARY_FILENAME).exists()
    assert (train_out / "epoch_1" / CHECKPOINT_META_FILENAME).exists()


def test_exact_token_weighted_grad_accum_parity_and_resume_guards(tmp_path: Path) -> None:
    """Grad accum over variable-length completions matches single full-batch step (< 1e-6)."""
    tok = _WordHashTokenizer()
    # Create 4 examples with starkly different completion lengths (2 vs 18 tokens)
    rows: list[dict[str, object]] = []
    for idx, comp_len in enumerate((2, 16, 4, 14)):
        prompt = f"P{idx} alpha beta gamma Reasoning:"
        completion = " ".join(f"w{idx}_{j}" for j in range(comp_len))
        p_ids = tok.encode(prompt, add_special_tokens=False)
        c_ids = tok.encode(completion, add_special_tokens=False) + [1]
        rows.append(
            {
                "item_id": f"var_{idx}",
                "split": "train",
                "benchmark": "boardgameqa",
                "subtask": "BoardgameQA-Main-depth2",
                "answer_type": "boardgameqa",
                "question_body": prompt,
                "prompt_text": prompt,
                "completion_text": completion,
                "y_true": "proved",
                "pred_extracted": "proved",
                "is_correct": 1,
                "proof_passed": 1,
                "attempt_index": 0,
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(c_ids),
                "total_tokens": len(p_ids) + len(c_ids),
                "rule_depth": 2,
                "bgqa_subset": "BoardgameQA-Main-depth2",
                "table_id": None,
                "table_rows": None,
                "table_num_overlap": None,
            }
        )
    var_pq = tmp_path / "var_len.parquet"
    pl.DataFrame(rows, schema=STAGE2_COT_SCHEMA).write_parquet(var_pq)

    base_full, _ = _make_tiny_looped(seed=77)
    base_accum, _ = _make_tiny_looped(seed=77)
    metrics_full = tmp_path / "logs" / "full.jsonl"
    metrics_accum = tmp_path / "logs" / "accum.jsonl"

    run_training(
        TrainingConfig(
            model_type="m3",
            output_dir=tmp_path / "run_full",
            train_parquet=var_pq,
            val_parquet=var_pq,
            metrics_path=metrics_full,
            seed=42,
            num_epochs=1,
            max_seq_len=64,
            micro_batch_size=4,
            grad_accum_steps=1,
            bf16=False,
            use_8bit_adam=False,
            gradient_checkpointing=False,
            log_every_steps=1,
            resume=False,
        ),
        model=base_full,
        tokenizer=tok,
        device=torch.device("cpu"),
    )
    run_training(
        TrainingConfig(
            model_type="m3",
            output_dir=tmp_path / "run_accum",
            train_parquet=var_pq,
            val_parquet=var_pq,
            metrics_path=metrics_accum,
            seed=42,
            num_epochs=1,
            max_seq_len=64,
            micro_batch_size=1,
            grad_accum_steps=4,
            bf16=False,
            use_8bit_adam=False,
            gradient_checkpointing=False,
            log_every_steps=1,
            resume=False,
        ),
        model=base_accum,
        tokenizer=tok,
        device=torch.device("cpu"),
    )

    full_recs = MetricsLogger(metrics_full).read_all()
    accum_recs = MetricsLogger(metrics_accum).read_all()
    assert full_recs[0]["train_loss"] == pytest.approx(accum_recs[0]["train_loss"], abs=1e-5)
    for (na, pa), (nb, pb) in zip(
        base_full.named_parameters(), base_accum.named_parameters(), strict=True
    ):
        assert na == nb
        assert (pa.detach() - pb.detach()).abs().max().item() < 1e-6

    # Re-running with resume=True after completion is idempotent (no duplicate val record)
    pre_count = len(MetricsLogger(metrics_accum).read_all())
    base_reload, _ = _make_tiny_looped(seed=999)
    resumed_done = run_training(
        TrainingConfig(
            model_type="m3",
            output_dir=tmp_path / "run_accum",
            train_parquet=var_pq,
            val_parquet=var_pq,
            metrics_path=metrics_accum,
            seed=42,
            num_epochs=1,
            max_seq_len=64,
            micro_batch_size=1,
            grad_accum_steps=4,
            bf16=False,
            use_8bit_adam=False,
            gradient_checkpointing=False,
            log_every_steps=1,
            resume=True,
        ),
        model=base_reload,
        tokenizer=tok,
        device=torch.device("cpu"),
    )
    assert resumed_done["global_step"] == 1
    assert len(MetricsLogger(metrics_accum).read_all()) == pre_count
    assert len(resumed_done["epoch_val_history"]) == 1

    # Mismatched seed on resume must raise ValueError
    with pytest.raises(ValueError, match="seed="):
        run_training(
            TrainingConfig(
                model_type="m3",
                output_dir=tmp_path / "run_accum",
                train_parquet=var_pq,
                val_parquet=var_pq,
                seed=137,
                num_epochs=1,
                max_seq_len=64,
                micro_batch_size=1,
                grad_accum_steps=4,
                bf16=False,
                use_8bit_adam=False,
                gradient_checkpointing=False,
                resume=True,
            ),
            model=base_reload,
            tokenizer=tok,
            device=torch.device("cpu"),
        )

    # run_dev_em=True without val_prompts_parquet must fail loudly
    with pytest.raises(ValueError, match="val_prompts_parquet"):
        run_training(
            TrainingConfig(
                model_type="m3",
                output_dir=tmp_path / "bad_dev_em",
                train_parquet=var_pq,
                val_parquet=var_pq,
                num_epochs=1,
                max_seq_len=64,
                micro_batch_size=2,
                grad_accum_steps=2,
                bf16=False,
                use_8bit_adam=False,
                gradient_checkpointing=False,
                resume=False,
                run_dev_em=True,
            ),
            model=base_reload,
            tokenizer=tok,
            device=torch.device("cpu"),
        )


def test_chunked_supervised_lm_head_loss_exact_grad_parity_and_never_projects_prompt() -> None:
    """L4 OOM regression: lm_head projects only supervised tokens with exact grad parity."""
    torch.manual_seed(123)
    input_ids = torch.randint(2, 128, (2, 16), dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, 13:] = 0
    position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
    # Mask first 10 prompt tokens + padding tokens -> only 8 supervised tokens total out of 32
    labels = input_ids.clone()
    labels[:, :10] = -100
    labels[1, 13:] = -100
    expected_valid = int((labels[:, 1:] != -100).sum().item())
    assert expected_valid == 9  # row 0: positions 10..15 (6), row 1: positions 10..12 (3)

    # 1. LoopedOLMo2: compare chunked+checkpointed vs un-checkpointed full-logits reference
    _, looped_ref = _make_tiny_looped(seed=88, loop_gradient_checkpointing=False)
    _, looped_opt = _make_tiny_looped(seed=88, loop_gradient_checkpointing=True)
    with torch.no_grad():
        for m in (looped_ref, looped_opt):
            m.loop_gate_a.fill_(0.2)
            m.prelude_anchor_beta.fill_(0.05)
            m.refinement_step_emb.fill_(-0.04)

    looped_ref.train()
    looped_opt.train()
    ref_out = looped_ref(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        num_loops=3,
    )
    ref_loss_sum, ref_val, ref_cnt = compute_supervised_loss(ref_out.logits, labels)
    assert ref_cnt == expected_valid
    (ref_loss_sum / float(ref_cnt)).backward()

    projected_rows = 0

    def _count_rows(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        nonlocal projected_rows
        projected_rows += int(inp[0].shape[0])

    hook = looped_opt.base_model.lm_head.register_forward_pre_hook(_count_rows)
    try:
        opt_loss_sum, opt_val, opt_cnt, _ = _forward_model(
            looped_opt,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            num_loops=3,
            lm_head_chunk_size=4,
        )
    finally:
        hook.remove()

    assert opt_cnt == expected_valid
    # Forward projected ONLY the 9 supervised positions (never all 32 sequence positions!)
    assert projected_rows == expected_valid
    assert opt_val == pytest.approx(ref_val, abs=1e-5)
    (opt_loss_sum / float(opt_cnt)).backward()

    for (na, pa), (nb, pb) in zip(
        looped_ref.named_parameters(), looped_opt.named_parameters(), strict=True
    ):
        assert na == nb
        assert pa.grad is not None and pb.grad is not None
        diff = (pa.grad - pb.grad).abs().max().item()
        assert diff < 1e-5, f"Looped grad mismatch on {na}: {diff}"

    # 2. Olmo2ForCausalLM (M3) parity + zero-supervised guard
    base_ref, _ = _make_tiny_looped(seed=91)
    base_opt, _ = _make_tiny_looped(seed=91)
    base_ref.train()
    base_opt.train()

    b_ref_logits = base_ref(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
    ).logits
    b_ref_sum, b_ref_val, b_ref_cnt = compute_supervised_loss(b_ref_logits, labels)
    (b_ref_sum / float(b_ref_cnt)).backward()

    b_opt_sum, b_opt_val, b_opt_cnt, _ = _forward_model(
        base_opt,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        labels=labels,
        num_loops=1,
        lm_head_chunk_size=4,
    )
    assert b_opt_cnt == expected_valid
    assert b_opt_val == pytest.approx(b_ref_val, abs=1e-5)
    (b_opt_sum / float(b_opt_cnt)).backward()
    for (na, pa), (nb, pb) in zip(
        base_ref.named_parameters(), base_opt.named_parameters(), strict=True
    ):
        assert na == nb
        assert pa.grad is not None and pb.grad is not None
        assert (pa.grad - pb.grad).abs().max().item() < 1e-5

    # Zero-supervised guard on compute_chunked_supervised_loss
    h_dummy = torch.randn(2, 6, 32, requires_grad=True)
    all_masked = torch.full((2, 6), -100, dtype=torch.long)
    z_loss, z_val, z_cnt = compute_chunked_supervised_loss(h_dummy, all_masked, base_opt.lm_head)
    assert z_cnt == 0 and z_val == 0.0 and torch.isfinite(z_loss)


def test_per_group_gate_freeze_schedule_and_assertions() -> None:
    """Verify per-group LambdaLR freeze -> ramp -> cosine schedule and group-name assertions."""
    # When freeze_steps=0, gate_lr_scale reduces identically to compute_warmup_cosine_scale
    for s in (0, 1, 10, 52, 53, 200, 1058):
        assert gate_lr_scale(s, freeze_steps=0, ramp_steps=25, total_steps=1059) == pytest.approx(
            compute_warmup_cosine_scale(s, total_steps=1059), abs=1e-12
        )

    # With freeze_steps=10, ramp_steps=4, total_steps=100
    for s in range(10):
        assert gate_lr_scale(s, freeze_steps=10, ramp_steps=4, total_steps=100) == 0.0
    assert gate_lr_scale(10, freeze_steps=10, ramp_steps=4, total_steps=100) == pytest.approx(0.25)
    assert gate_lr_scale(13, freeze_steps=10, ramp_steps=4, total_steps=100) == pytest.approx(1.0)
    assert gate_lr_scale(99, freeze_steps=10, ramp_steps=4, total_steps=100) == pytest.approx(0.10)

    base, looped = _make_tiny_looped(seed=101)
    opt_looped = build_optimizer(looped, lr_gate_a=1e-3, use_8bit_adam=False)
    sched = build_warmup_cosine_scheduler(
        opt_looped,
        total_steps=40,
        gate_freeze_steps=4,
        gate_ramp_steps=2,
        expect_gate_group=True,
    )
    gate_group = next(g for g in opt_looped.param_groups if g["group_name"] == "gate_a")
    bb_group = next(g for g in opt_looped.param_groups if g["group_name"] == "backbone_decay")

    # Steps 0..3: gate LR is strictly 0.0 while backbone warms up > 0
    for _ in range(4):
        assert gate_group["lr"] == 0.0
        assert bb_group["lr"] > 0.0
        opt_looped.step()
        sched.step()
    # Step 4 (first ramp step): gate LR = 0.5 * 1e-3; Step 5: 1.0 * 1e-3
    assert gate_group["lr"] == pytest.approx(5e-4, rel=1e-6)
    opt_looped.step()
    sched.step()
    assert gate_group["lr"] == pytest.approx(1e-3, rel=1e-6)

    # Group assertion catches missing gate_a on M3 when expect_gate_group=True
    opt_m3 = build_optimizer(base, use_8bit_adam=False)
    with pytest.raises(ValueError, match="Expected gate_a param group=True"):
        build_warmup_cosine_scheduler(opt_m3, total_steps=10, expect_gate_group=True)


def test_preopen_freeze_unfreeze_resume_guards_and_m3_rejection(tmp_path: Path) -> None:
    """Verify fresh pre-open, freeze immutability, unfreeze movement, resume guards, and M3."""
    tok = _WordHashTokenizer()
    paths = _write_synthetic_stage2_parquets(tmp_path, tok, n_train=16, n_val=4)

    # 1. M3 must reject init_gate_a != 0 or gate_freeze_steps > 0
    base_m3, _ = _make_tiny_looped(seed=103)
    with pytest.raises(ValueError, match="only supported for looped models"):
        run_training(
            TrainingConfig(
                model_type="m3",
                output_dir=tmp_path / "m3_bad",
                train_parquet=paths["cot_train"],
                val_parquet=paths["cot_val"],
                num_epochs=1,
                max_steps=2,
                max_seq_len=64,
                micro_batch_size=2,
                grad_accum_steps=2,
                init_gate_a=0.10,
                bf16=False,
                use_8bit_adam=False,
                gradient_checkpointing=False,
                resume=False,
            ),
            model=base_m3,
            tokenizer=tok,
            device=torch.device("cpu"),
        )

    # 2. Fresh M5 run with init_gate_a=0.15, gate_freeze_steps=2, stop at step 2 -> a unchanged!
    _, model_a = _make_tiny_looped(seed=107)
    assert model_a.loop_gate_a.abs().max().item() == 0.0  # constructor stays strictly zero!
    run_dir = tmp_path / "m5_preopen"
    summary1 = run_training(
        TrainingConfig(
            model_type="m5",
            output_dir=run_dir,
            train_parquet=paths["cot_train"],
            val_parquet=paths["cot_val"],
            seed=42,
            num_epochs=3,
            max_steps=2,
            schedule_total_steps=20,
            max_seq_len=64,
            micro_batch_size=2,
            grad_accum_steps=2,
            lr_gate_a=1e-2,
            init_gate_a=0.15,
            gate_freeze_steps=2,
            gate_ramp_steps=2,
            val_every_steps=1,
            bf16=False,
            use_8bit_adam=False,
            gradient_checkpointing=False,
            log_every_steps=1,
            save_every_steps=2,
            save_epoch_checkpoints=False,
            resume=False,
        ),
        model=model_a,
        tokenizer=tok,
        device=torch.device("cpu"),
    )
    assert summary1["global_step"] == 2
    assert summary1["init_gate_a"] == pytest.approx(0.15)
    assert summary1["gate_freeze_steps"] == 2
    assert summary1["gate_ramp_steps"] == 2
    assert summary1["gate_lr_peak"] == pytest.approx(1e-2)
    # Gate stayed strictly pinned at 0.15 during both frozen steps
    assert torch.allclose(model_a.loop_gate_a.detach(), torch.full_like(model_a.loop_gate_a, 0.15))

    recs_phase1 = MetricsLogger(run_dir / TRAIN_METRICS_FILENAME).read_all()
    train_p1 = [r for r in recs_phase1 if r["record_type"] == "train"]
    assert all(r["alpha_frozen"] is True for r in train_p1)
    assert all(r["lr_gate_a"] == 0.0 for r in train_p1)
    assert all(r["alpha_delta_rms"] == pytest.approx(0.0, abs=1e-7) for r in train_p1)

    # 3. Resume guard rejects mismatched init_gate_a or gate_freeze_steps
    _, model_bad = _make_tiny_looped(seed=107)
    with pytest.raises(ValueError, match="init_gate_a"):
        run_training(
            TrainingConfig(
                model_type="m5",
                output_dir=run_dir,
                train_parquet=paths["cot_train"],
                val_parquet=paths["cot_val"],
                seed=42,
                num_epochs=3,
                max_steps=5,
                schedule_total_steps=20,
                max_seq_len=64,
                micro_batch_size=2,
                grad_accum_steps=2,
                lr_gate_a=1e-2,
                init_gate_a=0.20,
                gate_freeze_steps=2,
                gate_ramp_steps=2,
                bf16=False,
                use_8bit_adam=False,
                gradient_checkpointing=False,
                resume=True,
            ),
            model=model_bad,
            tokenizer=tok,
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="gate_freeze_steps"):
        run_training(
            TrainingConfig(
                model_type="m5",
                output_dir=run_dir,
                train_parquet=paths["cot_train"],
                val_parquet=paths["cot_val"],
                seed=42,
                num_epochs=3,
                max_steps=5,
                schedule_total_steps=20,
                max_seq_len=64,
                micro_batch_size=2,
                grad_accum_steps=2,
                lr_gate_a=1e-2,
                init_gate_a=0.15,
                gate_freeze_steps=4,
                gate_ramp_steps=2,
                bf16=False,
                use_8bit_adam=False,
                gradient_checkpointing=False,
                resume=True,
            ),
            model=model_bad,
            tokenizer=tok,
            device=torch.device("cpu"),
        )

    # 4. Valid resume to step 6 unfreezes a, moves it off 0.15, and preserves snapshots
    _, model_b = _make_tiny_looped(seed=107)
    summary2 = run_training(
        TrainingConfig(
            model_type="m5",
            output_dir=run_dir,
            train_parquet=paths["cot_train"],
            val_parquet=paths["cot_val"],
            seed=42,
            num_epochs=3,
            max_steps=6,
            schedule_total_steps=20,
            max_seq_len=64,
            micro_batch_size=2,
            grad_accum_steps=2,
            lr_gate_a=1e-2,
            init_gate_a=0.15,
            gate_freeze_steps=2,
            gate_ramp_steps=2,
            val_every_steps=2,
            bf16=False,
            use_8bit_adam=False,
            gradient_checkpointing=False,
            log_every_steps=1,
            save_every_steps=2,
            save_epoch_checkpoints=False,
            resume=True,
        ),
        model=model_b,
        tokenizer=tok,
        device=torch.device("cpu"),
    )
    assert summary2["global_step"] == 6
    assert summary2["resumed_from"] is not None
    learned_a = model_b.loop_gate_a.detach().clone()
    assert not torch.allclose(learned_a, torch.full_like(learned_a, 0.15))

    fv = summary2["final_val_metrics"]
    for key in (
        "mean_alpha",
        "frac_pos_alpha",
        "alpha_mean_abs_ratio",
        "alpha_delta_rms",
        "alpha_path_efficiency",
        "frac_active_channels",
    ):
        assert key in fv and fv[key] is not None
    assert fv["alpha_delta_rms"] > 0.0

    # 5. Re-running at completed target_steps preserves checkpoint's learned `a` (never resets!)
    _, model_c = _make_tiny_looped(seed=107)
    run_training(
        TrainingConfig(
            model_type="m5",
            output_dir=run_dir,
            train_parquet=paths["cot_train"],
            val_parquet=paths["cot_val"],
            seed=42,
            num_epochs=3,
            max_steps=6,
            schedule_total_steps=20,
            max_seq_len=64,
            micro_batch_size=2,
            grad_accum_steps=2,
            lr_gate_a=1e-2,
            init_gate_a=0.15,
            gate_freeze_steps=2,
            gate_ramp_steps=2,
            val_every_steps=2,
            bf16=False,
            use_8bit_adam=False,
            gradient_checkpointing=False,
            resume=True,
        ),
        model=model_c,
        tokenizer=tok,
        device=torch.device("cpu"),
    )
    assert torch.allclose(model_c.loop_gate_a.detach(), learned_a)


def test_val_every_steps_cadence_and_path_efficiency_gates(tmp_path: Path) -> None:
    """Verify val_every_steps cadence (including final step) and path-efficiency gate math."""
    tok = _WordHashTokenizer()
    paths = _write_synthetic_stage2_parquets(tmp_path, tok, n_train=20, n_val=4)
    _, model = _make_tiny_looped(seed=109)

    out_dir = tmp_path / "cadence_run"
    run_training(
        TrainingConfig(
            model_type="m5",
            output_dir=out_dir,
            train_parquet=paths["cot_train"],
            val_parquet=paths["cot_val"],
            seed=42,
            num_epochs=2,
            max_steps=5,
            max_seq_len=64,
            micro_batch_size=2,
            grad_accum_steps=2,
            val_every_steps=2,
            bf16=False,
            use_8bit_adam=False,
            gradient_checkpointing=False,
            log_every_steps=5,
            save_every_steps=5,
            save_epoch_checkpoints=False,
            resume=False,
        ),
        model=model,
        tokenizer=tok,
        device=torch.device("cpu"),
    )
    val_steps = [
        r["step"]
        for r in MetricsLogger(out_dir / TRAIN_METRICS_FILENAME).read_all()
        if r["record_type"] == "val"
    ]
    assert val_steps == [2, 4, 5]

    # Unit-test path efficiency: monotone drift + convergence plateau -> eff == 1.0
    base_v = torch.full((32,), 0.10)
    sign_v = torch.where(torch.arange(32) % 2 == 0, 1.0, -1.0)
    monotone_snaps = [
        (100, base_v),
        (125, base_v + 0.02 * sign_v),
        (150, base_v + 0.05 * sign_v),
        (175, base_v + 0.05 * sign_v),  # converged plateau: zero late increment
    ]
    m_mono = compute_alpha_path_metrics(monotone_snaps, freeze_steps=100, increment_delta_steps=25)
    assert m_mono["alpha_path_efficiency"] == pytest.approx(1.0, abs=1e-6)
    assert m_mono["frac_active_channels"] == pytest.approx(1.0)
    assert m_mono["num_post_unfreeze_intervals"] == 3

    # Oscillatory/reversing path -> low efficiency, fails pre-open gate even if mean|a| is large
    osc_snaps = [
        (100, base_v),
        (125, base_v + 0.03 * sign_v),
        (150, base_v - 0.03 * sign_v),
        (175, base_v + 0.03 * sign_v),
        (200, base_v - 0.02 * sign_v),
    ]
    m_osc = compute_alpha_path_metrics(osc_snaps, freeze_steps=100, increment_delta_steps=50)
    assert m_osc["alpha_path_efficiency"] < 0.25
    assert m_osc["alpha_increment_cos"] is not None

    gate_fail = evaluate_pilot_gates(
        final_val_metrics={
            "mean_abs_alpha": 0.10,
            "max_abs_alpha": 0.14,
            "val_loss_k1": 1.50,
            "val_loss_k3": 1.47,
        },
        grad_norms=[1.2, 1.1, 1.0, 1.0],
        warmup_steps=1,
        init_gate_a=0.10,
        gate_freeze_steps=100,
        alpha_path_metrics=m_osc,
    )
    # Oscillating alpha is reported, but path efficiency no longer blocks (decisions.md §6)
    assert gate_fail["reported_checks"]["alpha_path_efficiency_met"] is False
    assert gate_fail["all_gates_passed"] is True

    gate_pass = evaluate_pilot_gates(
        final_val_metrics={
            "mean_abs_alpha": 0.10,
            "max_abs_alpha": 0.15,
            "val_loss_k1": 1.50,
            "val_loss_k3": 1.47,
        },
        grad_norms=[1.2, 1.1, 1.0, 1.0],
        warmup_steps=1,
        init_gate_a=0.10,
        gate_freeze_steps=100,
        alpha_path_metrics=m_mono,
    )
    assert gate_pass["gates"]["alpha_retained_passed"] is True
    assert gate_pass["gates"]["frac_active_channels_passed"] is True
    assert gate_pass["reported_checks"]["alpha_path_efficiency_met"] is True
    assert gate_pass["reported_checks"]["val_loss_margin_met"] is True
    assert gate_pass["gates"]["no_grad_norm_spikes"] is True
    assert gate_pass["all_gates_passed"] is True

    # Confirm compute_alpha_delta_rms matches exact L2 distance from tanh(init_gate_a)
    assert compute_alpha_delta_rms(base_v + 0.05 * sign_v, init_gate_a=math.atanh(0.10)) == (
        pytest.approx(0.05, abs=1e-6)
    )


def test_probe_gate_init_end_to_end_and_cli_help(tmp_path: Path) -> None:
    """Verify read-only step-0 probe sweeps a_init across k=1..3, writes JSON, and restores a."""
    tok = _WordHashTokenizer()
    paths = _write_synthetic_stage2_parquets(tmp_path, tok, n_train=16, n_val=4)
    _, model = _make_tiny_looped(seed=113)
    out_json = tmp_path / PROBE_REPORT_FILENAME

    report = probe_gate_init(
        output_path=out_json,
        train_parquet=paths["cot_train"],
        val_parquet=paths["cot_val"],
        init_gate_as=(0.0, 0.10, 0.25),
        probe_ks=(2, 3),
        num_grad_draws=2,
        seed=42,
        max_seq_len=64,
        micro_batch_size=2,
        grad_accum_steps=2,
        bf16=False,
        gradient_checkpointing=False,
        partition=LoopPartition(2, 4, 2),
        model=model,
        tokenizer=tok,
        device=torch.device("cpu"),
    )
    assert out_json.exists()
    # Probe must leave model stabilizers untouched (zero-restored)
    assert model.loop_gate_a.abs().max().item() == 0.0
    assert len(report["results"]) == 3
    r0, r1, r2 = report["results"]
    assert r0["val_gap_k3_vs_k1"] == pytest.approx(0.0, abs=1e-6)
    assert r0["max_effective_kick"] == pytest.approx(0.0, abs=1e-6)
    assert r1["per_k"]["k2"]["core_grad_shift_ratio"] > 0.0
    assert r2["per_k"]["k3"]["core_grad_shift_ratio"] > r1["per_k"]["k3"]["core_grad_shift_ratio"]
    assert "pass_2" in r1["pass_perturbation"] and "pass_3" in r1["pass_perturbation"]
    assert "core_diff_cross_batch_cos" in r1["per_k"]["k3"]
    assert "gate_grad_cos" in r1["per_k"]["k3"]

    runner = CliRunner()
    assert runner.invoke(cli_app, ["probe-gate-init", "--help"]).exit_code == 0
