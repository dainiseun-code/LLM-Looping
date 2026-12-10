"""Fast CPU fp32 unit tests for LoopedOLMo2 mechanistic activation probes."""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, Olmo2Config, Olmo2ForCausalLM

from llm_looping.config import LOOP_PROBES_SCHEMA
from llm_looping.models.looped_olmo2 import LoopedOLMo2, LoopPartition
from llm_looping.models.probes import ProbePrompt, run_loop_probes


def _make_probe_model(seed: int = 55) -> LoopedOLMo2:
    torch.manual_seed(seed)
    cfg = Olmo2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        pad_token_id=0,
    )
    base = AutoModelForCausalLM.from_config(cfg)
    assert isinstance(base, Olmo2ForCausalLM)
    base.float()
    model = LoopedOLMo2(base, partition=LoopPartition(2, 4, 2)).float()
    with torch.no_grad():
        model.loop_gate_a.copy_(torch.randn_like(model.loop_gate_a) * 0.4)
        model.prelude_anchor_beta.copy_(torch.randn_like(model.prelude_anchor_beta) * 0.2)
        model.refinement_step_emb.copy_(torch.randn_like(model.refinement_step_emb) * 0.2)
    model.eval()
    return model


def test_run_loop_probes_schema_finiteness_and_early_exit_parity(tmp_path: Path) -> None:
    """Verify probe schema, finiteness, and exact parity with standalone num_loops=i passes."""
    model = _make_probe_model()
    prompts = [
        ProbePrompt(item_id="p_short", benchmark="bbh", input_ids=[4, 9, 15, 22]),
        ProbePrompt(item_id="p_long", benchmark="arc_challenge", input_ids=[3, 7, 11, 18, 25, 31]),
        ProbePrompt(item_id="p_mid", benchmark="boardgameqa", input_ids=[8, 12, 16, 20, 24]),
    ]
    out_path = tmp_path / "loop_probes.parquet"
    df = run_loop_probes(
        model,
        prompts,
        model_id="m5_tiny",
        seed=42,
        max_k=4,
        batch_size=2,
        output_parquet=out_path,
    )

    assert out_path.exists()
    reloaded = pl.read_parquet(out_path)
    assert df.equals(reloaded)
    assert reloaded.schema == LOOP_PROBES_SCHEMA
    assert reloaded.height == len(prompts) * 4

    float_cols = [
        "cos_sim_prev",
        "cos_sim_prelude",
        "norm_h",
        "delta_norm",
        "early_exit_top1_prob",
        "early_exit_entropy",
        "early_exit_kl_to_final",
        "mean_abs_alpha",
        "max_abs_alpha",
        "mean_abs_beta",
        "step_emb_norm_ratio",
    ]
    for row in reloaded.iter_rows(named=True):
        for col in float_cols:
            assert math.isfinite(float(row[col])), f"Non-finite {col} in {row}"
        assert -1.0001 <= float(row["cos_sim_prev"]) <= 1.0001
        assert -1.0001 <= float(row["cos_sim_prelude"]) <= 1.0001
        assert float(row["norm_h"]) > 0.0
        assert 0.0 <= float(row["early_exit_top1_prob"]) <= 1.0
        assert float(row["early_exit_entropy"]) >= 0.0
        assert float(row["early_exit_kl_to_final"]) >= 0.0
        if int(row["loop_step"]) == 4:
            assert float(row["early_exit_kl_to_final"]) < 1e-6

    # Early-exit logits from single k=4 pass must match standalone num_loops=i passes exactly
    with torch.no_grad():
        for item in prompts:
            ids = torch.tensor([list(item.input_ids)], dtype=torch.long)
            for k_i in (1, 2, 3, 4):
                standalone_logits = model(input_ids=ids, num_loops=k_i).logits[0, -1].float()
                probs = F.softmax(standalone_logits, dim=-1)
                exp_prob, exp_id = probs.max(dim=-1)
                probe_row = reloaded.filter(
                    (pl.col("item_id") == item.item_id) & (pl.col("loop_step") == k_i)
                ).row(0, named=True)
                assert int(probe_row["early_exit_top1_id"]) == int(exp_id.item())
                assert abs(float(probe_row["early_exit_top1_prob"]) - float(exp_prob.item())) < 1e-6


def test_step0_identity_probes_show_zero_loop_drift() -> None:
    """At step 0 (zero stabilizers), h^(2..k) == h^(1), so delta_norm == 0 and cos_sim_prev == 1."""
    torch.manual_seed(77)
    cfg = Olmo2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        pad_token_id=0,
    )
    base = AutoModelForCausalLM.from_config(cfg)
    assert isinstance(base, Olmo2ForCausalLM)
    base.float()
    model = LoopedOLMo2(base, partition=LoopPartition(2, 4, 2)).float()

    df = run_loop_probes(
        model,
        [ProbePrompt(item_id="z1", benchmark="gsm8k", input_ids=[5, 10, 15, 20])],
        model_id="m2_zero_init",
        max_k=3,
    )
    for row in df.filter(pl.col("loop_step") >= 2).iter_rows(named=True):
        assert float(row["delta_norm"]) < 1e-6
        assert abs(float(row["cos_sim_prev"]) - 1.0) < 1e-6
        assert float(row["early_exit_kl_to_final"]) < 1e-6
        assert float(row["mean_abs_alpha"]) == 0.0
