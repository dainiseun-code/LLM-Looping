"""CPU unit tests for Stage 2 CoT generation, proof validation, retries, and capping."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

from llm_looping.config import MAX_NEW_TOKENS, STAGE2_COT_SCHEMA, TEMPERATURE
from llm_looping.data.benchmarks import BenchmarkItem, select_entity_disjoint_tabfact_splits
from llm_looping.data.cot_gen import (
    EvaluatedAttempt,
    apply_boardgameqa_caps,
    apply_tabfact_caps,
    check_boardgameqa_proof,
    clean_cot_completion,
    compute_tabfact_table_number_overlap,
    evaluate_attempt,
    extract_boardgameqa_problem_rule_ids,
    generate_stage2_cot,
    tokenize_sft_example,
    validate_boardgameqa_proof_checker,
)
from llm_looping.data.prompts import WorkedExemplar, format_plain_zero_shot
from llm_looping.eval.vllm_backend import GenerationOutput


class _WhitespaceTokenizer:
    eos_token_id: int | None = 999

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [idx + 1 for idx, _ in enumerate(text.split())]

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        assert tokenize is False and add_generation_prompt is True
        return f"<|user|>\n{conversation[0]['content']}\n<|assistant|>\n"


class _ScriptedSamplingBackend:
    """Fake backend recording calls and returning scripted outputs by (prompt_substr, temp>0)."""

    def __init__(self, responder: dict[tuple[str, bool], list[str]]) -> None:
        self.responder = {k: list(v) for k, v in responder.items()}
        self.calls: list[dict[str, object]] = []
        self.closed = False

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
        top_p: float = 1.0,
        seed: int | None = None,
        use_stop_sequences: bool = True,
    ) -> list[GenerationOutput]:
        prompt_list = list(prompts)
        self.calls.append(
            {
                "prompts": prompt_list,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
                "use_stop_sequences": use_stop_sequences,
            }
        )
        is_retry = temperature > 0.0
        outputs: list[GenerationOutput] = []
        for p in prompt_list:
            matched: str | None = None
            for (needle, want_retry), queue in self.responder.items():
                if want_retry == is_retry and needle in p:
                    matched = queue.pop(0) if len(queue) > 1 else queue[0]
                    break
            if matched is None:
                raise KeyError(f"Unscripted prompt (retry={is_retry}): {p[-120:]!r}")
            outputs.append(
                GenerationOutput(
                    text=matched,
                    prompt_tokens=len(p.split()),
                    gen_tokens=len(matched.split()),
                )
            )
        return outputs

    def close(self) -> None:
        self.closed = True


def _make_bgqa_item(
    item_id: str,
    *,
    subset: str = "BoardgameQA-Main-depth2",
    depth: int = 2,
    label: str = "proved",
    num_rules: int = 4,
    gold_proof: str = "Using Rule 1 and Rule 2, proved.",
    tag: str = "",
) -> BenchmarkItem:
    rules_block = "\n".join(
        f"Rule {r}: condition {r} implies conclusion {r}." for r in range(1, num_rules + 1)
    )
    q_body = (
        f"Facts:\nFact 1: alpha {item_id} {tag}.\n"
        f"Rules:\n{rules_block}\n"
        f"Question: Does claim {item_id} hold?\n"
        "Determine whether the claim is proved, disproved, or unknown."
    )
    return BenchmarkItem(
        item_id=item_id,
        tier="in_domain",
        benchmark="boardgameqa",
        subtask=subset,
        answer_type="bgqa_tri",
        question_body=q_body,
        y_true=label,
        rule_depth=depth,
        bgqa_subset=subset,
        gold_proof=gold_proof,
    )


def _make_tf_item(
    item_id: str,
    *,
    label: str = "entailed",
    table_id: str = "t_1",
    table_text: str = "team | wins\nalpha | 1,200\nbeta | 5",
    statement: str = "alpha has 1200 wins",
) -> BenchmarkItem:
    q_body = (
        f"Table:\n{table_text}\n\n"
        f"Statement: {statement} ({item_id})\n"
        "Is the statement entailed or refuted by the table?"
    )
    return BenchmarkItem(
        item_id=item_id,
        tier="in_domain",
        benchmark="tabfact",
        subtask="train",
        answer_type="tabfact_bin",
        question_body=q_body,
        y_true=label,
        table_id=table_id,
        table_rows=2,
    )


def test_boardgameqa_proof_checker_rules_facts_and_unknown_exemption() -> None:
    # Rule-only gold proof (real BoardgameQA format)
    assert check_boardgameqa_proof(
        "By Rule1 and Rule 3, the claim holds.",
        "According to Rule1 and Rule3, proved.",
        "proved",
    )
    assert not check_boardgameqa_proof(
        "By Rule 1 alone, the claim holds.",
        "According to Rule1 and Rule3, proved.",
        "proved",
    )
    # Gold proof containing both Fact and Rule IDs must require both
    assert check_boardgameqa_proof(
        "From Fact 2 and Rule 4, we disprove it.",
        "Fact 2 with Rule 4 disproves the goal.",
        "disproved",
    )
    assert not check_boardgameqa_proof(
        "From Rule 4 only, we disprove it.",
        "Fact 2 with Rule 4 disproves the goal.",
        "disproved",
    )
    # Unknown items are exempt from the positive proof check
    assert check_boardgameqa_proof(
        "There is not enough information.",
        "Not enough information to prove or disprove.",
        "unknown",
    )
    # Non-unknown with empty gold citations never vacuously passes
    assert not check_boardgameqa_proof("By Rule 1.", "No citations here.", "proved")

    item = _make_bgqa_item("x1", num_rules=5)
    assert extract_boardgameqa_problem_rule_ids(item.question_body) == {1, 2, 3, 4, 5}


def test_within_item_proof_validation_passes_and_catches_weak_traces() -> None:
    # Passing case: wrong-label trace misses gold rules; passing trace does NOT spam distractors
    good_items = [
        _make_bgqa_item("g1", label="proved", num_rules=4, gold_proof="Rule 1 and Rule 2."),
        _make_bgqa_item("g2", label="disproved", num_rules=4, gold_proof="Rule 1."),
        _make_bgqa_item("g3", label="proved", num_rules=2, gold_proof="Rule 1 and Rule 2."),
        _make_bgqa_item("g4", label="proved", num_rules=4, gold_proof="Rule 1 and Rule 2."),
    ]
    good_evals = [
        evaluate_attempt(
            good_items[0],
            "Apply Rule 1 and Rule 2.\nFinal Answer: proved",
            split="train",
            attempt_index=0,
            apply_stop_truncation=True,
        ),
        evaluate_attempt(
            good_items[1],
            "Apply Rule 1.\nFinal Answer: disproved",
            split="train",
            attempt_index=0,
            apply_stop_truncation=True,
        ),
        # No distractor rules (gold == all problem rules) -> skipped cleanly in swapped check
        evaluate_attempt(
            good_items[2],
            "Apply Rule 1 and Rule 2.\nFinal Answer: proved",
            split="train",
            attempt_index=0,
            apply_stop_truncation=True,
        ),
        # Wrong-label trace that cites wrong rule (Rule 3) -> does NOT false-pass
        evaluate_attempt(
            good_items[3],
            "Apply Rule 3.\nFinal Answer: disproved",
            split="train",
            attempt_index=0,
            apply_stop_truncation=True,
        ),
    ]
    rep = validate_boardgameqa_proof_checker(good_evals, seed=42)
    assert rep.passed is True
    assert rep.wrong_label_total == 1
    assert rep.wrong_label_false_passes == 0
    assert rep.swapped_rule_eligible == 2
    assert rep.swapped_rule_skipped_no_distractor == 1
    assert rep.swapped_rule_false_passes == 0

    # Failing case 1: wrong-label trace cites all gold rules -> 100% wrong-label false-pass
    bad_wrong_evals = list(good_evals[:3]) + [
        evaluate_attempt(
            good_items[3],
            "Apply Rule 1 and Rule 2.\nFinal Answer: disproved",
            split="train",
            attempt_index=0,
            apply_stop_truncation=True,
        )
    ]
    rep_wrong = validate_boardgameqa_proof_checker(bad_wrong_evals, seed=42)
    assert rep_wrong.passed is False
    assert rep_wrong.wrong_label_false_pass_rate == 1.0

    # Failing case 2: shotgun rule-spamming trace cites every rule 1..4 -> fails precision & swap
    spam_evals = [
        evaluate_attempt(
            good_items[0],
            "Apply Rule 1, Rule 2, Rule 3, and Rule 4.\nFinal Answer: proved",
            split="train",
            attempt_index=0,
            apply_stop_truncation=True,
            min_rule_precision=0.0,
        ),
        good_evals[3],
    ]
    rep_spam = validate_boardgameqa_proof_checker(spam_evals, seed=42, min_rule_precision=0.0)
    assert rep_spam.passed is False
    assert rep_spam.swapped_rule_false_pass_rate == 1.0

    # Active-rule precision rejects shotgun rule-spamming directly and allows dismissed distractors
    assert not check_boardgameqa_proof(
        "Apply Rule 1, Rule 2, Rule 3, and Rule 4.",
        "According to Rule 1, proved.",
        "proved",
    )
    assert check_boardgameqa_proof(
        "Rule 3 does not apply. According to Rule 1 and Rule 2, proved.",
        "According to Rule 1 and Rule 2, and for conflicting Rule 4 we cannot prove antecedent.",
        "proved",
    )


def test_boardgameqa_cell_and_unknown_parity_caps() -> None:
    attempts: list[EvaluatedAttempt] = []
    # Subset A: 200 proved, 200 disproved, 200 unknown -> capped at 160 / 160 / 160
    for idx in range(200):
        for lbl in ("proved", "disproved", "unknown"):
            it = _make_bgqa_item(
                f"a_{lbl}_{idx}", subset="BoardgameQA-Main-depth1", depth=1, label=lbl
            )
            attempts.append(
                evaluate_attempt(
                    it,
                    f"Using Rule 1 and Rule 2.\nFinal Answer: {lbl}",
                    split="train",
                    attempt_index=0,
                    apply_stop_truncation=True,
                )
            )
    # Subset B: 5 proved, 6 disproved, 50 unknown -> keep ALL 5 proved & 6 disproved,
    # and cap unknown at min(160, ceil(0.5*(5+6))) = 6 (never below parity!)
    for idx in range(5):
        it = _make_bgqa_item(
            f"b_p_{idx}", subset="BoardgameQA-Main-depth3", depth=3, label="proved"
        )
        attempts.append(
            evaluate_attempt(
                it,
                "Using Rule 1 and Rule 2.\nFinal Answer: proved",
                split="train",
                attempt_index=0,
                apply_stop_truncation=True,
            )
        )
    for idx in range(6):
        it = _make_bgqa_item(
            f"b_d_{idx}", subset="BoardgameQA-Main-depth3", depth=3, label="disproved"
        )
        attempts.append(
            evaluate_attempt(
                it,
                "Using Rule 1 and Rule 2.\nFinal Answer: disproved",
                split="train",
                attempt_index=0,
                apply_stop_truncation=True,
            )
        )
    for idx in range(50):
        it = _make_bgqa_item(
            f"b_u_{idx}", subset="BoardgameQA-Main-depth3", depth=3, label="unknown"
        )
        attempts.append(
            evaluate_attempt(
                it,
                "Not enough info.\nFinal Answer: unknown",
                split="train",
                attempt_index=0,
                apply_stop_truncation=True,
            )
        )

    kept = apply_boardgameqa_caps(attempts, cell_cap=160, seed=42)
    counts: dict[tuple[str, str], int] = {}
    for att in kept:
        key = (att.item.bgqa_subset or "", att.item.y_true)
        counts[key] = counts.get(key, 0) + 1

    assert counts[("BoardgameQA-Main-depth1", "proved")] == 160
    assert counts[("BoardgameQA-Main-depth1", "disproved")] == 160
    assert counts[("BoardgameQA-Main-depth1", "unknown")] == 160
    assert counts[("BoardgameQA-Main-depth3", "proved")] == 5
    assert counts[("BoardgameQA-Main-depth3", "disproved")] == 6
    assert counts[("BoardgameQA-Main-depth3", "unknown")] == 6

    # Multiple depths on the same subset name must raise ValueError
    bad_depth = [
        evaluate_attempt(
            _make_bgqa_item("bad1", subset="DupSubset", depth=1, label="proved"),
            "Rule 1 and Rule 2.\nFinal Answer: proved",
            split="train",
            attempt_index=0,
            apply_stop_truncation=True,
        ),
        evaluate_attempt(
            _make_bgqa_item("bad2", subset="DupSubset", depth=2, label="proved"),
            "Rule 1 and Rule 2.\nFinal Answer: proved",
            split="train",
            attempt_index=0,
            apply_stop_truncation=True,
        ),
    ]
    with pytest.raises(ValueError, match="multiple depths"):
        apply_boardgameqa_caps(bad_depth)


def test_tabfact_caps_table_limit_class_limit_total_limit_and_number_telemetry() -> None:
    attempts: list[EvaluatedAttempt] = []
    # Table t_hot has 10 items (5 entailed + 5 refuted); only <= 3 TOTAL may be kept across classes
    for idx in range(5):
        for lbl in ("entailed", "refuted"):
            it = _make_tf_item(f"hot_{lbl}_{idx}", label=lbl, table_id="t_hot")
            attempts.append(
                evaluate_attempt(
                    it,
                    "Row shows 1200 wins, total 2 rows.\nFinal Answer: " + lbl,
                    split="train",
                    attempt_index=0,
                    apply_stop_truncation=False,
                )
            )
    # Distinct tables for remaining items
    for idx in range(10):
        for lbl in ("entailed", "refuted"):
            it = _make_tf_item(f"uniq_{lbl}_{idx}", label=lbl, table_id=f"t_{lbl}_{idx}")
            attempts.append(
                evaluate_attempt(
                    it,
                    "Alpha has 1200 wins.\nFinal Answer: " + lbl,
                    split="train",
                    attempt_index=0,
                    apply_stop_truncation=False,
                )
            )

    # Cap total <= 10 (simulating BoardgameQA yield = 10), class cap 3000, <= 3 per table_id
    kept = apply_tabfact_caps(attempts, max_per_class=3000, max_per_table=3, max_total=10, seed=42)
    assert len(kept) == 10
    assert sum(1 for a in kept if a.item.y_true == "entailed") == 5
    assert sum(1 for a in kept if a.item.y_true == "refuted") == 5
    table_counts: dict[str, int] = {}
    for a in kept:
        tid = a.item.table_id or ""
        table_counts[tid] = table_counts.get(tid, 0) + 1
    assert max(table_counts.values()) <= 3
    assert table_counts.get("t_hot", 0) <= 3

    # Verify max_per_class is genuinely binding when max_total exceeds 2 * max_per_class
    kept_class_bound = apply_tabfact_caps(
        attempts, max_per_class=4, max_per_table=3, max_total=100, seed=42
    )
    assert len(kept_class_bound) == 8
    assert sum(1 for a in kept_class_bound if a.item.y_true == "entailed") == 4
    assert sum(1 for a in kept_class_bound if a.item.y_true == "refuted") == 4

    # Verify read-only table-number overlap telemetry normalizes 1,200 == 1200 and handles counts
    tf_item = _make_tf_item("num_test")
    overlap = compute_tabfact_table_number_overlap(
        tf_item.question_body,
        "Alpha has 1200 wins and there are 2 teams in total.",
    )
    assert overlap == pytest.approx(0.5)  # 1200 in table, 2 not in table
    assert compute_tabfact_table_number_overlap(tf_item.question_body, "No digits here.") is None


def test_clean_cot_completion_and_tokenize_sft_example() -> None:
    pred, reasoning, comp = clean_cot_completion(
        "Step 1: check Rule 1.\nFinal Answer: **Proved**.\n\n---\n\nNext Q",
        answer_type="bgqa_tri",
        y_true="proved",
        apply_stop_truncation=True,
    )
    assert pred == "proved"
    assert reasoning == "Step 1: check Rule 1."
    assert comp == "Step 1: check Rule 1.\nFinal Answer: proved"

    # Degenerate bare label with zero reasoning must be rejected
    pred_empty, reasoning_empty, comp_empty = clean_cot_completion(
        "Final Answer: proved",
        answer_type="bgqa_tri",
        y_true="proved",
        apply_stop_truncation=True,
    )
    assert pred_empty == "proved"
    assert reasoning_empty is None
    assert comp_empty is None

    tok = _WhitespaceTokenizer()
    ids, p_toks, c_toks = tokenize_sft_example("Question:\nhello\n\nReasoning:\n", comp, tok)
    assert len(ids) == p_toks + c_toks
    assert ids[-1] == 999


def test_generate_stage2_cot_e2e_strips_exemplars_gates_retries_and_resumes(
    tmp_path: Path,
) -> None:
    bgqa_ex = [
        WorkedExemplar(question_body="EXEMPLAR_Q1", cot="Rule 1.", y_true="proved", source_id="e1"),
        WorkedExemplar(
            question_body="EXEMPLAR_Q2", cot="Rule 2.", y_true="disproved", source_id="e2"
        ),
        WorkedExemplar(
            question_body="EXEMPLAR_Q3", cot="Unknown.", y_true="unknown", source_id="e3"
        ),
    ]
    tf_ex = [
        WorkedExemplar(
            question_body="TF_EX1",
            cot="Row 1.",
            y_true="entailed",
            source_id="tfe1",
            table_id="et1",
        ),
        WorkedExemplar(
            question_body="TF_EX2", cot="Row 2.", y_true="refuted", source_id="tfe2", table_id="et2"
        ),
        WorkedExemplar(
            question_body="TF_EX3",
            cot="Row 3.",
            y_true="entailed",
            source_id="tfe3",
            table_id="et3",
        ),
    ]
    bgqa_train = [
        _make_bgqa_item("bg_d1_ok", subset="Main-depth1", depth=1, label="proved", num_rules=4),
        _make_bgqa_item("bg_d1_wrong", subset="Main-depth1", depth=1, label="proved", num_rules=4),
        _make_bgqa_item(
            "bg_d3_retry", subset="Main-depth3", depth=3, label="disproved", num_rules=4
        ),
        _make_bgqa_item(
            "bg_d3_unk_fail", subset="Main-depth3", depth=3, label="unknown", num_rules=4
        ),
    ]
    bgqa_val = [
        _make_bgqa_item("bg_val_1", subset="Main-depth1", depth=1, label="proved", num_rules=4),
    ]
    tf_train = [
        _make_tf_item("tf_tr_1", label="entailed", table_id="tb_1"),
        _make_tf_item("tf_tr_2", label="refuted", table_id="tb_2"),
        _make_tf_item("tf_tr_3", label="entailed", table_id="tb_3"),
        _make_tf_item("tf_tr_4", label="refuted", table_id="tb_4"),
    ]
    tf_val = [
        _make_tf_item("tf_val_1", label="entailed", table_id="tb_val_1"),
    ]

    # Script: bg_d1_ok passes; bg_d1_wrong fails label & proof (validating checker!);
    # bg_d3_retry fails pass-1, then succeeds on retry #1 (label + proof);
    # bg_d3_unk_fail fails pass-1 and must NOT be retried!
    responder = {
        ("bg_d1_ok", False): ["Using Rule 1 and Rule 2.\nFinal Answer: proved"],
        ("bg_d1_wrong", False): ["Using Rule 3.\nFinal Answer: disproved"],
        ("bg_d3_retry", False): ["Wrong Rule 4.\nFinal Answer: proved"],
        ("bg_d3_retry", True): [
            # First retry gets label right but misses Rule 2 -> rejected!
            "Only Rule 1.\nFinal Answer: disproved",
            # Second retry gets both label and Rule 1 + Rule 2 -> accepted!
            "By Rule 1 and Rule 2.\nFinal Answer: disproved",
        ],
        ("bg_d3_unk_fail", False): ["Guessing proved.\nFinal Answer: proved"],
        ("bg_val_1", False): ["Using Rule 1 and Rule 2.\nFinal Answer: proved"],
        ("tf_tr_1", False): ["Table shows 1200.\nFinal Answer: entailed"],
        ("tf_tr_2", False): ["Table refutes statement.\nFinal Answer: refuted"],
        ("tf_tr_3", False): ["Table confirms 1200.\nFinal Answer: entailed"],
        ("tf_tr_4", False): ["Table refutes statement.\nFinal Answer: refuted"],
        ("tf_val_1", False): ["Table shows 1200.\nFinal Answer: entailed"],
    }
    backend = _ScriptedSamplingBackend(responder)
    tok = _WhitespaceTokenizer()
    out_dir = tmp_path / "stage2_out"

    summary = generate_stage2_cot(
        output_dir=out_dir,
        seed=42,
        max_depth3_retries=3,
        bgqa_chunk_size=2,
        tabfact_chunk_size=2,
        backend=backend,
        student_tokenizer=tok,
        teacher_tokenizer=tok,
        bgqa_train_items=bgqa_train,
        bgqa_val_items=bgqa_val,
        bgqa_exemplars=bgqa_ex,
        tabfact_train_items=tf_train,
        tabfact_val_items=tf_val,
        tabfact_exemplars=tf_ex,
    )

    assert summary["boardgameqa"]["proof_validation"]["passed"] is True
    assert summary["boardgameqa"]["depth3_retry_ran"] is True
    assert summary["boardgameqa"]["depth3_retry_rescued"] == 1
    # BoardgameQA kept = 2 (bg_d1_ok + bg_d3_retry); TabFact capped <= BoardgameQA yield (= 2)!
    assert summary["boardgameqa"]["post_cap_kept"] == 2
    assert summary["tabfact"]["post_cap_kept"] == 2
    assert (
        summary["acceptance_rates"]["boardgameqa"]["by_depth"]["depth_3"]["post_retry_accepted"]
        == 1
    )
    assert summary["acceptance_rates"]["tabfact"]["overall"]["pass1_rate"] == 1.0

    # Confirm teacher received 3-shot exemplars on BoardgameQA, and retry calls ONLY hit bg_d3_retry
    retry_calls = [c for c in backend.calls if float(str(c["temperature"])) > 0.0]
    assert len(retry_calls) == 2
    for rc in retry_calls:
        prompts_sent = rc["prompts"]
        assert isinstance(prompts_sent, list)
        assert len(prompts_sent) == 1
        assert "bg_d3_retry" in prompts_sent[0]
        assert "EXEMPLAR_Q1" in prompts_sent[0]
        assert "bg_d3_unk_fail" not in prompts_sent[0]

    # Confirm saved stage2_cot_train.parquet stripped ALL 3-shot exemplars & chat tags to 0-shot
    train_df = pl.read_parquet(out_dir / "stage2_cot_train.parquet")
    assert train_df.schema == STAGE2_COT_SCHEMA
    assert train_df.height == 4
    for row in train_df.iter_rows(named=True):
        assert row["prompt_text"] == format_plain_zero_shot(row["question_body"])
        assert "EXEMPLAR_Q1" not in row["prompt_text"]
        assert "<|user|>" not in row["prompt_text"]
        assert row["completion_text"].endswith(f"\nFinal Answer: {row['y_true']}")
        assert row["total_tokens"] == row["prompt_tokens"] + row["completion_tokens"]

    # Confirm unfiltered val prompts saved for both tasks
    val_prompts = pl.read_parquet(out_dir / "stage2_val_prompts.parquet")
    assert val_prompts.height == 2

    # Confirm resume: re-running on same output_dir invokes ZERO new backend calls
    calls_before = len(backend.calls)
    summary2 = generate_stage2_cot(
        output_dir=out_dir,
        seed=42,
        max_depth3_retries=3,
        backend=backend,
        student_tokenizer=tok,
        teacher_tokenizer=tok,
        bgqa_train_items=bgqa_train,
        bgqa_val_items=bgqa_val,
        bgqa_exemplars=bgqa_ex,
        tabfact_train_items=tf_train,
        tabfact_val_items=tf_val,
        tabfact_exemplars=tf_ex,
    )
    assert len(backend.calls) == calls_before
    assert (
        summary2["train_token_stats"]["supervised_token_budget_N"]
        == summary["train_token_stats"]["supervised_token_budget_N"]
    )


def test_depth3_retries_blocked_when_proof_validation_fails(tmp_path: Path) -> None:
    bgqa_ex = [
        WorkedExemplar(question_body="EX1", cot="Rule 1.", y_true="proved", source_id="e1"),
        WorkedExemplar(question_body="EX2", cot="Rule 2.", y_true="disproved", source_id="e2"),
        WorkedExemplar(question_body="EX3", cot="Unknown.", y_true="unknown", source_id="e3"),
    ]
    tf_ex = [
        WorkedExemplar(
            question_body="T1", cot="R1", y_true="entailed", source_id="t1", table_id="a"
        ),
        WorkedExemplar(
            question_body="T2", cot="R2", y_true="refuted", source_id="t2", table_id="b"
        ),
        WorkedExemplar(
            question_body="T3", cot="R3", y_true="entailed", source_id="t3", table_id="c"
        ),
    ]
    bgqa_train = [
        _make_bgqa_item("ok1", subset="Main-depth1", depth=1, label="proved", num_rules=4),
        # Wrong label BUT cites gold Rule 1 & Rule 2 -> 100% wrong-label false-pass!
        _make_bgqa_item("bad1", subset="Main-depth1", depth=1, label="proved", num_rules=4),
        _make_bgqa_item("d3_fail", subset="Main-depth3", depth=3, label="disproved", num_rules=4),
    ]
    responder = {
        ("ok1", False): ["Using Rule 1 and Rule 2.\nFinal Answer: proved"],
        ("bad1", False): ["Using Rule 1 and Rule 2.\nFinal Answer: disproved"],
        ("d3_fail", False): ["Wrong.\nFinal Answer: proved"],
        ("tf1", False): ["Table ok.\nFinal Answer: entailed"],
    }
    backend = _ScriptedSamplingBackend(responder)
    tok = _WhitespaceTokenizer()
    summary = generate_stage2_cot(
        output_dir=tmp_path / "blocked",
        max_depth3_retries=3,
        backend=backend,
        student_tokenizer=tok,
        teacher_tokenizer=tok,
        bgqa_train_items=bgqa_train,
        bgqa_val_items=[],
        bgqa_exemplars=bgqa_ex,
        tabfact_train_items=[_make_tf_item("tf1", label="entailed", table_id="tb1")],
        tabfact_val_items=[],
        tabfact_exemplars=tf_ex,
    )
    assert summary["boardgameqa"]["proof_validation"]["passed"] is False
    assert summary["boardgameqa"]["depth3_retry_ran"] is False
    assert summary["boardgameqa"]["depth3_retry_rescued"] == 0
    assert all(float(str(c["temperature"])) == 0.0 for c in backend.calls)


def test_select_entity_disjoint_tabfact_splits_blocks_test_val_and_exemplar_tables() -> None:
    val_pool = [
        _make_tf_item("ex_src_1", label="entailed", table_id="t_ex_1"),
        _make_tf_item("val_leak_test", label="entailed", table_id="t_test_1"),
        _make_tf_item("val_ok_e1", label="entailed", table_id="t_val_1"),
        _make_tf_item("val_ok_r1", label="refuted", table_id="t_val_2"),
    ]
    train_pool = [
        _make_tf_item("tr_leak_test", label="entailed", table_id="t_test_1"),
        _make_tf_item("tr_leak_val", label="refuted", table_id="t_val_1"),
        _make_tf_item("tr_leak_ex", label="entailed", table_id="t_ex_1"),
        _make_tf_item("tr_ok_e1", label="entailed", table_id="t_tr_1"),
        _make_tf_item("tr_ok_r1", label="refuted", table_id="t_tr_2"),
    ]
    tr, va = select_entity_disjoint_tabfact_splits(
        train_pool,
        val_pool,
        test_table_ids={"t_test_1"},
        exemplar_source_ids={"ex_src_1"},
        exemplar_table_ids={"t_ex_1"},
        val_size=2,
        train_pool_per_class=5,
        seed=42,
    )
    assert {x.item_id for x in va} == {"val_ok_e1", "val_ok_r1"}
    assert {x.item_id for x in tr} == {"tr_ok_e1", "tr_ok_r1"}
    tr_tables = {x.table_id for x in tr}
    va_tables = {x.table_id for x in va}
    assert not (tr_tables & va_tables)
    assert not ((tr_tables | va_tables) & {"t_test_1", "t_ex_1"})


def test_generate_stage2_cot_skips_over_context_limit_train_items(tmp_path: Path) -> None:
    bgqa_ex = [
        WorkedExemplar(question_body="E1", cot="Rule 1.", y_true="proved", source_id="e1"),
        WorkedExemplar(question_body="E2", cot="Rule 2.", y_true="disproved", source_id="e2"),
        WorkedExemplar(question_body="E3", cot="Unknown.", y_true="unknown", source_id="e3"),
    ]
    tf_ex = [
        WorkedExemplar(
            question_body="T1", cot="R1", y_true="entailed", source_id="t1", table_id="a"
        ),
        WorkedExemplar(
            question_body="T2", cot="R2", y_true="refuted", source_id="t2", table_id="b"
        ),
        WorkedExemplar(
            question_body="T3", cot="R3", y_true="entailed", source_id="t3", table_id="c"
        ),
    ]
    huge_table = " ".join(["cell"] * 3500)
    tf_train = [
        _make_tf_item("tf_ok", label="entailed", table_id="tb_ok"),
        _make_tf_item("tf_huge", label="refuted", table_id="tb_huge", table_text=huge_table),
    ]
    backend = _ScriptedSamplingBackend(
        {
            ("bg_ok", False): ["Rule 1 and Rule 2.\nFinal Answer: proved"],
            ("tf_ok", False): ["Table confirms 1200.\nFinal Answer: entailed"],
        }
    )
    tok = _WhitespaceTokenizer()
    summary = generate_stage2_cot(
        output_dir=tmp_path / "ctx_guard",
        max_depth3_retries=0,
        backend=backend,
        student_tokenizer=tok,
        teacher_tokenizer=tok,
        bgqa_train_items=[_make_bgqa_item("bg_ok", subset="Main-depth1", depth=1, label="proved")],
        bgqa_val_items=[],
        bgqa_exemplars=bgqa_ex,
        tabfact_train_items=tf_train,
        tabfact_val_items=[],
        tabfact_exemplars=tf_ex,
    )
    assert summary["tabfact"]["skipped_over_context_limit"] == 1
    assert summary["tabfact"]["train_candidates"] == 1
    assert summary["tabfact"]["post_cap_kept"] == 1


def test_select_entity_disjoint_tabfact_dedupes_train_and_filters_overlong_val() -> None:
    dup_q = _make_tf_item("tr_dup_1", label="entailed", table_id="t_a")
    dup_q2 = BenchmarkItem(
        item_id="tr_dup_2",
        tier="in_domain",
        benchmark="tabfact",
        subtask="train",
        answer_type="tabfact_bin",
        question_body=dup_q.question_body,
        y_true="entailed",
        table_id="t_b",
        table_rows=2,
    )
    train_pool = [
        dup_q,
        dup_q2,
        _make_tf_item("tr_ref_1", label="refuted", table_id="t_c"),
    ]
    val_pool = [
        _make_tf_item("val_huge", label="entailed", table_id="t_v0", table_text="x " * 500),
        _make_tf_item("val_e1", label="entailed", table_id="t_v1"),
        _make_tf_item("val_r1", label="refuted", table_id="t_v2"),
    ]
    tr, va = select_entity_disjoint_tabfact_splits(
        train_pool,
        val_pool,
        test_table_ids=set(),
        exemplar_source_ids=set(),
        exemplar_table_ids=set(),
        val_size=2,
        train_pool_per_class=5,
        seed=42,
        item_filter=lambda it: len(it.question_body) < 400,
    )
    assert {x.item_id for x in va} == {"val_e1", "val_r1"}
    # Duplicate question_body within train must be deduplicated
    assert len({x.question_body for x in tr}) == len(tr)
    assert len(tr) == 2
