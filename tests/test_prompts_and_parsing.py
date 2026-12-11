"""Unit tests for prompt formatting, deterministic parsing, scoring, and citation extraction."""

from __future__ import annotations

import pytest

from llm_looping.config import (
    BBH_ALL_CANDIDATES,
    BBH_LOCKED_SUBTASKS,
    M1_TEACHER_ID,
    MAX_NEW_TOKENS,
    REF_13B_ID,
)
from llm_looping.data.benchmarks import (
    _clean_boardgameqa_exemplar_proof,
    _format_arc_question,
    format_bbh_question,
    format_boardgameqa_problem,
)
from llm_looping.data.parsing import (
    extract_boardgameqa_citations,
    extract_final_answer,
    parse_valid_choices,
    score_prediction,
)
from llm_looping.data.prompts import (
    FEW_SHOT_SEPARATOR,
    WorkedExemplar,
    build_instruct_user_message,
    format_chat_zero_shot,
    format_plain_few_shot,
    format_plain_zero_shot,
)


class _FakeChatTokenizer:
    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        return f"<|user|>\n{conversation[0]['content']}\n<|assistant|>\n"


def test_plain_zero_shot_and_few_shot_format() -> None:
    q = "What is 2 + 2?"
    p0 = format_plain_zero_shot(q)
    assert p0 == "Question:\nWhat is 2 + 2?\n\nReasoning:\n"

    exemplars = [
        WorkedExemplar(question_body="1 + 1?", cot="Add 1 and 1 to get 2.", y_true="2"),
        WorkedExemplar(question_body="2 + 3?", cot="Add 2 and 3 to get 5.", y_true="5"),
    ]
    p2 = format_plain_few_shot(q, exemplars, num_shots=2)
    assert p2.count(FEW_SHOT_SEPARATOR) == 2
    assert "Final Answer: 2" in p2
    assert "Final Answer: 5" in p2
    assert p2.endswith("Question:\nWhat is 2 + 2?\n\nReasoning:\n")


def test_chat_zero_shot_format_avoids_placeholders_and_cites_bgqa() -> None:
    tok = _FakeChatTokenizer()
    msg_bgqa = build_instruct_user_message("Facts:\nFact 1: x", benchmark="boardgameqa")
    assert "`Final Answer:`" in msg_bgqa
    assert "ANSWER" not in msg_bgqa
    assert "<answer>" not in msg_bgqa
    assert "Fact and Rule IDs" in msg_bgqa
    assert "without copying all facts and rules verbatim" in msg_bgqa

    msg_bbh = format_chat_zero_shot("Input: [ [", benchmark="bbh", tokenizer=tok)
    assert "Fact and Rule IDs" not in msg_bbh
    assert "`Final Answer:`" in msg_bbh
    assert "ANSWER" not in msg_bbh
    assert msg_bbh.endswith("<|assistant|>\n")
    assert MAX_NEW_TOKENS == 1024


@pytest.mark.parametrize(
    ("raw", "answer_type", "expected"),
    [
        ("Step 1... Final Answer: **Proved**.", "bgqa_tri", "proved"),
        ("Step 1... **Final Answer**: proved", "bgqa_tri", "proved"),
        ("Step 1... **Final Answer:** unknown", "bgqa_tri", "unknown"),
        ("Step 1... Final Answer: \\boxed{disproved}", "bgqa_tri", "disproved"),
        ("Reasoning... final answer: Disproved\n\nQuestion: next", "bgqa_tri", "disproved"),
        ("No delimiter at all -> proved", "bgqa_tri", ""),
        ("Table confirms row 2.\nFinal Answer: Entailed.", "tabfact_bin", "entailed"),
        ("Row 4 says 2018 not 2019.\nFinal Answer: `refuted`", "tabfact_bin", "refuted"),
        ("Final Answer: (C) whale", "mcq_letter", "C"),
        ("Final Answer: Option B.", "mcq_letter", "B"),
        ("Final Answer: option (D)", "mcq_letter", "D"),
        ("Final Answer: **D**", "mcq_letter", "D"),
        ("Final Answer: \\boxed{B}", "mcq_letter", "B"),
        ("Final Answer: $\\boxed{(E)}$", "mcq_letter", "E"),
        ("Final Answer: B: forest", "mcq_letter", "B"),
        ("Final Answer: B - forest", "mcq_letter", "B"),
        # Strict uppercase-only MCQ rejections (prose & lowercase)
        ("Final Answer: A cat ran away", "mcq_letter", ""),
        ("Final Answer: A decrease in temperature", "mcq_letter", ""),
        ("Final Answer: a decrease in temperature", "mcq_letter", ""),
        ("Final Answer: a", "mcq_letter", ""),
        ("Final Answer: B is the answer", "mcq_letter", ""),
        ("Final Answer: Choice C", "mcq_letter", ""),
        ("Final Answer: true.", "bool_tf", "True"),
        ("Final Answer: FALSE", "bool_tf", "False"),
        ("Final Answer: yes!", "bool_yn", "Yes"),
        ("Final Answer: No.", "bool_yn", "No"),
        ("Final Answer: ] ) > }", "dyck", "] ) > }"),
        ("Final Answer: \\boxed{] } ]}", "dyck", "] } ]"),
        ("Final Answer: $1,250.00 dollars", "numeric", "1250"),
        ("Final Answer: $1,250 dollars (after 10% tax)", "numeric", "1250"),
        ("Final Answer: -12.50", "numeric", "-12.5"),
        ("Final Answer: -0.0", "numeric", "0"),
        ("Final Answer: -0", "numeric", "0"),
        ("Final Answer: \\boxed{42}", "numeric", "42"),
        ("Final Answer: 3 + 4 = 7", "numeric", "7"),
        ("Final Answer: 3 + 4 = \\boxed{7}", "numeric", "7"),
        ("Final Answer: 3 * 4 = $1,250.00", "numeric", "1250"),
        ("Final Answer: x = -3", "numeric", "-3"),
        # Documented known gap on reversed equations (takes RHS after '=' then first number)
        ("Final Answer: 7 = 3 + 4", "numeric", "3"),
        ("First Final Answer: 99\nWait recalc.\nFinal Answer: 42", "numeric", "42"),
        # Newline swallow regression (ARC/MMLU) + post-delimiter RLVR echo & LaTeX unwrapping
        ("Step 4: Provide the final answer:\nFinal Answer: C", "mcq_letter", "C"),
        ("Now, providing the final answer:\n\nFinal Answer: C", "mcq_letter", "C"),
        (
            "### Final Answer:\nThe final answer is \\(D\\). I hope it is correct.",
            "mcq_letter",
            "D",
        ),
        (
            "Final Answer: The final answer is (D). I hope it is correct.",
            "mcq_letter",
            "D",
        ),
        ("**Final Answer: The final answer is C.**", "mcq_letter", "C"),
        ("\\[ \\text{Final Answer: B} \\]", "mcq_letter", "B"),
        ("Final Answer: \\[ \\boxed{42} \\]", "numeric", "42"),
        ("Final Answer: The final answer is \\( \\boxed{D} \\).", "mcq_letter", "D"),
        (
            "Final Answer: The final answer is \\( \\text{C} \\). I hope it is correct.",
            "mcq_letter",
            "C",
        ),
        ("Final Answer: The final answer is \\(\\boxed{\\text{B}}\\).", "mcq_letter", "B"),
        ("Final Answer: The statement is entailed.", "tabfact_bin", "entailed"),
        ("**Final Answer:** The statement is refuted.", "tabfact_bin", "refuted"),
        ("Final Answer: The claim is proved.", "bgqa_tri", "proved"),
        # Strict rejections for negated statement phrasing or missing Final Answer:
        ("Final Answer: The statement is not entailed by the table.", "tabfact_bin", ""),
        ("The statement is entailed.", "tabfact_bin", ""),
        (
            "Final Answer: \\(\\left( \\{ \\{ \\} \\right] \\left[ \\right]\\)",
            "dyck",
            "} ] ]",
        ),
        # Strict rejections must remain empty (no colon, echoed ANSWER placeholder)
        ("The final answer is (D).", "mcq_letter", ""),
        ("Therefore, the final answer is B.", "mcq_letter", ""),
        ("Final Answer: ANSWER: entailed", "tabfact_bin", ""),
        ("Final Answer: ANSWER", "bgqa_tri", ""),
    ],
)
def test_extract_final_answer_cases(raw: str, answer_type: str, expected: str) -> None:
    assert extract_final_answer(raw, answer_type) == expected


def test_extract_final_answer_stop_truncation_toggle() -> None:
    chat_out = "Step 1: check Fact 1.\n\n---\n\nFinal Answer: proved"
    assert extract_final_answer(chat_out, "bgqa_tri", apply_stop_truncation=True) == ""
    assert extract_final_answer(chat_out, "bgqa_tri", apply_stop_truncation=False) == "proved"


def test_mcq_valid_choices_enforcement() -> None:
    four_opts = parse_valid_choices("A,B,C,D")
    assert four_opts == ("A", "B", "C", "D")
    assert extract_final_answer("Final Answer: D", "mcq_letter", valid_choices=four_opts) == "D"
    assert extract_final_answer("Final Answer: E", "mcq_letter", valid_choices=four_opts) == ""

    three_opts = parse_valid_choices("A,B,C")
    assert extract_final_answer("Final Answer: D", "mcq_letter", valid_choices=three_opts) == ""
    assert score_prediction("D", "A", "mcq_letter", valid_choices=three_opts) == 0

    seven_opts = parse_valid_choices("A,B,C,D,E,F,G")
    assert extract_final_answer("Final Answer: (G)", "mcq_letter", valid_choices=seven_opts) == "G"
    assert parse_valid_choices("") is None


def test_score_prediction_numeric_and_missing() -> None:
    assert score_prediction("1,250.0", "1250", "numeric") == 1
    assert score_prediction("-0.0", "0", "numeric") == 1
    assert score_prediction("", "1250", "numeric") == 0
    assert score_prediction("(B)", "B", "mcq_letter") == 1
    assert score_prediction("C", "B", "mcq_letter") == 0


def test_arc_numeric_choice_normalization() -> None:
    q_body, label_map = _format_arc_question(
        "Which gas do plants absorb?",
        {"label": ["1", "2", "3", "4"], "text": ["Oxygen", "CO2", "Nitrogen", "Argon"]},
    )
    assert label_map == {"1": "A", "2": "B", "3": "C", "4": "D"}
    assert "(B) CO2" in q_body


def test_bbh_formatting_dedupes_question_and_extracts_choices() -> None:
    wol_body, wol_choices = format_bbh_question(
        "Question: Sherrie tells the truth. Does Sherrie tell the truth?",
        "bool_yn",
    )
    assert not wol_body.startswith("Question:")
    assert wol_body.endswith("Answer with Yes or No.")
    assert wol_choices == ()

    mcq_body, mcq_choices = format_bbh_question(
        "Who is first?\nOptions:\n(A) Alice\n(B) Bob\n(C) Carol\n(D) Dan\n(E) Eve",
        "mcq_letter",
    )
    assert mcq_body.endswith("Answer with the option letter.")
    assert mcq_choices == ("A", "B", "C", "D", "E")


def test_boardgameqa_formatting_and_citations() -> None:
    rec = {
        "facts": ["The dog sees the cat.", "The cat has a ball."],
        "rules": ["If X sees Y and Y has a ball, then X likes Y."],
        "preferences": ["Rule 1 is preferred over Rule 2."],
        "goal": "The dog likes the cat.",
    }
    formatted = format_boardgameqa_problem(rec)
    assert "Fact 1: The dog sees the cat." in formatted
    assert "Fact 2: The cat has a ball." in formatted
    assert "Rule 1: If X sees Y and Y has a ball, then X likes Y." in formatted
    assert "Preference 1: Rule 1 is preferred over Rule 2." in formatted
    assert "(proved = yes, disproved = no, unknown = not enough information)" in formatted
    assert "Answer with exactly one word: proved, disproved, or unknown." in formatted

    trace = "From Fact 1 and Fact2, applying Rule 1 and Rule4 yields proved. Final Answer: proved"
    facts, rules = extract_boardgameqa_citations(trace)
    assert facts == {1, 2}
    assert rules == {1, 4}


def test_clean_boardgameqa_exemplar_proof_strips_yes_no_tail() -> None:
    proved = 'According to Rule1, so the statement "x" is proved and the answer is "yes".'
    disproved = 'According to Rule2, so the statement "x" is disproved and the answer is "no".'
    unknown = 'The provided information is not enough to prove or disprove the statement "x".'
    assert (
        _clean_boardgameqa_exemplar_proof(proved)
        == 'According to Rule1, so the statement "x" is proved.'
    )
    assert (
        _clean_boardgameqa_exemplar_proof(disproved)
        == 'According to Rule2, so the statement "x" is disproved.'
    )
    assert _clean_boardgameqa_exemplar_proof(unknown) == unknown


def test_boardgameqa_preserves_explicit_rule_ids_and_raises_when_missing() -> None:
    rec = {
        "facts": ["The dog sees the cat."],
        "rules": ["Rule3: If X sees Y, then X likes Y."],
        "preferences": ["Rule 3 is preferred over Rule 2."],
        "goal": "The dog likes the cat.",
    }
    formatted = format_boardgameqa_problem(rec)
    assert "Rule 3: If X sees Y, then X likes Y." in formatted

    with pytest.raises(ValueError, match="missing structured 'facts' and 'rules'"):
        format_boardgameqa_problem({"example": "Raw text only Rule1: x"})


def test_stage1_locked_teacher_and_bbh_subtasks() -> None:
    assert M1_TEACHER_ID == "allenai/OLMo-2-0325-32B-Instruct"
    assert REF_13B_ID == "allenai/OLMo-2-1124-13B-Instruct"
    assert len(BBH_LOCKED_SUBTASKS) == 5
    assert set(BBH_LOCKED_SUBTASKS).issubset(set(BBH_ALL_CANDIDATES))
    assert "dyck_languages" not in BBH_LOCKED_SUBTASKS
    assert "tracking_shuffled_objects_five_objects" not in BBH_LOCKED_SUBTASKS
    assert "tracking_shuffled_objects_seven_objects" not in BBH_LOCKED_SUBTASKS
