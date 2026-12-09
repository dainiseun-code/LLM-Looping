"""Unit tests for prompt formatting, deterministic parsing, scoring, and citation extraction."""

from __future__ import annotations

import pytest

from llm_looping.data.benchmarks import _format_arc_question, format_boardgameqa_problem
from llm_looping.data.parsing import (
    extract_boardgameqa_citations,
    extract_final_answer,
    score_prediction,
)
from llm_looping.data.prompts import (
    FEW_SHOT_SEPARATOR,
    WorkedExemplar,
    format_plain_few_shot,
    format_plain_zero_shot,
)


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


@pytest.mark.parametrize(
    ("raw", "answer_type", "expected"),
    [
        ("Step 1... Final Answer: **Proved**.", "bgqa_tri", "proved"),
        ("Reasoning... final answer: Disproved\n\nQuestion: next", "bgqa_tri", "disproved"),
        ("No delimiter at all -> proved", "bgqa_tri", ""),
        ("Table confirms row 2.\nFinal Answer: Entailed.", "tabfact_bin", "entailed"),
        ("Row 4 says 2018 not 2019.\nFinal Answer: `refuted`", "tabfact_bin", "refuted"),
        ("Final Answer: (C) whale", "mcq_letter", "C"),
        ("Final Answer: Option B.", "mcq_letter", "B"),
        ("Final Answer: **D**", "mcq_letter", "D"),
        ("Final Answer: true.", "bool_tf", "True"),
        ("Final Answer: FALSE", "bool_tf", "False"),
        ("Final Answer: yes!", "bool_yn", "Yes"),
        ("Final Answer: No.", "bool_yn", "No"),
        ("Final Answer: ] ) > }", "dyck", "] ) > }"),
        ("Final Answer: $1,250.00 dollars", "numeric", "1250"),
        ("Final Answer: -12.50", "numeric", "-12.5"),
        ("First Final Answer: 99\nWait recalc.\nFinal Answer: 42", "numeric", "42"),
    ],
)
def test_extract_final_answer_cases(raw: str, answer_type: str, expected: str) -> None:
    assert extract_final_answer(raw, answer_type) == expected


def test_score_prediction_numeric_and_missing() -> None:
    assert score_prediction("1,250.0", "1250", "numeric") == 1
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

    trace = "From Fact 1 and Fact2, applying Rule 1 and Rule4 yields proved. Final Answer: proved"
    facts, rules = extract_boardgameqa_citations(trace)
    assert facts == {1, 2}
    assert rules == {1, 4}
