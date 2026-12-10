"""Shared plain-text and chat-template CoT prompt builders (M1, 7B, M2-M5)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class WorkedExemplar:
    """A non-test worked example used for few-shot CoT prompting on base models."""

    question_body: str
    cot: str
    y_true: str
    source_id: str | None = None
    table_id: str | None = None


class ChatTokenizer(Protocol):
    """Minimal protocol for HuggingFace tokenizers supporting apply_chat_template."""

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str: ...


FEW_SHOT_SEPARATOR = "\n\n---\n\n"
STOP_SEQUENCES: list[str] = ["\n\nQuestion:", "\n\n---"]


def format_plain_zero_shot(question_body: str) -> str:
    """Build the canonical plain-text 0-shot CoT prompt shared by M2-M5."""
    return f"Question:\n{question_body.strip()}\n\nReasoning:\n"


def format_plain_sft_example(question_body: str, cot: str, y_true: str) -> str:
    """Build a complete plain-text SFT / worked-exemplar block ending in Final Answer."""
    return (
        f"Question:\n{question_body.strip()}\n\n"
        f"Reasoning:\n{cot.strip()}\n"
        f"Final Answer: {y_true.strip()}"
    )


def format_plain_few_shot(
    question_body: str,
    exemplars: Sequence[WorkedExemplar],
    num_shots: int = 3,
) -> str:
    """Build a k-shot plain-text CoT prompt from fixed non-test exemplars."""
    if num_shots <= 0:
        return format_plain_zero_shot(question_body)
    chosen = list(exemplars[:num_shots])
    blocks = [format_plain_sft_example(ex.question_body, ex.cot, ex.y_true) for ex in chosen]
    blocks.append(format_plain_zero_shot(question_body))
    return FEW_SHOT_SEPARATOR.join(blocks)


def build_instruct_user_message(question_body: str, benchmark: str) -> str:
    """Wrap a question body with explicit step-by-step CoT and delimiter instructions."""
    extra = ""
    if benchmark == "boardgameqa":
        extra = (
            " Be concise: cite the relevant Fact and Rule IDs by number"
            " (for example, Fact 1, Rule 2) without copying all facts and rules verbatim."
        )
    return (
        "Solve the following problem step by step."
        f"{extra} End your response with a final line starting with `Final Answer:`"
        " followed only by the answer.\n\n"
        f"Question:\n{question_body.strip()}"
    )


def format_chat_zero_shot(
    question_body: str,
    benchmark: str,
    tokenizer: ChatTokenizer,
) -> str:
    """Build the official OLMo-2 chat-template 0-shot CoT prompt for M1 (13B) and 7B."""
    user_msg = build_instruct_user_message(question_body, benchmark=benchmark)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )
