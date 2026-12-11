"""Deterministic Final Answer extraction, canonicalization, scoring, and citation parsing."""

from __future__ import annotations

import re
from collections.abc import Collection
from decimal import Decimal, InvalidOperation

from llm_looping.data.prompts import STOP_SEQUENCES

_FINAL_ANSWER_LINE_RE = re.compile(
    r"final\s+answer(?:\*\*|\*|`)?[ \t]*:(?:\*\*|\*|`)?[ \t]*([^\n]*)",
    re.IGNORECASE,
)
_INNER_FINAL_ANSWER_PREFIX_RE = re.compile(
    r"^(?:the\s+)?final\s+answer\s+is\s*:?\s*",
    re.IGNORECASE,
)
_STATEMENT_IS_PREFIX_RE = re.compile(
    r"^the\s+(?:statement|claim)\s+is\s+",
    re.IGNORECASE,
)
# Case-insensitive "option" prefix only; option letter must be uppercase A-G and standalone
# or parenthesized/punctuated so prose like "A decrease..." / "a cat" is rejected.
_MCQ_LETTER_RE = re.compile(
    r"^\s*(?:"
    r"(?:[Oo][Pp][Tt][Ii][Oo][Nn]\s+)?\(([A-G])\)(?:\s|$|[.):\-])"
    r"|"
    r"[Oo][Pp][Tt][Ii][Oo][Nn]\s+([A-G])(?:\s*$|\s*[.):\-])"
    r"|"
    r"([A-G])(?:\s*$|\s*[.):\-])"
    r")"
)
_NUMERIC_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_BOXED_FULL_RE = re.compile(r"^\$?\s*\\boxed\{(.+)\}\s*\$?$")
_BOXED_INLINE_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_TEXT_INLINE_RE = re.compile(r"\\text\{([^{}]*)\}")
_INLINE_MATH_FULL_RE = re.compile(r"^\\\((.+)\\\)$")
_DISPLAY_MATH_FULL_RE = re.compile(r"^\\\[(.+)\\\]$")
_INLINE_MATH_LEADING_RE = re.compile(r"^\\\((.+?)\\\)(?=\s*$|\s*[.,;:\-])")
_TRAILING_LATEX_TEXT_CLOSE_RE = re.compile(r"\}\s*\\\]\s*$")
_FACT_ID_RE = re.compile(r"\bFact\s*(\d+)\b", re.IGNORECASE)
_RULE_ID_RE = re.compile(r"\bRule\s*(\d+)\b", re.IGNORECASE)
_DYCK_TOKEN_RE = re.compile(r"[\)\]\}\>]")


def truncate_at_stop(raw_text: str, stop_sequences: list[str] | None = None) -> str:
    """Truncate generation at the earliest stop sequence if present."""
    stops = STOP_SEQUENCES if stop_sequences is None else stop_sequences
    cutoff = len(raw_text)
    for stop in stops:
        idx = raw_text.find(stop)
        if idx != -1 and idx < cutoff:
            cutoff = idx
    return raw_text[:cutoff]


def _unwrap_boxed(text: str) -> str:
    """Unwrap LaTeX `\\boxed{}`, `$...$`, `\\(...\\)`, `\\[...\\]`, and `\\text{} \\]` tails."""
    s = text.strip()
    m_disp = _DISPLAY_MATH_FULL_RE.match(s)
    if m_disp:
        s = m_disp.group(1).strip()
    else:
        m_inline = _INLINE_MATH_FULL_RE.match(s)
        s = m_inline.group(1).strip() if m_inline else _INLINE_MATH_LEADING_RE.sub(r"\1", s).strip()
    if "{" not in s:
        s = _TRAILING_LATEX_TEXT_CLOSE_RE.sub("", s).strip()
    for _ in range(3):
        prev = s
        s = _TEXT_INLINE_RE.sub(r"\1", s).strip()
        m_full = _BOXED_FULL_RE.match(s)
        s = m_full.group(1).strip() if m_full else _BOXED_INLINE_RE.sub(r"\1", s).strip()
        if s == prev:
            break
    if len(s) >= 2 and s.startswith("$") and s.endswith("$"):
        s = s[1:-1].strip()
    return s


def _clean_raw_span(span: str, *, strip_statement_is: bool = False) -> str:
    """Strip markdown, post-delimiter RLVR echo, LaTeX wrappers, quotes, and keep first line."""
    text = span.strip()
    text = text.splitlines()[0].strip() if text else ""
    text = text.replace("**", "").replace("`", "").strip()
    text = text.strip("\"'").strip()
    text = _INNER_FINAL_ANSWER_PREFIX_RE.sub("", text).strip()
    if strip_statement_is:
        text = _STATEMENT_IS_PREFIX_RE.sub("", text).strip()
    text = _unwrap_boxed(text)
    text = text.strip("\"'").strip()
    return text


def parse_valid_choices(raw: str | None) -> tuple[str, ...] | None:
    """Parse a comma-separated valid-choices string (e.g. `'A,B,C,D'`) into a tuple."""
    if not raw:
        return None
    choices = tuple(c.strip().upper() for c in raw.split(",") if c.strip())
    return choices or None


def canonicalize_numeric(raw: str) -> str:
    """Canonicalize a numeric answer (unwraps `\\boxed{}`, respects `=`, normalizes `-0`)."""
    text = _unwrap_boxed(raw)
    if "=" in text:
        text = text.rsplit("=", maxsplit=1)[-1].strip()
    cleaned = text.replace("$", "").replace("%", "").strip()
    matches = _NUMERIC_RE.findall(cleaned)
    if not matches:
        return ""
    token = matches[0].replace(",", "")
    try:
        dec = Decimal(token)
    except InvalidOperation:
        return ""
    if dec == 0:
        return "0"
    if dec == dec.to_integral():
        return str(dec.to_integral())
    return format(dec.normalize(), "f")


def _extract_first_alpha_token(text: str) -> str:
    parts = text.lower().split()
    if not parts:
        return ""
    return re.sub(r"[^a-z]", "", parts[0])


def canonicalize_answer(
    raw: str,
    answer_type: str,
    *,
    valid_choices: Collection[str] | None = None,
) -> str:
    """Canonicalize an extracted answer span according to the benchmark's answer_type."""
    text = _clean_raw_span(
        raw,
        strip_statement_is=answer_type in {"tabfact_bin", "bgqa_tri"},
    )
    if not text:
        return ""

    if answer_type == "bgqa_tri":
        token = _extract_first_alpha_token(text)
        return token if token in {"proved", "disproved", "unknown"} else ""

    if answer_type == "tabfact_bin":
        token = _extract_first_alpha_token(text)
        return token if token in {"entailed", "refuted"} else ""

    if answer_type == "mcq_letter":
        match = _MCQ_LETTER_RE.match(text)
        if not match:
            return ""
        letter = match.group(1) or match.group(2) or match.group(3)
        if valid_choices is not None:
            allowed = {c.strip().upper() for c in valid_choices if c.strip()}
            if letter not in allowed:
                return ""
        return letter

    if answer_type == "bool_tf":
        token = _extract_first_alpha_token(text)
        if token == "true":
            return "True"
        if token == "false":
            return "False"
        return ""

    if answer_type == "bool_yn":
        token = _extract_first_alpha_token(text)
        if token == "yes":
            return "Yes"
        if token == "no":
            return "No"
        return ""

    if answer_type == "dyck":
        tokens = _DYCK_TOKEN_RE.findall(text)
        return " ".join(tokens)

    if answer_type == "numeric":
        return canonicalize_numeric(text)

    raise ValueError(f"Unsupported answer_type: {answer_type!r}")


def extract_final_answer(
    raw_text: str,
    answer_type: str,
    *,
    apply_stop_truncation: bool = True,
    valid_choices: Collection[str] | None = None,
) -> str:
    """Extract and canonicalize the last `Final Answer: ...` value from model output."""
    clipped = truncate_at_stop(raw_text) if apply_stop_truncation else raw_text
    matches = list(_FINAL_ANSWER_LINE_RE.finditer(clipped))
    if not matches:
        return ""
    last = matches[-1]
    span = last.group(1).strip()
    if not span:
        for line in clipped[last.end() :].splitlines():
            if line.strip():
                span = line.strip()
                break
    if not span:
        return ""
    return canonicalize_answer(span, answer_type=answer_type, valid_choices=valid_choices)


def score_prediction(
    pred_extracted: str,
    y_true: str,
    answer_type: str,
    *,
    valid_choices: Collection[str] | None = None,
) -> int:
    """Return 1 for exact canonical match, 0 otherwise."""
    if not pred_extracted:
        return 0
    canon_pred = canonicalize_answer(
        pred_extracted, answer_type=answer_type, valid_choices=valid_choices
    )
    canon_true = canonicalize_answer(y_true, answer_type=answer_type, valid_choices=valid_choices)
    if not canon_pred or not canon_true:
        return 0
    return int(canon_pred == canon_true)


def extract_boardgameqa_citations(text: str) -> tuple[set[int], set[int]]:
    """Extract referenced `(fact_ids, rule_ids)` from a BoardgameQA trace or gold proof."""
    fact_ids = {int(m) for m in _FACT_ID_RE.findall(text)}
    rule_ids = {int(m) for m in _RULE_ID_RE.findall(text)}
    return fact_ids, rule_ids
