"""Deterministic Final Answer extraction, canonicalization, scoring, and citation parsing."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from llm_looping.data.prompts import STOP_SEQUENCES

_FINAL_ANSWER_RE = re.compile(r"final\s+answer\s*:\s*(.+)", re.IGNORECASE)
_MCQ_LETTER_RE = re.compile(r"^\s*(?:option\s+)?\(?\s*([A-G])\s*\)?(?:\b|[\s\.\:\-\)])", re.I)
_NUMERIC_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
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


def _clean_raw_span(span: str) -> str:
    """Strip markdown decoration, surrounding quotes, and trailing punctuation."""
    text = span.strip()
    # Keep only the first line after "Final Answer:"
    text = text.splitlines()[0].strip() if text else ""
    # Strip markdown bold/code wrappers
    text = text.replace("**", "").replace("`", "").strip()
    text = text.strip("\"'")
    return text.strip()


def canonicalize_numeric(raw: str) -> str:
    """Canonicalize a numeric string (e.g. '$1,250.00' -> '1250', '-0.50' -> '-0.5')."""
    cleaned = raw.replace("$", "").replace("%", "").strip()
    matches = _NUMERIC_RE.findall(cleaned)
    if not matches:
        return ""
    # For a Final Answer span like "$1,250 dollars", take the first numeric token
    token = matches[0].replace(",", "")
    try:
        dec = Decimal(token)
    except InvalidOperation:
        return ""
    if dec == dec.to_integral():
        return str(dec.to_integral())
    normalized = format(dec.normalize(), "f")
    return normalized


def canonicalize_answer(raw: str, answer_type: str) -> str:
    """Canonicalize an extracted answer span according to the benchmark's answer_type."""
    text = _clean_raw_span(raw)
    if not text:
        return ""

    if answer_type == "bgqa_tri":
        token = re.sub(r"[^a-z]", "", text.lower().split()[0])
        return token if token in {"proved", "disproved", "unknown"} else ""

    if answer_type == "tabfact_bin":
        token = re.sub(r"[^a-z]", "", text.lower().split()[0])
        return token if token in {"entailed", "refuted"} else ""

    if answer_type == "mcq_letter":
        match = _MCQ_LETTER_RE.match(text)
        return match.group(1).upper() if match else ""

    if answer_type == "bool_tf":
        token = re.sub(r"[^a-z]", "", text.lower().split()[0])
        if token == "true":
            return "True"
        if token == "false":
            return "False"
        return ""

    if answer_type == "bool_yn":
        token = re.sub(r"[^a-z]", "", text.lower().split()[0])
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


def extract_final_answer(raw_text: str, answer_type: str) -> str:
    """Extract and canonicalize the last `Final Answer: ...` value from model output."""
    clipped = truncate_at_stop(raw_text)
    matches = _FINAL_ANSWER_RE.findall(clipped)
    if not matches:
        return ""
    return canonicalize_answer(matches[-1], answer_type=answer_type)


def score_prediction(pred_extracted: str, y_true: str, answer_type: str) -> int:
    """Return 1 for exact canonical match, 0 otherwise."""
    if not pred_extracted:
        return 0
    canon_pred = canonicalize_answer(pred_extracted, answer_type=answer_type)
    canon_true = canonicalize_answer(y_true, answer_type=answer_type)
    if not canon_pred or not canon_true:
        return 0
    return int(canon_pred == canon_true)


def extract_boardgameqa_citations(text: str) -> tuple[set[int], set[int]]:
    """Extract referenced `(fact_ids, rule_ids)` from a BoardgameQA trace or gold proof."""
    fact_ids = {int(m) for m in _FACT_ID_RE.findall(text)}
    rule_ids = {int(m) for m in _RULE_ID_RE.findall(text)}
    return fact_ids, rule_ids
