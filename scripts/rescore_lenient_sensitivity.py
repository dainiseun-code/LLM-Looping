#!/usr/bin/env python3
"""Offline deterministic lenient re-scoring sensitivity analysis across all Stage 5/6 runs.

This script is strictly a secondary sensitivity diagnostic over saved `pred_raw` outputs in
`eval_predictions.parquet`. It never modifies primary pre-registered strict-parser outputs
(`stage6_analysis_summary.json` / `stage6_summary.md`) or `src/llm_looping/data/parsing.py`.

Every recovery rule is 100% deterministic, programmatic, and applied identically across all runs:
1. Valid strict-parser predictions (`pred_extracted != ""`) are NEVER altered (`rule="strict"`).
2. When `Final Answer:` is present on a strict failure:
   - MCQ (`arc_challenge`, `mmlu`, `bbh` logical deduction): exact normalized option-text match,
     then (if not an SFT abstention leak) unique fuzzy option-text match, then explicit body
     letter conclusion (`"the correct answer is (C)"`).
3. When `Final Answer:` is absent:
   - Truncate at the first stop sequence or hallucinated follow-up question boundary
     (`\nQuestion:`, `\nQ:`, `\nProblem:`).
   - Extract ONLY explicit answer-conclusion cues in the benchmark's exact canonical label space
     (`#### <num>` / `Answer: <num>` for GSM8K; uppercase choice letter or exact option text after
     an explicit answer cue for MCQ; explicit non-negated `True`/`False`, `Yes`/`No`,
     `entailed`/`refuted`, or `proved`/`disproved`/`unknown` after an explicit answer cue).
   - Separately count plain-English `TabFact` `true/false` (`entailed`/`refuted`) and
     `BoardgameQA` `yes/no` (`proved`/`disproved`) synonym endings as a transparent footnote
     without mixing them into exact-label extraction.
"""

from __future__ import annotations

import argparse
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from llm_looping.config import (
    M1_TEACHER_ID,
    MAX_NEW_TOKENS,
    NEAR_OOD_BENCHMARKS,
    STAGE4_PRIMARY_SEED,
    STAGE4_SECOND_SEED,
    STAGE6_BOOTSTRAP_RESAMPLES,
    STAGE6_BOOTSTRAP_SEED,
    STAGE6_CI_ALPHA,
    STAGE6_SESOI_PP,
)
from llm_looping.data.cot_gen import atomic_write_json
from llm_looping.data.parsing import (
    canonicalize_numeric,
    parse_valid_choices,
    score_prediction,
    truncate_at_stop,
)
from llm_looping.eval.runner import filter_locked_stage5_candidates

_BENCHMARK_ORDER: tuple[str, ...] = (
    "boardgameqa",
    "tabfact",
    "bbh",
    "arc_challenge",
    "gsm8k",
    "mmlu",
)

_FINAL_ANSWER_LINE_RE = re.compile(r"Final\s+Answer\s*:\s*([^\n]+)", re.IGNORECASE)
_FOLLOWUP_QUESTION_RE = re.compile(
    r"\n[ \t]*(?:Question|Q|Problem)(?:\s*\d+)?\s*[:.]",
    re.IGNORECASE,
)
_MCQ_CHOICE_LINE_RE = re.compile(r"^\s*\(?([A-G])[\)\.:]\s*(.+?)\s*$", re.MULTILINE)
_CHOICE_PREFIX_RE = re.compile(r"^[\(\[]?[a-g][\)\]\.:]?\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\.\-\s]+")

_SFT_ABSTENTION_LEAK_RE = re.compile(
    r"\b("
    r"unknown|not\s+possible|cannot\s+be\s+determined|cannot\s+determine|"
    r"not\s+enough\s+information|insufficient|proved|disproved|entailed|refuted|"
    r"none\s+of\s+the|not\s+directly\s+applicable|no\s+conclusion|not\s+supported|"
    r"not\s+certain|unanswerable|unsolvable|unproven|not\s+determined|not\s+applicable|"
    r"true|false|yes|no"
    r")\b",
    re.IGNORECASE,
)
_GENERAL_ABSTENTION_RE = re.compile(
    r"\b("
    r"cannot\s+be\s+determined|cannot\s+determine|not\s+enough\s+information|"
    r"not\s+possible|not\s+solvable|not\s+determined|unanswerable|unsolvable|"
    r"not\s+certain|insufficient\s+information|not\s+directly\s+answerable"
    r")\b",
    re.IGNORECASE,
)

# Case-sensitive on option letter A-G so lowercase article "a" is never misread as option A.
_BODY_LETTER_FALLBACK_RE = re.compile(
    r"(?:[Cc]orrect\s+[Aa]nswer|[Bb]est\s+[Aa]nswer|[Ff]inal\s+[Aa]nswer|[Aa]nswer)"
    r"\s+is\s+(?:[Oo]ption\s+|[Cc]hoice\s+)?\(?([A-G])\)?\b"
)
_PROSE_MCQ_LETTER_RE = re.compile(
    r"(?:"
    r"(?:[Tt]he\s+)?(?:[Cc]orrect\s+|[Bb]est\s+|[Ff]inal\s+)?[Aa]nswer\s*(?:is\s*:?|:)\s*"
    r"(?:[Oo]ption\s+|[Cc]hoice\s+)?"
    r"(?:\(([A-G])\)|([A-G])(?=\s*$|\s*[\.,;:\)\-]))"
    r"|"
    r"(?:[Oo]ption|[Cc]hoice)\s+\(?([A-G])\)?\s+is\s+(?:the\s+)?(?:correct|best)\b"
    r"|"
    r"^[ \t]*A\s*:\s*(?:\(([A-G])\)|([A-G])(?=\s*$|\s*[\.,;:\)\-]))"
    r")",
    re.MULTILINE,
)
_PROSE_ANSWER_CUE_RE = re.compile(
    r"(?:"
    r"(?:the\s+)?(?:correct\s+|best\s+|final\s+)?answer\s*(?:is\s*:?|:)"
    r"|"
    r"^[ \t]*a\s*:"
    r")\s*([^\n]+)",
    re.IGNORECASE | re.MULTILINE,
)
_GSM8K_HASH_RE = re.compile(r"####\s*([^\n]+)")
_STATEMENT_IS_RE = re.compile(
    r"(?:the\s+)?(?:statement|claim|expression|conclusion|goal)\s+(?:evaluates\s+to|is)\s+([^\n.;]+)",
    re.IGNORECASE,
)
_NEGATION_OR_HEDGE_RE = re.compile(
    r"^\s*(?:not|neither|no\s+clear|both)\b|\b(?:yes\s+or\s+no|true\s+or\s+false)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CandidateMeta:
    """Frozen item metadata needed for deterministic lenient re-scoring."""

    answer_type: str
    valid_choices: tuple[str, ...] | None
    choices: dict[str, str]


@dataclass(frozen=True)
class LenientOutcome:
    """Result of applying the deterministic lenient extractor to one prediction."""

    extracted: str
    rule: str
    synonym_extracted: str = ""
    synonym_rule: str = ""


def _normalize_option_text(text: str) -> str:
    cleaned = text.strip().lower()
    cleaned = _CHOICE_PREFIX_RE.sub("", cleaned)
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_mcq_choices(question_body: str, valid_choices: str = "") -> dict[str, str]:
    """Extract `{letter: choice_text}` pairs from a frozen candidate `question_body`."""
    allowed = {c.strip().upper() for c in valid_choices.split(",") if c.strip()}
    choices: dict[str, str] = {}
    for match in _MCQ_CHOICE_LINE_RE.finditer(question_body or ""):
        letter = match.group(1).upper()
        if allowed and letter not in allowed:
            continue
        choices[letter] = match.group(2).strip()
    return choices


def build_candidate_meta_lookup(candidates_df: pl.DataFrame) -> dict[str, CandidateMeta]:
    """Build `{item_id: CandidateMeta}` from frozen Stage 1 candidate items."""
    required = {"item_id", "answer_type", "question_body"}
    missing = required - set(candidates_df.columns)
    if missing:
        raise ValueError(f"candidates_df is missing required columns: {sorted(missing)}")
    has_valid = "valid_choices" in candidates_df.columns
    cols = ["item_id", "answer_type", "question_body"] + (["valid_choices"] if has_valid else [])
    lookup: dict[str, CandidateMeta] = {}
    for row in candidates_df.select(cols).unique(subset=["item_id"]).iter_rows(named=True):
        valid_str = str(row["valid_choices"] or "") if has_valid else ""
        lookup[str(row["item_id"])] = CandidateMeta(
            answer_type=str(row["answer_type"]),
            valid_choices=parse_valid_choices(valid_str),
            choices=parse_mcq_choices(str(row["question_body"] or ""), valid_choices=valid_str),
        )
    return lookup


def clip_hallucinated_followup(pred_raw: str) -> str:
    """Clip at standard stop strings and any hallucinated single-newline follow-up question."""
    clipped = truncate_at_stop(pred_raw or "")
    match = _FOLLOWUP_QUESTION_RE.search(clipped)
    if match is not None and match.start() > 0:
        clipped = clipped[: match.start()]
    return clipped


def _match_mcq_option_text(
    span: str,
    choices: Mapping[str, str],
    *,
    allow_fuzzy: bool,
) -> tuple[str, str]:
    """Match a span against MCQ option texts, returning `(letter, rule)` or `("", "")`."""
    norm = _normalize_option_text(span)
    if not choices or not norm:
        return "", ""

    exact_hits = [
        letter for letter, text in choices.items() if _normalize_option_text(text) == norm
    ]
    if len(exact_hits) == 1:
        return exact_hits[0], "option_text_exact"

    if not allow_fuzzy:
        return "", ""

    if len(norm) >= 2:
        fuzzy_hits = [
            letter
            for letter, text in choices.items()
            if (norm_opt := _normalize_option_text(text))
            and (norm in norm_opt or (len(norm_opt) >= 2 and norm_opt in norm))
        ]
    elif norm.isdigit():
        digit_re = re.compile(rf"\b{re.escape(norm)}\b")
        fuzzy_hits = [
            letter
            for letter, text in choices.items()
            if digit_re.search(_normalize_option_text(text))
        ]
    else:
        fuzzy_hits = []
    if len(fuzzy_hits) == 1:
        return fuzzy_hits[0], "option_text_fuzzy"
    return "", ""


def _extract_leading_label(span: str, allowed: Mapping[str, str]) -> str:
    """Return canonical label if `span` starts cleanly with an allowed token without negation."""
    cleaned = span.strip().strip("\"'*`()[]")
    if not cleaned or _NEGATION_OR_HEDGE_RE.search(cleaned):
        return ""
    first_word = re.sub(r"[^a-z]", "", cleaned.lower().split()[0])
    return allowed.get(first_word, "")


def extract_lenient_answer(
    pred_raw: str,
    *,
    strict_extracted: str,
    gen_tokens: int,
    meta: CandidateMeta,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> LenientOutcome:
    """Apply deterministic lenient extraction ONLY when strict extraction failed.

    Never alters rows where `strict_extracted` is already non-empty.
    """
    if strict_extracted.strip():
        return LenientOutcome(extracted=strict_extracted.strip(), rule="strict")

    raw = pred_raw or ""
    fa_matches = _FINAL_ANSWER_LINE_RE.findall(raw)
    if fa_matches:
        final_tail = fa_matches[-1].strip()
        if meta.answer_type == "mcq_letter" and meta.choices:
            letter, rule = _match_mcq_option_text(final_tail, meta.choices, allow_fuzzy=False)
            if letter:
                return LenientOutcome(extracted=letter, rule=rule)
            if _SFT_ABSTENTION_LEAK_RE.search(final_tail):
                return LenientOutcome(extracted="", rule="unrecoverable_sft_abstention")
            letter, rule = _match_mcq_option_text(final_tail, meta.choices, allow_fuzzy=True)
            if letter:
                return LenientOutcome(extracted=letter, rule=rule)
            body_hits = [
                hit.upper()
                for hit in _BODY_LETTER_FALLBACK_RE.findall(raw)
                if hit.upper() in meta.choices
            ]
            if body_hits:
                return LenientOutcome(extracted=body_hits[-1], rule="body_letter_fallback")
            return LenientOutcome(extracted="", rule="unrecoverable_other")

        if _SFT_ABSTENTION_LEAK_RE.search(final_tail) or _GENERAL_ABSTENTION_RE.search(final_tail):
            return LenientOutcome(extracted="", rule="unrecoverable_sft_abstention")
        return LenientOutcome(extracted="", rule="unrecoverable_other")

    # Tier B: `Final Answer:` delimiter is absent. Clip hallucinated follow-up questions first.
    clipped = clip_hallucinated_followup(raw)

    if meta.answer_type == "numeric":
        hash_matches = _GSM8K_HASH_RE.findall(clipped)
        for span in reversed(hash_matches):
            num = canonicalize_numeric(span)
            if num:
                return LenientOutcome(extracted=num, rule="prose_gsm8k_hash")
        cue_matches = _PROSE_ANSWER_CUE_RE.findall(clipped)
        for span in reversed(cue_matches):
            if _GENERAL_ABSTENTION_RE.search(span):
                continue
            num = canonicalize_numeric(span)
            if num:
                return LenientOutcome(extracted=num, rule="prose_answer_cue")

    elif meta.answer_type == "mcq_letter":
        allowed = (
            set(meta.valid_choices) if meta.valid_choices is not None else set(meta.choices.keys())
        )
        letter_hits: list[str] = []
        for match in _PROSE_MCQ_LETTER_RE.finditer(clipped):
            cand_letter = next((g for g in match.groups() if g), "")
            if cand_letter and (not allowed or cand_letter in allowed):
                letter_hits.append(cand_letter)
        # Reject option-list enumerations (e.g. "Answer: option A ... option B ... option C")
        # and oscillating truncated loops that name multiple distinct choices.
        distinct_letters = set(letter_hits)
        if (
            letter_hits
            and len(distinct_letters) <= 2
            and not (gen_tokens >= max_new_tokens and len(distinct_letters) > 1)
        ):
            return LenientOutcome(extracted=letter_hits[-1], rule="prose_mcq_letter")
        if meta.choices and len(distinct_letters) < 3:
            cue_matches = _PROSE_ANSWER_CUE_RE.findall(clipped)
            for span in reversed(cue_matches):
                # Keep only the first sentence/clause of the cue to avoid matching whole paragraphs.
                clause = re.split(r"[.!?\n]", span, maxsplit=1)[0].strip()
                letter, _ = _match_mcq_option_text(clause, meta.choices, allow_fuzzy=False)
                if letter:
                    return LenientOutcome(extracted=letter, rule="prose_mcq_option_text")

    elif meta.answer_type == "bool_tf":
        exact_tf = {"true": "True", "false": "False"}
        tf_hits = [
            lbl
            for span in _PROSE_ANSWER_CUE_RE.findall(clipped)
            if (lbl := _extract_leading_label(span, exact_tf))
        ]
        if tf_hits and not (gen_tokens >= max_new_tokens and len(set(tf_hits)) > 1):
            return LenientOutcome(extracted=tf_hits[-1], rule="prose_answer_cue")
        stmt_tf = [
            lbl
            for span in _STATEMENT_IS_RE.findall(clipped)
            if (lbl := _extract_leading_label(span, exact_tf))
        ]
        if stmt_tf and not (gen_tokens >= max_new_tokens and len(set(stmt_tf)) > 1):
            return LenientOutcome(extracted=stmt_tf[-1], rule="prose_statement_cue")

    elif meta.answer_type == "bool_yn":
        exact_yn = {"yes": "Yes", "no": "No"}
        yn_hits = [
            lbl
            for span in _PROSE_ANSWER_CUE_RE.findall(clipped)
            if (lbl := _extract_leading_label(span, exact_yn))
        ]
        if yn_hits and not (gen_tokens >= max_new_tokens and len(set(yn_hits)) > 1):
            return LenientOutcome(extracted=yn_hits[-1], rule="prose_answer_cue")

    elif meta.answer_type == "tabfact_bin":
        exact_tf_tab = {"entailed": "entailed", "refuted": "refuted"}
        syn_tf_tab = {"true": "entailed", "false": "refuted", "supported": "entailed"}
        tab_hits = [
            lbl
            for span in _PROSE_ANSWER_CUE_RE.findall(clipped)
            if (lbl := _extract_leading_label(span, exact_tf_tab))
        ]
        if tab_hits and not (gen_tokens >= max_new_tokens and len(set(tab_hits)) > 1):
            return LenientOutcome(extracted=tab_hits[-1], rule="prose_answer_cue")
        stmt_tab = [
            lbl
            for span in _STATEMENT_IS_RE.findall(clipped)
            if (lbl := _extract_leading_label(span, exact_tf_tab))
        ]
        if stmt_tab and not (gen_tokens >= max_new_tokens and len(set(stmt_tab)) > 1):
            return LenientOutcome(extracted=stmt_tab[-1], rule="prose_statement_cue")
        # Track plain-English true/false synonyms separately without altering exact-label lenient.
        syn_lbl = ""
        for span in reversed(_STATEMENT_IS_RE.findall(clipped)):
            syn_lbl = _extract_leading_label(span, syn_tf_tab)
            if syn_lbl:
                break
        if not syn_lbl:
            for span in reversed(_PROSE_ANSWER_CUE_RE.findall(clipped)):
                syn_lbl = _extract_leading_label(span, syn_tf_tab)
                if syn_lbl:
                    break
        if syn_lbl:
            base_rule = (
                "unrecoverable_trunc_1024"
                if gen_tokens >= max_new_tokens
                else "unrecoverable_other"
            )
            return LenientOutcome(
                extracted="",
                rule=base_rule,
                synonym_extracted=syn_lbl,
                synonym_rule="tabfact_true_false_synonym",
            )

    elif meta.answer_type == "bgqa_tri":
        exact_bgqa = {"proved": "proved", "disproved": "disproved", "unknown": "unknown"}
        syn_bgqa = {"yes": "proved", "no": "disproved"}
        bgqa_hits = [
            lbl
            for span in _PROSE_ANSWER_CUE_RE.findall(clipped)
            if (lbl := _extract_leading_label(span, exact_bgqa))
        ]
        if bgqa_hits and not (gen_tokens >= max_new_tokens and len(set(bgqa_hits)) > 1):
            return LenientOutcome(extracted=bgqa_hits[-1], rule="prose_answer_cue")
        stmt_bgqa = [
            lbl
            for span in _STATEMENT_IS_RE.findall(clipped)
            if (lbl := _extract_leading_label(span, exact_bgqa))
        ]
        if stmt_bgqa and not (gen_tokens >= max_new_tokens and len(set(stmt_bgqa)) > 1):
            return LenientOutcome(extracted=stmt_bgqa[-1], rule="prose_statement_cue")
        syn_lbl = ""
        for span in reversed(_PROSE_ANSWER_CUE_RE.findall(clipped)):
            syn_lbl = _extract_leading_label(span, syn_bgqa)
            if syn_lbl:
                break
        if syn_lbl:
            base_rule = (
                "unrecoverable_trunc_1024"
                if gen_tokens >= max_new_tokens
                else "unrecoverable_other"
            )
            return LenientOutcome(
                extracted="",
                rule=base_rule,
                synonym_extracted=syn_lbl,
                synonym_rule="bgqa_yes_no_synonym",
            )

    if gen_tokens >= max_new_tokens:
        return LenientOutcome(extracted="", rule="unrecoverable_trunc_1024")
    return LenientOutcome(extracted="", rule="unrecoverable_other")


def _stratified_paired_bootstrap(
    strata_diffs: Mapping[str, NDArray[np.float64]],
    strata_weights: Mapping[str, float],
    *,
    n_resamples: int = STAGE6_BOOTSTRAP_RESAMPLES,
    seed: int = STAGE6_BOOTSTRAP_SEED,
    alpha: float = STAGE6_CI_ALPHA,
) -> dict[str, Any]:
    """Stratified paired bootstrap over equal-weight benchmark strata."""
    rng = np.random.default_rng(seed)
    keys = sorted(strata_diffs.keys())
    total_w = sum(strata_weights[k] for k in keys)
    norm_w = {k: strata_weights[k] / total_w for k in keys}
    point = float(sum(norm_w[k] * float(np.mean(strata_diffs[k])) for k in keys))

    boot = np.zeros(n_resamples, dtype=np.float64)
    chunk_size = 2000
    for start in range(0, n_resamples, chunk_size):
        stop = min(start + chunk_size, n_resamples)
        b_len = stop - start
        acc = np.zeros(b_len, dtype=np.float64)
        for k in keys:
            arr = strata_diffs[k]
            idx = rng.integers(0, arr.size, size=(b_len, arr.size))
            acc += norm_w[k] * np.mean(arr[idx], axis=1)
        boot[start:stop] = acc

    ci_low = float(np.quantile(boot, alpha / 2.0))
    ci_high = float(np.quantile(boot, 1.0 - alpha / 2.0))
    p_one_sided = float(np.mean(boot <= 0.0))
    return {
        "point_pp": point * 100.0,
        "ci_low_pp": ci_low * 100.0,
        "ci_high_pp": ci_high * 100.0,
        "p_one_sided_le_zero": p_one_sided,
    }


def _classify_sesoi(ci_low_pp: float, ci_high_pp: float, sesoi_pp: float = STAGE6_SESOI_PP) -> str:
    if ci_low_pp > 0.0:
        return "positive"
    if ci_high_pp < 0.0:
        return "negative"
    if ci_high_pp < sesoi_pp:
        return "bounded_null"
    return "inconclusive"


def _compute_near_ood_contrasts(
    scored_df: pl.DataFrame,
    *,
    score_col: str,
    n_resamples: int = STAGE6_BOOTSTRAP_RESAMPLES,
    seed: int = STAGE6_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute Gate 1, Gate 2, Draft Penalty, and 0-shot 2x2 interaction on pooled Near-OOD."""
    near = scored_df.filter(pl.col("benchmark").is_in(list(NEAR_OOD_BENCHMARKS)))

    def _run_map(
        model_id: str, prompt_mode: str, loop_k: int
    ) -> dict[int, dict[str, pl.DataFrame]]:
        sub = near.filter(
            (pl.col("model_id") == model_id)
            & (pl.col("prompt_mode") == prompt_mode)
            & (pl.col("loop_k") == loop_k)
        )
        out: dict[int, dict[str, pl.DataFrame]] = {}
        for s_val in sorted(sub["seed"].unique().to_list()):
            s_int = int(s_val)
            out[s_int] = {
                b: sub.filter((pl.col("seed") == s_int) & (pl.col("benchmark") == b))
                .select(["item_id", score_col])
                .sort("item_id")
                for b in NEAR_OOD_BENCHMARKS
            }
        return out

    def _seed_averaged_vec(
        runs: Mapping[int, Mapping[str, pl.DataFrame]],
        seeds: Sequence[int],
    ) -> dict[str, NDArray[np.float64]]:
        vecs: dict[str, NDArray[np.float64]] = {}
        for b in NEAR_OOD_BENCHMARKS:
            stacked = np.stack(
                [runs[s][b][score_col].to_numpy().astype(np.float64) for s in seeds], axis=0
            )
            vecs[b] = np.mean(stacked, axis=0)
        return vecs

    weights = {b: 0.5 for b in NEAR_OOD_BENCHMARKS}
    m2_0 = _run_map("m2", "0shot", 1)
    m3_0 = _run_map("m3", "0shot", 1)
    m4_3_1 = _run_map("m4", "3shot", 1)
    m4_3_3 = _run_map("m4", "3shot", 3)
    m4_0_3 = _run_map("m4", "0shot", 3)
    m5_0_1 = _run_map("m5", "0shot", 1)
    m5_0_3 = _run_map("m5", "0shot", 3)

    common_m3_m5 = sorted(set(m3_0) & set(m5_0_1) & set(m5_0_3))
    m4_3_seeds = sorted(set(m4_3_1) & set(m4_3_3))
    out: dict[str, Any] = {}

    if common_m3_m5:
        v_m3 = _seed_averaged_vec(m3_0, common_m3_m5)
        v_m5_1 = _seed_averaged_vec(m5_0_1, common_m3_m5)
        v_m5_3 = _seed_averaged_vec(m5_0_3, common_m3_m5)

        g1 = _stratified_paired_bootstrap(
            {b: v_m5_3[b] - v_m3[b] for b in NEAR_OOD_BENCHMARKS},
            weights,
            n_resamples=n_resamples,
            seed=seed,
        )
        g1["sesoi_outcome"] = _classify_sesoi(g1["ci_low_pp"], g1["ci_high_pp"])
        out["gate1_m5_k3_minus_m3"] = g1

        draft = _stratified_paired_bootstrap(
            {b: v_m5_1[b] - v_m3[b] for b in NEAR_OOD_BENCHMARKS},
            weights,
            n_resamples=n_resamples,
            seed=seed + 1,
        )
        out["draft_m5_k1_minus_m3"] = draft

        m5_scale = _stratified_paired_bootstrap(
            {b: v_m5_3[b] - v_m5_1[b] for b in NEAR_OOD_BENCHMARKS},
            weights,
            n_resamples=n_resamples,
            seed=seed + 2,
        )
        out["m5_k3_minus_m5_k1"] = m5_scale

        if m4_3_seeds:
            v_m4_1 = _seed_averaged_vec(m4_3_1, m4_3_seeds)
            v_m4_3 = _seed_averaged_vec(m4_3_3, m4_3_seeds)
            m4_scale = _stratified_paired_bootstrap(
                {b: v_m4_3[b] - v_m4_1[b] for b in NEAR_OOD_BENCHMARKS},
                weights,
                n_resamples=n_resamples,
                seed=seed + 3,
            )
            out["m4_k3_minus_m4_k1_3shot"] = m4_scale

            g2 = _stratified_paired_bootstrap(
                {b: (v_m5_3[b] - v_m5_1[b]) - (v_m4_3[b] - v_m4_1[b]) for b in NEAR_OOD_BENCHMARKS},
                weights,
                n_resamples=n_resamples,
                seed=seed + 4,
            )
            g2["sesoi_outcome"] = _classify_sesoi(g2["ci_low_pp"], g2["ci_high_pp"])
            out["gate2_loop_scaling_contrast"] = g2

        m2_0_seeds = sorted(m2_0)
        m4_0_seeds = sorted(m4_0_3)
        if m2_0_seeds and m4_0_seeds:
            v_m2_0 = _seed_averaged_vec(m2_0, m2_0_seeds)
            v_m4_0_3 = _seed_averaged_vec(m4_0_3, m4_0_seeds)
            inter = _stratified_paired_bootstrap(
                {b: (v_m5_3[b] - v_m4_0_3[b]) - (v_m3[b] - v_m2_0[b]) for b in NEAR_OOD_BENCHMARKS},
                weights,
                n_resamples=n_resamples,
                seed=seed + 5,
            )
            inter["m4_0shot_seeds"] = m4_0_seeds
            out["secondary_0shot_2x2_interaction"] = inter

    return out


def _series_mean_pct(series: pl.Series) -> float:
    val = series.mean()
    return float(val) * 100.0 if isinstance(val, int | float) else 0.0


def rescore_predictions_lenient(
    eval_df: pl.DataFrame,
    candidates_df: pl.DataFrame,
    *,
    locked_only: bool = True,
    max_new_tokens: int = MAX_NEW_TOKENS,
    n_resamples: int = STAGE6_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = STAGE6_BOOTSTRAP_SEED,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run deterministic lenient re-scoring across all runs and compute summary metrics."""
    df = filter_locked_stage5_candidates(eval_df) if locked_only else eval_df
    meta_lookup = build_candidate_meta_lookup(candidates_df)

    lenient_extracted_col: list[str] = []
    lenient_correct_col: list[int] = []
    lenient_rule_col: list[str] = []
    syn_extracted_col: list[str] = []
    syn_correct_col: list[int] = []
    syn_rule_col: list[str] = []

    cols = ["item_id", "y_true", "pred_raw", "pred_extracted", "is_correct", "gen_tokens"]
    for row in df.select(cols).iter_rows(named=True):
        item_id = str(row["item_id"])
        meta = meta_lookup[item_id]
        strict_ext = "" if row["pred_extracted"] is None else str(row["pred_extracted"]).strip()
        strict_ok = int(bool(row["is_correct"]))

        outcome = extract_lenient_answer(
            str(row["pred_raw"] or ""),
            strict_extracted=strict_ext,
            gen_tokens=int(row["gen_tokens"] or 0),
            meta=meta,
            max_new_tokens=max_new_tokens,
        )
        if outcome.rule == "strict":
            len_ok = strict_ok
        elif outcome.extracted:
            len_ok = score_prediction(
                outcome.extracted,
                str(row["y_true"]),
                answer_type=meta.answer_type,
                valid_choices=meta.valid_choices,
            )
        else:
            len_ok = 0

        if outcome.synonym_extracted:
            syn_ok = score_prediction(
                outcome.synonym_extracted,
                str(row["y_true"]),
                answer_type=meta.answer_type,
                valid_choices=meta.valid_choices,
            )
        else:
            syn_ok = len_ok

        lenient_extracted_col.append(outcome.extracted)
        lenient_correct_col.append(len_ok)
        lenient_rule_col.append(outcome.rule)
        syn_extracted_col.append(outcome.synonym_extracted or outcome.extracted)
        syn_correct_col.append(syn_ok)
        syn_rule_col.append(outcome.synonym_rule or outcome.rule)

    scored = df.with_columns(
        pl.col("is_correct").cast(pl.Int64).alias("strict_is_correct"),
        (
            pl.col("pred_extracted").is_null()
            | (pl.col("pred_extracted").cast(pl.Utf8).str.strip_chars() == "")
            | (pl.col("pred_extracted").cast(pl.Utf8) == "PARSE_FAIL")
        )
        .cast(pl.Int64)
        .alias("strict_parse_fail"),
        pl.Series("lenient_extracted", lenient_extracted_col, dtype=pl.Utf8),
        pl.Series("lenient_is_correct", lenient_correct_col, dtype=pl.Int64),
        pl.Series("lenient_rule", lenient_rule_col, dtype=pl.Utf8),
        (pl.Series("lenient_extracted", lenient_extracted_col, dtype=pl.Utf8) == "")
        .cast(pl.Int64)
        .alias("lenient_parse_fail"),
        pl.Series("synonym_is_correct", syn_correct_col, dtype=pl.Int64),
        pl.Series("synonym_rule", syn_rule_col, dtype=pl.Utf8),
        pl.when(pl.col("model_id") == M1_TEACHER_ID)
        .then(pl.lit("canon"))
        .otherwise(pl.col("prompt_mode"))
        .alias("display_mode"),
    )

    runs_table: list[dict[str, Any]] = []
    run_keys = (
        scored.select(["model_id", "seed", "display_mode", "loop_k"])
        .unique()
        .sort(["model_id", "seed", "display_mode", "loop_k"])
    )
    for rk in run_keys.iter_rows(named=True):
        sub = scored.filter(
            (pl.col("model_id") == rk["model_id"])
            & (pl.col("seed") == rk["seed"])
            & (pl.col("display_mode") == rk["display_mode"])
            & (pl.col("loop_k") == rk["loop_k"])
        )
        strict_b: dict[str, float] = {}
        lenient_b: dict[str, float] = {}
        syn_b: dict[str, float] = {}
        strict_fail_b: dict[str, float] = {}
        lenient_fail_b: dict[str, float] = {}
        for b in _BENCHMARK_ORDER:
            b_sub = sub.filter(pl.col("benchmark") == b)
            if len(b_sub) == 0:
                continue
            strict_b[b] = _series_mean_pct(b_sub["strict_is_correct"])
            lenient_b[b] = _series_mean_pct(b_sub["lenient_is_correct"])
            syn_b[b] = _series_mean_pct(b_sub["synonym_is_correct"])
            strict_fail_b[b] = _series_mean_pct(b_sub["strict_parse_fail"])
            lenient_fail_b[b] = _series_mean_pct(b_sub["lenient_parse_fail"])

        def _pair_avg(d: Mapping[str, float], b1: str, b2: str) -> float | None:
            if b1 in d and b2 in d:
                return 0.5 * (d[b1] + d[b2])
            return None

        rule_counts = {
            str(r["lenient_rule"]): int(r["len"])
            for r in sub.group_by("lenient_rule").len().sort("lenient_rule").iter_rows(named=True)
        }
        syn_recovered_correct = int(
            sub.filter(
                (pl.col("synonym_is_correct") == 1) & (pl.col("lenient_is_correct") == 0)
            ).height
        )
        runs_table.append(
            {
                "model_id": str(rk["model_id"]),
                "seed": int(rk["seed"]),
                "prompt_mode": str(rk["display_mode"]),
                "loop_k": int(rk["loop_k"]),
                "n_items": int(len(sub)),
                "strict_acc_pct": strict_b,
                "lenient_acc_pct": lenient_b,
                "synonym_acc_pct": syn_b,
                "strict_fail_pct": strict_fail_b,
                "lenient_fail_pct": lenient_fail_b,
                "strict_in_domain_pct": _pair_avg(strict_b, "boardgameqa", "tabfact"),
                "lenient_in_domain_pct": _pair_avg(lenient_b, "boardgameqa", "tabfact"),
                "strict_near_ood_pct": _pair_avg(strict_b, "bbh", "arc_challenge"),
                "lenient_near_ood_pct": _pair_avg(lenient_b, "bbh", "arc_challenge"),
                "strict_all_pct": _series_mean_pct(sub["strict_is_correct"]),
                "lenient_all_pct": _series_mean_pct(sub["lenient_is_correct"]),
                "synonym_all_pct": _series_mean_pct(sub["synonym_is_correct"]),
                "strict_fail_all_pct": _series_mean_pct(sub["strict_parse_fail"]),
                "lenient_fail_all_pct": _series_mean_pct(sub["lenient_parse_fail"]),
                "recovered_total": int(
                    sub.filter(
                        (pl.col("strict_parse_fail") == 1) & (pl.col("lenient_parse_fail") == 0)
                    ).height
                ),
                "recovered_correct": int(
                    sub.filter(
                        (pl.col("strict_is_correct") == 0) & (pl.col("lenient_is_correct") == 1)
                    ).height
                ),
                "synonym_extra_correct": syn_recovered_correct,
                "rule_counts": rule_counts,
            }
        )

    # 2-seed averages for M3, M4, and M5 (where both primary and second seeds exist)
    two_seed_means: list[dict[str, Any]] = []
    for model_id, prompt_mode, loop_k in [
        ("m3", "0shot", 1),
        ("m4", "3shot", 1),
        ("m4", "3shot", 3),
        ("m4", "0shot", 3),
        ("m5", "0shot", 1),
        ("m5", "0shot", 3),
    ]:
        sub = scored.filter(
            (pl.col("model_id") == model_id)
            & (pl.col("prompt_mode") == prompt_mode)
            & (pl.col("loop_k") == loop_k)
            & (pl.col("seed").is_in([STAGE4_PRIMARY_SEED, STAGE4_SECOND_SEED]))
        )
        if sub["seed"].n_unique() < 2:
            continue
        strict_b = {
            b: _series_mean_pct(sub.filter(pl.col("benchmark") == b)["strict_is_correct"])
            for b in _BENCHMARK_ORDER
        }
        lenient_b = {
            b: _series_mean_pct(sub.filter(pl.col("benchmark") == b)["lenient_is_correct"])
            for b in _BENCHMARK_ORDER
        }
        two_seed_means.append(
            {
                "label": f"{model_id}(k={loop_k}, {prompt_mode})",
                "model_id": model_id,
                "prompt_mode": prompt_mode,
                "loop_k": loop_k,
                "strict_acc_pct": strict_b,
                "lenient_acc_pct": lenient_b,
                "strict_in_domain_pct": 0.5 * (strict_b["boardgameqa"] + strict_b["tabfact"]),
                "lenient_in_domain_pct": 0.5 * (lenient_b["boardgameqa"] + lenient_b["tabfact"]),
                "strict_near_ood_pct": 0.5 * (strict_b["bbh"] + strict_b["arc_challenge"]),
                "lenient_near_ood_pct": 0.5 * (lenient_b["bbh"] + lenient_b["arc_challenge"]),
                "strict_all_pct": _series_mean_pct(sub["strict_is_correct"]),
                "lenient_all_pct": _series_mean_pct(sub["lenient_is_correct"]),
            }
        )

    strict_contrasts = _compute_near_ood_contrasts(
        scored,
        score_col="strict_is_correct",
        n_resamples=n_resamples,
        seed=bootstrap_seed,
    )
    lenient_contrasts = _compute_near_ood_contrasts(
        scored,
        score_col="lenient_is_correct",
        n_resamples=n_resamples,
        seed=bootstrap_seed,
    )

    overall_rules = {
        str(r["lenient_rule"]): int(r["len"])
        for r in scored.group_by("lenient_rule").len().sort("lenient_rule").iter_rows(named=True)
    }

    summary: dict[str, Any] = {
        "purpose": (
            "Secondary offline deterministic lenient-parser sensitivity analysis over locked "
            "pred_raw outputs. Primary pre-registered strict-parser results remain canonical."
        ),
        "total_rows": int(len(scored)),
        "overall_rule_counts": overall_rules,
        "runs": runs_table,
        "two_seed_means": two_seed_means,
        "near_ood_contrasts": {
            "strict": strict_contrasts,
            "lenient": lenient_contrasts,
        },
    }
    return scored, summary


def _fmt_pct(val: float | None) -> str:
    if val is None or math.isnan(val):
        return "—"
    return f"{val:.2f}%"


def _fmt_delta(strict_val: float | None, lenient_val: float | None) -> str:
    if strict_val is None or lenient_val is None:
        return "—"
    diff = lenient_val - strict_val
    return f"{diff:+.2f}"


def _short_model_name(model_id: str) -> str:
    if "32B" in model_id:
        return "`32B` (`M1`)"
    if "13B" in model_id:
        return "`13B`"
    if "7B" in model_id:
        return "`7B`"
    return f"`{model_id.upper()}`"


def format_lenient_report_markdown(summary: Mapping[str, Any]) -> str:
    """Format the standalone lenient-rescoring sensitivity report in Markdown."""
    n_runs = len(summary["runs"])
    total_rows = int(summary["total_rows"])
    lines: list[str] = [
        f"# Secondary Sensitivity Report: Offline Lenient Re-Scoring (All {n_runs} Runs)",
        "",
        f"> **Scope:** Secondary diagnostic over locked `{total_rows:,}`-row "
        "`eval_predictions.parquet`.",
        "> Pre-registered strict-parser results in `stage6_summary.md` stay the primary endpoint.",
        "",
        f"## Method (Applied Identically to All {n_runs} Runs)",
        "- **Never alters strict parsed answers:** Rows with non-empty `pred_extracted` keep their "
        "exact strict score (`rule = strict`).",
        "- **When `Final Answer:` is present (strict parse failed):** Recovers unique exact or "
        "fuzzy MCQ option-text matches (`Final Answer: trees` -> `C`) and explicit body-letter "
        "conclusions (`the correct answer is (C)`), blocking SFT abstention leaks (`unknown`, "
        "`not possible`, etc.).",
        "- **When `Final Answer:` is absent (`M2`/`M4` `0shot` and `no_final_delim`):** Clips "
        "hallucinated follow-up questions (`\\nQuestion:`, `\\nQ:`, `\\nProblem:`) and extracts "
        "only explicit answer cues (`#### <num>`, `Answer: ...`, `The answer is ...`, "
        "`The statement is entailed/refuted`) in each benchmark's exact canonical label space.",
        "- **Label synonyms (`TabFact` `true`/`false`, `BoardgameQA` `yes`/`no`):** Tracked "
        "separately in the footnote column so exact-label extraction stays uncontaminated.",
        "",
        "## Table 1: Side-by-Side Raw Accuracy — Strict vs. Lenient (`%`)",
        "",
        "| Model | Seed | Mode | `k` | `BGQA` (S→L) | `TabFact` (S→L) | `BBH` (S→L) | "
        "`ARC-C` (S→L) | `GSM8K` (S→L) | `MMLU` (S→L) | `Near-OOD` (S→L) | `All 5,811` (S→L, Δ) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | "
        ":---: | :---: | :---: | :---: | :---: |",
    ]

    for r in summary["runs"]:
        sa = r["strict_acc_pct"]
        la = r["lenient_acc_pct"]

        def _pair(b: str, s_map: Mapping[str, float] = sa, l_map: Mapping[str, float] = la) -> str:
            if b not in s_map or b not in l_map:
                return "—"
            return f"{s_map[b]:.2f}→{l_map[b]:.2f}"

        s_nood = r["strict_near_ood_pct"]
        l_nood = r["lenient_near_ood_pct"]
        nood = "—" if s_nood is None or l_nood is None else f"{s_nood:.2f}→{l_nood:.2f}"
        all_cell = (
            f"{r['strict_all_pct']:.2f}→{r['lenient_all_pct']:.2f} "
            f"({_fmt_delta(r['strict_all_pct'], r['lenient_all_pct'])})"
        )
        lines.append(
            f"| {_short_model_name(r['model_id'])} | {r['seed']} | `{r['prompt_mode']}` | "
            f"{r['loop_k']} | {_pair('boardgameqa')} | {_pair('tabfact')} | {_pair('bbh')} | "
            f"{_pair('arc_challenge')} | {_pair('gsm8k')} | {_pair('mmlu')} | {nood} | {all_cell} |"
        )

    lines.extend(
        [
            "",
            "## Table 2: Parse-Failure Rate Reduction & Recovery Counts",
            "",
            "| Model | Seed | Mode | `k` | Strict Fail | Lenient Fail | Recovered Total | "
            "Recovered Correct | `TabFact`/`BGQA` Synonym +Correct |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in summary["runs"]:
        lines.append(
            f"| {_short_model_name(r['model_id'])} | {r['seed']} | `{r['prompt_mode']}` | "
            f"{r['loop_k']} | {_fmt_pct(r['strict_fail_all_pct'])} | "
            f"{_fmt_pct(r['lenient_fail_all_pct'])} | {r['recovered_total']} | "
            f"+{r['recovered_correct']} | +{r['synonym_extra_correct']} |"
        )

    if summary.get("two_seed_means"):
        lines.extend(
            [
                "",
                "## Table 3: Two-Seed Averages (`M3`, `M4`, and `M5`, Strict → Lenient)",
                "",
                "| Setting | `In-Domain` | `Near-OOD` | `GSM8K` | `MMLU` | `All 5,811` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in summary["two_seed_means"]:
            sa = m["strict_acc_pct"]
            la = m["lenient_acc_pct"]
            id_cell = f"{m['strict_in_domain_pct']:.2f}%→{m['lenient_in_domain_pct']:.2f}%"
            nood_cell = f"{m['strict_near_ood_pct']:.2f}%→{m['lenient_near_ood_pct']:.2f}%"
            lines.append(
                f"| `{m['label']}` | {id_cell} | {nood_cell} | "
                f"{sa['gsm8k']:.2f}%→{la['gsm8k']:.2f}% | "
                f"{sa['mmlu']:.2f}%→{la['mmlu']:.2f}% | "
                f"{m['strict_all_pct']:.2f}%→{m['lenient_all_pct']:.2f}% |"
            )

    strict_c = summary["near_ood_contrasts"].get("strict", {})
    lenient_c = summary["near_ood_contrasts"].get("lenient", {})
    if strict_c and lenient_c:
        lines.extend(
            [
                "",
                "## Table 4: Pooled Near-OOD Contrasts — Strict vs. Lenient (`10k` Bootstrap)",
                "",
                "| Contrast | Strict Point (95% CI) | Lenient Point (95% CI) |",
                "| :--- | :---: | :---: |",
            ]
        )
        contrast_labels = [
            ("gate1_m5_k3_minus_m3", "Gate 1 (`M5(3) - M3`, 0-shot)"),
            ("gate2_loop_scaling_contrast", "Gate 2 (`[M5(3)-M5(1)] - [M4(3)-M4(1)]`)"),
            ("m5_k3_minus_m5_k1", "`M5(3) - M5(1)` (0-shot)"),
            ("m4_k3_minus_m4_k1_3shot", "`M4(3) - M4(1)` (3-shot)"),
            ("draft_m5_k1_minus_m3", "Draft (`M5(1) - M3`, 0-shot)"),
            ("secondary_0shot_2x2_interaction", "Secondary 0-shot 2x2 `(M5(3)-M4(3))-(M3-M2)`"),
        ]
        for key, title in contrast_labels:
            if key in strict_c and key in lenient_c:
                sc = strict_c[key]
                lc = lenient_c[key]
                s_ci = (
                    f"`{sc['point_pp']:+.2f}` pp "
                    f"(`[{sc['ci_low_pp']:+.2f}, {sc['ci_high_pp']:+.2f}]`)"
                )
                l_ci = (
                    f"`{lc['point_pp']:+.2f}` pp "
                    f"(`[{lc['ci_low_pp']:+.2f}, {lc['ci_high_pp']:+.2f}]`)"
                )
                lines.append(f"| {title} | {s_ci} | {l_ci} |")

    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run secondary offline deterministic lenient re-scoring across all runs."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("artifacts/stage6/eval_predictions.parquet"),
        help="Path to locked eval_predictions.parquet.",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("artifacts/stage1_candidates/stage1_candidate_items.parquet"),
        help="Path to frozen stage1_candidate_items.parquet.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/stage6/lenient_sensitivity"),
        help="Directory for lenient sensitivity JSON, Markdown, and scored Parquet.",
    )
    parser.add_argument(
        "--n-resamples",
        type=int,
        default=STAGE6_BOOTSTRAP_RESAMPLES,
        help="Number of paired bootstrap resamples for Near-OOD contrasts.",
    )
    args = parser.parse_args(argv)

    eval_df = pl.read_parquet(args.predictions)
    candidates_df = pl.read_parquet(args.candidates)
    scored_df, summary = rescore_predictions_lenient(
        eval_df,
        candidates_df,
        n_resamples=args.n_resamples,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(summary, args.output_dir / "lenient_sensitivity_summary.json")
    (args.output_dir / "lenient_sensitivity_report.md").write_text(
        format_lenient_report_markdown(summary),
        encoding="utf-8",
    )
    scored_df.write_parquet(args.output_dir / "lenient_predictions.parquet")
    print(f"Wrote lenient sensitivity artifacts to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
