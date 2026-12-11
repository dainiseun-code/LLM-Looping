"""CPU unit tests for M4 FineWeb-Edu (P_j + C_j) length matching, -100 masking & 13-gram check."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

from llm_looping.config import STAGE2_COT_SCHEMA, STAGE2_NEUTRAL_SCHEMA
from llm_looping.data.neutral_match import (
    build_neutral_labels,
    build_neutral_matched_corpus,
    check_ngram_decontamination,
    verify_neutral_token_parity,
)


class _ReversibleWordTokenizer:
    """Deterministic reversible word-level tokenizer for fast CPU exact-length tests."""

    def __init__(self) -> None:
        self._word_to_id: dict[str, int] = {}
        self._id_to_word: dict[int, str] = {}

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for word in text.split():
            tok_id = self._word_to_id.get(word)
            if tok_id is None:
                tok_id = len(self._word_to_id) + 1
                self._word_to_id[word] = tok_id
                self._id_to_word[tok_id] = word
            ids.append(tok_id)
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return " ".join(self._id_to_word[int(i)] for i in token_ids)


def _write_cot_fixture(path: Path, lengths: list[tuple[str, int, int]]) -> Path:
    rows: list[dict[str, object]] = []
    for item_id, p_toks, c_toks in lengths:
        rows.append(
            {
                "item_id": item_id,
                "split": "train",
                "benchmark": "boardgameqa",
                "subtask": "BoardgameQA-Main-depth1",
                "answer_type": "bgqa_tri",
                "question_body": f"Body {item_id}",
                "prompt_text": f"Question:\nBody {item_id}\n\nReasoning:\n",
                "completion_text": "Rule 1.\nFinal Answer: proved",
                "y_true": "proved",
                "pred_extracted": "proved",
                "is_correct": 1,
                "proof_passed": 1,
                "attempt_index": 0,
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "total_tokens": p_toks + c_toks,
                "rule_depth": 1,
                "bgqa_subset": "BoardgameQA-Main-depth1",
                "table_id": None,
                "table_rows": None,
                "table_num_overlap": None,
            }
        )
    pl.DataFrame(rows, schema=STAGE2_COT_SCHEMA).write_parquet(path)
    return path


def test_build_neutral_labels_masks_first_p_j_tokens_exact() -> None:
    ids = [10, 11, 12, 13, 14, 15, 16]
    labels = build_neutral_labels(ids, prompt_tokens=4)
    assert labels == [-100, -100, -100, -100, 14, 15, 16]
    assert sum(1 for x in labels if x != -100) == 3

    with pytest.raises(ValueError, match="Invalid prompt_tokens"):
        build_neutral_labels(ids, prompt_tokens=7)


def test_build_neutral_matched_corpus_exact_length_parity_and_decontamination(
    tmp_path: Path,
) -> None:
    cot_path = _write_cot_fixture(
        tmp_path / "stage2_cot_train.parquet",
        [("cot_0", 12, 8), ("cot_1", 15, 10), ("cot_2", 7, 13)],
    )
    heldout_sentence = (
        "the rare volcanic archipelago in the southern ocean exhibits unique basalt formations "
        "studied carefully by geologists"
    )
    test_path = tmp_path / "stage1_candidates.parquet"
    pl.DataFrame({"question_body": [heldout_sentence]}).write_parquet(test_path)

    # Stream contains: 1 too-short doc, 1 contaminated doc sharing >13 words with test set,
    # 1 duplicate doc_id, and 3 clean docs long enough for (20, 25, 20) tokens.
    clean_doc_0 = " ".join(f"oceanic{i}" for i in range(40))
    clean_doc_1 = " ".join(f"botanical{i}" for i in range(50))
    clean_doc_2 = " ".join(f"astronomical{i}" for i in range(35))
    contaminated_doc = f"intro words {heldout_sentence} trailing filler words here now"

    stream = [
        ("doc_short", "only five words in doc"),
        ("doc_contaminated", contaminated_doc),
        ("doc_clean_0", clean_doc_0),
        ("doc_clean_0", clean_doc_0),  # duplicate doc_id must be skipped
        ("doc_clean_1", clean_doc_1),
        ("doc_clean_2", clean_doc_2),
    ]

    tok = _ReversibleWordTokenizer()
    out_path = tmp_path / "stage2_neutral_train.parquet"
    summary = build_neutral_matched_corpus(
        cot_parquet=cot_path,
        output_parquet=out_path,
        test_candidates_parquet=test_path,
        seed=42,
        decontam_ngram_n=13,
        tokenizer=tok,
        doc_stream=stream,
    )

    assert summary["matched_examples"] == 3
    assert summary["supervised_token_budget_N"] == 8 + 10 + 13
    assert summary["skipped_too_short"] == 1
    assert summary["rejected_decontam"] == 1
    assert summary["unique_source_docs"] == 3
    assert summary["decontamination_passed"] is True

    cot_df = pl.read_parquet(cot_path)
    neu_df = pl.read_parquet(out_path)
    assert neu_df.schema == STAGE2_NEUTRAL_SCHEMA
    assert neu_df["source_doc_id"].to_list() == ["doc_clean_0", "doc_clean_1", "doc_clean_2"]

    parity = verify_neutral_token_parity(cot_df, neu_df)
    assert parity["passed"] is True
    assert parity["cot_supervised_tokens"] == parity["neutral_supervised_tokens"] == 31

    # Verify per-row exact length & -100 mask parity
    for cot_row, neu_row in zip(
        cot_df.iter_rows(named=True), neu_df.iter_rows(named=True), strict=True
    ):
        ids = neu_row["input_ids"]
        p_j = int(cot_row["prompt_tokens"])
        c_j = int(cot_row["completion_tokens"])
        assert len(ids) == p_j + c_j
        labels = build_neutral_labels(ids, p_j)
        assert labels[:p_j] == [-100] * p_j
        assert sum(1 for tok_id in labels if tok_id != -100) == c_j

    # Independent 13-gram decontamination check passes cleanly
    decontam = check_ngram_decontamination(neu_df["text"].to_list(), [heldout_sentence], n=13)
    assert decontam.passed is True
    assert decontam.contaminated_count == 0


def test_ngram_decontamination_detects_exact_13gram_and_ignores_12gram() -> None:
    test_text = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    hit_13 = "prefix one two three four five six seven eight nine ten eleven twelve thirteen suffix"
    near_12 = "prefix one two three four five six seven eight nine ten eleven twelve ZZZ suffix"

    rep_hit = check_ngram_decontamination([hit_13, near_12], [test_text], n=13)
    assert rep_hit.passed is False
    assert rep_hit.contaminated_count == 1
    assert rep_hit.contaminated_indices == [0]

    rep_clean = check_ngram_decontamination([near_12], [test_text], n=13)
    assert rep_clean.passed is True
    assert rep_clean.contaminated_count == 0


def test_verify_neutral_token_parity_raises_on_token_mismatch(tmp_path: Path) -> None:
    cot_path = _write_cot_fixture(tmp_path / "cot.parquet", [("cot_0", 5, 4)])
    cot_df = pl.read_parquet(cot_path)
    bad_neu = pl.DataFrame(
        [
            {
                "item_id": "neutral_train_00000",
                "matched_cot_item_id": "cot_0",
                "source_doc_id": "d0",
                "input_ids": [1, 2, 3, 4, 5, 6, 7, 8],  # length 8 != 5 + 4
                "prompt_tokens": 5,
                "completion_tokens": 3,
                "total_tokens": 8,
                "text": "a b c d e f g h",
            }
        ],
        schema=STAGE2_NEUTRAL_SCHEMA,
    )
    with pytest.raises(ValueError, match="Neutral token parity check failed"):
        verify_neutral_token_parity(cot_df, bad_neu, raise_on_error=True)

    non_raising = verify_neutral_token_parity(cot_df, bad_neu, raise_on_error=False)
    assert non_raising["passed"] is False
    assert non_raising["per_row_mismatches"] == 1


def test_build_neutral_matched_corpus_raises_if_stream_exhausted(tmp_path: Path) -> None:
    cot_path = _write_cot_fixture(tmp_path / "cot.parquet", [("cot_0", 10, 10)])
    tok = _ReversibleWordTokenizer()
    with pytest.raises(RuntimeError, match="Neutral document stream exhausted"):
        build_neutral_matched_corpus(
            cot_parquet=cot_path,
            output_parquet=tmp_path / "neu.parquet",
            tokenizer=tok,
            doc_stream=[("short_0", "too short")],
        )
