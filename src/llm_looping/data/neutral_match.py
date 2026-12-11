"""Stage 2 M4 FineWeb-Edu (P_j + C_j) length-matched neutral corpus builder & decontamination."""

from __future__ import annotations

import hashlib
import os
import random
import re
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import polars as pl

from llm_looping.config import (
    BASE_1B_ID,
    DECONTAM_NGRAM_N,
    DEFAULT_SEED,
    FINEWEB_EDU_DATASET_REPO,
    FINEWEB_EDU_SUBSET,
    STAGE2_NEUTRAL_SCHEMA,
)

_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")


class NeutralTokenizer(Protocol):
    """Minimal tokenizer protocol required for neutral-passage slicing and decoding."""

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str: ...


@dataclass(frozen=True)
class DecontaminationReport:
    """13-gram overlap audit between neutral passages and held-out evaluation prompts."""

    ngram_n: int
    num_passages: int
    num_test_texts: int
    num_test_ngrams: int
    contaminated_count: int
    contaminated_indices: list[int]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_words(text: str) -> list[str]:
    return _WORD_TOKEN_RE.findall(text.lower())


def _ngram_digest(words: Sequence[str], start: int, n: int) -> int:
    joined = " ".join(words[start : start + n]).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(joined, digest_size=8).digest(), "little")


class NgramIndex:
    """Compact 64-bit hashed n-gram index for fast test-set decontamination checks."""

    def __init__(self, test_texts: Iterable[str], *, n: int = DECONTAM_NGRAM_N) -> None:
        if n <= 0:
            raise ValueError(f"ngram n must be positive, got {n}")
        self.n = n
        self.num_test_texts = 0
        self._hashes: set[int] = set()
        for text in test_texts:
            self.num_test_texts += 1
            words = _normalize_words(text)
            if len(words) < n:
                continue
            for idx in range(len(words) - n + 1):
                self._hashes.add(_ngram_digest(words, idx, n))

    @property
    def num_ngrams(self) -> int:
        return len(self._hashes)

    def has_overlap(self, text: str) -> bool:
        if not self._hashes:
            return False
        words = _normalize_words(text)
        if len(words) < self.n:
            return False
        for idx in range(len(words) - self.n + 1):
            if _ngram_digest(words, idx, self.n) in self._hashes:
                return True
        return False


def check_ngram_decontamination(
    passages: Sequence[str],
    test_texts: Iterable[str],
    *,
    n: int = DECONTAM_NGRAM_N,
    max_reported_indices: int = 20,
) -> DecontaminationReport:
    """Check whether any passage shares an n-gram with held-out evaluation items."""
    index = NgramIndex(test_texts, n=n)
    contaminated: list[int] = []
    for idx, passage in enumerate(passages):
        if index.has_overlap(passage):
            contaminated.append(idx)
    return DecontaminationReport(
        ngram_n=n,
        num_passages=len(passages),
        num_test_texts=index.num_test_texts,
        num_test_ngrams=index.num_ngrams,
        contaminated_count=len(contaminated),
        contaminated_indices=contaminated[:max_reported_indices],
        passed=len(contaminated) == 0,
    )


def build_neutral_labels(input_ids: Sequence[int], prompt_tokens: int) -> list[int]:
    """Mask the first `P_j` tokens with `-100` so M4 supervises exact `C_j` tokens per example."""
    if prompt_tokens < 0 or prompt_tokens >= len(input_ids):
        raise ValueError(
            f"Invalid prompt_tokens={prompt_tokens} for sequence length {len(input_ids)}."
        )
    return [-100] * prompt_tokens + [int(tok) for tok in input_ids[prompt_tokens:]]


def verify_neutral_token_parity(
    cot_df: pl.DataFrame,
    neutral_df: pl.DataFrame,
    *,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Verify exact 1-to-1 `(P_j, C_j, P_j + C_j)` and supervised-token parity against Stage 2."""
    errors: list[str] = []

    if neutral_df.height != cot_df.height:
        errors.append(f"Row count mismatch: neutral={neutral_df.height} != cot={cot_df.height}")

    cot_sup_total = int(cot_df["completion_tokens"].sum()) if cot_df.height > 0 else 0
    neutral_sup_total = int(neutral_df["completion_tokens"].sum()) if neutral_df.height > 0 else 0
    if cot_sup_total != neutral_sup_total:
        errors.append(
            f"Supervised token budget mismatch: neutral={neutral_sup_total} != cot={cot_sup_total}"
        )

    per_row_mismatches = 0
    if neutral_df.height == cot_df.height:
        for cot_row, neu_row in zip(
            cot_df.iter_rows(named=True),
            neutral_df.iter_rows(named=True),
            strict=True,
        ):
            p_j = int(cot_row["prompt_tokens"])
            c_j = int(cot_row["completion_tokens"])
            ids = neu_row["input_ids"]
            if (
                str(neu_row["matched_cot_item_id"]) != str(cot_row["item_id"])
                or int(neu_row["prompt_tokens"]) != p_j
                or int(neu_row["completion_tokens"]) != c_j
                or int(neu_row["total_tokens"]) != p_j + c_j
                or not isinstance(ids, list)
                or len(ids) != p_j + c_j
            ):
                per_row_mismatches += 1
        if per_row_mismatches > 0:
            errors.append(
                f"Found {per_row_mismatches} per-row (P_j, C_j, len(input_ids)) mismatches"
            )

    report = {
        "cot_examples": cot_df.height,
        "neutral_examples": neutral_df.height,
        "cot_supervised_tokens": cot_sup_total,
        "neutral_supervised_tokens": neutral_sup_total,
        "per_row_mismatches": per_row_mismatches,
        "passed": len(errors) == 0,
        "errors": errors,
    }
    if errors and raise_on_error:
        raise ValueError("Neutral token parity check failed: " + "; ".join(errors))
    return report


def _iter_fineweb_edu_docs(
    *,
    dataset_repo: str = FINEWEB_EDU_DATASET_REPO,
    dataset_subset: str = FINEWEB_EDU_SUBSET,
    skip_docs: int = 0,
) -> Iterator[tuple[str, str]]:
    """Stream `(doc_id, text)` pairs from 100% pure HuggingFaceFW/fineweb-edu sample-10BT."""
    from datasets import load_dataset

    stream = load_dataset(
        dataset_repo,
        name=dataset_subset,
        split="train",
        streaming=True,
    )
    for idx, row in enumerate(stream):
        if idx < skip_docs:
            continue
        doc_id = str(row.get("id") or f"{dataset_subset}_{idx}")
        text = str(row.get("text") or "").strip()
        if text:
            yield doc_id, text


def _atomic_write_parquet(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    df.write_parquet(tmp)
    tmp.replace(path)


def build_neutral_matched_corpus(
    *,
    cot_parquet: Path,
    output_parquet: Path,
    test_candidates_parquet: Path | None = None,
    dataset_repo: str = FINEWEB_EDU_DATASET_REPO,
    dataset_subset: str = FINEWEB_EDU_SUBSET,
    seed: int = DEFAULT_SEED,
    decontam_ngram_n: int = DECONTAM_NGRAM_N,
    skip_docs: int = 0,
    exclude_doc_ids: Collection[str] = (),
    split_tag: str = "train",
    tokenizer: NeutralTokenizer | None = None,
    doc_stream: Iterable[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Build M4 neutral corpus matching exact `(P_j, C_j)` lengths with 13-gram decontamination."""
    cot_df = pl.read_parquet(cot_parquet)
    if cot_df.height == 0:
        empty = pl.DataFrame(schema=STAGE2_NEUTRAL_SCHEMA)
        _atomic_write_parquet(empty, output_parquet)
        return {
            "matched_examples": 0,
            "supervised_token_budget_N": 0,
            "skipped_too_short": 0,
            "rejected_decontam": 0,
            "unique_source_docs": 0,
            "decontamination_passed": True,
        }

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = cast(NeutralTokenizer, AutoTokenizer.from_pretrained(BASE_1B_ID))

    ngram_index: NgramIndex | None = None
    if test_candidates_parquet is not None:
        test_df = pl.read_parquet(test_candidates_parquet)
        test_texts = [str(t) for t in test_df["question_body"].to_list()]
        ngram_index = NgramIndex(test_texts, n=decontam_ngram_n)

    stream_iter = iter(
        doc_stream
        if doc_stream is not None
        else _iter_fineweb_edu_docs(
            dataset_repo=dataset_repo,
            dataset_subset=dataset_subset,
            skip_docs=skip_docs,
        )
    )
    used_docs = set(exclude_doc_ids)
    rng = random.Random(seed)

    rows: list[dict[str, object]] = []
    skipped_too_short = 0
    rejected_decontam = 0

    for row_idx, cot_row in enumerate(cot_df.iter_rows(named=True)):
        p_j = int(cot_row["prompt_tokens"])
        c_j = int(cot_row["completion_tokens"])
        target_len = p_j + c_j
        if p_j <= 0 or c_j <= 0 or int(cot_row["total_tokens"]) != target_len:
            raise ValueError(
                f"Invalid Stage 2 CoT token counts for {cot_row['item_id']!r}: "
                f"P_j={p_j}, C_j={c_j}, total={cot_row['total_tokens']}"
            )

        matched_row: dict[str, object] | None = None
        for doc_id, doc_text in stream_iter:
            if doc_id in used_docs:
                continue
            token_ids = tokenizer.encode(doc_text, add_special_tokens=False)
            if len(token_ids) < target_len:
                skipped_too_short += 1
                continue
            start = rng.randint(0, len(token_ids) - target_len)
            slice_ids = [int(tok) for tok in token_ids[start : start + target_len]]
            slice_text = tokenizer.decode(slice_ids, skip_special_tokens=False)
            if ngram_index is not None and ngram_index.has_overlap(slice_text):
                rejected_decontam += 1
                continue
            used_docs.add(doc_id)
            matched_row = {
                "item_id": f"neutral_{split_tag}_{row_idx:05d}",
                "matched_cot_item_id": str(cot_row["item_id"]),
                "source_doc_id": doc_id,
                "input_ids": slice_ids,
                "prompt_tokens": p_j,
                "completion_tokens": c_j,
                "total_tokens": target_len,
                "text": slice_text,
            }
            break

        if matched_row is None:
            raise RuntimeError(
                f"Neutral document stream exhausted after {len(rows)}/{cot_df.height} examples "
                f"(needed length {target_len} tokens; skipped_too_short={skipped_too_short}, "
                f"rejected_decontam={rejected_decontam})."
            )
        rows.append(matched_row)

    neutral_df = pl.DataFrame(rows, schema=STAGE2_NEUTRAL_SCHEMA)
    parity = verify_neutral_token_parity(cot_df, neutral_df, raise_on_error=True)

    decontam_passed = True
    if ngram_index is not None:
        decontam_passed = not any(
            ngram_index.has_overlap(str(txt)) for txt in neutral_df["text"].to_list()
        )
        if not decontam_passed:
            raise RuntimeError("Post-build 13-gram decontamination invariant failed unexpectedly.")

    _atomic_write_parquet(neutral_df, output_parquet)
    return {
        "output_parquet": str(output_parquet),
        "dataset_repo": dataset_repo,
        "dataset_subset": dataset_subset,
        "matched_examples": neutral_df.height,
        "supervised_token_budget_N": parity["neutral_supervised_tokens"],
        "skipped_too_short": skipped_too_short,
        "rejected_decontam": rejected_decontam,
        "unique_source_docs": neutral_df["source_doc_id"].n_unique(),
        "decontamination_passed": decontam_passed,
    }
