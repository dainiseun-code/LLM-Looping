"""Deterministic benchmark loaders, stratifiers, and non-test worked exemplars."""

from __future__ import annotations

import json
import random
import re
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset

from llm_looping.config import (
    BBH_ALL_CANDIDATES,
    BBH_ANSWER_TYPES,
    BBH_DATASET_REPO,
    BBH_DATASET_REVISION,
    BOARDGAMEQA_TEST_SIZE,
    DEFAULT_CACHE_DIR,
    DEFAULT_SEED,
    MMLU_ITEMS_PER_SUBJECT,
    STAGE2_TABFACT_CANDIDATE_POOL_PER_CLASS,
    TABFACT_DATASET_REPO,
    TABFACT_DATASET_REVISION,
    TABFACT_TEST_COMPLEX_SIZE,
    VAL_PER_TASK_SIZE,
)
from llm_looping.data.parsing import canonicalize_answer
from llm_looping.data.prompts import WorkedExemplar

BOARDGAMEQA_ZIP_URL = "https://storage.googleapis.com/gresearch/BoardgameQA/BoardgameQA.zip"
TABFACT_COMPLEX_IDS_URL = (
    "https://raw.githubusercontent.com/wenhuchen/Table-Fact-Checking/master/data/complex_ids.json"
)
BBH_COT_PROMPT_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/cot-prompts/{subtask}.txt"
)

_DEPTH_RE = re.compile(r"depth(\d+)", re.IGNORECASE)
_CALC_TAG_RE = re.compile(r"<<[^>]+>>")
_RULE_PREFIX_RE = re.compile(r"^Rule\s*(\d+)\s*:\s*(.+)$", re.IGNORECASE | re.DOTALL)
_BBH_OPTION_LETTER_RE = re.compile(r"^\(([A-G])\)\s", re.MULTILINE)
_LEADING_QUESTION_PREFIX_RE = re.compile(r"^Question\s*:\s*", re.IGNORECASE)
_BGQA_PROOF_YN_TAIL_RE = re.compile(
    r'\s+and\s+the\s+answer\s+is\s+"(?:yes|no)"\.?\s*$',
    re.IGNORECASE,
)
_CHOICE_NUM_TO_LETTER = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}

_BBH_FORMAT_CUES: dict[str, str] = {
    "mcq_letter": "Answer with the option letter.",
    "bool_tf": "Answer with True or False.",
    "bool_yn": "Answer with Yes or No.",
    "dyck": "Output only the space-separated closing brackets.",
}

# Verified non-test 3-shot worked CoT exemplars (TabFact val, ARC-C val, MMLU dev)
_TABFACT_EXEMPLAR_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "2-1856192-2.html.csv",
        "rank 4th and 5th have 0 gold and 1 silver each",
        "entailed",
        (
            "Locate the rows for rank 4 and rank 5 in the table. "
            "In row rank 4, gold is 0 and silver is 1. "
            "In row rank 5, gold is 0 and silver is 1. "
            "Both rows have 0 gold and 1 silver each, so the statement matches the table."
        ),
    ),
    (
        "2-14076980-1.html.csv",
        "4 group play 5 game",
        "refuted",
        (
            'Count the data rows where the "games" column equals 5. '
            "There are 6 rows in the table (with points 10, 8, 6, 3, 3, and 0), "
            "and every one of those 6 rows has games = 5. "
            "Since 6 groups played 5 games rather than 4, the statement contradicts the table."
        ),
    ),
    (
        "2-1818918-3.html.csv",
        "in 2006 they have 1 win and 1 loss",
        "entailed",
        (
            "Find the row for year 2006 in the table: "
            "year = 2006, result = runner - up, matches = 2, wins = 1, draws = 0, losses = 1. "
            "The wins column is 1 and the losses column is 1, directly supporting the statement."
        ),
    ),
)

_ARC_EXEMPLAR_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "Mercury_7103180",
        "B",
        (
            "Compare plant density across the four biomes. "
            "Deserts are too dry and tundra is too cold for dense plant growth, "
            "while grasslands support mostly grasses with few trees. "
            "Forests receive enough moisture and warmth to sustain dense layers of trees, "
            "shrubs, and undergrowth, giving them the most vegetation."
        ),
    ),
    (
        "Mercury_7018445",
        "D",
        (
            "Sound is a mechanical wave that travels fastest through stiff, tightly bonded "
            "solids and slowest through gases. Air is a gas (slowest), water is a liquid "
            "(faster than air), cork is a porous low-stiffness solid, and steel is a rigid, "
            "elastic metallic solid where vibrations propagate most rapidly."
        ),
    ),
    (
        "NYSEDREGENTS_2014_4_4",
        "A",
        (
            "Check the physical properties of each state of matter. "
            "A solid has both a definite shape and a definite volume. "
            "A liquid has a definite volume but takes the shape of its container. "
            "A gas expands to fill its container, so it has neither a definite volume "
            "nor a definite shape."
        ),
    ),
)

_MMLU_EXEMPLAR_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "abstract_algebra",
        "Find the characteristic of the ring 2Z.",
        "A",
        (
            "The characteristic of a ring R is the smallest positive integer n such that "
            "n*r = 0 for every element r in R, or 0 if no such positive integer exists. "
            "In 2Z (the even integers under usual addition), for any positive integer n "
            "we have n*2 = 2n != 0. Since no positive integer annihilates 2Z, "
            "its characteristic is 0."
        ),
    ),
    (
        "high_school_microeconomics",
        "The concentration ratio for a monopoly is",
        "D",
        (
            "The concentration ratio measures the percentage of total market output "
            "controlled by the largest firms in an industry. "
            "In a pure monopoly, a single firm supplies the entire market, so its market "
            "share is 100%. Therefore, the concentration ratio is 100."
        ),
    ),
    (
        "high_school_computer_science",
        'What is the output of "abc"[::-1] in Python 3?',
        "C",
        (
            "In Python slicing s[start:stop:step], omitting start and stop selects the "
            "entire string and a step of -1 iterates from the last character to the first. "
            'Reversing "abc" produces "cba", which corresponds to option (C).'
        ),
    ),
)


@dataclass(frozen=True)
class BenchmarkItem:
    """Single canonical evaluation item across all 6 benchmarks."""

    item_id: str
    tier: str
    benchmark: str
    subtask: str
    answer_type: str
    question_body: str
    y_true: str
    valid_choices: tuple[str, ...] = ()
    rule_depth: int | None = None
    bgqa_subset: str | None = None
    table_id: str | None = None
    table_rows: int | None = None
    mmlu_subject: str | None = None
    gold_proof: str | None = None


def _download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    return dest


def _split_clauses(raw: Any) -> list[str]:
    """Split a BoardgameQA facts/rules/preferences field into clean sentence clauses."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    text = str(raw).strip()
    if not text:
        return []
    if "\n" in text:
        parts = [p.strip() for p in text.splitlines() if p.strip()]
        if len(parts) > 1:
            return parts
    # Split on sentence boundaries ('. ' followed by uppercase or 'Rule'/'Fact')
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    return parts


def _parse_rule_entry(fallback_idx: int, raw_text: str) -> tuple[int, str]:
    m = _RULE_PREFIX_RE.match(raw_text)
    if m:
        return int(m.group(1)), m.group(2).strip()
    return fallback_idx, raw_text


def _split_rules_preserving_ids(raw: Any) -> list[tuple[int, str]]:
    """Split BoardgameQA rules preserving official `Rule<k>:` numbering aligned with `proof`."""
    if raw is None:
        return []
    if isinstance(raw, list):
        raw_items = [str(item).strip() for item in raw if str(item).strip()]
    else:
        text = str(raw).strip()
        if not text:
            return []
        raw_items = [c.strip() for c in re.split(r"(?=(?:^|\s)Rule\s*\d+\s*:)", text) if c.strip()]
    return [_parse_rule_entry(idx, chunk) for idx, chunk in enumerate(raw_items, start=1)]


def _extract_nl_question_from_example(example: str, fallback_goal: str) -> str:
    """Extract the trailing natural-language question sentence from BoardgameQA `example`."""
    text = example.strip()
    if text:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if sentences and sentences[-1].endswith("?"):
            return sentences[-1]
    return fallback_goal


def format_boardgameqa_problem(record: dict[str, Any]) -> str:
    """Format a BoardgameQA record with numbered Fact/Rule/Preference IDs across all splits."""
    facts = _split_clauses(record.get("facts"))
    rules = _split_rules_preserving_ids(record.get("rules"))
    prefs = _split_clauses(record.get("preferences"))
    goal = str(record.get("goal") or "").strip()
    example_text = str(record.get("example") or "").strip()
    query = _extract_nl_question_from_example(example_text, goal)

    if not (facts or rules):
        raise ValueError(
            "BoardgameQA record is missing structured 'facts' and 'rules' fields; "
            "refusing to silently renumber raw example text."
        )

    lines: list[str] = []
    if facts:
        lines.append("Facts:")
        for idx, clause in enumerate(facts, start=1):
            lines.append(f"Fact {idx}: {clause}")
    if rules:
        lines.append("Rules:")
        for rule_id, clause in rules:
            lines.append(f"Rule {rule_id}: {clause}")
    if prefs:
        lines.append("Rule Preferences:")
        for idx, clause in enumerate(prefs, start=1):
            lines.append(f"Preference {idx}: {clause}")
    if query:
        lines.append(f"Question: {query}")
    lines.append(
        "Determine whether the claim is proved, disproved, or unknown "
        "(proved = yes, disproved = no, unknown = not enough information). "
        "Answer with exactly one word: proved, disproved, or unknown."
    )
    return "\n".join(lines)


def _clean_boardgameqa_exemplar_proof(proof: str) -> str:
    """Strip redundant `and the answer is "yes"/"no"` so 1B few-shot emits `Final Answer:`."""
    return _BGQA_PROOF_YN_TAIL_RE.sub(".", proof.strip())


def _ensure_boardgameqa_extracted(cache_dir: Path) -> Path:
    bgqa_dir = cache_dir / "boardgameqa"
    zip_path = bgqa_dir / "BoardgameQA.zip"
    extract_dir = bgqa_dir / "extracted"
    if not extract_dir.exists() or not list(extract_dir.rglob("train.json")):
        _download_if_missing(BOARDGAMEQA_ZIP_URL, zip_path)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    return extract_dir


def _load_json_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {path}")
        return data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def inspect_boardgameqa_subsets(cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, dict[str, Any]]:
    """Verify all 15 BoardgameQA subsets, single depth per subset, and gold `proof` presence."""
    extract_dir = _ensure_boardgameqa_extracted(cache_dir)
    subset_dirs = sorted(p.parent for p in extract_dir.rglob("train.json"))
    if len(subset_dirs) != 15:
        raise RuntimeError(
            f"Expected 15 BoardgameQA subsets under {extract_dir}, found {len(subset_dirs)}: "
            f"{[d.name for d in subset_dirs]}"
        )

    summary: dict[str, dict[str, Any]] = {}
    for sdir in subset_dirs:
        name = sdir.name
        m = _DEPTH_RE.search(name)
        if m is None:
            raise RuntimeError(f"Cannot parse depth from BoardgameQA subset directory {name!r}")
        depth = int(m.group(1))
        if depth not in {1, 2, 3}:
            raise RuntimeError(f"Unexpected BoardgameQA depth {depth} for subset {name!r}")

        train_rows = _load_json_records(sdir / "train.json")
        valid_rows = _load_json_records(sdir / "valid.json")
        test_rows = _load_json_records(sdir / "test.json")

        # Verify every row across train/valid/test carries structured facts, rules, proof & label
        expected_labels = (
            {"proved", "disproved"} if "Binary" in name else {"proved", "disproved", "unknown"}
        )
        observed_labels: set[str] = set()
        for split_name, rows in (("train", train_rows), ("valid", valid_rows), ("test", test_rows)):
            for row_idx, row in enumerate(rows):
                if not row.get("facts") or not row.get("rules"):
                    raise RuntimeError(
                        f"BoardgameQA {name} ({split_name}[{row_idx}]) missing facts/rules"
                    )
                if not str(row.get("proof") or "").strip():
                    raise RuntimeError(
                        f"BoardgameQA {name} ({split_name}[{row_idx}]) missing gold proof"
                    )
                lbl = canonicalize_answer(str(row.get("label") or ""), "bgqa_tri")
                if lbl not in expected_labels:
                    raise RuntimeError(
                        f"BoardgameQA {name} ({split_name}[{row_idx}]) unexpected label "
                        f"{row.get('label')!r}; expected {sorted(expected_labels)}"
                    )
                observed_labels.add(lbl)

        summary[name] = {
            "dir": str(sdir),
            "depth": depth,
            "train_count": len(train_rows),
            "valid_count": len(valid_rows),
            "test_count": len(test_rows),
            "labels": sorted(observed_labels),
            "sample_keys": sorted(train_rows[0].keys()),
        }
    return summary


def _stratify_boardgameqa_cells(
    cells: Mapping[tuple[int, str, str], list[BenchmarkItem]],
    subsets_meta: Mapping[str, Mapping[str, Any]],
    *,
    target_size: int,
    seed: int = DEFAULT_SEED,
) -> list[BenchmarkItem]:
    """Stratify BoardgameQA items evenly across subsets and labels with deterministic shuffle."""
    rng = random.Random(seed)
    subset_names = sorted(subsets_meta.keys())
    base_per_subset = target_size // len(subset_names)
    rem_subsets = target_size % len(subset_names)
    priority_subsets = sorted(
        subset_names,
        key=lambda s: (0 if subsets_meta[s]["depth"] in {1, 3} else 1, s),
    )
    bonus_subsets = set(priority_subsets[:rem_subsets])

    sampled: list[BenchmarkItem] = []
    for sname in subset_names:
        depth = int(subsets_meta[sname]["depth"])
        sub_quota = base_per_subset + (1 if sname in bonus_subsets else 0)
        sub_labels = sorted(lbl for (d, s, lbl) in cells if d == depth and s == sname)
        if not sub_labels:
            continue
        per_lbl = sub_quota // len(sub_labels)
        lbl_rem = sub_quota % len(sub_labels)
        for l_idx, lbl in enumerate(sub_labels):
            pool = list(cells[(depth, sname, lbl)])
            rng.shuffle(pool)
            take = per_lbl + (1 if l_idx < lbl_rem else 0)
            if len(pool) < take:
                raise RuntimeError(
                    f"BoardgameQA cell ({depth}, {sname}, {lbl}) has only {len(pool)} items "
                    f"(needed {take})."
                )
            sampled.extend(pool[:take])
    return sampled


def _load_boardgameqa_exemplars_from_meta(
    subsets_meta: Mapping[str, Mapping[str, Any]],
) -> list[WorkedExemplar]:
    """Select the 3 canonical compact BoardgameQA Main-valid exemplars."""
    valid_candidates: dict[tuple[int, str], list[tuple[int, WorkedExemplar]]] = defaultdict(list)
    for subset_name, meta in sorted(subsets_meta.items()):
        if "Main" not in subset_name:
            continue
        sdir = Path(meta["dir"])
        depth = int(meta["depth"])
        valid_rows = _load_json_records(sdir / "valid.json")
        for v_idx, rec in enumerate(valid_rows[:100]):
            label = canonicalize_answer(str(rec["label"]), "bgqa_tri")
            proof = _clean_boardgameqa_exemplar_proof(str(rec.get("proof") or ""))
            q_body = format_boardgameqa_problem(rec)
            if label and proof:
                ex = WorkedExemplar(
                    question_body=q_body,
                    cot=proof,
                    y_true=label,
                    source_id=f"bgqa_{subset_name}_valid_{v_idx}",
                )
                valid_candidates[(depth, label)].append((len(q_body) + len(proof), ex))

    exemplars: list[WorkedExemplar] = []
    for target_pair in ((1, "proved"), (2, "disproved"), (3, "unknown")):
        cands = sorted(valid_candidates[target_pair], key=lambda pair: pair[0])
        if not cands:
            raise RuntimeError(f"No valid BoardgameQA exemplar found for {target_pair}")
        exemplars.append(cands[0][1])
    return exemplars


def _build_boardgameqa_split_items(
    subsets_meta: Mapping[str, Mapping[str, Any]],
    *,
    split: str,
    exclude_item_ids: Collection[str] = (),
    exclude_questions: Collection[str] = (),
) -> list[BenchmarkItem]:
    """Load all BoardgameQA items for `split` (`train`, `valid`, or `test`) across 15 subsets."""
    excluded_ids = set(exclude_item_ids)
    excluded_qs = set(exclude_questions)
    items: list[BenchmarkItem] = []
    for subset_name, meta in sorted(subsets_meta.items()):
        sdir = Path(meta["dir"])
        depth = int(meta["depth"])
        rows = _load_json_records(sdir / f"{split}.json")
        for idx, rec in enumerate(rows):
            item_id = f"bgqa_{subset_name}_{split}_{idx}"
            if item_id in excluded_ids:
                continue
            label = canonicalize_answer(str(rec["label"]), "bgqa_tri")
            if not label:
                raise RuntimeError(f"Unparseable BoardgameQA label: {rec['label']!r}")
            q_body = format_boardgameqa_problem(rec)
            if q_body in excluded_qs:
                continue
            items.append(
                BenchmarkItem(
                    item_id=item_id,
                    tier="in_domain",
                    benchmark="boardgameqa",
                    subtask=subset_name,
                    answer_type="bgqa_tri",
                    question_body=q_body,
                    y_true=label,
                    rule_depth=depth,
                    bgqa_subset=subset_name,
                    gold_proof=str(rec.get("proof") or ""),
                )
            )
    return items


def load_boardgameqa_test_and_exemplars(
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    test_size: int = BOARDGAMEQA_TEST_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[list[BenchmarkItem], list[WorkedExemplar]]:
    """Load stratified 500-item BoardgameQA test set (by depth/subset/label) + 3 valid exemplars."""
    subsets_meta = inspect_boardgameqa_subsets(cache_dir)
    test_items = _build_boardgameqa_split_items(subsets_meta, split="test")
    cells: dict[tuple[int, str, str], list[BenchmarkItem]] = defaultdict(list)
    for item in test_items:
        assert item.rule_depth is not None and item.bgqa_subset is not None
        cells[(item.rule_depth, item.bgqa_subset, item.y_true)].append(item)
    sampled = _stratify_boardgameqa_cells(cells, subsets_meta, target_size=test_size, seed=seed)
    exemplars = _load_boardgameqa_exemplars_from_meta(subsets_meta)
    return sampled, exemplars


def load_boardgameqa_stage2_splits(
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    val_size: int = VAL_PER_TASK_SIZE,
    seed: int = DEFAULT_SEED,
    exclude_questions: Collection[str] = (),
    item_filter: Callable[[BenchmarkItem], bool] | None = None,
) -> tuple[list[BenchmarkItem], list[BenchmarkItem], list[WorkedExemplar]]:
    """Load BoardgameQA Stage 2 train (15k pooled), val (250, excl. exemplars), and 3 exemplars."""
    subsets_meta = inspect_boardgameqa_subsets(cache_dir)
    exemplars = _load_boardgameqa_exemplars_from_meta(subsets_meta)
    ex_ids = {ex.source_id for ex in exemplars if ex.source_id}
    ex_qs = {ex.question_body for ex in exemplars} | set(exclude_questions)

    valid_items = _build_boardgameqa_split_items(
        subsets_meta,
        split="valid",
        exclude_item_ids=ex_ids,
        exclude_questions=ex_qs,
    )
    if item_filter is not None:
        valid_items = [it for it in valid_items if item_filter(it)]
    val_cells: dict[tuple[int, str, str], list[BenchmarkItem]] = defaultdict(list)
    for item in valid_items:
        assert item.rule_depth is not None and item.bgqa_subset is not None
        val_cells[(item.rule_depth, item.bgqa_subset, item.y_true)].append(item)
    val_sampled = _stratify_boardgameqa_cells(
        val_cells, subsets_meta, target_size=val_size, seed=seed
    )

    val_qs = {item.question_body for item in val_sampled}
    train_items = _build_boardgameqa_split_items(
        subsets_meta,
        split="train",
        exclude_item_ids=ex_ids,
        exclude_questions=ex_qs | val_qs,
    )
    if item_filter is not None:
        train_items = [it for it in train_items if item_filter(it)]
    return train_items, val_sampled, exemplars


def _load_tabfact_split(split: str) -> Dataset:
    """Load TabFact split using Parquet-native revision compatible with datasets>=3.0."""
    ds = load_dataset(
        TABFACT_DATASET_REPO,
        data_dir="tab_fact",
        split=split,
        revision=TABFACT_DATASET_REVISION,
    )
    assert isinstance(ds, Dataset)
    return ds


def _format_tabfact_question(
    table_caption: str, table_text: str, statement: str
) -> tuple[str, int]:
    rows = [line for line in table_text.strip().splitlines() if line.strip()]
    data_rows = max(0, len(rows) - 1)
    header_part = f"Table Caption: {table_caption.strip()}\n" if table_caption.strip() else ""
    body = (
        f"{header_part}"
        f"Table:\n{table_text.strip()}\n\n"
        f"Statement: {statement.strip()}\n"
        "Is the statement entailed or refuted by the table? "
        "Answer with one of: entailed, refuted."
    )
    return body, data_rows


def _build_tabfact_exemplars(
    val_ds: Dataset,
    test_table_ids: Collection[str],
) -> list[WorkedExemplar]:
    """Build the 3 verified non-test worked exemplars from distinct TabFact validation tables."""
    val_lookup: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
    for v_idx, row in enumerate(val_ds):
        key = (str(row["table_id"]), str(row["statement"]).strip())
        if key not in val_lookup:
            val_lookup[key] = (v_idx, dict(row))

    blocked_tables = set(test_table_ids)
    exemplars: list[WorkedExemplar] = []
    seen_ex_tables: set[str] = set()
    for tid, stmt, expected_label, worked_cot in _TABFACT_EXEMPLAR_SPECS:
        found = val_lookup.get((tid, stmt))
        if found is None:
            raise RuntimeError(
                f"TabFact validation exemplar not found: table_id={tid!r}, statement={stmt!r}"
            )
        v_idx, row = found
        actual_label = "entailed" if int(row["label"]) == 1 else "refuted"
        if actual_label != expected_label:
            raise RuntimeError(
                f"TabFact exemplar label mismatch for {tid!r}: "
                f"{actual_label!r} != {expected_label!r}"
            )
        if tid in blocked_tables:
            raise RuntimeError(f"TabFact exemplar table_id {tid!r} overlaps held-out test-complex")
        if tid in seen_ex_tables:
            raise RuntimeError(f"Duplicate TabFact exemplar table_id: {tid!r}")
        seen_ex_tables.add(tid)
        q_body, _ = _format_tabfact_question(
            str(row.get("table_caption") or ""),
            str(row["table_text"]),
            str(row["statement"]),
        )
        exemplars.append(
            WorkedExemplar(
                question_body=q_body,
                cot=worked_cot,
                y_true=actual_label,
                source_id=f"tabfact_valid_{v_idx}",
                table_id=tid,
            )
        )
    return exemplars


def interleave_balanced_tabfact[T](
    items: Sequence[T],
    *,
    get_item_id: Callable[[T], str],
    get_label: Callable[[T], str],
    get_table_id: Callable[[T], str],
    max_per_class: int,
    max_per_table: int,
    max_total: int | None = None,
    seed: int = DEFAULT_SEED,
    require_exact: bool = False,
) -> list[T]:
    """Select balanced entailed/refuted items under per-table, per-class, and total caps."""
    total_cap = min(2 * max_per_class, max_total) if max_total is not None else 2 * max_per_class
    if total_cap <= 0:
        return []
    eff_per_class = min(max_per_class, (total_cap + 1) // 2)

    rng = random.Random(seed)
    by_label: dict[str, list[T]] = {"entailed": [], "refuted": []}
    for entry in sorted(items, key=get_item_id):
        lbl = get_label(entry)
        if lbl in by_label:
            by_label[lbl].append(entry)
    for lbl in ("entailed", "refuted"):
        rng.shuffle(by_label[lbl])

    selected: list[T] = []
    class_counts = {"entailed": 0, "refuted": 0}
    table_counts: dict[str, int] = defaultdict(int)
    cursors = {"entailed": 0, "refuted": 0}
    labels = ("entailed", "refuted")

    while len(selected) < total_cap and any(class_counts[lbl] < eff_per_class for lbl in labels):
        progressed = False
        for lbl in labels:
            if len(selected) >= total_cap or class_counts[lbl] >= eff_per_class:
                continue
            pool = by_label[lbl]
            while cursors[lbl] < len(pool):
                cand = pool[cursors[lbl]]
                cursors[lbl] += 1
                tid = get_table_id(cand)
                if table_counts[tid] < max_per_table:
                    selected.append(cand)
                    class_counts[lbl] += 1
                    table_counts[tid] += 1
                    progressed = True
                    break
        if not progressed:
            break

    if require_exact and len(selected) < total_cap:
        raise RuntimeError(
            f"TabFact pool yielded only {len(selected)} items (needed {total_cap}; "
            f"entailed={class_counts['entailed']}, refuted={class_counts['refuted']})."
        )
    return selected


def _dedupe_by_question_body(items: Sequence[BenchmarkItem]) -> list[BenchmarkItem]:
    seen: set[str] = set()
    unique: list[BenchmarkItem] = []
    for item in items:
        q_norm = item.question_body.strip()
        if q_norm not in seen:
            seen.add(q_norm)
            unique.append(item)
    return unique


def select_entity_disjoint_tabfact_splits(
    train_items: list[BenchmarkItem],
    val_items: list[BenchmarkItem],
    *,
    test_table_ids: Collection[str],
    exemplar_source_ids: Collection[str],
    exemplar_table_ids: Collection[str],
    val_size: int = VAL_PER_TASK_SIZE,
    train_pool_per_class: int = STAGE2_TABFACT_CANDIDATE_POOL_PER_CLASS,
    max_val_per_table: int = 2,
    max_train_per_table: int = 4,
    seed: int = DEFAULT_SEED,
    item_filter: Callable[[BenchmarkItem], bool] | None = None,
) -> tuple[list[BenchmarkItem], list[BenchmarkItem]]:
    """Select entity-disjoint Stage 2 TabFact val and train pools with zero table/exemplar leak."""
    blocked_val_tables = set(test_table_ids) | set(exemplar_table_ids)
    blocked_ids = set(exemplar_source_ids)

    eligible_val = _dedupe_by_question_body(
        [
            it
            for it in val_items
            if it.item_id not in blocked_ids
            and (it.table_id or "") not in blocked_val_tables
            and (item_filter is None or item_filter(it))
        ]
    )
    selected_val = interleave_balanced_tabfact(
        eligible_val,
        get_item_id=lambda it: it.item_id,
        get_label=lambda it: it.y_true,
        get_table_id=lambda it: it.table_id or "",
        max_per_class=val_size // 2,
        max_per_table=max_val_per_table,
        max_total=val_size,
        seed=seed,
        require_exact=True,
    )

    val_table_ids = {it.table_id for it in selected_val if it.table_id}
    val_questions = {it.question_body.strip() for it in selected_val}
    blocked_train_tables = blocked_val_tables | val_table_ids

    eligible_train = _dedupe_by_question_body(
        [
            it
            for it in train_items
            if it.item_id not in blocked_ids
            and (it.table_id or "") not in blocked_train_tables
            and it.question_body.strip() not in val_questions
            and (item_filter is None or item_filter(it))
        ]
    )
    selected_train = interleave_balanced_tabfact(
        eligible_train,
        get_item_id=lambda it: it.item_id,
        get_label=lambda it: it.y_true,
        get_table_id=lambda it: it.table_id or "",
        max_per_class=train_pool_per_class,
        max_per_table=max_train_per_table,
        seed=seed,
        require_exact=False,
    )
    return selected_train, selected_val


def load_tabfact_test_complex_and_exemplars(
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    test_size: int = TABFACT_TEST_COMPLEX_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[list[BenchmarkItem], list[WorkedExemplar]]:
    """Load 1,000 stratified TabFact test-complex items (500/500, <=2/table_id) + 3 exemplars."""
    complex_ids_path = _download_if_missing(
        TABFACT_COMPLEX_IDS_URL,
        cache_dir / "tabfact" / "complex_ids.json",
    )
    complex_ids = set(json.loads(complex_ids_path.read_text(encoding="utf-8")))

    test_ds = _load_tabfact_split("test")
    rng = random.Random(seed)

    by_label: dict[str, list[BenchmarkItem]] = {"entailed": [], "refuted": []}
    for idx, row in enumerate(test_ds):
        table_id = str(row["table_id"])
        if table_id not in complex_ids:
            continue
        label_str = "entailed" if int(row["label"]) == 1 else "refuted"
        q_body, n_rows = _format_tabfact_question(
            str(row.get("table_caption") or ""),
            str(row["table_text"]),
            str(row["statement"]),
        )
        by_label[label_str].append(
            BenchmarkItem(
                item_id=f"tabfact_complex_test_{idx}",
                tier="in_domain",
                benchmark="tabfact",
                subtask="test_complex",
                answer_type="tabfact_bin",
                question_body=q_body,
                y_true=label_str,
                table_id=table_id,
                table_rows=n_rows,
            )
        )

    per_class = test_size // 2
    sampled: list[BenchmarkItem] = []
    table_counts: dict[str, int] = defaultdict(int)
    for label_str in ("entailed", "refuted"):
        pool = list(by_label[label_str])
        rng.shuffle(pool)
        picked: list[BenchmarkItem] = []
        for item in pool:
            tid = item.table_id or ""
            if table_counts[tid] < 2:
                picked.append(item)
                table_counts[tid] += 1
                if len(picked) == per_class:
                    break
        if len(picked) < per_class:
            raise RuntimeError(
                f"TabFact test-complex has only {len(picked)} items for {label_str} "
                f"(needed {per_class})."
            )
        sampled.extend(picked)

    val_ds = _load_tabfact_split("validation")
    test_table_ids = {item.table_id for item in sampled if item.table_id}
    exemplars = _build_tabfact_exemplars(val_ds, test_table_ids)
    return sampled, exemplars


def _tabfact_dataset_to_items(ds: Dataset, *, split_tag: str) -> list[BenchmarkItem]:
    items: list[BenchmarkItem] = []
    for idx, row in enumerate(ds):
        table_id = str(row["table_id"])
        label_str = "entailed" if int(row["label"]) == 1 else "refuted"
        q_body, n_rows = _format_tabfact_question(
            str(row.get("table_caption") or ""),
            str(row["table_text"]),
            str(row["statement"]),
        )
        items.append(
            BenchmarkItem(
                item_id=f"tabfact_{split_tag}_{idx}",
                tier="in_domain",
                benchmark="tabfact",
                subtask=split_tag,
                answer_type="tabfact_bin",
                question_body=q_body,
                y_true=label_str,
                table_id=table_id,
                table_rows=n_rows,
            )
        )
    return items


def load_tabfact_stage2_splits(
    *,
    val_size: int = VAL_PER_TASK_SIZE,
    train_pool_per_class: int = STAGE2_TABFACT_CANDIDATE_POOL_PER_CLASS,
    max_train_per_table: int = 4,
    seed: int = DEFAULT_SEED,
    exclude_table_ids: Collection[str] = (),
    item_filter: Callable[[BenchmarkItem], bool] | None = None,
) -> tuple[list[BenchmarkItem], list[BenchmarkItem], list[WorkedExemplar]]:
    """Load entity-disjoint Stage 2 TabFact train pool, 250-item val split, and 3 val exemplars."""
    test_ds = _load_tabfact_split("test")
    val_ds = _load_tabfact_split("validation")
    train_ds = _load_tabfact_split("train")

    all_test_tables = {str(row["table_id"]) for row in test_ds} | set(exclude_table_ids)
    exemplars = _build_tabfact_exemplars(val_ds, all_test_tables)
    exemplar_ids = {ex.source_id for ex in exemplars if ex.source_id}
    exemplar_tables = {ex.table_id for ex in exemplars if ex.table_id}

    val_items = _tabfact_dataset_to_items(val_ds, split_tag="valid")
    train_items = _tabfact_dataset_to_items(train_ds, split_tag="train")
    selected_train, selected_val = select_entity_disjoint_tabfact_splits(
        train_items,
        val_items,
        test_table_ids=all_test_tables,
        exemplar_source_ids=exemplar_ids,
        exemplar_table_ids=exemplar_tables,
        val_size=val_size,
        train_pool_per_class=train_pool_per_class,
        max_val_per_table=2,
        max_train_per_table=max_train_per_table,
        seed=seed,
        item_filter=item_filter,
    )
    return selected_train, selected_val, exemplars


def format_bbh_question(raw_input: str, answer_type: str) -> tuple[str, tuple[str, ...]]:
    """Normalize a BBH item/exemplar, strip duplicate `Question:`, extract choices & add cue."""
    text = _LEADING_QUESTION_PREFIX_RE.sub("", raw_input.strip(), count=1).strip()
    valid_choices: tuple[str, ...] = ()
    if answer_type == "mcq_letter":
        found = _BBH_OPTION_LETTER_RE.findall(text)
        unique_ordered = tuple(dict.fromkeys(found))
        if not unique_ordered:
            raise RuntimeError(f"Could not extract BBH MCQ option letters from: {text[-160:]!r}")
        valid_choices = unique_ordered
    cue = _BBH_FORMAT_CUES[answer_type]
    return f"{text}\n{cue}", valid_choices


def _parse_bbh_cot_prompt_file(
    text: str,
    answer_type: str,
    *,
    subtask: str = "bbh",
) -> list[WorkedExemplar]:
    """Parse Suzgun et al. BIG-Bench-Hard 3-shot cot-prompts/<task>.txt into WorkedExemplars."""
    # Blocks begin with "\n\nQ: " (after the task header ending with "-----")
    body = text.split("-----", maxsplit=1)[-1].strip()
    raw_blocks = re.split(r"\n\n(?=Q:\s)", body)
    exemplars: list[WorkedExemplar] = []
    for ex_idx, block in enumerate(raw_blocks):
        if "A:" not in block:
            continue
        q_part, a_part = block.split("\nA:", maxsplit=1)
        raw_q = re.sub(r"^Q:\s*", "", q_part.strip()).strip()
        question_body, valid_choices = format_bbh_question(raw_q, answer_type)
        ans_text = a_part.strip()
        ans_text = re.sub(r"^Let's think step by step\.\s*", "", ans_text).strip()
        # Extract the answer after "So the answer is ..."
        m = re.search(r"So the answer is\s+(.+?)\.?\s*$", ans_text, re.IGNORECASE)
        if not m:
            raise RuntimeError(f"Could not parse BBH exemplar answer in block: {ans_text[-120:]!r}")
        raw_ans = m.group(1).strip().rstrip(".")
        y_true = canonicalize_answer(
            raw_ans,
            answer_type,
            valid_choices=valid_choices or None,
        )
        if not y_true:
            raise RuntimeError(
                f"Could not canonicalize BBH exemplar answer {raw_ans!r} for {answer_type}"
            )
        exemplars.append(
            WorkedExemplar(
                question_body=question_body,
                cot=ans_text,
                y_true=y_true,
                source_id=f"bbh_cot_prompt_{subtask}_{ex_idx}",
            )
        )
    if len(exemplars) < 3:
        raise RuntimeError(f"Expected 3 BBH exemplars, parsed {len(exemplars)}")
    return exemplars[:3]


def _load_bbh_subtask_dataset(subtask: str) -> Dataset:
    """Load BBH strictly from pinned `maveriq/bigbenchhard` Parquet revision (no fallback)."""
    ds = load_dataset(
        BBH_DATASET_REPO,
        data_dir=subtask,
        split="train",
        revision=BBH_DATASET_REVISION,
    )
    if not isinstance(ds, Dataset) or len(ds) == 0:
        raise RuntimeError(
            f"Expected non-empty Dataset from {BBH_DATASET_REPO} "
            f"(data_dir={subtask!r}, revision={BBH_DATASET_REVISION!r})"
        )
    return ds


def load_bbh_candidates_and_exemplars(
    *,
    subtasks: tuple[str, ...] = BBH_ALL_CANDIDATES,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[list[BenchmarkItem], dict[str, list[WorkedExemplar]]]:
    """Load all 8 BBH candidate subtasks (250 items each) + official non-test 3-shot exemplars."""
    items: list[BenchmarkItem] = []
    exemplars_by_subtask: dict[str, list[WorkedExemplar]] = {}

    for subtask in subtasks:
        answer_type = BBH_ANSWER_TYPES[subtask]
        ds = _load_bbh_subtask_dataset(subtask)
        prompt_file = _download_if_missing(
            BBH_COT_PROMPT_URL_TEMPLATE.format(subtask=subtask),
            cache_dir / "bbh" / f"{subtask}.txt",
        )
        exemplars = _parse_bbh_cot_prompt_file(
            prompt_file.read_text(encoding="utf-8"),
            answer_type=answer_type,
            subtask=subtask,
        )
        exemplar_questions = {ex.question_body.strip() for ex in exemplars}
        exemplars_by_subtask[subtask] = exemplars

        for idx, row in enumerate(ds):
            q_body, valid_choices = format_bbh_question(str(row["input"]), answer_type)
            if q_body in exemplar_questions:
                raise RuntimeError(
                    f"BBH overlap detected between 3-shot exemplar and test: {subtask}"
                )
            y_true = canonicalize_answer(
                str(row["target"]),
                answer_type,
                valid_choices=valid_choices or None,
            )
            if not y_true:
                raise RuntimeError(
                    f"Unparseable BBH target {row['target']!r} for {subtask} ({answer_type})"
                )
            items.append(
                BenchmarkItem(
                    item_id=f"bbh_{subtask}_{idx}",
                    tier="near_ood",
                    benchmark="bbh",
                    subtask=subtask,
                    answer_type=answer_type,
                    question_body=q_body,
                    y_true=y_true,
                    valid_choices=valid_choices,
                )
            )

    return items, exemplars_by_subtask


def _format_arc_question(
    question: str, choices: dict[str, list[str]]
) -> tuple[str, dict[str, str]]:
    labels = choices["label"]
    texts = choices["text"]
    label_map: dict[str, str] = {}
    lines = [question.strip(), "Options:"]
    for raw_lbl, text in zip(labels, texts, strict=True):
        norm_lbl = _CHOICE_NUM_TO_LETTER.get(str(raw_lbl).strip(), str(raw_lbl).strip().upper())
        label_map[str(raw_lbl).strip()] = norm_lbl
        lines.append(f"({norm_lbl}) {text.strip()}")
    lines.append("Answer with the option letter.")
    return "\n".join(lines), label_map


def load_arc_challenge_test_and_exemplars() -> tuple[list[BenchmarkItem], list[WorkedExemplar]]:
    """Load ARC-Challenge test (1,172 items) with 1..5 -> A..E normalization + 3 val exemplars."""
    test_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    assert isinstance(test_ds, Dataset)
    items: list[BenchmarkItem] = []
    for idx, row in enumerate(test_ds):
        q_body, label_map = _format_arc_question(str(row["question"]), row["choices"])
        raw_key = str(row["answerKey"]).strip()
        y_true = label_map.get(raw_key, _CHOICE_NUM_TO_LETTER.get(raw_key, raw_key.upper()))
        valid_choices = tuple(dict.fromkeys(label_map.values()))
        items.append(
            BenchmarkItem(
                item_id=f"arc_c_{row['id']}_{idx}",
                tier="near_ood",
                benchmark="arc_challenge",
                subtask="arc_challenge",
                answer_type="mcq_letter",
                question_body=q_body,
                y_true=y_true,
                valid_choices=valid_choices,
            )
        )

    val_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
    assert isinstance(val_ds, Dataset)
    val_by_id: dict[str, dict[str, Any]] = {str(row["id"]): dict(row) for row in val_ds}

    exemplars: list[WorkedExemplar] = []
    for rec_id, expected_letter, worked_cot in _ARC_EXEMPLAR_SPECS:
        row = val_by_id.get(rec_id)
        if row is None:
            raise RuntimeError(f"ARC-Challenge validation exemplar id not found: {rec_id!r}")
        q_body, label_map = _format_arc_question(str(row["question"]), row["choices"])
        raw_key = str(row["answerKey"]).strip()
        y_true = label_map.get(raw_key, _CHOICE_NUM_TO_LETTER.get(raw_key, raw_key.upper()))
        if y_true != expected_letter:
            raise RuntimeError(
                f"ARC-Challenge exemplar {rec_id!r} label mismatch: "
                f"{y_true!r} != {expected_letter!r}"
            )
        exemplars.append(
            WorkedExemplar(
                question_body=q_body,
                cot=worked_cot,
                y_true=y_true,
                source_id=f"arc_c_val_{rec_id}",
            )
        )
    return items, exemplars


def load_gsm8k_test_and_exemplars() -> tuple[list[BenchmarkItem], list[WorkedExemplar]]:
    """Load GSM8K main test (1,319 items) + 3 compact train exemplars."""
    test_ds = load_dataset("openai/gsm8k", "main", split="test")
    assert isinstance(test_ds, Dataset)
    items: list[BenchmarkItem] = []
    for idx, row in enumerate(test_ds):
        raw_ans = str(row["answer"]).split("####")[-1].strip()
        y_true = canonicalize_answer(raw_ans, "numeric")
        if not y_true:
            raise RuntimeError(f"Unparseable GSM8K answer: {row['answer']!r}")
        q_body = f"{str(row['question']).strip()}\nSolve for the exact numeric answer."
        items.append(
            BenchmarkItem(
                item_id=f"gsm8k_test_{idx}",
                tier="far_ood",
                benchmark="gsm8k",
                subtask="gsm8k",
                answer_type="numeric",
                question_body=q_body,
                y_true=y_true,
            )
        )

    train_ds = load_dataset("openai/gsm8k", "main", split="train")
    assert isinstance(train_ds, Dataset)
    train_cands: list[tuple[int, WorkedExemplar]] = []
    for t_idx, row in enumerate(list(train_ds)[:200]):
        parts = str(row["answer"]).split("####")
        cot_raw = _CALC_TAG_RE.sub("", parts[0]).strip()
        y_true = canonicalize_answer(parts[-1].strip(), "numeric")
        q_body = f"{str(row['question']).strip()}\nSolve for the exact numeric answer."
        if y_true and cot_raw:
            ex = WorkedExemplar(
                question_body=q_body,
                cot=cot_raw,
                y_true=y_true,
                source_id=f"gsm8k_train_{t_idx}",
            )
            train_cands.append((len(q_body) + len(cot_raw), ex))
    train_cands.sort(key=lambda pair: pair[0])
    return items, [ex for _, ex in train_cands[:3]]


def _format_mmlu_question(question: str, choices: list[str], subject: str) -> str:
    letters = ("A", "B", "C", "D")
    lines = [f"Subject: {subject.replace('_', ' ')}", question.strip(), "Options:"]
    for letter, choice in zip(letters, choices, strict=True):
        lines.append(f"({letter}) {choice.strip()}")
    lines.append("Answer with the option letter (A, B, C, or D).")
    return "\n".join(lines)


def load_mmlu_test_and_exemplars(
    *,
    items_per_subject: int = MMLU_ITEMS_PER_SUBJECT,
    seed: int = DEFAULT_SEED,
) -> tuple[list[BenchmarkItem], list[WorkedExemplar]]:
    """Load stratified MMLU test (10 items x 57 subjects = 570 items) + 3 worked dev exemplars."""
    test_ds = load_dataset("cais/mmlu", "all", split="test")
    assert isinstance(test_ds, Dataset)
    letters = ("A", "B", "C", "D")
    by_subject: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(test_ds):
        by_subject[str(row["subject"])].append((idx, dict(row)))

    subjects = sorted(by_subject.keys())
    if len(subjects) != 57:
        raise RuntimeError(f"Expected 57 MMLU subjects, found {len(subjects)}")

    rng = random.Random(seed)
    items: list[BenchmarkItem] = []
    for subj in subjects:
        pool = list(by_subject[subj])
        rng.shuffle(pool)
        for idx, row in pool[:items_per_subject]:
            q_body = _format_mmlu_question(str(row["question"]), list(row["choices"]), subj)
            y_true = letters[int(row["answer"])]
            items.append(
                BenchmarkItem(
                    item_id=f"mmlu_{subj}_{idx}",
                    tier="control",
                    benchmark="mmlu",
                    subtask=subj,
                    answer_type="mcq_letter",
                    question_body=q_body,
                    y_true=y_true,
                    valid_choices=letters,
                    mmlu_subject=subj,
                )
            )

    dev_ds = load_dataset("cais/mmlu", "all", split="dev")
    assert isinstance(dev_ds, Dataset)
    dev_lookup: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
    for d_idx, row in enumerate(dev_ds):
        key = (str(row["subject"]), str(row["question"]).strip())
        if key not in dev_lookup:
            dev_lookup[key] = (d_idx, dict(row))

    exemplars: list[WorkedExemplar] = []
    for subj, question_text, expected_letter, worked_cot in _MMLU_EXEMPLAR_SPECS:
        found = dev_lookup.get((subj, question_text))
        if found is None:
            raise RuntimeError(
                f"MMLU dev exemplar not found: subject={subj!r}, question={question_text!r}"
            )
        d_idx, row = found
        choices = list(row["choices"])
        q_body = _format_mmlu_question(str(row["question"]), choices, subj)
        y_true = letters[int(row["answer"])]
        if y_true != expected_letter:
            raise RuntimeError(
                f"MMLU exemplar ({subj!r}) label mismatch: {y_true!r} != {expected_letter!r}"
            )
        exemplars.append(
            WorkedExemplar(
                question_body=q_body,
                cot=worked_cot,
                y_true=y_true,
                source_id=f"mmlu_dev_{subj}_{d_idx}",
            )
        )
    return items, exemplars
