"""Deterministic benchmark loaders, stratifiers, and non-test worked exemplars."""

from __future__ import annotations

import json
import random
import re
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset

from llm_looping.config import (
    BBH_ALL_CANDIDATES,
    BBH_ANSWER_TYPES,
    BOARDGAMEQA_TEST_SIZE,
    DEFAULT_CACHE_DIR,
    DEFAULT_SEED,
    MMLU_ITEMS_PER_SUBJECT,
    TABFACT_TEST_COMPLEX_SIZE,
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
_CHOICE_NUM_TO_LETTER = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}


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


def _split_rules_preserving_ids(raw: Any) -> list[tuple[int, str]]:
    """Split BoardgameQA rules preserving official `Rule<k>:` numbering aligned with `proof`."""
    if raw is None:
        return []
    if isinstance(raw, list):
        out: list[tuple[int, str]] = []
        for idx, item in enumerate(raw, start=1):
            txt = str(item).strip()
            if not txt:
                continue
            m = re.match(r"^Rule\s*(\d+)\s*:\s*(.+)$", txt, re.IGNORECASE | re.DOTALL)
            if m:
                out.append((int(m.group(1)), m.group(2).strip()))
            else:
                out.append((idx, txt))
        return out
    text = str(raw).strip()
    if not text:
        return []
    chunks = [c.strip() for c in re.split(r"(?=(?:^|\s)Rule\s*\d+\s*:)", text) if c.strip()]
    parsed: list[tuple[int, str]] = []
    for idx, chunk in enumerate(chunks, start=1):
        m = re.match(r"^Rule\s*(\d+)\s*:\s*(.+)$", chunk, re.IGNORECASE | re.DOTALL)
        if m:
            parsed.append((int(m.group(1)), m.group(2).strip()))
        else:
            parsed.append((idx, chunk))
    return parsed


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

    if facts or rules:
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
        lines.append("Determine whether the claim is proved, disproved, or unknown.")
        return "\n".join(lines)

    # Fallback when a record only exposes combined `example` text:
    # parse its standard "A few players are playing... We know..." / "Rule1:" / question sections.
    example = str(record.get("example") or "").strip()
    # Number existing RuleN: / facts deterministically if present
    rule_matches = list(re.finditer(r"(?:^|\n|\s)(Rule\s*\d+\s*:)", example))
    if rule_matches:
        prefix = example[: rule_matches[0].start()].strip()
        rest = example[rule_matches[0].start() :].strip()
        # Separate trailing question sentence
        q_match = re.search(
            r"(Based on the game state and the rules.*|Can we conclude.*|Is the statement.*)$",
            rest,
            re.IGNORECASE | re.DOTALL,
        )
        rules_block = rest[: q_match.start()].strip() if q_match else rest
        query_block = q_match.group(1).strip() if q_match else ""
        fact_clauses = _split_clauses(prefix)
        rule_chunks = [
            c.strip() for c in re.split(r"(?=(?:^|\s)Rule\s*\d+\s*:)", rules_block) if c.strip()
        ]
        lines = ["Facts:"]
        for idx, clause in enumerate(fact_clauses, start=1):
            lines.append(f"Fact {idx}: {clause}")
        lines.append("Rules:")
        for idx, chunk in enumerate(rule_chunks, start=1):
            cleaned = re.sub(r"^Rule\s*\d+\s*:\s*", "", chunk).strip()
            lines.append(f"Rule {idx}: {cleaned}")
        if query_block:
            lines.append(f"Query: {query_block}")
        lines.append("Determine whether the query is proved, disproved, or unknown.")
        return "\n".join(lines)

    return f"{example}\nDetermine whether the query is proved, disproved, or unknown."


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

        # Verify single depth invariant if records carry an explicit depth field
        for split_name, rows in (("train", train_rows), ("valid", valid_rows), ("test", test_rows)):
            for row in rows[:50]:
                if "depth" in row and int(row["depth"]) != depth:
                    raise RuntimeError(
                        f"Subset {name} ({split_name}) has mixed depth: {row['depth']} != {depth}"
                    )
        has_proof = all("proof" in r for r in train_rows[:25])
        has_label = all("label" in r for r in train_rows[:25])
        if not has_proof or not has_label:
            raise RuntimeError(
                f"BoardgameQA subset {name} missing expected keys (proof={has_proof}, "
                f"label={has_label}); sample keys={list(train_rows[0].keys())}"
            )

        summary[name] = {
            "dir": str(sdir),
            "depth": depth,
            "train_count": len(train_rows),
            "valid_count": len(valid_rows),
            "test_count": len(test_rows),
            "sample_keys": sorted(train_rows[0].keys()),
        }
    return summary


def load_boardgameqa_test_and_exemplars(
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    test_size: int = BOARDGAMEQA_TEST_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[list[BenchmarkItem], list[WorkedExemplar]]:
    """Load stratified 500-item BoardgameQA test set (by depth/subset/label) + 3 valid exemplars."""
    subsets_meta = inspect_boardgameqa_subsets(cache_dir)
    rng = random.Random(seed)

    # Group all test records into 45 (depth, subset, label) cells
    cells: dict[tuple[int, str, str], list[BenchmarkItem]] = defaultdict(list)
    valid_candidates: dict[tuple[int, str], list[tuple[int, WorkedExemplar]]] = defaultdict(list)

    for subset_name, meta in sorted(subsets_meta.items()):
        sdir = Path(meta["dir"])
        depth = int(meta["depth"])
        test_rows = _load_json_records(sdir / "test.json")
        for idx, rec in enumerate(test_rows):
            label = canonicalize_answer(str(rec["label"]), "bgqa_tri")
            if not label:
                raise RuntimeError(f"Unparseable BoardgameQA label: {rec['label']!r}")
            item = BenchmarkItem(
                item_id=f"bgqa_{subset_name}_test_{idx}",
                tier="in_domain",
                benchmark="boardgameqa",
                subtask=subset_name,
                answer_type="bgqa_tri",
                question_body=format_boardgameqa_problem(rec),
                y_true=label,
                rule_depth=depth,
                bgqa_subset=subset_name,
                gold_proof=str(rec.get("proof") or ""),
            )
            cells[(depth, subset_name, label)].append(item)

        # Collect compact valid items for 3-shot exemplars (prefer Main subsets)
        if "Main" in subset_name:
            valid_rows = _load_json_records(sdir / "valid.json")
            for rec in valid_rows[:100]:
                label = canonicalize_answer(str(rec["label"]), "bgqa_tri")
                proof = str(rec.get("proof") or "").strip()
                q_body = format_boardgameqa_problem(rec)
                if label and proof:
                    ex = WorkedExemplar(question_body=q_body, cot=proof, y_true=label)
                    valid_candidates[(depth, label)].append((len(q_body) + len(proof), ex))

    # Stratified sample matching the 15-subset training mix (33-34 per subset = 500 total),
    # evenly stratified across labels within each subset (`Binary-*` has 2 labels, others have 3).
    subset_names = sorted(subsets_meta.keys())
    base_per_subset = test_size // len(subset_names)
    rem_subsets = test_size % len(subset_names)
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
        per_lbl = sub_quota // len(sub_labels)
        lbl_rem = sub_quota % len(sub_labels)
        for l_idx, lbl in enumerate(sub_labels):
            pool = list(cells[(depth, sname, lbl)])
            rng.shuffle(pool)
            take = per_lbl + (1 if l_idx < lbl_rem else 0)
            sampled.extend(pool[:take])

    # Pick 3 shortest valid exemplars: (d1, proved), (d2, disproved), (d3, unknown)
    exemplars: list[WorkedExemplar] = []
    for target_pair in ((1, "proved"), (2, "disproved"), (3, "unknown")):
        cands = sorted(valid_candidates[target_pair], key=lambda pair: pair[0])
        if not cands:
            raise RuntimeError(f"No valid BoardgameQA exemplar found for {target_pair}")
        exemplars.append(cands[0][1])

    return sampled, exemplars


def _load_tabfact_split(split: str) -> Dataset:
    """Load TabFact split using Parquet-native revision compatible with datasets>=3.0."""
    ds = load_dataset(
        "wenhu/tab_fact",
        data_dir="tab_fact",
        split=split,
        revision="refs/convert/parquet",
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

    # Build 3 compact worked exemplars from validation split (<= 8 data rows each)
    val_ds = _load_tabfact_split("validation")
    val_short: dict[str, list[tuple[int, dict[str, Any]]]] = {"entailed": [], "refuted": []}
    for row in val_ds:
        label_str = "entailed" if int(row["label"]) == 1 else "refuted"
        q_body, n_rows = _format_tabfact_question(
            str(row.get("table_caption") or ""),
            str(row["table_text"]),
            str(row["statement"]),
        )
        if 2 <= n_rows <= 8:
            val_short[label_str].append((len(q_body), dict(row)))

    val_short["entailed"].sort(key=lambda pair: pair[0])
    val_short["refuted"].sort(key=lambda pair: pair[0])

    exemplar_rows = [
        ("entailed", val_short["entailed"][0][1]),
        ("refuted", val_short["refuted"][0][1]),
        ("entailed", val_short["entailed"][1][1]),
    ]
    exemplars: list[WorkedExemplar] = []
    for label_str, row in exemplar_rows:
        q_body, _ = _format_tabfact_question(
            str(row.get("table_caption") or ""),
            str(row["table_text"]),
            str(row["statement"]),
        )
        stmt = str(row["statement"]).strip()
        if label_str == "entailed":
            cot = (
                f'Check the rows and columns of the table against the statement: "{stmt}". '
                "The values in the table directly match and support the claim, so it is entailed."
            )
        else:
            cot = (
                f'Check the rows and columns of the table against the statement: "{stmt}". '
                "The values in the table contradict the claim, so it is refuted."
            )
        exemplars.append(WorkedExemplar(question_body=q_body, cot=cot, y_true=label_str))

    return sampled, exemplars


def _parse_bbh_cot_prompt_file(text: str, answer_type: str) -> list[WorkedExemplar]:
    """Parse Suzgun et al. BIG-Bench-Hard 3-shot cot-prompts/<task>.txt into WorkedExemplars."""
    # Blocks begin with "\n\nQ: " (after the task header ending with "-----")
    body = text.split("-----", maxsplit=1)[-1].strip()
    raw_blocks = re.split(r"\n\n(?=Q:\s)", body)
    exemplars: list[WorkedExemplar] = []
    for block in raw_blocks:
        if "A:" not in block:
            continue
        q_part, a_part = block.split("\nA:", maxsplit=1)
        question_body = re.sub(r"^Q:\s*", "", q_part.strip()).strip()
        ans_text = a_part.strip()
        ans_text = re.sub(r"^Let's think step by step\.\s*", "", ans_text).strip()
        # Extract the answer after "So the answer is ..."
        m = re.search(r"So the answer is\s+(.+?)\.?\s*$", ans_text, re.IGNORECASE)
        if not m:
            raise RuntimeError(f"Could not parse BBH exemplar answer in block: {ans_text[-120:]!r}")
        raw_ans = m.group(1).strip().rstrip(".")
        y_true = canonicalize_answer(raw_ans, answer_type)
        if not y_true:
            raise RuntimeError(
                f"Could not canonicalize BBH exemplar answer {raw_ans!r} for {answer_type}"
            )
        exemplars.append(WorkedExemplar(question_body=question_body, cot=ans_text, y_true=y_true))
    if len(exemplars) < 3:
        raise RuntimeError(f"Expected 3 BBH exemplars, parsed {len(exemplars)}")
    return exemplars[:3]


def _load_bbh_subtask_dataset(subtask: str) -> Dataset:
    for repo in ("maveriq/bigbenchhard", "lukaemon/bbh"):
        for split in ("train", "test"):
            try:
                ds = load_dataset(repo, subtask, split=split)
                if isinstance(ds, Dataset) and len(ds) > 0:
                    return ds
            except Exception:
                continue
    raise RuntimeError(f"Unable to load BBH subtask {subtask!r} from Hugging Face")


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
        )
        exemplar_questions = {ex.question_body.strip() for ex in exemplars}
        exemplars_by_subtask[subtask] = exemplars

        for idx, row in enumerate(ds):
            q_body = str(row["input"]).strip()
            if q_body in exemplar_questions:
                raise RuntimeError(
                    f"BBH overlap detected between 3-shot exemplar and test: {subtask}"
                )
            y_true = canonicalize_answer(str(row["target"]), answer_type)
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
        items.append(
            BenchmarkItem(
                item_id=f"arc_c_{row['id']}_{idx}",
                tier="near_ood",
                benchmark="arc_challenge",
                subtask="arc_challenge",
                answer_type="mcq_letter",
                question_body=q_body,
                y_true=y_true,
            )
        )

    val_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
    assert isinstance(val_ds, Dataset)
    val_cands: list[tuple[int, str, str, str]] = []
    for row in val_ds:
        q_body, label_map = _format_arc_question(str(row["question"]), row["choices"])
        raw_key = str(row["answerKey"]).strip()
        y_true = label_map.get(raw_key, _CHOICE_NUM_TO_LETTER.get(raw_key, raw_key.upper()))
        choice_texts = dict(
            zip(
                [
                    _CHOICE_NUM_TO_LETTER.get(str(x).strip(), str(x).strip().upper())
                    for x in row["choices"]["label"]
                ],
                row["choices"]["text"],
                strict=True,
            )
        )
        val_cands.append((len(q_body), q_body, y_true, str(choice_texts.get(y_true, ""))))
    val_cands.sort(key=lambda t: t[0])

    exemplars: list[WorkedExemplar] = []
    for _, q_body, y_true, ans_text in val_cands[:3]:
        cot = (
            "Evaluate each option using core science principles. "
            f'Option ({y_true}) — "{ans_text.strip()}" — directly explains the phenomenon.'
        )
        exemplars.append(WorkedExemplar(question_body=q_body, cot=cot, y_true=y_true))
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
    for row in list(train_ds)[:200]:
        parts = str(row["answer"]).split("####")
        cot_raw = _CALC_TAG_RE.sub("", parts[0]).strip()
        y_true = canonicalize_answer(parts[-1].strip(), "numeric")
        q_body = f"{str(row['question']).strip()}\nSolve for the exact numeric answer."
        if y_true and cot_raw:
            ex = WorkedExemplar(question_body=q_body, cot=cot_raw, y_true=y_true)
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
    """Load stratified MMLU test (10 items x 57 subjects = 570 items) + 3 compact dev exemplars."""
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
                    mmlu_subject=subj,
                )
            )

    dev_ds = load_dataset("cais/mmlu", "all", split="dev")
    assert isinstance(dev_ds, Dataset)
    dev_cands: list[tuple[int, WorkedExemplar]] = []
    for row in dev_ds:
        subj = str(row["subject"])
        choices = list(row["choices"])
        q_body = _format_mmlu_question(str(row["question"]), choices, subj)
        ans_idx = int(row["answer"])
        y_true = letters[ans_idx]
        cot = (
            f"Recall the key fact for {subj.replace('_', ' ')}. "
            f'Option ({y_true}) — "{choices[ans_idx].strip()}" — is the correct choice.'
        )
        dev_cands.append(
            (len(q_body), WorkedExemplar(question_body=q_body, cot=cot, y_true=y_true))
        )
    dev_cands.sort(key=lambda pair: pair[0])
    return items, [ex for _, ex in dev_cands[:3]]
