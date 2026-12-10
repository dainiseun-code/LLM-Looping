#!/usr/bin/env python3
"""Diff-scoped floor, secret, and constraint-weakening guard for LLM-Looping.

Contract:
- Inspects `git diff --unified=0 <merge-base> --` plus untracked non-ignored files.
- Exit codes: 0 = clean, 1 = violation(s) found, 2 = guard could not run.
- Redaction: never prints matched line text (only rule name and file:line).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

SELF_RELPATH = "scripts/floor_guard.py"

_SUPPRESSION_RE = re.compile(
    r"#\s*noqa\b|#\s*type:\s*ignore\b|#\s*pragma:\s*no\s*cover\b|#\s*nosec\b|gitleaks:allow"
)
_SKIP_RE = re.compile(r"@pytest\.mark\.(?:skip|skipif|xfail)\b|\bpytest\.(?:skip|xfail)\(")
_NOT_IMPL_RE = re.compile(r"\braise\s+NotImplementedError\b")
_ASSERT_RE = re.compile(r"\bassert\b")

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hf-token", re.compile(r"hf_[A-Za-z0-9]{30,}")),
    ("github-token", re.compile(r"gh[pousr]_[A-Za-z0-9]{36}")),
    ("github-pat", re.compile(r"github_pat_")),
    ("google-api-key", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
    ("sk-api-key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)")
_EXCEPTION_ROW_RE = re.compile(r"^\|\s*(W|E)\d+\s*\|")
_MIN_BEFORE_RE = re.compile(r"(>=|>|≥|at least|minimum|\bmin\b|no less than|not fall|not drop)\s*$")
_MAX_BEFORE_RE = re.compile(
    r"(<=|<|≤|at most|maximum|\bmax\b|no more than|under|below|not grow|not exceed)\s*$"
)
_MIN_AFTER_RE = re.compile(r"^\s*\S*\s*(?:\|\s*)?(or more|or higher|must not fall|must not drop)")
_MAX_AFTER_RE = re.compile(r"^\s*\S*\s*(?:\|\s*)?(or less|or lower|must not grow|must not exceed)")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


@dataclass(frozen=True)
class DiffLine:
    file: str
    old_path: str
    line: int
    text: str


@dataclass(frozen=True)
class Finding:
    rule: str
    where: str


def _bail(msg: str) -> NoReturn:
    print(f"floor-guard: {msg}", file=sys.stderr)
    raise SystemExit(2)


def _git(args: list[str], *, allow_diff_exit: bool = False) -> str | None:
    proc = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return proc.stdout
    if allow_diff_exit and proc.returncode == 1:
        return proc.stdout
    return None


def _is_test_file(path: str) -> bool:
    name = Path(path).name
    return name.startswith("test_") or name.endswith("_test.py") or path.startswith("tests/")


def _is_python_file(path: str) -> bool:
    return path.endswith(".py")


def _is_constraints_file(path: str) -> bool:
    return Path(path).name == "CONSTRAINTS.md"


def _clean_diff_path(raw: str) -> str:
    cleaned = raw.rstrip("\t")
    if cleaned.startswith(("a/", "b/")):
        return cleaned[2:]
    return cleaned


def _parse_diff(diff_text: str) -> tuple[list[DiffLine], list[DiffLine], list[str]]:
    added: list[DiffLine] = []
    removed: list[DiffLine] = []
    deleted: list[str] = []

    cur_file = ""
    old_file = ""
    in_header = False
    old_line = 0
    new_line = 0

    for line in diff_text.splitlines():
        if line.startswith("diff "):
            in_header = True
        elif line.startswith("@@"):
            in_header = False
            m = _HUNK_RE.match(line)
            if m:
                old_line = int(m.group(1))
                new_line = int(m.group(2))
        elif in_header:
            if line.startswith("--- "):
                old_file = _clean_diff_path(line[4:])
            elif line.startswith("+++ "):
                new_file = _clean_diff_path(line[4:])
                cur_file = old_file if new_file == "/dev/null" else new_file
                if new_file == "/dev/null":
                    deleted.append(cur_file)
        elif line.startswith("+"):
            added.append(DiffLine(file=cur_file, old_path=old_file, line=new_line, text=line[1:]))
            new_line += 1
        elif line.startswith("-"):
            removed.append(DiffLine(file=cur_file, old_path=old_file, line=old_line, text=line[1:]))
            old_line += 1
        elif line.startswith(" "):
            old_line += 1
            new_line += 1

    return added, removed, deleted


def _rule_key(text: str) -> str | None:
    s = text.strip()
    if s.startswith("|"):
        cells = [c.strip() for c in s.split("|") if c.strip()]
        if not cells or all(set(c) <= {"-", ":"} for c in cells):
            return None
        return cells[0]
    if s.startswith(("- ", "* ")):
        return s[2:].split(":", maxsplit=1)[0].strip()
    return None


def _extract_thresholds(text: str) -> list[tuple[float, str | None]]:
    out: list[tuple[float, str | None]] = []
    for m in _NUM_RE.finditer(text):
        before = text[max(0, m.start() - 24) : m.start()].lower()
        after = text[m.end() : m.end() + 40].lower()
        direction: str | None = None
        if _MIN_BEFORE_RE.search(before) or _MIN_AFTER_RE.search(after):
            direction = "min"
        elif _MAX_BEFORE_RE.search(before) or _MAX_AFTER_RE.search(after):
            direction = "max"
        out.append((float(m.group(0)), direction))
    return out


def _check_constraints_weakening(
    added: list[DiffLine],
    removed: list[DiffLine],
    findings: list[Finding],
) -> None:
    removed_rules = [
        line for line in removed if _is_constraints_file(line.file) and _rule_key(line.text)
    ]
    added_rules = [
        line for line in added if _is_constraints_file(line.file) and _rule_key(line.text)
    ]

    for r in removed_rules:
        r_key = _rule_key(r.text)
        match = next((a for a in added_rules if _rule_key(a.text) == r_key), None)
        if match is None:
            if not _EXCEPTION_ROW_RE.match(r.text.strip()):
                findings.append(Finding("rule-removed", f"{r.old_path}:{r.line} (removed)"))
            continue

        before = _extract_thresholds(r.text)
        after = _extract_thresholds(match.text)
        verdict: str | None = None
        for direction in ("min", "max", None):
            was = [n for (n, d) in before if d == direction]
            now = [n for (n, d) in after if d == direction]
            for idx, b_val in enumerate(was):
                if verdict:
                    break
                if idx >= len(now):
                    verdict = "threshold-removed"
                elif now[idx] == b_val:
                    continue
                elif (direction == "min" and now[idx] < b_val) or (
                    direction == "max" and now[idx] > b_val
                ):
                    verdict = "threshold-loosened"
                elif direction is None:
                    verdict = "threshold-changed"
        if verdict:
            findings.append(
                Finding(verdict, f"{r.old_path}:{r.line} (removed) -> {match.file}:{match.line}")
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diff-scoped CONSTRAINTS.md floor guard.")
    parser.add_argument("--base", default="main", help="Git ref to compute merge-base against.")
    args = parser.parse_args(argv)

    top = _git(["rev-parse", "--show-toplevel"])
    if not top or not top.strip():
        _bail("not inside a git work tree")
    os.chdir(top.strip())

    merge_base = _git(["merge-base", args.base, "HEAD"])
    if not merge_base or not merge_base.strip():
        _bail(f"no merge base against {args.base!r}")
    base_sha = merge_base.strip()

    tracked = _git(["diff", "--unified=0", base_sha, "--"])
    if tracked is None:
        _bail(f"could not diff against {base_sha}")

    untracked_raw = _git(["ls-files", "--others", "--exclude-standard"])
    if untracked_raw is None:
        _bail("could not list untracked files")

    untracked_diffs: list[str] = []
    for rel_path in [f for f in untracked_raw.splitlines() if f.strip()]:
        d = _git(["diff", "--no-index", "--unified=0", "/dev/null", rel_path], allow_diff_exit=True)
        if d is None:
            _bail(f"could not diff untracked file {rel_path}")
        untracked_diffs.append(d)

    full_diff = tracked + "\n" + "\n".join(untracked_diffs)
    added, removed, deleted = _parse_diff(full_diff)

    findings: list[Finding] = []
    deleted_set = set(deleted)

    # 1. Unauthorized edits to docs/decisions.md
    touched_decisions = (
        any(line.file == "docs/decisions.md" for line in added)
        or any(line.old_path == "docs/decisions.md" for line in removed)
        or "docs/decisions.md" in deleted_set
    )
    if touched_decisions:
        findings.append(Finding("decisions-md-modified", "docs/decisions.md"))

    # 2. Scan added lines (code rules + redacted secret rules + new CONSTRAINTS exceptions)
    for line in added:
        if line.file == SELF_RELPATH:
            continue

        # Secret scan across all added lines & untracked files (including notebook JSONs)
        for pat_name, pat_re in _SECRET_PATTERNS:
            if pat_re.search(line.text):
                findings.append(Finding(f"secret:{pat_name}", f"{line.file}:{line.line}"))

        if _is_constraints_file(line.file) and _EXCEPTION_ROW_RE.match(line.text.strip()):
            findings.append(Finding("new-exception", f"{line.file}:{line.line}"))

        if not _is_python_file(line.file):
            continue

        if _SUPPRESSION_RE.search(line.text):
            findings.append(Finding("silenced-checker", f"{line.file}:{line.line}"))

        if _is_test_file(line.file) and _SKIP_RE.search(line.text):
            findings.append(Finding("test-made-easier", f"{line.file}:{line.line}"))

        if line.file.startswith("src/") and _NOT_IMPL_RE.search(line.text):
            findings.append(Finding("not-implemented-added", f"{line.file}:{line.line}"))

    # 3. Deleted test files & removed assertions in modified test files
    for path in deleted:
        if _is_test_file(path):
            findings.append(Finding("test-deleted", f"{path} (file deleted)"))
    for line in removed:
        if (
            _is_test_file(line.file)
            and line.file not in deleted_set
            and _ASSERT_RE.search(line.text)
        ):
            findings.append(Finding("assertion-removed", f"{line.old_path}:{line.line} (removed)"))

    # 4. Weakened thresholds or removed rules in CONSTRAINTS.md
    _check_constraints_weakening(added, removed, findings)

    if not findings:
        print("floor-guard: clean")
        return 0

    print(f"floor-guard: {len(findings)} violation(s):", file=sys.stderr)
    for item in findings:
        print(f"  [{item.rule}] {item.where}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
