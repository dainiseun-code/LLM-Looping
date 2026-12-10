"""Verification tests for scripts/floor_guard.py (clean control, violations, redaction, errors)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

FLOOR_GUARD = Path(__file__).resolve().parents[1] / "scripts" / "floor_guard.py"


def _init_temp_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "docs").mkdir()
    (repo / "src" / "mod.py").write_text("def f() -> int:\n    return 1\n", encoding="utf-8")
    (repo / "tests" / "test_mod.py").write_text(
        "def test_f() -> None:\n    assert 1 == 1\n", encoding="utf-8"
    )
    (repo / "docs" / "decisions.md").write_text("# Locked\n", encoding="utf-8")
    (repo / "CONSTRAINTS.md").write_text(
        "| Fast | Budget <= 5s | check | edit |\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    return repo


def _run_guard(repo: Path, base: str = "main") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(FLOOR_GUARD), "--base", base],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )


def test_floor_guard_clean_and_error_exit_codes(tmp_path: Path) -> None:
    repo = _init_temp_repo(tmp_path)
    clean = _run_guard(repo)
    assert clean.returncode == 0
    assert "clean" in clean.stdout

    bad_ref = _run_guard(repo, base="nonexistent-ref")
    assert bad_ref.returncode == 2


def test_floor_guard_catches_violations_and_redacts_secrets(tmp_path: Path) -> None:
    repo = _init_temp_repo(tmp_path)

    # 1. Silenced checker + newly added NotImplementedError
    supp = "# " + "noqa: F401"
    not_impl = "raise " + "NotImplementedError('todo')"
    (repo / "src" / "mod.py").write_text(
        f"import os  {supp}\ndef f() -> int:\n    {not_impl}\n",
        encoding="utf-8",
    )

    # 2. Removed assertion + skip marker in test
    skip_marker = "@pytest.mark." + "skip(reason='lazy')"
    (repo / "tests" / "test_mod.py").write_text(
        f"import pytest\n{skip_marker}\ndef test_f() -> None:\n    pass\n",
        encoding="utf-8",
    )

    # 3. Unauthorized docs/decisions.md edit
    (repo / "docs" / "decisions.md").write_text("# Locked\nchanged\n", encoding="utf-8")

    # 4. Weakened threshold in CONSTRAINTS.md
    (repo / "CONSTRAINTS.md").write_text(
        "| Fast | Budget <= 10s | check | edit |\n", encoding="utf-8"
    )

    # 5. Untracked notebook with a synthetic secret token
    fake_token = "hf_" + "A" * 34
    (repo / "leak.ipynb").write_text(
        '{"cells": [{"outputs": [{"text": "' + fake_token + '"}]}]}\n',
        encoding="utf-8",
    )

    res = _run_guard(repo)
    assert res.returncode == 1
    assert "silenced-checker" in res.stderr
    assert "not-implemented-added" in res.stderr
    assert "test-made-easier" in res.stderr
    assert "assertion-removed" in res.stderr
    assert "decisions-md-modified" in res.stderr
    assert "threshold-loosened" in res.stderr
    assert "secret:hf-token" in res.stderr
    # Redaction invariant: secret value must NEVER appear in guard output
    assert fake_token not in res.stderr
    assert fake_token not in res.stdout
