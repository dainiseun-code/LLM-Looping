# Constraints — LLM-Looping

Last reviewed: 2026-12-10

> **Contract:** Every check below blocks on failure. Do not weaken thresholds, silence checkers, or edit `docs/decisions.md` to make a change pass.

## Floor (Diff-Scoped Guard — Always Enforced)

Checked by `.venv/bin/python scripts/floor_guard.py --base main` (diff against merge-base plus untracked files; exits `0` clean, `1` violation, `2` guard error):

- **No new suppression comments:** `# type: ignore`, `# noqa`, `# pragma: no cover`, `# nosec`, `gitleaks:allow` in Python files.
- **No weakened tests:** No new `@pytest.mark.skip`, `pytest.skip`, or `@pytest.mark.xfail`; no deleted test files; no removed `assert` statements in modified test files.
- **No newly added `raise NotImplementedError` in `src/`:** Use `typing.Protocol` or `abc.abstractmethod` for interfaces. Pre-existing M2–M5 skeleton stubs are already in `main`; each milestone's required `pytest` smoke suite (below) enforces real implementation rather than `pass` / `return None` replacements.
- **No secrets in added lines or untracked files:** Scans code and notebook JSONs (including saved cell outputs) for HF, GitHub, Google, OpenAI/Anthropic, and private-key patterns; prints only `file:line` and pattern name (never the matched text).
- **No unauthorized edits to `docs/decisions.md`:** Per `AGENTS.md`, `docs/decisions.md` is change-controlled and edited only on explicit user approval.
- **No silent weakening of `CONSTRAINTS.md`:** Removed rules, loosened numeric thresholds, or unapproved exception rows fail the guard.

## Enforced Local Gates (All Blocking)

| Dimension | Rule | Checked by | Runs at | Budget |
| :--- | :--- | :--- | :--- | :--- |
| **Format** | Zero formatting diffs | `.venv/bin/ruff format --check .` | every edit | ≤ 5s |
| **Lint** *(external)* | Zero `E/F/I/UP/B/SIM` errors | `.venv/bin/ruff check .` | every edit | ≤ 5s |
| **Types** *(external)* | Zero `mypy` errors (`disallow_untyped_defs`) | `.venv/bin/mypy src scripts tests` | every edit / task end | ≤ 5s |
| **Floor & Secrets** | Zero floor, secret, or `decisions.md` violations | `.venv/bin/python scripts/floor_guard.py --base main` | every edit / review | ≤ 5s |
| **Unit & CPU `fp32` Smoke Suite** | `100%` pass, `0` skipped | `.venv/bin/pytest -q` | task end | ≤ 90s |

*Packaging rule:* Build Colab source tarballs strictly via `git archive --format=tar.gz HEAD` so untracked local files (e.g., `.gdrive_ids.json`, `study/`, credentials) can never be uploaded to Google Drive.

## Milestone Numerical & Scientific Invariants (M2–M5)

Every M2–M5 module must ship with fast CPU `fp32` tiny-config tests (never loading real 1B weights locally) before its milestone closes. All filtering and evaluation must remain 100% programmatic, preserve strict `(train / val) / test` split separation, and include zero `> V1` scope creep from `docs/decisions.md` §7.

- **Milestone 2 (`cot_gen.py`, `neutral_match.py`, `scripts/audit_splits.py`):**
  - `tests/test_cot_gen.py`: BoardgameQA label + gold-`proof` `Rule/Fact` citation check, within-item wrong-label and swapped-rule false-pass validation, depth-3 retry gating, `160` per-`(depth, subset, label)` cap, `"unknown"` cap `min(160, ceil(0.5 * (proved + disproved)))` (never below parity), and TabFact `≤ 3` per `table_id` + `3,000`/class + total `≤ BoardgameQA`.
  - `tests/test_neutral_match.py`: FineWeb-Edu `(P_j + C_j)` exact length matching, first `P_j` tokens masked `-100`, exact supervised-token parity with Stage 2 CoT train set, and 13-gram test decontamination check.
  - **Split isolation:** `0` overlap across `train` / `val` / `test` (`item_id`, `question_body`, `table_id`, and logged Stage 1 validation exemplar IDs) verified by tests and `scripts/audit_splits.py` (`splitlint`).
- **Milestone 3 (`looped_olmo2.py`, `kv_cache.py`, `probes.py`):**
  - `tests/test_looped_olmo2.py` (tiny dummy `Olmo2Config`, explicit `fp32` CPU): step-0 identity vs unmodified `Olmo2ForCausalLM` across $k \in \{1, 2, 3, 4\}$ (`max_abs_diff < 1e-6`), 2-step stabilizer wake-up (step 1: $\nabla_a \neq 0$, $\nabla_\beta = 0$, $\nabla_{\text{step\_emb}} = 0$; step 2 after updating $a$: $\nabla_\beta \neq 0$, $\nabla_{\text{step\_emb}} \neq 0$), unbounded $\alpha = \tanh(a)$ (no `[0, 1]` clamp), and probe finiteness/schema.
  - `tests/test_kv_cache.py` (tiny dummy `Olmo2Config`, explicit `fp32` CPU): per-`(layer, loop_step)` autoregressive KV-cache decoding matches full-sequence recomputation (`max_abs_diff < 1e-5`) for $k \in \{1, 2, 3, 4\}$.
- **Milestone 4 (`trainer.py`, `checkpointing.py`):**
  - `tests/test_trainer_and_checkpointing.py` (tiny dummy `Olmo2Config`, CPU): 3-group optimizer peak LRs (`2e-3` gate `a`, `5e-4` `β`/`step_emb`, `2e-5` backbone; `0.0` weight decay on norms, biases, and stabilizers), completion-only `-100` loss masking, uniform micro-batch $k \in \{1, 2, 3\}$ sampling, `train_metrics.jsonl` stabilizer logging (`|α|`, `|β|`, `‖step_emb‖/‖h‖`), and exact checkpoint save/resume parity.
- **Milestone 5 (`looped_backend.py`, `scripts/analyze_evals.py`):**
  - `tests/test_looped_backend.py` (tiny dummy `Olmo2Config`, CPU): greedy decoding matches `model.generate` at $k = 1$, stop-string + dynamic eviction parity across batch sizes, canonical `EVAL_PREDICTIONS_SCHEMA`, and deterministic IUT stratified paired-bootstrap unit test.

## Exceptions

| ID | Rule | Path | Reason | Owner | Expires |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *(none)* | — | — | — | — | — |
