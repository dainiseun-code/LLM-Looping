# Progress & Resume Log — LLM-Looping

> **Purpose:** Persistent, step-by-step action log so work can resume seamlessly across sessions or usage-limit interruptions. Updated at every step boundary.

## Current State
- **Active Milestone:** Post-L4 Stage 1 fixes merged (`fix/m1-prompt-and-parser` → `main`), artifacts regenerated at `max_new_tokens=1024`, and Drive synced — **ready for Colab Option B run** (`1B` `BoardgameQA` refresh → full `7B` → full `M1 13B` on A100); **Milestone 3 (`LoopedOLMo2` + `PerLoopKVCache` + `probes.py`) Complete & Verified Locally**
- **Next Exact Action (Resume Here in Any New Chat):**
  1. Run `notebooks/01_baseline_eval_colab.ipynb` (Option B) on **Colab A100** (or L4 for `1B BGQA` + `7B`, then A100 for `M1 13B`):
     - Archives pre-fix `768`-token shards once to `results/stage1_shards_pre_fix_768/`.
     - Refreshes `boardgameqa` (`500` items) on `M2 1B` (`fewshot` + `0shot`), runs fresh full `7B-Instruct` (`6,561` items at `1024` tokens), runs full `M1 13B-Instruct` (`6,561` items at `1024` tokens), merges all 4 shards, and prints the 8-subtask `BBH` headroom staircase.
  2. Inspect the completed 4-shard `stage1_baseline_predictions.parquet` (`M2 << 7B << M1`), verify `BoardgameQA` / `TabFact` parse-failure rates and Depth-3 truncation dropped cleanly, and lock the final 4 `BBH` subtasks.
  3. Proceed to **Milestone 2** on `feat/m2-stage2-data` (`cot_gen.py`, `neutral_match.py`, `scripts/audit_splits.py` wired to `splitlint`, `02_cot_distill_colab.ipynb`) or **Milestone 4** on `feat/m4-trainer` (`trainer.py`, `checkpointing.py`, `03_train_models_colab.ipynb`).
- **Environment Facts:**
  - Repo root: `/Users/dainiseun/Downloads/coding/LLM-Looping`
  - VCS: `jj` (always pass `--no-pager`)
  - Python: `3.12.12` via `uv` (`.venv/` synced with `torch 2.14.0`, `transformers 5.25.1`, `datasets 5.2.0`, `polars 2.2.0`, `pyarrow 26.0.1`, `pytest`, `ruff`, `mypy`)
  - Local dataset cache: `~/.cache/llm_looping/` (`BoardgameQA.zip` extracted, `TabFact complex_ids.json`, `BBH` 8 official 3-shot CoT prompts) + `~/.cache/huggingface/` (OLMo-2 tokenizers/configs — **no weights** — plus `TabFact`, `BBH`, `ARC-Challenge`, `GSM8K`, `MMLU`)
  - Local gitignored Drive IDs manifest: `.gdrive_ids.json` (root `llm-looping` ID: `1YlEx5Aw_54RYW-wNEhIkWSK7GAItWprs`)
  - Local gitignored Stage 1 artifacts: `artifacts/stage1_candidates/`

## Milestone 1 Checklist
- [x] **Step 0:** Create `docs/progress-log.md` and add pointer in `AGENTS.md`
- [x] **Step 1:** Initialize Google Drive `llm-looping/` directory tree (`data/`, `checkpoints/`, `logs/`, `results/`, `notebooks/`)
- [x] **Step 2:** Scaffold repo (`.python-version`, `.gitignore`, `pyproject.toml`, M2–M5 stubs) and run `uv sync --extra dev`
- [x] **Step 3:** Implement Milestone 1 core modules (`config.py`, `benchmarks.py`, `prompts.py`, `parsing.py`, `vllm_backend.py`, `runner.py`, `cli.py`) & unit tests (`tests/test_prompts_and_parsing.py`)
- [x] **Step 4:** Run real dataset + OLMo-2 tokenizer prompt-length audit (`scripts/measure_milestone1_prompts.py`), build `notebooks/01_baseline_eval_colab.ipynb`, and upload artifacts + source tarball + notebook to Google Drive
- [x] **Step 5:** Pass final `ruff`, `mypy`, `pytest` gates and commit cleanly in `jj`
- [x] **Step 6 (Pre-Colab Audit & Hardening + `CONSTRAINTS.md`):** Rewrite worked 3-shot CoTs (`TabFact`/`ARC`/`MMLU`), pin `maveriq/bigbenchhard@a493490a`, add BBH format cues & `table_id`/`valid_choices`/exemplar provenance, harden strict parser (`0shot_chat` non-truncation, uppercase per-item MCQ, `=` numeric rule, `-0`→`0`, parse-failure reporting), isolate Colab CLI subprocess runs & per-run Parquet sharding, add slim `CONSTRAINTS.md` + `scripts/floor_guard.py`, rebuild `git archive` tarball, and re-upload Drive artifacts

## Milestone 3 Checklist (Local `fp32` Verification Complete)
- [x] **Slice 1:** Implement `PerLoopKVCache` (`src/llm_looping/models/kv_cache.py`) & `LoopedOLMo2` (`src/llm_looping/models/looped_olmo2.py`: `4/8/4` partition, Pass 1 identity, `tanh(a)` gate, `β ⊙ e` anchor, single shared `step_emb`, per-loop gradient checkpointing, checkpoint save/load) + `tests/test_looped_olmo2.py` & `tests/test_kv_cache.py`
- [x] **Slice 2:** Implement single-pass mechanistic activation probes (`src/llm_looping/models/probes.py`, `LOOP_PROBES_SCHEMA` in `config.py`) + `tests/test_probes.py` (`65 passed` in `4.67s`, all 5 `CONSTRAINTS.md` gates green)

## Milestone 1 Verified Audit Summary (`6,561` Frozen Candidate Items)
- **OLMo-2 Configs Verified:** `OLMo-2-0425-1B` confirmed `max_position_embeddings=4096`, `num_hidden_layers=16`, `hidden_size=2048`, `vocab_size=100352` (shared with `7B-Instruct` and `13B-Instruct`, all `add_bos_token=False`).
- **Dataset Provenance Verified:** `maveriq/bigbenchhard@a493490a030bfe06c7baa2db022263afbfa04cfb` (`data_dir=<subtask>`, `split="train"`, no silent fallback; verified 100% row-for-row identical to upstream `suzgunmirac/BIG-Bench-Hard`); `wenhu/tab_fact@refs/convert/parquet`; exact validation/dev exemplar IDs and TabFact `table_id`s logged in `stage1_prompt_length_audit.json`.
- **BoardgameQA 15-Subset Invariant Verified (`Plan Review.md` §9.2):** All `15` subsets (`1,000` train / `500` valid / `1,000` test each = `37,500` rows checked exhaustively) carry structured `facts`, `rules`, gold `proof`, and valid `label` (`Binary-*` 2-label, others 3-label; `0` cross-split overlaps). Stratified `500`-item test split matches the `15`-subset training mix (`68` depth-1, `364` depth-2, `68` depth-3).
- **Prompt Length Audit (`max_new_tokens=1024`, `max_context=4096`, `0` overflows across all 6 benchmarks):**
  - `boardgameqa`: `n=500`, locked `3shot`, `max_0shot=1058`, `max_3shot=1753` (`overflow=0`)
  - `tabfact`: `n=1000` (`test-complex`, 500/500, `≤2/table_id`, `659` unique tables, `table_id` preserved), locked `3shot` (3 distinct validation tables with worked CoTs), `max_0shot=1877`, `max_3shot=2531` (`overflow=0`)
  - `bbh`: `n=2000` (8 candidate subtasks × 250, format cues + `web_of_lies` deduped), locked `3shot`, `max_0shot=239`, `max_3shot=989` (`overflow=0`)
  - `arc_challenge`: `n=1172` (labels normalized `1..5 -> A..E`, per-item `valid_choices`), locked `3shot` (worked science CoTs), `max_0shot=201`, `max_3shot=515` (`overflow=0`)
  - `gsm8k`: `n=1319`, locked `3shot`, `max_0shot=198`, `max_3shot=425` (`overflow=0`)
  - `mmlu`: `n=570` (`10 × 57` subjects), locked `3shot` (worked domain CoTs), `max_0shot=956`, `max_3shot=1334` (`overflow=0`)

## Uploaded Google Drive Artifacts (`llm-looping/`)
- `data/stage1_candidates/stage1_candidate_items.parquet`: `1xorD0NgOvOVPz9lTEI9MEm41_Sn9zZ20`
- `data/stage1_candidates/stage1_prompt_length_audit.json`: `1UyB510gCVIe37VMrNbBoF7bKSp2Q684K`
- `notebooks/01_baseline_eval_colab.ipynb`: `1u8O5J-dSZA0X5l18GAmZPmsssNK9SYN_`
- `llm-looping-src.tar.gz`: `1TTpJCdl1rjTSXtIpRCcvWmb9lCcFbSie` (built via `git archive HEAD`)

## Chronological Action Log
- **2026-12-09 16:16 MST — Step 0:** Initialized `docs/progress-log.md` and added pointer to `AGENTS.md`.
- **2026-12-09 16:19 MST — Step 1:** Created full 13-folder Google Drive `llm-looping/` directory tree and saved folder IDs to `.gdrive_ids.json`.
- **2026-12-09 16:20 MST — Step 2:** Created `.python-version` (`3.12`), `.gitignore`, `pyproject.toml`, and M2–M5 stubs; ran `uv sync --extra dev` (61 packages installed).
- **2026-12-09 16:23 MST — Step 3:** Implemented Milestone 1 modules (`config.py`, `prompts.py`, `parsing.py`, `benchmarks.py`, `vllm_backend.py`, `runner.py`, `cli.py`), `tests/test_prompts_and_parsing.py`, `scripts/measure_milestone1_prompts.py`, and `notebooks/01_baseline_eval_colab.ipynb`.
- **2026-12-09 16:58 MST — Step 4:** Ran `scripts/measure_milestone1_prompts.py` across all 6 real datasets & OLMo-2 tokenizers (`6,561` candidate items, `0` context overflows, all locked at `3shot`). Packaged `llm-looping-src.tar.gz` and uploaded Parquet, audit JSON, tarball, and Colab notebook to Google Drive.
- **2026-12-09 16:59 MST — Step 5:** Passed `ruff format --check`, `ruff check`, `mypy src scripts tests` (`0` issues across 22 files), and `pytest` (`20 passed`); committed Milestone 1 cleanly in `jj`.
- **2026-12-10 12:55 MST — Step 6:** Completed Pre-Colab audit fixes (grounded 3-shot worked CoTs for TabFact/ARC/MMLU, pinned `maveriq/bigbenchhard@a493490a`, BBH format cues & `web_of_lies` dedup, strict parser + `0shot_chat` non-truncation + per-item `valid_choices` + parse-failure reporting, per-run Parquet sharding & `item_id`-set resume, isolated Colab CLI subprocesses + `nvidia-smi` GPU check, `table_id`/exemplar provenance), added slim `CONSTRAINTS.md` + `scripts/floor_guard.py`, passed all 5 local gates (`53 passed`), rebuilt `llm-looping-src.tar.gz` via `git archive HEAD`, and updated all 4 Google Drive artifacts.
- **2026-12-10 14:15 MST — Milestone 3 Complete (Local CPU `fp32`):** Implemented `PerLoopKVCache` (`kv_cache.py`), `LoopedOLMo2` (`looped_olmo2.py`), and `run_loop_probes` (`probes.py` + `LOOP_PROBES_SCHEMA`) in two verified slices. Passed all 5 `CONSTRAINTS.md` gates (`65 passed` in `4.67s`): step-0 identity `< 1e-6` across `k=1..4`, 2-step stabilizer gradient wake-up, unbounded signed `tanh(a)`, per-loop gradient checkpointing parity, `k=5,6` extrapolation, per-`(layer, loop_step)` KV-cache parity `< 1e-5` (including left-padded batches + `batch_select_indices` eviction), and single-pass early-exit probe parity `< 1e-6`.
- **2026-12-10 14:23 MST — Live L4 Mid-Run Check (`7B-Instruct` @ `3,573/6,561`):** Verified `arc_challenge` (`75.34%`, `2.65%` fail) and all 8 `bbh` subtasks (`41.90%`, `4.00%` fail), and caught `71.82%` parse fail on `boardgameqa` (`401/500`) plus `_FINAL_ANSWER_RE` newline swallow on `ARC`. Recorded the one-pass post-L4 fix checklist in `Current State` before running `M1 (13B)` on A100.
- **2026-12-10 16:30 MST — Completed L4 Audit & Post-L4 Stage 1 Fixes (Option B, `max_new_tokens=1024`):** Inspected all `19,683` finished L4 rows (`7B` + `M2 3-shot` + `M2 0-shot`); additionally caught `80/85` `ANSWER`-echo fails on `7B TabFact`, `47.1%` Depth-3 / `11.0%` Depth-2 verbosity cutoffs on `7B BoardgameQA`, and `61/500` `"and the answer is 'no'/'yes'"` early stops on `M2 1B 3-shot BoardgameQA`. Applied user-approved narrow `768 → 1024` edit to `docs/decisions.md`, implemented all prompt/exemplar/parser/CLI/notebook Option B fixes on `fix/m1-prompt-and-parser` (`79 passed`, `ruff`/`mypy` clean), merged to `main`, regenerated `stage1_candidate_items.parquet` (`6,561` items, all `3shot`, `0` overflows at `1024`), rebuilt `git archive` tarball, and synced all 4 Stage 1 files on Google Drive.
