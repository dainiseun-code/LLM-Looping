# Progress & Resume Log — LLM-Looping

> **Purpose:** Persistent, step-by-step action log so work can resume seamlessly across sessions or usage-limit interruptions. Updated at every step boundary.

## Current State
- **Active Milestone:** Milestone 1 — Local Build Complete; Ready for Colab Stage 1 Baseline Sweep
- **Next Exact Action:** Open `llm-looping/notebooks/01_baseline_eval_colab.ipynb` on Google Colab (`A100` for `M1 13B-Instruct 0shot_chat`; `L4` for `7B-Instruct 0shot_chat` + `M2 1B 3shot & 0shot`), record live Colab CU/hr rates, inspect the `M2 << 7B << M1` headroom staircase, and freeze the final 4 `BBH` subtasks before Milestone 2.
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

## Milestone 1 Verified Audit Summary (`6,561` Frozen Candidate Items)
- **OLMo-2 Configs Verified:** `OLMo-2-0425-1B` confirmed `max_position_embeddings=4096`, `num_hidden_layers=16`, `hidden_size=2048`, `vocab_size=100352` (shared with `7B-Instruct` and `13B-Instruct`).
- **BoardgameQA 15-Subset Invariant Verified (`Plan Review.md` §9.2):** All `15` subsets (`1,000` train / `500` valid / `1,000` test each) map to a single depth (`2` depth-1, `11` depth-2, `2` depth-3), carry gold `proof` + `label` + official `Rule<k>:` IDs (`Binary-*` subsets have 2 labels, others have 3). Stratified `500`-item test split matches the `15`-subset training mix (`68` depth-1, `364` depth-2, `68` depth-3).
- **Prompt Length Audit (`max_new_tokens=768`, `max_context=4096`, `0` overflows across all 6 benchmarks):**
  - `boardgameqa`: `n=500`, locked `3shot`, `max_0shot=1044`, `max_3shot=1709` (`overflow=0`)
  - `tabfact`: `n=1000` (`test-complex`, 500/500, `≤2/table_id`), locked `3shot`, `max_0shot=1877`, `max_3shot=2408` (`overflow=0`)
  - `bbh`: `n=2000` (8 candidate subtasks × 250), locked `3shot`, `max_0shot=233`, `max_3shot=957` (`overflow=0`)
  - `arc_challenge`: `n=1172` (labels normalized `1..5 -> A..E`), locked `3shot`, `max_0shot=201`, `max_3shot=402` (`overflow=0`)
  - `gsm8k`: `n=1319`, locked `3shot`, `max_0shot=198`, `max_3shot=425` (`overflow=0`)
  - `mmlu`: `n=570` (`10 × 57` subjects), locked `3shot`, `max_0shot=956`, `max_3shot=1212` (`overflow=0`)

## Uploaded Google Drive Artifacts (`llm-looping/`)
- `data/stage1_candidates/stage1_candidate_items.parquet`: `1xorD0NgOvOVPz9lTEI9MEm41_Sn9zZ20`
- `data/stage1_candidates/stage1_prompt_length_audit.json`: `1UyB510gCVIe37VMrNbBoF7bKSp2Q684K`
- `notebooks/01_baseline_eval_colab.ipynb`: `1u8O5J-dSZA0X5l18GAmZPmsssNK9SYN_`
- `llm-looping-src.tar.gz`: uploaded to `llm-looping/` root (`1YlEx5Aw_54RYW-wNEhIkWSK7GAItWprs`)

## Chronological Action Log
- **2026-12-09 16:16 MST — Step 0:** Initialized `docs/progress-log.md` and added pointer to `AGENTS.md`.
- **2026-12-09 16:19 MST — Step 1:** Created full 13-folder Google Drive `llm-looping/` directory tree and saved folder IDs to `.gdrive_ids.json`.
- **2026-12-09 16:20 MST — Step 2:** Created `.python-version` (`3.12`), `.gitignore`, `pyproject.toml`, and M2–M5 stubs; ran `uv sync --extra dev` (61 packages installed).
- **2026-12-09 16:23 MST — Step 3:** Implemented Milestone 1 modules (`config.py`, `prompts.py`, `parsing.py`, `benchmarks.py`, `vllm_backend.py`, `runner.py`, `cli.py`), `tests/test_prompts_and_parsing.py`, `scripts/measure_milestone1_prompts.py`, and `notebooks/01_baseline_eval_colab.ipynb`.
- **2026-12-09 16:58 MST — Step 4:** Ran `scripts/measure_milestone1_prompts.py` across all 6 real datasets & OLMo-2 tokenizers (`6,561` candidate items, `0` context overflows, all locked at `3shot`). Packaged `llm-looping-src.tar.gz` and uploaded Parquet, audit JSON, tarball, and Colab notebook to Google Drive.
- **2026-12-09 16:59 MST — Step 5:** Passed `ruff format --check`, `ruff check`, `mypy src scripts tests` (`0` issues across 22 files), and `pytest` (`20 passed`); committed Milestone 1 cleanly in `jj`.
