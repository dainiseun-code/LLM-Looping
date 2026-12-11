# Progress & Resume Log — LLM-Looping

> **Purpose:** Persistent, step-by-step action log so work can resume seamlessly across sessions or usage-limit interruptions. Updated at every step boundary.

## Current State
- **Active Milestone:** **Milestone 2 Code Complete & Verified Locally** (`feat/m2-stage2-data` → ready for Modal `H100` Stage 2 `32B` run) + **Milestone 1 Complete & Locked** + **Milestone 3 Complete & Verified Locally**
- **Next Exact Action (Resume Here in Any New Chat):**
  1. **Run Milestone 2 Cloud Stage 2 Generation on Modal `H100` (`~1.5–3h`, `~\$8–\$14` of remaining free credits):**
     - `modal run --detach scripts/modal_stage2_cot.py` (server-side orchestrator runs `M1 32B` chunked CoT distillation on `H100`/`A100-80GB` then CPU `FineWeb-Edu` `(P_j + C_j)` neutral matching on `train` & `val`, committing per chunk to `llm-looping-results`).
     - Download artifacts (`artifacts/stage2_cot/`, `artifacts/stage2_neutral/`), run local `.venv/bin/python scripts/audit_splits.py ...` (`splitlint` + split isolation + 13-gram decontamination → `splitlint_audit.json`), and sync verified Parquets + `splitlint_audit.json` + rebuilt `git archive` tarball to Google Drive.
  2. **Or Milestone 4 on `feat/m4-trainer`:** `trainer.py`, `checkpointing.py`, `03_train_models_colab.ipynb`, `tests/test_trainer_and_checkpointing.py` (builds directly on completed Milestone 3).
- **Measured Cloud Burn Rates:**
  - **Colab L4 (24 GB):** `~3.0 CU/hr` (`6` CUs for 2h full `7B` + `1B BGQA` refresh). All remaining L4 work (pilot + Stage 4 Seeds 42 & 137 + Stage 5 PyTorch 1B sweeps) projects to `~55–65` CUs out of `200` monthly credits.
  - **Modal `H100` (80 GB, \$30/mo free Starter credits):** Full `6,561`-item `13B` Stage 1 took `~\$1.55`; full `32B` Stage 1 + `BoardgameQA` probes used `~\$4–\$5` total (leaving `~\$23+` free Modal credits for Stage 2 `32B` CoT generation).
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
- [x] **Step 7 (Stage 1 Lock — `1B / 7B / 13B / 32B` Baseline Complete):** Fixed `ANSWER` echo, `BoardgameQA` conciseness & exemplar tails, nested LaTeX & `TabFact` statement-prefix parsing, bumped `max_new_tokens=1024`, ran `1B`/`7B` on Colab L4 and `13B`/`32B` on Modal `H100`, promoted `M1` to `allenai/OLMo-2-0325-32B-Instruct` (retaining `7B`/`13B` as `32L`/`40L` zero-shot references), locked 5 clean `BBH` subtasks (`1,250` items), rescored & merged all 6 shards (`33,305` rows), and synced Drive

## Locked Stage 1 Baseline Staircase (`max_new_tokens=1024`, Offline-Rescored)
- **Locked Teacher (`M1`):** `allenai/OLMo-2-0325-32B-Instruct` (64L, GQA 8 KV heads; `3-shot` valid exemplars on `BoardgameQA`, `0-shot` chat on other 5 benchmarks).
- **Locked Depth-Matched Zero-Shot References:** `allenai/OLMo-2-1124-7B-Instruct` (32L = $k=3$) and `allenai/OLMo-2-1124-13B-Instruct` (40L = $k=4$).
- **Locked 5 `BBH` Subtasks (`1,250` items):** `logical_deduction_five_objects`, `logical_deduction_seven_objects`, `navigate`, `web_of_lies`, `boolean_expressions` (dropped `dyck_languages`, `tracking_shuffled_objects_five_objects`, `tracking_shuffled_objects_seven_objects`).
- **Benchmark Accuracy (`M2 1B 3-shot` → `7B` → `13B` → `32B`):**
  - `boardgameqa` (`500`): `35.40%` → `41.40%` → `45.80%` → **`59.40%`** (`32B` 3-shot, `0.00%` fail; `41.60%` 0-shot)
  - `tabfact` (`1,000`): `44.50%` → `62.40%` → `74.00%` → **`82.40%`** (`0.10%` fail)
  - `bbh` locked 5 (`1,250`): `40.80%` → `60.64%` → `69.68%` → **`78.88%`** (`ld5: 21.6→42.4→58.0→72.0`, `ld7: 17.6→37.6→48.0→58.4`, `nav: 54.8→67.6→76.4→86.8`, `wol: 48.8→74.4→82.0→88.8`, `bool: 61.2→81.2→84.0→88.4`)
  - `arc_challenge` (`1,172`): `40.61%` → `77.56%` → `85.32%` → **`92.58%`** (`0.09%` fail)
  - `gsm8k` (`1,319`): `26.99%` → `86.20%` → `89.39%` → **`92.42%`** (`0.08%` fail)
  - `mmlu` (`570`): `20.35%` → `60.35%` → `65.09%` → **`75.09%`** (`1.05%` fail)

## Milestone 2 Checklist (Code & Local Gates Complete; Ready for Modal `H100` Run)
- [x] **Slice 1:** Add Stage 2 schemas/constants (`STAGE2_COT_SCHEMA`, `STAGE2_VAL_PROMPTS_SCHEMA`, `STAGE2_NEUTRAL_SCHEMA` in `config.py`), `SamplingGenerationBackend` / `top_p` / `seed` in `vllm_backend.py`, and entity-/exemplar-disjoint Stage 2 `BoardgameQA` (`15k` train, `250` val) & `TabFact` (`10k` candidate pool, `250` val, deduplicated, context-filtered) loaders in `benchmarks.py`
- [x] **Slice 2:** Implement `src/llm_looping/data/cot_gen.py` (3-shot stripped to 0-shot `BoardgameQA` + 0-shot `TabFact`, clause-aware active-rule `gold_proof` checker [`min_rule_precision=0.60`, verified on real Stage 1 `32B` traces: `160/260` accepted, `14.8%` wrong-label FP `≤ 25%`, `9.8%` swapped-rule FP `≤ 15%`], gated depth-3 retries, `160`/cell & `"unknown"` parity caps, `TabFact` `≤3/table_id` + `3,000`/class + `≤ BoardgameQA` cap, read-only table-number overlap & acceptance-rate shift telemetry, chunked resume) + `tests/test_cot_gen.py`
- [x] **Slice 3:** Implement `src/llm_looping/data/neutral_match.py` (`HuggingFaceFW/fineweb-edu` `sample-10BT` exact `(P_j + C_j)` contiguous length matcher, `-100` first-`P_j` masking, exact supervised-token parity verifier, 64-bit hashed 13-gram test decontamination) + `tests/test_neutral_match.py`
- [x] **Slice 4:** Implement `scripts/audit_splits.py` (wired to local `splitlint` + strict `train`/`val`/`test`/Stage-1-exemplar isolation + cap & neutral-val doc-disjoint checks + `evalscope`-compatible `splitlint_audit.json`), wire `gen-cot` & `prep-neutral` in `cli.py`, and add `tests/test_audit_splits.py`
- [x] **Slice 5:** Implement server-side-orchestrated Modal `H100`/`A100-80GB` Stage 2 runner (`scripts/modal_stage2_cot.py`) + Colab fallback notebook (`notebooks/02_cot_distill_colab.ipynb`); pass two-axis (`Standards` + `Spec`) review and all 5 `CONSTRAINTS.md` gates (`107 passed`)
- [ ] **Cloud Run & Audit Lock:** Execute `modal run --detach scripts/modal_stage2_cot.py`, run `scripts/audit_splits.py` on generated Parquets, and sync verified Stage 2 datasets + `splitlint_audit.json` to Google Drive

## Milestone 3 Checklist (Local `fp32` Verification Complete)
- [x] **Slice 1:** Implement `PerLoopKVCache` (`src/llm_looping/models/kv_cache.py`) & `LoopedOLMo2` (`src/llm_looping/models/looped_olmo2.py`: `4/8/4` partition, Pass 1 identity, `tanh(a)` gate, `β ⊙ e` anchor, single shared `step_emb`, per-loop gradient checkpointing, checkpoint save/load) + `tests/test_looped_olmo2.py` & `tests/test_kv_cache.py`
- [x] **Slice 2:** Implement single-pass mechanistic activation probes (`src/llm_looping/models/probes.py`, `LOOP_PROBES_SCHEMA` in `config.py`) + `tests/test_probes.py` (`65 passed` in `4.67s`, all 5 `CONSTRAINTS.md` gates green)

## Milestone 1 Verified Audit Summary (`6,561` Frozen Candidate Items)
- **OLMo-2 Configs Verified:** `OLMo-2-0425-1B` confirmed `max_position_embeddings=4096`, `num_hidden_layers=16`, `hidden_size=2048`, `vocab_size=100352` (shared with `7B-Instruct` and `13B-Instruct`, all `add_bos_token=False`).
- **Dataset Provenance Verified:** `maveriq/bigbenchhard@a493490a030bfe06c7baa2db022263afbfa04cfb` (`data_dir=<subtask>`, `split="train"`, no silent fallback; verified 100% row-for-row identical to upstream `suzgunmirac/BIG-Bench-Hard`); `wenhu/tab_fact@refs/convert/parquet`; exact validation/dev exemplar IDs and TabFact `table_id`s logged in `stage1_prompt_length_audit.json`.
- **BoardgameQA 15-Subset Invariant Verified (`Plan Review.md` §9.2):** All `15` subsets (`1,000` train / `500` valid / `1,000` test each = `37,500` rows checked exhaustively) carry structured `facts`, `rules`, gold `proof`, and valid `label` (`Binary-*` 2-label, others 3-label; `0` cross-split overlaps). Stratified `500`-item test split matches the `15`-subset training mix (`68` depth-1, `364` depth-2, `68` depth-3).
- **Prompt Length Audit (`max_new_tokens=1024`, `max_context=4096`, `0` overflows across all 6 benchmarks):**
  - `boardgameqa`: `n=500`, locked `3shot`, `max_0shot=1073`, `max_3shot=1813` (`overflow=0`)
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
- **2026-12-10 20:10 MST — Milestone 1 Complete & Locked (`M1 = OLMo-2-0325-32B-Instruct`, 5 Locked `BBH` Subtasks):** Added Modal 1.7 `H100`/`A100-80GB` offline vLLM runner (`scripts/modal_stage1_13b.py`), ran complete `13B` and `32B` Stage 1 sweeps (`6,561` items each + `32B` 3-shot `BoardgameQA` = `59.40%` / `0.00%` fail, `TabFact` = `82.40%` / `0.10%` fail), finalized nested-LaTeX & `TabFact` statement-prefix strict parsing (`88 passed`), updated `docs/decisions.md` & `config.py` (user-approved: `M1 = 32B`, `7B`/`13B` references, 5 non-collapsed `BBH` subtasks `1,250` items), rescored & merged all 6 shards (`33,305` rows), rebuilt `git archive` tarball, and synced all Stage 1 results & artifacts to Google Drive.
- **2026-12-10 20:52 MST — Milestone 2 Code Complete & Verified Locally (`feat/m2-stage2-data`):** Implemented Stage 2 schemas/loaders (`config.py`, `benchmarks.py`, `vllm_backend.py`), resumable `M1 (32B)` offline CoT generator (`cot_gen.py`), `M4` `FineWeb-Edu` `(P_j + C_j)` neutral length matcher & 13-gram decontamination (`neutral_match.py`), `splitlint`-wired pre-training audit (`scripts/audit_splits.py`), CLI entrypoints (`gen-cot`, `prep-neutral`), server-side-orchestrated Modal runner (`scripts/modal_stage2_cot.py`), Colab fallback notebook (`notebooks/02_cot_distill_colab.ipynb`), and CPU unit suites (`test_cot_gen.py`, `test_neutral_match.py`, `test_audit_splits.py`). Two-axis (`Standards` + `Spec`) code review calibrated the BoardgameQA active-rule proof checker on real Stage 1 `32B` 3-shot traces (`160/260` accepted, `14.8%` wrong-label FP `≤ 25%`, `9.8%` swapped-rule FP `≤ 15%`), added `val` context-limit filtering, acceptance-rate shift telemetry, neutral-`val` doc-disjointness, and laptop-close-safe Modal orchestration. All 5 `CONSTRAINTS.md` gates green (`107 passed`).
