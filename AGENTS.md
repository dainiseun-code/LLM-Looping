# AGENTS.md — LLM-Looping

## Project Overview
An ML research project investigating whether retrofitting a small pretrained pure transformer (`allenai/OLMo-2-0425-1B`, 16 layers) into a **looped (recurrent-depth) transformer** (`4 Prelude → 8 Core × k → 4 Coda`) and training it via offline teacher CoT distillation produces synergistic reasoning and out-of-distribution transfer gains over standard fine-tuning.

The core experiment is a **matched-token-budget 2×2 synergy design** (`M2–M5`) benchmarked against `OLMo-2-0325-32B-Instruct` (`M1`, 64L ceiling & offline CoT teacher), with `OLMo-2-1124-13B-Instruct` (40L) and `OLMo-2-1124-7B-Instruct` (32L) as zero-shot references:
- **M2:** `OLMo-2-0425-1B` unmodified base (floor).
- **M3:** `OLMo-2-0425-1B` standard 16L fine-tuned on 32B CoT (`BoardgameQA + TabFact` train).
- **M4:** `OLMo-2-0425-1B` looped, trained on token-matched neutral text (100% `HuggingFaceFW/fineweb-edu` `sample-10BT`, no 32B traces).
- **M5:** `OLMo-2-0425-1B` looped, trained on 32B CoT (`BoardgameQA + TabFact` train).

Primary synergy test (Intersection-Union Test at $k = 3$ on pooled **Near-OOD** `50% BBH + 50% ARC-Challenge`, seed-averaged per-item 95% lower CI bounds `> 0` + positive point estimate per seed): **(1)** `M5(3) − M3 > 0` and **(2)** `[M5(3) − M5(1)] − [M4(3) − M4(1)] > 0` (also reporting `M5(1) − M3` and the secondary 0-shot 2×2 interaction `(M5(3) − M4(3)) − (M3 − M2)`), evaluated across $k = 1, 2, 3, 4\dots$ on an automated 4-tier held-out ladder (**In-Domain → Primary Near-OOD `BBH` / `ARC-Challenge` → Secondary Far-OOD `GSM8K` → Factual Control `MMLU`**).

## Source-of-Truth Documentation
- **`docs/decisions.md`:** Canonical log of all locked V1 specifications (models, 2×2 matrix, datasets, looped core stabilization, Stage 4 training schedule, and out-of-scope `> V1` items).
  - **Read `docs/decisions.md` first** before scaffolding, coding, or proposing changes.
  - **Strict update rule:** Do **not** edit `docs/decisions.md` unless the user explicitly asks, and apply only the exact narrow additions they accept.
  - Do not implement items listed under Section 7 (`> V1`) unless requested.
- **`docs/implementation-plan.md`:** Concrete engineering blueprint, 3-group optimizer schedule, proof-checked Stage 2 filtering, Colab compute budget, and Milestones 1–5 (including Milestone 3.5 stabilizer pilot).
- **`docs/project-flowchart.html`:** Standalone, zero-dependency visual flowchart of the 6-stage pipeline and 5-model paths.
- **`docs/progress-log.md`:** Live execution & resume log; read and update at every step boundary.
- **`CONSTRAINTS.md`:** Read `CONSTRAINTS.md` before writing code. Do not weaken it to make a change pass.

## Hardware & Engineering Constraints
- **Local (MacBook Air M2, 8GB unified memory):** Repo scaffolding, PyTorch module implementation, unit tests / tiny dummy-config smoke tests, diagnostics, and plotting. Never run full 1B training locally.
- **Cloud (Modal `H100`/`A100-80GB` + Google Colab L4/A100, 200 monthly credits):** Step 1 baseline lock (`32B`/`13B` on Modal), one-time offline 32B CoT generation on Modal (with `BoardgameQA` gold-proof check), Milestone 3.5 `M5` 300-step stability pilot, matched `fp32`-master / `bf16`-autocast full fine-tuning (`M3`, `M4`, `M5`, 3-group LRs, Seeds `42` & `137`), and unified PyTorch 1B evaluation (`M2`–`M5`).
- **Data & Eval Hygiene:** Keep strict separation between Stage 2 training splits (`BoardgameQA train`, `TabFact train`, neutral text) and Stage 5 held-out test sets. All filtering and evaluation must remain 100% programmatic (no manual review).
- **VCS Branching Workflow (`jj` / Git):** Develop every milestone on a dedicated branch/bookmark (e.g., `feat/m2-stage2-data`, `feat/m4-trainer`, `feat/m5-eval`) rather than committing directly to `main`. Pass all `CONSTRAINTS.md` gates (`ruff`, `mypy`, `floor_guard.py --base main`, `pytest`) on the milestone branch before merging into `main`.

## Current Repo State
V1 design is locked and implemented through Milestone 5 code. Live run state, branch status, and next actions are tracked in `docs/progress-log.md`.
