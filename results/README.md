# LLM-Looping — Complete Experimental Results

This folder holds all verified raw percentages, benchmark breakdowns, training logs, activation probe trajectories, and sensitivity analyses for the V1 **LLM-Looping** study. Every number is generated directly from the locked Stage 1–6 artifacts (`127,842` evaluation rows across `22` runs × `5,811` held-out questions, `1,800` activation probe rows, and `6` completed `1,059`-step training logs).

For locked scientific specifications, see [`docs/decisions.md`](../docs/decisions.md). For the full technical write-up, see [`docs/report.md`](../docs/report.md).

## Result Files

| File | Contents |
| :--- | :--- |
| [`01_overall_accuracy.md`](./01_overall_accuracy.md) | Primary strict-parser raw accuracy (`%`) across all 22 runs and 6 benchmarks, two-seed averages, compute (`Layers`, `GFLOPs/tok`), and pre-registered paired-bootstrap / McNemar contrasts. |
| [`02_benchmark_breakdowns.md`](./02_benchmark_breakdowns.md) | Granular raw accuracy (`%`) by `BoardgameQA` rule depth (`d = 1, 2, 3`) and label, `TabFact` class (`entailed`/`refuted`), all 5 `BBH` subtasks, and `ARC-Challenge`/`GSM8K`/`MMLU` strict vs. parsed accuracy. |
| [`03_parse_failures_and_lenient.md`](./03_parse_failures_and_lenient.md) | Strict parse-failure rates (`%`), `1024`-token cutoff & repetition-loop anatomy, paired non-truncated check, and the separate offline lenient re-scoring sensitivity comparison across all 22 runs. |
| [`04_training_and_probes.md`](./04_training_and_probes.md) | Milestone 3.5 pilot stability metrics, Stage 4 epoch-by-epoch training logs for all 6 runs (`val_loss` by `k`, `Dev EM`, learned `|α|`, `|β|`, `step_emb`), and Stage 5 mechanistic activation probe trajectories. |
| [`05_stage1_and_stage2_summary.md`](./05_stage1_and_stage2_summary.md) | Stage 1 prompt-length audit & locked test suite (`6,561 → 5,811` items), Stage 2 CoT & `FineWeb-Edu` neutral token-parity counts (`splitlint` audit), and Stage 5 `M2` two-tier `vLLM`/HF parity verification. |
| [`figures/`](./figures/) | Seed-42 raw accuracy SVG charts (`seed42_all_benchmarks_combined.svg`, `seed42_faceted_by_benchmark.svg`, `seed42_1b_students_zoom.svg` + [`index.html`](./figures/index.html)) and Stage 6 analysis SVGs (`accuracy_vs_k.svg`, `accuracy_vs_flops.svg`, `boardgameqa_by_depth.svg`, `loop_probes_trajectories.svg`). |

## Models, Benchmarks, and Prompt Modes

**Models:**
- **`32B` (`M1`):** `allenai/OLMo-2-0325-32B-Instruct` (64 layers). Teacher model that generated Stage 2 reasoning traces.
- **`13B` and `7B`:** `allenai/OLMo-2-1124-13B-Instruct` (40 layers) and `allenai/OLMo-2-1124-7B-Instruct` (32 layers). Larger zero-shot references matching looped depth at `k = 4` and `k = 3`.
- **`M2`:** `allenai/OLMo-2-0425-1B` base model with no fine-tuning and no loops (16 layers).
- **`M3`:** `M2` fine-tuned on `32B` reasoning traces with no loops (16 layers).
- **`M4`:** `M2` retrofitted with a looped `4 → 8×k → 4` core and trained on token-matched neutral web text (`FineWeb-Edu`).
- **`M5`:** `M2` retrofitted with a looped `4 → 8×k → 4` core and fine-tuned on `32B` reasoning traces.

**Locked Held-Out Benchmarks (`5,811` questions per run):**
- **In-Domain (trained domains):** `BoardgameQA` (`500` rule-deduction items) and `TabFact` (`1,000` table fact-checking items).
- **Near Out-of-Distribution (`Near-OOD`, primary endpoint, weighted `50% / 50%`):** `BBH` (`1,250` items across 5 locked subtasks) and `ARC-Challenge` (`1,172` science MCQ items).
- **Far Out-of-Distribution (`Far-OOD`, secondary endpoint):** `GSM8K` (`1,319` math word problems).
- **Factual Control:** `MMLU` (`570` questions = `10 × 57` subjects).

**Loops and prompts:**
- `k` is the number of passes through the 8-layer middle core (`16L` at `k = 1`, `24L` at `k = 2`, `32L` at `k = 3`, `40L` at `k = 4`).
- `0shot` prompts contain only the question; `3shot` prompts prepend 3 worked examples; `canon` (`32B`) uses `3shot` on `BoardgameQA` and `0shot` on the other 5 benchmarks.

## Plain Top-Line Summary

- **Pre-registered synergy verdict (`Near-OOD` IUT at `k = 3`, SESOI = `3.0 pp`):** **`False`** (`multi_seed_complete = True`, all arms `M3`, `M4`, `M5` matched across Seeds `42` & `137`).
  - **Gate 1 (`M5(3) − M3`, `0shot`):** **`+1.88 pp`** (`95% CI [+0.43, +3.32] pp`, `p = 0.0042`, passed on both seeds: Seed 42 `+1.86 pp`, Seed 137 `+1.89 pp`).
  - **Gate 2 (`[M5(3) − M5(1)] − [M4(3) − M4(1)]`):** **`-1.16 pp`** (`95% CI [-2.89, +0.59] pp`, `p = 0.899`, **`bounded_null`**, negative on both matched seeds: Seed 42 `-1.06 pp`, Seed 137 `-1.26 pp`).
- **Pass-1 advantage:** `93%` of `M5(3)`'s `Near-OOD` advantage over `M3` already exists at `k = 1` (`M5(1) − M3 = +1.75 pp`, `95% CI [+0.32, +3.22] pp`, at identical 16-layer cost). Extra passes add `+0.12 pp` for `M5` (`+0.85` / `-0.60 pp`) and `+1.29 pp` for `M4` (`3shot`, 2-seed average: Seed 42 `+1.91 pp`, Seed 137 `+0.66 pp`). One possible explanation is that training with variable depth regularizes the first pass.
- **In-domain mastery vs. OOD format leakage:** Fine-tuning lifts `M3` and `M5` from `33.40%` (`M2 3shot`) to `63–64%` on `BoardgameQA` (beating the `32B` teacher's `59.40%`), but causes `18–24%` `ARC-Challenge` parse failures (mostly `Final Answer: unknown` abstentions and option-text outputs).
- **Parser sensitivity:** [Lenient scoring](./03_parse_failures_and_lenient.md) raises `M2`/`M4` `0shot` accuracy from `~0%` to `23.6–24.8%` overall. The primary synergy verdict holds (Gate 1 `+1.45 pp`, Gate 2 `-1.33 pp`). Pass 1 accounts for `97%` of the estimated advantage, though the `M5(1) − M3` interval now includes zero (`+1.41 pp`, `95% CI [-0.04, +2.84] pp`).
