# 01 — Overall Raw Accuracy & Pre-Registered Contrasts (Strict Primary)

All values in this file use the locked deterministic `Final Answer:` strict parser (`max_new_tokens = 1024`, greedy decoding, unified PyTorch backend for all 1B models). Every parse failure counts as wrong (`0%`).

## Table 1: Raw Accuracy (`%`) Across All 19 Runs and All 6 Benchmarks

- `In-Domain` averages `BoardgameQA` and `TabFact` equally (`50%` each).
- `Near-OOD` averages `BBH` and `ARC-Challenge` equally (`50%` each).
- `All 5,811` is the unweighted item accuracy across all `5,811` held-out questions.

| Model | Seed | Prompt | `k` | Layers | GFLOPs/tok | `BoardgameQA` (500) | `TabFact` (1,000) | `BBH` (1,250) | `ARC-Challenge` (1,172) | `GSM8K` (1,319) | `MMLU` (570) | `In-Domain` | `Near-OOD` | `All 5,811` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `32B` (`M1`) | 42 | `canon` | 1 | 64 | 63.44 | 59.40% | 82.40% | 78.88% | 92.58% | 92.42% | 75.09% | 70.90% | 85.73% | 83.27% |
| `13B` | 42 | `0shot` | 1 | 40 | 26.40 | 45.80% | 74.00% | 69.68% | 85.32% | 89.39% | 65.09% | 59.90% | 77.50% | 75.55% |
| `7B` | 42 | `0shot` | 1 | 32 | 13.77 | 41.40% | 62.40% | 60.64% | 77.56% | 86.20% | 60.35% | 51.90% | 69.10% | 68.47% |
| `M2` | 42 | `0shot` | 1 | 16 | 2.56 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| `M2` | 42 | `3shot` | 1 | 16 | 2.56 | 33.40% | 44.40% | 40.88% | 40.10% | 26.69% | 20.35% | 38.90% | 40.49% | 35.45% |
| `M3` | 42 | `0shot` | 1 | 16 | 2.56 | 63.20% | 60.30% | 37.68% | 27.30% | 30.02% | 28.95% | 61.75% | 32.49% | 39.08% |
| `M3` | 137 | `0shot` | 1 | 16 | 2.56 | 63.00% | 63.10% | 36.96% | 26.28% | 31.69% | 26.67% | 63.05% | 31.62% | 39.34% |
| `M4` | 42 | `0shot` | 1 | 16 | 2.56 | 0.40% | 0.00% | 0.16% | 0.09% | 0.00% | 0.00% | 0.20% | 0.12% | 0.09% |
| `M4` | 42 | `0shot` | 3 | 32 | 4.71 | 0.20% | 0.10% | 0.24% | 0.17% | 0.00% | 0.00% | 0.15% | 0.21% | 0.12% |
| `M4` | 42 | `3shot` | 1 | 16 | 2.56 | 29.80% | 48.80% | 37.68% | 38.99% | 29.42% | 23.51% | 39.30% | 38.34% | 35.91% |
| `M4` | 42 | `3shot` | 2 | 24 | 3.63 | 28.60% | 48.40% | 38.72% | 40.02% | 29.64% | 26.14% | 38.50% | 39.37% | 36.48% |
| `M4` | 42 | `3shot` | 3 | 32 | 4.71 | 28.40% | 46.70% | 39.20% | 41.30% | 29.80% | 24.04% | 37.55% | 40.25% | 36.36% |
| `M4` | 42 | `3shot` | 4 | 40 | 5.78 | 27.00% | 47.30% | 38.00% | 40.70% | 29.72% | 24.04% | 37.15% | 39.35% | 35.95% |
| `M5` | 42 | `0shot` | 1 | 16 | 2.56 | 63.20% | 62.20% | 39.20% | 27.82% | 29.72% | 28.42% | 62.70% | 33.51% | 39.72% |
| `M5` | 42 | `0shot` | 2 | 24 | 3.63 | 62.20% | 60.80% | 39.84% | 28.41% | 29.42% | 25.96% | 61.50% | 34.13% | 39.34% |
| `M5` | 42 | `0shot` | 3 | 32 | 4.71 | 63.80% | 60.10% | 40.64% | 28.07% | 31.08% | 30.70% | 61.95% | 34.36% | 40.30% |
| `M5` | 42 | `0shot` | 4 | 40 | 5.78 | 64.00% | 62.40% | 39.04% | 28.75% | 30.17% | 30.00% | 63.20% | 33.90% | 40.23% |
| `M5` | 137 | `0shot` | 1 | 16 | 2.56 | 64.20% | 62.80% | 40.32% | 27.90% | 30.40% | 27.89% | 63.50% | 34.11% | 40.27% |
| `M5` | 137 | `0shot` | 3 | 32 | 4.71 | 64.20% | 63.50% | 37.84% | 29.18% | 29.64% | 26.14% | 63.85% | 33.51% | 39.77% |

## Table 2: Two-Seed Average Raw Accuracy (`%`, Seeds `42` & `137`)

| Setting (`0shot`) | `BoardgameQA` | `TabFact` | `BBH` | `ARC-Challenge` | `GSM8K` | `MMLU` | `In-Domain` | `Near-OOD` | `All 5,811` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M3` (`k = 1`) | 63.10% | 61.70% | 37.32% | 26.79% | 30.86% | 27.81% | 62.40% | 32.06% | 39.21% |
| `M5` (`k = 1`) | 63.70% | 62.50% | 39.76% | 27.86% | 30.06% | 28.16% | 63.10% | 33.81% | 39.99% |
| `M5` (`k = 3`) | 64.00% | 61.80% | 39.24% | 28.63% | 30.36% | 28.42% | 62.90% | 33.93% | 40.04% |

## Table 3: Pre-Registered Stratified Paired-Bootstrap Contrasts (`10,000` Resamples)

- **Final IUT Synergy Verdict (Pooled Near-OOD, SESOI = `3.0 pp`):** **`False`** (`gate1_passed = True`, `gate2_passed = False`, `multi_seed_complete = False` due to intentionally omitted `M4` Seed 137).

| Tier & Contrast | Point Diff | 95% Bootstrap CI | One-Sided `p (≤ 0)` | Per-Seed Point (`pp`) | Outcome / Note |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Near-OOD Gate 1:** `M5(3) − M3` (`0shot`) | `+1.88 pp` | `[+0.43, +3.32] pp` | `0.0042` | s42: `+1.86`, s137: `+1.89` | `positive` |
| **Near-OOD Gate 2:** `[M5(3)−M5(1)] − [M4(3)−M4(1)]` | `-1.79 pp` | `[-3.80, +0.24] pp` | `0.9566` | s42: `-1.06`, s137: `-2.51*` | `bounded_null` |
| Near-OOD `M5(3) − M5(1)` (`0shot`) | `+0.12 pp` | `[-1.27, +1.52] pp` | `0.4389` | — | flat |
| Near-OOD `M4(3) − M4(1)` (`3shot`, Seed 42) | `+1.91 pp` | `[+0.39, +3.49] pp` | `0.0071` | — | triggered `M4` s137 |
| Near-OOD Draft: `M5(1) − M3` (`0shot`) | `+1.75 pp` | `[+0.32, +3.22] pp` | `0.0093` | — | 93% of Gate 1 at `k=1` |
| Near-OOD 0-Shot 2×2: `(M5(3)−M4(3)) − (M3−M2)` | `+1.67 pp` | `[+0.22, +3.12] pp` | `0.0117` | — | secondary 0-shot |
| In-Domain (`BGQA`+`TabFact`): `M5(3) − M3` | `+0.50 pp` | `[-1.18, +2.15] pp` | `0.2847` | s42: `+0.20`, s137: `+0.80` | — |
| In-Domain Draft: `M5(1) − M3` | `+0.70 pp` | `[-0.90, +2.30] pp` | `0.1950` | — | — |
| Far-OOD (`GSM8K`): `M5(3) − M3` | `-0.49 pp` | `[-2.16, +1.14] pp` | `0.7332` | s42: `+1.06`, s137: `-2.05` | — |
| Far-OOD (`GSM8K`) Gate 2 | `-0.08 pp` | `[-2.24, +2.12] pp` | `0.5340` | s42: `+0.99`, s137: `-1.14*` | — |
| Control (`MMLU`): `M5(3) − M3` | `+0.61 pp` | `[-2.19, +3.42] pp` | `0.3479` | s42: `+1.75`, s137: `-0.53` | — |
| Control (`MMLU`) Gate 2 | `-0.26 pp` | `[-3.95, +3.51] pp` | `0.5636` | s42: `+1.75`, s137: `-2.28*` | — |

*\*Seed-137 Gate 2 entries pair `M5` Seed 137 against single-seed `M4` Seed 42 because the triggered `M4` Seed-137 run was intentionally waived.*

## Table 4: Exact McNemar Quadrant Flips on Pooled Near-OOD (`N = 2,422`)

| Comparison | Seed | Both Right | Both Wrong | Rescued (`B` only) | Regressed (`A` only) | Net Gain | Exact Two-Sided `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M5(3)` vs `M3` (`0shot`) | 42 | 493 | 1287 | +344 | -298 | +46 | `0.0756` |
| `M5(3)` vs `M3` (`0shot`) | 137 | 478 | 1315 | +337 | -292 | +45 | `0.0793` |
| `M5(3)` vs `M5(1)` (`0shot`) | 42 | 521 | 1290 | +316 | -295 | +21 | `0.4185` |
| `M5(3)` vs `M5(1)` (`0shot`) | 137 | 527 | 1303 | +288 | -304 | -16 | `0.5376` |
