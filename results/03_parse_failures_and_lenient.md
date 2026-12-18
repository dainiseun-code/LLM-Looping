# 03 — Parse Failures, `1024`-Token Cutoff Anatomy, and Secondary Lenient Re-Scoring

> **Separation of Primary vs. Secondary Results:** Primary results in [`01_overall_accuracy.md`](./01_overall_accuracy.md) use the pre-registered strict `Final Answer:` parser. Everything in Sections 3–5 below is a **separate secondary sensitivity analysis** run offline over the locked raw model outputs (`pred_raw`) via [`scripts/rescore_lenient_sensitivity.py`](../scripts/rescore_lenient_sensitivity.py).

## Section 1: Strict Parse-Failure Rate (`%`) Across All 19 Runs

A parse failure occurs when a model output does not contain a valid canonical answer after `Final Answer:`.

| Model | Seed | Prompt | `k` | `BoardgameQA` | `TabFact` | `BBH` | `ARC-Challenge` | `GSM8K` | `MMLU` | `All 5,811` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `32B` (`M1`) | 42 | `canon` | 1 | 0.00% | 0.10% | 0.24% | 0.09% | 0.08% | 1.05% | 0.21% |
| `13B` | 42 | `0shot` | 1 | 0.40% | 0.20% | 1.84% | 1.88% | 0.08% | 2.98% | 1.15% |
| `7B` | 42 | `0shot` | 1 | 5.60% | 1.50% | 3.28% | 2.30% | 0.00% | 3.33% | 2.24% |
| `M2` | 42 | `0shot` | 1 | 100.00% | 100.00% | 100.00% | 99.74% | 99.92% | 99.65% | 99.90% |
| `M2` | 42 | `3shot` | 1 | 23.40% | 11.10% | 2.96% | 6.31% | 2.88% | 12.46% | 7.71% |
| `M3` | 42 | `0shot` | 1 | 5.20% | 1.50% | 6.64% | 23.46% | 20.85% | 17.89% | 13.35% |
| `M3` | 137 | `0shot` | 1 | 3.60% | 1.60% | 3.36% | 21.59% | 17.44% | 12.63% | 10.86% |
| `M4` | 42 | `0shot` | 1 | 99.20% | 99.90% | 99.68% | 99.57% | 99.85% | 100.00% | 99.72% |
| `M4` | 42 | `0shot` | 3 | 99.60% | 99.70% | 99.60% | 99.74% | 99.77% | 100.00% | 99.72% |
| `M4` | 42 | `3shot` | 1 | 22.40% | 5.70% | 3.28% | 4.18% | 0.91% | 5.44% | 5.20% |
| `M4` | 42 | `3shot` | 2 | 22.60% | 6.50% | 2.96% | 3.07% | 0.91% | 3.86% | 4.90% |
| `M4` | 42 | `3shot` | 3 | 21.80% | 6.60% | 3.12% | 2.73% | 0.99% | 5.96% | 5.04% |
| `M4` | 42 | `3shot` | 4 | 24.20% | 7.10% | 3.84% | 2.30% | 0.99% | 6.14% | 5.42% |
| `M5` | 42 | `0shot` | 1 | 5.00% | 1.20% | 6.48% | 23.81% | 21.15% | 18.95% | 13.49% |
| `M5` | 42 | `0shot` | 2 | 4.00% | 1.10% | 5.92% | 23.89% | 22.06% | 18.07% | 13.41% |
| `M5` | 42 | `0shot` | 3 | 4.60% | 1.30% | 5.92% | 20.90% | 20.09% | 15.79% | 12.22% |
| `M5` | 42 | `0shot` | 4 | 4.20% | 1.40% | 6.32% | 22.53% | 20.92% | 13.16% | 12.55% |
| `M5` | 137 | `0shot` | 1 | 3.00% | 0.90% | 3.04% | 21.59% | 19.48% | 13.51% | 11.17% |
| `M5` | 137 | `0shot` | 3 | 3.20% | 1.20% | 3.92% | 18.26% | 17.59% | 14.04% | 10.38% |

## Section 2: Truncated Parse Failures and Repetition at the `1,024`-Token Limit

Primary accuracy includes every output. A **truncated parse failure** is an output that reached `1,024` generated tokens without a valid answer under the strict parser. In the `1B` runs listed below, `84–94%` of these failures had more than `30%` repeated 6-grams.

### Table 2A: Truncated Parse Failure Rate (`%`) and Repetition Share

| Model | Seed | Prompt | `k` | `BGQA` | `TabFact` | `BBH` | `ARC-C` | `GSM8K` | `MMLU` | Truncated Parse Failures (`%` / `n`) | Share of Those Failures with `>30%` Repeated 6-Grams |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `32B` (`M1`) | 42 | `canon` | 1 | 0.00% | 0.10% | 0.16% | 0.00% | 0.08% | 0.35% | 0.10% (`6`) | 16.7% |
| `13B` | 42 | `0shot` | 1 | 0.20% | 0.10% | 0.08% | 0.00% | 0.08% | 0.88% | 0.15% (`9`) | 11.1% |
| `7B` | 42 | `0shot` | 1 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.88% | 0.09% (`5`) | 0.0% |
| `M2` | 42 | `3shot` | 1 | 23.40% | 11.10% | 2.96% | 6.14% | 2.88% | 12.28% | 7.66% (`445`) | 91.0% |
| `M3` | 42 | `0shot` | 1 | 5.20% | 1.50% | 2.16% | 1.96% | 0.53% | 3.51% | 2.03% (`118`) | 83.9% |
| `M3` | 137 | `0shot` | 1 | 3.60% | 1.60% | 1.36% | 1.45% | 1.36% | 3.16% | 1.79% (`104`) | 89.4% |
| `M4` | 42 | `3shot` | 1 | 11.00% | 5.70% | 3.28% | 3.50% | 0.91% | 4.56% | 3.99% (`232`) | 89.2% |
| `M4` | 42 | `3shot` | 2 | 9.20% | 6.50% | 2.88% | 2.73% | 0.91% | 3.51% | 3.63% (`211`) | 89.1% |
| `M4` | 42 | `3shot` | 3 | 9.80% | 6.60% | 2.88% | 2.56% | 0.99% | 5.09% | 3.84% (`223`) | 92.4% |
| `M4` | 42 | `3shot` | 4 | 11.00% | 7.00% | 3.68% | 2.05% | 0.99% | 5.44% | 4.11% (`239`) | 92.5% |
| `M5` | 42 | `0shot` | 1 | 5.00% | 1.20% | 2.08% | 1.45% | 0.61% | 2.46% | 1.76% (`102`) | 85.3% |
| `M5` | 42 | `0shot` | 2 | 4.00% | 1.10% | 1.68% | 1.28% | 0.76% | 1.75% | 1.50% (`87`) | 85.1% |
| `M5` | 42 | `0shot` | 3 | 4.60% | 1.30% | 1.60% | 0.94% | 0.61% | 2.46% | 1.53% (`89`) | 89.9% |
| `M5` | 42 | `0shot` | 4 | 4.20% | 1.40% | 1.36% | 1.37% | 0.99% | 2.63% | 1.65% (`96`) | 84.4% |
| `M5` | 137 | `0shot` | 1 | 3.00% | 0.90% | 1.52% | 3.41% | 0.91% | 4.04% | 2.03% (`118`) | 94.1% |
| `M5` | 137 | `0shot` | 3 | 3.20% | 1.20% | 1.76% | 1.88% | 1.21% | 2.81% | 1.79% (`104`) | 88.5% |

### Table 2B: Paired Diagnostic Excluding Truncated Parse Failures on Pooled `Near-OOD` (`N = 2,422`)

To test sensitivity to truncated parse failures, each comparison excludes an item if either output reached the token limit and failed strict parsing. The diagnostic retains shorter parse failures and outputs with a valid extracted answer at the limit. BBH and ARC-Challenge each retain `50%` weight.

| `Near-OOD` Comparison | Strict (All `2,422`) | Excl. Truncated Parse Failures | Items Kept |
| :--- | :---: | :---: | :---: |
| `M5(3) − M3` (Seed 42) | `+1.86 pp` | `+1.59 pp` | `2,349 / 2,422` |
| `M5(3) − M3` (Seed 137) | `+1.89 pp` | `+1.95 pp` | `2,346 / 2,422` |
| `M5(3) − M5(1)` (Seed 42) | `+0.85 pp` | `+0.92 pp` | `2,355 / 2,422` |
| `M4(3) − M4(1)` (`3shot`, Seed 42) | `+1.91 pp` | `+1.44 pp` | `2,302 / 2,422` |

**Why retain parsed outputs at the limit?** On `M4` `3shot` Near-OOD, the strict parser extracted a valid answer from `93.2%` (`1,127 / 1,209` at `k = 1`) and `95.0%` (`1,256 / 1,322` at `k = 3`) of outputs that reached the limit. Among these parsed outputs, the [strict parser](../src/llm_looping/data/parsing.py) recognized multiple `Final Answer:` delimiters in `174` and `202` cases, respectively, and used the last one. Excluding every pair in which either output reached the limit would remove `63%` of Near-OOD, leaving `903` pairs (`584` BBH and `319` ARC-Challenge) and a `+0.76 pp` difference.

## Section 3: Secondary Offline Lenient Re-Scoring (Method & All 19 Runs)

**Rules applied identically to all 19 runs (never modifies strict parsed rows):**
1. **Valid strict answers stay locked:** Any row with non-empty `pred_extracted` keeps its strict score.
2. **With `Final Answer:` present (strict failed):** Recovers unique exact or fuzzy MCQ option-text matches (`Final Answer: trees` → `C`) and explicit body-letter conclusions, while blocking SFT abstention leaks (`unknown`, `not possible`, etc.).
3. **Without `Final Answer:` (`M2`/`M4` `0shot` and missing delimiters):** Clips hallucinated follow-up questions (`\nQuestion:`, `\nQuestion 2.`, `\nQ:`, `\nProblem:`), rejects option enumerations and oscillating `1024`-token label loops, and extracts only explicit answer cues (`#### <num>`, `Answer: ...`, `The answer is ...`, `The statement is entailed/refuted`) in each benchmark's exact canonical label space.
4. **Label synonyms (`TabFact` `true`/`false`, `BoardgameQA` `yes`/`no`):** Tracked separately in Table 4 so exact-label scores stay uncontaminated.

### Table 3: Side-by-Side Raw Accuracy — Strict → Lenient (`%`)

| Model | Seed | Mode | `k` | `BGQA` (S→L) | `TabFact` (S→L) | `BBH` (S→L) | `ARC-C` (S→L) | `GSM8K` (S→L) | `MMLU` (S→L) | `Near-OOD` (S→L) | `All 5,811` (S→L, Δ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `32B` (`M1`) | 42 | `canon` | 1 | 59.40→59.40 | 82.40→82.40 | 78.88→78.88 | 92.58→92.58 | 92.42→92.42 | 75.09→75.09 | 85.73→85.73 | 83.27→83.27 (`+0.00`) |
| `13B` | 42 | `0shot` | 1 | 45.80→45.80 | 74.00→74.00 | 69.68→70.00 | 85.32→86.60 | 89.39→89.39 | 65.09→65.61 | 77.50→78.30 | 75.55→75.92 (`+0.38`) |
| `7B` | 42 | `0shot` | 1 | 41.40→41.40 | 62.40→62.40 | 60.64→61.60 | 77.56→79.10 | 86.20→86.20 | 60.35→60.70 | 69.10→70.35 | 68.47→69.02 (`+0.55`) |
| `M2` | 42 | `0shot` | 1 | 0.00→3.60 | 0.00→31.10 | 0.00→27.60 | 0.00→19.45 | 0.00→29.95 | 0.00→13.16 | 0.00→23.53 | 0.00→23.61 (`+23.61`) |
| `M2` | 42 | `3shot` | 1 | 33.40→33.40 | 44.40→44.40 | 40.88→40.88 | 40.10→40.10 | 26.69→26.69 | 20.35→20.35 | 40.49→40.49 | 35.45→35.45 (`+0.00`) |
| `M3` | 42 | `0shot` | 1 | 63.20→63.20 | 60.30→60.40 | 37.68→37.76 | 27.30→31.31 | 30.02→30.02 | 28.95→30.18 | 32.49→34.54 | 39.08→40.04 (`+0.96`) |
| `M3` | 137 | `0shot` | 1 | 63.00→63.00 | 63.10→63.30 | 36.96→36.96 | 26.28→29.61 | 31.69→31.69 | 26.67→27.72 | 31.62→33.28 | 39.34→40.15 (`+0.81`) |
| `M4` | 42 | `0shot` | 1 | 0.40→15.80 | 0.00→42.60 | 0.16→28.72 | 0.09→17.41 | 0.00→21.30 | 0.00→15.61 | 0.12→23.06 | 0.09→24.75 (`+24.66`) |
| `M4` | 42 | `0shot` | 3 | 0.20→14.80 | 0.10→40.10 | 0.24→27.68 | 0.17→17.24 | 0.00→20.92 | 0.00→13.68 | 0.21→22.46 | 0.12→23.70 (`+23.58`) |
| `M4` | 42 | `3shot` | 1 | 29.80→33.00 | 48.80→48.80 | 37.68→37.68 | 38.99→39.16 | 29.42→29.42 | 23.51→23.51 | 38.34→38.42 | 35.91→36.22 (`+0.31`) |
| `M4` | 42 | `3shot` | 2 | 28.60→31.80 | 48.40→48.40 | 38.72→38.72 | 40.02→40.19 | 29.64→29.64 | 26.14→26.14 | 39.37→39.45 | 36.48→36.79 (`+0.31`) |
| `M4` | 42 | `3shot` | 3 | 28.40→32.40 | 46.70→46.80 | 39.20→39.20 | 41.30→41.64 | 29.80→29.80 | 24.04→24.04 | 40.25→40.42 | 36.36→36.79 (`+0.43`) |
| `M4` | 42 | `3shot` | 4 | 27.00→30.80 | 47.30→47.30 | 38.00→38.00 | 40.70→40.70 | 29.72→29.72 | 24.04→24.04 | 39.35→39.35 | 35.95→36.28 (`+0.33`) |
| `M5` | 42 | `0shot` | 1 | 63.20→63.20 | 62.20→62.30 | 39.20→39.36 | 27.82→31.48 | 29.72→29.72 | 28.42→30.00 | 33.51→35.42 | 39.72→40.66 (`+0.95`) |
| `M5` | 42 | `0shot` | 2 | 62.20→62.20 | 60.80→61.00 | 39.84→39.84 | 28.41→31.06 | 29.42→29.42 | 25.96→28.07 | 34.13→35.45 | 39.34→40.11 (`+0.77`) |
| `M5` | 42 | `0shot` | 3 | 63.80→63.80 | 60.10→60.20 | 40.64→40.64 | 28.07→30.89 | 31.08→31.08 | 30.70→31.40 | 34.36→35.76 | 40.30→40.96 (`+0.65`) |
| `M5` | 42 | `0shot` | 4 | 64.00→64.00 | 62.40→62.60 | 39.04→39.04 | 28.75→31.40 | 30.17→30.17 | 30.00→30.70 | 33.90→35.22 | 40.23→40.87 (`+0.64`) |
| `M5` | 137 | `0shot` | 1 | 64.20→64.20 | 62.80→62.80 | 40.32→40.48 | 27.90→29.95 | 30.40→30.40 | 27.89→29.12 | 34.11→35.21 | 40.27→40.84 (`+0.57`) |
| `M5` | 137 | `0shot` | 3 | 64.20→64.20 | 63.50→63.60 | 37.84→37.92 | 29.18→32.00 | 29.64→29.64 | 26.14→27.37 | 33.51→34.96 | 39.77→40.49 (`+0.72`) |

### Table 4: Parse-Failure Reduction & Recovery Counts (All 19 Runs)

| Model | Seed | Mode | `k` | Strict Fail | Lenient Fail | Recovered Total | Recovered Correct | `TabFact`/`BGQA` Synonym +Correct |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `32B` (`M1`) | 42 | `canon` | 1 | 0.21% | 0.19% | 1 | +0 | +0 |
| `13B` | 42 | `0shot` | 1 | 1.15% | 0.50% | 38 | +22 | +0 |
| `7B` | 42 | `0shot` | 1 | 2.24% | 1.24% | 58 | +32 | +0 |
| `M2` | 42 | `0shot` | 1 | 99.90% | 38.93% | 3543 | +1372 | +23 |
| `M2` | 42 | `3shot` | 1 | 7.71% | 7.71% | 0 | +0 | +0 |
| `M3` | 42 | `0shot` | 1 | 13.35% | 11.22% | 124 | +56 | +0 |
| `M3` | 137 | `0shot` | 1 | 10.86% | 9.29% | 91 | +47 | +0 |
| `M4` | 42 | `0shot` | 1 | 99.72% | 30.89% | 4000 | +1433 | +5 |
| `M4` | 42 | `0shot` | 3 | 99.72% | 31.34% | 3974 | +1370 | +8 |
| `M4` | 42 | `3shot` | 1 | 5.20% | 4.18% | 59 | +18 | +0 |
| `M4` | 42 | `3shot` | 2 | 4.90% | 3.92% | 57 | +18 | +1 |
| `M4` | 42 | `3shot` | 3 | 5.04% | 3.87% | 68 | +25 | +0 |
| `M4` | 42 | `3shot` | 4 | 5.42% | 4.30% | 65 | +19 | +0 |
| `M5` | 42 | `0shot` | 1 | 13.49% | 11.32% | 126 | +55 | +0 |
| `M5` | 42 | `0shot` | 2 | 13.41% | 11.56% | 107 | +45 | +0 |
| `M5` | 42 | `0shot` | 3 | 12.22% | 10.74% | 86 | +38 | +0 |
| `M5` | 42 | `0shot` | 4 | 12.55% | 10.96% | 92 | +37 | +0 |
| `M5` | 137 | `0shot` | 1 | 11.17% | 9.64% | 89 | +33 | +0 |
| `M5` | 137 | `0shot` | 3 | 10.38% | 8.85% | 89 | +42 | +0 |

### Table 5: Pooled `Near-OOD` Contrasts Across All Scoring Protocols (`pp`, 95% CI)

| Contrast | Strict (Primary) | +Exact Option Text | +All Option/Body | Full Lenient (All 19 Runs) |
| :--- | :---: | :---: | :---: | :---: |
| Gate 1 (`M5(3) − M3`, `0shot`) | `+1.88` (`[+0.43, +3.32]`) | `+1.77` (`[+0.33, +3.22]`) | `+1.43` (`[-0.01, +2.87]`) | `+1.45` (`[+0.01, +2.89]`) |
| Gate 2 (`[M5(3)−M5(1)]−[M4(3)−M4(1)]`) | `-1.79` (`[-3.80, +0.24]`) | `-1.68` (`[-3.67, +0.37]`) | `-1.85` (`[-3.84, +0.21]`) | `-1.95` (`[-4.06, +0.12]`) |
| `M5(3) − M5(1)` (`0shot`) | `+0.12` (`[-1.27, +1.52]`) | `+0.23` (`[-1.17, +1.62]`) | `+0.10` (`[-1.31, +1.50]`) | `+0.04` (`[-1.37, +1.44]`) |
| `M4(3) − M4(1)` (`3shot`) | `+1.91` (`[+0.39, +3.49]`) | `+1.91` (`[+0.39, +3.49]`) | `+1.95` (`[+0.42, +3.53]`) | `+2.00` (`[+0.46, +3.56]`) |
| Draft (`M5(1) − M3`, `0shot`) | `+1.75` (`[+0.32, +3.22]`) | `+1.54` (`[+0.07, +2.99]`) | `+1.33` (`[-0.12, +2.79]`) | `+1.41` (`[-0.04, +2.84]`) |
| 0-Shot 2×2 `(M5(3)−M4(3))−(M3−M2)` | `+1.67` (`[+0.22, +3.12]`) | — | — | `+2.52` (`[+0.08, +4.99]`) |
