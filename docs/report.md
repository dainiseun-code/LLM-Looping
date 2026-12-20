# Retrofitting a 1B Transformer with Recurrent Depth and Offline CoT Distillation

## TL;DR

I tested whether adding a looped middle block (`4 → 8×k → 4`) to `allenai/OLMo-2-0425-1B` amplifies the reasoning gains from offline chain-of-thought (CoT) distillation. In a 2×2 design, `M2` (base model) remained unchanged, `M4` (looped) trained on neutral web text, and only `M3` (standard 16L) and `M5` (looped) trained on `32B` teacher CoT traces from `BoardgameQA` and `TabFact`. Each training run used `7.85M` supervised tokens. I evaluated all four 1B models on `5,811` held-out questions:

- **No loop–distillation synergy at `k = 3`:** On pooled Near-OOD (`50% BBH + 50% ARC-Challenge`), looped CoT (`M5(3)`) beats standard fine-tuning (`M3`) by **`+1.88 pp`** (`95% CI [+0.43, +3.32] pp`, positive on both seeds), but extra loops (`k = 1 → 3`) help `M5` less than neutral-trained `M4` (`[M5(3) − M5(1)] − [M4(3) − M4(1)] = -1.16 pp`, `95% CI [-2.89, +0.59] pp`, negative on both matched seeds: `-1.06` / `-1.26 pp`), ruling out synergy $\ge 3.0\text{ pp}$.
- **93% of `M5`'s gain happens on Pass 1:** `M5(1)` beats `M3` by **`+1.75 pp`** at identical 16-layer compute, while looping `k = 1 → 3` leaves `M5` flat (`+0.12 pp`).
- **Neutral-trained `M4` shows modest loop gains across both seeds:** Across Seeds 42 and 137, neutral `FineWeb-Edu` loop training drops `k = 1` Near-OOD accuracy modestly (`39.32%` vs. base `M2`'s `40.49%`; `-2.15 pp` on Seed 42, `-0.19 pp` on Seed 137), after which `k = 3` adds **`+1.29 pp`** (`40.61%`, `95% CI [+0.19, +2.42] pp`).
- **Proposed mechanism:** The small change in validation loss (`0.0014–0.0023` nats), small learned gates (`|α| = 0.043`), and high mean cosine similarity between successive prompt-final states ($\ge 0.9995$) suggest that uniform $k \in \{1, 2, 3\}$ SFT may regularize Pass 1. The primary synergy verdict holds under lenient scoring. Pass 1 still accounts for `97%` of the estimated gain over `M3`, though the `95%` CI for `M5(1) − M3` now includes zero (`[-0.04, +2.84] pp`).

> **Companion files:** Locked V1 specs in [`docs/decisions.md`](./decisions.md), execution logs in [`docs/progress-log.md`](./progress-log.md), and complete 22-run tables & charts in [`results/README.md`](../results/README.md).

---

## 1. Experiment Setup

### 1.1 2×2 Matrix and Scaling Anchors

All four 1B students start from `allenai/OLMo-2-0425-1B` (16 layers, ~1.485B params, QK-Norm, shared tokenizer).

| | **Standard (`16L`, Fixed)** | **Looped (`4 + 8×k + 4`)** |
| :--- | :---: | :---: |
| **No CoT Distillation** *(Base / Neutral)* | **`M2`** — Unmodified base (floor) | **`M4`** — Looped on `FineWeb-Edu` ($N$ tokens) |
| **32B Distilled CoT** *(`BGQA` + `TabFact`)* | **`M3`** — Standard 16L SFT ($N$ tokens) | **`M5`** — Looped on 32B CoT ($N$ tokens) |

Three instruction-tuned models from the same family provide scaling anchors: **`32B` (`M1`, `allenai/OLMo-2-0325-32B-Instruct`, 64L)** as ceiling and CoT teacher (`3-shot` on `BoardgameQA`, `0-shot` elsewhere), **`13B` (`allenai/OLMo-2-1124-13B-Instruct`, 40L, `0-shot`)** matching $k = 4$ depth, and **`7B` (`allenai/OLMo-2-1124-7B-Instruct`, 32L, `0-shot`)** matching $k = 3$ depth. Because the models without CoT fine-tuning (`M2`, `M4`) rarely output `Final Answer:` without examples, I evaluated them in both **`3-shot` CoT** (primary floor and fair `M4 − M2` comparison) and **`0-shot` CoT**; fine-tuned `M3` and `M5` ran **`0-shot` CoT** matching their SFT format.

### 1.2 Four-Tier Evaluation Ladder and Decision Criteria

CoT students (`M3`, `M5`) trained solely on two non-math reasoning tasks—multi-hop rule deduction (`BoardgameQA`) and table verification (`TabFact`)—while `M2` remained untouched and `M4` trained on neutral `FineWeb-Edu`. All models, including the three instruction-tuned models, were tested on `5,811` held-out items spanning four tiers of increasing distance from training:

| Tier *(What It Tests)* | Benchmark | `n` | Details |
| :--- | :--- | :---: | :--- |
| **In-Domain** *(absorption of trained tasks)* | `BoardgameQA test` | `500` | Stratified across 15 subsets (`68` d1, `364` d2, `68` d3) |
| **In-Domain** *(absorption of trained tasks)* | `TabFact test-complex` | `1,000` | Balanced `500` entailed / `500` refuted (`659` tables) |
| **Near-OOD — Primary** *(unseen non-math reasoning)* | `BBH` (5 subtasks) | `1,250` | `250`/subtask with verified headroom |
| **Near-OOD — Primary** *(unseen non-math reasoning)* | `ARC-Challenge test` | `1,172` | Multi-step science MCQ (`A`–`E`) |
| **Far-OOD — Secondary** *(unseen math transfer)* | `GSM8K test` | `1,319` | Grade-school math word problems |
| **Factual Control** *(catastrophic forgetting check)* | `MMLU` (stratified) | `570` | `10` questions × `57` subjects |

All statistical rules were locked in [`docs/decisions.md`](./decisions.md) before evaluation. Claiming synergy on the primary endpoint (**pooled Near-OOD**, `50% BBH + 50% ARC-Challenge`, $N = 2{,}422$) requires *both* **$H_1$** ($M_5(3) - M_3 > 0$) and **$H_2$** ($[M_5(3) - M_5(1)] - [M_4(3) - M_4(1)] > 0$) to pass a 10,000-resample stratified paired bootstrap (`95%` lower bound $> 0$ on seed-averaged item scores, plus positive point estimates on each seed). Practical significance was pre-specified at **`3.0 pp`** (relative to the `15–37 pp` `M2 → 7B` headroom); a CI spanning `0` with upper bound $< 3.0\text{ pp}$ rules out meaningful synergy.

---

## 2. Architecture and Training

### 2.1 Looped Retrofit (`LoopedOLMo2`)

`OLMo-2-1B`'s 16 layers split into a **4-layer Prelude** (`0..3`), an **8-layer Core** (`4..11`, repeated $k$ times), and a **4-layer Coda** (`12..15`), matching `7B` depth at $k = 3$ and `13B` at $k = 4$. Refinement passes $i \ge 2$ use **Option 1** stabilization ([`looped_olmo2.py`](../src/llm_looping/models/looped_olmo2.py)):

$$
\begin{aligned}
e &= \mathrm{Prelude}(x_{\mathrm{embed}}), \qquad h^{(1)} = \mathrm{Core}(e) \\\\
x_{\mathrm{in}}^{(i)} &= h^{(i-1)} + \beta \odot e + s_{\mathrm{step}} \qquad (i = 2, \dots, k) \\\\
h^{(i)} &= h^{(i-1)} + \tanh(a) \odot \bigl(\mathrm{Core}(x_{\mathrm{in}}^{(i)}) - x_{\mathrm{in}}^{(i)}\bigr)
\end{aligned}
$$

- **Pass-1 identity:** Pass 1 runs unmodified $\mathrm{Core}(e)$, matching base `Olmo2ForCausalLM` identically across all $k$ when $a = 0$.
- **Signed gate & prelude anchor:** Per-channel $\alpha = \tanh(a) \in (-1, 1)$ scales only the core's residual delta, while $\beta \odot e$ tethers deeper passes to the prelude state.
- **Depth-agnostic step & KV cache:** One shared vector $s_{\mathrm{step}} \in \mathbb{R}^{2048}$ supports extrapolation to $k = 4+$, and [`PerLoopKVCache`](../src/llm_looping/models/kv_cache.py) keeps separate slots per `(layer, loop_step)`. Total overhead: **`6,144` parameters** (`0.0004%`).

### 2.2 Data, Calibration Pilot, and Matched Training

Everything ran programmatically with zero manual curation; full upstream audits, pilot logs, and epoch curves live in [`results/04_training_and_probes.md`](../results/04_training_and_probes.md) and [`results/05_stage1_and_stage2_summary.md`](../results/05_stage1_and_stage2_summary.md). Because `M4`'s `+1.91 pp` Near-OOD loop gain on Seed 42 met the pre-registered trigger, I also ran the second `M4` seed (`137`) alongside `M3` and `M5`.

| Component | Locked V1 Setup |
| :--- | :--- |
| **CoT dataset** | `11,269` trained `32B` traces (`5,648` `BoardgameQA`: `4,266` proved/disproved proof-checked + `1,382` `unknown` exact-label matched; `5,648` `TabFact` balanced; minus 27 prompts $> 1536$ tok) |
| **Neutral control (`M4`)** | Pure `FineWeb-Edu`, exact `(prompt + completion)` length-matched per item (prompt masked `-100`), 13-gram decontaminated |
| **Hygiene & parity** | `0` split/exemplar overlap (`splitlint`); on `M2`, greedy PyTorch evaluation (`max_new_tokens = 1024`) scored `0.07 pp` above `vLLM` (McNemar $p = 0.62$) |
| **Training schedule** | 3 epochs (`1,059` steps, batch `32`, `7.85M` supervised tokens, `max_seq_len = 1536`), `fp32` master / `bf16` autocast `AdamW8bit` |
| **Stabilizer schedule** | `a_init = 0.05` (150-step freeze + 25-step ramp); peak LRs `2e-5` (backbone), `1e-3` ($a$), `5e-4` ($\beta, s_{\mathrm{step}}$); uniform $k \in \{1, 2, 3\}$ |
| **Completed runs** | `M3`, `M4`, and `M5` (Seeds 42, 137); `22` evaluation runs (`127,842` locked predictions, including `M2` and `7B`/`13B`/`32B` anchors) |

An initial $a_{\text{init}} = 0$ pilot stalled from step-0 gradient starvation (`mean(|α|) = 0.015`), so a Step-0 probe selected **`a_init = 0.05`** with a 150-step freeze so `Core` adapts before $a$ updates. `M3` and `M5` reached minimum validation loss at Epoch 2 (`0.284`). At the pre-registered Epoch-3 checkpoints, validation loss rose to `0.323` and dev exact-match accuracy ranged from `71%` to `74%`. By Epoch 3, `M5`'s $k = 1$ vs. $k = 3$ val-loss gap was tiny (`0.0014–0.0023` nats, `|α| = 0.043`), while `M4`'s gate decayed to `0.025` (`0.0255` on Seed 42, `0.0254` on Seed 137; Epoch-3 val loss `2.6094` and `2.6036`).

---

## 3. Main Results

All primary numbers use the strict `Final Answer:` parser (`0%` on parse failure). Full 22-run tables (including `k = 2, 4` and `0-shot` base runs) live in [`results/01_overall_accuracy.md`](../results/01_overall_accuracy.md) and [`results/02_benchmark_breakdowns.md`](../results/02_benchmark_breakdowns.md).

![Raw accuracy across all 7 models and 6 benchmarks on Seed 42](../results/figures/seed42_all_benchmarks_combined.svg)

### 3.1 Core Leaderboard

| Model | Prompt | `k` | TFLOPs/prob | `BGQA` | `TabFact` | `BBH` | `ARC-C` | `GSM8K` | `MMLU` | `In-Domain` | `Near-OOD` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `32B` (`M1`) | `canon` | 1 | `32.92` | `59.4%` | `82.4%` | `78.9%` | `92.6%` | `92.4%` | `75.1%` | `70.9%` | `85.7%` |
| `13B` | `0shot` | 1 | `12.15` | `45.8%` | `74.0%` | `69.7%` | `85.3%` | `89.4%` | `65.1%` | `59.9%` | `77.5%` |
| `7B` | `0shot` | 1 | `5.66` | `41.4%` | `62.4%` | `60.6%` | `77.6%` | `86.2%` | `60.4%` | `51.9%` | `69.1%` |
| `M2` | `3shot` | 1 | `2.04` | `33.4%` | `44.4%` | `40.9%` | `40.1%` | `26.7%` | `20.4%` | `38.9%` | `40.5%` |
| `M3` *(2-seed)* | `0shot` | 1 | `1.16` | `63.1%` | `61.7%` | `37.3%` | `26.8%` | `30.9%` | `27.8%` | `62.4%` | `32.1%` |
| `M4` *(2-seed)* | `3shot` | 1 | `3.39` | `30.2%` | `48.7%` | `38.9%` | `39.8%` | `29.8%` | `24.1%` | `39.5%` | `39.3%` |
| `M4` *(2-seed)* | `3shot` | 3 | `6.41` | `29.2%` | `47.6%` | `40.0%` | `41.2%` | `29.6%` | `24.7%` | `38.4%` | `40.6%` |
| `M5` *(2-seed)* | `0shot` | 1 | `1.17` | `63.7%` | `62.5%` | `39.8%` | `27.9%` | `30.1%` | `28.2%` | `63.1%` | `33.8%` |
| `M5` *(2-seed)* | `0shot` | 3 | `2.13` | `64.0%` | `61.8%` | `39.2%` | `28.6%` | `30.4%` | `28.4%` | `62.9%` | `33.9%` |

*Strict `0-shot` base runs (`M2` `0.0%`, `M4` `0.1%`) are analyzed under lenient scoring in Section 5; full `k = 1–4` curves below plot Seed 42 for looped arms (all `k` present) alongside 2-seed `M3`, while Sections 3.1–3.2 report two-seed means at `k ∈ {1, 3}`.*

### 3.2 Primary Endpoint: Pooled Near-OOD

![Test-time loop scaling across all four benchmark tiers (Seed-42 full k = 1–4 sweeps and 2-seed M3)](../results/figures/accuracy_vs_k.svg)

| Pooled Near-OOD Contrast | Diff | `95%` CI | One-sided bootstrap $p$ (≤ 0) | Per-Seed (`pp`) | Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **$H_1$:** $M_5(3) - M_3$ (`0-shot`) | `+1.88 pp` | `[+0.43, +3.32]` | `0.0042` | `+1.86` / `+1.89` | Consistent edge over `M3` |
| **$H_2$:** $[M_5(3)-M_5(1)] - [M_4(3)-M_4(1)]$ | `-1.16 pp` | `[-2.89, +0.59]` | `0.8987` | `-1.06` / `-1.26` | Rules out $\ge 3.0\text{ pp}$ synergy |
| $M_5(3) - M_5(1)$ (`0-shot`) | `+0.12 pp` | `[-1.27, +1.52]` | `0.4389` | `+0.85` / `-0.60` | Flat across test loops |
| $M_4(3) - M_4(1)$ (`3-shot`, 2-seed) | `+1.29 pp` | `[+0.19, +2.42]` | `0.0123` | `+1.91` / `+0.66` | Positive loop gain on both seeds |
| **Draft:** $M_5(1) - M_3$ (`0-shot`) | `+1.75 pp` | `[+0.32, +3.22]` | `0.0093` | `+1.02` / `+2.49` | `93%` of $H_1$ at `k=1` |

- **`M5`'s gain lives on Pass 1:** `M5(1)` reaches `39.4%` of the teacher's Near-OOD accuracy and captures `93%` of `M5(3)`'s edge over `M3` at the same 16-layer cost as `M3` (`2.56 GFLOPs/tok`). The secondary all-`0-shot` 2×2 interaction is `+1.75 pp` (`[+0.31, +3.19]`, with two-seed `M4` `0-shot`). The gain from extra loops flips sign across seeds, and Seed-42 accuracy dips slightly at unseen `k = 4` (`33.90%`).
- **`M4` scales modestly across both seeds:** Neutral loop training drops `M4(1)` `-1.17 pp` below `M2` `3-shot` on average (`-2.15 pp` on Seed 42, `-0.19 pp` on Seed 137), and looping to `k = 3` adds `+1.29 pp` (`+1.91` / `+0.66 pp`), matching `M2` overall (`40.6%` vs. `40.5%`, beating `M2` on `ARC-Challenge`). On Seed 42's full sweep, `k = 1 → 2 → 3` climbs monotonically (`38.3% → 39.4% → 40.3%`) before easing at unseen `k = 4` (`39.4%`).
- **Compute favors `M5(1)` and exposes `M4`'s EOS runaway:** `M5(3)` nearly doubles problem compute over `M5(1)` (`2.13` vs. `1.17 TFLOPs/prob`) for `+0.12 pp`. Worse, `M4(3)` `3-shot` burns **`6.41 TFLOPs/prob`**—exceeding `7B-Instruct` (`5.66`)—because web-text training never teaches EOS stopping after `Final Answer:`, causing `M4` to hallucinate follow-up questions to `1,024` tokens (`1,363` mean total tokens vs. `452` for `M5(3)`).

![Pooled Near-OOD accuracy versus forward compute in GFLOPs per token and TFLOPs per problem (Seed-42 k = 1–4 sweeps and 2-seed M3)](../results/figures/accuracy_vs_flops.svg)

### 3.3 Other Evaluation Tiers

![Zoomed view of 1B student arms across all six benchmarks on Seed 42](../results/figures/seed42_1b_students_zoom.svg)

- **In-Domain (`BoardgameQA` & `TabFact`):** Distillation adds `+23–24 pp` over `M2` `3-shot`, with `M5(3)` and `M3` essentially tied (`+0.50 pp`). On `BoardgameQA`, both CoT students (`63–64%`) beat the `32B` teacher (`59.4%`). On the `132` items labeled `"unknown"`, student recall was `54–62%` across the reported runs, compared with `28%` for the teacher. Depth 3 (`n = 68`) shows a suggestive upward loop trend on `M5` (Seed 42: `51.5% → 54.4% → 57.4%` for `k = 1, 3, 4`; Seed 137: `45.6% → 48.5%`), though underpowered. On `TabFact`, distillation fixes `M2`'s positive-class collapse (`84.8%` entailed / `4.0%` refuted) and matches `7B-Instruct`.
- **Far-OOD Math (`GSM8K`):** Non-math SFT lifts strict accuracy from `26.7%` (`M2`) to `30–31%` (`M3`, `M5`)—and to `36–39%` on strictly parsed items—with no loop synergy ($H_1$: `-0.49 pp`, $H_2$: `+0.42 pp`). Neutral `M4` gains `+2.96 pp` over `M2` across seeds (`29.6%` at `k = 3`, `29.8%` at `k = 1`), coming entirely from `FineWeb-Edu` training at `k = 1`.
- **Factual Control (`MMLU`):** No catastrophic forgetting: `M3` and `M5` beat `M2` `3-shot` by `+7.5–8.1 pp` with no significant gap between them (`+0.61 pp`), and `M4` gains `+4.39 pp`.

![BoardgameQA test accuracy broken down by rule depth 1, 2, and 3](../results/figures/boardgameqa_by_depth.svg)

---

## 4. Why Looping Didn't Scale: Evidence and Proposed Mechanism

Three lines of evidence suggest a Pass-1 shortcut in `M5`. I measured prompt-final activations on `150` stratified held-out `0-shot` prompts (Seed 42, `max_k = 4`; [`results/04_training_and_probes.md`](../results/04_training_and_probes.md)):

1. **Behavioral dominance on Pass 1:** `93%` of `M5(3)`'s strict Near-OOD advantage over `M3` (`+1.75` of `+1.88 pp`) is already present at `k = 1`, while extra passes average `+0.12 pp`.
2. **Whole-sequence validation loss:** Of `500` validation prompts, `347` yielded verified CoT traces. After truncation to `1,536` tokens, `345` traces retained `78,610` supervised tokens. Across those tokens, `M5`'s Epoch-3 cross-entropy fell by just `0.0014` nats (Seed 42) and `0.0023` nats (Seed 137) from `k = 1` (`0.3231` / `0.3251`) to `k = 3` (`0.3218` / `0.3228`). Pass 1 was already close to `M3` (`0.3235` / `0.3247`).
3. **Small learned gates & near-identity transitions:** Both looped models finish with small residual gates (`|α| = 0.043` for `M5`, `0.025` for `M4`). On each of Passes 2–4, the mean cosine similarity between consecutive prompt-final hidden states was at least `0.9995` for both models.

![Mechanistic activation probe trajectories across loop steps 1 through 4 for M2, M4, and M5](../results/figures/loop_probes_trajectories.svg)

| Model *(Prompt-Final / 1st Gen Token)* | Mean cosine vs. previous pass *(range, 2–4)* | Top-1 Prob *(Pass 1 → 4)* | Entropy *(Pass 1 → 4, nats)* | $D_{\mathrm{KL}}(p^{(4)} \parallel p^{(1)})$ (nats) | Mean $\lvert\alpha\rvert$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M2` *(unlooped)* | `1.00000` | `26.72% → 26.72%` | `4.027 → 4.027` | `0.0000` | `0.0000` |
| `M4` *(neutral)* | `0.99977–0.99979` | `24.07% → 25.06%` | `3.937 → 3.890` | `0.0237` | `0.0255` |
| `M5` *(CoT)* | `0.99953–0.99959` | `80.87% → 79.27%` | `0.510 → 0.536` | `0.0054` | `0.0431` |

- **Supporting first-token probe observations (and their scope):** These probes project $h^{(i)}$ at the **prompt-final position** (predicting the first generated token). There, `M4` monotonically *sharpens* its distribution (largest KL shifts on `ARC-Challenge` and `MMLU`), whereas `M5` starts highly confident and slightly *softens* across Passes 2–4. Crucially, `149/150` of `M5`'s Step-1 top-1 predictions are CoT opening boilerplate (`"To"`: 78, `"Step"`: 47, `"We"`: 24), so low first-token entropy reflects SFT format lock-in and cannot by itself establish whole-trace reasoning saturation.
- **Proposed explanation (Pass-1 core regularization):** Taken together, these observations suggest an optimization shortcut: uniform $k \in \{1, 2, 3\}$ sends one-third of micro-batches through $k = 1$, forcing Pass 1 of `Core` to solve the full CoT trace alone. With `a_init = 0.05` over only `1,059` steps, training likely minimizes loss on Pass 1 and treats Passes 2–3 as small perturbations—implicitly regularizing `Core` weights on Pass 1 (`+1.75 pp` over `M3`) rather than learning multi-step latent refinement.

---

## 5. Error Analysis and Parser Sensitivity

An audit of all `127,842` raw predictions ([`results/03_parse_failures_and_lenient.md`](../results/03_parse_failures_and_lenient.md)) revealed three common patterns:

- **`0-shot` format failures:** The strict parser failed to extract a valid answer from over `99.7%` of `M2` and `M4` zero-shot outputs. Most lacked a `Final Answer:` delimiter.
- **SFT domain-label leakage & option text:** Narrow two-task SFT leaks `"unknown"` / `"incorrect"` onto `ARC-Challenge` (`18–24%` fail) and `GSM8K` (`17–22%` fail), and writes full MCQ option text (`Final Answer: trees`) instead of letters (`C`).
- **Repetition at the token limit:** In the `1B` runs in Table 2A, `84–94%` of outputs that reached `1,024` tokens **and** failed strict parsing had more than `30%` repeated 6-grams. Excluding pairs with a truncated parse failure on either side preserved the direction of all six Near-OOD comparisons in Table 2B: `M5(3) − M3` was `+1.59` / `+1.95 pp`, `M5(3) − M5(1)` was `+0.92` / `-0.58 pp`, and `M4(3) − M4(1)` was `+1.44 pp` on `2,302` pairs (Seed 42) and `+0.68 pp` on `2,335` pairs (Seed 137).

On `M4` `3-shot` Near-OOD, the strict parser extracted a valid answer from `93.2–96.6%` of outputs at the token limit (Seed 42: `1,127 / 1,209` at `k = 1` and `1,256 / 1,322` at `k = 3`, with `174` and `202` multi-delimiter outputs; Seed 137: `1,242 / 1,302` and `1,362 / 1,410`, with `103` and `140` multi-delimiter outputs), using the last `Final Answer:` delimiter. Excluding *all* outputs at the limit removes over `62%` of Near-OOD, leaving only `903` pairs on Seed 42 (`+0.76 pp`, `319 / 1,172` ARC-Challenge) and `776` pairs on Seed 137 (`+0.11 pp`, `242 / 1,172` ARC-Challenge).

An offline lenient re-scorer ([`rescore_lenient_sensitivity.py`](../scripts/rescore_lenient_sensitivity.py)) recovers unique MCQ option-text matches and explicit cues (`#### <num>`, `The answer is ...`) across all 22 runs while still rejecting SFT abstentions (`unknown`, `not possible`):

| Pooled Near-OOD Contrast | Strict *(Primary)* | Full Lenient *(All 22 Runs)* |
| :--- | :---: | :---: |
| **$H_1$:** $M_5(3) - M_3$ (`0-shot`) | `+1.88 pp` `[+0.43, +3.32]` | `+1.45 pp` `[+0.01, +2.89]` |
| **$H_2$:** $[M_5(3)-M_5(1)] - [M_4(3)-M_4(1)]$ | `-1.16 pp` `[-2.89, +0.59]` | `-1.33 pp` `[-3.12, +0.47]` |
| $M_5(3) - M_5(1)$ (`0-shot`) | `+0.12 pp` `[-1.27, +1.52]` | `+0.04 pp` `[-1.37, +1.44]` |
| $M_4(3) - M_4(1)$ (`3-shot`) | `+1.29 pp` `[+0.19, +2.42]` | `+1.37 pp` `[+0.27, +2.50]` |
| **Draft:** $M_5(1) - M_3$ (`0-shot`) | `+1.75 pp` `[+0.32, +3.22]` | `+1.41 pp` `[-0.04, +2.84]` |

Under lenient scoring, `M2` and `M4` reach `~24–25%` overall `0-shot` accuracy. On Near-OOD, `M4` gains `+1.37 pp` across both seeds with `3-shot` prompts, while its `0-shot` accuracy stays flat-to-slightly-down (`23.1%` at `k = 1` on Seed 42 vs. `22.7%` two-seed mean at `k = 3`: `22.5%` / `23.0%`). The **primary synergy verdict** holds ($H_1$ positive, $H_2$ rules out $\ge 3.0\text{ pp}$ synergy, `M5` flat across loops). `M5(1)` still accounts for **97%** of lenient $H_1$ (`+1.41` of `+1.45 pp`), though the `M5(1) − M3` 95% CI now includes zero (`[-0.04, +2.84] pp`).

---

## 6. Discussion, Limitations, and Next Steps

**Base vs. Instruct starting point:** Starting from `OLMo-2-0425-1B-Instruct` could reduce prompt asymmetry, improve EOS behavior, and mitigate OOD label leakage.

**Limitations:**
- **Seed coverage:** All three trained arms (`M3`, `M4`, `M5`) now have matched two-seed coverage (`Seeds 42, 137`) at the primary `k ∈ {1, 3}` contrasts. However, `M5(3) − M5(1)` flipped sign across two seeds (`+0.85` / `-0.60 pp`) and `M4(3) − M4(1)` varied in magnitude (`+1.91` / `+0.66 pp`); resolving sub-1 pp slopes requires 3–5 seeds, though `M5`'s upper CI (`+1.52 pp`) and matched $H_2$'s upper CI (`+0.59 pp`) already rule out large loop gains or synergy. Full `k = 2, 4` sweeps and mechanistic probes remain Seed-42 only.
- **Short budget & Epoch-3 drift:** `7.85M` tokens left `|α|` small (`0.025–0.043`) and over-sharpened Epoch-3 val loss (`0.323` vs. Epoch-2 `0.284`).
- **Narrow SFT mix & greedy decoding:** Two-task SFT pulled `M3`/`M5` below `M2` `3-shot` on `ARC-Challenge` (`27–29%` vs. `40.1%`), and sampling-based test-time compute was not tested.

**V2 directions:**
- **Break the Pass-1 shortcut:** Continually loop-pretrain on `50M–500M` neutral tokens until `|α|` opens and `val_loss(k = 3)` clearly beats `k = 1` *before* CoT SFT; combine with loop-weighted deep supervision ($k \in \{2, 3, 4\}$) or a gated linear bridge projection.
- **Prevent OOD format collapse:** Add a `5–10%` general instruction/MCQ replay buffer identically across arms, or run an Instruct replication arm.
- **Test Epoch-2 checkpoints & deeper multi-hop splits:** Check whether lower-saturation Epoch-2 checkpoints scale better across $k$, and expand `BoardgameQA` Depth 3–5 ($n \ge 500$).
- **Architectural ablations ([`docs/decisions.md`](./decisions.md) §7):** Loop placement (early/middle/late), truncated vs. full BPTT, and hybrid attention backbones.

---

## Companion Artifacts

All tracked specs, raw tables, and SVGs live in [`docs/decisions.md`](./decisions.md), [`docs/progress-log.md`](./progress-log.md), [`docs/project-flowchart.html`](./project-flowchart.html), and [`results/README.md`](../results/README.md). Raw predictions (`127,842` rows), training JSONLs, and interactive `evalscope` dashboards are archived under gitignored `artifacts/` and `MyDrive/llm-looping/`.

<details>
<summary>Regenerate Stage 6 statistics, lenient sensitivity, and SVG figures locally</summary>

```bash
.venv/bin/python scripts/analyze_evals.py \
  --predictions artifacts/stage6/eval_predictions.parquet \
  --candidates-parquet artifacts/stage1_candidates/stage1_candidate_items.parquet \
  --splitlint-audit artifacts/splitlint_audit.json \
  --output-json artifacts/stage6/stage6_analysis_summary.json \
  --output-markdown artifacts/stage6/stage6_summary.md \
  --evalscope-dir artifacts/stage6/evalscope

.venv/bin/python scripts/rescore_lenient_sensitivity.py \
  --predictions artifacts/stage6/eval_predictions.parquet \
  --candidates artifacts/stage1_candidates/stage1_candidate_items.parquet \
  --output-dir artifacts/stage6/lenient_sensitivity

.venv/bin/python scripts/plot_results.py \
  --analysis-json artifacts/stage6/stage6_analysis_summary.json \
  --loop-probes artifacts/stage6/loop_probes.parquet \
  --output-dir results/figures

.venv/bin/python scripts/plot_seed42_results.py \
  --predictions artifacts/stage6/eval_predictions.parquet \
  --output-dir results/figures
```

</details>
