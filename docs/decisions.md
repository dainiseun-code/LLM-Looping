# Project Decisions Log — Looped Transformer Distillation

> **Update Policy:** This file is change-controlled. It must **only** be updated when explicitly requested by the user, and **only** with the specific narrow additions they accept.

---

## 1. Research Objective & Experimental Comparisons
- **Goal:** Evaluate whether retrofitting a small pretrained transformer into a looped (recurrent-depth) transformer and training it via offline teacher distillation yields better reasoning performance and test-time scaling than standard fine-tuning under a matched data and training budget.
- **Comparison Matrix (5 core models + 2 depth-matched zero-shot references):**
  1. **M1 — Teacher (`allenai/OLMo-2-0325-32B-Instruct`, 64L):** Evaluated once on the held-out test suite to establish the upper performance ceiling (% of teacher ability recovered; 0-shot chat on 5 benchmarks and 3-shot `valid` exemplars on `BoardgameQA`). Also generates the Stage 2 offline CoT dataset on training splits (3-shot exemplars on `BoardgameQA` stripped to 0-shot before training students).
  2. **Mid-Scale Zero-Shot References (`allenai/OLMo-2-1124-7B-Instruct` [32L] & `allenai/OLMo-2-1124-13B-Instruct` [40L], zero-shot):** Off-the-shelf general-purpose 7B (matching $k=3$ effective depth) and 13B (matching $k=4$ effective depth) models evaluated once on the held-out test suite as intermediate scaling benchmarks against `M3`, `M4`, and `M5` (noting explicitly that they are zero-shot rather than fine-tuned in-domain).
  3. **M2 — Base Student, Unmodified (`allenai/OLMo-2-0425-1B`):** Pretrained base model evaluated under **both 3-shot CoT** (primary reasoning floor without format failure) **and 0-shot CoT** (exact prompt match against `M3`/`M5`) to establish the starting floor before distillation or looping.
  4. **M3 — Base Student, Standard Fine-Tuned (`allenai/OLMo-2-0425-1B`):** Standard 16L full fine-tuning on the 32B distilled CoT dataset ($N$ tokens); isolates the gain from teacher distillation alone.
  5. **M4 — Base Student, Looped Base (`allenai/OLMo-2-0425-1B`):** Retrofitted into a looped transformer and loop-trained on **100% pure neutral pretraining-style text** (`HuggingFaceFW/fineweb-edu`, matched $N$ tokens and steps, no teacher traces or formatting/instruct mix); isolates working recurrent depth *without* teacher distillation across $k = 1, 2, 3, 4\dots$ loops (evaluated with **3-shot CoT** for the primary `M4` scaling curve and `M4 − M2` comparison, plus **0-shot CoT** at $k \in \{1, 3\}$ for the secondary zero-shot 2×2 contrast).
  6. **M5 — Base Student, Looped + Fine-Tuned (`allenai/OLMo-2-0425-1B`):** Retrofitted into a looped transformer and trained *while looping* on the 32B distilled CoT dataset (matched $N$ tokens); evaluated across $k = 1, 2, 3, 4\dots$ loops to isolate the combined effect and synergy of distillation + recurrent depth.
- **2×2 Factorial Experimental Structure (Setup A — True Synergy Test, `M2`–`M5`):**

  | | **Standard (No Loops, 16L)** | **Looped (`4 + 8×k + 4`)** |
  | :--- | :---: | :---: |
  | **No Distillation** *(Base / Neutral Text)* | **`M2`** *(Unmodified Base floor)* | **`M4`** *(Looped Base — neutral text, $N$ tokens)* |
  | **32B Distilled CoT** *(`BoardgameQA + TabFact`)* | **`M3`** *(Standard FT, $N$ tokens)* | **`M5`** *(Looped + Fine-Tuned, $N$ tokens)* |

  - `M2 → M3` isolates teacher distillation alone.
  - `M2 → M4` isolates working recurrent depth alone (no distillation).
  - `M4 → M5` isolates the gain of 32B distillation on top of a working looped architecture.
  - `M3 → M5` isolates the gain of recurrent depth on top of 32B distillation (matched token budget $N$).
  - **Pre-Registered Primary Endpoint & Co-Primary Synergy Test (Intersection-Union Test at $k = 3$):** Evaluated on pooled **Near-OOD** accuracy (`50% BBH + 50% ARC-Challenge`, equal benchmark weight; `Far-OOD` `GSM8K` is the designated secondary far-transfer endpoint). Claiming synergistic benefit requires **both** paired-bootstrap 95% lower CI bounds to exceed `0` on seed-averaged per-item scores (plus point estimates `> 0` on each individual seed):
    1. **`M5(3) − M3 > 0`** (0-shot head-to-head superiority over standard 16L fine-tuning), **and**
    2. **`[M5(3) − M5(1)] − [M4(3) − M4(1)] > 0`** (within-checkpoint recurrent scaling contrast).
  - **Smallest Effect Size of Interest (pre-registered before Stage 5):** `3` pp on pooled Near-OOD for both IUT contrasts. Each contrast is reported as positive (95% CI lower bound `> 0`), bounded null (CI includes `0` and upper bound `< 3` pp, ruling out gains `≥ 3` pp), inconclusive (CI includes both `0` and `3` pp), or negative (upper bound `< 0`).
  - **Secondary & Mechanistic Contrasts:** Report **`M5(1) − M3`** (the $k = 1$ shared-core draft penalty) and the all-0-shot 2×2 interaction **`(M5(3) − M4(3)) − (M3 − M2)`**.

---

## 2. Architecture Class & Model Family
- **Architecture Class:** **Pure standard transformer** (all full self-attention + MLP layers).
  - *Relation to task:* Explicitly chosen over hybrid linear-attention/DeltaNet architectures (such as `allenai/olmicro` and `Qwen3.5`) to keep recurrence cleanly isolated to a single variable (depth looping), avoid black-box linear-attention kernels, simplify per-loop KV-cache management, and align directly with existing looped-transformer literature.
- **Model Family:** **Same-family AllenAI OLMo-2 (`allenai/OLMo-2-*`)**.
  - *Relation to task:*
    - **Shared tokenizer:** Keeps tokenization and formatting aligned across teacher and student, and leaves soft-logit KL distillation possible as a future extension.
    - **Depth-vs-width geometry:** `OLMo-2-0425-1B` is shallow and wide (**16 layers**, hidden size `2048`), giving looped depth clear room to help compared to deeper/narrower tiny models. With a 4 / 8 / 4 split, $k = 3$ reaches **32 effective layers** (matching `7B`) and $k = 4$ reaches **40 effective layers** (matching `13B`).
    - **Stability & openness:** Includes **QK-Norm** (helpful for stabilizing attention across repeated loops) and belongs to Ai2's fully open ecosystem (open pretraining data, code, and RLVR-trained Instruct teachers).
    - **Un-distilled base starting point:** Using the pretrained base checkpoint (`OLMo-2-0425-1B` — noting its `Dolmino-Mix-1124` mid-training includes math and FLAN-style data, shared identically across `M2`–`M5`) avoids post-training teacher SFT/RLVR distillation and preserves a clear performance gap between `M2` and `M1`.

---

## 3. Hardware & Compute Allocation
- **Local Machine (MacBook Air M2, 8GB unified memory):** Code development, architecture unit tests, tiny smoke tests (shapes/gradients), diagnostics, plotting, and write-up. No heavy training locally.
- **Cloud GPUs (Modal `H100`/`A100-80GB` + Google Colab L4, 200 monthly credits):**
  - One-time offline teacher generation (`M1 32B` on Modal `H100`/`A100-80GB`) and single-pass test evaluation (`32B` & `13B` on Modal, `7B` & `M2` on Colab L4).
  - Matched full fine-tuning (`M3`, `M4`, `M5`) and unified 1B evaluation across all models on Colab L4.
- **Distillation Pipeline:** **Offline CoT distillation** (teacher and student are never loaded onto the same GPU simultaneously) with **100% automated rejection sampling** (exact ground-truth label match on `TabFact`; exact label match plus deterministic gold-`proof` rule/fact citation check on `BoardgameQA`, with `"unknown"` items exempt and capped at class parity).

---

## 4. Knowledge Domain, Datasets & Evaluation Hygiene
- **Domain Scope (Non-Math Iterative Training → Graduated OOD Transfer Evaluation):** Train strictly on **2 non-math iterative reasoning domains** (rule-based deduction + structured table reasoning), then evaluate across a 4-tier ladder from in-domain to Far-OOD math (`GSM8K`, relative to Stage 2 training data) and factual control (`MMLU`).
  - *Relation to task:* Differentiates the portfolio from saturated math-only fine-tuning, focuses training on multi-hop rule chaining and structured relational comparisons where recurrent depth excels, and directly tests whether a looped core learns a domain-general iterative reasoning mechanism that transfers to unseen domains (`BBH`, `ARC-Challenge`, `GSM8K`) better than standard fine-tuning.
- **Verification Constraint:** **100% programmatic / zero manual review.** All training filtering and evaluation metrics use deterministic pure-text answer keys (exact categorical match, `A/B/C/D` multiple-choice match, exact numeric match, or exact target string match) with no code/SQL execution sandboxes required.
- **Formatting & Evaluation Prompting Rule:** All Stage 2 teacher traces use full step-by-step CoT ending in a unified `Final Answer: ...` delimiter so trained students do not overfit to bare categorical labels during OOD evaluation. At eval time, `M1`/`13B`/`7B` (chat template; plus 3-shot `valid` exemplars for `M1` on `BoardgameQA`) and `M3`/`M5` (0-shot SFT format) run **0-shot CoT**, while raw base models **`M2` and `M4`** run **both 3-shot CoT** (primary reasoning floor in early eval and fair `M4 − M2` comparison) **and 0-shot CoT** (second pass to separate format gain from reasoning gain against zero-shot `M3`/`M5`).
- **Pre-Training Baseline Sweep & Benchmark Lock:** Before Stage 2 CoT generation or Stage 4 training, run **`M1 (32B)`**, **`13B-Instruct`**, **`7B-Instruct`**, and **`M2 (1B Base)`** once (deterministic greedy decoding, `temperature = 0.0`) across candidate held-out test benchmarks to confirm a clean `M2 << 7B << 13B << M1` headroom staircase (avoiding tasks collapsed near `M2` or `7B`), then freeze the 6 held-out test benchmarks.
- **Strict `(train / val) / test` Separation (No Data Leakage):**
  - **Stage 2 Training Data (`train`, Matched Token Budget $N$):**
    - **32B Distilled Reasoning Suite (~10k–12k verified CoT traces, 50/50 task-balanced)** *(used by `M3` & `M5` only; `train` splits only, never held-out `test`)*:
      - **Rule-Based Deduction:** `BoardgameQA` (`train`, pooled across all 15 subsets [`15,000` rows] with numbered `Fact/Rule` IDs; prompted with 3 fixed `valid` exemplars for `M1` generation and stripped to 0-shot before training students; exact label match `proved / disproved / unknown` **plus** deterministic gold-`proof` rule citation check [`"unknown"` exempt]; `2–3` retries allowed on failed depth-3 items only after the proof check passes within-item wrong-label and swapped-rule-ID false-pass validation; capped at `160` per `(depth, subset, label)` cell with `"unknown"` capped at `min(160, mean(proved, disproved))` per subset — never below class parity).
      - **Structured Table Reasoning:** `TabFact` (`train`, oversampled from `92,283` rows; strictly `1` greedy trace per prompt kept on exact label match `entailed / refuted` — never best-of-$n$; capped at `3,000` per class, `≤ 3` traces per `table_id`, and total `TabFact` count capped not to exceed the `BoardgameQA` total within the `5k–6k` per-task target).
      - *Dataset-size note (relevant after Step 1 baseline results):* Any chosen in-domain task must supply $\ge 6\text{k}–7.5\text{k}$ `train` rows to hit ~10k–12k verified traces after rejection sampling. `TabFact` has 92,283 `train` rows; `BoardgameQA` has 1,000 `train` rows per subset (15,000 pooled across all 15 subsets, vs. only 3,000 in `Main-depth1/2/3` alone), so hitting ~6k–7.5k requires pooling across subsets. `BBH` (0 `train`), `ARC-Challenge` (1,119 `train`), and `MMLU` (0 `train`) are too small for in-domain training and remain OOD/control benchmarks only.
    - **Validation Split (`val`, fixed `500` examples — `250` per in-domain task):** Drawn from official `validation` splits where available (otherwise entity-disjoint from `train` and `test`). Store both verified `M1` CoT traces (for overall and per-$k$ validation loss) and unfiltered prompts + ground-truth labels (for fast epoch-to-epoch dev exact-match accuracy checks).
    - **Neutral Pretraining-Style Text Corpus (token-matched $N$)** *(used by `M4` only; zero teacher credits)*:
      - **100% pure `HuggingFaceFW/fineweb-edu`** (`sample-10BT` stream, length-matched per example to `M3`/`M5`'s `(P_j + C_j)` with the first `P_j` tokens masked `-100`, no formatting or instruct mix) to teach `M4` how to loop with exact token/step parity and zero reasoning or format confounders.
  - **Stage 5 Held-Out Evaluation Ladder** *(strictly never trained on; 32B, 13B, and 7B outputs here are scored only, never fed to students; single deterministic greedy pass `temperature = 0.0`, `do_sample = False`, `max_new_tokens = 1024` [fixed in Step 1]; all 1B models `M2`–`M5` run on one unified PyTorch backend [verified against `vLLM` at $k = 1$], with `vLLM` used only for `M1`, `13B`, and `7B`)*:
    - **In-Domain:** `BoardgameQA test` (`500`, stratified by the training subset/depth mix and reported per depth) + `TabFact test-complex` (`1,000` sample)
    - **Near-OOD (Primary Endpoint — `50% BBH + 50% ARC-Challenge`):** `maveriq/bigbenchhard` (BBH) — 5 locked non-collapsed algorithmic subsets (`1,250` total, locked in Step 1 from 8 candidates: `logical_deduction_five_objects`, `logical_deduction_seven_objects`, `navigate`, `web_of_lies`, `boolean_expressions`) + `ARC-Challenge test` (`1,172`)
    - **Far-OOD (Secondary Endpoint — Math Relative to Stage 2 Training Data):** `openai/gsm8k` (`test`, `1,319`) — tests whether non-math iterative training + recurrent depth transfers to quantitative math excluded from Stage 2 distillation
    - **Factual / Memorization Control:** Stratified `MMLU` MCQ subset (`570` questions = `10` per all `57` subjects, fixed in Step 1) — checks for catastrophic forgetting and contrasts compute-bound vs. memory-bound performance.
- **Data Hygiene, Raw Artifacts & Analysis Tooling:**
  - **Pre-training audit (`splitlint`):** Audit combined `train / val / test` tables before Stage 4 for exact prompt duplicates, entity-boundary leakage (e.g., `TabFact` `table_id`), and rejection-sampling class/covariate shift (including `BoardgameQA` `"unknown"` share, within-item proof-check false-pass rates, and read-only `TabFact` table-number overlap); export `audit.json` (supplemented by an n-gram decontamination check on `M4` neutral text).
  - **Saved raw artifacts:** Persist per-question `eval_predictions.parquet` (IDs, benchmark/tier metadata, extracted answers, exact-match flags, prompt/generated token counts), a lightweight ~100–200 prompt activation probe file (`loop_probes.parquet` for per-loop cosine similarity, norm drift, and single-pass logit-lens/early-exit), checkpoint weights (learned gate $\alpha$), and training logs (`train_metrics.jsonl`).
  - **Post-training error analysis (`evalscope`):** Ingest `eval_predictions.parquet` (linked with `splitlint` `audit.json`) for paired bootstrap 95% CIs, McNemar tests, quadrant flips ("loop-rescued" vs. "loop-regressed" items), confusion matrices, BH-FDR verified weak-slice discovery, and interactive standalone HTML snapshots.

---

## 5. Looped Core Architecture & Stabilization (Stage 3)
- **Layer Partition (16-layer `OLMo-2-0425-1B`, indices `0..15`):** **`4 Prelude (1×) → 8 Looped Core (×k) → 4 Coda (1×)`** (`[0..3] → [4..11] × k → [12..15]`).
  - *Relation to task:* Preserves early token-encoding and late output-decoding layers while concentrating recurrent compute in the middle reasoning block, giving exact depth parity with `7B` (32L at $k=3$) and `13B` (40L at $k=4$).
- **Stabilization Mechanism (`M4` & `M5` — Option 1: Identity-Preserving Gated Loop + Prelude Anchor + Step Embedding):**
  - Pass 1 ($i=1$) runs the core unmodified (`h^(1) = Core(e)`, with no pass-1 step embedding), preserving exact pretrained step-0 identity (subsequent $k = 1$ drift of the shared core is measured by `M5(1) − M3`).
  - Passes $i = 2 \dots k$ apply a bounded per-channel residual-delta gate $\alpha = \tanh(a)$ ($a$ initialized to `0.05`, the smallest qualifying value from the Step-0 gate-init probe, frozen for the first 150 steps and then ramped in linearly over 25 steps), a weighted prelude anchor ($\beta \odot e$, $\beta$ initialized to `0`) to prevent representation drift across deep loops, and **one shared refinement-step embedding** (`step_emb`, initialized to `0`, applied on passes $i \ge 2$) so inference extrapolates cleanly to $k = 4, 5, 6$ without hitting untrained embeddings — adding negligible extra parameters (< 0.01% of 1B) to keep `M4` & `M5` parameter-matched with `M3`.
- **Per-Loop KV-Cache (Autoregressive Generation):** Separate KV-cache slot per `(layer, loop_step)` across all 8 core layers (`4 + 8k + 4` cache slots total) to preserve exact attention semantics at every loop iteration.

---

## 6. Training Configuration & Loop Schedule (Stage 4)
- **Training Loop Schedule (`M4` & `M5`):** **Randomized-$k$ training**, sampling $k \in \{1, 2, 3\}$ per batch.
  - *Relation to task:* Forces the core to learn an "anytime" iterative refinement habit using a single trained checkpoint, enabling a clean test-time scaling sweep across $k = 1, 2, 3, 4\dots$ without training separate models per $k$.
- **Backpropagation Through Loops:** **Full BPTT** across all $k$ loop passes, paired with **per-loop gradient checkpointing** to keep VRAM comfortable on a Colab L4.
- **Matched Training Budget (Identical across `M3`, `M4`, and `M5` — all initialized from `M2` Base):**
  - **Dataset Size / Token Budget ($N$):** ~10k–12k auto-verified 32B CoT traces (~5k–6k `BoardgameQA` + ~5k–6k `TabFact`, `TabFact` capped at `BoardgameQA` yield) + fixed `500` `val` examples for `M3` & `M5`; exact supervised-token-matched neutral text (100% `HuggingFaceFW/fineweb-edu` `sample-10BT`) for `M4`.
  - **Schedule, Optimizer & Concrete Hyperparameters (Colab L4):** **3 epochs**, `fp32` master weights with `bf16` mixed-precision autocast, `AdamW8bit` (`betas=(0.9, 0.95)`, `eps=1e-8`, `weight_decay=0.01`; `0.0` decay on norms, biases, $a$, $\beta$, and `step_emb`), **3-group peak LRs** (`2e-5` backbone, `1e-3` gate parameter $a$ (300-step pilot: 150 frozen / 150 unfrozen), `5e-4` $\beta$ and `step_emb`; `5%` linear warmup, cosine decay to `10%` of each group's peak, gated before full runs by an `M5` stability pilot requiring no grad-norm spikes or non-finite values, `mean(|α|) ≥ max(0.02, 0.5·|tanh(a_init)|)`, and `≥ 50%` of gate channels active; `val_loss(k=3) − val_loss(k=1)` and α path efficiency are reported but do not gate, because `M5(3) − M5(1)` is a measured outcome of the synergy test), `max_grad_norm=1.0`, `effective_batch_size=32` (`2×16` micro-batch × grad accum; sample $k \in \{1, 2, 3\}$ per micro-batch for `M4`/`M5`), `max_seq_len=1536` (locked from Stage 2 verified `prompt + CoT` `p99 = 1,445`), completion-only loss masking on `M3`/`M5` matched on exact supervised token count $N$ with `M4`, primary seed `42` plus **required 2nd seed (`137`) on `M3` and `M5`** (evaluated at $k \in \{1, 3\}$) and **conditional 2nd seed on `M4`** ($k \in \{1, 3\}$, triggered if $|M4(3) - M4(1)| \ge 1.0$ pt on Near-OOD or its Seed-1 95% CI excludes `0`).
  - **Loss Tracking & Checkpoint Selection Policy:** Log train loss (every ~10–25 steps) and `val` loss (every 0.5 epoch for `M3`; every 100 steps plus each epoch end for `M4`/`M5`) both overall and broken down by $k \in \{1, 2, 3\}$, plus grad norm, group LRs, and $|\alpha|, |\beta|, \|\text{step\_emb}\|/\|\mathbf{h}\|$. Save checkpoints at **Epochs 1, 2, and 3**. Use **Epoch 3** as the primary matched-budget comparison across `M3`, `M4`, and `M5`; verify dev-set exact-match accuracy (`0-shot` for `M3`/`M5`; `3-shot` or per-$k$ val loss only for `M4`) across Epochs 1–3 as an overfitting sensitivity check rather than blindly selecting minimum validation loss.
- **Status:** All V1 design decisions are now locked.

---

## 7. Out of Scope / Future Things to Implement (> V1)
1. **Hybrid models rather than pure attention models** (e.g., extending the looped retrofit experiment to hybrid linear-attention / Gated DeltaNet + attention architectures).
2. **Experiment with / implement [`allenai/olmicro`](https://github.com/allenai/olmicro)** in a future iteration.
3. **Separate loops for Prelude and Coda** (e.g., `k_pre × k_core × k_coda` rather than keeping Prelude and Coda fixed at `1×`).
4. **Loop-placement ablation** — testing *where* in the layer stack looping helps most (early vs. middle vs. late layers).
5. **Stabilization ablation: Learned Bridge Projection (Option 2, gated near `0` at init) vs. Gated Loop with Prelude Anchor (Option 1).**
6. **Truncated BPTT vs. Full BPTT ablation** (comparing stop-gradient on earlier loops against full backpropagation through all $k$ loops).
7. **Setup B — 1-Stage vs. 2-Stage Curriculum ablation** (comparing `Base → Standard FT → Looped FT` against `Base → Looped FT` under an equal total epoch budget).
