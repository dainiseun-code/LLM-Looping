# Implementation Plan — Looped Transformer Distillation (`LLM-Looping`)

> **Scope:** Concrete engineering architecture, file layout, resolved implementation choices, compute budget, and phased build milestones for V1.  
> **Source of Truth:** All locked scientific decisions live in [`docs/decisions.md`](./decisions.md). Do not implement `> V1` items from Section 7 of `docs/decisions.md` unless explicitly requested.

---

## 1. Repository Layout & Packaging

We structure the repo as a lightweight installable Python package (`pyproject.toml` + `src/llm_looping/`) paired with thin Colab runner notebooks/scripts so local unit tests (MacBook Air M2) and cloud GPU runs (Colab) execute the exact same code via `pip install -e .`.

```text
LLM-Looping/
├── AGENTS.md
├── pyproject.toml                     # Core deps (torch, transformers, datasets, polars, pyarrow); optional [colab] extra (vllm, bitsandbytes)
├── docs/
│   ├── decisions.md                   # Locked V1 scientific spec (change-controlled)
│   ├── implementation-plan.md         # This file — concrete engineering blueprint
│   ├── Plan Review.md                 # Pre-build adversarial review & consensus log
│   └── project-flowchart.html         # Interactive 6-stage / 5-model visual flowchart
├── src/llm_looping/
│   ├── __init__.py
│   ├── cli.py                         # Thin CLI entrypoints (eval, gen-cot, prep-neutral, pilot, train, probe)
│   ├── config.py                      # Dataclass / YAML configs for models, evals, and training
│   ├── data/
│   │   ├── benchmarks.py              # Dataset loaders (BoardgameQA w/ Fact/Rule IDs, TabFact, BBH, ARC-C, GSM8K, MMLU)
│   │   ├── prompts.py                 # Shared plain-text SFT/0-shot/3-shot CoT prompt builders + chat wrapper for M1/7B
│   │   ├── parsing.py                 # Deterministic `Final Answer: ...` extractor, proof-citation checker & scorers
│   │   ├── cot_gen.py                 # Stage 2 M1 offline CoT generation, proof validation, depth-3 retries & cell caps
│   │   └── neutral_match.py           # Stage 2 M4 FineWeb-Edu (P_j + C_j) length-matched builder
│   ├── models/
│   │   ├── looped_olmo2.py            # 4 Prelude -> 8 Core (x k) -> 4 Coda wrapper + tanh(a) gate, beta anchor & step_emb
│   │   ├── kv_cache.py                # Per-loop (layer, loop_step) KV-cache for autoregressive generation
│   │   └── probes.py                  # Activation hooks for cosine similarity, norm drift, and logit-lens
│   ├── eval/
│   │   ├── runner.py                  # Unified eval orchestrator -> eval_predictions.parquet
│   │   ├── vllm_backend.py            # Fast greedy generation for M1 (13B) and 7B-Instruct (+ Step 1 parity check)
│   │   └── looped_backend.py          # Unified PyTorch greedy backend for all 1B models (M2, M3 at k=1; M4, M5 at k=1..4+)
│   └── train/
│       ├── trainer.py                 # fp32-master / bf16-autocast / AdamW8bit trainer (3-group LRs, M3 SFT & M4/M5 BPTT)
│       └── checkpointing.py           # Epoch checkpoints, resume state, and train_metrics.jsonl logging
├── notebooks/                         # Thin Colab launchers (mount Drive -> git pull -> pip install -e . -> CLI)
│   ├── 01_baseline_eval_colab.ipynb
│   ├── 02_cot_distill_colab.ipynb
│   ├── 03_train_models_colab.ipynb
│   └── 04_final_eval_and_probes_colab.ipynb
├── scripts/                           # Local MacBook Air M2 analysis & hygiene scripts (never required on Colab)
│   ├── audit_splits.py                # Runs splitlint + proof false-pass audit + TabFact number overlap + 13-gram check
│   ├── analyze_evals.py               # Feeds eval_predictions.parquet + audit.json into evalscope + IUT synergy bootstrap
│   └── plot_results.py                # Accuracy vs k, Accuracy vs FLOPs (main figure), and mechanistic loop-probe plots
└── tests/                             # Fast CPU fp32 unit & smoke tests (tiny dummy OLMo-2 config)
    ├── test_prompts_and_parsing.py
    ├── test_looped_olmo2.py
    ├── test_kv_cache.py
    └── test_neutral_match.py
```

### Local vs. Cloud Dependency Isolation
- **Colab (`pip install -e ".[colab]"`):** Installs core package + GPU extras (`vllm`, `bitsandbytes`). Never depends on local Mac paths.
- **MacBook Air M2 (`pip install -e ".[dev]"`):** Installs core package + `pytest`/`ruff`/`mypy`. `splitlint` and `evalscope` are installed locally in the Mac venv (from sibling repos or PyPI) and invoked only by `scripts/audit_splits.py` and `scripts/analyze_evals.py`.

---

## 2. Compute Allocation, Colab Budget & Google Drive Persistence

| Workload | Hardware | Precision / Engine |
| :--- | :--- | :--- |
| Code dev, `fp32` dummy-config unit tests, `splitlint`, `evalscope`, plotting | Local MacBook Air M2 (8 GB) | CPU (`fp32`) / tiny dummy models |
| `M1 (13B-Instruct)` Step 1 eval + Stage 2 CoT generation & depth-3 retries | **Colab A100 (40/80 GB)** | Full `bf16` via `vLLM` (prefix caching enabled) |
| `7B-Instruct` Step 1 eval | **Colab L4 (24 GB)** | Full `bf16` via `vLLM` |
| `M3`, `M4`, `M5` Milestone 3.5 pilot + Stage 4 full training (Seeds `42` & `137`) | **Colab L4 (24 GB)** | `fp32` master weights + `bf16` autocast + `AdamW8bit` (`2×16` grad accum) |
| Stage 5 unified 1B evaluation (`M2`, `M3`, `M4`, `M5`) + activation probes | **Colab L4 (24 GB)** | `bf16` unified PyTorch `looped_backend` (stop strings + dynamic eviction) |

### Estimated Colab Compute Budget (`200` Monthly Compute Units Cap)
Live Colab burn rates fluctuate by machine tier (`Tools -> View resources`, roughly `~2–5 CU/h` on L4 and `~6–12 CU/h` on A100 40GB); the budget below prices L4 conservatively up to `5 CU/h` and A100 at `12 CU/h`:

| Stage / Workload | GPU | Est. Hours | Est. CUs (Conservative) | Notes / Cost Controls |
| :--- | :---: | :---: | :---: | :--- |
| **Milestone 1:** Baseline sweep (`M1` A100; `7B` + `M2` parity L4) | A100 / L4 | `1.5h` A100 + `1.5h` L4 | `18–26` | Freezes 6 held-out benchmarks & prompt lengths |
| **Milestone 2:** Stage 2 `M1` CoT gen (`15k` BGQA + `~10k` TF + depth-3 retries) | A100 | `3.5–5.5h` | `35–65` | `vLLM` `enable_prefix_caching=True` cuts retry cost |
| **Milestone 3.5:** `M5` 150-step stabilizer pilot | L4 | `0.4–0.8h` | `2–4` | Verifies `|α|` opens & `val_loss(k=3) < val_loss(k=1)` |
| **Milestone 4 (Seed 42):** `M3` (`~1.5h`), `M4` (`~3h`), `M5` (`~3h`) | L4 | `7.5h` | `15–38` | `fp32` master + `bf16` autocast, `2×16` grad accum |
| **Milestone 4 (Seed 137):** Required `M3` + `M5` (`~4.5h`); cond. `M4` (`+3h`) | L4 | `4.5h` (`+3h`) | `9–23` (`+6–15`) | `M4` Seed 137 runs only if `|M4(3) − M4(1)| ≥ 1.0` pt or CI excludes `0` |
| **Milestone 5:** Unified PyTorch 1B eval sweeps (`M2`–`M5`) + probes | L4 | `5.5–8.0h` | `12–40` | Stop strings, finished-seq eviction, `M4` 0-shot scoped to `k ∈ {1, 3}` |
| **Estimated Total (before ad-hoc debugging reruns)** | — | — | **`~91–196` CUs** | Record actual live CU burn rate in Milestone 1 notebook |

**Looped Inference Memory & Speed Guardrails (`looped_backend.py`):**
- `OLMo-2-0425-1B` uses full Multi-Head Attention (`16` KV heads, `d = 2048`). At $k = 4$ (`4 + 8×4 + 4 = 40` KV slots), `bf16` KV-cache uses `~327 KB/token` (`~16 GB` at `batch = 32, seq = 1536`), so cap eval batch size dynamically by `k` (`batch = 32` for `k ≤ 2`, `batch = 16–24` for `k = 3, 4`), sort prompts by tokenized length, evict finished sequences on stop strings (`\n\nQuestion:`, `\n\n---`, or newline immediately after `Final Answer: ...`), and use preallocated static KV buffers / `torch.compile` where sequence-bucket shapes allow.

### Persistent Artifact Tree on Google Drive
All Colab runs read/write to a single Drive root (`$DRIVE_ROOT/llm-looping/`) so session disconnects lose at most a few minutes of work:

```text
$DRIVE_ROOT/llm-looping/
├── data/
│   ├── stage1_candidates/             # Frozen candidate eval prompts & length stats
│   ├── stage2_cot/                    # Verified 50/50 train (~10k-12k) + val (500) Parquet/JSONL
│   ├── stage2_neutral/                # Length-matched FineWeb-Edu Parquet for M4
│   └── splitlint_audit.json           # Pre-training leakage, drift & proof-check audit badge
├── checkpoints/
│   ├── pilot_m5/                      # Milestone 3.5 ~150-step pilot artifacts
│   ├── m3/seed_{42,137}/{epoch_1,epoch_2,epoch_3}/
│   ├── m4/seed_42/{epoch_1,epoch_2,epoch_3}/        # + seed_137/ if conditional trigger fires
│   └── m5/seed_{42,137}/{epoch_1,epoch_2,epoch_3}/
├── logs/
│   └── {pilot_m5,m3_s42,m3_s137,m4_s42,m5_s42,m5_s137}_train_metrics.jsonl
└── results/
    ├── stage1_baseline_predictions.parquet
    ├── eval_predictions.parquet       # All models x seeds x k sweeps (per-question)
    └── loop_probes.parquet            # ~100-200 prompt internal activation probes
```

Optional push of finalized checkpoints (`M3`, `M4`, `M5`) and Stage 2 verified dataset to Hugging Face Hub occurs only after evaluation is complete.

---

## 3. Resolved Engineering Specifications

### A. Looped Core Math & Stabilizers (Option 1 — `src/llm_looping/models/looped_olmo2.py`)
Partition `allenai/OLMo-2-0425-1B` (`~1.48B` total parameters, 16 layers, `d = 2048`; post-sublayer RMSNorm with no `input_layernorm` before `v_proj` or SwiGLU) into `Prelude = layers[0:4]`, `Core = layers[4:12]`, `Coda = layers[12:16]`:

- **Prelude:** $e = \text{Prelude}(x_{\text{embed}})$
- **Pass 1 ($i = 1$, no pass-1 step embedding):**
  $$h^{(1)} = \text{Core}(e)$$
  Keeping Pass 1 free of any `step_emb[0]` vector preserves exact pretrained `M2` step-0 identity (`M5(1) − M3` measures how far the $k = 1$ path drifts later as the shared `Core` weights train across $k \in \{1, 2, 3\}$).
- **Passes $i = 2 \dots k$ (Bounded per-channel residual-delta gate + prelude anchor + single shared refinement step embedding):**
  $$x_{\text{in}}^{(i)} = h^{(i-1)} + \beta \odot e + \text{step\_emb}$$
  $$\alpha = \tanh(a), \qquad h^{(i)} = h^{(i-1)} + \alpha \odot \big(\text{Core}(x_{\text{in}}^{(i)}) - x_{\text{in}}^{(i)}\big)$$
  with $a, \beta, \text{step\_emb} \in \mathbb{R}^{2048}$ all initialized to `0` (`6,144` extra parameters, `0.0004%` of `1.48B`). Never clamp $\alpha$ to `[0, 1]`, which would kill channels whose step-1 gradient points negative.
- **Invariants verified by unit tests (explicit `fp32` precision on CPU):**
  1. **Step-0 pretrained identity:** Output matches unmodified `Olmo2ForCausalLM` across all $k \in \{1, 2, 3, 4\}$ (`max_abs_diff < 1e-6` in `fp32`).
  2. **Two-step stabilizer gradient wake-up:** On step 1 ($a = 0, k \ge 2$), $\nabla_a \neq 0$ while $\nabla_\beta = \mathbf{0}$ and $\nabla_{\text{step\_emb}} = \mathbf{0}$; after one optimizer step updates $a \neq 0$, step 2 produces $\nabla_\beta \neq \mathbf{0}$ and $\nabla_{\text{step\_emb}} \neq \mathbf{0}$.
  3. **Per-loop KV-cache parity:** Autoregressive decoding with per-`(layer, loop_step)` KV-cache matches full-sequence recomputation (`max_abs_diff < 1e-5` in `fp32`) for any $k \ge 1$.

### B. Evaluation Runner, Prompt Template & Unified Backend (`src/llm_looping/eval/`)
- **Decoding & Context Limits:** Single deterministic greedy pass (`temperature = 0.0`, `do_sample = False`, **`max_new_tokens = 768`**) per model / seed / $k$. `OLMo-2-0425-1B` has `max_position_embeddings = 4096`; Milestone 1 measures tokenized 3-shot prompt lengths across all benchmarks and selects compact fixed worked exemplars (`3-shot prefix ≤ 1,200` tokens, permitting a reduced per-benchmark shot count such as `2-shot` on long `BoardgameQA`/`TabFact` prompts if `max_prompt_tokens + 768 > 4096`).
- **Canonical Student Plain-Text Prompt Template (`src/llm_looping/data/prompts.py`):**
  The base `OLMo-2-0425-1B` checkpoint has no post-trained chat format. All 1B models (`M2`–`M5`) use one shared plain-text structure so 0-shot, few-shot, and Stage 4 SFT share identical tokenization:
  ```text
  Question:
  {formatted_problem_with_numbered_facts_and_rules_if_boardgameqa}

  Reasoning:
  {step_by_step_cot}
  Final Answer: {canonical_answer}
  ```
  - **0-shot prompt (`M2`, `M3`, `M4` at $k \in \{1, 3\}$, `M5`):** Ends right after `Reasoning:\n`.
  - **Few-shot prompt (`M2`, `M4` across $k = 1..4$):** Prepends `3` (or benchmark-locked `2`) worked non-test exemplars separated by `\n\n---\n\n`, ending with the target item's `Reasoning:\n`.
  - **`M1 (13B-Instruct)` & `7B-Instruct`:** Wrap the exact same `Question:\n...` user prompt inside OLMo-2's official chat template instructing step-by-step reasoning ending in `Final Answer: ...` (and citing `Fact/Rule` IDs on `BoardgameQA`).
  - **`BoardgameQA` prompt symmetry:** Format every `BoardgameQA` item across `train`, `val`, and `test` with explicit `Fact 1..m`, `Rule 1..r`, and `Preference 1..p` IDs for **all** models (`M1`, `7B`, `M2`–`M5`).
- **Unified PyTorch Backend & Parity Gate:**
  - Run **all four 1B models (`M2`, `M3`, `M4`, `M5`)** in Stage 5 on `looped_backend.py` (`M2` and `M3` run at $k = 1$ with identity zero stabilizers) so zero engine differences enter any primary or secondary contrast. Use `vLLM` only for `M1 (13B)` and `7B-Instruct` (plus Milestone 1 screening).
  - **Milestone 5 exit gate:** Verify `M2` (`k = 1`, identity weights) on `looped_backend.py` agrees with Milestone 1 `vLLM` predictions within a tight greedy-decoding tolerance (`≤ 1.0` percentage point accuracy difference and `≥ 97%` exact-answer agreement).
- **Step 1 Candidate Benchmark Pool & Locked Test Sizes:**
  - **In-Domain (`1,500`):** `BoardgameQA test` (`500`, stratified by the training subset and depth `1 / 2 / 3` mix; reported overall and per depth) + `TabFact test-complex` (`1,000` deterministic sample).
  - **Near-OOD — Primary Endpoint (`2,172`, `50% BBH + 50% ARC-Challenge`):** `ARC-Challenge test` (`1,172`) + **4 algorithmic `BBH` subtasks** (`1,000` total, selected at the Step 1 lock from 8 candidates — 4 default: `tracking_shuffled_objects_five_objects`, `logical_deduction_five_objects`, `boolean_expressions`, `navigate`; 4 backups: `tracking_shuffled_objects_seven_objects`, `logical_deduction_seven_objects`, `web_of_lies`, `dyck_languages`) confirming a clean `M2 << 7B << M1` headroom staircase.
  - **Far-OOD — Secondary Endpoint (`1,319`):** `GSM8K test` (`1,319`, math relative to the non-math Stage 2 distillation data).
  - **Factual / Memorization Control (`570`):** Stratified `MMLU` (`570` = `10` questions × all `57` subjects, fixed in Milestone 1).
- **Canonical Per-Question Schema (`eval_predictions.parquet`):**
  `item_id`, `tier`, `benchmark`, `subtask`, `model_id`, `seed`, `prompt_mode` (`0shot` / `3shot`), `loop_k`, `y_true`, `pred_raw`, `pred_extracted`, `is_correct` (`0/1`), `prompt_tokens`, `gen_tokens`, plus task metadata columns (`rule_depth`, `bgqa_subset`, `table_rows`, `mmlu_subject`) for `evalscope` weak-slice discovery.

### C. Stage 2 Data Prep, Proof Verification & `M4` Neutral Matching (`src/llm_looping/data/`)
- **`TabFact` Filtering & Caps (2 classes, no gold proof):**
  - Generate **one greedy trace per prompt** (`temperature = 0.0`) oversampled from the `92,283` `train` rows; keep on exact `entailed / refuted` label match (**never** keep "any correct out of $n$").
  - **Caps:** `3,000` per class, at most `3` traces per `table_id`, and **cap total `TabFact` traces at the final `BoardgameQA` verified total** so the Stage 2 mixture never tilts away from `50/50` within the `5k–6k` per-task target.
  - **Read-only telemetry:** Record the share of kept `TabFact` traces whose numeric tokens appear in the source table (reporting only in `splitlint_audit.json`; never filter on it because valid CoTs compute row counts or differences absent from cells).
- **`BoardgameQA` Filtering, Proof-Citation Audit, Retries & Caps (3 classes, has `proof` column):**
  - Pool all 15 `train` subsets (`15,000` rows, verifying on load that each subset maps to a single depth `1`, `2`, or `3` while keying cells explicitly on `(depth, subset, label)`).
  - **Filter rule:** Exact `proved / disproved / unknown` label match **plus** a deterministic proof-grounding check requiring the teacher's CoT to cite the `Rule` and `Fact` IDs referenced in the gold `proof` column (`"unknown"` items are exempt from the positive proof check).
  - **Within-item proof-check validation (before enabling retries):** Measure empirical false-pass rates on the *same* item (avoiding cross-item mismatched pairs that trivially fail on entity names) via two checks logged to `splitlint_audit.json`:
    1. Fraction of teacher traces on item $A$ that predicted the **wrong** label yet still pass item $A$'s gold-proof check.
    2. Fraction of traces on item $A$ that still pass after swapping gold `Rule` IDs with distractor `Rule` IDs from item $A$.
  - **Depth-3 retries:** Once the proof checker passes validation, allow `2–3` stochastic retries (`vLLM` prefix caching reuses prompt KV blocks, adding `~2–3` A100 hours) **only on failed hard depth-3 items**, keeping a retry strictly when it passes *both* label match and the proof check.
  - **Cell & `"unknown"` caps:** Cap each `(depth, subset, label)` cell at **`160` traces** (keeping all traces below the cap; never truncate every cell to the smallest cell). Within each subset $s$, cap `"unknown"` at **`min(160, ceil(0.5 * (count(proved_s) + count(disproved_s))))`** — capping `"unknown"` down to class parity so its exemption from the proof check cannot inflate its share, while **never** capping `"unknown"` *below* parity.
- **`M4` Neutral Corpus (100% pure `HuggingFaceFW/fineweb-edu`, `sample-10BT` stream — no formatting or instruct mix):**
  - For each verified training example `j` in `M3`/`M5` with prompt length `P_j` (masked `-100`) and completion length `C_j` (supervised), slice one contiguous neutral passage of length `P_j + C_j` and mask the first `P_j` tokens with `-100`.
  - Guarantees **equal supervised tokens $N$, examples, sequence-length distribution, and optimizer steps** across `M3`, `M4`, and `M5` (and equal expected FLOPs between `M4` and `M5`; looped training costs `~1.5–2×` the FLOPs of 16L `M3`, presented transparently via **Accuracy vs. FLOPs** as a main figure).
- **Pre-Training Hygiene (`scripts/audit_splits.py`):**
  - Run `splitlint` on combined `train / val / test` tables (exact prompt duplicates, `table_id` entity overlap, acceptance-rate shift, `"unknown"` share, within-item proof false-pass rates, and `TabFact` table-number overlap) → export `splitlint_audit.json`.
  - Run a lightweight 13-gram overlap decontamination check between `M4` neutral passages and the 6 frozen held-out test sets.

### D. Stage 4 Precision, Parameter Groups, Pilot & Multi-Seed Schedule (`src/llm_looping/train/`)
- **Precision & Memory:** Keep **`fp32` master weights** with `torch.amp.autocast("cuda", dtype=torch.bfloat16)`, `bitsandbytes.optim.AdamW8bit` (`betas=(0.9, 0.95)`, `eps=1e-8`), **`micro_batch_size = 2` × `grad_accum = 16`** (`effective_batch_size = 32`), per-loop gradient checkpointing, and supervised-token-only cross-entropy (`~15 GB` static + checkpointed activations fits comfortably on a 24 GB Colab L4 without pure-`bf16` update rounding).
- **Three Optimizer Parameter Groups (`5%` linear warmup, cosine decay to `10%` of each group's peak):**

  | Parameter Group | Peak LR | Weight Decay | Rationale |
  | :--- | :---: | :---: | :--- |
  | Gate parameter `a` ($\alpha = \tanh(a)$) | **`2e-3`** | `0.0` | Max travel `~1.1` over `~1,030` steps so $\alpha$ can open to `0.5–1.0` |
  | Anchor `β` & refinement `step_emb` | **`5e-4`** | `0.0` | Additive into unnormalized OLMo-2 residual (`v_proj`/SwiGLU); max travel `~0.28` |
  | Backbone weights (norms/biases `0.0` decay) | **`2e-5`** | `0.01` (`0.0` norms/biases) | Standard 1B full fine-tuning rate |

- **Other Matched Hyperparameters (`M3`, `M4`, `M5`):** `3` epochs, `max_grad_norm = 1.0`, per-micro-batch uniform $k \in \{1, 2, 3\}$ sampling (`M4`/`M5`), `max_seq_len = 1024` (bump to `1536` if Stage 2 verified `prompt + CoT` p99 > `1024`), completion-only loss masking matched on exact supervised token count $N$.
- **Milestone 3.5 Pilot Gate (`~150` optimizer steps before full runs):**
  - Run `M5` for `~150` optimizer steps (e.g., `15%` stratified data × `3` epochs, `~25` min on L4, following the initial ramp of the 3-group LR schedule; `5% × 1` epoch would be only `17` steps where $|\alpha| \le 0.018$).
  - **Required pass gates:** `mean(|α|) ≥ 0.02`, `max(|α|) ≥ 0.05`, `val_loss(k=3) ≤ val_loss(k=1) − 0.01` on the `500`-item `val` set, and no grad-norm spikes (also logging `‖step_emb‖ / ‖h‖`). *Note:* If the $\alpha$ gates pass cleanly without spikes while the `150`-step loss gap lags `< 0.01`, extend the pilot (e.g., to `~300` steps) before altering the design.
- **Seeds & Checkpointing:**
  - **Primary seed `42`:** Train `M3`, `M4`, and `M5` (save checkpoints at Epochs 1, 2, and 3; primary comparison at Epoch 3).
  - **Required 2nd seed `137`:** Train `M3` and `M5` (evaluated in Stage 5 at $k \in \{1, 3\}$).
  - **Conditional 2nd seed `137` for `M4`:** Triggered (and evaluated at $k \in \{1, 3\}$) if Seed-1 Near-OOD `|M4(3) − M4(1)| ≥ 1.0` percentage point **or** its Seed-1 95% bootstrap CI excludes `0`.
  - **Dev overfitting check:** Use `0-shot` dev exact match across Epochs 1–3 for `M3`/`M5`; for `M4` (which never trains on `Final Answer:` formatting), use **per-$k$ `val` loss and/or `3-shot` dev exact match only**.

### E. Stage 6 Statistical Protocol & Local Diagnostics (`scripts/`)
- **Primary Synergy Test (`scripts/analyze_evals.py` — Intersection-Union Test on Pooled Near-OOD):**
  - **Primary endpoint:** Pooled **Near-OOD** accuracy weighted **`50% BBH + 50% ARC-Challenge`** (`N = 2,172`, stratified bootstrap resampling within each benchmark). **Secondary far-transfer endpoint:** **Far-OOD `GSM8K`** (`N = 1,319`).
  - **Multi-seed aggregation rule:** Average per-item correctness across the two seeds ($\bar{y}_i = \frac{1}{2}(y_i^{(42)} + y_i^{(137)})$; if `M4` Seed 137 is not triggered, pair 2-seed-averaged `M5` against Seed-42 `M4`), compute the stratified paired bootstrap 95% CIs (`≥ 10,000` resamples) on the seed-averaged per-item scores, **and** require the point estimate on **each individual seed** to be `> 0` on both gates (expected 95% CI half-width: `~1.3` pts for Gate 1, `~1.8–2.2` pts for Gate 2).
  - **Two co-primary gates (both required, controlling Type I error `≤ 0.05` with no multiple-comparison penalty):**
    1. **Lower 95% CI bound of `M5(3) − M3 > 0`** (0-shot head-to-head gain over standard 16L SFT).
    2. **Lower 95% CI bound of `[M5(3) − M5(1)] − [M4(3) − M4(1)] > 0`** (recurrent scaling contrast, using 0-shot `M5` and primary 3-shot `M4`).
  - **Required companion contrasts:** Report **`M5(1) − M3`** (the $k = 1$ shared-core draft penalty), the all-0-shot 2×2 interaction **`(M5(3) − M4(3)) − (M3 − M2)`**, and seed spread alongside bootstrap CIs.
- **`evalscope` & Mechanistic Probes (`loop_probes.parquet` + `scripts/plot_results.py`):**
  - Ingest `eval_predictions.parquet` + `splitlint_audit.json` into `evalscope` for McNemar tests, loop-rescued/regressed quadrant flips, native per-benchmark confusion matrices, BH-FDR weak slices (including `BoardgameQA` depth `1/2/3`), and standalone HTML snapshots.
  - Plot **Accuracy vs. $k$**, **Accuracy vs. FLOPs** (main figure), and hooked ~100–200 prompt activation trajectories (`cos_sim(h^(i), h^(i-1))`, `||h^(i)||`, early-exit logit-lens, and learned $|\alpha|, |\beta|, \|\text{step\_emb}\|$).

---

## 4. Phased Build Milestones

> **Current Status:** V1 specification and pre-build review locked; **no code scaffolded yet**. Build begins at Milestone 1 when requested.

1. **Milestone 1 *(Build First)* — Repo Scaffold, Prompt Lengths & Step 1 Baseline Lock:**
   - Create `pyproject.toml`, `src/llm_looping/` package skeleton, benchmark loaders (numbered `Fact/Rule` IDs on `BoardgameQA`, stratified `500`-item `BoardgameQA test`, `570`-item stratified `MMLU`, 8 `BBH` candidate subtasks), shared plain-text prompt builders (`prompts.py`), deterministic `Final Answer:` parsers (`max_new_tokens = 768`), `vLLM` runner, local unit tests, and `01_baseline_eval_colab.ipynb`.
   - *Exit gate:* Measure tokenized 0-shot & 3-shot prompt lengths against `4,096` context (locking per-benchmark shot counts), record live Colab A100/L4 CU burn rates, run `M1 (13B)` (A100, 0-shot), `7B-Instruct` (L4, 0-shot), and `M2 (1B Base)` (L4, 3-shot + 0-shot), and freeze the 6 held-out test benchmarks.
2. **Milestone 2 — Stage 2 Proof-Checked Data Prep & `splitlint` Hygiene:**
   - Implement `M1` offline CoT generator (`TabFact` greedy label match + `≤ 3/table_id` + class/total caps matching `BoardgameQA`; `BoardgameQA` label + gold-`proof` rule-ID check + within-item wrong-label & swapped-rule false-pass validator + depth-3 retries + `160` per-`(depth, subset, label)` cap + `"unknown"` parity cap), `M4` `fineweb-edu` `sample-10BT` `(P_j + C_j)` matcher, `02_cot_distill_colab.ipynb`, and `scripts/audit_splits.py` (`splitlint`, `TabFact` table-number overlap report, 13-gram decontamination).
3. **Milestone 3 — Stage 3 `LoopedOLMo2` Retrofit & `fp32` Local Verification:**
   - Implement `LoopedOLMo2` (4/8/4 split, $h^{(1)} = \text{Core}(e)$, $\alpha = \tanh(a)$, $\beta \odot e$, single shared refinement `step_emb`), per-loop KV-cache, and activation probe hooks; pass full `fp32` `pytest` suite on MacBook Air M2 using a tiny dummy `Olmo2Config` (step-0 identity `< 1e-6`, step-1 $a$ grad + step-2 $\beta$/`step_emb` grad wake-up, KV-cache parity `< 1e-5`).
4. **Milestone 3.5 — `M5` 150-Step Stabilizer Pilot (Colab L4):**
   - Run `M5` for `~150` optimizer steps (`~15% × 3` epochs, `fp32` master weights + `bf16` autocast, 3-group LRs `2e-3` / `5e-4` / `2e-5`).
   - *Exit gate:* Confirm `mean(|α|) ≥ 0.02`, `max(|α|) ≥ 0.05`, `val_loss(k=3) ≤ val_loss(k=1) − 0.01`, and no grad-norm spikes (if `α` gates pass cleanly without spikes while the loss margin lags at 150 steps, extend pilot to `~300` steps before modifying the design).
5. **Milestone 4 — Stage 4 Matched Full Fine-Tuning (Multi-Seed):**
   - Train Seed `42` across `M3`, `M4`, and `M5` (`3` epochs, `2×16` grad accum, per-$k$ logging, `3-shot`/val-loss dev tracking for `M4`, Drive checkpoint/resume) plus Seed `137` on `M3` and `M5` via `03_train_models_colab.ipynb` (and conditional Seed `137` on `M4` if triggered after `M4` Seed-42 Near-OOD eval).
6. **Milestone 5 — Stage 5 Unified PyTorch Eval, Probes & Stage 6 Synergy Analysis:**
   - Implement unified PyTorch `looped_backend.py` (running `M2`, `M3`, `M4`, and `M5` with stop strings and dynamic sequence eviction), pass the `k = 1` `M2` parity gate against `vLLM`, run multi-seed sweeps (`k = 1..4` on Seed 42 [`M4` 0-shot at `k ∈ {1, 3}`]; `k ∈ {1, 3}` on Seed 137) + `loop_probes.parquet` via `04_final_eval_and_probes_colab.ipynb`, and run `scripts/analyze_evals.py` (IUT co-primary Near-OOD gates, `M5(1) − M3`, 0-shot 2×2 interaction, `evalscope` reports) and `scripts/plot_results.py` (Accuracy vs. $k$, Accuracy vs. FLOPs, probe trajectories).
