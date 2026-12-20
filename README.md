# LLM-Looping

Retrofitting a 1B pretrained transformer (`allenai/OLMo-2-0425-1B`, 16 layers) into a **looped (recurrent-depth) transformer** (`4 Prelude → 8 Core × k → 4 Coda`) and training it with offline `32B` chain-of-thought (CoT) distillation to test whether recurrent depth amplifies reasoning transfer over standard fine-tuning under a matched `7.85M`-token budget.

**[Full Technical Report](./docs/report.md)** · **[Complete Results & Figures](./results/README.md)** · **[Locked V1 Spec](./docs/decisions.md)** · **[Pipeline Flowchart](./docs/project-flowchart.html)**

---

## Key Findings

Across `5,811` held-out questions spanning four evaluation tiers (`22` completed runs, `127,842` scored predictions):

- **No loop–distillation synergy at `k = 3`:** On the pre-registered primary endpoint (**pooled Near-OOD**: `50% BBH + 50% ARC-Challenge`), looped CoT (`M5(3)`) outperforms standard fine-tuning (`M3`) by **`+1.88 pp`** (`95% CI [+0.43, +3.32] pp`, positive on both seeds), but extra loops (`k = 1 → 3`) help `M5` less than neutral-trained `M4` (`[M5(3) − M5(1)] − [M4(3) − M4(1)] = -1.16 pp`, `95% CI [-2.89, +0.59] pp`, negative on both matched seeds: `-1.06` / `-1.26 pp`), ruling out synergy ≥ `3.0 pp`.
- **93% of `M5`'s gain happens on Pass 1:** `M5(1)` already beats `M3` by **`+1.75 pp`** (`[+0.32, +3.22] pp`) at identical 16-layer compute, while additional loops `k = 1 → 3` leave `M5` flat (`+0.12 pp`, `[-1.27, +1.52] pp`).
- **Neutral-trained `M4` shows modest loop gains across both seeds:** Across Seeds 42 and 137, training a looped model on token-matched `FineWeb-Edu` drops `k = 1` Near-OOD accuracy modestly (`39.32%` vs. base `M2`'s `40.49%`; `-2.15 pp` on Seed 42, `-0.19 pp` on Seed 137), after which `k = 3` adds **`+1.29 pp`** (`40.61%`, `95% CI [+0.19, +2.42] pp`).
- **Proposed mechanism & sensitivity:** Tiny `k = 1 → 3` validation-loss drops (`0.0014–0.0023` nats), small learned residual gates (`|α| = 0.043`), and high cosine similarity between successive hidden states ($\ge 0.9995$) point to a Pass-1 shortcut where uniform $k \in \{1, 2, 3\}$ SFT regularizes Pass 1 rather than learning multi-step latent refinement. The primary synergy verdict holds under offline lenient re-scoring.

![Test-time loop scaling across all four benchmark tiers (Seed-42 full k = 1–4 sweeps and 2-seed M3)](results/figures/accuracy_vs_k.svg)

---

## Experiment Overview

### 2×2 Experimental Matrix & Scaling Anchors

All four 1B students start from `allenai/OLMo-2-0425-1B` (~1.485B params, QK-Norm, shared tokenizer) and train with matched supervised token budgets (`7.85M` tokens, 3 epochs, `1,059` steps):

| | **Standard (`16L`, Fixed)** | **Looped (`4 + 8×k + 4`)** |
| :--- | :---: | :---: |
| **No CoT Distillation** *(Base / Neutral)* | **`M2`** — Unmodified base (floor) | **`M4`** — Looped on `FineWeb-Edu` ($N$ tokens) |
| **32B Distilled CoT** *(`BGQA` + `TabFact`)* | **`M3`** — Standard 16L SFT ($N$ tokens) | **`M5`** — Looped on `32B` CoT ($N$ tokens) |

Three instruction-tuned models from the same family anchor scale and depth: **`32B` (`M1`, `allenai/OLMo-2-0325-32B-Instruct`, 64L)** as teacher/ceiling, **`13B` (`allenai/OLMo-2-1124-13B-Instruct`, 40L)** matching $k = 4$ depth, and **`7B` (`allenai/OLMo-2-1124-7B-Instruct`, 32L)** matching $k = 3$ depth.

### Architecture (`LoopedOLMo2`)

[`src/llm_looping/models/looped_olmo2.py`](./src/llm_looping/models/looped_olmo2.py) partitions the 16 layers into a 4-layer **Prelude** (`0..3`), an 8-layer **Core** (`4..11`, repeated $k$ times), and a 4-layer **Coda** (`12..15`) with **`6,144` added parameters** (`0.0004%`):

- **Pass-1 identity:** Pass 1 runs unmodified $\mathrm{Core}(e)$, matching unmodified `Olmo2ForCausalLM` when $a = 0$.
- **Stabilized refinement (`i ≥ 2`):** Per-channel signed residual-delta gate $\alpha = \tanh(a)$, prelude anchor $\beta \odot e$, and a single depth-agnostic refinement vector $s_{\mathrm{step}}$ for clean extrapolation to unseen $k = 4+$.
- **Per-loop KV cache:** [`PerLoopKVCache`](./src/llm_looping/models/kv_cache.py) maintains separate cache slots per `(layer, loop_step)` for exact autoregressive decoding.

### Core Results Snapshot (Strict `Final Answer:` Parser)

| Model | Prompt | `k` | `In-Domain` *(BGQA + TabFact)* | `Near-OOD` *(50% BBH + 50% ARC-C)* | `GSM8K` *(Far-OOD)* | `MMLU` *(Control)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `32B` (`M1`) | `canon` | 1 | `70.9%` | `85.7%` | `92.4%` | `75.1%` |
| `13B` | `0shot` | 1 | `59.9%` | `77.5%` | `89.4%` | `65.1%` |
| `7B` | `0shot` | 1 | `51.9%` | `69.1%` | `86.2%` | `60.4%` |
| `M2` | `3shot` | 1 | `38.9%` | `40.5%` | `26.7%` | `20.4%` |
| `M3` *(2-seed)* | `0shot` | 1 | `62.4%` | `32.1%` | `30.9%` | `27.8%` |
| `M4` *(2-seed)* | `3shot` | 1 | `39.5%` | `39.3%` | `29.8%` | `24.1%` |
| `M4` *(2-seed)* | `3shot` | 3 | `38.4%` | `40.6%` | `29.6%` | `24.7%` |
| `M5` *(2-seed)* | `0shot` | 1 | `63.1%` | `33.8%` | `30.1%` | `28.2%` |
| `M5` *(2-seed)* | `0shot` | 3 | `62.9%` | `33.9%` | `30.4%` | `28.4%` |

See [`docs/report.md`](./docs/report.md) for full statistical tables, mechanistic activation probes, and parser-sensitivity analysis, and [`results/`](./results/README.md) for all 22 runs and SVG figures.

---

## Repository Structure

```text
├── src/llm_looping/
│   ├── cli.py                   # Typer CLI entrypoint (`llm-looping`)
│   ├── config.py                # Locked V1 benchmarks, paths, and model constants
│   ├── data/                    # Benchmarks, prompts, strict parser, CoT distillation, FineWeb-Edu matcher
│   ├── models/                  # LoopedOLMo2 retrofit, PerLoopKVCache, activation probes
│   ├── train/                   # 3-group LR trainer, randomized-k loop sampling, atomic checkpointing
│   └── eval/                    # Unified PyTorch looped evaluator, vLLM baseline backend, parity checks
├── scripts/                     # Modal cloud launchers, splitlint audit, Stage 6 stats, lenient rescorer, SVG plots
├── notebooks/                   # Google Colab notebooks for Stages 1–5 (baseline, CoT distill, training, eval/probes)
├── tests/                       # Fast CPU fp32 unit and tiny-config smoke suites
├── docs/                        # Technical report, locked V1 decisions, implementation plan, progress log, flowchart
├── results/                     # Tracked summary tables (01–05) and publication SVG figures
├── CONSTRAINTS.md               # Blocking quality gates and numerical/scientific invariants
└── pyproject.toml               # Package metadata, dependencies, ruff/mypy/pytest configuration
```

---

## Setup & Local Verification

Requires Python `3.11–3.13` (pinned to `3.12` in [`.python-version`](./.python-version)). Local development and tests run entirely on CPU using tiny dummy `Olmo2Config` models (no 1B weights are downloaded or trained locally).

```bash
# With uv (recommended)
uv sync --extra dev

# Or with pip
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For GPU training and vLLM evaluation on Colab or Modal, install the `colab` extra as well (`pip install -e ".[colab]"`).

### Run Quality Gates & Test Suite

All checks defined in [`CONSTRAINTS.md`](./CONSTRAINTS.md):

```bash
.venv/bin/ruff format --check .
.venv/bin/ruff check .
.venv/bin/mypy src scripts tests
.venv/bin/python scripts/floor_guard.py --base main
.venv/bin/pytest -q
```

---

## Pipeline & CLI Reference

The `llm-looping` CLI orchestrates every stage end to end (run `llm-looping --help` or `llm-looping <command> --help` for full flags):

| Stage | Purpose | Key Commands / Scripts | Compute |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Baseline sweep (`32B`, `13B`, `7B`, `M2`) & benchmark lock | `llm-looping eval-baseline`, `merge-baseline`, `summarize-baseline`; [`scripts/modal_stage1_13b.py`](./scripts/modal_stage1_13b.py) | Modal `H100`/`A100` + Colab `L4` |
| **Stage 2** | Proof-checked `32B` CoT distillation, `FineWeb-Edu` neutral token matching, & leakage audit | `llm-looping gen-cot`, `prep-neutral`; [`scripts/modal_stage2_cot.py`](./scripts/modal_stage2_cot.py), [`scripts/audit_splits.py`](./scripts/audit_splits.py) | Modal + local CPU |
| **Stage 3–4** | Step-0 gate-init probe, 300-step stability pilot, & matched 3-epoch training (`M3`, `M4`, `M5`) | `llm-looping probe-gate-init`, `pilot`, `train`; [`notebooks/03A_train_M3.ipynb`](./notebooks/03A_train_M3.ipynb)–[`03C_train_M5.ipynb`](./notebooks/03C_train_M5.ipynb) | Colab `L4`/`A100` or Modal |
| **Stage 5** | Unified PyTorch greedy evaluation (`k = 1..4`), `vLLM`/HF parity checks, & activation probes | `llm-looping eval-looped`, `check-parity`, `merge-evals`, `probe`, `merge-probes`; [`notebooks/04_final_eval_and_probes_colab.ipynb`](./notebooks/04_final_eval_and_probes_colab.ipynb) | Colab `L4`/`A100` |
| **Stage 6** | Paired-bootstrap IUT statistics, lenient sensitivity re-scoring, & SVG figure generation | [`scripts/analyze_evals.py`](./scripts/analyze_evals.py), [`scripts/rescore_lenient_sensitivity.py`](./scripts/rescore_lenient_sensitivity.py), [`scripts/plot_results.py`](./scripts/plot_results.py), [`scripts/plot_seed42_results.py`](./scripts/plot_seed42_results.py) | Local CPU |

Exact Stage 6 regeneration commands are documented in the collapsible footer of [`docs/report.md`](./docs/report.md).

---

## License & Attribution

Code and documentation in this repository are released under the [MIT License](./LICENSE).

No upstream model weights, dataset rows, or generated CoT traces are redistributed in this repository; all external models and benchmarks are loaded at runtime under their respective upstream licenses:
- **Models:** AllenAI OLMo-2 (`allenai/OLMo-2-0425-1B`, `7B`, `13B`, `32B-Instruct`) — Apache-2.0
- **Datasets:** `BoardgameQA` (CC-BY 4.0), `TabFact` (CC-BY 4.0), `FineWeb-Edu` (ODC-By 1.0), `ARC-Challenge` (CC-BY-SA 4.0), `BBH` (MIT), `GSM8K` (MIT), `MMLU` (MIT)
