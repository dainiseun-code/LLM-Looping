# 05 — Upstream Data Hygiene, Stage 1 Audit & Stage 5 Backend Parity

## Section 1: Stage 1 Prompt-Length Audit & Locked Test Suite

- **Candidate Pool Audited:** `6,561` items (`max_context = 4096`, `max_new_tokens = 1024`, `0` context overflows).
- **Locked Test Suite (`5,811` items):** Kept all 6 benchmarks and locked `5` non-collapsed `BBH` subtasks (`1,250` items), dropping `dyck_languages`, `tracking_shuffled_objects_five_objects`, and `tracking_shuffled_objects_seven_objects` (`750` items) after Stage 1 baseline screening.

| Benchmark | Candidate Items | Locked Items | Few-Shot `k` | Max `0shot` Tokens | Max `3shot` Tokens | Overflows |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `boardgameqa` | 500 | 500 | 3 | 1,073 | 1,813 | 0 |
| `tabfact` | 1,000 | 1,000 | 3 | 1,877 | 2,531 | 0 |
| `bbh` | 2,000 | 1,250 | 3 | 239 | 989 | 0 |
| `arc_challenge` | 1,172 | 1,172 | 3 | 201 | 515 | 0 |
| `gsm8k` | 1,319 | 1,319 | 3 | 198 | 425 | 0 |
| `mmlu` | 570 | 570 | 3 | 956 | 1,334 | 0 |

## Section 2: Stage 2 CoT Distillation, `M4` Neutral Matching & `splitlint` Audit

- **Teacher Model:** `allenai/OLMo-2-0325-32B-Instruct` (offline rejection sampling on training splits only).
- **`BoardgameQA` Train (`5,648` kept from `15,000`):** `proved = 2,148`, `disproved = 2,118`, `unknown = 1,382` (`24.47%`). Proof-check validation measured `15.86%` wrong-label false-pass (`≤ 25%` gate) and `17.45%` swapped-rule false-pass (`> 15%` gate), so depth-3 stochastic retries were safely skipped (`depth3_retry_ran = False`).
- **`TabFact` Train (`5,648` kept from `10,000`):** Exact 50/50 class balance (`entailed = 2,824`, `refuted = 2,824`), `≤ 3` per `table_id`, read-only table-number overlap mean `76.48%` / median `87.50%`.
- **Combined Train / Val:** `11,296` verified train CoTs + `500` val prompts (`347` verified val CoTs: `127` `BoardgameQA`, `220` `TabFact`).
- **`M4` Neutral `FineWeb-Edu` (`sample-10BT`) Match:** Exact token-budget parity (`11,296` train rows = **`2,631,276`** supervised tokens; `347` val rows = **`79,749`** supervised tokens), `1` train candidate rejected by 13-gram decontamination (`decontamination_passed = True`), `0` train/val source-doc overlap.
- **`splitlint` Audit Gate:** `all_hard_gates_passed = True`, `0` train/val/test/exemplar overlaps across all `16` isolation checks (`39` exemplar IDs & `3` exemplar tables verified).

## Section 3: Stage 5 `M2` Unified PyTorch Backend Parity Gate (`two_tier_v1`)

- **Overall Verdict:** **`passed = True`** (`protocol = two_tier_v1`).
- **Tier 1 (Native HF `generate()` Diagnostic, `n = 300`):** `max_first_logit_abs = 0.0` (exact `0.0`), exact answer agreement = **`97.33%`** (`292/300` ≥ `97%` gate).
- **Tier 2 (Full Matched `vLLM` Reference, `n = 11,622` = `0shot` + `3shot`):** PyTorch accuracy `17.73%` vs. `vLLM` `17.66%` (`diff = +0.069 pp`), `is_correct` agreement = **`98.28%`**, exact answer agreement = **`96.09%`**, exact two-sided McNemar `p = 0.621`.

| Benchmark (`0shot` + `3shot`) | Items | Acc Diff (`pp`) | `is_correct` Agreement | Exact Answer Agreement | McNemar `p` | Passed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `boardgameqa` | 1,000 | `+0.200` | 98.40% | 96.90% | `0.804` | `True` |
| `tabfact` | 2,000 | `+0.100` | 98.20% | 97.35% | `0.868` | `True` |
| `bbh` | 2,500 | `+0.280` | 98.28% | 97.32% | `0.360` | `True` |
| `arc_challenge` | 2,344 | `-0.299` | 96.89% | 95.22% | `0.483` | `True` |
| `gsm8k` | 2,638 | `+0.227` | 99.24% | 94.47% | `0.263` | `True` |
| `mmlu` | 1,140 | `-0.175` | 98.95% | 95.96% | `0.774` | `True` |
