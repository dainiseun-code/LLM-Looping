# Plan Review — LLM-Looping (`docs/`)

**Files reviewed:** [decisions.md](file:///Users/dainiseun/Downloads/coding/LLM-Looping/docs/decisions.md), [implementation-plan.md](file:///Users/dainiseun/Downloads/coding/LLM-Looping/docs/implementation-plan.md), [project-flowchart.html](file:///Users/dainiseun/Downloads/coding/LLM-Looping/docs/project-flowchart.html).

**Status:** Revision 3 — **Applied.** All agreed specifications below (plus Section 9 notes) have been synced across [decisions.md](file:///Users/dainiseun/Downloads/coding/LLM-Looping/docs/decisions.md), [implementation-plan.md](file:///Users/dainiseun/Downloads/coding/LLM-Looping/docs/implementation-plan.md), [project-flowchart.html](file:///Users/dainiseun/Downloads/coding/LLM-Looping/docs/project-flowchart.html), and [AGENTS.md](file:///Users/dainiseun/Downloads/coding/LLM-Looping/AGENTS.md).

> [!NOTE]
> Approved line-by-line diff applied to `decisions.md`, `implementation-plan.md`, `project-flowchart.html`, and `AGENTS.md`.

---

## 1. Loop architecture and learning rates
- **Problem:** About 1,030 optimizer steps at LR 2e-5 let α move only about 0.011 in total. The loop stays closed.
- **Pass 1:** `h^(1) = Core(e)`. Delete `step_emb[0]`. This change keeps the exact identity at step 0. `M5(1) − M3` measures how far the k = 1 path drifts later, because the core weights are shared and train at k ∈ {2, 3}.
- **Passes `i ≥ 2`:** Use **one** shared refinement-step embedding vector. In `decisions.md`, change "2-slot" to this wording.
- **Gate:** `α = tanh(a)`, with `a` initialized to 0. Do not clamp α to `[0, 1]`. A clamp kills every channel whose first gradient points negative.

| Parameter group | Peak LR | Reason |
|---|---|---|
| `a` (gate) | `2e-3` | Total travel is about 1.1, so α can reach 0.5–1. |
| `β`, `step_emb` | `5e-4` | Both terms add to the residual stream. OLMo-2 has no input norm, so `v_proj` and SwiGLU get the unnormalized residual. Total travel is about 0.28. |
| Backbone | `2e-5` | No change. |

- **Weight decay:** `0.0` on `a`, `β`, `step_emb`, norms, and biases.

## 2. Precision
- **Problem:** With pure bf16 weights, bf16 rounds most updates at LR 2e-5 to zero.
- **Fix:** Use fp32 master weights with bf16 autocast, `AdamW8bit`, and micro-batch 2 × grad-accum 16. The estimate is about 15 GB plus checkpointed activations, which fits on an L4.

## 3. Pilot (new Milestone 3.5)
- **Run:** M5 for **about 150 optimizer steps**, for example 15% of the data × 3 epochs (about 25 min on an L4). Use the parameter groups from Section 1.
- **Reason:** A run of 5% × 1 epoch gives only 17 steps. In 17 steps, `|α|` cannot exceed about 0.018, so the pilot fails even when the design is correct.
- **Log:** `|α|`, `‖step_emb‖ / ‖h‖`, and grad norms.
- **Pass gates (all required):**
  - `mean(|α|) ≥ 0.02`
  - `max(|α|) ≥ 0.05`
  - `val_loss(k=3) ≤ val_loss(k=1) − 0.01`
  - No grad-norm spikes.

## 4. Synergy test
- **Primary endpoint:** Pooled **Near-OOD** accuracy (BBH + ARC-Challenge), weighted **50% BBH + 50% ARC-Challenge**.
- **Secondary endpoint:** Far-OOD GSM8K. The training data has no math. If you add GSM8K to the primary endpoint, the signal-to-noise ratio decreases.
- **Two co-primary gates (Intersection-Union Test).** Both gates must pass:
  1. **Lower 95% CI bound of `M5(3) − M3` > 0.**
  2. **Lower 95% CI bound of `[M5(3) − M5(1)] − [M4(3) − M4(1)]` > 0.**
- **Seed rule:**
  - Average the per-item scores across the two seeds.
  - Compute the 95% bootstrap CIs on the averaged scores.
  - Also require the **point estimate** of each seed to be > 0 on both gates.
  - Do **not** require each seed to clear its own 95% CI. Four separate tests at p < 0.05 cut power below 50% for a +2 pt effect.
- **Expected precision:** The CI half-width is about 1.3 pts for gate 1 and about 1.8–2.2 pts for gate 2.
- **Also report:**
  - `M5(1) − M3` (the "k = 1 draft penalty").
  - The 2×2 interaction `(M5(3) − M4(3)) − (M3 − M2)` on the 0-shot pass, as a secondary result.

## 5. Stage 2 filtering and stratification

| Dataset | Rule | Cap |
|---|---|---|
| **TabFact** (2 classes, no gold proof) | One greedy trace per prompt, kept on label match. Oversample from the 92k train rows. Never keep "any correct out of n". | 3,000 per class. At most 3 traces per `table_id`. |
| **BoardgameQA** (3 classes, has a `proof` column) | Label match **plus** a deterministic proof check: the CoT must cite the rules and facts that the gold `proof` uses. Tell the teacher to cite rule IDs. `"unknown"` items are exempt from the proof check. After the proof check passes, allow 2–3 retries on failed hard depth-3 items only. | 160 per `(subset, label)` cell. `"unknown"` cap = `min(160, mean(proved, disproved))` per subset. |

- **Cap rule:** Keep all traces below the cap. Do not cut every cell to the same count.
- **"Unknown" guardrail:** Cap `"unknown"` only down to class parity. Never cap it below parity, or M3 and M5 learn a bias against predicting `"unknown"`.
- **Proof-check validation (same item, not mismatched pairs):** Mismatched pairs fail on entity names, so they make a weak check look strong. Measure the false-pass rate with two tests:
  1. On item A, take teacher traces that predicted the **wrong** label. Count how often these traces still pass the check against item A's gold proof.
  2. On item A, replace the gold rule IDs with distractor rule IDs. Count how often traces still pass.
- **TabFact number check:** Report the share of traces whose numbers appear in the table. Use this metric for reporting only. Do not filter on it, because valid CoTs often compute counts or differences that are not in the cells.
- **Cost:** vLLM prefix caching reuses the prompt KV blocks. BoardgameQA retries add about 2–3 A100 hours (20–35 Colab compute units).

## 6. Seeds
- **Required:** A second seed for M3 and M5, evaluated at k ∈ {1, 3} only.
- **Conditional:** A second seed for M4 at k ∈ {1, 3}. Trigger it if `|M4(3) − M4(1)| ≥ 1.0` pt on Near-OOD, **or** if the seed-1 95% CI for that difference excludes 0.

## 7. Eval backend
- Run **M2, M3, M4, and M5** on one PyTorch backend. Use vLLM only for M1 (13B) and 7B.
- **Parity gate:** At k = 1 with identity weights, the PyTorch backend must match vLLM within a small tolerance.

## 8. Doc fixes from the first review

| # | Fix |
|---|---|
| 8.1 | **FLOPs claim:** In [implementation-plan.md §3C](file:///Users/dainiseun/Downloads/coding/LLM-Looping/docs/implementation-plan.md#L135), change "identical FLOPs" to "equal tokens, examples, and optimizer steps". Looped training costs about 2× the FLOPs of M3. Keep Accuracy-vs-FLOPs as a main figure. |
| 8.2 | **Base-model claims:** Describe GSM8K as "Far-OOD relative to the training data". Do not call the base floor "clean": Dolmino contains math and FLAN-style data. Verify the Dolmino components. |
| 8.3 | **Compute budget:** Add a budget table. The estimate is 120–170 of 200 credits before reruns. The retries, the pilot, and the second seeds add to that total. |
| 8.4 | **Context length:** Measure 3-shot prompt lengths in Milestone 1. Allow a different shot count per benchmark. |
| 8.5 | **SFT template:** Define one M3/M5 prompt template in `prompts.py` and in the plan. |
| 8.6 | **BoardgameQA test mix:** Stratify the 500 test items by the training mix. Report results per depth. |
| 8.7 | **Open ranges:** Fix MMLU (500–1,000) and `max_new_tokens` (512–768) in Milestone 1. |
| 8.8 | **M4 dev score:** Use 3-shot dev exact match or val loss only. |
| 8.9 | **Unit tests:** Run the invariant tests in fp32. Test that β gets a non-zero gradient after one step. |
| 8.10 | **Consistency:** Use one term for the neutral corpus (100% FineWeb-Edu `sample-10BT`). Mark the BBH subsets as "default, subject to the Step 1 lock". Update the flowchart after the docs are locked. |

---

## 9. Reviewer notes (no change to the spec)

1. **Balance between the two datasets.** BoardgameQA can give at most 7,200 traces (15 subsets × 3 labels × 160). TabFact gives up to 6,000. If BoardgameQA yield is low (for example 4,000), the mix tilts toward TabFact. We recommend this rule: set the TabFact cap so that its total is no more than the BoardgameQA total, within the 5k–6k target in `decisions.md`.
2. **Depth in the cell key.** The cell key changed from `(depth, subset, label)` to `(subset, label)`. This change is correct only if each BoardgameQA subset has one depth. Verify this fact when you load the dataset.
3. **Pilot val-loss margin.** At 150 steps, the k = 3 vs. k = 1 loss gap can be small. If the α gates pass but the loss margin fails, extend the pilot first. Do not change the design based on one short run.

---

## 10. Withdrawn proposals

- **"Keep prompts where 2–4 teacher samples agree."** This filter removes the hard multi-hop items.
- **"Sample n traces and keep any correct trace" on label-only tasks.** With n = 4, an item the teacher cannot solve gets through 94% of the time (TabFact) or 80% of the time (BoardgameQA).
- **One parameter group at LR 1e-3 to 1e-2 for α, β, and `step_emb`.** This LR moves the additive terms too far.
- **Clamping α to `[0, 1]`.** Use `tanh`.
- **`[M5(k) − M5(1)] − [M4(k) − M4(1)]` as the only primary metric.** This metric can pass when M5 gives no gain over M3.
- **Each seed must clear its own 95% CI.** Power falls below 50%.
- **Pilot at 5% × 1 epoch.** 17 steps are too few for α to open.
- **Proof-check validation on mismatched pairs.** Entity mismatch makes the check look stronger than it is.
