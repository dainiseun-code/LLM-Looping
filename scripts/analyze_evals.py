#!/usr/bin/env python3
"""Stage 6 statistical synergy analysis, IUT bootstrap CIs, and `evalscope` report export.

Implements the pre-registered Stage 6 protocol (`docs/decisions.md` §1 & §6,
`docs/implementation-plan.md` §3E, `docs/Plan Review.md` §4 & §6):
- Primary endpoint: Pooled Near-OOD (`50% BBH [5 locked subtasks] + 50% ARC-Challenge`).
- Co-primary Intersection-Union Test (IUT) at `k = 3` on seed-averaged per-item scores
  (stratified paired bootstrap `>= 10,000` resamples, 95% lower CI bound `> 0`) PLUS
  strictly positive point estimate on each individual seed:
  1. `M5(3) - M3 > 0` (0-shot head-to-head superiority over standard 16L fine-tuning)
  2. `[M5(3) - M5(1)] - [M4(3) - M4(1)] > 0` (0-shot M5 vs primary 3-shot M4 scaling contrast)
- Conditional `M4` Seed-137 trigger check on Seed-42 Near-OOD (`|M4(3) - M4(1)| >= 1.0` pp
  or Seed-1 95% bootstrap CI excludes `0`).
- Companion & secondary contrasts: `M5(1) - M3` draft penalty, all-0-shot 2x2 interaction
  `(M5(3) - M4(3)) - (M3 - M2)`, exact McNemar quadrant flips, Far-OOD `GSM8K`, In-Domain
  (`BoardgameQA` overall + depth `1/2/3`, `TabFact`), Factual Control `MMLU`, and FLOPs.
- Exports cross-benchmark correctness and per-benchmark native multiclass tables into
  `evalscope` (linked with companion `splitlint_audit.json`) for standalone HTML snapshots.
"""

from __future__ import annotations

import argparse
import math
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
from numpy.typing import NDArray

from llm_looping.config import (
    BASE_1B_ID,
    CONTROL_BENCHMARKS,
    FAR_OOD_BENCHMARKS,
    IN_DOMAIN_BENCHMARKS,
    M1_TEACHER_ID,
    MAX_NEW_TOKENS,
    NEAR_OOD_BENCHMARKS,
    OLMO2_ARCH_GEOMETRY,
    REF_7B_ID,
    REF_13B_ID,
    STAGE4_PRIMARY_SEED,
    STAGE4_SECOND_SEED,
    STAGE6_BOOTSTRAP_RESAMPLES,
    STAGE6_BOOTSTRAP_SEED,
    STAGE6_CI_ALPHA,
    STAGE6_M4_SEED137_TRIGGER_PP,
    STAGE6_SESOI_PP,
)
from llm_looping.data.cot_gen import atomic_write_json
from llm_looping.eval.runner import filter_locked_stage5_candidates

_PARSE_FAIL_LABEL = "__PARSE_FAIL__"
_FINAL_ANSWER_LINE_RE = re.compile(r"Final\s+Answer\s*:\s*([^\n]+)", re.IGNORECASE)
_MCQ_CHOICE_LINE_RE = re.compile(r"^\s*\(?([A-G])[\)\.:]\s*(.+?)\s*$", re.MULTILINE)
_BODY_LETTER_FALLBACK_RE = re.compile(
    r"(?:correct\s+answer|best\s+answer|answer)\s+is\s+\(?([A-G])\)?\b"
)
_SFT_ABSTENTION_LEAK_RE = re.compile(
    r"\b("
    r"unknown|not\s+possible|cannot\s+be\s+determined|cannot\s+determine|"
    r"not\s+enough\s+information|insufficient|proved|disproved|entailed|refuted|"
    r"none\s+of\s+the|not\s+directly\s+applicable|no\s+conclusion|not\s+supported|"
    r"not\s+certain|unanswerable|unsolvable|unproven|not\s+determined|not\s+applicable|"
    r"true|false|yes|no"
    r")\b",
    re.IGNORECASE,
)
_CHOICE_PREFIX_RE = re.compile(r"^[\(\[]?[a-g][\)\]\.:]?\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\.\-\s]+")
_FAILURE_BUCKET_KEYS: tuple[str, ...] = (
    "truncated_no_final",
    "no_final_delim",
    "sft_abstention_leak",
    "exact_option_text",
    "fuzzy_option_text",
    "body_letter_fallback",
    "other_unparseable",
)


def _infer_arch_key(model_id: str) -> str:
    lower = model_id.lower()
    if "32b" in lower or model_id == M1_TEACHER_ID:
        return "32b"
    if "13b" in lower or model_id == REF_13B_ID:
        return "13b"
    if "7b" in lower or model_id == REF_7B_ID:
        return "7b"
    return "1b"


def effective_layers_for_model(model_id: str, loop_k: int = 1) -> int:
    """Return effective transformer depth (`4 + 8*k + 4` for 1B models, fixed for 7B/13B/32B)."""
    arch = _infer_arch_key(model_id)
    if arch == "1b":
        return 4 + 8 * max(1, int(loop_k)) + 4
    return OLMO2_ARCH_GEOMETRY[arch][0]


def estimate_forward_gflops_per_token(model_id: str, loop_k: int = 1) -> float:
    """Estimate dense forward linear FLOPs per token (`2 * active_non_embed_params`) in GFLOPs."""
    arch = _infer_arch_key(model_id)
    _, d, ff, n_heads, kv_heads, vocab = OLMO2_ARCH_GEOMETRY[arch]
    l_eff = effective_layers_for_model(model_id, loop_k=loop_k)
    d_kv = d * kv_heads // n_heads
    params_per_layer = 2 * d * d + 2 * d * d_kv + 3 * d * ff
    active_params = l_eff * params_per_layer + d * vocab
    return float(2.0 * active_params / 1e9)


@dataclass(frozen=True)
class BootstrapContrast:
    """Stratified paired bootstrap estimate and 95% percentile confidence interval."""

    point: float
    ci_low: float
    ci_high: float
    se: float
    p_one_sided_le_zero: float
    n_items: int
    strata_counts: dict[str, int]
    strata_weights: dict[str, float]
    n_resamples: int
    seed: int

    @property
    def point_pp(self) -> float:
        return self.point * 100.0

    @property
    def ci_low_pp(self) -> float:
        return self.ci_low * 100.0

    @property
    def ci_high_pp(self) -> float:
        return self.ci_high * 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "point": self.point,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "point_pp": self.point_pp,
            "ci_low_pp": self.ci_low_pp,
            "ci_high_pp": self.ci_high_pp,
            "se_pp": self.se * 100.0,
            "p_one_sided_le_zero": self.p_one_sided_le_zero,
            "n_items": self.n_items,
            "strata_counts": self.strata_counts,
            "strata_weights": self.strata_weights,
            "n_resamples": self.n_resamples,
            "seed": self.seed,
        }


def classify_against_sesoi(ci_low_pp: float, ci_high_pp: float, sesoi_pp: float) -> dict[str, Any]:
    """Classify a contrast's 95% CI against the pre-registered SESOI (decisions.md §1).

    positive: lower bound > 0. negative: upper bound < 0. bounded_null: CI includes 0 and the
    upper bound is below the SESOI, ruling out gains >= SESOI. inconclusive: CI includes 0 and
    reaches the SESOI.
    """
    if not (math.isfinite(ci_low_pp) and math.isfinite(ci_high_pp)):
        raise ValueError(f"Non-finite CI bounds: [{ci_low_pp}, {ci_high_pp}]")
    if ci_low_pp > ci_high_pp:
        raise ValueError(f"CI lower bound {ci_low_pp} exceeds upper bound {ci_high_pp}")
    if not (math.isfinite(sesoi_pp) and sesoi_pp > 0.0):
        raise ValueError(f"sesoi_pp must be a positive finite number, got {sesoi_pp}")
    excludes_gain = ci_high_pp < sesoi_pp
    if ci_low_pp > 0.0:
        outcome = "positive"
    elif ci_high_pp < 0.0:
        outcome = "negative"
    elif excludes_gain:
        outcome = "bounded_null"
    else:
        outcome = "inconclusive"
    return {"sesoi_pp": sesoi_pp, "excludes_gain_ge_sesoi": excludes_gain, "outcome": outcome}


def stratified_paired_bootstrap(
    strata_diffs: Mapping[str, NDArray[np.float64]],
    strata_weights: Mapping[str, float],
    *,
    n_resamples: int = STAGE6_BOOTSTRAP_RESAMPLES,
    seed: int = STAGE6_BOOTSTRAP_SEED,
    alpha: float = STAGE6_CI_ALPHA,
) -> BootstrapContrast:
    """Compute a deterministic stratified paired bootstrap percentile CI over weighted strata."""
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if not strata_diffs:
        raise ValueError("strata_diffs must contain at least one stratum.")

    sorted_names = sorted(strata_diffs)
    raw_weights: dict[str, float] = {}
    for name in sorted_names:
        arr = np.asarray(strata_diffs[name], dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(f"Stratum {name!r} must be a non-empty 1D array.")
        w = float(strata_weights.get(name, 0.0))
        if w <= 0.0:
            raise ValueError(f"Stratum {name!r} must have strictly positive weight, got {w}.")
        raw_weights[name] = w

    weight_sum = sum(raw_weights.values())
    norm_weights = {k: v / weight_sum for k, v in raw_weights.items()}
    arrays = {k: np.asarray(strata_diffs[k], dtype=np.float64) for k in sorted_names}
    counts = {k: int(arrays[k].size) for k in sorted_names}

    point = float(sum(norm_weights[k] * float(arrays[k].mean()) for k in sorted_names))

    rng = np.random.default_rng(seed)
    boot = np.zeros(n_resamples, dtype=np.float64)
    chunk_size = 2000
    for start in range(0, n_resamples, chunk_size):
        end = min(start + chunk_size, n_resamples)
        b_len = end - start
        acc = np.zeros(b_len, dtype=np.float64)
        for name in sorted_names:
            arr = arrays[name]
            idx = rng.integers(0, arr.size, size=(b_len, arr.size))
            acc += norm_weights[name] * arr[idx].mean(axis=1)
        boot[start:end] = acc

    ci_low, ci_high = (
        float(np.quantile(boot, alpha / 2.0)),
        float(np.quantile(boot, 1.0 - alpha / 2.0)),
    )
    se = float(np.std(boot, ddof=1))
    p_le_zero = float(np.mean(boot <= 0.0))

    return BootstrapContrast(
        point=point,
        ci_low=ci_low,
        ci_high=ci_high,
        se=se,
        p_one_sided_le_zero=p_le_zero,
        n_items=sum(counts.values()),
        strata_counts=counts,
        strata_weights=norm_weights,
        n_resamples=n_resamples,
        seed=seed,
    )


def exact_mcnemar_test(
    a_correct: NDArray[np.int64], b_correct: NDArray[np.int64]
) -> dict[str, Any]:
    """Compute exact two-sided binomial McNemar test and loop-rescued/regressed quadrant flips."""
    if a_correct.shape != b_correct.shape or a_correct.ndim != 1:
        raise ValueError("a_correct and b_correct must be 1D arrays of identical length.")
    a_bool = a_correct.astype(bool)
    b_bool = b_correct.astype(bool)
    both_right = int(np.sum(a_bool & b_bool))
    both_wrong = int(np.sum((~a_bool) & (~b_bool)))
    a_only_regressed = int(np.sum(a_bool & (~b_bool)))
    b_only_rescued = int(np.sum((~a_bool) & b_bool))
    n_disc = a_only_regressed + b_only_rescued

    if n_disc == 0:
        p_exact = 1.0
    else:
        k_min = min(a_only_regressed, b_only_rescued)
        # Exact binomial two-sided p-value using log-factorial for numerical stability
        log_half_n = -n_disc * math.log(2.0)
        tail_prob = 0.0
        for i in range(k_min + 1):
            log_comb = math.lgamma(n_disc + 1) - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1)
            tail_prob += math.exp(log_comb + log_half_n)
        p_exact = min(1.0, 2.0 * tail_prob)

    return {
        "n_items": int(a_correct.size),
        "both_right": both_right,
        "both_wrong": both_wrong,
        "regressed_a_only": a_only_regressed,
        "rescued_b_only": b_only_rescued,
        "net_gain_items": b_only_rescued - a_only_regressed,
        "discordant_items": n_disc,
        "mcnemar_exact_p": p_exact,
    }


def _slice_df(
    df: pl.DataFrame,
    *,
    model_id: str,
    prompt_mode: str,
    loop_k: int,
    seed: int | None = None,
) -> pl.DataFrame:
    mask = (
        (pl.col("model_id") == model_id)
        & (pl.col("prompt_mode") == prompt_mode)
        & (pl.col("loop_k") == loop_k)
    )
    if seed is not None:
        mask = mask & (pl.col("seed") == seed)
    return df.filter(mask)


def _available_seeds(
    df: pl.DataFrame,
    *,
    model_id: str,
    prompt_mode: str,
    loop_k: int,
    benchmarks: Sequence[str],
) -> list[int]:
    """Seeds with rows for EVERY benchmark in `benchmarks` (partial seeds are excluded).

    A seed with only some benchmarks (an interrupted run) is left out instead of crashing the
    aligned-vector step for every tier.
    """
    sub = _slice_df(df, model_id=model_id, prompt_mode=prompt_mode, loop_k=loop_k).filter(
        pl.col("benchmark").is_in(list(benchmarks))
    )
    if sub.height == 0:
        return []
    need = len(set(benchmarks))
    per_seed = sub.group_by("seed").agg(pl.col("benchmark").n_unique().alias("n_bench"))
    return sorted(int(s) for s in per_seed.filter(pl.col("n_bench") == need)["seed"].to_list())


def _aligned_benchmark_vectors(
    df: pl.DataFrame,
    *,
    benchmarks: Sequence[str],
    specs: Mapping[str, tuple[str, str, int, Sequence[int]]],
) -> tuple[dict[str, list[str]], dict[str, dict[str, NDArray[np.float64]]]]:
    """Extract seed-averaged per-item correctness arrays aligned on identical item_ids per bench.

    `specs` maps `alias -> (model_id, prompt_mode, loop_k, seeds_to_average)`.
    Returns `(bench_to_item_ids, alias_to_bench_scores)`.
    """
    per_alias_maps: dict[str, dict[str, dict[str, float]]] = {}
    for alias, (model_id, prompt_mode, loop_k, seeds) in specs.items():
        if not seeds:
            raise ValueError(f"No seeds available for condition {alias!r}")
        bench_maps: dict[str, dict[str, float]] = {}
        for bench in benchmarks:
            seed_maps: list[dict[str, float]] = []
            for seed in seeds:
                sub = _slice_df(
                    df,
                    model_id=model_id,
                    prompt_mode=prompt_mode,
                    loop_k=loop_k,
                    seed=seed,
                ).filter(pl.col("benchmark") == bench)
                if sub.height == 0:
                    raise ValueError(
                        f"Missing rows for {alias!r} (model={model_id}, mode={prompt_mode}, "
                        f"k={loop_k}, seed={seed}, benchmark={bench})."
                    )
                if sub.unique(subset=["item_id"]).height != sub.height:
                    raise ValueError(
                        f"Duplicate item_id in {alias!r} seed={seed} benchmark={bench}."
                    )
                seed_maps.append(
                    {
                        str(r["item_id"]): float(r["is_correct"])
                        for r in sub.select(["item_id", "is_correct"]).iter_rows(named=True)
                    }
                )
            ref_ids = set(seed_maps[0])
            for s_idx, sm in enumerate(seed_maps[1:], start=1):
                if set(sm) != ref_ids:
                    raise ValueError(
                        f"Item ID mismatch across seeds for {alias!r} benchmark={bench} "
                        f"(seed index {s_idx})."
                    )
            bench_maps[bench] = {
                item_id: sum(sm[item_id] for sm in seed_maps) / float(len(seed_maps))
                for item_id in ref_ids
            }
        per_alias_maps[alias] = bench_maps

    bench_item_ids: dict[str, list[str]] = {}
    alias_vectors: dict[str, dict[str, NDArray[np.float64]]] = {alias: {} for alias in specs}
    for bench in benchmarks:
        shared_sets = [set(per_alias_maps[alias][bench]) for alias in specs]
        first_set = shared_sets[0]
        for other_alias, other_set in zip(list(specs)[1:], shared_sets[1:], strict=True):
            if other_set != first_set:
                raise ValueError(
                    f"Incomplete item_id overlap on benchmark {bench!r} between conditions "
                    f"(diff count={len(first_set ^ other_set)}, vs {other_alias!r})."
                )
        ordered_ids = sorted(first_set)
        if not ordered_ids:
            raise ValueError(f"Zero items found for benchmark {bench!r}.")
        bench_item_ids[bench] = ordered_ids
        for alias in specs:
            bmap = per_alias_maps[alias][bench]
            alias_vectors[alias][bench] = np.array(
                [bmap[iid] for iid in ordered_ids], dtype=np.float64
            )

    return bench_item_ids, alias_vectors


def _equal_weights(benchmarks: Sequence[str]) -> dict[str, float]:
    w = 1.0 / float(len(benchmarks))
    return {b: w for b in benchmarks}


def _weighted_point(
    bench_arrays: Mapping[str, NDArray[np.float64]],
    weights: Mapping[str, float],
) -> float:
    w_sum = sum(weights[b] for b in bench_arrays)
    return float(sum((weights[b] / w_sum) * float(bench_arrays[b].mean()) for b in bench_arrays))


def _evaluate_endpoint_contrasts(
    df: pl.DataFrame,
    *,
    benchmarks: Sequence[str],
    m2_id: str,
    m3_id: str,
    m4_id: str,
    m5_id: str,
    n_resamples: int,
    bootstrap_seed: int,
    alpha: float,
    sesoi_pp: float | None = None,
) -> dict[str, Any]:
    """Compute IUT gates, draft penalty, 0-shot 2x2 interaction, and McNemar flips for a tier.

    When `sesoi_pp` is given (pre-registered for Near-OOD only), each IUT contrast also carries a
    `sesoi` classification of its CI.
    """
    present_benches = [b for b in benchmarks if df.filter(pl.col("benchmark") == b).height > 0]
    if not present_benches:
        return {"available": False, "benchmarks": list(benchmarks)}
    weights = _equal_weights(present_benches)

    seeds_m3 = _available_seeds(
        df, model_id=m3_id, prompt_mode="0shot", loop_k=1, benchmarks=present_benches
    )
    seeds_m5_k1 = _available_seeds(
        df, model_id=m5_id, prompt_mode="0shot", loop_k=1, benchmarks=present_benches
    )
    seeds_m5_k3 = _available_seeds(
        df, model_id=m5_id, prompt_mode="0shot", loop_k=3, benchmarks=present_benches
    )
    seeds_m4_3s_k1 = _available_seeds(
        df, model_id=m4_id, prompt_mode="3shot", loop_k=1, benchmarks=present_benches
    )
    seeds_m4_3s_k3 = _available_seeds(
        df, model_id=m4_id, prompt_mode="3shot", loop_k=3, benchmarks=present_benches
    )
    seeds_m4_0s_k3 = _available_seeds(
        df, model_id=m4_id, prompt_mode="0shot", loop_k=3, benchmarks=present_benches
    )
    seeds_m2_0s = _available_seeds(
        df, model_id=m2_id, prompt_mode="0shot", loop_k=1, benchmarks=present_benches
    )
    seeds_m2_3s = _available_seeds(
        df, model_id=m2_id, prompt_mode="3shot", loop_k=1, benchmarks=present_benches
    )

    missing_benches = [b for b in benchmarks if b not in present_benches]
    result: dict[str, Any] = {
        "available": True,
        "benchmarks": present_benches,
        # A missing benchmark silently re-weights the pooled endpoint, so it blocks the verdict
        "missing_benchmarks": missing_benches,
        "weights": weights,
        "seeds_found": {
            "m2_3shot": seeds_m2_3s,
            "m2_0shot": seeds_m2_0s,
            "m3_0shot_k1": seeds_m3,
            "m4_3shot_k1": seeds_m4_3s_k1,
            "m4_3shot_k3": seeds_m4_3s_k3,
            "m4_0shot_k3": seeds_m4_0s_k3,
            "m5_0shot_k1": seeds_m5_k1,
            "m5_0shot_k3": seeds_m5_k3,
        },
    }

    # Gate 1: M5(3) - M3 (0-shot)
    shared_g1 = sorted(set(seeds_m5_k3) & set(seeds_m3))
    if shared_g1:
        _, vecs = _aligned_benchmark_vectors(
            df,
            benchmarks=present_benches,
            specs={
                "m5_k3": (m5_id, "0shot", 3, shared_g1),
                "m3_k1": (m3_id, "0shot", 1, shared_g1),
            },
        )
        diffs = {b: vecs["m5_k3"][b] - vecs["m3_k1"][b] for b in present_benches}
        boot = stratified_paired_bootstrap(
            diffs, weights, n_resamples=n_resamples, seed=bootstrap_seed, alpha=alpha
        )
        per_seed_pp: dict[str, float] = {}
        mcnemar_by_seed: dict[str, dict[str, Any]] = {}
        for s in shared_g1:
            _, s_vecs = _aligned_benchmark_vectors(
                df,
                benchmarks=present_benches,
                specs={"m5_k3": (m5_id, "0shot", 3, [s]), "m3_k1": (m3_id, "0shot", 1, [s])},
            )
            s_diffs = {b: s_vecs["m5_k3"][b] - s_vecs["m3_k1"][b] for b in present_benches}
            per_seed_pp[str(s)] = _weighted_point(s_diffs, weights) * 100.0
            a_all = np.concatenate([s_vecs["m3_k1"][b] for b in present_benches]).astype(np.int64)
            b_all = np.concatenate([s_vecs["m5_k3"][b] for b in present_benches]).astype(np.int64)
            mcnemar_by_seed[str(s)] = exact_mcnemar_test(a_all, b_all)

        per_seed_positive = all(v > 0.0 for v in per_seed_pp.values())
        ci_lower_positive = boot.ci_low > 0.0
        result["gate1_m5_k3_minus_m3"] = {
            **boot.to_dict(),
            "seeds_used": shared_g1,
            "per_seed_point_pp": per_seed_pp,
            "seed_spread_pp": (max(per_seed_pp.values()) - min(per_seed_pp.values()))
            if len(per_seed_pp) >= 2
            else 0.0,
            "ci_lower_gt_zero": ci_lower_positive,
            "all_seeds_positive": per_seed_positive,
            "passed": ci_lower_positive and per_seed_positive,
            "mcnemar_by_seed": mcnemar_by_seed,
        }
        if sesoi_pp is not None:
            result["gate1_m5_k3_minus_m3"]["sesoi"] = classify_against_sesoi(
                boot.ci_low_pp, boot.ci_high_pp, sesoi_pp
            )

    # Gate 2: [M5(3) - M5(1)] - [M4(3) - M4(1)] (0-shot M5 vs primary 3-shot M4)
    shared_m5 = sorted(set(seeds_m5_k3) & set(seeds_m5_k1))
    shared_m4 = sorted(set(seeds_m4_3s_k3) & set(seeds_m4_3s_k1))
    if shared_m5 and shared_m4:
        _, vecs = _aligned_benchmark_vectors(
            df,
            benchmarks=present_benches,
            specs={
                "m5_k3": (m5_id, "0shot", 3, shared_m5),
                "m5_k1": (m5_id, "0shot", 1, shared_m5),
                "m4_k3": (m4_id, "3shot", 3, shared_m4),
                "m4_k1": (m4_id, "3shot", 1, shared_m4),
            },
        )
        m5_gain = {b: vecs["m5_k3"][b] - vecs["m5_k1"][b] for b in present_benches}
        m4_gain = {b: vecs["m4_k3"][b] - vecs["m4_k1"][b] for b in present_benches}
        diffs = {b: m5_gain[b] - m4_gain[b] for b in present_benches}
        boot = stratified_paired_bootstrap(
            diffs, weights, n_resamples=n_resamples, seed=bootstrap_seed + 1, alpha=alpha
        )
        boot_m5_gain = stratified_paired_bootstrap(
            m5_gain, weights, n_resamples=n_resamples, seed=bootstrap_seed + 2, alpha=alpha
        )
        boot_m4_gain = stratified_paired_bootstrap(
            m4_gain, weights, n_resamples=n_resamples, seed=bootstrap_seed + 3, alpha=alpha
        )

        primary_m4_seed = STAGE4_PRIMARY_SEED if STAGE4_PRIMARY_SEED in shared_m4 else shared_m4[0]
        per_seed_pp = {}
        per_seed_m4_paired: dict[str, int] = {}
        m5_loop_mcnemar: dict[str, dict[str, Any]] = {}
        for s in shared_m5:
            m4_s = s if s in shared_m4 else primary_m4_seed
            per_seed_m4_paired[str(s)] = m4_s
            _, s_vecs = _aligned_benchmark_vectors(
                df,
                benchmarks=present_benches,
                specs={
                    "m5_k3": (m5_id, "0shot", 3, [s]),
                    "m5_k1": (m5_id, "0shot", 1, [s]),
                    "m4_k3": (m4_id, "3shot", 3, [m4_s]),
                    "m4_k1": (m4_id, "3shot", 1, [m4_s]),
                },
            )
            s_diffs = {
                b: (s_vecs["m5_k3"][b] - s_vecs["m5_k1"][b])
                - (s_vecs["m4_k3"][b] - s_vecs["m4_k1"][b])
                for b in present_benches
            }
            per_seed_pp[str(s)] = _weighted_point(s_diffs, weights) * 100.0
            a_all = np.concatenate([s_vecs["m5_k1"][b] for b in present_benches]).astype(np.int64)
            b_all = np.concatenate([s_vecs["m5_k3"][b] for b in present_benches]).astype(np.int64)
            m5_loop_mcnemar[str(s)] = exact_mcnemar_test(a_all, b_all)

        per_seed_positive = all(v > 0.0 for v in per_seed_pp.values())
        ci_lower_positive = boot.ci_low > 0.0
        result["gate2_loop_scaling_contrast"] = {
            **boot.to_dict(),
            "m5_seeds_used": shared_m5,
            "m4_seeds_used": shared_m4,
            "m4_seed137_present": STAGE4_SECOND_SEED in shared_m4,
            "per_seed_m4_paired_seed": per_seed_m4_paired,
            "per_seed_point_pp": per_seed_pp,
            "seed_spread_pp": (max(per_seed_pp.values()) - min(per_seed_pp.values()))
            if len(per_seed_pp) >= 2
            else 0.0,
            "ci_lower_gt_zero": ci_lower_positive,
            "all_seeds_positive": per_seed_positive,
            "passed": ci_lower_positive and per_seed_positive,
            "m5_k3_minus_m5_k1": boot_m5_gain.to_dict(),
            "m4_k3_minus_m4_k1_3shot": boot_m4_gain.to_dict(),
            "m5_loop_mcnemar_by_seed": m5_loop_mcnemar,
        }
        if sesoi_pp is not None:
            result["gate2_loop_scaling_contrast"]["sesoi"] = classify_against_sesoi(
                boot.ci_low_pp, boot.ci_high_pp, sesoi_pp
            )

    # Conditional M4 Seed-137 trigger (on Seed 42 3-shot M4)
    if STAGE4_PRIMARY_SEED in seeds_m4_3s_k3 and STAGE4_PRIMARY_SEED in seeds_m4_3s_k1:
        _, m4_s42 = _aligned_benchmark_vectors(
            df,
            benchmarks=present_benches,
            specs={
                "m4_k3": (m4_id, "3shot", 3, [STAGE4_PRIMARY_SEED]),
                "m4_k1": (m4_id, "3shot", 1, [STAGE4_PRIMARY_SEED]),
            },
        )
        m4_s42_diffs = {b: m4_s42["m4_k3"][b] - m4_s42["m4_k1"][b] for b in present_benches}
        boot_m4_s42 = stratified_paired_bootstrap(
            m4_s42_diffs, weights, n_resamples=n_resamples, seed=bootstrap_seed + 4, alpha=alpha
        )
        abs_ge_1pp = abs(boot_m4_s42.point_pp) >= STAGE6_M4_SEED137_TRIGGER_PP
        ci_excludes_zero = boot_m4_s42.ci_low > 0.0 or boot_m4_s42.ci_high < 0.0
        result["m4_seed137_conditional_trigger"] = {
            **boot_m4_s42.to_dict(),
            "abs_delta_ge_1pp": abs_ge_1pp,
            "ci_excludes_zero": ci_excludes_zero,
            "triggered": abs_ge_1pp or ci_excludes_zero,
        }

    # Companion contrast: M5(1) - M3 (0-shot k=1 shared-core draft penalty)
    shared_draft = sorted(set(seeds_m5_k1) & set(seeds_m3))
    if shared_draft:
        _, vecs = _aligned_benchmark_vectors(
            df,
            benchmarks=present_benches,
            specs={
                "m5_k1": (m5_id, "0shot", 1, shared_draft),
                "m3_k1": (m3_id, "0shot", 1, shared_draft),
            },
        )
        diffs = {b: vecs["m5_k1"][b] - vecs["m3_k1"][b] for b in present_benches}
        boot = stratified_paired_bootstrap(
            diffs, weights, n_resamples=n_resamples, seed=bootstrap_seed + 5, alpha=alpha
        )
        result["companion_m5_k1_minus_m3_draft_penalty"] = {
            **boot.to_dict(),
            "seeds_used": shared_draft,
        }

    # Secondary all-0-shot 2x2 interaction: (M5(3) - M4(3)) - (M3 - M2)
    if shared_g1 and seeds_m4_0s_k3 and seeds_m2_0s:
        _, vecs = _aligned_benchmark_vectors(
            df,
            benchmarks=present_benches,
            specs={
                "m5_k3": (m5_id, "0shot", 3, shared_g1),
                "m4_k3": (m4_id, "0shot", 3, seeds_m4_0s_k3),
                "m3_k1": (m3_id, "0shot", 1, shared_g1),
                "m2_k1": (m2_id, "0shot", 1, seeds_m2_0s),
            },
        )
        diffs = {
            b: (vecs["m5_k3"][b] - vecs["m4_k3"][b]) - (vecs["m3_k1"][b] - vecs["m2_k1"][b])
            for b in present_benches
        }
        boot = stratified_paired_bootstrap(
            diffs, weights, n_resamples=n_resamples, seed=bootstrap_seed + 6, alpha=alpha
        )
        result["secondary_0shot_2x2_interaction"] = {
            **boot.to_dict(),
            "m5_m3_seeds": shared_g1,
            "m4_0shot_seeds": seeds_m4_0s_k3,
            "m2_0shot_seeds": seeds_m2_0s,
        }

    # Direct factor legs: M3 - M2 (0-shot) and M4(3) - M2 (3-shot)
    if seeds_m3 and seeds_m2_0s:
        _, vecs = _aligned_benchmark_vectors(
            df,
            benchmarks=present_benches,
            specs={
                "m3_k1": (m3_id, "0shot", 1, seeds_m3),
                "m2_k1": (m2_id, "0shot", 1, seeds_m2_0s),
            },
        )
        diffs = {b: vecs["m3_k1"][b] - vecs["m2_k1"][b] for b in present_benches}
        result["leg_distillation_only_m3_minus_m2_0shot"] = stratified_paired_bootstrap(
            diffs, weights, n_resamples=n_resamples, seed=bootstrap_seed + 7, alpha=alpha
        ).to_dict()

    if seeds_m4_3s_k3 and seeds_m2_3s:
        _, vecs = _aligned_benchmark_vectors(
            df,
            benchmarks=present_benches,
            specs={
                "m4_k3": (m4_id, "3shot", 3, seeds_m4_3s_k3),
                "m2_k1": (m2_id, "3shot", 1, seeds_m2_3s),
            },
        )
        diffs = {b: vecs["m4_k3"][b] - vecs["m2_k1"][b] for b in present_benches}
        result["leg_looping_only_m4_k3_minus_m2_3shot"] = stratified_paired_bootstrap(
            diffs, weights, n_resamples=n_resamples, seed=bootstrap_seed + 8, alpha=alpha
        ).to_dict()

    # Co-primary IUT verdict for this endpoint
    g1 = result.get("gate1_m5_k3_minus_m3")
    g2 = result.get("gate2_loop_scaling_contrast")
    if g1 is not None and g2 is not None:
        required_seeds = {STAGE4_PRIMARY_SEED, STAGE4_SECOND_SEED}
        trigger = result.get("m4_seed137_conditional_trigger")
        m4_seed137_required = bool(trigger is not None and trigger["triggered"])
        m4_seed137_present = STAGE4_SECOND_SEED in set(g2["m4_seeds_used"])
        multi_seed_complete = (
            required_seeds.issubset(set(g1["seeds_used"]))
            and required_seeds.issubset(set(g2["m5_seeds_used"]))
            and (m4_seed137_present or not m4_seed137_required)
        )
        all_benchmarks_present = not missing_benches
        prelim_passed = bool(g1["passed"]) and bool(g2["passed"])
        result["iut_synergy_verdict"] = {
            "gate1_passed": bool(g1["passed"]),
            "gate2_passed": bool(g2["passed"]),
            "m4_seed137_required": m4_seed137_required,
            "m4_seed137_present": m4_seed137_present,
            "multi_seed_complete": multi_seed_complete,
            "all_benchmarks_present": all_benchmarks_present,
            "preliminary_passed": prelim_passed,
            "final_iut_passed": prelim_passed and multi_seed_complete and all_benchmarks_present,
        }
        if sesoi_pp is not None:
            result["iut_synergy_verdict"]["gate1_sesoi_outcome"] = g1["sesoi"]["outcome"]
            result["iut_synergy_verdict"]["gate2_sesoi_outcome"] = g2["sesoi"]["outcome"]

    return result


def _summarize_leaderboard(df: pl.DataFrame) -> list[dict[str, Any]]:
    """Build per-(model_id, seed, prompt_mode, loop_k) accuracy, tier, and FLOPs leaderboard."""
    # Unify M1 teacher's canonical prompting (3shot BGQA + 0shot others) into one leaderboard row
    norm_df = df.with_columns(
        pl.when(
            (pl.col("model_id") == M1_TEACHER_ID)
            & (
                ((pl.col("benchmark") == "boardgameqa") & (pl.col("prompt_mode") == "3shot"))
                | ((pl.col("benchmark") != "boardgameqa") & (pl.col("prompt_mode") == "0shot"))
            )
        )
        .then(pl.lit("canonical"))
        .otherwise(pl.col("prompt_mode"))
        .alias("prompt_mode")
    )
    bench_agg = (
        norm_df.group_by(["model_id", "seed", "prompt_mode", "loop_k", "benchmark"])
        .agg(
            pl.col("is_correct").mean().alias("acc"),
            (pl.col("pred_extracted") == "").mean().alias("parse_fail"),
            pl.col("prompt_tokens").mean().alias("mean_prompt_tokens"),
            pl.col("gen_tokens").mean().alias("mean_gen_tokens"),
            pl.len().alias("n"),
        )
        .sort(["model_id", "seed", "prompt_mode", "loop_k", "benchmark"])
    )

    by_run: dict[tuple[str, int, str, int], dict[str, dict[str, float]]] = {}
    for row in bench_agg.iter_rows(named=True):
        key = (
            str(row["model_id"]),
            int(row["seed"]),
            str(row["prompt_mode"]),
            int(row["loop_k"]),
        )
        by_run.setdefault(key, {})[str(row["benchmark"])] = {
            "acc": float(row["acc"]),
            "parse_fail": float(row["parse_fail"]),
            "mean_prompt_tokens": float(row["mean_prompt_tokens"]),
            "mean_gen_tokens": float(row["mean_gen_tokens"]),
            "n": float(row["n"]),
        }

    m1_near_ood: float | None = None
    for (mid, _, _, _), bmap in by_run.items():
        if mid == M1_TEACHER_ID and all(b in bmap for b in NEAR_OOD_BENCHMARKS):
            m1_near_ood = 0.5 * (bmap["bbh"]["acc"] + bmap["arc_challenge"]["acc"])
            break

    rows_out: list[dict[str, Any]] = []
    for (mid, seed, mode, loop_k), bmap in sorted(by_run.items()):
        gflops_tok = estimate_forward_gflops_per_token(mid, loop_k=loop_k)
        total_n = sum(v["n"] for v in bmap.values())
        mean_total_tok = (
            sum((v["mean_prompt_tokens"] + v["mean_gen_tokens"]) * v["n"] for v in bmap.values())
            / total_n
            if total_n > 0
            else 0.0
        )
        tflops_item = gflops_tok * mean_total_tok / 1000.0

        def _tier_mean(
            benches: Sequence[str], _bmap: Mapping[str, dict[str, float]] = bmap
        ) -> float | None:
            present = [_bmap[b]["acc"] for b in benches if b in _bmap]
            return float(sum(present) / len(present)) if len(present) == len(benches) else None

        near_ood = _tier_mean(NEAR_OOD_BENCHMARKS)
        in_domain = _tier_mean(IN_DOMAIN_BENCHMARKS)
        far_ood = _tier_mean(FAR_OOD_BENCHMARKS)
        control = _tier_mean(CONTROL_BENCHMARKS)

        rows_out.append(
            {
                "model_id": mid,
                "seed": seed,
                "prompt_mode": mode,
                "loop_k": loop_k,
                "effective_layers": effective_layers_for_model(mid, loop_k=loop_k),
                "gflops_per_token": gflops_tok,
                "mean_total_tokens": mean_total_tok,
                "tflops_per_problem": tflops_item,
                "in_domain_acc": in_domain,
                "near_ood_acc": near_ood,
                "far_ood_acc": far_ood,
                "control_acc": control,
                "near_ood_pct_of_m1": (
                    (near_ood / m1_near_ood * 100.0)
                    if (near_ood is not None and m1_near_ood and m1_near_ood > 0.0)
                    else None
                ),
                "benchmarks": {
                    b: {
                        "acc": v["acc"],
                        "parse_fail": v["parse_fail"],
                        "mean_gen_tokens": v["mean_gen_tokens"],
                        "n": int(v["n"]),
                    }
                    for b, v in sorted(bmap.items())
                },
            }
        )
    return rows_out


def _summarize_boardgameqa_by_depth(df: pl.DataFrame) -> list[dict[str, Any]]:
    """Summarize BoardgameQA accuracy across rule depths 1, 2, and 3."""
    bgqa = df.filter(pl.col("benchmark") == "boardgameqa")
    if bgqa.height == 0:
        return []
    grouped = (
        bgqa.group_by(["model_id", "seed", "prompt_mode", "loop_k", "rule_depth"])
        .agg(
            pl.col("is_correct").mean().alias("acc"),
            (pl.col("pred_extracted") == "").mean().alias("parse_fail"),
            pl.len().alias("n"),
        )
        .sort(["model_id", "seed", "prompt_mode", "loop_k", "rule_depth"])
    )
    return [
        {
            "model_id": str(r["model_id"]),
            "seed": int(r["seed"]),
            "prompt_mode": str(r["prompt_mode"]),
            "loop_k": int(r["loop_k"]),
            "rule_depth": int(r["rule_depth"]),
            "acc": float(r["acc"]),
            "parse_fail": float(r["parse_fail"]),
            "n": int(r["n"]),
        }
        for r in grouped.iter_rows(named=True)
        if r["rule_depth"] is not None
    ]


def _normalize_option_text(text: str) -> str:
    """Normalize MCQ option text or a Final Answer tail for deterministic matching."""
    cleaned = text.strip().lower()
    cleaned = _CHOICE_PREFIX_RE.sub("", cleaned)
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_mcq_choices(question_body: str, valid_choices: str = "") -> dict[str, str]:
    """Extract `{letter: choice_text}` pairs from a frozen candidate `question_body`."""
    allowed = {c.strip().upper() for c in valid_choices.split(",") if c.strip()}
    choices: dict[str, str] = {}
    for match in _MCQ_CHOICE_LINE_RE.finditer(question_body or ""):
        letter = match.group(1).upper()
        if allowed and letter not in allowed:
            continue
        choices[letter] = match.group(2).strip()
    return choices


def _normalize_choice_label(label: str) -> str:
    """Normalize MCQ ground-truth labels such as `(A)` or `A` to bare uppercase letters."""
    return label.strip().strip("()").strip().upper()


def classify_parse_failure(
    pred_raw: str,
    *,
    gen_tokens: int,
    choices: Mapping[str, str],
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> tuple[str, str | None]:
    """Categorize a strict-parser failure and optionally recover an unambiguous MCQ letter."""
    matches = _FINAL_ANSWER_LINE_RE.findall(pred_raw or "")
    if not matches:
        return ("truncated_no_final" if gen_tokens >= max_new_tokens else "no_final_delim"), None

    final_tail = matches[-1].strip()
    norm_tail = _normalize_option_text(final_tail)

    if choices and norm_tail:
        exact_hits = [
            letter for letter, text in choices.items() if _normalize_option_text(text) == norm_tail
        ]
        if len(exact_hits) == 1:
            return "exact_option_text", exact_hits[0]

    if _SFT_ABSTENTION_LEAK_RE.search(final_tail):
        return "sft_abstention_leak", None

    if choices and norm_tail:
        if len(norm_tail) >= 2:
            fuzzy_hits = [
                letter
                for letter, text in choices.items()
                if (norm_opt := _normalize_option_text(text))
                and (norm_tail in norm_opt or (len(norm_opt) >= 2 and norm_opt in norm_tail))
            ]
        elif norm_tail.isdigit():
            digit_re = re.compile(rf"\b{re.escape(norm_tail)}\b")
            fuzzy_hits = [
                letter
                for letter, text in choices.items()
                if digit_re.search(_normalize_option_text(text))
            ]
        else:
            fuzzy_hits = []
        if len(fuzzy_hits) == 1:
            return "fuzzy_option_text", fuzzy_hits[0]

    if choices:
        body_hits = [
            letter.upper()
            for letter in _BODY_LETTER_FALLBACK_RE.findall(pred_raw or "")
            if letter.upper() in choices
        ]
        if body_hits:
            return "body_letter_fallback", body_hits[-1]

    return "other_unparseable", None


def _build_choice_lookup(candidates_df: pl.DataFrame) -> dict[str, dict[str, str]]:
    """Build `{item_id: {letter: option_text}}` lookup from frozen candidate items."""
    required = {"item_id", "question_body"}
    missing = required - set(candidates_df.columns)
    if missing:
        raise ValueError(f"candidates_df is missing required column(s): {sorted(missing)}")
    has_valid = "valid_choices" in candidates_df.columns
    cols = ["item_id", "question_body"] + (["valid_choices"] if has_valid else [])
    lookup: dict[str, dict[str, str]] = {}
    for row in candidates_df.select(cols).unique(subset=["item_id"]).iter_rows(named=True):
        valid_str = str(row["valid_choices"] or "") if has_valid else ""
        choices = parse_mcq_choices(str(row["question_body"] or ""), valid_choices=valid_str)
        if choices:
            lookup[str(row["item_id"])] = choices
    return lookup


def analyze_parse_failure_sensitivity(
    df: pl.DataFrame,
    *,
    candidates_df: pl.DataFrame | None = None,
    m2_id: str = "m2",
    m3_id: str = "m3",
    m4_id: str = "m4",
    m5_id: str = "m5",
    n_resamples: int = STAGE6_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = STAGE6_BOOTSTRAP_SEED,
    alpha: float = STAGE6_CI_ALPHA,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Decompose strict parse failures and run offline option-text-resolved sensitivity analysis.

    This is strictly a secondary diagnostic over saved `pred_raw` outputs; primary pre-registered
    strict-parser endpoints remain untouched.
    """
    choice_lookup = _build_choice_lookup(candidates_df) if candidates_df is not None else {}
    option_matching_enabled = candidates_df is not None

    exact_correct_col: list[int] = []
    all_correct_col: list[int] = []
    agg_map: dict[tuple[str, str, int, str, int], dict[str, int]] = {}

    cols = [
        "item_id",
        "benchmark",
        "model_id",
        "seed",
        "prompt_mode",
        "loop_k",
        "y_true",
        "pred_raw",
        "pred_extracted",
        "is_correct",
        "gen_tokens",
    ]
    for row in df.select(cols).iter_rows(named=True):
        key = (
            str(row["benchmark"]),
            str(row["model_id"]),
            int(row["seed"]),
            str(row["prompt_mode"]),
            int(row["loop_k"]),
        )
        stats = agg_map.get(key)
        if stats is None:
            stats = {
                "n": 0,
                "strict_correct": 0,
                "parse_fail_count": 0,
                "exact_option_text_correct": 0,
                "fuzzy_option_text_correct": 0,
                "body_letter_fallback_correct": 0,
                **{bucket: 0 for bucket in _FAILURE_BUCKET_KEYS},
            }
            agg_map[key] = stats

        stats["n"] += 1
        strict_right = int(bool(row["is_correct"]))
        stats["strict_correct"] += strict_right
        pred_ext = "" if row["pred_extracted"] is None else str(row["pred_extracted"]).strip()
        if pred_ext:
            exact_correct_col.append(strict_right)
            all_correct_col.append(strict_right)
            continue

        stats["parse_fail_count"] += 1
        choices = choice_lookup.get(str(row["item_id"]), {})
        category, recovered_letter = classify_parse_failure(
            str(row["pred_raw"] or ""),
            gen_tokens=int(row["gen_tokens"] or 0),
            choices=choices,
            max_new_tokens=max_new_tokens,
        )
        stats[category] += 1
        recovered_right = (
            1
            if (
                recovered_letter is not None
                and recovered_letter == _normalize_choice_label(str(row["y_true"] or ""))
            )
            else 0
        )
        if category == "exact_option_text":
            stats["exact_option_text_correct"] += recovered_right
            exact_correct_col.append(recovered_right)
            all_correct_col.append(recovered_right)
        elif category in ("fuzzy_option_text", "body_letter_fallback"):
            stats[f"{category}_correct"] += recovered_right
            exact_correct_col.append(0)
            all_correct_col.append(recovered_right)
        else:
            exact_correct_col.append(0)
            all_correct_col.append(0)

    by_benchmark_run: list[dict[str, Any]] = []
    for key in sorted(agg_map):
        benchmark, model_id, seed, prompt_mode, loop_k = key
        s = agg_map[key]
        n = s["n"]
        parsed_n = n - s["parse_fail_count"]
        exact_total = s["strict_correct"] + s["exact_option_text_correct"]
        all_total = exact_total + s["fuzzy_option_text_correct"] + s["body_letter_fallback_correct"]
        by_benchmark_run.append(
            {
                "benchmark": benchmark,
                "model_id": model_id,
                "seed": seed,
                "prompt_mode": prompt_mode,
                "loop_k": loop_k,
                "n": n,
                "strict_acc": s["strict_correct"] / n,
                "parse_fail_count": s["parse_fail_count"],
                "parse_fail_rate": s["parse_fail_count"] / n,
                "acc_given_parsed": (s["strict_correct"] / parsed_n) if parsed_n > 0 else None,
                "option_text_exact_acc": exact_total / n,
                "option_text_all_acc": all_total / n,
                "buckets": {bucket: s[bucket] for bucket in _FAILURE_BUCKET_KEYS},
                "recovered_correct": {
                    "exact_option_text": s["exact_option_text_correct"],
                    "fuzzy_option_text": s["fuzzy_option_text_correct"],
                    "body_letter_fallback": s["body_letter_fallback_correct"],
                },
            }
        )

    result: dict[str, Any] = {
        "option_text_matching_enabled": option_matching_enabled,
        "by_benchmark_run": by_benchmark_run,
    }
    if option_matching_enabled:
        exact_df = df.with_columns(pl.Series("is_correct", exact_correct_col, dtype=pl.Int64()))
        all_df = df.with_columns(pl.Series("is_correct", all_correct_col, dtype=pl.Int64()))
        result["near_ood_option_text_exact"] = _evaluate_endpoint_contrasts(
            exact_df,
            benchmarks=NEAR_OOD_BENCHMARKS,
            m2_id=m2_id,
            m3_id=m3_id,
            m4_id=m4_id,
            m5_id=m5_id,
            n_resamples=n_resamples,
            bootstrap_seed=bootstrap_seed,
            alpha=alpha,
            sesoi_pp=STAGE6_SESOI_PP,
        )
        result["near_ood_option_text_all"] = _evaluate_endpoint_contrasts(
            all_df,
            benchmarks=NEAR_OOD_BENCHMARKS,
            m2_id=m2_id,
            m3_id=m3_id,
            m4_id=m4_id,
            m5_id=m5_id,
            n_resamples=n_resamples,
            bootstrap_seed=bootstrap_seed,
            alpha=alpha,
            sesoi_pp=STAGE6_SESOI_PP,
        )
    return result


def analyze_eval_predictions(
    predictions_df: pl.DataFrame,
    *,
    candidates_df: pl.DataFrame | None = None,
    locked_only: bool = True,
    m2_id: str = "m2",
    m3_id: str = "m3",
    m4_id: str = "m4",
    m5_id: str = "m5",
    n_resamples: int = STAGE6_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = STAGE6_BOOTSTRAP_SEED,
    alpha: float = STAGE6_CI_ALPHA,
) -> dict[str, Any]:
    """Run the complete Stage 6 statistical analysis and return a JSON-serializable report."""
    df = filter_locked_stage5_candidates(predictions_df) if locked_only else predictions_df
    if df.height == 0:
        raise ValueError("No evaluation rows remain after filtering.")

    # Auto-fallback for M2 if Stage 1 BASE_1B_ID was passed directly without renaming to 'm2'
    models_present = {str(m) for m in df["model_id"].unique().to_list()}
    eff_m2_id = (
        m2_id
        if m2_id in models_present
        else (BASE_1B_ID if BASE_1B_ID in models_present else m2_id)
    )

    near_ood = _evaluate_endpoint_contrasts(
        df,
        benchmarks=NEAR_OOD_BENCHMARKS,
        m2_id=eff_m2_id,
        m3_id=m3_id,
        m4_id=m4_id,
        m5_id=m5_id,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
        alpha=alpha,
        sesoi_pp=STAGE6_SESOI_PP,
    )
    far_ood = _evaluate_endpoint_contrasts(
        df,
        benchmarks=FAR_OOD_BENCHMARKS,
        m2_id=eff_m2_id,
        m3_id=m3_id,
        m4_id=m4_id,
        m5_id=m5_id,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed + 100,
        alpha=alpha,
    )
    in_domain = _evaluate_endpoint_contrasts(
        df,
        benchmarks=IN_DOMAIN_BENCHMARKS,
        m2_id=eff_m2_id,
        m3_id=m3_id,
        m4_id=m4_id,
        m5_id=m5_id,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed + 200,
        alpha=alpha,
    )
    control = _evaluate_endpoint_contrasts(
        df,
        benchmarks=CONTROL_BENCHMARKS,
        m2_id=eff_m2_id,
        m3_id=m3_id,
        m4_id=m4_id,
        m5_id=m5_id,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed + 300,
        alpha=alpha,
    )

    sensitivity = analyze_parse_failure_sensitivity(
        df,
        candidates_df=candidates_df,
        m2_id=eff_m2_id,
        m3_id=m3_id,
        m4_id=m4_id,
        m5_id=m5_id,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
        alpha=alpha,
    )

    return {
        "locked_only": locked_only,
        "total_rows": df.height,
        "models_present": sorted(models_present),
        "primary_near_ood": near_ood,
        "secondary_far_ood_gsm8k": far_ood,
        "in_domain": in_domain,
        "control_mmlu": control,
        "leaderboard": _summarize_leaderboard(df),
        "boardgameqa_by_depth": _summarize_boardgameqa_by_depth(df),
        "parse_failure_sensitivity": sensitivity,
    }


def _resolve_evalscope_bin(explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Configured evalscope binary does not exist: {explicit}")
        return explicit
    on_path = shutil.which("evalscope")
    if on_path:
        return Path(on_path)
    repo_root = Path(__file__).resolve().parents[1]
    sibling = repo_root.parent / "ideas" / "evalscope" / ".venv" / "bin" / "evalscope"
    if sibling.exists():
        return sibling
    return None


def _build_wide_evalscope_table(
    df: pl.DataFrame,
    *,
    value_col: str,
    seed: int = STAGE4_PRIMARY_SEED,
    include_constant_binary_truth: bool = False,
) -> tuple[pl.DataFrame, list[str]]:
    """Pivot canonical long `eval_predictions` into an `evalscope`-ready wide item table."""
    seed_df = df.filter(pl.col("seed") == seed)
    if seed_df.height == 0:
        return pl.DataFrame(), []

    runs = (
        seed_df.select(["model_id", "prompt_mode", "loop_k"])
        .unique()
        .sort(["model_id", "prompt_mode", "loop_k"])
        .iter_rows(named=True)
    )

    meta_cols = [
        "item_id",
        "tier",
        "benchmark",
        "subtask",
        "y_true",
        "rule_depth",
        "bgqa_subset",
        "table_rows",
        "mmlu_subject",
    ]
    base = seed_df.unique(subset=["item_id"]).select(meta_cols).sort("item_id")
    model_cols: list[str] = []

    def _to_pred_expr(col_name: str) -> pl.Expr:
        if value_col == "pred_extracted":
            return (
                pl.when(pl.col("pred_extracted").cast(pl.Utf8()).str.strip_chars() == "")
                .then(pl.lit(_PARSE_FAIL_LABEL))
                .otherwise(pl.col("pred_extracted").cast(pl.Utf8()))
                .alias(col_name)
            )
        return pl.col(value_col).cast(pl.Int64()).alias(col_name)

    # Collapse M1 teacher's canonical prompting (3shot BGQA + 0shot others) into one full column
    m1_sub = seed_df.filter(pl.col("model_id") == M1_TEACHER_ID)
    if m1_sub.height > 0:
        m1_canon = m1_sub.filter(
            ((pl.col("benchmark") == "boardgameqa") & (pl.col("prompt_mode") == "3shot"))
            | ((pl.col("benchmark") != "boardgameqa") & (pl.col("prompt_mode") == "0shot"))
        ).unique(subset=["item_id"])
        if m1_canon.height == base.height:
            col_name = "m1_32b_ceiling"
            base = base.join(
                m1_canon.select(["item_id", _to_pred_expr(col_name)]),
                on="item_id",
                how="inner",
            )
            model_cols.append(col_name)

    for run in runs:
        mid = str(run["model_id"])
        if mid == M1_TEACHER_ID:
            continue
        mode = str(run["prompt_mode"])
        k = int(run["loop_k"])
        col_name = f"{mid.split('/')[-1].replace('-', '_')}_{mode}_k{k}"
        sub = seed_df.filter(
            (pl.col("model_id") == mid) & (pl.col("prompt_mode") == mode) & (pl.col("loop_k") == k)
        ).unique(subset=["item_id"])
        if sub.height != base.height:
            continue

        joined = base.join(
            sub.select(["item_id", _to_pred_expr(col_name)]), on="item_id", how="inner"
        )
        if joined.height == base.height:
            base = joined
            model_cols.append(col_name)

    if base.height == 0 or not model_cols:
        return pl.DataFrame(), []

    if include_constant_binary_truth:
        base = base.with_columns(pl.lit(1, dtype=pl.Int64()).alias("y_true_correct"))
    return base, model_cols


def export_evalscope_reports(
    predictions_df: pl.DataFrame,
    *,
    output_dir: Path,
    splitlint_audit_json: Path | None = None,
    evalscope_bin: Path | None = None,
    seed: int = STAGE4_PRIMARY_SEED,
    locked_only: bool = True,
) -> dict[str, Any]:
    """Run `evalscope report` for cross-benchmark correctness and native multiclass benchmarks."""
    resolved = _resolve_evalscope_bin(evalscope_bin)
    if resolved is None:
        return {
            "executed": False,
            "reason": "evalscope CLI not found on PATH or sibling ideas/evalscope/.venv",
            "artifacts": {},
        }

    df = filter_locked_stage5_candidates(predictions_df) if locked_only else predictions_df
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict[str, str]] = {}

    with tempfile.TemporaryDirectory(prefix="llm-looping-evalscope-") as tmp_dir:
        tmp_path = Path(tmp_dir)

        # 1. Cross-benchmark correctness (binary y_true_correct=1, :hard correctness per model)
        wide_bin, bin_models = _build_wide_evalscope_table(
            df,
            value_col="is_correct",
            seed=seed,
            include_constant_binary_truth=True,
        )
        if wide_bin.height > 0 and bin_models:
            bin_pq = tmp_path / "all_benchmarks_correctness.parquet"
            wide_bin.write_parquet(bin_pq)
            stem = output_dir / f"evalscope_all_correctness_seed{seed}"
            cmd = [
                str(resolved),
                "report",
                str(bin_pq),
                "--task",
                "binary",
                "--y-true",
                "y_true_correct",
                "--id-col",
                "item_id",
                "--exclude-col",
                "y_true",
                "--html",
                f"{stem}.html",
                "--json",
                f"{stem}.json",
                "--markdown",
                f"{stem}.md",
            ]
            for col in bin_models:
                cmd.extend(["--model", f"{col}={col}:hard"])
            if splitlint_audit_json is not None and splitlint_audit_json.exists():
                cmd.extend(["--splitlint-report", str(splitlint_audit_json)])
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"evalscope binary report failed (exit={proc.returncode}): "
                    f"{proc.stderr.strip() or proc.stdout}"
                )
            artifacts["all_benchmarks_correctness"] = {
                "html": f"{stem}.html",
                "json": f"{stem}.json",
                "markdown": f"{stem}.md",
            }

        # 2. Per-benchmark native multiclass confusion matrices (categorical label benchmarks)
        for bench in ("boardgameqa", "tabfact", "arc_challenge", "mmlu"):
            sub_df = df.filter(pl.col("benchmark") == bench)
            if sub_df.height == 0:
                continue
            wide_mc, mc_models = _build_wide_evalscope_table(
                sub_df, value_col="pred_extracted", seed=seed
            )
            if wide_mc.height == 0 or not mc_models:
                continue
            truth_labels = sorted(str(v) for v in wide_mc["y_true"].unique().to_list())
            pred_labels: set[str] = set()
            for col in mc_models:
                pred_labels.update(str(v) for v in wide_mc[col].unique().to_list())
            all_labels = list(truth_labels)
            for lbl in sorted(pred_labels):
                if lbl not in all_labels:
                    all_labels.append(lbl)
            if len(all_labels) < 3 and _PARSE_FAIL_LABEL not in all_labels:
                # evalscope multiclass requires >= 3 labels; keep __PARSE_FAIL__ slot if 2-class
                all_labels.append(_PARSE_FAIL_LABEL)

            mc_pq = tmp_path / f"{bench}_multiclass.parquet"
            wide_mc.write_parquet(mc_pq)
            stem = output_dir / f"evalscope_{bench}_seed{seed}"
            cmd = [
                str(resolved),
                "report",
                str(mc_pq),
                "--task",
                "multiclass",
                "--y-true",
                "y_true",
                "--id-col",
                "item_id",
                "--class-label",
                ",".join(all_labels),
                "--html",
                f"{stem}.html",
                "--json",
                f"{stem}.json",
                "--markdown",
                f"{stem}.md",
            ]
            for col in mc_models:
                cmd.extend(["--model", f"{col}={col}:hard"])
            if splitlint_audit_json is not None and splitlint_audit_json.exists():
                cmd.extend(["--splitlint-report", str(splitlint_audit_json)])
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"evalscope multiclass report for {bench} failed (exit={proc.returncode}): "
                    f"{proc.stderr.strip() or proc.stdout}"
                )
            artifacts[f"{bench}_multiclass"] = {
                "html": f"{stem}.html",
                "json": f"{stem}.json",
                "markdown": f"{stem}.md",
            }

    return {
        "executed": True,
        "evalscope_bin": str(resolved),
        "artifacts": artifacts,
    }


def _format_summary_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown executive summary of the IUT verdict and leaderboard."""
    lines = ["# Stage 6 Evaluation & Synergy Analysis Summary", ""]
    near = cast(dict[str, Any], report.get("primary_near_ood", {}))
    verdict = near.get("iut_synergy_verdict")
    if isinstance(verdict, dict):
        lines.append("## Pre-Registered Primary Endpoint — Pooled Near-OOD (50% BBH + 50% ARC-C)")
        lines.append(
            f"- **Final Multi-Seed IUT Synergy Verdict:** `{verdict['final_iut_passed']}` "
            f"(preliminary=`{verdict['preliminary_passed']}`, "
            f"multi_seed_complete=`{verdict['multi_seed_complete']}`)"
        )
        g1 = near.get("gate1_m5_k3_minus_m3", {})
        if g1:
            lines.append(
                f"- **Gate 1 (`M5(3) - M3`, 0-shot):** `{g1['point_pp']:+.2f}` pp "
                f"(95% CI `[{g1['ci_low_pp']:+.2f}, {g1['ci_high_pp']:+.2f}]` pp, "
                f"per-seed={g1['per_seed_point_pp']}, passed=`{g1['passed']}`)"
            )
        g2 = near.get("gate2_loop_scaling_contrast", {})
        if g2:
            lines.append(
                f"- **Gate 2 (`[M5(3)-M5(1)] - [M4(3)-M4(1)]`):** `{g2['point_pp']:+.2f}` pp "
                f"(95% CI `[{g2['ci_low_pp']:+.2f}, {g2['ci_high_pp']:+.2f}]` pp, "
                f"per-seed={g2['per_seed_point_pp']}, passed=`{g2['passed']}`)"
            )
        draft = near.get("companion_m5_k1_minus_m3_draft_penalty")
        if isinstance(draft, dict):
            lines.append(
                f"- **Draft Penalty (`M5(1) - M3`, 0-shot):** `{draft['point_pp']:+.2f}` pp "
                f"(95% CI `[{draft['ci_low_pp']:+.2f}, {draft['ci_high_pp']:+.2f}]` pp)"
            )
        inter = near.get("secondary_0shot_2x2_interaction")
        if isinstance(inter, dict):
            lines.append(
                f"- **Secondary 0-Shot 2x2 Interaction `(M5(3)-M4(3))-(M3-M2)`:** "
                f"`{inter['point_pp']:+.2f}` pp "
                f"(95% CI `[{inter['ci_low_pp']:+.2f}, {inter['ci_high_pp']:+.2f}]` pp)"
            )
        trig = near.get("m4_seed137_conditional_trigger")
        if isinstance(trig, dict):
            lines.append(
                f"- **Conditional `M4` Seed-137 Trigger (Seed 42 3-shot `M4(3)-M4(1)`):** "
                f"`{trig['point_pp']:+.2f}` pp (95% CI `[{trig['ci_low_pp']:+.2f}, "
                f"{trig['ci_high_pp']:+.2f}]` pp) -> triggered=`{trig['triggered']}`"
            )
        lines.append("")

    lines.append("## Model Leaderboard (Locked 6 Benchmarks)")
    lines.append(
        "| Model | Seed | Mode | k | Layers | GFLOPs/tok | In-Domain | Near-OOD | Far-OOD | MMLU |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    def _pct(val: float | None) -> str:
        return f"{100.0 * val:.2f}%" if val is not None else "—"

    for row in cast(list[dict[str, Any]], report.get("leaderboard", [])):
        lines.append(
            f"| `{row['model_id']}` | {row['seed']} | {row['prompt_mode']} | {row['loop_k']} | "
            f"{row['effective_layers']} | {row['gflops_per_token']:.2f} | "
            f"{_pct(row['in_domain_acc'])} | {_pct(row['near_ood_acc'])} | "
            f"{_pct(row['far_ood_acc'])} | {_pct(row['control_acc'])} |"
        )
    lines.append("")

    sens = report.get("parse_failure_sensitivity")
    if isinstance(sens, dict):
        exact_near = sens.get("near_ood_option_text_exact")
        all_near = sens.get("near_ood_option_text_all")
        if isinstance(exact_near, dict) and isinstance(all_near, dict):
            lines.append(
                "## Secondary Offline Sensitivity — Option-Text-Resolved Near-OOD (Non-Primary)"
            )
            lines.append(
                "| Contrast | Strict (Primary) | +Exact Option Text | +All Recovered (Opt + Body) |"
            )
            lines.append("| :--- | :---: | :---: | :---: |")

            def _fmt_ci(block: Mapping[str, Any] | None) -> str:
                if not isinstance(block, Mapping) or "point_pp" not in block:
                    return "—"
                return (
                    f"`{block['point_pp']:+.2f}` pp "
                    f"(`[{block['ci_low_pp']:+.2f}, {block['ci_high_pp']:+.2f}]`)"
                )

            contrast_specs: list[tuple[str, tuple[str, ...]]] = [
                ("Gate 1 (`M5(3) - M3`)", ("gate1_m5_k3_minus_m3",)),
                ("Gate 2 (`[M5(3)-M5(1)] - [M4(3)-M4(1)]`)", ("gate2_loop_scaling_contrast",)),
                (
                    "↳ `M5(3) - M5(1)` (0-shot)",
                    ("gate2_loop_scaling_contrast", "m5_k3_minus_m5_k1"),
                ),
                (
                    "↳ `M4(3) - M4(1)` (3-shot)",
                    ("gate2_loop_scaling_contrast", "m4_k3_minus_m4_k1_3shot"),
                ),
                ("Draft Penalty (`M5(1) - M3`)", ("companion_m5_k1_minus_m3_draft_penalty",)),
            ]

            def _nested(root: Mapping[str, Any], path: tuple[str, ...]) -> Mapping[str, Any] | None:
                cur: Any = root
                for part in path:
                    if not isinstance(cur, Mapping):
                        return None
                    cur = cur.get(part)
                return cur if isinstance(cur, Mapping) else None

            for label, path in contrast_specs:
                lines.append(
                    f"| {label} | {_fmt_ci(_nested(near, path))} | "
                    f"{_fmt_ci(_nested(exact_near, path))} | {_fmt_ci(_nested(all_near, path))} |"
                )
            lines.append("")

        sens_rows = [
            r
            for r in cast(list[dict[str, Any]], sens.get("by_benchmark_run", []))
            if (r["parse_fail_rate"] >= 0.05 and r["parse_fail_rate"] < 0.95)
            or r["buckets"]["exact_option_text"] > 0
        ]
        if sens_rows:
            lines.append("## Parse-Failure Mode Decomposition (Secondary Diagnostic)")
            lines.append(
                "| Benchmark | Model | Seed | Mode | k | Strict | Parsed Acc | Fail | "
                "Trunc | SFT Leak | Exact Opt (Corr) | Fuzzy+Body (Corr) | +Exact | +All |"
            )
            lines.append(
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | "
                ":---: | :---: | :---: | :---: | :---: | :---: |"
            )
            for r in sens_rows:
                b = r["buckets"]
                rc = r["recovered_correct"]
                ex_n = b["exact_option_text"]
                ex_c = rc["exact_option_text"]
                fb_n = b["fuzzy_option_text"] + b["body_letter_fallback"]
                fb_c = rc["fuzzy_option_text"] + rc["body_letter_fallback"]
                lines.append(
                    f"| {r['benchmark']} | `{r['model_id']}` | {r['seed']} | {r['prompt_mode']} | "
                    f"{r['loop_k']} | {_pct(r['strict_acc'])} | {_pct(r['acc_given_parsed'])} | "
                    f"{_pct(r['parse_fail_rate'])} | {b['truncated_no_final']} | "
                    f"{b['sft_abstention_leak']} | {ex_n} ({ex_c}) | "
                    f"{fb_n} ({fb_c}) | {_pct(r['option_text_exact_acc'])} | "
                    f"{_pct(r['option_text_all_acc'])} |"
                )
            lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Stage 6 IUT synergy bootstrap analysis and optional evalscope export."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to canonical eval_predictions.parquet",
    )
    parser.add_argument(
        "--candidates-parquet",
        type=Path,
        default=None,
        help=(
            "Optional frozen stage1_candidate_items.parquet to enable secondary offline "
            "MCQ option-text-resolved sensitivity analysis"
        ),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Path to write stage6_analysis_summary.json",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=None,
        help="Optional Markdown summary report path",
    )
    parser.add_argument(
        "--splitlint-audit",
        type=Path,
        default=None,
        help="Optional splitlint_audit.json to link into evalscope snapshots",
    )
    parser.add_argument(
        "--evalscope-dir",
        type=Path,
        default=None,
        help="Optional directory to write evalscope HTML/JSON/Markdown snapshots",
    )
    parser.add_argument(
        "--evalscope-bin",
        type=Path,
        default=None,
        help="Optional explicit path to evalscope CLI binary",
    )
    parser.add_argument(
        "--no-evalscope",
        action="store_true",
        help="Skip invoking evalscope CLI even if --evalscope-dir is provided",
    )
    parser.add_argument(
        "--resamples",
        type=int,
        default=STAGE6_BOOTSTRAP_RESAMPLES,
        help=f"Stratified paired bootstrap resamples (default {STAGE6_BOOTSTRAP_RESAMPLES})",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=STAGE6_BOOTSTRAP_SEED,
        help="Deterministic RNG seed for paired bootstrap",
    )
    parser.add_argument(
        "--all-candidates",
        action="store_true",
        help="Include dropped Stage 1 BBH candidate subtasks (default: locked 6 benchmarks only)",
    )
    parser.add_argument("--m2-id", default="m2", help="Model ID for M2 base student")
    parser.add_argument("--m3-id", default="m3", help="Model ID for M3 standard FT")
    parser.add_argument("--m4-id", default="m4", help="Model ID for M4 looped neutral")
    parser.add_argument("--m5-id", default="m5", help="Model ID for M5 looped CoT")
    args = parser.parse_args(argv)

    pred_df = pl.read_parquet(args.predictions)
    cand_df = pl.read_parquet(args.candidates_parquet) if args.candidates_parquet else None
    report = analyze_eval_predictions(
        pred_df,
        candidates_df=cand_df,
        locked_only=not args.all_candidates,
        m2_id=args.m2_id,
        m3_id=args.m3_id,
        m4_id=args.m4_id,
        m5_id=args.m5_id,
        n_resamples=args.resamples,
        bootstrap_seed=args.bootstrap_seed,
    )

    if args.evalscope_dir is not None and not args.no_evalscope:
        report["evalscope"] = export_evalscope_reports(
            pred_df,
            output_dir=args.evalscope_dir,
            splitlint_audit_json=args.splitlint_audit,
            evalscope_bin=args.evalscope_bin,
            locked_only=not args.all_candidates,
        )

    atomic_write_json(report, args.output_json)
    md = _format_summary_markdown(report)
    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
