"""Per-loop `(layer, loop_step)` KV-cache for autoregressive LoopedOLMo2 generation."""

from __future__ import annotations

from typing import Any

import torch
from transformers.cache_utils import DynamicCache


def _extract_populated_slots(cache: DynamicCache) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Extract populated `layer_idx -> (keys, values)` across transformers 4.48+ and 5.x."""
    populated: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    layers: Any = getattr(cache, "layers", None)
    if layers is not None:
        for idx, layer in enumerate(layers):
            is_init = bool(getattr(layer, "is_initialized", False))
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if (
                is_init
                and isinstance(keys, torch.Tensor)
                and isinstance(values, torch.Tensor)
                and keys.numel() > 0
            ):
                populated[idx] = (keys, values)
        return populated

    key_cache: Any = getattr(cache, "key_cache", None)
    value_cache: Any = getattr(cache, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        for idx, (keys, values) in enumerate(zip(key_cache, value_cache, strict=True)):
            if (
                isinstance(keys, torch.Tensor)
                and isinstance(values, torch.Tensor)
                and keys.numel() > 0
            ):
                populated[idx] = (keys, values)
    return populated


def _batch_select_dynamic_cache(cache: DynamicCache, indices: torch.Tensor) -> None:
    """Select batch indices on a DynamicCache across transformers 4.48+ and 5.x."""
    native = getattr(cache, "batch_select_indices", None)
    if callable(native):
        native(indices)
        return
    key_cache: Any = getattr(cache, "key_cache", None)
    value_cache: Any = getattr(cache, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        for idx in range(len(key_cache)):
            if isinstance(key_cache[idx], torch.Tensor) and key_cache[idx].numel() > 0:
                key_cache[idx] = key_cache[idx].index_select(0, indices)
                value_cache[idx] = value_cache[idx].index_select(0, indices)


class PerLoopKVCache:
    """Maintains separate KV-cache slots for Prelude/Coda (`step=0`) and each Core loop `1..k`.

    For a 16-layer `4 Prelude -> 8 Core x k -> 4 Coda` partition, a forward pass at loop
    depth `k` populates exactly `4 + 8*k + 4` distinct `(layer_idx, loop_step)` KV slots.
    """

    def __init__(self) -> None:
        self._prelude_coda_cache: DynamicCache = DynamicCache()
        self._core_caches: dict[int, DynamicCache] = {}

    @property
    def prelude_coda_cache(self) -> DynamicCache:
        """Underlying `DynamicCache` storing Prelude and Coda layers (`loop_step = 0`)."""
        return self._prelude_coda_cache

    def cache_for_prelude_coda(self) -> DynamicCache:
        """Return the cache used by Prelude and Coda layers (`loop_step = 0`)."""
        return self._prelude_coda_cache

    def cache_for_core_step(self, loop_step: int) -> DynamicCache:
        """Return the dedicated `DynamicCache` for Core pass `loop_step` (1-indexed)."""
        if loop_step < 1:
            raise ValueError(f"Core loop_step must be >= 1, got {loop_step}")
        if loop_step not in self._core_caches:
            self._core_caches[loop_step] = DynamicCache()
        return self._core_caches[loop_step]

    def get_seq_length(self, layer_idx: int = 0, loop_step: int = 0) -> int:
        """Return cached sequence length for `(layer_idx, loop_step)` (defaults to layer 0)."""
        if loop_step == 0:
            return int(self._prelude_coda_cache.get_seq_length(layer_idx))
        core_cache = self._core_caches.get(loop_step)
        if core_cache is None:
            return 0
        return int(core_cache.get_seq_length(layer_idx))

    def slot_keys(self) -> list[tuple[int, int]]:
        """Return sorted list of all populated `(layer_idx, loop_step)` cache slots."""
        keys: list[tuple[int, int]] = [
            (layer_idx, 0) for layer_idx in _extract_populated_slots(self._prelude_coda_cache)
        ]
        for step, core_cache in sorted(self._core_caches.items()):
            for layer_idx in _extract_populated_slots(core_cache):
                keys.append((layer_idx, step))
        return sorted(keys, key=lambda pair: (pair[1], pair[0]))

    @property
    def num_populated_slots(self) -> int:
        """Total number of populated `(layer_idx, loop_step)` KV slots."""
        return len(self.slot_keys())

    def get_slot(self, layer_idx: int, loop_step: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(key_states, value_states)` for a specific `(layer_idx, loop_step)` slot."""
        cache = self._prelude_coda_cache if loop_step == 0 else self._core_caches.get(loop_step)
        if cache is None:
            raise KeyError(f"No KV-cache allocated for loop_step={loop_step}")
        slots = _extract_populated_slots(cache)
        if layer_idx not in slots:
            raise KeyError(f"Slot (layer_idx={layer_idx}, loop_step={loop_step}) is empty")
        return slots[layer_idx]

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        """Keep only `indices` along the batch dimension across every `(layer, loop_step)` slot."""
        _batch_select_dynamic_cache(self._prelude_coda_cache, indices)
        for core_cache in self._core_caches.values():
            _batch_select_dynamic_cache(core_cache, indices)

    def reset(self) -> None:
        """Clear all Prelude, Core, and Coda KV-cache slots."""
        self._prelude_coda_cache = DynamicCache()
        self._core_caches.clear()
