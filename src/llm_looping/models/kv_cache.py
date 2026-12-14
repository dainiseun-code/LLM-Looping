"""Per-loop `(layer, loop_step)` KV-cache for autoregressive LoopedOLMo2 generation."""

from __future__ import annotations

from typing import Any

import torch
from transformers.cache_utils import DynamicCache


def _mark_static_address_if_eager(tensor: torch.Tensor) -> None:
    """Tag fixed-shape KV buffers for TorchInductor CUDA-graph mutation safety."""
    if torch.compiler.is_compiling():
        return
    dynamo = getattr(torch, "_dynamo", None)
    mark_static = getattr(dynamo, "mark_static_address", None)
    if callable(mark_static):
        mark_static(tensor)


def _mark_dynamic_dim_if_eager(tensor: torch.Tensor, dim: int) -> None:
    """Hint TorchDynamo that `tensor.shape[dim]` varies symbolically (requires size >= 2)."""
    if torch.compiler.is_compiling() or tensor.shape[dim] < 2:
        return
    dynamo = getattr(torch, "_dynamo", None)
    mark_dynamic = getattr(dynamo, "mark_dynamic", None)
    if callable(mark_dynamic):
        mark_dynamic(tensor, dim)


def _extract_cache_position(
    cache_kwargs: dict[str, Any] | None,
    extra_kwargs: dict[str, Any],
) -> torch.Tensor | None:
    """Extract `cache_position` across transformers 4.x (`cache_kwargs`) and 5.x (`kwargs=`)."""
    if isinstance(cache_kwargs, dict):
        pos = cache_kwargs.get("cache_position")
        if isinstance(pos, torch.Tensor):
            return pos
    nested = extra_kwargs.get("kwargs")
    if isinstance(nested, dict):
        pos = nested.get("cache_position")
        if isinstance(pos, torch.Tensor):
            return pos
    pos = extra_kwargs.get("cache_position")
    if isinstance(pos, torch.Tensor):
        return pos
    return None


class StaticBufferCache:
    """Preallocated per-layer KV cache avoiding per-step `torch.cat` allocations.

    Supports two modes:
    - `fixed_shape=False` (eager fast path): writes in-place into preallocated
      `[B, num_kv_heads, max_cache_len, head_dim]` buffers, returns zero-copy
      `[:bsz, :, :cur_len, :]` views, and supports in-place `batch_select_indices`.
    - `fixed_shape=True` (CUDA-graph compiled decode path): updates in-place via
      `index_copy_(-2, cache_position, ...)` and always returns the full fixed-shape
      `[B, num_kv_heads, max_cache_len, head_dim]` buffers with static tensor addresses.
    """

    def __init__(self, max_cache_len: int, *, fixed_shape: bool = False) -> None:
        if max_cache_len < 1:
            raise ValueError(f"max_cache_len must be >= 1, got {max_cache_len}")
        self.max_cache_len = max_cache_len
        self.fixed_shape = fixed_shape
        self._keys: dict[int, torch.Tensor] = {}
        self._values: dict[int, torch.Tensor] = {}
        self._seq_lens: dict[int, int] = {}
        self._seq_len_tensors: dict[int, torch.Tensor] = {}
        self._active_batch_size: int | None = None

    @property
    def is_compileable(self) -> bool:
        return self.fixed_shape

    def _lazy_init_layer(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> None:
        bsz, num_heads, _, k_dim = key_states.shape
        v_dim = value_states.shape[-1]
        k_buf = torch.zeros(
            (bsz, num_heads, self.max_cache_len, k_dim),
            dtype=key_states.dtype,
            device=key_states.device,
        )
        v_buf = torch.zeros(
            (bsz, num_heads, self.max_cache_len, v_dim),
            dtype=value_states.dtype,
            device=value_states.device,
        )
        self._keys[layer_idx] = k_buf
        self._values[layer_idx] = v_buf
        self._active_batch_size = bsz
        if self.fixed_shape:
            len_buf = torch.zeros((), dtype=torch.long, device=key_states.device)
            _mark_static_address_if_eager(k_buf)
            _mark_static_address_if_eager(v_buf)
            _mark_static_address_if_eager(len_buf)
            self._seq_len_tensors[layer_idx] = len_buf
        else:
            self._seq_lens[layer_idx] = 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx not in self._keys:
            self._lazy_init_layer(layer_idx, key_states, value_states)

        k_buf = self._keys[layer_idx]
        v_buf = self._values[layer_idx]
        bsz = key_states.shape[0]
        new_len = key_states.shape[-2]

        if self.fixed_shape:
            len_buf = self._seq_len_tensors[layer_idx]
            cache_position = _extract_cache_position(cache_kwargs, extra_kwargs)
            if not torch.compiler.is_compiling():
                if bsz != k_buf.shape[0]:
                    raise ValueError(
                        f"fixed_shape StaticBufferCache expects batch size {k_buf.shape[0]}, "
                        f"got {bsz} for layer {layer_idx}"
                    )
                if cache_position is None:
                    cur_len = int(len_buf.item())
                    if cur_len + new_len > self.max_cache_len:
                        raise ValueError(
                            f"KV cache overflow for layer {layer_idx}: "
                            f"{cur_len + new_len} > max_cache_len={self.max_cache_len}"
                        )
                elif cache_position.numel() > 0:
                    max_pos = int(cache_position.max().item())
                    min_pos = int(cache_position.min().item())
                    if min_pos < 0 or max_pos >= self.max_cache_len:
                        raise ValueError(
                            f"cache_position [{min_pos}, {max_pos}] out of bounds for "
                            f"max_cache_len={self.max_cache_len}"
                        )
            if cache_position is None:
                cache_position = (
                    torch.arange(new_len, device=key_states.device, dtype=torch.long) + len_buf
                )
            elif cache_position.ndim == 0:
                cache_position = cache_position.unsqueeze(0)
            try:
                k_buf.index_copy_(-2, cache_position, key_states)
                v_buf.index_copy_(-2, cache_position, value_states)
            except NotImplementedError:
                k_buf[:, :, cache_position, :] = key_states
                v_buf[:, :, cache_position, :] = value_states
            len_buf.add_(new_len)
            return k_buf, v_buf

        if bsz > k_buf.shape[0]:
            raise ValueError(
                f"Batch size {bsz} exceeds allocated KV buffer batch size {k_buf.shape[0]} "
                f"for layer {layer_idx}"
            )
        cur_len = self._seq_lens[layer_idx]
        new_end = cur_len + new_len
        if new_end > self.max_cache_len:
            raise ValueError(
                f"KV cache overflow for layer {layer_idx}: "
                f"{new_end} > max_cache_len={self.max_cache_len}"
            )
        k_buf[:bsz, :, cur_len:new_end, :] = key_states
        v_buf[:bsz, :, cur_len:new_end, :] = value_states
        self._seq_lens[layer_idx] = new_end
        self._active_batch_size = bsz
        return k_buf[:bsz, :, :new_end, :], v_buf[:bsz, :, :new_end, :]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self.fixed_shape:
            len_buf = self._seq_len_tensors.get(layer_idx)
            return int(len_buf.item()) if len_buf is not None else 0
        return self._seq_lens.get(layer_idx, 0)

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(
        self, query_length: int | torch.Tensor, layer_idx: int = 0
    ) -> tuple[int, int]:
        if self.fixed_shape:
            return self.max_cache_len, 0
        q_len = (
            int(query_length.shape[0])
            if isinstance(query_length, torch.Tensor)
            else int(query_length)
        )
        return self.get_seq_length(layer_idx) + q_len, 0

    def get_max_cache_shape(self, layer_idx: int = 0) -> int | None:
        del layer_idx
        return self.max_cache_len if self.fixed_shape else None

    def get_max_length(self, layer_idx: int = 0) -> int | None:
        del layer_idx
        return self.max_cache_len if self.fixed_shape else None

    def populated_slots(self, *, raw: bool = False) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        populated: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for idx, k_buf in self._keys.items():
            cur_len = self.get_seq_length(idx)
            if cur_len <= 0:
                continue
            v_buf = self._values[idx]
            if raw:
                populated[idx] = (k_buf, v_buf)
            else:
                bsz = (
                    k_buf.shape[0]
                    if self.fixed_shape or self._active_batch_size is None
                    else self._active_batch_size
                )
                populated[idx] = (k_buf[:bsz, :, :cur_len, :], v_buf[:bsz, :, :cur_len, :])
        return populated

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        new_bsz = int(indices.shape[0])
        for idx in list(self._keys):
            k_buf = self._keys[idx]
            v_buf = self._values[idx]
            cur_len = self.get_seq_length(idx)
            if self.fixed_shape or new_bsz > k_buf.shape[0]:
                new_k = k_buf.index_select(0, indices)
                new_v = v_buf.index_select(0, indices)
                if self.fixed_shape:
                    _mark_static_address_if_eager(new_k)
                    _mark_static_address_if_eager(new_v)
                self._keys[idx] = new_k
                self._values[idx] = new_v
            elif cur_len > 0:
                selected_k = k_buf[:, :, :cur_len, :].index_select(0, indices)
                selected_v = v_buf[:, :, :cur_len, :].index_select(0, indices)
                k_buf[:new_bsz, :, :cur_len, :].copy_(selected_k)
                v_buf[:new_bsz, :, :cur_len, :].copy_(selected_v)
        self._active_batch_size = new_bsz

    def mark_dynamic(self) -> None:
        """Mark backing KV buffer batch and capacity dims dynamic for symbolic `torch.compile`."""
        if self.fixed_shape:
            return
        for k_buf in self._keys.values():
            _mark_dynamic_dim_if_eager(k_buf, 0)
            _mark_dynamic_dim_if_eager(k_buf, 2)
        for v_buf in self._values.values():
            _mark_dynamic_dim_if_eager(v_buf, 0)
            _mark_dynamic_dim_if_eager(v_buf, 2)

    def reset_positions(self) -> None:
        """Reset logical lengths to 0 while keeping preallocated buffer addresses intact."""
        for idx in self._seq_lens:
            self._seq_lens[idx] = 0
        for len_buf in self._seq_len_tensors.values():
            len_buf.zero_()

    def reset(self) -> None:
        self._keys.clear()
        self._values.clear()
        self._seq_lens.clear()
        self._seq_len_tensors.clear()
        self._active_batch_size = None


LayerKVCache = DynamicCache | StaticBufferCache


def _extract_populated_slots(
    cache: LayerKVCache,
    *,
    raw: bool = False,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Extract populated `layer_idx -> (keys, values)` across Dynamic and Static caches."""
    if isinstance(cache, StaticBufferCache):
        return cache.populated_slots(raw=raw)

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


def _batch_select_layer_cache(cache: LayerKVCache, indices: torch.Tensor) -> None:
    """Select batch indices on a DynamicCache or StaticBufferCache."""
    if isinstance(cache, StaticBufferCache):
        cache.batch_select_indices(indices)
        return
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

    With default arguments (`max_cache_len=None, fixed_shape=False`), uses Hugging Face
    `DynamicCache` per slot. When `max_cache_len` is provided, lazily preallocates static
    `[B, num_kv_heads, max_cache_len, head_dim]` buffers per `(layer_idx, loop_step)` and
    updates them in-place (returning `:cur_len` zero-copy views when `fixed_shape=False`,
    or full fixed-shape buffers for CUDA-graph compiled decode when `fixed_shape=True`).
    """

    def __init__(
        self,
        *,
        max_cache_len: int | None = None,
        fixed_shape: bool = False,
    ) -> None:
        if max_cache_len is not None and max_cache_len < 1:
            raise ValueError(f"max_cache_len must be >= 1, got {max_cache_len}")
        if fixed_shape and max_cache_len is None:
            raise ValueError("fixed_shape=True requires max_cache_len to be specified.")
        self.max_cache_len = max_cache_len
        self.fixed_shape = fixed_shape
        self._prelude_coda_cache: LayerKVCache = self._make_subcache()
        self._core_caches: dict[int, LayerKVCache] = {}

    def _make_subcache(self) -> LayerKVCache:
        if self.max_cache_len is None:
            return DynamicCache()
        return StaticBufferCache(self.max_cache_len, fixed_shape=self.fixed_shape)

    @property
    def is_static(self) -> bool:
        """Whether this cache uses preallocated static KV buffers."""
        return self.max_cache_len is not None

    @property
    def prelude_coda_cache(self) -> LayerKVCache:
        """Underlying sub-cache storing Prelude and Coda layers (`loop_step = 0`)."""
        return self._prelude_coda_cache

    def cache_for_prelude_coda(self) -> LayerKVCache:
        """Return the cache used by Prelude and Coda layers (`loop_step = 0`)."""
        return self._prelude_coda_cache

    def cache_for_core_step(self, loop_step: int) -> LayerKVCache:
        """Return the dedicated sub-cache for Core pass `loop_step` (1-indexed)."""
        if loop_step < 1:
            raise ValueError(f"Core loop_step must be >= 1, got {loop_step}")
        if loop_step not in self._core_caches:
            self._core_caches[loop_step] = self._make_subcache()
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

    def get_slot(
        self,
        layer_idx: int,
        loop_step: int,
        *,
        raw: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(key_states, value_states)` for a specific `(layer_idx, loop_step)` slot.

        Returns only valid `:cur_len` tokens by default; pass `raw=True` to inspect full
        preallocated static backing buffers.
        """
        cache = self._prelude_coda_cache if loop_step == 0 else self._core_caches.get(loop_step)
        if cache is None:
            raise KeyError(f"No KV-cache allocated for loop_step={loop_step}")
        slots = _extract_populated_slots(cache, raw=raw)
        if layer_idx not in slots:
            raise KeyError(f"Slot (layer_idx={layer_idx}, loop_step={loop_step}) is empty")
        return slots[layer_idx]

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        """Keep only `indices` along the batch dimension across every `(layer, loop_step)` slot."""
        _batch_select_layer_cache(self._prelude_coda_cache, indices)
        for core_cache in self._core_caches.values():
            _batch_select_layer_cache(core_cache, indices)

    def mark_dynamic(self) -> None:
        """Mark all static sub-cache backing buffers dynamic along batch and capacity dims."""
        if isinstance(self._prelude_coda_cache, StaticBufferCache):
            self._prelude_coda_cache.mark_dynamic()
        for core_cache in self._core_caches.values():
            if isinstance(core_cache, StaticBufferCache):
                core_cache.mark_dynamic()

    def reset_positions(self) -> None:
        """Reset logical lengths to 0 across static sub-caches while preserving buffer addresses."""
        if isinstance(self._prelude_coda_cache, StaticBufferCache):
            self._prelude_coda_cache.reset_positions()
        else:
            self._prelude_coda_cache = self._make_subcache()
        for step, core_cache in list(self._core_caches.items()):
            if isinstance(core_cache, StaticBufferCache):
                core_cache.reset_positions()
            else:
                self._core_caches[step] = self._make_subcache()

    def reset(self) -> None:
        """Clear all Prelude, Core, and Coda KV-cache slots and release backing tensors."""
        if isinstance(self._prelude_coda_cache, StaticBufferCache):
            self._prelude_coda_cache.reset()
        self._prelude_coda_cache = self._make_subcache()
        for core_cache in self._core_caches.values():
            if isinstance(core_cache, StaticBufferCache):
                core_cache.reset()
        self._core_caches.clear()
