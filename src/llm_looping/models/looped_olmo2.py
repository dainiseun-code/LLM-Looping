"""LoopedOLMo2 (`4 Prelude -> 8 Core x k -> 4 Coda`) retrofit with Option 1 stabilizers.

Architecture specification (`docs/decisions.md` §5, `docs/implementation-plan.md` §3A):
- Partition `num_hidden_layers` into `Prelude` (1x), `Core` (x k), and `Coda` (1x).
- Prelude: `e = Prelude(x_embed)`.
- Pass 1 (`i = 1`, no pass-1 step embedding): `h^(1) = Core(e)`.
- Passes `i = 2..k`:
    `x_in^(i) = h^(i-1) + beta * e + step_emb`
    `alpha = tanh(a)`
    `h^(i) = h^(i-1) + alpha * (Core(x_in^(i)) - x_in^(i))`
  where `a`, `beta`, `step_emb` in R^d are zero-initialized (no `[0, 1]` clamp on `alpha`).
- Coda: `logits = lm_head(norm(Coda(h^(k))))`.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import Olmo2ForCausalLM
from transformers.masking_utils import create_causal_mask

from llm_looping.models.kv_cache import LayerKVCache, PerLoopKVCache, StaticBufferCache

LOOP_CONFIG_FILENAME = "loop_config.json"
LOOP_STABILIZERS_FILENAME = "loop_stabilizers.pt"
_CREATE_CAUSAL_MASK_HAS_CACHE_ARG: bool = (
    "cache" in inspect.signature(create_causal_mask).parameters
)


@dataclass(frozen=True)
class LoopPartition:
    """Validated `(prelude, core, coda)` layer partition for a pure-attention OLMo-2 model."""

    prelude_layers: int = 4
    core_layers: int = 8
    coda_layers: int = 4

    def validate(self, num_hidden_layers: int) -> None:
        if self.prelude_layers < 1 or self.core_layers < 1 or self.coda_layers < 1:
            raise ValueError(
                f"All partition blocks (prelude, core, coda) must have >= 1 layer; got {self}."
            )
        total = self.prelude_layers + self.core_layers + self.coda_layers
        if total != num_hidden_layers:
            raise ValueError(
                f"LoopPartition sum ({total}) != model num_hidden_layers ({num_hidden_layers}): "
                f"{self}"
            )

    @property
    def core_start(self) -> int:
        return self.prelude_layers

    @property
    def core_end(self) -> int:
        return self.prelude_layers + self.core_layers


@dataclass
class LoopedOLMo2Output:
    """Structured forward output from `LoopedOLMo2`."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None
    kv_cache: PerLoopKVCache | None = None
    prelude_hidden: torch.Tensor | None = None
    loop_hiddens: tuple[torch.Tensor, ...] | None = None


def _detect_decoder_cache_kwarg(decoder_layer: nn.Module) -> str:
    params = inspect.signature(decoder_layer.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def _detect_accepts_cache_position(decoder_layer: nn.Module) -> bool:
    params = inspect.signature(decoder_layer.forward).parameters
    return "cache_position" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _format_4d_decode_mask(
    mask_bool: torch.Tensor,
    *,
    attn_impl: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    if attn_impl == "sdpa":
        return mask_bool
    min_dtype = torch.finfo(dtype).min
    return torch.where(mask_bool, torch.zeros((), device=mask_bool.device, dtype=dtype), min_dtype)


def _build_causal_mask(
    *,
    config: Any,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache: LayerKVCache | None,
    position_ids: torch.Tensor,
    cache_position: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if attention_mask is not None and attention_mask.ndim == 4:
        return attention_mask

    # Fast single-token decode mask path (avoids per-step create_causal_mask Python overhead
    # and stays CUDA-graph / torch.compile safe with zero host syncs in fixed_shape mode).
    attn_impl = getattr(config, "_attn_implementation", None)
    if (
        inputs_embeds.shape[1] == 1
        and cache is not None
        and getattr(config, "is_causal", True)
        and attn_impl in ("sdpa", "eager")
    ):
        bsz = inputs_embeds.shape[0]
        device = inputs_embeds.device
        dtype = inputs_embeds.dtype
        if isinstance(cache, StaticBufferCache) and cache.fixed_shape:
            kv_len = cache.max_cache_len
            cur_pos = (
                cache_position
                if cache_position is not None
                else torch.tensor([cache.get_seq_length()], device=device, dtype=torch.long)
            )
            causal_1d = torch.arange(kv_len, device=device) <= cur_pos
            if attention_mask is None:
                mask_bool = causal_1d.view(1, 1, 1, kv_len).expand(bsz, 1, 1, kv_len)
                return _format_4d_decode_mask(mask_bool, attn_impl=attn_impl, dtype=dtype)
            if attention_mask.ndim == 2:
                pad_bool = attention_mask.to(device=device, dtype=torch.bool)
                if pad_bool.shape[-1] < kv_len:
                    pad_bool = F.pad(pad_bool, (0, kv_len - pad_bool.shape[-1]), value=False)
                elif pad_bool.shape[-1] > kv_len:
                    pad_bool = pad_bool[:, :kv_len]
                mask_bool = (pad_bool & causal_1d.unsqueeze(0)).view(bsz, 1, 1, kv_len)
                return _format_4d_decode_mask(mask_bool, attn_impl=attn_impl, dtype=dtype)
        else:
            past_seen = int(cache.get_seq_length())
            if past_seen > 0:
                kv_len = past_seen + 1
                if attention_mask is None:
                    if attn_impl == "sdpa":
                        return None
                    return torch.zeros((bsz, 1, 1, kv_len), device=device, dtype=dtype)
                if attention_mask.ndim == 2 and attention_mask.shape[-1] == kv_len:
                    mask_bool = attention_mask.to(device=device, dtype=torch.bool).view(
                        bsz, 1, 1, kv_len
                    )
                    return _format_4d_decode_mask(mask_bool, attn_impl=attn_impl, dtype=dtype)

    if _CREATE_CAUSAL_MASK_HAS_CACHE_ARG:
        mask: Any = create_causal_mask(
            config=config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
        )
        return mask
    resolved_cache_pos = (
        cache_position
        if cache_position is not None
        else (position_ids[0] if position_ids.ndim == 2 else position_ids)
    )
    mask = create_causal_mask(
        config=config,
        input_embeds=inputs_embeds,
        attention_mask=attention_mask,
        cache_position=resolved_cache_pos,
        past_key_values=cache,
        position_ids=position_ids,
    )
    return mask


class LoopedOLMo2(nn.Module):
    """Recurrent-depth wrapper around a pretrained `Olmo2ForCausalLM`."""

    def __init__(
        self,
        base_model: Olmo2ForCausalLM,
        *,
        partition: LoopPartition | None = None,
        loop_gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.partition = partition if partition is not None else LoopPartition()
        self.partition.validate(int(self.config.num_hidden_layers))
        self.loop_gradient_checkpointing = loop_gradient_checkpointing

        hidden_size = int(self.config.hidden_size)
        # Option 1 stabilizers (all zero-initialized -> exact pretrained identity at step 0)
        self.loop_gate_a = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.prelude_anchor_beta = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.refinement_step_emb = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))

        self._cache_kwarg = _detect_decoder_cache_kwarg(self.base_model.model.layers[0])
        self._accepts_cache_position = _detect_accepts_cache_position(
            self.base_model.model.layers[0]
        )

    @property
    def prelude(self) -> nn.ModuleList:
        return self.base_model.model.layers[: self.partition.core_start]

    @property
    def core(self) -> nn.ModuleList:
        return self.base_model.model.layers[self.partition.core_start : self.partition.core_end]

    @property
    def coda(self) -> nn.ModuleList:
        return self.base_model.model.layers[self.partition.core_end :]

    @property
    def alpha(self) -> torch.Tensor:
        """Bounded signed residual-delta gate `tanh(a)` in `(-1, 1)` (never clamped to `[0, 1]`)."""
        return torch.tanh(self.loop_gate_a)

    def stabilizer_parameters(self) -> dict[str, nn.Parameter]:
        """Return the 3 Option 1 stabilizer parameters keyed by canonical name."""
        return {
            "loop_gate_a": self.loop_gate_a,
            "prelude_anchor_beta": self.prelude_anchor_beta,
            "refinement_step_emb": self.refinement_step_emb,
        }

    def stabilizer_stats(self, hidden_norm: float | None = None) -> dict[str, float]:
        """Return scalar summary telemetry for training logs and pilot gates."""
        with torch.no_grad():
            alpha = self.alpha.detach().float()
            alpha_abs = alpha.abs()
            mean_alpha = float(alpha.mean().item())
            mean_abs_alpha = float(alpha_abs.mean().item())
            beta_abs = self.prelude_anchor_beta.detach().float().abs()
            step_norm = float(self.refinement_step_emb.detach().float().norm().item())
            stats = {
                "mean_alpha": mean_alpha,
                "mean_abs_alpha": mean_abs_alpha,
                "max_abs_alpha": float(alpha_abs.max().item()),
                "frac_pos_alpha": float((alpha > 0.0).float().mean().item()),
                "alpha_mean_abs_ratio": (
                    abs(mean_alpha) / mean_abs_alpha if mean_abs_alpha > 1e-12 else 0.0
                ),
                "mean_abs_beta": float(beta_abs.mean().item()),
                "max_abs_beta": float(beta_abs.max().item()),
                "step_emb_norm": step_norm,
            }
            if hidden_norm is not None and hidden_norm > 0.0:
                stats["step_emb_norm_ratio"] = step_norm / hidden_norm
            return stats

    def measure_loop_delta_ratios(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        num_loops: int = 3,
    ) -> dict[int, tuple[float, float]]:
        """Measure per-pass `(delta_ratio, effective_kick)` on passes `i=2..num_loops`."""
        if num_loops < 2:
            return {}
        with torch.no_grad():
            inputs_embeds = self.base_model.model.embed_tokens(input_ids)
            if position_ids is None:
                position_ids = torch.arange(
                    inputs_embeds.shape[1], device=inputs_embeds.device, dtype=torch.long
                ).unsqueeze(0)
            causal_mask = _build_causal_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=None,
                position_ids=position_ids,
            )
            position_embeddings: tuple[torch.Tensor, torch.Tensor] = (
                self.base_model.model.rotary_emb(inputs_embeds, position_ids=position_ids)
            )
            prelude_e = self._run_layer_block(
                self.prelude,
                inputs_embeds,
                causal_mask=causal_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=None,
                use_cache=False,
            )
            h = self._run_core_pass(
                prelude_e,
                causal_mask=causal_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=None,
                use_cache=False,
            )
            beta = self.prelude_anchor_beta.to(dtype=h.dtype)
            step_emb = self.refinement_step_emb.to(dtype=h.dtype)
            alpha = self.alpha.to(dtype=h.dtype)
            mask_bool = attention_mask.bool() if attention_mask is not None else None

            out: dict[int, tuple[float, float]] = {}
            for step_idx in range(2, num_loops + 1):
                x_in = h + beta * prelude_e + step_emb
                core_out = self._run_core_pass(
                    x_in,
                    causal_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    cache=None,
                    use_cache=False,
                )
                delta = core_out - x_in
                gated_delta = alpha * delta
                x_f = x_in.detach().float()
                d_f = delta.detach().float()
                gd_f = gated_delta.detach().float()
                if mask_bool is not None and bool(mask_bool.any()):
                    x_f = x_f[mask_bool]
                    d_f = d_f[mask_bool]
                    gd_f = gd_f[mask_bool]
                else:
                    x_f = x_f.reshape(-1, x_f.shape[-1])
                    d_f = d_f.reshape(-1, d_f.shape[-1])
                    gd_f = gd_f.reshape(-1, gd_f.shape[-1])
                x_norm = x_f.norm(dim=-1).clamp(min=1e-12)
                delta_ratio = float((d_f.norm(dim=-1) / x_norm).mean().item())
                eff_kick = float((gd_f.norm(dim=-1) / x_norm).mean().item())
                out[step_idx] = (delta_ratio, eff_kick)
                h = h + gated_delta
            return out

    def _should_checkpoint(self, *, use_cache: bool) -> bool:
        return (
            self.loop_gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and not use_cache
        )

    def _run_layer_block(
        self,
        layers: nn.ModuleList,
        hidden_states: torch.Tensor,
        *,
        causal_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        cache: LayerKVCache | None,
        use_cache: bool,
        cache_position: torch.Tensor | None = None,
    ) -> torch.Tensor:
        checkpoint_layers = self._should_checkpoint(use_cache=use_cache)
        cos, sin = position_embeddings
        h = hidden_states
        for layer in layers:
            if checkpoint_layers:

                def _layer_fn(
                    h_in: torch.Tensor,
                    cos_in: torch.Tensor,
                    sin_in: torch.Tensor,
                    pos_in: torch.Tensor,
                    *,
                    _layer: nn.Module = layer,
                ) -> torch.Tensor:
                    kw: dict[str, Any] = {
                        "attention_mask": causal_mask,
                        "position_embeddings": (cos_in, sin_in),
                        "position_ids": pos_in,
                        "use_cache": False,
                        self._cache_kwarg: None,
                    }
                    layer_out = _layer(h_in, **kw)
                    return layer_out[0] if isinstance(layer_out, tuple) else layer_out

                ckpt_out: Any = grad_checkpoint(
                    _layer_fn,
                    h,
                    cos,
                    sin,
                    position_ids,
                    use_reentrant=False,
                )
                assert isinstance(ckpt_out, torch.Tensor)
                h = ckpt_out
            else:
                layer_kwargs: dict[str, Any] = {
                    "attention_mask": causal_mask,
                    "position_embeddings": position_embeddings,
                    "position_ids": position_ids,
                    "use_cache": use_cache,
                    self._cache_kwarg: cache,
                }
                if cache_position is not None and self._accepts_cache_position:
                    layer_kwargs["cache_position"] = cache_position
                out = layer(h, **layer_kwargs)
                h = out[0] if isinstance(out, tuple) else out
        return h

    def _run_core_pass(
        self,
        hidden_states: torch.Tensor,
        *,
        causal_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        cache: LayerKVCache | None,
        use_cache: bool,
        cache_position: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._run_layer_block(
            self.core,
            hidden_states,
            causal_mask=causal_mask,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            cache_position=cache_position,
        )

    def coda_norm_from_core_state(
        self,
        core_hidden: torch.Tensor,
        *,
        causal_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        cache: LayerKVCache | None = None,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run Coda + final RMSNorm on a core output state `h^(i)` (before `lm_head`)."""
        coda_out = self._run_layer_block(
            self.coda,
            core_hidden,
            causal_mask=causal_mask,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            cache_position=cache_position,
        )
        normed: torch.Tensor = self.base_model.model.norm(coda_out)
        return normed

    def decode_from_core_state(
        self,
        core_hidden: torch.Tensor,
        *,
        token_indices: torch.Tensor | None = None,
        causal_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        cache: LayerKVCache | None = None,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run Coda + final RMSNorm + LM head on a core output state `h^(i)`."""
        normed = self.coda_norm_from_core_state(
            core_hidden,
            causal_mask=causal_mask,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            cache_position=cache_position,
        )
        if token_indices is not None:
            if token_indices.shape != (normed.size(0),):
                raise ValueError("Expected one token index per row")
            normed = normed[torch.arange(normed.size(0), device=normed.device), token_indices]
        logits: torch.Tensor = self.base_model.lm_head(normed)
        return logits

    def compute_early_exit_logits(
        self,
        loop_hiddens: tuple[torch.Tensor, ...],
        *,
        token_indices: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Project each intermediate `h^(i)` through `Coda -> norm -> lm_head` (no cache)."""
        if not loop_hiddens:
            return ()
        ref_h = loop_hiddens[0]
        if position_ids is None:
            position_ids = torch.arange(
                ref_h.shape[1], device=ref_h.device, dtype=torch.long
            ).unsqueeze(0)
        causal_mask = _build_causal_mask(
            config=self.config,
            inputs_embeds=ref_h,
            attention_mask=attention_mask,
            cache=None,
            position_ids=position_ids,
        )
        position_embeddings: tuple[torch.Tensor, torch.Tensor] = self.base_model.model.rotary_emb(
            ref_h, position_ids=position_ids
        )
        return tuple(
            self.decode_from_core_state(
                h_i,
                token_indices=token_indices,
                causal_mask=causal_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=None,
                use_cache=False,
            )
            for h_i in loop_hiddens
        )

    def forward_hidden(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache_position: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        num_loops: int = 1,
        kv_cache: PerLoopKVCache | None = None,
        use_cache: bool = False,
        return_loop_hiddens: bool = False,
    ) -> tuple[
        torch.Tensor,
        PerLoopKVCache | None,
        torch.Tensor | None,
        tuple[torch.Tensor, ...] | None,
    ]:
        """Run `Prelude -> Core (x num_loops) -> Coda -> final norm`, skipping full `lm_head`."""
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of `input_ids` or `inputs_embeds`.")
        if use_cache and self.loop_gradient_checkpointing and self.training:
            raise ValueError("Cannot combine `use_cache=True` with training gradient checkpointing")

        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.base_model.model.embed_tokens(input_ids)
        assert isinstance(inputs_embeds, torch.Tensor)

        if use_cache and kv_cache is None:
            kv_cache = PerLoopKVCache()

        active_cache = kv_cache if use_cache else None
        prelude_coda_cache = active_cache.cache_for_prelude_coda() if active_cache else None

        if active_cache is not None and active_cache.fixed_shape and cache_position is None:
            past_seen = active_cache.get_seq_length()
            seq_len = inputs_embeds.shape[1]
            cache_position = (
                torch.arange(seq_len, device=inputs_embeds.device, dtype=torch.long) + past_seen
            )

        if position_ids is None:
            if cache_position is not None:
                position_ids = (
                    cache_position.unsqueeze(0) if cache_position.ndim == 1 else cache_position
                )
            else:
                past_seen = active_cache.get_seq_length() if active_cache is not None else 0
                seq_len = inputs_embeds.shape[1]
                position_ids = (
                    torch.arange(seq_len, device=inputs_embeds.device, dtype=torch.long) + past_seen
                ).unsqueeze(0)

        causal_mask = _build_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=prelude_coda_cache,
            position_ids=position_ids,
            cache_position=cache_position,
        )
        position_embeddings: tuple[torch.Tensor, torch.Tensor] = self.base_model.model.rotary_emb(
            inputs_embeds, position_ids=position_ids
        )

        # 1. Prelude (1x)
        prelude_e = self._run_layer_block(
            self.prelude,
            inputs_embeds,
            causal_mask=causal_mask,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            cache=prelude_coda_cache,
            use_cache=use_cache,
            cache_position=cache_position,
        )

        # 2. Core Pass 1 (i = 1, unmodified pretrained identity: h^(1) = Core(e))
        step1_cache = active_cache.cache_for_core_step(1) if active_cache is not None else None
        h = self._run_core_pass(
            prelude_e,
            causal_mask=causal_mask,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            cache=step1_cache,
            use_cache=use_cache,
            cache_position=cache_position,
        )
        collected_hiddens: list[torch.Tensor] | None = [h] if return_loop_hiddens else None

        # 3. Core Passes i = 2..k (bounded residual-delta gate + prelude anchor + shared step_emb)
        if num_loops > 1:
            beta = self.prelude_anchor_beta.to(dtype=h.dtype)
            step_emb = self.refinement_step_emb.to(dtype=h.dtype)
            alpha = self.alpha.to(dtype=h.dtype)

            for step_idx in range(2, num_loops + 1):
                x_in = h + beta * prelude_e + step_emb
                step_cache = (
                    active_cache.cache_for_core_step(step_idx) if active_cache is not None else None
                )
                core_out = self._run_core_pass(
                    x_in,
                    causal_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    cache=step_cache,
                    use_cache=use_cache,
                    cache_position=cache_position,
                )
                h = h + alpha * (core_out - x_in)
                if collected_hiddens is not None:
                    collected_hiddens.append(h)

        # 4. Coda (1x) + final norm
        normed = self.coda_norm_from_core_state(
            h,
            causal_mask=causal_mask,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            cache=prelude_coda_cache,
            use_cache=use_cache,
            cache_position=cache_position,
        )
        return (
            normed,
            active_cache,
            prelude_e if return_loop_hiddens else None,
            tuple(collected_hiddens) if collected_hiddens is not None else None,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache_position: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        num_loops: int = 1,
        kv_cache: PerLoopKVCache | None = None,
        use_cache: bool = False,
        return_loop_hiddens: bool = False,
        logits_to_keep: int = 0,
    ) -> LoopedOLMo2Output:
        """Run `Prelude -> Core (x num_loops) -> Coda -> lm_head` with optional per-loop cache."""
        if logits_to_keep < 0 or (labels is not None and logits_to_keep):
            raise ValueError("logits_to_keep must be nonnegative and zero with labels")
        normed, active_cache, prelude_e, loop_hiddens = self.forward_hidden(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_position=cache_position,
            inputs_embeds=inputs_embeds,
            num_loops=num_loops,
            kv_cache=kv_cache,
            use_cache=use_cache,
            return_loop_hiddens=return_loop_hiddens,
        )
        logits: torch.Tensor = self.base_model.lm_head(normed[:, -logits_to_keep:, :])

        loss: torch.Tensor | None = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].float().contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return LoopedOLMo2Output(
            logits=logits,
            loss=loss,
            kv_cache=active_cache,
            prelude_hidden=prelude_e,
            loop_hiddens=loop_hiddens,
        )

    def save_pretrained(self, save_dir: Path | str) -> None:
        """Save HF backbone weights plus Option 1 stabilizers and loop partition metadata."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.base_model.save_pretrained(out_dir)
        loop_cfg = {
            "prelude_layers": self.partition.prelude_layers,
            "core_layers": self.partition.core_layers,
            "coda_layers": self.partition.coda_layers,
        }
        (out_dir / LOOP_CONFIG_FILENAME).write_text(
            json.dumps(loop_cfg, indent=2) + "\n", encoding="utf-8"
        )
        stabilizer_state = {
            name: param.detach().cpu() for name, param in self.stabilizer_parameters().items()
        }
        torch.save(stabilizer_state, out_dir / LOOP_STABILIZERS_FILENAME)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: Path | str,
        *,
        partition: LoopPartition | None = None,
        loop_gradient_checkpointing: bool = False,
        torch_dtype: torch.dtype | None = None,
        revision: str | None = None,
        require_loop_stabilizers: bool = False,
    ) -> LoopedOLMo2:
        """Load a `LoopedOLMo2` checkpoint (or retrofit a raw HF OLMo-2 checkpoint).

        With `require_loop_stabilizers=True` (trained M4/M5 checkpoints) a missing stabilizer
        file raises: otherwise a=0 would make every k behave exactly like k=1.
        """
        stab_path = Path(model_dir) / LOOP_STABILIZERS_FILENAME
        if require_loop_stabilizers and not stab_path.exists():
            raise FileNotFoundError(
                f"Looped checkpoint {model_dir} has no {LOOP_STABILIZERS_FILENAME}; loading it "
                "would silently zero the loop gate (every k identical to k=1)."
            )
        path = Path(model_dir)
        load_kwargs: dict[str, Any] = {}
        if revision is not None:
            load_kwargs["revision"] = revision
        if torch_dtype is not None:
            load_kwargs["dtype"] = torch_dtype
        base_model = Olmo2ForCausalLM.from_pretrained(str(model_dir), **load_kwargs)

        resolved_partition = partition
        cfg_file = path / LOOP_CONFIG_FILENAME
        if resolved_partition is None and cfg_file.exists():
            raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            resolved_partition = LoopPartition(
                prelude_layers=int(raw_cfg["prelude_layers"]),
                core_layers=int(raw_cfg["core_layers"]),
                coda_layers=int(raw_cfg["coda_layers"]),
            )

        wrapped = cls(
            base_model,
            partition=resolved_partition,
            loop_gradient_checkpointing=loop_gradient_checkpointing,
        )

        stab_file = path / LOOP_STABILIZERS_FILENAME
        if stab_file.exists():
            state = torch.load(stab_file, map_location="cpu", weights_only=True)
            with torch.no_grad():
                for name, param in wrapped.stabilizer_parameters().items():
                    if name not in state:
                        raise KeyError(f"Missing stabilizer {name!r} in {stab_file}")
                    param.copy_(state[name].to(device=param.device, dtype=param.dtype))
        return wrapped
