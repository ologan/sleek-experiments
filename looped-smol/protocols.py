# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Frozen Round 103/104 Shared Core-Block Contract (``CoreSpec``, ``CoreStepState``, ``CoreBlockProtocol``).

Self-contained, 100% PyTorch-free contract shared across:
  - ``sleek-experiments/looped-smol/`` (``LoopedSmolCore``, ``DenseSmolCore``)
  - ``sleek-experiments/hnet-smol/`` (Track 4 coarse Main Network slot)
  - Round 104 ``LoopedHNetSmol`` (dropping ``LoopedSmolCore`` straight into H-Net's coarse slot!)

Every core block implementing ``CoreBlockProtocol`` accepts a 3-D hidden tensor
``h: ag.Var`` of shape ``[B, S, D]`` and returns ``[B, S, D]``, with isolated parameter
namespace ``prefix="core_"`` and native ``sleek.autograd.AdamW`` weight-decay scales.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import sleek.autograd as ag

__all__ = [
    "CoreBlockProtocol",
    "CoreSpec",
    "CoreStepState",
]


@dataclass(frozen=True)
class CoreSpec:
    """Immutable architectural specification for a pluggable Smol/Looped core block."""

    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    num_unique_layers: int
    effective_depth: int
    no_rope_layer_interval: int = 4
    loop_depth: int = 1
    loop_core_layers: int = 4
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("hidden_size and intermediate_size must be positive")
        if self.num_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError("num_heads and num_kv_heads must be positive")
        if (self.num_heads % self.num_kv_heads) != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if self.head_dim <= 0 or (self.head_dim % 2) != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be positive and even")
        if self.num_heads * self.head_dim != self.hidden_size:
            raise ValueError(
                f"num_heads * head_dim ({self.num_heads * self.head_dim}) must equal hidden_size ({self.hidden_size})"
            )
        if self.num_unique_layers < 1 or self.effective_depth < 1:
            raise ValueError("num_unique_layers and effective_depth must be >= 1")
        if self.no_rope_layer_interval < 0:
            raise ValueError(f"no_rope_layer_interval must be >= 0, got {self.no_rope_layer_interval}")
        if self.loop_depth < 1 or self.loop_core_layers < 1:
            raise ValueError("loop_depth and loop_core_layers must be >= 1")
        if self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be positive, got {self.rms_norm_eps}")

    @property
    def gqa_ratio(self) -> int:
        """Query-to-KV head grouping ratio (e.g. ``4`` for SmolLM3 4:1 GQA)."""
        return self.num_heads // self.num_kv_heads

    def layer_uses_rope(self, layer_idx: int) -> bool:
        """Return ``True`` if unique core sub-layer ``layer_idx`` applies RoPE (``3:1 RoPE:NoPE``)."""
        if not (0 <= layer_idx < self.num_unique_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_unique_layers})")
        if self.no_rope_layer_interval == 0:
            return True
        return ((layer_idx + 1) % self.no_rope_layer_interval) != 0

    def rope_schedule(self) -> tuple[bool, ...]:
        """Per-unique-layer RoPE boolean mask (``True`` = RoPE, ``False`` = NoPE)."""
        return tuple(self.layer_uses_rope(i) for i in range(self.num_unique_layers))


@dataclass(frozen=True)
class CoreStepState:
    """Recurrent step state returned by diagnostic forward/decode trajectories.

    Carries the current hidden state ``[B, S, D]`` (training trace ``ag.Var``) or ``[B, D]``
    (decode tensor/array), optional Huginn prelude anchor, Ouro per-step exit probability mass,
    and cumulative halting probability.
    """

    hidden: Any
    prelude_anchor: Any | None = None
    step_idx: int = 0
    loop_depth: int = 1
    exit_probs: tuple[Any, ...] = ()
    cum_halt_prob: Any | None = None
    step_outputs: tuple[Any, ...] = ()


@runtime_checkable
class CoreBlockProtocol(Protocol):
    """Frozen Round 103/104 protocol for interchangeable Dense and Looped Smol core blocks."""

    @property
    def spec(self) -> CoreSpec: ...

    def param_specs(
        self,
        *,
        dtype: str = "float32",
        prefix: str = "core_",
    ) -> dict[str, tuple[tuple[int, ...], str]]: ...

    def param_wd_scales(self, *, prefix: str = "core_") -> dict[str, float]: ...

    def init_params(self, *, seed: int = 0, prefix: str = "core_") -> dict[str, np.ndarray]: ...

    def forward_train(
        self,
        h: ag.Var,  # [B, S, D] -> returns [B, S, D]
        params: dict[str, ag.Var],
        *,
        rope_cos: ag.Var | None = None,
        rope_sin: ag.Var | None = None,
        block_mask: Any | None = None,
        prefix: str = "core_",
    ) -> ag.Var: ...
