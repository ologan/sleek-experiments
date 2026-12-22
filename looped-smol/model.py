# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Looped SmolLM3 on ``sleek.autograd`` + ``CoreBlockProtocol`` Cores + ``float64`` Oracle.

Implements:
  - ``LoopedSmolCore`` & ``DenseSmolCore`` strictly conforming to ``protocols.CoreBlockProtocol``
    (``forward_train([B, S, D]) -> [B, S, D]`` with isolated ``prefix="core_"`` namespace so
    ``hnet-smol`` and Round 104 ``LoopedHNetSmol`` can swap dense <-> looped cores in 3 lines!).
  - Full ``LoopedSmolModel`` (``Prelude 4L [R,R,R,N] -> Core 4L [R,R,R,N] x r -> Coda 4L [R,R,R,N]``):
      * Optional Huginn Prelude input injection: ``RMSNorm(alpha * h + beta * h_pre, w_adapt)``
      * Optional Ouro learned per-step exit gate (survival-weighted differentiable step aggregation
        using exact ``sigmoid(z)`` & ``sigmoid(-z) == 1 - sigmoid(z)`` identities)
      * Truncated BPTT via native ``ag.stop_gradient`` (last-``k`` of ``r`` loops)
      * Optional per-loop gradient checkpointing via ``ag.region(..., recompute=True)``
      * GPU-side ``sleek.dsl.block_mask.build_document_block_mask_gpu`` + CPU ``document_block_mask``
      * Native Track 1 ``ag.AdamW(..., param_lr_scales=..., param_wd_scales=...)`` (0 WD on
        embeddings, norms, and biases — ZERO custom AdamW wrapper!)
  - Exact ``float64`` NumPy reference oracle ``looped_smol_forward_ref_f64`` for offline CPU verification.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import sleek.autograd as ag
import sleek.dsl.block_mask as sbm
from config import LoopedSmolConfig
from protocols import CoreBlockProtocol, CoreSpec, CoreStepState

__all__ = [
    "DenseSmolCore",
    "LoopedSmolCore",
    "LoopedSmolModel",
    "build_doc_block_mask",
    "build_looped_smol_step",
    "init_looped_smol_params",
    "looped_smol_batch_specs",
    "looped_smol_forward_ref_f64",
    "looped_smol_param_lr_scales",
    "looped_smol_param_specs",
    "looped_smol_param_wd_scales",
    "make_looped_smol_loss_fn",
    "params_to_cuda",
    "plan_looped_smol_vram",
]


# ---------------------------------------------------------------------------
# Deterministic Playbook Initialization & Block Helpers
# ---------------------------------------------------------------------------


def _truncated_normal(rng: np.random.Generator, shape: tuple[int, ...], std: float) -> np.ndarray:
    """Truncated normal ``N(0, std^2)`` clipped to ``[-2*std, 2*std]`` (Smol Playbook Table 1)."""
    arr = rng.normal(loc=0.0, scale=float(std), size=shape)
    bound = 2.0 * float(std)
    return np.clip(arr, -bound, bound).astype(np.float32)


def _layer_param_specs(
    *,
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    intermediate_size: int,
    qk_norm: bool,
    dtype: str,
    layer_prefix: str,
) -> dict[str, tuple[tuple[int, ...], str]]:
    d = int(hidden_size)
    hq_d = int(num_heads) * int(head_dim)
    hkv_d = int(num_kv_heads) * int(head_dim)
    inter = int(intermediate_size)
    specs: dict[str, tuple[tuple[int, ...], str]] = {
        f"{layer_prefix}norm1": ((d,), dtype),
        f"{layer_prefix}wq": ((hq_d, d), dtype),
        f"{layer_prefix}wk": ((hkv_d, d), dtype),
        f"{layer_prefix}wv": ((hkv_d, d), dtype),
        f"{layer_prefix}wo": ((d, hq_d), dtype),
    }
    if qk_norm:
        specs[f"{layer_prefix}q_norm"] = ((int(head_dim),), dtype)
        specs[f"{layer_prefix}k_norm"] = ((int(head_dim),), dtype)
    specs[f"{layer_prefix}norm2"] = ((d,), dtype)
    specs[f"{layer_prefix}wgate"] = ((inter, d), dtype)
    specs[f"{layer_prefix}wup"] = ((inter, d), dtype)
    specs[f"{layer_prefix}wdown"] = ((d, inter), dtype)
    return specs


def _layer_wd_scales(
    *,
    qk_norm: bool,
    layer_prefix: str,
) -> dict[str, float]:
    scales: dict[str, float] = {
        f"{layer_prefix}norm1": 0.0,
        f"{layer_prefix}wq": 1.0,
        f"{layer_prefix}wk": 1.0,
        f"{layer_prefix}wv": 1.0,
        f"{layer_prefix}wo": 1.0,
        f"{layer_prefix}norm2": 0.0,
        f"{layer_prefix}wgate": 1.0,
        f"{layer_prefix}wup": 1.0,
        f"{layer_prefix}wdown": 1.0,
    }
    if qk_norm:
        scales[f"{layer_prefix}q_norm"] = 0.0
        scales[f"{layer_prefix}k_norm"] = 0.0
    return scales


def _normalize_rope_2d(
    rope_cos: ag.Var | None,
    rope_sin: ag.Var | None,
    *,
    batch_size: int,
    seq_len: int,
    head_dim: int,
) -> tuple[ag.Var | None, ag.Var | None]:
    """Accept ``(B*S, Dh//2)``, ``(S, Dh//2)``, or ``(B, S, Dh//2)`` RoPE tables cleanly."""
    if rope_cos is None or rope_sin is None:
        return None, None
    half = head_dim // 2
    if rope_cos.ndim == 3:
        rope_cos = ag.reshape(rope_cos, (batch_size * seq_len, half))
    if rope_sin.ndim == 3:
        rope_sin = ag.reshape(rope_sin, (batch_size * seq_len, half))
    return rope_cos, rope_sin


def _smol_transformer_block_2d(
    x: ag.Var,  # [B*S, D]
    *,
    batch_size: int,
    seq_len: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_norm_eps: float,
    qk_norm: bool,
    use_rope: bool,
    params: dict[str, ag.Var],
    layer_prefix: str,
    rope_cos: ag.Var | None,
    rope_sin: ag.Var | None,
    block_mask: Any | None,
    doc_id: ag.Var | None = None,
    dynamic_attn_fn: Callable[..., ag.Var] | None = None,
) -> ag.Var:
    """Single SmolLM3 decoder block operating on flattened ``[B*S, D]`` activations."""
    b, s = int(batch_size), int(seq_len)
    m = b * s
    hq, hkv, dh = int(num_heads), int(num_kv_heads), int(head_dim)

    h = ag.rms_norm(x, params[f"{layer_prefix}norm1"], eps=rms_norm_eps)
    q = ag.linear(h, params[f"{layer_prefix}wq"])
    k = ag.linear(h, params[f"{layer_prefix}wk"])
    v = ag.linear(h, params[f"{layer_prefix}wv"])

    if qk_norm:
        q = ag.reshape(
            ag.rms_norm(ag.reshape(q, (m * hq, dh)), params[f"{layer_prefix}q_norm"], eps=rms_norm_eps),
            (m, hq * dh),
        )
        k = ag.reshape(
            ag.rms_norm(ag.reshape(k, (m * hkv, dh)), params[f"{layer_prefix}k_norm"], eps=rms_norm_eps),
            (m, hkv * dh),
        )

    if use_rope:
        if rope_cos is None or rope_sin is None:
            raise ValueError(f"layer {layer_prefix!r} requires RoPE but rope_cos/rope_sin were None")
        q = ag.rope(q, rope_cos, rope_sin)
        k = ag.rope(k, rope_cos, rope_sin)

    q4 = ag.transpose(ag.reshape(q, (b, s, hq, dh)), 1, 2)
    k4 = ag.transpose(ag.reshape(k, (b, s, hkv, dh)), 1, 2)
    v4 = ag.transpose(ag.reshape(v, (b, s, hkv, dh)), 1, 2)

    if dynamic_attn_fn is not None and doc_id is not None:
        attn_4d = dynamic_attn_fn(q4, k4, v4, doc_id, causal=True)
    elif block_mask is not None:
        attn_4d = ag.attention(q4, k4, v4, block_mask=block_mask)
    else:
        attn_4d = ag.attention(q4, k4, v4, causal=True)

    attn_2d = ag.reshape(ag.transpose(attn_4d, 1, 2), (m, hq * dh))
    x = ag.add(x, ag.linear(attn_2d, params[f"{layer_prefix}wo"]))

    h2 = ag.rms_norm(x, params[f"{layer_prefix}norm2"], eps=rms_norm_eps)
    gate = ag.linear(h2, params[f"{layer_prefix}wgate"])
    up = ag.linear(h2, params[f"{layer_prefix}wup"])
    mlp_out = ag.linear(ag.swiglu(gate, up), params[f"{layer_prefix}wdown"])
    return ag.add(x, mlp_out)


# ---------------------------------------------------------------------------
# Pluggable Core Blocks Conforming to Frozen CoreBlockProtocol
# ---------------------------------------------------------------------------


class LoopedSmolCore:
    """Weight-tied recurrent SmolLM3 core conforming strictly to ``CoreBlockProtocol``.

    Executes ``num_core_layers`` (default 4: ``[R, R, R, N]``) for ``loop_depth`` iterations:
      - Optional Huginn input injection: ``RMSNorm(alpha * h + beta * h_pre, w_adapt)``
      - Optional Ouro learned per-step exit gate (survival-weighted differentiable output)
      - Optional Truncated BPTT via native ``ag.stop_gradient`` after step ``r - k``
      - Optional per-step gradient checkpointing via ``ag.region(..., recompute=True)``
    """

    def __init__(
        self,
        cfg: LoopedSmolConfig,
        *,
        rope_schedule: tuple[bool, ...] | None = None,
    ) -> None:
        self.cfg = cfg
        self._spec = cfg.core_spec()
        self._rope_schedule = cfg.core_rope_schedule() if rope_schedule is None else tuple(bool(x) for x in rope_schedule)
        if len(self._rope_schedule) != cfg.num_core_layers:
            raise ValueError(
                f"rope_schedule length ({len(self._rope_schedule)}) must match num_core_layers ({cfg.num_core_layers})"
            )

    @property
    def spec(self) -> CoreSpec:
        return self._spec

    def param_specs(
        self,
        *,
        dtype: str = "float32",
        prefix: str = "core_",
    ) -> dict[str, tuple[tuple[int, ...], str]]:
        c = self.cfg
        dt = str(dtype)
        specs: dict[str, tuple[tuple[int, ...], str]] = {}
        for i in range(c.num_core_layers):
            specs.update(
                _layer_param_specs(
                    hidden_size=c.hidden_size,
                    num_heads=c.num_attention_heads,
                    num_kv_heads=c.num_key_value_heads,
                    head_dim=c.head_dim,
                    intermediate_size=c.intermediate_size,
                    qk_norm=c.qk_norm,
                    dtype=dt,
                    layer_prefix=f"{prefix}l{i}_",
                )
            )
        if c.use_input_injection:
            specs[f"{prefix}adapt_norm"] = ((c.hidden_size,), dt)
        if c.use_ouro_exit_gate:
            specs[f"{prefix}exit_gate_w"] = ((1, c.hidden_size), dt)
            specs[f"{prefix}exit_gate_b"] = ((1,), dt)
        return specs

    def param_wd_scales(self, *, prefix: str = "core_") -> dict[str, float]:
        c = self.cfg
        scales: dict[str, float] = {}
        for i in range(c.num_core_layers):
            scales.update(_layer_wd_scales(qk_norm=c.qk_norm, layer_prefix=f"{prefix}l{i}_"))
        if c.use_input_injection:
            scales[f"{prefix}adapt_norm"] = 0.0
        if c.use_ouro_exit_gate:
            scales[f"{prefix}exit_gate_w"] = 1.0
            scales[f"{prefix}exit_gate_b"] = 0.0
        return scales

    def init_params(self, *, seed: int = 0, prefix: str = "core_") -> dict[str, np.ndarray]:
        c = self.cfg
        rng = np.random.default_rng(int(seed))
        std = float(c.init_std)
        specs = self.param_specs(dtype="float32", prefix=prefix)
        out: dict[str, np.ndarray] = {}
        for name, (shape, _dt) in specs.items():
            if name.endswith("exit_gate_b"):
                out[name] = np.full(shape, float(c.ouro_gate_bias_init), dtype=np.float32)
            elif name.endswith("exit_gate_w"):
                out[name] = _truncated_normal(rng, shape, 1.0 / math.sqrt(float(c.hidden_size)))
            elif "norm" in name:
                out[name] = np.ones(shape, dtype=np.float32)
            else:
                out[name] = _truncated_normal(rng, shape, std)
        return out

    def forward_train_with_state(
        self,
        h: ag.Var,
        params: dict[str, ag.Var],
        *,
        rope_cos: ag.Var | None = None,
        rope_sin: ag.Var | None = None,
        block_mask: Any | None = None,
        prefix: str = "core_",
        doc_id: ag.Var | None = None,
        dynamic_attn_fn: Callable[..., ag.Var] | None = None,
    ) -> CoreStepState:
        """Trace the full recurrent Core and return both output ``[B, S, D]`` and step state."""
        if h.ndim != 3:
            raise ValueError(f"CoreBlockProtocol.forward_train expects 3-D [B, S, D], got shape {h.shape}")
        b, s, d = int(h.shape[0]), int(h.shape[1]), int(h.shape[2])
        c = self.cfg
        if d != c.hidden_size:
            raise ValueError(f"hidden dim mismatch: input {d} != config {c.hidden_size}")

        cos2, sin2 = _normalize_rope_2d(rope_cos, rope_sin, batch_size=b, seq_len=s, head_dim=c.head_dim)
        h_cur = ag.reshape(h, (b * s, d))
        h_pre = h_cur

        r = int(c.loop_depth)
        bptt_k = c.effective_bptt_steps
        detach_after = r - bptt_k  # detach immediately after completing step (detach_after - 1)

        exit_probs: list[ag.Var] = []
        step_outputs: list[ag.Var] = []
        accum_h: ag.Var | None = None
        survival: ag.Var | None = None

        def _run_core_pass(x_in: ag.Var, step_idx: int) -> ag.Var:
            cur = x_in
            for li in range(c.num_core_layers):
                cur = _smol_transformer_block_2d(
                    cur,
                    batch_size=b,
                    seq_len=s,
                    num_heads=c.num_attention_heads,
                    num_kv_heads=c.num_key_value_heads,
                    head_dim=c.head_dim,
                    rms_norm_eps=c.rms_norm_eps,
                    qk_norm=c.qk_norm,
                    use_rope=self._rope_schedule[li],
                    params=params,
                    layer_prefix=f"{prefix}l{li}_",
                    rope_cos=cos2,
                    rope_sin=sin2,
                    block_mask=block_mask,
                    doc_id=doc_id,
                    dynamic_attn_fn=dynamic_attn_fn,
                )
            return cur

        h_pre_active = h_pre
        for step_idx in range(r):
            # Optional Huginn Prelude input injection: RMSNorm(alpha * h + beta * h_pre, w_adapt)
            if c.use_input_injection:
                ha = h_cur if c.inject_alpha == 1.0 else ag.scale(h_cur, float(c.inject_alpha))
                hb = h_pre_active if c.inject_beta == 1.0 else ag.scale(h_pre_active, float(c.inject_beta))
                step_in = ag.rms_norm(ag.add(ha, hb), params[f"{prefix}adapt_norm"], eps=c.rms_norm_eps)
            else:
                step_in = h_cur

            if c.checkpoint_core:
                with ag.region(f"{prefix}loop_{step_idx}", recompute=True):
                    h_cur = _run_core_pass(step_in, step_idx)
            else:
                h_cur = _run_core_pass(step_in, step_idx)

            step_outputs.append(h_cur)

            # Optional Ouro learned per-step exit gate (exact survival distribution summing to 1)
            if c.use_ouro_exit_gate and r >= 2:
                w_gate = params[f"{prefix}exit_gate_w"]
                b_gate = params[f"{prefix}exit_gate_b"]
                if step_idx < r - 1:
                    z_t = ag.linear(h_cur, w_gate, b_gate)  # [B*S, 1]
                    q_t = ag.sigmoid(z_t)
                    one_minus_q_t = ag.sigmoid(ag.neg(z_t))  # exact 1 - sigmoid(z_t)
                    if survival is None:
                        p_t = q_t
                        survival = one_minus_q_t
                        accum_h = ag.mul(h_cur, p_t)
                    else:
                        p_t = ag.mul(survival, q_t)
                        survival = ag.mul(survival, one_minus_q_t)
                        assert accum_h is not None
                        accum_h = ag.add(accum_h, ag.mul(h_cur, p_t))
                    exit_probs.append(p_t)
                else:
                    assert survival is not None and accum_h is not None
                    p_last = survival
                    accum_h = ag.add(accum_h, ag.mul(h_cur, p_last))
                    exit_probs.append(p_last)

            # Truncated BPTT via native ag.stop_gradient after step (r - k - 1)
            if detach_after > 0 and (step_idx + 1) == detach_after:
                h_cur = ag.stop_gradient(h_cur)
                if c.detach_prelude:
                    h_pre_active = ag.stop_gradient(h_pre)
                if accum_h is not None:
                    accum_h = ag.stop_gradient(accum_h)
                if survival is not None:
                    survival = ag.stop_gradient(survival)

        final_2d = accum_h if (c.use_ouro_exit_gate and r >= 2 and accum_h is not None) else h_cur
        final_3d = ag.reshape(final_2d, (b, s, d))
        return CoreStepState(
            hidden=final_3d,
            prelude_anchor=h,
            step_idx=r - 1,
            loop_depth=r,
            exit_probs=tuple(exit_probs),
            cum_halt_prob=survival,
            step_outputs=tuple(step_outputs),
        )

    def forward_train(
        self,
        h: ag.Var,
        params: dict[str, ag.Var],
        *,
        rope_cos: ag.Var | None = None,
        rope_sin: ag.Var | None = None,
        block_mask: Any | None = None,
        prefix: str = "core_",
        doc_id: ag.Var | None = None,
        dynamic_attn_fn: Callable[..., ag.Var] | None = None,
    ) -> ag.Var:
        """Conforming ``CoreBlockProtocol.forward_train([B, S, D]) -> [B, S, D]``."""
        return self.forward_train_with_state(
            h,
            params,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            block_mask=block_mask,
            prefix=prefix,
            doc_id=doc_id,
            dynamic_attn_fn=dynamic_attn_fn,
        ).hidden


class DenseSmolCore:
    """Non-looped dense SmolLM3 core conforming identically to ``CoreBlockProtocol``."""

    def __init__(self, cfg: LoopedSmolConfig) -> None:
        dense_cfg = cfg.with_overrides(
            loop_depth=1,
            bptt_steps=None,
            use_input_injection=False,
            use_ouro_exit_gate=False,
        )
        self._inner = LoopedSmolCore(dense_cfg)

    @property
    def spec(self) -> CoreSpec:
        return self._inner.spec

    def param_specs(
        self,
        *,
        dtype: str = "float32",
        prefix: str = "core_",
    ) -> dict[str, tuple[tuple[int, ...], str]]:
        return self._inner.param_specs(dtype=dtype, prefix=prefix)

    def param_wd_scales(self, *, prefix: str = "core_") -> dict[str, float]:
        return self._inner.param_wd_scales(prefix=prefix)

    def init_params(self, *, seed: int = 0, prefix: str = "core_") -> dict[str, np.ndarray]:
        return self._inner.init_params(seed=seed, prefix=prefix)

    def forward_train(
        self,
        h: ag.Var,
        params: dict[str, ag.Var],
        *,
        rope_cos: ag.Var | None = None,
        rope_sin: ag.Var | None = None,
        block_mask: Any | None = None,
        prefix: str = "core_",
        doc_id: ag.Var | None = None,
        dynamic_attn_fn: Callable[..., ag.Var] | None = None,
    ) -> ag.Var:
        return self._inner.forward_train(
            h,
            params,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            block_mask=block_mask,
            prefix=prefix,
            doc_id=doc_id,
            dynamic_attn_fn=dynamic_attn_fn,
        )


# ---------------------------------------------------------------------------
# Full Looped SmolLM3 Model (Prelude -> CoreBlockProtocol -> Coda -> LM Head)
# ---------------------------------------------------------------------------


class LoopedSmolModel:
    """Zero-PyTorch Looped SmolLM3 composing Prelude, pluggable ``CoreBlockProtocol``, and Coda."""

    def __init__(
        self,
        cfg: LoopedSmolConfig,
        *,
        core: CoreBlockProtocol | None = None,
    ) -> None:
        self.cfg = cfg
        self.core: CoreBlockProtocol = LoopedSmolCore(cfg) if core is None else core
        if not isinstance(self.core, CoreBlockProtocol):
            raise TypeError(f"core must satisfy CoreBlockProtocol, got {type(self.core).__name__}")

    def param_specs(self, *, dtype: str | None = None) -> dict[str, tuple[tuple[int, ...], str]]:
        c = self.cfg
        dt = c.dtype if dtype is None else str(dtype)
        d = c.hidden_size
        specs: dict[str, tuple[tuple[int, ...], str]] = {
            "embed_weight": ((c.vocab_size, d), dt),
        }
        for i in range(c.num_prelude_layers):
            specs.update(
                _layer_param_specs(
                    hidden_size=c.hidden_size,
                    num_heads=c.num_attention_heads,
                    num_kv_heads=c.num_key_value_heads,
                    head_dim=c.head_dim,
                    intermediate_size=c.intermediate_size,
                    qk_norm=c.qk_norm,
                    dtype=dt,
                    layer_prefix=f"pre_l{i}_",
                )
            )
        specs.update(self.core.param_specs(dtype=dt, prefix="core_"))
        for i in range(c.num_coda_layers):
            specs.update(
                _layer_param_specs(
                    hidden_size=c.hidden_size,
                    num_heads=c.num_attention_heads,
                    num_kv_heads=c.num_key_value_heads,
                    head_dim=c.head_dim,
                    intermediate_size=c.intermediate_size,
                    qk_norm=c.qk_norm,
                    dtype=dt,
                    layer_prefix=f"coda_l{i}_",
                )
            )
        specs["final_norm"] = ((d,), dt)
        if not c.tie_word_embeddings:
            specs["lm_head_weight"] = ((c.vocab_size, d), dt)
        return specs

    def param_wd_scales(self) -> dict[str, float]:
        """Native Track 1 ``ag.AdamW(..., param_wd_scales=...)`` map (0 WD on embeddings, norms, biases)."""
        c = self.cfg
        emb_wd = 0.0 if c.no_weight_decay_on_embeddings else 1.0
        scales: dict[str, float] = {"embed_weight": emb_wd}
        for i in range(c.num_prelude_layers):
            scales.update(_layer_wd_scales(qk_norm=c.qk_norm, layer_prefix=f"pre_l{i}_"))
        scales.update(self.core.param_wd_scales(prefix="core_"))
        for i in range(c.num_coda_layers):
            scales.update(_layer_wd_scales(qk_norm=c.qk_norm, layer_prefix=f"coda_l{i}_"))
        scales["final_norm"] = 0.0
        if not c.tie_word_embeddings:
            scales["lm_head_weight"] = emb_wd
        return scales

    def param_lr_scales(self) -> dict[str, float]:
        """Native Track 1 ``ag.AdamW(..., param_lr_scales=...)`` map (supports ``core_lr_scale``)."""
        c = self.cfg
        specs = self.param_specs(dtype="float32")
        core_scale = float(c.core_lr_scale)
        return {name: (core_scale if name.startswith("core_") else 1.0) for name in specs}

    def init_params(self, *, seed: int = 0) -> dict[str, np.ndarray]:
        c = self.cfg
        rng = np.random.default_rng(int(seed))
        std = float(c.init_std)
        d = c.hidden_size

        params: dict[str, np.ndarray] = {
            "embed_weight": _truncated_normal(rng, (c.vocab_size, d), std),
        }
        for i in range(c.num_prelude_layers):
            layer_specs = _layer_param_specs(
                hidden_size=c.hidden_size,
                num_heads=c.num_attention_heads,
                num_kv_heads=c.num_key_value_heads,
                head_dim=c.head_dim,
                intermediate_size=c.intermediate_size,
                qk_norm=c.qk_norm,
                dtype="float32",
                layer_prefix=f"pre_l{i}_",
            )
            for name, (shape, _dt) in layer_specs.items():
                params[name] = np.ones(shape, dtype=np.float32) if "norm" in name else _truncated_normal(rng, shape, std)

        # Core parameters initialized deterministically via CoreBlockProtocol.init_params
        params.update(self.core.init_params(seed=int(seed) + 1009, prefix="core_"))

        for i in range(c.num_coda_layers):
            layer_specs = _layer_param_specs(
                hidden_size=c.hidden_size,
                num_heads=c.num_attention_heads,
                num_kv_heads=c.num_key_value_heads,
                head_dim=c.head_dim,
                intermediate_size=c.intermediate_size,
                qk_norm=c.qk_norm,
                dtype="float32",
                layer_prefix=f"coda_l{i}_",
            )
            for name, (shape, _dt) in layer_specs.items():
                params[name] = np.ones(shape, dtype=np.float32) if "norm" in name else _truncated_normal(rng, shape, std)

        params["final_norm"] = np.ones((d,), dtype=np.float32)
        if not c.tie_word_embeddings:
            params["lm_head_weight"] = _truncated_normal(rng, (c.vocab_size, d), std)
        return params

    def forward_hidden(
        self,
        *,
        batch_size: int,
        input_ids: ag.Var,
        params: dict[str, ag.Var],
        rope_cos: ag.Var | None = None,
        rope_sin: ag.Var | None = None,
        embed_offsets: ag.Var | None = None,
        embed_pos: ag.Var | None = None,
        block_mask: Any | None = None,
    ) -> ag.Var:
        """Trace ``embed -> Prelude -> CoreBlockProtocol([B,S,D]) -> Coda -> final_norm`` returning ``[B*S, D]``."""
        c = self.cfg
        b, s, d = int(batch_size), int(c.seq_len), int(c.hidden_size)
        cos2, sin2 = _normalize_rope_2d(rope_cos, rope_sin, batch_size=b, seq_len=s, head_dim=c.head_dim)

        x = ag.embedding(params["embed_weight"], input_ids, offsets=embed_offsets, pos=embed_pos)

        pre_sched = c.prelude_rope_schedule()
        for i in range(c.num_prelude_layers):
            x = _smol_transformer_block_2d(
                x,
                batch_size=b,
                seq_len=s,
                num_heads=c.num_attention_heads,
                num_kv_heads=c.num_key_value_heads,
                head_dim=c.head_dim,
                rms_norm_eps=c.rms_norm_eps,
                qk_norm=c.qk_norm,
                use_rope=pre_sched[i],
                params=params,
                layer_prefix=f"pre_l{i}_",
                rope_cos=cos2,
                rope_sin=sin2,
                block_mask=block_mask,
            )

        # Invoke pluggable CoreBlockProtocol with explicit [B, S, D] -> [B, S, D] contract
        x_3d = ag.reshape(x, (b, s, d))
        x_3d = self.core.forward_train(
            x_3d,
            params,
            rope_cos=cos2,
            rope_sin=sin2,
            block_mask=block_mask,
            prefix="core_",
        )
        x = ag.reshape(x_3d, (b * s, d))

        coda_sched = c.coda_rope_schedule()
        for i in range(c.num_coda_layers):
            x = _smol_transformer_block_2d(
                x,
                batch_size=b,
                seq_len=s,
                num_heads=c.num_attention_heads,
                num_kv_heads=c.num_key_value_heads,
                head_dim=c.head_dim,
                rms_norm_eps=c.rms_norm_eps,
                qk_norm=c.qk_norm,
                use_rope=coda_sched[i],
                params=params,
                layer_prefix=f"coda_l{i}_",
                rope_cos=cos2,
                rope_sin=sin2,
                block_mask=block_mask,
            )

        return ag.rms_norm(x, params["final_norm"], eps=c.rms_norm_eps)

    def make_loss_fn(
        self,
        *,
        batch_size: int,
        block_mask: Any | None = None,
        ignore_index: int = -100,
        use_embedding_segments: bool = False,
    ) -> Callable[..., ag.Var]:
        """Build a ``sleek.autograd.Trainer`` / ``ag.value_and_grad`` compatible loss function."""
        c = self.cfg
        param_keys = tuple(self.param_specs().keys())
        has_rope = c.any_uses_rope()

        def looped_smol_loss_fn(**kwargs: ag.Var) -> ag.Var:
            params = {k: kwargs[k] for k in param_keys}
            h_final = self.forward_hidden(
                batch_size=batch_size,
                input_ids=kwargs["input_ids"],
                params=params,
                rope_cos=kwargs["rope_cos"] if has_rope else None,
                rope_sin=kwargs["rope_sin"] if has_rope else None,
                embed_offsets=kwargs["embed_offsets"] if use_embedding_segments else None,
                embed_pos=kwargs["embed_pos"] if use_embedding_segments else None,
                block_mask=block_mask,
            )
            lm_w = params["embed_weight"] if c.tie_word_embeddings else params["lm_head_weight"]
            return ag.linear_cross_entropy(
                h_final,
                lm_w,
                kwargs["target_ids"],
                ignore_index=int(ignore_index),
                z_loss=float(c.z_loss_coeff),
            )

        return looped_smol_loss_fn


# ---------------------------------------------------------------------------
# Functional Convenience Helpers (VRAM Planning, GPU BlockMask, CUDA Upload)
# ---------------------------------------------------------------------------


def looped_smol_param_specs(
    cfg: LoopedSmolConfig,
    *,
    dtype: str | None = None,
) -> dict[str, tuple[tuple[int, ...], str]]:
    return LoopedSmolModel(cfg).param_specs(dtype=dtype)


def looped_smol_param_wd_scales(cfg: LoopedSmolConfig) -> dict[str, float]:
    return LoopedSmolModel(cfg).param_wd_scales()


def looped_smol_param_lr_scales(cfg: LoopedSmolConfig) -> dict[str, float]:
    return LoopedSmolModel(cfg).param_lr_scales()


def init_looped_smol_params(cfg: LoopedSmolConfig, *, seed: int = 0) -> dict[str, np.ndarray]:
    return LoopedSmolModel(cfg).init_params(seed=seed)


def looped_smol_batch_specs(
    cfg: LoopedSmolConfig,
    *,
    batch_size: int,
    use_embedding_segments: bool = False,
) -> dict[str, tuple[tuple[int, ...], str]]:
    m = int(batch_size) * int(cfg.seq_len)
    specs: dict[str, tuple[tuple[int, ...], str]] = {
        "input_ids": ((m,), "int32"),
        "target_ids": ((m,), "int32"),
    }
    if cfg.any_uses_rope():
        specs["rope_cos"] = ((m, cfg.head_dim // 2), "float32")
        specs["rope_sin"] = ((m, cfg.head_dim // 2), "float32")
    if use_embedding_segments:
        specs["embed_offsets"] = ((cfg.vocab_size + 1,), "int32")
        specs["embed_pos"] = ((m,), "int32")
    return specs


def params_to_cuda(params: dict[str, np.ndarray], *, dtype: str = "bfloat16") -> dict[str, Any]:
    """Upload CPU FP32 NumPy params to CUDA ``sleek.Tensor`` (``bfloat16`` or ``float32``)."""
    import sleek
    from sleek.quant import f32_to_bf16_u16

    out: dict[str, Any] = {}
    for name, arr in params.items():
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        if dtype == "bfloat16":
            u16 = f32_to_bf16_u16(arr_f32)
            out[name] = sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).reshape(arr_f32.shape)
        elif dtype == "float32":
            out[name] = sleek.from_numpy(arr_f32).to("cuda")
        else:
            raise ValueError(f"unsupported CUDA parameter dtype: {dtype!r}")
    return out


def build_doc_block_mask(
    doc_ids: Any,
    *,
    num_heads: int,
    device: str = "cpu",
    q_block_size: int | None = None,
    kv_block_size: int | None = None,
    workspace: Any | None = None,
    stream: Any | None = None,
    target: str | None = None,
) -> Any:
    """Build causal intra-document ``BlockMask`` via Track 1 GPU ``build_document_block_mask_gpu`` or CPU."""
    if device == "cuda":
        import sleek

        doc_gpu = doc_ids if getattr(doc_ids, "is_cuda", False) else sleek.from_numpy(
            np.ascontiguousarray(doc_ids, dtype=np.int32)
        ).to("cuda")
        t_dim = int(doc_gpu.shape[1])
        qb = (128 if t_dim >= 128 and (t_dim % 128 == 0) else min(t_dim, 64)) if q_block_size is None else int(q_block_size)
        kb = (128 if t_dim >= 128 and (t_dim % 128 == 0) else min(t_dim, 64)) if kv_block_size is None else int(kv_block_size)
        gpu_bm = sbm.build_document_block_mask_gpu(
            doc_gpu,
            workspace=workspace,
            q_block_size=qb,
            kv_block_size=kb,
            causal=True,
            stream=stream,
            target=target,
        )
        return gpu_bm.to_block_mask(host=False)

    docs = np.ascontiguousarray(doc_ids, dtype=np.int32)
    if docs.ndim != 2:
        raise ValueError(f"doc_ids must have shape (B, T), got {docs.shape}")
    t_dim = int(docs.shape[1])
    qb = (128 if t_dim >= 128 and (t_dim % 128 == 0) else min(t_dim, 16)) if q_block_size is None else int(q_block_size)
    kb = (128 if t_dim >= 128 and (t_dim % 128 == 0) else min(t_dim, 16)) if kv_block_size is None else int(kv_block_size)
    return sbm.document_block_mask(
        doc_id=docs,
        heads=int(num_heads),
        causal=True,
        q_block_size=qb,
        kv_block_size=kb,
    )


def make_looped_smol_loss_fn(
    cfg: LoopedSmolConfig,
    *,
    batch_size: int,
    block_mask: Any | None = None,
    ignore_index: int = -100,
    use_embedding_segments: bool = False,
) -> Callable[..., ag.Var]:
    return LoopedSmolModel(cfg).make_loss_fn(
        batch_size=batch_size,
        block_mask=block_mask,
        ignore_index=ignore_index,
        use_embedding_segments=use_embedding_segments,
    )


def build_looped_smol_step(
    cfg: LoopedSmolConfig,
    *,
    batch_size: int,
    block_mask: Any | None = None,
    dtype: str | None = None,
    ignore_index: int = -100,
    use_embedding_segments: bool = False,
    optimize: bool = True,
) -> ag.AutogradStep:
    """Trace & pack a static ``ag.AutogradStep`` (``StepGraph`` + ``SlabPlan``) for ``LoopedSmolModel``."""
    model = LoopedSmolModel(cfg)
    p_specs = model.param_specs(dtype=dtype)
    b_specs = looped_smol_batch_specs(cfg, batch_size=batch_size, use_embedding_segments=use_embedding_segments)
    all_specs = {**b_specs, **p_specs}
    arg_names = list(all_specs.keys())
    p_set = set(p_specs.keys())
    argnums = tuple(idx for idx, nm in enumerate(arg_names) if nm in p_set)
    loss_fn = model.make_loss_fn(
        batch_size=batch_size,
        block_mask=block_mask,
        ignore_index=ignore_index,
        use_embedding_segments=use_embedding_segments,
    )

    def _positional_loss(*args: ag.Var) -> ag.Var:
        return loss_fn(**dict(zip(arg_names, args, strict=True)))

    return ag.value_and_grad(
        _positional_loss,
        specs=all_specs,
        argnums=argnums,
        name=f"looped_smol_{cfg.name}_r{cfg.loop_depth}_k{cfg.effective_bptt_steps}",
        optimize=optimize,
    )


def plan_looped_smol_vram(
    cfg: LoopedSmolConfig,
    *,
    batch_size: int,
    device: str = "b200",
    dtype: str = "bfloat16",
    optimizer_mode: str | None = None,
    micro_steps: int = 1,
    world_size: int = 1,
) -> dict[str, Any]:
    """Run ``$0.00`` CPU static-slab VRAM planning via ``ag.Trainer.plan_memory``."""
    opt_mode = cfg.optimizer_mode if optimizer_mode is None else str(optimizer_mode)
    model = LoopedSmolModel(cfg)
    p_specs = model.param_specs(dtype=dtype)
    b_specs = looped_smol_batch_specs(cfg, batch_size=batch_size, use_embedding_segments=True)
    loss_fn = model.make_loss_fn(batch_size=batch_size, block_mask=None, use_embedding_segments=True)
    allow_unused = cfg.has_detached_prelude or (cfg.use_ouro_exit_gate and cfg.loop_depth == 1)
    return ag.Trainer.plan_memory(
        loss_fn,
        param_specs=p_specs,
        batch_specs=b_specs,
        device=device,
        optimizer=opt_mode,
        param_lr_scales=model.param_lr_scales(),
        param_wd_scales=model.param_wd_scales(),
        master_weights=(opt_mode != "adamw_sr"),
        stochastic_rounding=(opt_mode == "adamw_sr"),
        max_grad_norm=cfg.max_grad_norm,
        micro_steps=micro_steps,
        world_size=world_size,
        allow_unused_params=allow_unused,
        name=f"plan_{cfg.name}_r{cfg.loop_depth}_k{cfg.effective_bptt_steps}_{opt_mode}",
    )


# ---------------------------------------------------------------------------
# Independent Exact float64 NumPy Forward Reference Oracle
# ---------------------------------------------------------------------------


def _rms_norm_f64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + float(eps))) * w


def _rope_f64(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Exact ``float64`` interleaved-pair RoPE matching ``sleek.autograd.rope``."""
    orig_shape = x.shape
    m_rows = int(math.prod(orig_shape[:-1]))
    c_cols = int(orig_shape[-1])
    t_len, h_len = cos.shape
    d_head = 2 * h_len
    n_heads = c_cols // d_head
    n_rep = m_rows // t_len
    xv = x.reshape(n_rep, t_len, n_heads, h_len, 2)
    cv = cos.reshape(1, t_len, 1, h_len)
    sv = sin.reshape(1, t_len, 1, h_len)
    xe, xo = xv[..., 0], xv[..., 1]
    y = np.empty_like(xv)
    y[..., 0] = cv * xe - sv * xo
    y[..., 1] = sv * xe + cv * xo
    return y.reshape(orig_shape)


def _silu_f64(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(np.clip(-x, -88.0, 88.0)))


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(-x, -88.0, 88.0)))


def _block_ref_f64(
    x: np.ndarray,
    *,
    p64: dict[str, np.ndarray],
    layer_prefix: str,
    cfg: LoopedSmolConfig,
    batch_size: int,
    seq_len: int,
    use_rope: bool,
    cos64: np.ndarray | None,
    sin64: np.ndarray | None,
    valid_mask: np.ndarray,
) -> np.ndarray:
    b, t = batch_size, seq_len
    m = b * t
    hq, hkv, dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    gqa = hq // hkv
    scale = 1.0 / math.sqrt(float(dh))

    h = _rms_norm_f64(x, p64[f"{layer_prefix}norm1"], cfg.rms_norm_eps)
    q = h @ p64[f"{layer_prefix}wq"].T
    k = h @ p64[f"{layer_prefix}wk"].T
    v = h @ p64[f"{layer_prefix}wv"].T

    if cfg.qk_norm:
        q = _rms_norm_f64(q.reshape(m * hq, dh), p64[f"{layer_prefix}q_norm"], cfg.rms_norm_eps).reshape(m, hq * dh)
        k = _rms_norm_f64(k.reshape(m * hkv, dh), p64[f"{layer_prefix}k_norm"], cfg.rms_norm_eps).reshape(m, hkv * dh)

    if use_rope:
        assert cos64 is not None and sin64 is not None
        q = _rope_f64(q, cos64, sin64)
        k = _rope_f64(k, cos64, sin64)

    q4 = q.reshape(b, t, hq, dh).transpose(0, 2, 1, 3)
    k4 = k.reshape(b, t, hkv, dh).transpose(0, 2, 1, 3)
    v4 = v.reshape(b, t, hkv, dh).transpose(0, 2, 1, 3)

    k_exp = np.repeat(k4, gqa, axis=1)
    v_exp = np.repeat(v4, gqa, axis=1)

    scores = np.matmul(q4, np.swapaxes(k_exp, -1, -2)) * scale
    scores = np.where(valid_mask[:, None, :, :], scores, -1e30)
    mx = np.max(scores, axis=-1, keepdims=True)
    ex = np.where(valid_mask[:, None, :, :], np.exp(scores - mx), 0.0)
    probs = ex / np.sum(ex, axis=-1, keepdims=True)
    attn_2d = np.matmul(probs, v_exp).transpose(0, 2, 1, 3).reshape(m, hq * dh)
    x = x + attn_2d @ p64[f"{layer_prefix}wo"].T

    h2 = _rms_norm_f64(x, p64[f"{layer_prefix}norm2"], cfg.rms_norm_eps)
    gate = h2 @ p64[f"{layer_prefix}wgate"].T
    up = h2 @ p64[f"{layer_prefix}wup"].T
    x = x + (_silu_f64(gate) * up) @ p64[f"{layer_prefix}wdown"].T
    return x


def looped_smol_forward_ref_f64(
    cfg: LoopedSmolConfig,
    params: dict[str, np.ndarray],
    input_ids: np.ndarray,
    *,
    target_ids: np.ndarray | None = None,
    doc_ids: np.ndarray | None = None,
    rope_cos: np.ndarray | None = None,
    rope_sin: np.ndarray | None = None,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Independent ``float64`` NumPy reference oracle for ``LoopedSmolModel``."""
    inp = np.asarray(input_ids, dtype=np.int64)
    if inp.ndim == 1:
        b = inp.size // cfg.seq_len
        inp = inp.reshape(b, cfg.seq_len)
    b, t = inp.shape
    m = b * t
    p64 = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
    cos64 = None if rope_cos is None else np.asarray(rope_cos, dtype=np.float64)
    sin64 = None if rope_sin is None else np.asarray(rope_sin, dtype=np.float64)

    q_idx = np.arange(t, dtype=np.int64)[:, None]
    k_idx = np.arange(t, dtype=np.int64)[None, :]
    causal_mask = k_idx <= q_idx
    if doc_ids is not None:
        docs = np.asarray(doc_ids, dtype=np.int64).reshape(b, t)
        valid_mask = causal_mask[None, :, :] & (docs[:, :, None] == docs[:, None, :])
    else:
        valid_mask = np.broadcast_to(causal_mask[None, :, :], (b, t, t))

    x = p64["embed_weight"][inp.reshape(-1)]

    # 1. Prelude
    for i, use_r in enumerate(cfg.prelude_rope_schedule()):
        x = _block_ref_f64(
            x,
            p64=p64,
            layer_prefix=f"pre_l{i}_",
            cfg=cfg,
            batch_size=b,
            seq_len=t,
            use_rope=use_r,
            cos64=cos64,
            sin64=sin64,
            valid_mask=valid_mask,
        )

    # 2. Recurrent Core (r iterations)
    h_pre = x.copy()
    core_sched = cfg.core_rope_schedule()
    r = int(cfg.loop_depth)
    exit_probs: list[np.ndarray] = []
    accum_h = np.zeros_like(x)
    survival = np.ones((m, 1), dtype=np.float64)

    for step_idx in range(r):
        if cfg.use_input_injection:
            x_in = _rms_norm_f64(
                float(cfg.inject_alpha) * x + float(cfg.inject_beta) * h_pre,
                p64["core_adapt_norm"],
                cfg.rms_norm_eps,
            )
        else:
            x_in = x

        h_cur = x_in
        for li, use_r in enumerate(core_sched):
            h_cur = _block_ref_f64(
                h_cur,
                p64=p64,
                layer_prefix=f"core_l{li}_",
                cfg=cfg,
                batch_size=b,
                seq_len=t,
                use_rope=use_r,
                cos64=cos64,
                sin64=sin64,
                valid_mask=valid_mask,
            )
        x = h_cur

        if cfg.use_ouro_exit_gate and r >= 2:
            if step_idx < r - 1:
                z_t = x @ p64["core_exit_gate_w"].T + p64["core_exit_gate_b"]
                q_t = _sigmoid_f64(z_t)
                p_t = survival * q_t
                survival = survival * _sigmoid_f64(-z_t)
                accum_h = accum_h + x * p_t
                exit_probs.append(p_t)
            else:
                p_last = survival
                accum_h = accum_h + x * p_last
                exit_probs.append(p_last)

    if cfg.use_ouro_exit_gate and r >= 2:
        x = accum_h

    # 3. Coda
    for i, use_r in enumerate(cfg.coda_rope_schedule()):
        x = _block_ref_f64(
            x,
            p64=p64,
            layer_prefix=f"coda_l{i}_",
            cfg=cfg,
            batch_size=b,
            seq_len=t,
            use_rope=use_r,
            cos64=cos64,
            sin64=sin64,
            valid_mask=valid_mask,
        )

    h_final = _rms_norm_f64(x, p64["final_norm"], cfg.rms_norm_eps)
    lm_w = p64["embed_weight"] if cfg.tie_word_embeddings else p64["lm_head_weight"]
    logits = (h_final @ lm_w.T).reshape(b, t, cfg.vocab_size)

    out: dict[str, Any] = {
        "hidden": h_final.reshape(b, t, cfg.hidden_size),
        "logits": logits,
        "exit_probs": exit_probs,
    }
    if target_ids is not None:
        tgt = np.asarray(target_ids, dtype=np.int64).reshape(-1)
        lg2 = logits.reshape(m, cfg.vocab_size)
        valid = tgt != int(ignore_index)
        if np.any(valid):
            lv = lg2[valid]
            mx = np.max(lv, axis=-1, keepdims=True)
            lse = mx[:, 0] + np.log(np.sum(np.exp(lv - mx), axis=-1))
            ce = float(np.mean(lse - lv[np.arange(lv.shape[0]), tgt[valid]]))
            z_loss = float(cfg.z_loss_coeff) * float(np.mean(lse * lse))
        else:
            ce = 0.0
            z_loss = 0.0
        out.update({"ce_loss": ce, "z_loss": z_loss, "loss": ce + z_loss})
    return out
