# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Recursive 1-Stage & 2-Stage Byte-Level H-Net on ``sleek.autograd`` + Exact ``float64`` Oracle.

Clean-room zero-PyTorch Blackwell implementation of Cartesia / Goomba Lab's H-Net:
  - Raw UTF-8 byte inputs (``vocab_size=256``, zero BPE tokenizer)
  - 1-stage (``m4 - T - m4``) and 2-stage (``m4 - [m1 - T - m1] - m4``) recursive hierarchies
  - Pluggable Main Network via ``CoreBlockProtocol`` (default ``TransformerMainCore`` with
    dynamic intra-document CSR ``BlockMask`` attention + RoPE + SwiGLU; accepts any custom
    callable/module such as SmolLM3's ``3:1 RoPE:NoPE`` core for ``hnet-smol``!)
  - Exact per-stage LR multipliers (``[2.0, 1.0]`` for 1-stage; ``[3.0, 1.7, 0.9]`` for 2-stage)
    and zero-WD masks for embeddings, norms, biases, ``A_log``, ``D``, and ``dt_bias``
  - ``Trainer.plan_memory(...)`` integration for ``$0.00`` CPU static-slab VRAM budgets up to 3B+
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import numpy as np
import sleek.autograd as ag
from config import HNetConfig, HNetStageConfig, HNetTransformerConfig
from dc import (
    ChunkLayer,
    DeChunkLayer,
    RoutingModule,
    build_chunk_block_mask_numpy,
    dynamic_doc_attention,
    dynamic_doc_attention_f64,
)
from mamba2_block import (
    mamba2_block_forward,
    mamba2_block_prefill_numpy,
    mamba2_init_params,
    mamba2_param_specs,
    mamba2_param_wd_scales,
)

__all__ = [
    "CoreBlockProtocol",
    "HNetModel",
    "TransformerMainCore",
    "params_to_cuda",
    "prepare_hnet_batch_numpy",
    "rope_f64",
]


# ---------------------------------------------------------------------------
# Pluggable Main Core Protocol & Default Blackwell Transformer Main Network
# ---------------------------------------------------------------------------


@runtime_checkable
class CoreBlockProtocol(Protocol):
    """Protocol for pluggable H-Net Main Networks (default Transformer, SmolLM3 3:1 RoPE:NoPE, etc.)."""

    def param_specs(self, *, dtype: str = "bfloat16") -> dict[str, tuple[tuple[int, ...], str]]: ...

    def init_params(self, *, seed: int = 0) -> dict[str, np.ndarray]: ...

    def param_wd_scales(self) -> dict[str, float]: ...

    def __call__(
        self,
        x: ag.Var,
        *,
        doc_id: ag.Var | None,
        params: dict[str, ag.Var],
        rope_cos: ag.Var | None = None,
        rope_sin: ag.Var | None = None,
    ) -> ag.Var: ...


def _truncated_normal(rng: np.random.Generator, shape: tuple[int, ...], std: float) -> np.ndarray:
    arr = rng.normal(loc=0.0, scale=float(std), size=shape)
    bound = 2.0 * float(std)
    return np.clip(arr, -bound, bound).astype(np.float32)


def _rms_norm_f64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + float(eps))) * w


def _silu_f64(x: np.ndarray) -> np.ndarray:
    e = np.exp(-np.abs(x))
    inv = 1.0 / (1.0 + e)
    sig = np.where(x >= 0.0, inv, e * inv)
    return x * sig


def rope_f64(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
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


class TransformerMainCore:
    """Default H-Net coarse-level GQA Transformer Main Network (RoPE + SwiGLU + dynamic doc mask)."""

    def __init__(
        self,
        cfg: HNetTransformerConfig,
        *,
        prefix: str = "main_",
        use_dynamic_doc_mask: bool = True,
        checkpoint_layers: bool = False,
    ) -> None:
        self.cfg = cfg
        self.prefix = str(prefix)
        self.use_dynamic_doc_mask = bool(use_dynamic_doc_mask)
        self.checkpoint_layers = bool(checkpoint_layers)

    def param_specs(self, *, dtype: str = "bfloat16") -> dict[str, tuple[tuple[int, ...], str]]:
        c = self.cfg
        p = self.prefix
        dt = str(dtype)
        d = int(c.d_model)
        hq_d = int(c.num_heads) * int(c.head_dim)
        hkv_d = int(c.num_kv_heads) * int(c.head_dim)
        inter = int(c.intermediate_size)
        specs: dict[str, tuple[tuple[int, ...], str]] = {}
        for i in range(int(c.num_layers)):
            specs[f"{p}l{i}_norm1"] = ((d,), dt)
            specs[f"{p}l{i}_wq"] = ((hq_d, d), dt)
            specs[f"{p}l{i}_wk"] = ((hkv_d, d), dt)
            specs[f"{p}l{i}_wv"] = ((hkv_d, d), dt)
            specs[f"{p}l{i}_wo"] = ((d, hq_d), dt)
            specs[f"{p}l{i}_norm2"] = ((d,), dt)
            specs[f"{p}l{i}_wgate"] = ((inter, d), dt)
            specs[f"{p}l{i}_wup"] = ((inter, d), dt)
            specs[f"{p}l{i}_wdown"] = ((d, inter), dt)
        specs[f"{p}final_norm"] = ((d,), dt)
        return specs

    def init_params(self, *, seed: int = 0) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(int(seed))
        std = float(self.cfg.init_std)
        specs = self.param_specs(dtype="float32")
        out: dict[str, np.ndarray] = {}
        for name, (shape, _dt) in specs.items():
            if "norm" in name:
                out[name] = np.ones(shape, dtype=np.float32)
            else:
                out[name] = _truncated_normal(rng, shape, std)
        return out

    def param_wd_scales(self) -> dict[str, float]:
        specs = self.param_specs(dtype="float32")
        return {name: (0.0 if ("norm" in name or len(sh) < 2) else 1.0) for name, (sh, _dt) in specs.items()}

    def _layer_var(
        self,
        x_2d: ag.Var,
        *,
        layer_idx: int,
        b_dim: int,
        t_dim: int,
        doc_id: ag.Var | None,
        params: dict[str, ag.Var],
        rope_cos: ag.Var | None,
        rope_sin: ag.Var | None,
    ) -> ag.Var:
        c = self.cfg
        p = self.prefix
        hq = int(c.num_heads)
        hkv = int(c.num_kv_heads)
        dh = int(c.head_dim)
        m_rows = b_dim * t_dim

        h = ag.rms_norm(x_2d, params[f"{p}l{layer_idx}_norm1"], eps=c.rms_norm_eps)
        q = ag.linear(h, params[f"{p}l{layer_idx}_wq"])
        k = ag.linear(h, params[f"{p}l{layer_idx}_wk"])
        v = ag.linear(h, params[f"{p}l{layer_idx}_wv"])

        if c.layer_uses_rope(layer_idx):
            if rope_cos is None or rope_sin is None:
                raise ValueError(f"TransformerMainCore layer {layer_idx} requires rope_cos and rope_sin")
            q = ag.rope(q, rope_cos, rope_sin)
            k = ag.rope(k, rope_cos, rope_sin)

        q4 = ag.transpose(ag.reshape(q, (b_dim, t_dim, hq, dh)), 1, 2)
        k4 = ag.transpose(ag.reshape(k, (b_dim, t_dim, hkv, dh)), 1, 2)
        v4 = ag.transpose(ag.reshape(v, (b_dim, t_dim, hkv, dh)), 1, 2)

        if self.use_dynamic_doc_mask and doc_id is not None:
            attn_4d = dynamic_doc_attention(q4, k4, v4, doc_id, causal=True)
        else:
            attn_4d = ag.attention(q4, k4, v4, causal=True)

        attn_2d = ag.reshape(ag.transpose(attn_4d, 1, 2), (m_rows, hq * dh))
        x_2d = ag.add(x_2d, ag.linear(attn_2d, params[f"{p}l{layer_idx}_wo"]))

        h2 = ag.rms_norm(x_2d, params[f"{p}l{layer_idx}_norm2"], eps=c.rms_norm_eps)
        gate = ag.linear(h2, params[f"{p}l{layer_idx}_wgate"])
        up = ag.linear(h2, params[f"{p}l{layer_idx}_wup"])
        mlp_out = ag.linear(ag.swiglu(gate, up), params[f"{p}l{layer_idx}_wdown"])
        return ag.add(x_2d, mlp_out)

    def __call__(
        self,
        x: ag.Var,
        *,
        doc_id: ag.Var | None,
        params: dict[str, ag.Var],
        rope_cos: ag.Var | None = None,
        rope_sin: ag.Var | None = None,
    ) -> ag.Var:
        if x.ndim != 3:
            raise ValueError(f"TransformerMainCore expects x:[B, M, D], got {x.shape}")
        b_dim, t_dim, d_dim = (int(v) for v in x.shape)
        x_2d = ag.reshape(x, (b_dim * t_dim, d_dim))
        for i in range(int(self.cfg.num_layers)):
            if self.checkpoint_layers:
                with ag.region(f"main_layer_{i}", recompute=True):
                    x_2d = self._layer_var(
                        x_2d,
                        layer_idx=i,
                        b_dim=b_dim,
                        t_dim=t_dim,
                        doc_id=doc_id,
                        params=params,
                        rope_cos=rope_cos,
                        rope_sin=rope_sin,
                    )
            else:
                x_2d = self._layer_var(
                    x_2d,
                    layer_idx=i,
                    b_dim=b_dim,
                    t_dim=t_dim,
                    doc_id=doc_id,
                    params=params,
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                )
        out_2d = ag.rms_norm(x_2d, params[f"{self.prefix}final_norm"], eps=self.cfg.rms_norm_eps)
        return ag.reshape(out_2d, (b_dim, t_dim, d_dim))

    def forward_numpy(
        self,
        x: np.ndarray,
        *,
        doc_id: np.ndarray | None,
        params: dict[str, np.ndarray],
        rope_cos: np.ndarray | None = None,
        rope_sin: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact ``float64`` NumPy reference matching ``TransformerMainCore.__call__``."""
        c = self.cfg
        p = self.prefix
        x64 = np.asarray(x, dtype=np.float64)
        b_dim, t_dim, d_dim = x64.shape
        hq = int(c.num_heads)
        hkv = int(c.num_kv_heads)
        dh = int(c.head_dim)
        m_rows = b_dim * t_dim
        cos64 = None if rope_cos is None else np.asarray(rope_cos, dtype=np.float64)
        sin64 = None if rope_sin is None else np.asarray(rope_sin, dtype=np.float64)
        doc_eff = np.zeros((b_dim, t_dim), dtype=np.int32) if doc_id is None else np.asarray(doc_id, dtype=np.int32)

        x_2d = x64.reshape(m_rows, d_dim)
        for i in range(int(c.num_layers)):
            h = _rms_norm_f64(x_2d, np.asarray(params[f"{p}l{i}_norm1"], dtype=np.float64), c.rms_norm_eps)
            q = h @ np.asarray(params[f"{p}l{i}_wq"], dtype=np.float64).T
            k = h @ np.asarray(params[f"{p}l{i}_wk"], dtype=np.float64).T
            v = h @ np.asarray(params[f"{p}l{i}_wv"], dtype=np.float64).T
            if c.layer_uses_rope(i):
                assert cos64 is not None and sin64 is not None
                q = rope_f64(q, cos64, sin64)
                k = rope_f64(k, cos64, sin64)
            q4 = q.reshape(b_dim, t_dim, hq, dh).transpose(0, 2, 1, 3)
            k4 = k.reshape(b_dim, t_dim, hkv, dh).transpose(0, 2, 1, 3)
            v4 = v.reshape(b_dim, t_dim, hkv, dh).transpose(0, 2, 1, 3)
            if self.use_dynamic_doc_mask and doc_id is not None:
                attn_4d, _ = dynamic_doc_attention_f64(q4, k4, v4, doc_eff, causal=True)
            else:
                attn_4d, _ = dynamic_doc_attention_f64(
                    q4, k4, v4, np.zeros((b_dim, t_dim), dtype=np.int32), causal=True
                )
            attn_2d = attn_4d.transpose(0, 2, 1, 3).reshape(m_rows, hq * dh)
            x_2d = x_2d + attn_2d @ np.asarray(params[f"{p}l{i}_wo"], dtype=np.float64).T

            h2 = _rms_norm_f64(x_2d, np.asarray(params[f"{p}l{i}_norm2"], dtype=np.float64), c.rms_norm_eps)
            gate = h2 @ np.asarray(params[f"{p}l{i}_wgate"], dtype=np.float64).T
            up = h2 @ np.asarray(params[f"{p}l{i}_wup"], dtype=np.float64).T
            mlp = (_silu_f64(gate) * up) @ np.asarray(params[f"{p}l{i}_wdown"], dtype=np.float64).T
            x_2d = x_2d + mlp

        out_2d = _rms_norm_f64(x_2d, np.asarray(params[f"{p}final_norm"], dtype=np.float64), c.rms_norm_eps)
        return out_2d.reshape(b_dim, t_dim, d_dim)

    def decode_step_numpy(
        self,
        x_t: np.ndarray,
        *,
        params: dict[str, np.ndarray],
        k_cache: np.ndarray,
        v_cache: np.ndarray,
        pos: int,
        rope_cos: np.ndarray | None = None,
        rope_sin: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact single-chunk ``float64`` KV-cached decode step (updates ``k_cache``/``v_cache`` at ``pos``)."""
        c = self.cfg
        p = self.prefix
        hq = int(c.num_heads)
        hkv = int(c.num_kv_heads)
        dh = int(c.head_dim)
        gqa = hq // hkv
        scale = 1.0 / math.sqrt(float(dh))
        pos_i = int(pos)

        cos_p = None if rope_cos is None else np.asarray(rope_cos[pos_i : pos_i + 1], dtype=np.float64)
        sin_p = None if rope_sin is None else np.asarray(rope_sin[pos_i : pos_i + 1], dtype=np.float64)

        x_2d = np.asarray(x_t, dtype=np.float64).reshape(1, int(c.d_model))
        for i in range(int(c.num_layers)):
            h = _rms_norm_f64(x_2d, np.asarray(params[f"{p}l{i}_norm1"], dtype=np.float64), c.rms_norm_eps)
            q = h @ np.asarray(params[f"{p}l{i}_wq"], dtype=np.float64).T
            k = h @ np.asarray(params[f"{p}l{i}_wk"], dtype=np.float64).T
            v = h @ np.asarray(params[f"{p}l{i}_wv"], dtype=np.float64).T
            if c.layer_uses_rope(i):
                assert cos_p is not None and sin_p is not None
                q = rope_f64(q, cos_p, sin_p)
                k = rope_f64(k, cos_p, sin_p)
            q_h = q.reshape(hq, dh)
            k_h = k.reshape(hkv, dh)
            v_h = v.reshape(hkv, dh)
            k_cache[i, 0, :, pos_i, :] = k_h
            v_cache[i, 0, :, pos_i, :] = v_h

            k_hist = k_cache[i, 0, :, : pos_i + 1, :]  # [Hkv, pos+1, Dh]
            v_hist = v_cache[i, 0, :, : pos_i + 1, :]
            attn_h = np.empty((hq, dh), dtype=np.float64)
            for hi in range(hq):
                kh = hi // gqa
                sc = (k_hist[kh] @ q_h[hi]) * scale
                mx = float(np.max(sc))
                ex = np.exp(sc - mx)
                probs = ex / float(np.sum(ex))
                attn_h[hi] = probs @ v_hist[kh]
            attn_2d = attn_h.reshape(1, hq * dh)
            x_2d = x_2d + attn_2d @ np.asarray(params[f"{p}l{i}_wo"], dtype=np.float64).T

            h2 = _rms_norm_f64(x_2d, np.asarray(params[f"{p}l{i}_norm2"], dtype=np.float64), c.rms_norm_eps)
            gate = h2 @ np.asarray(params[f"{p}l{i}_wgate"], dtype=np.float64).T
            up = h2 @ np.asarray(params[f"{p}l{i}_wup"], dtype=np.float64).T
            mlp = (_silu_f64(gate) * up) @ np.asarray(params[f"{p}l{i}_wdown"], dtype=np.float64).T
            x_2d = x_2d + mlp

        return _rms_norm_f64(x_2d, np.asarray(params[f"{p}final_norm"], dtype=np.float64), c.rms_norm_eps)


# ---------------------------------------------------------------------------
# Recursive 1-Stage & 2-Stage H-Net Model
# ---------------------------------------------------------------------------


class HNetModel:
    """Full recursive 1-stage or 2-stage byte-level H-Net with pluggable Main Network."""

    def __init__(
        self,
        cfg: HNetConfig,
        *,
        main_core: Any = None,
        main_core_param_specs: dict[str, tuple[tuple[int, ...], str]] | None = None,
        main_core_init_params: Callable[[int], dict[str, np.ndarray]] | None = None,
        main_core_wd_scales: dict[str, float] | None = None,
    ) -> None:
        self.cfg = cfg
        if main_core is None:
            self.main_core: Any = TransformerMainCore(
                cfg.main_net,
                use_dynamic_doc_mask=cfg.use_dynamic_doc_mask,
                checkpoint_layers=cfg.checkpoint_main_layers,
            )
            self._custom_main_specs = None
            self._custom_main_init = None
            self._custom_main_wd = None
        else:
            self.main_core = main_core
            self._custom_main_specs = main_core_param_specs
            self._custom_main_init = main_core_init_params
            self._custom_main_wd = main_core_wd_scales

    def _main_param_specs(self, dtype: str) -> dict[str, tuple[tuple[int, ...], str]]:
        if self._custom_main_specs is not None:
            return {k: (tuple(int(d) for d in sh), str(dt)) for k, (sh, dt) in self._custom_main_specs.items()}
        if hasattr(self.main_core, "param_specs"):
            return dict(self.main_core.param_specs(dtype=dtype))
        return {}

    def _main_init_params(self, seed: int) -> dict[str, np.ndarray]:
        if self._custom_main_init is not None:
            return dict(self._custom_main_init(seed))
        if hasattr(self.main_core, "init_params"):
            return dict(self.main_core.init_params(seed=seed))
        return {}

    def _main_wd_scales(self, dtype: str) -> dict[str, float]:
        if self._custom_main_wd is not None:
            return dict(self._custom_main_wd)
        if hasattr(self.main_core, "param_wd_scales"):
            return dict(self.main_core.param_wd_scales())
        specs = self._main_param_specs(dtype)
        return {k: (0.0 if ("norm" in k or len(sh) < 2) else 1.0) for k, (sh, _dt) in specs.items()}

    def param_specs(self, *, dtype: str | None = None) -> dict[str, tuple[tuple[int, ...], str]]:
        """Return symbolic ``{param_name: (shape, dtype)}`` specs (allocates 0 bytes)."""
        dt = self.cfg.dtype if dtype is None else str(dtype)
        d0 = int(self.cfg.stages[0].d_model)
        v = int(self.cfg.vocab_size)
        specs: dict[str, tuple[tuple[int, ...], str]] = {
            "byte_embed": ((v, d0), dt),
        }
        for st in self.cfg.stages:
            si = st.stage_idx
            for li in range(st.num_encoder_layers):
                specs.update(mamba2_param_specs(st.mamba2, prefix=f"s{si}_enc{li}_", dtype=dt))
            if st.add_encoder_final_norm:
                specs[f"s{si}_enc_final_norm"] = ((int(st.d_model),), dt)
            specs.update(RoutingModule.param_specs(st, prefix=f"s{si}_router_", dtype=dt))
            specs.update(ChunkLayer.param_specs(st, prefix=f"s{si}_chunk_", dtype=dt))
            specs.update(DeChunkLayer.param_specs(st, prefix=f"s{si}_dechunk_", dtype=dt))
            for li in range(st.num_decoder_layers):
                specs.update(mamba2_param_specs(st.mamba2, prefix=f"s{si}_dec{li}_", dtype=dt))
        specs.update(self._main_param_specs(dt))
        specs["final_norm"] = ((d0,), dt)
        if not self.cfg.tie_embeddings:
            specs["lm_head"] = ((v, d0), dt)
        return specs

    def init_params(self, *, seed: int = 0) -> dict[str, np.ndarray]:
        """Deterministically initialize all FP32 NumPy parameters (identity routers, Mamba-2 init)."""
        base_seed = int(seed)
        rng = np.random.default_rng(base_seed)
        d0 = int(self.cfg.stages[0].d_model)
        v = int(self.cfg.vocab_size)
        params: dict[str, np.ndarray] = {
            "byte_embed": _truncated_normal(rng, (v, d0), self.cfg.init_std),
        }
        for st in self.cfg.stages:
            si = st.stage_idx
            for li in range(st.num_encoder_layers):
                params.update(
                    mamba2_init_params(st.mamba2, prefix=f"s{si}_enc{li}_", seed=base_seed + 100 * (si + 1) + li)
                )
            if st.add_encoder_final_norm:
                params[f"s{si}_enc_final_norm"] = np.ones((int(st.d_model),), dtype=np.float32)
            params.update(RoutingModule.init_params(st, prefix=f"s{si}_router_"))
            params.update(ChunkLayer.init_params(st, prefix=f"s{si}_chunk_"))
            params.update(
                DeChunkLayer.init_params(st, prefix=f"s{si}_dechunk_", seed=base_seed + 100 * (si + 1) + 50)
            )
            for li in range(st.num_decoder_layers):
                params.update(
                    mamba2_init_params(st.mamba2, prefix=f"s{si}_dec{li}_", seed=base_seed + 100 * (si + 1) + 70 + li)
                )
        params.update(self._main_init_params(base_seed + 900))
        params["final_norm"] = np.ones((d0,), dtype=np.float32)
        if not self.cfg.tie_embeddings:
            params["lm_head"] = _truncated_normal(rng, (v, d0), self.cfg.init_std)
        return params

    def param_lr_scales(self) -> dict[str, float]:
        """Exact H-Net per-stage LR multipliers (``[2.0, 1.0]`` 1-stage; ``[3.0, 1.7, 0.9]`` 2-stage)."""
        specs = self.param_specs()
        main_keys = set(self._main_param_specs(self.cfg.dtype).keys())
        lr_s0 = float(self.cfg.stages[0].lr_multiplier)
        scales: dict[str, float] = {}
        for name in specs:
            if name in ("byte_embed", "final_norm", "lm_head"):
                scales[name] = lr_s0
            elif name in main_keys:
                scales[name] = float(self.cfg.main_lr_multiplier)
            else:
                matched = False
                for st in self.cfg.stages:
                    if name.startswith(f"s{st.stage_idx}_"):
                        scales[name] = float(st.lr_multiplier)
                        matched = True
                        break
                if not matched:
                    scales[name] = float(self.cfg.main_lr_multiplier)
        return scales

    def param_wd_scales(self) -> dict[str, float]:
        """Zero weight decay on embeddings, LM head, norms, biases, ``A_log``, ``D``, and ``dt_bias``."""
        scales: dict[str, float] = {"byte_embed": 0.0}
        for st in self.cfg.stages:
            si = st.stage_idx
            for li in range(st.num_encoder_layers):
                scales.update(mamba2_param_wd_scales(st.mamba2, prefix=f"s{si}_enc{li}_"))
            if st.add_encoder_final_norm:
                scales[f"s{si}_enc_final_norm"] = 0.0
            scales.update(RoutingModule.param_wd_scales(st, prefix=f"s{si}_router_"))
            scales.update(ChunkLayer.param_wd_scales(st, prefix=f"s{si}_chunk_"))
            scales.update(DeChunkLayer.param_wd_scales(st, prefix=f"s{si}_dechunk_"))
            for li in range(st.num_decoder_layers):
                scales.update(mamba2_param_wd_scales(st.mamba2, prefix=f"s{si}_dec{li}_"))
        scales.update(self._main_wd_scales(self.cfg.dtype))
        scales["final_norm"] = 0.0
        if not self.cfg.tie_embeddings:
            scales["lm_head"] = 0.0
        return scales

    def batch_specs(
        self,
        *,
        batch_size: int,
        use_embedding_segments: bool = False,
    ) -> dict[str, tuple[tuple[int, ...], str]]:
        """Build batch tensor specs for ``ag.value_and_grad`` / ``ag.Trainer``."""
        b = int(batch_size)
        l_dim = int(self.cfg.seq_len)
        m_main = self.cfg.main_seq_len
        specs: dict[str, tuple[tuple[int, ...], str]] = {
            "input_ids": ((b * l_dim,), "int32"),
            "target_ids": ((b * l_dim,), "int32"),
            "doc_id": ((b, l_dim), "int32"),
            "rope_cos": ((m_main, int(self.cfg.main_net.head_dim) // 2), "float32"),
            "rope_sin": ((m_main, int(self.cfg.main_net.head_dim) // 2), "float32"),
        }
        if use_embedding_segments:
            specs["embed_offsets"] = ((int(self.cfg.vocab_size) + 1,), "int32")
            specs["embed_pos"] = ((b * l_dim,), "int32")
        return specs

    def _forward_stage_var(
        self,
        stage_idx: int,
        x: ag.Var,
        doc_id: ag.Var,
        params: dict[str, ag.Var],
        rope_cos: ag.Var | None,
        rope_sin: ag.Var | None,
        ratio_losses: list[ag.Var],
    ) -> ag.Var:
        st: HNetStageConfig = self.cfg.stages[stage_idx]
        si = st.stage_idx
        h = x
        for li in range(st.num_encoder_layers):
            h = mamba2_block_forward(h, params, st.mamba2, prefix=f"s{si}_enc{li}_", doc_id=doc_id)
        if st.add_encoder_final_norm:
            b_dim, l_dim, d_dim = (int(v) for v in h.shape)
            h = ag.reshape(
                ag.rms_norm(ag.reshape(h, (b_dim * l_dim, d_dim)), params[f"s{si}_enc_final_norm"], eps=st.rms_norm_eps),
                (b_dim, l_dim, d_dim),
            )

        routing = RoutingModule.route_forward(h, doc_id, params, st, prefix=f"s{si}_router_")
        ratio_losses.append(routing.ratio_loss)

        x_next, p_chunk, chunk_doc_id = ChunkLayer.forward(h, routing, st, params=params, prefix=f"s{si}_chunk_")
        if stage_idx + 1 < self.cfg.num_stages:
            z_main = self._forward_stage_var(
                stage_idx + 1, x_next, chunk_doc_id, params, rope_cos, rope_sin, ratio_losses
            )
        else:
            z_main = self.main_core(
                x_next,
                doc_id=chunk_doc_id,
                params=params,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )

        h_dec = DeChunkLayer.forward(
            z_main,
            h,
            p_chunk,
            routing,
            params,
            st,
            prefix=f"s{si}_dechunk_",
            ste_mode=self.cfg.ste_mode,
        )
        for li in range(st.num_decoder_layers):
            h_dec = mamba2_block_forward(h_dec, params, st.mamba2, prefix=f"s{si}_dec{li}_", doc_id=doc_id)
        return h_dec

    def make_loss_fn(
        self,
        *,
        batch_size: int,
        ignore_index: int = -100,
        use_embedding_segments: bool = False,
    ) -> Callable[..., ag.Var]:
        """Create a ``sleek.autograd.Trainer`` / ``ag.value_and_grad`` compatible loss function."""
        b = int(batch_size)
        l_dim = int(self.cfg.seq_len)
        d0 = int(self.cfg.stages[0].d_model)
        param_keys = tuple(self.param_specs().keys())
        ign = int(ignore_index)

        def hnet_loss_fn(**kwargs: ag.Var) -> ag.Var:
            params = {k: kwargs[k] for k in param_keys}
            emb = ag.embedding(
                params["byte_embed"],
                kwargs["input_ids"],
                offsets=kwargs["embed_offsets"] if use_embedding_segments else None,
                pos=kwargs["embed_pos"] if use_embedding_segments else None,
            )
            x0 = ag.reshape(emb, (b, l_dim, d0))
            ratio_losses: list[ag.Var] = []
            h_out = self._forward_stage_var(
                0,
                x0,
                kwargs["doc_id"],
                params,
                kwargs.get("rope_cos"),
                kwargs.get("rope_sin"),
                ratio_losses,
            )
            h_final = ag.rms_norm(ag.reshape(h_out, (b * l_dim, d0)), params["final_norm"], eps=self.cfg.rms_norm_eps)
            lm_w = params["byte_embed"] if self.cfg.tie_embeddings else params["lm_head"]
            total_loss = ag.linear_cross_entropy(h_final, lm_w, kwargs["target_ids"], ignore_index=ign)
            for rl in ratio_losses:
                total_loss = ag.add(total_loss, rl)
            return total_loss

        return hnet_loss_fn

    def build_step(
        self,
        *,
        batch_size: int = 1,
        dtype: str | None = None,
        ignore_index: int = -100,
        use_embedding_segments: bool = False,
        optimize: bool = True,
    ) -> ag.AutogradStep:
        """Trace and pack a static ``ag.AutogradStep`` (``StepGraph`` + ``SlabPlan``)."""
        p_specs = self.param_specs(dtype=dtype)
        b_specs = self.batch_specs(batch_size=batch_size, use_embedding_segments=use_embedding_segments)
        all_specs = {**b_specs, **p_specs}
        arg_names = list(all_specs.keys())
        p_set = set(p_specs.keys())
        argnums = tuple(idx for idx, nm in enumerate(arg_names) if nm in p_set)
        loss_fn = self.make_loss_fn(
            batch_size=batch_size,
            ignore_index=ignore_index,
            use_embedding_segments=use_embedding_segments,
        )

        def _positional_loss(*args: ag.Var) -> ag.Var:
            return loss_fn(**dict(zip(arg_names, args, strict=True)))

        return ag.value_and_grad(
            _positional_loss,
            specs=all_specs,
            argnums=argnums,
            name=f"hnet_{self.cfg.name}_s{self.cfg.num_stages}",
            optimize=optimize,
        )

    def plan_vram(
        self,
        *,
        batch_size: int = 1,
        device: str = "b200",
        dtype: str | None = None,
        optimizer: str = "adamw",
        master_weights: bool = True,
        stochastic_rounding: bool = False,
        max_grad_norm: float | None = 1.0,
        micro_steps: int = 1,
        world_size: int = 1,
    ) -> dict[str, Any]:
        """Run ``$0.00`` CPU static-slab VRAM planning via ``ag.Trainer.plan_memory``."""
        eff_dt = self.cfg.dtype if dtype is None else str(dtype)
        p_specs = self.param_specs(dtype=eff_dt)
        b_specs = self.batch_specs(batch_size=batch_size, use_embedding_segments=True)
        loss_fn = self.make_loss_fn(batch_size=batch_size, use_embedding_segments=True)
        return ag.Trainer.plan_memory(
            loss_fn,
            param_specs=p_specs,
            batch_specs=b_specs,
            device=device,
            optimizer=optimizer,
            master_weights=(False if optimizer == "adamw_sr" else master_weights),
            stochastic_rounding=(True if optimizer == "adamw_sr" else stochastic_rounding),
            param_lr_scales=self.param_lr_scales(),
            param_wd_scales=self.param_wd_scales(),
            max_grad_norm=max_grad_norm,
            micro_steps=micro_steps,
            world_size=world_size,
            name=f"plan_{self.cfg.name}_{optimizer}",
        )

    def _forward_stage_ref_f64(
        self,
        stage_idx: int,
        x: np.ndarray,
        doc_id: np.ndarray,
        params: dict[str, np.ndarray],
        rope_cos: np.ndarray | None,
        rope_sin: np.ndarray | None,
        stage_diags: list[dict[str, Any]],
    ) -> np.ndarray:
        st = self.cfg.stages[stage_idx]
        si = st.stage_idx
        h = np.asarray(x, dtype=np.float64)
        for li in range(st.num_encoder_layers):
            h = mamba2_block_prefill_numpy(h, params, st.mamba2, prefix=f"s{si}_enc{li}_", doc_id=doc_id)
            assert isinstance(h, np.ndarray)
        if st.add_encoder_final_norm:
            b_dim, l_dim, d_dim = h.shape
            h = _rms_norm_f64(
                h.reshape(b_dim * l_dim, d_dim),
                np.asarray(params[f"s{si}_enc_final_norm"], dtype=np.float64),
                float(st.rms_norm_eps),
            ).reshape(b_dim, l_dim, d_dim)

        r_np = RoutingModule.route_forward_numpy(h, doc_id, params, st, prefix=f"s{si}_router_")
        x_next, p_chunk, chunk_doc_id = ChunkLayer.forward_numpy(h, r_np, st, params=params, prefix=f"s{si}_chunk_")

        bm_info = build_chunk_block_mask_numpy(chunk_doc_id, q_block_size=128, kv_block_size=128, causal=True)
        n_valid = float(np.sum(r_np["valid_mask"]))
        n_chunks = float(np.sum(r_np["chunk_counts"]))
        stage_diags.append(
            {
                "stage_idx": si,
                "p_eff": r_np["p_eff"],
                "b_mask_i32": r_np["b_mask_i32"],
                "chunk_counts": r_np["chunk_counts"],
                "chunk_doc_id": chunk_doc_id,
                "selected_positions": r_np["selected_positions"],
                "ratio_loss_info": r_np["ratio_loss_info"],
                "empirical_compression": n_valid / max(1.0, n_chunks),
                "target_ratio": st.target_ratio,
                "block_mask_sparsity": bm_info["sparsity"],
            }
        )

        if stage_idx + 1 < self.cfg.num_stages:
            z_main = self._forward_stage_ref_f64(
                stage_idx + 1, x_next, chunk_doc_id, params, rope_cos, rope_sin, stage_diags
            )
        else:
            z_main = self.main_core.forward_numpy(
                x_next,
                doc_id=chunk_doc_id,
                params=params,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )

        h_dec = DeChunkLayer.forward_numpy(
            z_main,
            h,
            p_chunk,
            r_np,
            params,
            st,
            prefix=f"s{si}_dechunk_",
            ste_mode=self.cfg.ste_mode,
        )
        for li in range(st.num_decoder_layers):
            h_dec = mamba2_block_prefill_numpy(h_dec, params, st.mamba2, prefix=f"s{si}_dec{li}_", doc_id=doc_id)
            assert isinstance(h_dec, np.ndarray)
        return h_dec

    def forward_ref_f64(
        self,
        params: dict[str, np.ndarray],
        input_ids: np.ndarray,
        doc_id: np.ndarray,
        rope_cos: np.ndarray | None,
        rope_sin: np.ndarray | None,
        *,
        target_ids: np.ndarray | None = None,
        ignore_index: int = -100,
    ) -> dict[str, Any]:
        """Independent pure-NumPy ``float64`` forward oracle returning logits, BPB, and routing stats."""
        inp = np.asarray(input_ids, dtype=np.int64)
        doc = np.asarray(doc_id, dtype=np.int32)
        b, l_dim = doc.shape
        d0 = int(self.cfg.stages[0].d_model)
        inp_flat = inp.reshape(b * l_dim)

        emb_w = np.asarray(params["byte_embed"], dtype=np.float64)
        x0 = emb_w[inp_flat].reshape(b, l_dim, d0)

        stage_diags: list[dict[str, Any]] = []
        h_out = self._forward_stage_ref_f64(0, x0, doc, params, rope_cos, rope_sin, stage_diags)
        h_final = _rms_norm_f64(
            h_out.reshape(b * l_dim, d0),
            np.asarray(params["final_norm"], dtype=np.float64),
            self.cfg.rms_norm_eps,
        )
        lm_w = emb_w if self.cfg.tie_embeddings else np.asarray(params["lm_head"], dtype=np.float64)
        logits_2d = h_final @ lm_w.T
        logits = logits_2d.reshape(b, l_dim, int(self.cfg.vocab_size))

        ratio_total = sum(float(d["ratio_loss_info"]["loss"]) for d in stage_diags)
        result: dict[str, Any] = {
            "logits": logits,
            "hidden": h_final.reshape(b, l_dim, d0),
            "stages": stage_diags,
            "ratio_loss_total": ratio_total,
        }
        if target_ids is not None:
            tgt = np.asarray(target_ids, dtype=np.int64).reshape(b * l_dim)
            valid = tgt != int(ignore_index)
            if np.any(valid):
                lg_v = logits_2d[valid]
                tg_v = tgt[valid]
                mx = np.max(lg_v, axis=-1, keepdims=True)
                lse = mx[:, 0] + np.log(np.sum(np.exp(lg_v - mx), axis=-1))
                ce = float(np.mean(lse - lg_v[np.arange(tg_v.size), tg_v]))
            else:
                ce = 0.0
            result["ce_loss"] = ce
            result["bpb"] = ce / math.log(2.0)
            result["loss"] = ce + ratio_total
        return result


# ---------------------------------------------------------------------------
# Batch Preparation & CUDA Upload Helpers
# ---------------------------------------------------------------------------


def prepare_hnet_batch_numpy(
    cfg: HNetConfig,
    byte_seqs: np.ndarray,
    *,
    doc_id: np.ndarray | None = None,
    use_embedding_segments: bool = False,
) -> dict[str, np.ndarray]:
    """Pack ``byte_seqs: int[B, L + 1]`` into an H-Net training batch dict (zero tokenizer!)."""
    arr = np.asarray(byte_seqs, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[None, :]
    b, l_plus_1 = arr.shape
    l_dim = int(cfg.seq_len)
    if l_plus_1 != l_dim + 1:
        raise ValueError(f"byte_seqs must have length seq_len + 1 = {l_dim + 1}, got {l_plus_1}")
    inp = np.ascontiguousarray(arr[:, :-1].reshape(b * l_dim), dtype=np.int32)
    tgt = np.ascontiguousarray(arr[:, 1:].reshape(b * l_dim), dtype=np.int32)
    docs = (
        np.zeros((b, l_dim), dtype=np.int32)
        if doc_id is None
        else np.ascontiguousarray(doc_id, dtype=np.int32).reshape(b, l_dim)
    )
    cos, sin = ag.rope_cos_sin(cfg.main_seq_len, int(cfg.main_net.head_dim), theta=cfg.main_net.rope_theta)
    batch: dict[str, np.ndarray] = {
        "input_ids": inp,
        "target_ids": tgt,
        "doc_id": docs,
        "rope_cos": cos,
        "rope_sin": sin,
    }
    if use_embedding_segments:
        off, pos = ag.prepare_embedding_segments(inp, int(cfg.vocab_size))
        batch["embed_offsets"] = off
        batch["embed_pos"] = pos
    return batch


def params_to_cuda(
    params: dict[str, np.ndarray],
    param_specs: dict[str, tuple[tuple[int, ...], str]],
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    """Upload FP32 NumPy parameters to CUDA ``sleek.Tensor`` honoring each spec's exact dtype."""
    import sleek
    from sleek.quant import f32_to_bf16_u16

    out: dict[str, Any] = {}
    for name, (shape, dt) in param_specs.items():
        arr_f32 = np.ascontiguousarray(params[name], dtype=np.float32)
        if dt == "bfloat16":
            u16 = f32_to_bf16_u16(arr_f32)
            out[name] = sleek.from_numpy(u16).to(device).view(sleek.bfloat16).reshape(shape)
        elif dt == "float32":
            out[name] = sleek.from_numpy(arr_f32).to(device).reshape(shape)
        else:
            raise ValueError(f"Unsupported CUDA parameter dtype {dt!r} for {name}")
    return out
