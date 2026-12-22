# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Mamba-2 Block (Training on ``sleek.autograd`` + O(1) Recurrent Decode).

Implements the exact Mamba-2 SSD block strictly on public Sleek APIs (zero PyTorch, zero
private ``sleek._*`` imports):

  - **Training (``mamba2_block_forward``)**:
    ``Pre-RMSNorm -> in_proj -> (z, xBC, dt) -> ag.causal_conv1d(..., silu=True, doc_id=doc_id)``
    ``-> split (x, B, C) -> ag.mamba2_ssd_chunk_scan(..., z=z, D=D, dt_bias=dt_bias, dt_softplus=True)``
    ``-> out_proj + residual``.
  - **CPU Float64 Reference & Decode (``mamba2_block_prefill_numpy``, ``mamba2_block_step_numpy``)**:
    Exact sequential float64 oracle proving prefill == O(1) recurrent decode to ``< 1e-12``.
  - **GPU O(1) Recurrent Decode (``Mamba2State``, ``Mamba2StepWorkspace``, ``mamba2_block_step_gpu``)**:
    Zero-allocation, ``CUDAGraph``-capturable decode step built directly on
    ``sleek.ssm.causal_conv1d_step`` and ``sleek.ssm.mamba2_ssd_step``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import sleek.autograd as ag
from config import HNetMamba2Config
from ptx_helpers import (
    concat_channels_3_gpu,
    decode_linear_gpu,
    decode_res_add_gpu,
    decode_rms_norm_gpu,
    split_channels_3_gpu,
)
from sleek.ssm import (
    causal_conv1d_reference_f64,
    causal_conv1d_step,
    causal_conv1d_step_reference_f64,
    mamba2_ssd_reference_f64,
    mamba2_ssd_step,
)

__all__ = [
    "Mamba2State",
    "Mamba2StepWorkspace",
    "mamba2_block_forward",
    "mamba2_block_prefill_numpy",
    "mamba2_block_step_gpu",
    "mamba2_block_step_numpy",
    "mamba2_init_params",
    "mamba2_param_specs",
    "mamba2_param_wd_scales",
    "split_channels_3",
]


# ---------------------------------------------------------------------------
# Parameter Specs, Initialization & Weight-Decay Masks
# ---------------------------------------------------------------------------


def mamba2_param_specs(
    cfg: HNetMamba2Config,
    *,
    prefix: str = "",
    dtype: str = "bfloat16",
) -> dict[str, tuple[tuple[int, ...], str]]:
    """Symbolic ``{param_name: (shape, dtype)}`` specs for one Mamba-2 block (0 bytes allocated).

    ``A_log``, ``D``, and ``dt_bias`` are always kept in ``float32`` to match GPU Blackwell
    ``mamba2_ssd_chunk_scan`` / ``mamba2_ssd_step`` precision contracts.
    """
    p = str(prefix)
    dt = str(dtype)
    d = int(cfg.d_model)
    d_inner = cfg.d_inner
    d_conv_ch = cfg.d_conv_ch
    d_in_proj = cfg.d_in_proj
    h = cfg.nheads
    k = int(cfg.d_conv)
    return {
        f"{p}norm_w": ((d,), dt),
        f"{p}in_proj": ((d_in_proj, d), dt),
        f"{p}conv_w": ((d_conv_ch, k), dt),
        f"{p}conv_b": ((d_conv_ch,), dt),
        f"{p}A_log": ((h,), "float32"),
        f"{p}D": ((h,), "float32"),
        f"{p}dt_bias": ((h,), "float32"),
        f"{p}out_proj": ((d, d_inner), dt),
    }


def _truncated_normal(rng: np.random.Generator, shape: tuple[int, ...], std: float) -> np.ndarray:
    arr = rng.normal(loc=0.0, scale=float(std), size=shape)
    bound = 2.0 * float(std)
    return np.clip(arr, -bound, bound).astype(np.float32)


def mamba2_init_params(
    cfg: HNetMamba2Config,
    *,
    prefix: str = "",
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Deterministically initialize FP32 NumPy parameters for one Mamba-2 block."""
    rng = np.random.default_rng(int(seed))
    p = str(prefix)
    d = int(cfg.d_model)
    d_inner = cfg.d_inner
    d_conv_ch = cfg.d_conv_ch
    d_in_proj = cfg.d_in_proj
    h = cfg.nheads
    k = int(cfg.d_conv)

    # Log-uniform dt in [dt_min, dt_max], mapped via inverse softplus: x = dt + log(1 - exp(-dt))
    log_dt = rng.uniform(math.log(cfg.dt_min), math.log(cfg.dt_max), size=(h,))
    dt_init = np.maximum(np.exp(log_dt), float(cfg.dt_init_floor))
    dt_bias = (dt_init + np.log(-np.expm1(-dt_init))).astype(np.float32)

    a_lo, a_hi = float(cfg.a_init_range[0]), float(cfg.a_init_range[1])
    a_vals = rng.uniform(a_lo, a_hi, size=(h,))
    a_log = np.log(a_vals).astype(np.float32)

    conv_bound = 1.0 / math.sqrt(float(k))
    conv_w = rng.uniform(-conv_bound, conv_bound, size=(d_conv_ch, k)).astype(np.float32)

    return {
        f"{p}norm_w": np.ones((d,), dtype=np.float32),
        f"{p}in_proj": _truncated_normal(rng, (d_in_proj, d), cfg.init_std),
        f"{p}conv_w": conv_w,
        f"{p}conv_b": np.zeros((d_conv_ch,), dtype=np.float32),
        f"{p}A_log": a_log,
        f"{p}D": np.ones((h,), dtype=np.float32),
        f"{p}dt_bias": dt_bias,
        f"{p}out_proj": _truncated_normal(rng, (d, d_inner), cfg.init_std),
    }


def mamba2_param_wd_scales(cfg: HNetMamba2Config, *, prefix: str = "") -> dict[str, float]:
    """Per-parameter weight-decay multipliers (0 WD on norms, ``A_log``, ``D``, ``dt_bias``, conv bias)."""
    _ = cfg
    p = str(prefix)
    return {
        f"{p}norm_w": 0.0,
        f"{p}in_proj": 1.0,
        f"{p}conv_w": 1.0,
        f"{p}conv_b": 0.0,
        f"{p}A_log": 0.0,
        f"{p}D": 0.0,
        f"{p}dt_bias": 0.0,
        f"{p}out_proj": 1.0,
    }


# ---------------------------------------------------------------------------
# Differentiable 3-Way Last-Axis Channel Split (CPU Oracle + Pure-PTX GPU)
# ---------------------------------------------------------------------------


def split_channels_3(x: ag.Var, d0: int, d1: int, d2: int) -> tuple[ag.Var, ag.Var, ag.Var]:
    """Split 2-D ``[M, d0 + d1 + d2]`` into ``([M, d0], [M, d1], [M, d2])`` with exact concat backward."""
    if x.ndim != 2:
        raise ValueError(f"split_channels_3 expects 2-D [M, D], got {x.shape}")
    m_dim, d_tot = int(x.shape[0]), int(x.shape[1])
    c0, c1, c2 = int(d0), int(d1), int(d2)
    if c0 <= 0 or c1 <= 0 or c2 <= 0 or (c0 + c1 + c2) != d_tot:
        raise ValueError(f"split_channels_3: invalid split ({c0}, {c1}, {c2}) for width {d_tot}")

    xn = x.name
    dt = x.dtype
    s01 = c0 + c1
    out_names_box: list[tuple[str, str, str]] = []

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        xv = ctx[xn]
        ctx[outs[0]][...] = xv[:, :c0].astype(ctx[outs[0]].dtype, copy=False)
        ctx[outs[1]][...] = xv[:, c0:s01].astype(ctx[outs[1]].dtype, copy=False)
        ctx[outs[2]][...] = xv[:, s01:].astype(ctx[outs[2]].dtype, copy=False)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None:
            return
        o0, o1, o2 = out_names_box[0]
        dst = ctx[dins[0]]
        dst.fill(0.0)
        if f"d_{o0}" in douts:
            dst[:, :c0] = ctx[f"d_{o0}"].astype(dst.dtype, copy=False)
        if f"d_{o1}" in douts:
            dst[:, c0:s01] = ctx[f"d_{o1}"].astype(dst.dtype, copy=False)
        if f"d_{o2}" in douts:
            dst[:, s01:] = ctx[f"d_{o2}"].astype(dst.dtype, copy=False)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        split_channels_3_gpu(ctx[ins[0]], ctx[outs[0]], ctx[outs[1]], ctx[outs[2]], c0, c1, c2)

    def _bwd_gpu(
        ctx: dict[str, Any],
        _ins: tuple[str, ...],
        outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None:
            return
        dout_set = set(douts)
        g0 = ctx[f"d_{outs[0]}"] if f"d_{outs[0]}" in dout_set else None
        g1 = ctx[f"d_{outs[1]}"] if f"d_{outs[1]}" in dout_set else None
        g2 = ctx[f"d_{outs[2]}"] if f"d_{outs[2]}" in dout_set else None
        concat_channels_3_gpu(g0, g1, g2, ctx[dins[0]], c0, c1, c2)

    o0_v, o1_v, o2_v = ag.custom_vjp(
        "mamba2_split3",
        inputs=(x,),
        out_specs=(("sp0", (m_dim, c0), dt), ("sp1", (m_dim, c1), dt), ("sp2", (m_dim, c2), dt)),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(),
        deterministic=True,
    )
    out_names_box.append((o0_v.name, o1_v.name, o2_v.name))
    return o0_v, o1_v, o2_v


# ---------------------------------------------------------------------------
# Differentiable Training Forward (sleek.autograd)
# ---------------------------------------------------------------------------


def mamba2_block_forward(
    u: ag.Var,
    params: dict[str, ag.Var],
    cfg: HNetMamba2Config,
    *,
    prefix: str = "",
    doc_id: ag.Var | None = None,
) -> ag.Var:
    """Traced Mamba-2 block forward ``[B, T, D] -> [B, T, D]`` on ``sleek.autograd``."""
    if u.ndim != 3:
        raise ValueError(f"mamba2_block_forward expects u:[B, T, D], got {u.shape}")
    b_dim, t_dim, d_dim = (int(v) for v in u.shape)
    if d_dim != int(cfg.d_model):
        raise ValueError(f"mamba2_block_forward: u.shape[-1]={d_dim} != cfg.d_model={cfg.d_model}")

    p = str(prefix)
    m_rows = b_dim * t_dim
    d_inner = cfg.d_inner
    d_conv_ch = cfg.d_conv_ch
    h = cfg.nheads
    p_dim = int(cfg.headdim)
    g_dim = int(cfg.ngroups)
    n_dim = int(cfg.d_state)

    u_2d = ag.reshape(u, (m_rows, d_dim))
    h_norm = ag.rms_norm(u_2d, params[f"{p}norm_w"], eps=cfg.rms_norm_eps)
    proj = ag.linear(h_norm, params[f"{p}in_proj"])
    z_2d, xbc_2d, dt_2d = split_channels_3(proj, d_inner, d_conv_ch, h)

    xbc_3d = ag.reshape(xbc_2d, (b_dim, t_dim, d_conv_ch))
    xbc_conv = ag.causal_conv1d(
        xbc_3d,
        params[f"{p}conv_w"],
        params[f"{p}conv_b"],
        silu=True,
        doc_id=doc_id,
    )
    x_2d, b_2d, c_2d = split_channels_3(
        ag.reshape(xbc_conv, (m_rows, d_conv_ch)),
        d_inner,
        g_dim * n_dim,
        g_dim * n_dim,
    )

    a_neg = ag.neg(ag.exp(params[f"{p}A_log"]))
    y_ssd = ag.mamba2_ssd_chunk_scan(
        ag.reshape(x_2d, (b_dim, t_dim, h, p_dim)),
        ag.reshape(dt_2d, (b_dim, t_dim, h)),
        a_neg,
        ag.reshape(b_2d, (b_dim, t_dim, g_dim, n_dim)),
        ag.reshape(c_2d, (b_dim, t_dim, g_dim, n_dim)),
        chunk_size=cfg.chunk_size,
        D=params[f"{p}D"],
        z=ag.reshape(z_2d, (b_dim, t_dim, h, p_dim)),
        dt_bias=params[f"{p}dt_bias"],
        dt_softplus=True,
    )
    y_2d = ag.linear(ag.reshape(y_ssd, (m_rows, d_inner)), params[f"{p}out_proj"])
    return ag.add(u, ag.reshape(y_2d, (b_dim, t_dim, d_dim)))


# ---------------------------------------------------------------------------
# O(1) Recurrent Decode State, CPU Float64 Oracle, and GPU CUDAGraph Step
# ---------------------------------------------------------------------------


@dataclass
class Mamba2State:
    """Recurrent decode state for one Mamba-2 block (rolling conv window + FP32 SSM state)."""

    conv_state: Any  # [B, K - 1, d_conv_ch]
    ssm_state: Any  # [B, H, P, N]

    @classmethod
    def zeros_numpy(cls, cfg: HNetMamba2Config, *, batch_size: int = 1) -> Mamba2State:
        b = int(batch_size)
        return cls(
            conv_state=np.zeros((b, int(cfg.d_conv) - 1, cfg.d_conv_ch), dtype=np.float64),
            ssm_state=np.zeros((b, cfg.nheads, int(cfg.headdim), int(cfg.d_state)), dtype=np.float64),
        )

    @classmethod
    def zeros_cuda(
        cls,
        cfg: HNetMamba2Config,
        *,
        batch_size: int = 1,
        conv_dtype: str = "bfloat16",
        device: str = "cuda",
    ) -> Mamba2State:
        import sleek

        b = int(batch_size)
        dt_c = sleek.bfloat16 if conv_dtype == "bfloat16" else sleek.float32
        return cls(
            conv_state=sleek.zeros(b, int(cfg.d_conv) - 1, cfg.d_conv_ch, dtype=dt_c, device=device),
            ssm_state=sleek.zeros(b, cfg.nheads, int(cfg.headdim), int(cfg.d_state), dtype=sleek.float32, device=device),
        )

    def reset_numpy(self) -> None:
        self.conv_state.fill(0.0)
        self.ssm_state.fill(0.0)

    def reset_cuda(self) -> None:
        self.conv_state.fill_(0.0)
        self.ssm_state.fill_(0.0)


@dataclass
class Mamba2StepWorkspace:
    """Pre-allocated static GPU scratch buffers for zero-alloc ``CUDAGraph`` Mamba-2 decode."""

    h_norm: Any  # [B, D] bf16
    proj: Any  # [B, d_in_proj] bf16
    z: Any  # [B, d_inner] bf16
    xbc: Any  # [B, d_conv_ch] bf16
    dt: Any  # [B, H] bf16
    xbc_conv: Any  # [B, d_conv_ch] bf16
    x: Any  # [B, d_inner] bf16
    B_ssm: Any  # [B, G*N] bf16
    C_ssm: Any  # [B, G*N] bf16
    y_ssd: Any  # [B, H, P] bf16
    y_proj: Any  # [B, D] bf16

    @classmethod
    def allocate(cls, cfg: HNetMamba2Config, *, batch_size: int = 1, device: str = "cuda") -> Mamba2StepWorkspace:
        import sleek

        b = int(batch_size)
        d = int(cfg.d_model)
        gn = int(cfg.ngroups) * int(cfg.d_state)
        return cls(
            h_norm=sleek.zeros(b, d, dtype=sleek.bfloat16, device=device),
            proj=sleek.zeros(b, cfg.d_in_proj, dtype=sleek.bfloat16, device=device),
            z=sleek.zeros(b, cfg.d_inner, dtype=sleek.bfloat16, device=device),
            xbc=sleek.zeros(b, cfg.d_conv_ch, dtype=sleek.bfloat16, device=device),
            dt=sleek.zeros(b, cfg.nheads, dtype=sleek.bfloat16, device=device),
            xbc_conv=sleek.zeros(b, cfg.d_conv_ch, dtype=sleek.bfloat16, device=device),
            x=sleek.zeros(b, cfg.d_inner, dtype=sleek.bfloat16, device=device),
            B_ssm=sleek.zeros(b, gn, dtype=sleek.bfloat16, device=device),
            C_ssm=sleek.zeros(b, gn, dtype=sleek.bfloat16, device=device),
            y_ssd=sleek.zeros(b, cfg.nheads, int(cfg.headdim), dtype=sleek.bfloat16, device=device),
            y_proj=sleek.zeros(b, d, dtype=sleek.bfloat16, device=device),
        )


def _rms_norm_f64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + float(eps))) * w


def mamba2_block_prefill_numpy(
    u: np.ndarray,
    params: dict[str, np.ndarray],
    cfg: HNetMamba2Config,
    *,
    prefix: str = "",
    doc_id: np.ndarray | None = None,
    initial_state: Mamba2State | None = None,
    return_final_state: bool = False,
) -> np.ndarray | tuple[np.ndarray, Mamba2State]:
    """Exact ``float64`` NumPy prefill oracle for one Mamba-2 block (matches ``mamba2_block_forward``)."""
    u64 = np.asarray(u, dtype=np.float64)
    b, t, d = u64.shape
    p = str(prefix)
    d_inner = cfg.d_inner
    d_conv_ch = cfg.d_conv_ch
    h = cfg.nheads
    p_dim = int(cfg.headdim)
    g_dim = int(cfg.ngroups)
    n_dim = int(cfg.d_state)

    norm_w = np.asarray(params[f"{p}norm_w"], dtype=np.float64)
    in_proj = np.asarray(params[f"{p}in_proj"], dtype=np.float64)
    conv_w = np.asarray(params[f"{p}conv_w"], dtype=np.float64)
    conv_b = np.asarray(params[f"{p}conv_b"], dtype=np.float64)
    a_neg = -np.exp(np.asarray(params[f"{p}A_log"], dtype=np.float64))
    d_skip = np.asarray(params[f"{p}D"], dtype=np.float64)
    dt_bias = np.asarray(params[f"{p}dt_bias"], dtype=np.float64)
    out_proj = np.asarray(params[f"{p}out_proj"], dtype=np.float64)

    h_norm = _rms_norm_f64(u64.reshape(b * t, d), norm_w, cfg.rms_norm_eps)
    proj = (h_norm @ in_proj.T).reshape(b, t, cfg.d_in_proj)
    z = proj[:, :, :d_inner].reshape(b, t, h, p_dim)
    xbc = proj[:, :, d_inner : d_inner + d_conv_ch]
    dt = proj[:, :, d_inner + d_conv_ch :]

    xbc_conv = causal_conv1d_reference_f64(xbc, conv_w, conv_b, silu=True, doc_id=doc_id)
    gn = g_dim * n_dim
    x = xbc_conv[:, :, :d_inner].reshape(b, t, h, p_dim)
    b_ssm = xbc_conv[:, :, d_inner : d_inner + gn].reshape(b, t, g_dim, n_dim)
    c_ssm = xbc_conv[:, :, d_inner + gn :].reshape(b, t, g_dim, n_dim)

    init_ssm = None if initial_state is None else np.asarray(initial_state.ssm_state, dtype=np.float64)
    ssd_res = mamba2_ssd_reference_f64(
        x,
        dt,
        a_neg,
        b_ssm,
        c_ssm,
        D=d_skip,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=True,
        initial_states=init_ssm,
        return_final_states=return_final_state,
    )
    if return_final_state:
        y_ssd, final_ssm = ssd_res  # type: ignore[misc]
        km1 = int(cfg.d_conv) - 1
        final_conv = np.zeros((b, km1, d_conv_ch), dtype=np.float64)
        take = min(km1, t)
        if take > 0:
            final_conv[:, km1 - take :, :] = xbc[:, t - take :, :]
        final_st = Mamba2State(conv_state=final_conv, ssm_state=final_ssm)
    else:
        y_ssd = ssd_res
        final_st = None

    y_out = (y_ssd.reshape(b * t, d_inner) @ out_proj.T).reshape(b, t, d)
    out = u64 + y_out
    if return_final_state:
        assert final_st is not None
        return out, final_st
    return out


def mamba2_block_step_numpy(
    u_t: np.ndarray,
    params: dict[str, np.ndarray],
    state: Mamba2State,
    cfg: HNetMamba2Config,
    *,
    prefix: str = "",
    reset_flag: np.ndarray | None = None,
    inplace: bool = True,
) -> tuple[np.ndarray, Mamba2State]:
    """Exact O(1) ``float64`` single-step Mamba-2 decode matching prefill to ``< 1e-12``."""
    u64 = np.asarray(u_t, dtype=np.float64)
    if u64.ndim != 2:
        raise ValueError(f"mamba2_block_step_numpy expects u_t:[B, D], got {u64.shape}")
    b, _d = u64.shape
    p = str(prefix)
    d_inner = cfg.d_inner
    d_conv_ch = cfg.d_conv_ch
    h = cfg.nheads
    p_dim = int(cfg.headdim)
    g_dim = int(cfg.ngroups)
    n_dim = int(cfg.d_state)

    norm_w = np.asarray(params[f"{p}norm_w"], dtype=np.float64)
    in_proj = np.asarray(params[f"{p}in_proj"], dtype=np.float64)
    conv_w = np.asarray(params[f"{p}conv_w"], dtype=np.float64)
    conv_b = np.asarray(params[f"{p}conv_b"], dtype=np.float64)
    a_neg = -np.exp(np.asarray(params[f"{p}A_log"], dtype=np.float64))
    d_skip = np.asarray(params[f"{p}D"], dtype=np.float64)
    dt_bias = np.asarray(params[f"{p}dt_bias"], dtype=np.float64)
    out_proj = np.asarray(params[f"{p}out_proj"], dtype=np.float64)

    h_norm = _rms_norm_f64(u64, norm_w, cfg.rms_norm_eps)
    proj = h_norm @ in_proj.T  # [B, d_in_proj]
    z_t = proj[:, :d_inner].reshape(b, 1, h, p_dim)
    xbc_t = proj[:, d_inner : d_inner + d_conv_ch]
    dt_t = proj[:, d_inner + d_conv_ch :].reshape(b, 1, h)

    xbc_conv_t, next_conv = causal_conv1d_step_reference_f64(
        xbc_t, conv_w, state.conv_state, conv_b, silu=True, reset_flag=reset_flag
    )
    gn = g_dim * n_dim
    x_t = xbc_conv_t[:, :d_inner].reshape(b, 1, h, p_dim)
    b_t = xbc_conv_t[:, d_inner : d_inner + gn].reshape(b, 1, g_dim, n_dim)
    c_t = xbc_conv_t[:, d_inner + gn :].reshape(b, 1, g_dim, n_dim)

    ssm_in = np.asarray(state.ssm_state, dtype=np.float64)
    if reset_flag is not None:
        rst = np.asarray(reset_flag) != 0
        ssm_in = np.where(rst[:, None, None, None], 0.0, ssm_in)

    y_ssd, next_ssm = mamba2_ssd_reference_f64(
        x_t,
        dt_t,
        a_neg,
        b_t,
        c_t,
        D=d_skip,
        z=z_t,
        dt_bias=dt_bias,
        dt_softplus=True,
        initial_states=ssm_in,
        return_final_states=True,
    )
    y_out = u64 + y_ssd[:, 0].reshape(b, d_inner) @ out_proj.T
    if inplace:
        state.conv_state[...] = next_conv
        state.ssm_state[...] = next_ssm
        return y_out, state
    return y_out, Mamba2State(conv_state=next_conv, ssm_state=next_ssm)


def mamba2_block_step_gpu(
    u_t: Any,
    params: dict[str, Any],
    state: Mamba2State,
    cfg: HNetMamba2Config,
    workspace: Mamba2StepWorkspace,
    *,
    a_neg_cache: Any,
    prefix: str = "",
    reset_flag: Any = None,
    out: Any = None,
    stream: Any = None,
    target: str | None = None,
) -> Any:
    """Zero-allocation, ``CUDAGraph``-capturable O(1) GPU Mamba-2 decode step.

    ``a_neg_cache`` is precomputed ``-exp(A_log)`` (FP32 ``[H]``) on CUDA so zero transcendental
    allocations occur inside the captured decode graph.
    """
    p = str(prefix)
    b = int(u_t.shape[0])
    d_inner = cfg.d_inner
    d_conv_ch = cfg.d_conv_ch
    h = cfg.nheads
    p_dim = int(cfg.headdim)
    g_dim = int(cfg.ngroups)
    n_dim = int(cfg.d_state)
    gn = g_dim * n_dim

    decode_rms_norm_gpu(
        u_t, params[f"{p}norm_w"], workspace.h_norm, eps=cfg.rms_norm_eps, stream=stream, target=target
    )
    decode_linear_gpu(workspace.h_norm, params[f"{p}in_proj"], workspace.proj, stream=stream, target=target)
    split_channels_3_gpu(
        workspace.proj,
        workspace.z,
        workspace.xbc,
        workspace.dt,
        d_inner,
        d_conv_ch,
        h,
        stream=stream,
        target=target,
    )
    causal_conv1d_step(
        workspace.xbc,
        params[f"{p}conv_w"],
        state.conv_state,
        params[f"{p}conv_b"],
        silu=True,
        reset_flag=reset_flag,
        out=workspace.xbc_conv,
        target=target,
        stream=stream,
    )
    split_channels_3_gpu(
        workspace.xbc_conv,
        workspace.x,
        workspace.B_ssm,
        workspace.C_ssm,
        d_inner,
        gn,
        gn,
        stream=stream,
        target=target,
    )
    mamba2_ssd_step(
        workspace.x.view(b, h, p_dim),
        workspace.dt.view(b, h),
        a_neg_cache,
        workspace.B_ssm.view(b, g_dim, n_dim),
        workspace.C_ssm.view(b, g_dim, n_dim),
        state.ssm_state,
        D=params[f"{p}D"],
        z=workspace.z.view(b, h, p_dim),
        dt_bias=params[f"{p}dt_bias"],
        dt_softplus=True,
        out=workspace.y_ssd,
        target=target,
        stream=stream,
    )
    decode_linear_gpu(
        workspace.y_ssd.view(b, d_inner),
        params[f"{p}out_proj"],
        workspace.y_proj,
        stream=stream,
        target=target,
    )
    dst = u_t if out is None else out
    decode_res_add_gpu(u_t, workspace.y_proj, dst, stream=stream, target=target)
    return dst
