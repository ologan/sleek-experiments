# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Independent Pure-NumPy ``float64`` Oracle for the Blackwell Video/Image DiT Block.

Verifies every mathematical component independently in IEEE-754 ``float64`` with zero PyTorch
and zero GPU dependencies:
  - ``adaln_zero_norm_f64`` (both ``mode="layer"`` and ``mode="rms"``, with or without norm weight),
  - ``gated_residual_add_f64`` (AdaLN-Zero gated residual skip connection),
  - ``qk_norm_mrope_3d_f64`` (per-head QK-Norm + Qwen3-VL / Wan2.2 3D Interleaved-MRoPE),
  - ``svdquant_lowrank_residual_f64`` & ``svdquant_linear_f64`` (NVFP4 + rank-r BF16 residual),
  - ``gelu_tanh_f64`` (tanh-approximated GELU),
  - ``radial_attention_f64`` (bidirectional sparse attention against ``BlockMask`` or dense mask),
  - ``vsa_select_topk_f64`` (exact tie-broken Top-K CSR block selector matching PTX kernel),
  - ``dit_block_reference_f64`` (full end-to-end Wan2.2 / FLUX.2 DiT block forward oracle).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from sleek.dsl.attention import BlockMask
from sleek.quant import dequantize_w4_groupwise

__all__ = [
    "adaln_zero_norm_f64",
    "dit_block_reference_f64",
    "gated_residual_add_f64",
    "gelu_tanh_f64",
    "qk_norm_mrope_3d_f64",
    "radial_attention_f64",
    "svdquant_linear_f64",
    "svdquant_lowrank_residual_f64",
    "vsa_select_topk_f64",
]


def adaln_zero_norm_f64(
    x: np.ndarray,
    shift: np.ndarray,
    scale: np.ndarray,
    *,
    weight: np.ndarray | None = None,
    mode: str = "layer",
    eps: float = 1e-6,
) -> np.ndarray:
    """Float64 reference for fused AdaLN-Zero normalization + modulation.

    Accepts ``x: [B, N, D]`` (or ``[M, D]`` with ``shift/scale: [B, D]`` where ``M % B == 0``).
    Returns ``y = norm(x) * (weight if given else 1) * (1 + scale) + shift`` in ``float64``.
    """
    xf = np.asarray(x, dtype=np.float64)
    sh = np.asarray(shift, dtype=np.float64)
    sc = np.asarray(scale, dtype=np.float64)
    was_2d = xf.ndim == 2
    if was_2d:
        M, D = xf.shape
        B = sh.shape[0]
        if B <= 0 or (M % B) != 0:
            raise ValueError(f"M={M} not divisible by B={B}")
        x3 = xf.reshape(B, M // B, D)
    elif xf.ndim == 3:
        B, _, D = xf.shape
        x3 = xf
    else:
        raise ValueError(f"Expected 2-D or 3-D x, got {xf.shape}")

    if sh.shape != (B, D) or sc.shape != (B, D):
        raise ValueError(f"shift/scale must have shape ({B}, {D}), got {sh.shape}, {sc.shape}")

    if mode == "layer":
        mean = x3.mean(axis=-1, keepdims=True)
        dx = x3 - mean
        var = (dx * dx).mean(axis=-1, keepdims=True)
        xn = dx / np.sqrt(var + float(eps))
    elif mode == "rms":
        ms = (x3 * x3).mean(axis=-1, keepdims=True)
        xn = x3 / np.sqrt(ms + float(eps))
    else:
        raise ValueError(f"mode must be 'layer' or 'rms', got {mode!r}")

    if weight is not None:
        wf = np.asarray(weight, dtype=np.float64)
        if wf.shape != (D,):
            raise ValueError(f"weight must have shape ({D},), got {wf.shape}")
        xn = xn * wf[None, None, :]

    y3 = xn * (1.0 + sc[:, None, :]) + sh[:, None, :]
    return y3.reshape(xf.shape) if was_2d else y3


def gated_residual_add_f64(
    x: np.ndarray,
    gate: np.ndarray,
    sub: np.ndarray,
) -> np.ndarray:
    """Float64 reference for AdaLN-Zero gated residual ``x + gate * sub``."""
    xf = np.asarray(x, dtype=np.float64)
    sf = np.asarray(sub, dtype=np.float64)
    gf = np.asarray(gate, dtype=np.float64)
    if xf.shape != sf.shape:
        raise ValueError(f"x shape {xf.shape} != sub shape {sf.shape}")
    if xf.ndim == 2:
        M, D = xf.shape
        B = gf.shape[0]
        if B <= 0 or (M % B) != 0:
            raise ValueError(f"M={M} not divisible by B={B}")
        y3 = xf.reshape(B, M // B, D) + gf[:, None, :] * sf.reshape(B, M // B, D)
        return y3.reshape(M, D)
    if xf.ndim == 3:
        return xf + gf[:, None, :] * sf
    raise ValueError(f"Expected 2-D or 3-D x, got {xf.shape}")


def qk_norm_mrope_3d_f64(
    x: np.ndarray,
    weight: np.ndarray,
    positions: np.ndarray,
    axis_map: np.ndarray,
    *,
    cos_table: np.ndarray | None = None,
    sin_table: np.ndarray | None = None,
    theta: float = 10000.0,
    eps: float = 1e-6,
    layout: str = "bhnd",
) -> np.ndarray:
    """Float64 reference for fused per-head QK-Norm + 3D Interleaved-MRoPE.

    Accepts ``x`` in ``[B, H, N, D]`` (``layout="bhnd"``) or ``[B, N, H, D]``
    (``layout="bnhd_to_bhnd"``) and always returns ``float64[B, H, N, D]``.
    """
    xf = np.asarray(x, dtype=np.float64)
    if xf.ndim != 4:
        raise ValueError(f"Expected 4-D x, got {xf.shape}")
    if layout == "bnhd_to_bhnd":
        xf = np.transpose(xf, (0, 2, 1, 3))
    elif layout != "bhnd":
        raise ValueError(f"layout must be 'bhnd' or 'bnhd_to_bhnd', got {layout!r}")

    _B, H, N, D = xf.shape
    if D <= 0 or (D % 2) != 0:
        raise ValueError(f"head_dim D must be positive even, got {D}")
    half_d = D // 2

    wf = np.asarray(weight, dtype=np.float64)
    if wf.shape == (D,):
        w_bcast = wf[None, None, None, :]
    elif wf.shape == (H, D):
        w_bcast = wf[None, :, None, :]
    else:
        raise ValueError(f"weight must have shape ({D},) or ({H}, {D}), got {wf.shape}")

    pos = np.asarray(positions, dtype=np.int64)
    ax = np.asarray(axis_map, dtype=np.int64)
    if pos.shape != (3, N):
        raise ValueError(f"positions must have shape (3, {N}), got {pos.shape}")
    if ax.shape != (half_d,):
        raise ValueError(f"axis_map must have shape ({half_d},), got {ax.shape}")
    if np.any((ax < 0) | (ax > 2)):
        raise ValueError("axis_map entries must be in {0, 1, 2}")

    # Step 1: per-head RMSNorm
    ms = (xf * xf).mean(axis=-1, keepdims=True)
    xn = (xf / np.sqrt(ms + float(eps))) * w_bcast

    # Step 2: 3D Interleaved-MRoPE rotate-half
    # pos_np[n, p] = positions[axis_map[p], n]
    pos_np = pos[ax, :].T  # [N, half_d]
    if cos_table is not None and sin_table is not None:
        ct = np.asarray(cos_table, dtype=np.float64)
        st = np.asarray(sin_table, dtype=np.float64)
        p_idx = np.arange(half_d, dtype=np.int64)[None, :]
        c = ct[pos_np, p_idx]  # [N, half_d]
        s = st[pos_np, p_idx]  # [N, half_d]
    else:
        exponents = np.arange(0, D, 2, dtype=np.float64) / float(D)
        inv_freq = float(theta) ** (-exponents)
        angles = pos_np.astype(np.float64) * inv_freq[None, :]
        c = np.cos(angles)
        s = np.sin(angles)

    x0 = xn[..., :half_d]
    x1 = xn[..., half_d:]
    c4 = c[None, None, :, :]
    s4 = s[None, None, :, :]
    y0 = x0 * c4 - x1 * s4
    y1 = x1 * c4 + x0 * s4
    return np.concatenate([y0, y1], axis=-1)


def svdquant_lowrank_residual_f64(
    x: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    y_quant: np.ndarray,
    *,
    alpha: float = 1.0,
) -> np.ndarray:
    """Float64 reference for fused SVDQuant low-rank residual add ``Y = Y_quant + alpha * (X @ U) @ V``."""
    xf = np.asarray(x, dtype=np.float64)
    uf = np.asarray(u, dtype=np.float64)
    vf = np.asarray(v, dtype=np.float64)
    yqf = np.asarray(y_quant, dtype=np.float64)
    orig_shape = yqf.shape
    x2 = xf.reshape(-1, xf.shape[-1])
    yq2 = yqf.reshape(-1, yqf.shape[-1])
    z = x2 @ uf
    out = yq2 + float(alpha) * (z @ vf)
    return out.reshape(orig_shape)


def svdquant_linear_f64(
    x: np.ndarray,
    w_packed_u8: np.ndarray,
    w_scales: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    group_size: int = 32,
    alpha: float = 1.0,
) -> np.ndarray:
    """Float64 reference for full SVDQuant linear: ``X @ dequant_nvfp4(W).T + alpha * (X @ U) @ V``."""
    xf = np.asarray(x, dtype=np.float64)
    w_dq = dequantize_w4_groupwise(w_packed_u8, w_scales, group_size=int(group_size), fmt="nvfp4")
    x2 = xf.reshape(-1, xf.shape[-1])
    y_q = x2 @ w_dq.T
    y = svdquant_lowrank_residual_f64(x2, u, v, y_q, alpha=alpha)
    return y.reshape(*xf.shape[:-1], w_dq.shape[0])


def gelu_tanh_f64(x: np.ndarray) -> np.ndarray:
    """Float64 reference for tanh-approximated GELU."""
    xf = np.asarray(x, dtype=np.float64)
    k = math.sqrt(2.0 / math.pi)
    return 0.5 * xf * (1.0 + np.tanh(k * (xf + 0.044715 * xf * xf * xf)))


def radial_attention_f64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    block_mask: BlockMask | None = None,
    dense_mask: np.ndarray | None = None,
    scale: float | None = None,
) -> np.ndarray:
    """Exact float64 reference for bidirectional / Radial block-sparse multi-head (or GQA) attention.

    Expects ``q: [B, H_q, T_q, D]``, ``k: [B, H_kv, T_kv, D]``, ``v: [B, H_kv, T_kv, D]``.
    Empty (all-masked) rows deterministically output ``0.0`` (matching Sleek FA4's zero-NaN guarantee).
    """
    qf = np.asarray(q, dtype=np.float64)
    kf = np.asarray(k, dtype=np.float64)
    vf = np.asarray(v, dtype=np.float64)
    B, Hq, Tq, D = qf.shape
    _, Hkv, Tkv, _Dv = vf.shape
    if Hq % Hkv != 0:
        raise ValueError(f"H_q={Hq} must be divisible by H_kv={Hkv}")
    rep = Hq // Hkv
    if rep > 1:
        kf = np.repeat(kf, rep, axis=1)
        vf = np.repeat(vf, rep, axis=1)

    eff_scale = (1.0 / math.sqrt(float(D))) if scale is None else float(scale)
    logits = np.einsum("bhqd,bhkd->bhqk", qf, kf) * eff_scale

    if dense_mask is not None:
        m = np.broadcast_to(np.asarray(dense_mask, dtype=bool), (B, Hq, Tq, Tkv))
    elif block_mask is not None:
        m = block_mask.materialize_dense_mask(batch_size=B, num_heads=Hq)
    else:
        m = np.ones((B, Hq, Tq, Tkv), dtype=bool)

    masked_logits = np.where(m, logits, -np.inf)
    has_any = m.any(axis=-1, keepdims=True)
    safe_logits = np.where(has_any, masked_logits, 0.0)
    row_max = np.max(safe_logits, axis=-1, keepdims=True)
    exps = np.where(m, np.exp(safe_logits - row_max), 0.0)
    denom = np.sum(exps, axis=-1, keepdims=True)
    probs = np.where(has_any & (denom > 0.0), exps / np.where(denom > 0.0, denom, 1.0), 0.0)
    return np.einsum("bhqk,bhkd->bhqd", probs, vf)


def vsa_select_topk_f64(
    block_scores: np.ndarray,
    top_k: int,
    *,
    force_diagonal: bool = True,
    mark_full: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact reference for ``ptx_dit.vsa_select_topk_blocks`` (deterministic tie-break + ascending CSR)."""
    sc = np.asarray(block_scores, dtype=np.float32)
    orig_prefix = sc.shape[:-1]
    nkv = int(sc.shape[-1])
    flat = sc.reshape(-1, nkv)
    num_rows = flat.shape[0]
    eff_k = min(int(top_k), nkv, 256)

    kv_num = np.full((num_rows,), eff_k, dtype=np.int32)
    kv_idx = np.zeros((num_rows, int(top_k)), dtype=np.int32)
    full_bit = np.uint32(0x80000000)

    for r in range(num_rows):
        row = flat[r]
        vals = [float("-inf") if math.isnan(float(v)) else float(v) for v in row]
        chosen: list[int] = []
        diag_k = r % nkv
        if force_diagonal:
            chosen.append(diag_k)
        order = sorted(range(nkv), key=lambda k_i: (-vals[k_i], k_i))
        for k_i in order:
            if len(chosen) >= eff_k:
                break
            if force_diagonal and k_i == diag_k:
                continue
            chosen.append(k_i)
        chosen.sort()
        enc = np.array(chosen, dtype=np.int32)
        if mark_full:
            enc = (enc.astype(np.uint32) | full_bit).view(np.int32)
        kv_idx[r, :eff_k] = enc

    return kv_num.reshape(orig_prefix), kv_idx.reshape(*orig_prefix, int(top_k))


def dit_block_reference_f64(
    *,
    x: np.ndarray,
    shift_msa: np.ndarray,
    scale_msa: np.ndarray,
    gate_msa: np.ndarray,
    shift_mlp: np.ndarray,
    scale_mlp: np.ndarray,
    gate_mlp: np.ndarray,
    positions: np.ndarray,
    axis_map: np.ndarray,
    weights: dict[str, Any],
    num_heads: int,
    head_dim: int,
    num_kv_heads: int | None = None,
    block_mask: BlockMask | None = None,
    dense_mask: np.ndarray | None = None,
    cos_table: np.ndarray | None = None,
    sin_table: np.ndarray | None = None,
    norm_mode: str = "layer",
    norm_eps: float = 1e-6,
    theta: float = 10000.0,
    group_size: int = 32,
) -> dict[str, np.ndarray]:
    """Full independent float64 oracle for one Wan2.2 / FLUX.2 Blackwell DiT block.

    Weights dict expects either dense ``float64`` matrices (``w_q, w_k, w_v, w_o, w_fc1, w_fc2``)
    OR SVDQuant tuples (``(w_packed_u8, w_scales, u, v)``) under ``svd_q, svd_k, svd_v, svd_o,
    svd_fc1, svd_fc2``, plus ``w_q_norm``, ``w_k_norm``, and optional ``w_norm1``, ``w_norm2``.
    """
    xf = np.asarray(x, dtype=np.float64)
    if xf.ndim != 3:
        raise ValueError(f"Expected 3-D x [B, N, D], got {xf.shape}")
    B, N, _D = xf.shape
    H = int(num_heads)
    Hkv = H if num_kv_heads is None else int(num_kv_heads)
    Dh = int(head_dim)

    def _lin(inp: np.ndarray, key: str) -> np.ndarray:
        svd_key = f"svd_{key}"
        if svd_key in weights:
            wp, ws, u, v = weights[svd_key]
            return svdquant_linear_f64(inp, wp, ws, u, v, group_size=group_size)
        w = np.asarray(weights[f"w_{key}"], dtype=np.float64)
        return inp @ w.T

    # Sublayer 1: AdaLN-Zero -> QKV -> QK-Norm + 3D Interleaved-MRoPE -> Radial Attention -> Out -> Gate
    h1 = adaln_zero_norm_f64(
        xf, shift_msa, scale_msa, weight=weights.get("w_norm1"), mode=norm_mode, eps=norm_eps
    )
    q_bnhd = _lin(h1, "q").reshape(B, N, H, Dh)
    k_bnhd = _lin(h1, "k").reshape(B, N, Hkv, Dh)
    v_bhnd = np.transpose(_lin(h1, "v").reshape(B, N, Hkv, Dh), (0, 2, 1, 3))

    q_rot = qk_norm_mrope_3d_f64(
        q_bnhd,
        weights["w_q_norm"],
        positions,
        axis_map,
        cos_table=cos_table,
        sin_table=sin_table,
        theta=theta,
        eps=norm_eps,
        layout="bnhd_to_bhnd",
    )
    k_rot = qk_norm_mrope_3d_f64(
        k_bnhd,
        weights["w_k_norm"],
        positions,
        axis_map,
        cos_table=cos_table,
        sin_table=sin_table,
        theta=theta,
        eps=norm_eps,
        layout="bnhd_to_bhnd",
    )
    attn_bhnd = radial_attention_f64(q_rot, k_rot, v_bhnd, block_mask=block_mask, dense_mask=dense_mask)
    attn_flat = np.transpose(attn_bhnd, (0, 2, 1, 3)).reshape(B, N, H * Dh)
    attn_proj = _lin(attn_flat, "o")
    x_mid = gated_residual_add_f64(xf, gate_msa, attn_proj)

    # Sublayer 2: AdaLN-Zero -> FFN (SVDQuant NVFP4 + GELU) -> Gate
    h2 = adaln_zero_norm_f64(
        x_mid, shift_mlp, scale_mlp, weight=weights.get("w_norm2"), mode=norm_mode, eps=norm_eps
    )
    ffn_up = _lin(h2, "fc1")
    ffn_act = gelu_tanh_f64(ffn_up)
    ffn_down = _lin(ffn_act, "fc2")
    out = gated_residual_add_f64(x_mid, gate_mlp, ffn_down)

    return {
        "h1": h1,
        "q_rot": q_rot,
        "k_rot": k_rot,
        "attn_out": attn_bhnd,
        "x_mid": x_mid,
        "h2": h2,
        "ffn_act": ffn_act,
        "out": out,
    }
