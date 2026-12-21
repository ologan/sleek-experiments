# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""AlphaFold3 / Boltz-1 Attention with Pair Bias (zero-copy 5-D ``M``-replica broadcast, fwd + bwd)."""
from __future__ import annotations

from typing import Any

from sleek.ptx import alloc_like as _alloc_like

from ._common import (
    _add_bf16,
    _colsum_bias,
    _dt_str,
    _gemm_bf16,
    _get_compiled_apb_attention,
    _norm_bwd_kind,
    _norm_fwd_kind,
    _raw_stream,
    _stream_handle,
)
from ._ptx_aux import get_eq_aux_kernel

__all__ = ["attention_pair_bias", "attention_pair_bias_backward"]


def attention_pair_bias(
    s: Any,
    z: Any,
    *,
    num_heads: int,
    w_q: Any,
    w_k: Any,
    w_v: Any,
    w_g: Any,
    w_o: Any,
    w_z: Any = None,
    b_q: Any = None,
    b_k: Any = None,
    b_v: Any = None,
    b_z: Any = None,
    b_g: Any = None,
    b_o: Any = None,
    mask: Any = None,
    norm_s_weight: Any = None,
    norm_s_bias: Any = None,
    norm_z_weight: Any = None,
    norm_z_bias: Any = None,
    norm_kind: str = "layer_norm",
    eps: float = 1e-5,
    return_z_proj: bool = False,
    is_cached_z_proj: bool = False,
    need_z_grad: bool = False,
    return_saved: bool = False,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """AlphaFold3 / Boltz-1 Attention with Pair Bias using zero-copy 5-D ``M``-replica ``score_bias`` broadcast.

    Accepts ``s: [B, M, N, D_s]`` (or ``[B, N, D_s]`` for ``M=1``) and ``z: [B, N, N, D_z]`` (or cached
    ``z_proj: [B, H, N, N]`` when ``is_cached_z_proj=True``). Shares one unexpanded ``[B, 1, H, N, N]``
    pair bias tensor across all ``M`` diffusion replicas — cutting pair-bias VRAM by ``M``x!
    """
    s_shape = tuple(int(v) for v in s.shape)
    is_3d = len(s_shape) == 3
    if is_3d:
        b_dim, n, d_s = s_shape
        m_rep = 1
    elif len(s_shape) == 4:
        b_dim, m_rep, n, d_s = s_shape
    else:
        raise ValueError(f"attention_pair_bias expects s of shape [B, N, D_s] or [B, M, N, D_s], got {s_shape}")

    h = int(num_heads)
    hd = int(w_q.shape[0])
    if hd % h != 0:
        raise ValueError(f"w_q out dim {hd} not divisible by num_heads={h}")
    d_head = hd // h
    if d_head not in (64, 128):
        raise ValueError(f"attention_pair_bias supports head_dim in {{64, 128}}, got {d_head}")

    bm = b_dim * m_rep
    bmn = bm * n
    raw_s = _raw_stream(s, stream)
    sh = _stream_handle(s, stream)
    s_2d = s.reshape((bmn, d_s))
    if norm_s_weight is not None:
        s_in, mu_s, rs_s = _norm_fwd_kind(
            s_2d, norm_s_weight, norm_s_bias, norm_kind=norm_kind, eps=eps, target=target, stream=stream
        )
    else:
        s_in, mu_s, rs_s = s_2d, None, None

    q_lin = _gemm_bf16(s_in, w_q, trans_a=False, trans_b=True, bias=b_q, target=target, stream=stream)
    k_lin = _gemm_bf16(s_in, w_k, trans_a=False, trans_b=True, bias=b_k, target=target, stream=stream)
    v_lin = _gemm_bf16(s_in, w_v, trans_a=False, trans_b=True, bias=b_v, target=target, stream=stream)
    g_lin = _gemm_bf16(s_in, w_g, trans_a=False, trans_b=True, bias=b_g, target=target, stream=stream)

    nk_to = get_eq_aux_kernel(target, "trans_bhtd", True)
    q_4d = _alloc_like(s, (bm, h, n, d_head), "bfloat16")
    k_4d = _alloc_like(s, (bm, h, n, d_head), "bfloat16")
    v_4d = _alloc_like(s, (bm, h, n, d_head), "bfloat16")
    tot_q = bm * h * n * d_head
    for src, dst in ((q_lin, q_4d), (k_lin, k_4d), (v_lin, v_4d)):
        nk_to.launch(
            ((tot_q + 255) // 256, 1, 1),
            (256, 1, 1),
            [("u64", int(src.data_ptr())), ("u64", int(dst.data_ptr())), ("u32", bm), ("u32", h), ("u32", n), ("u32", d_head)],
            stream=raw_s,
        )

    z_norm, mu_z, rs_z = None, None, None
    if is_cached_z_proj:
        z_proj_4d = z
        if _dt_str(z_proj_4d) != "float32":
            z_f32 = _alloc_like(z, (b_dim, h, n, n), "float32")
            nk_c = get_eq_aux_kernel(target, "cast", True)
            nk_c.launch(
                ((b_dim * h * n * n + 255) // 256, 1, 1),
                (256, 1, 1),
                [("u64", int(z_proj_4d.data_ptr())), ("u64", int(z_f32.data_ptr())), ("u32", b_dim * h * n * n)],
                stream=raw_s,
            )
            z_proj_4d = z_f32
    else:
        if w_z is None:
            raise ValueError("attention_pair_bias requires w_z when is_cached_z_proj=False")
        d_z = int(z.shape[-1])
        z_2d = z.reshape((b_dim * n * n, d_z))
        if norm_z_weight is not None:
            z_norm, mu_z, rs_z = _norm_fwd_kind(
                z_2d, norm_z_weight, norm_z_bias, norm_kind=norm_kind, eps=eps, target=target, stream=stream
            )
        else:
            z_norm = z_2d
        z_bnnh = _gemm_bf16(
            z_norm, w_z, trans_a=False, trans_b=True, dt_out="float32", bias=b_z, target=target, stream=stream
        )
        z_proj_4d = _alloc_like(s, (b_dim, h, n, n), "float32")
        nk_zt = get_eq_aux_kernel(target, "ztrans", True, "float32")
        nk_zt.launch(
            ((b_dim * h * n * n + 255) // 256, 1, 1),
            (256, 1, 1),
            [("u64", int(z_bnnh.data_ptr())), ("u64", int(z_proj_4d.data_ptr())), ("u32", b_dim), ("u32", n * n), ("u32", h)],
            stream=raw_s,
        )

    z_bias_5d = z_proj_4d.reshape((b_dim, 1, h, n, n))
    km_2d = mask.reshape((bm, n)) if mask is not None else None
    ca = _get_compiled_apb_attention(
        head_dim=d_head,
        key_mask=(km_2d is not None),
        score_bias_grad=bool(need_z_grad or return_saved),
        target=target,
    )
    o_4d, lse = ca(q_4d, k_4d, v_4d, score_bias=z_bias_5d, key_mask=km_2d, return_lse=True, stream=sh)

    o_bthd = _alloc_like(s, (bmn, hd), "bfloat16")
    nk_from = get_eq_aux_kernel(target, "trans_bhtd", False)
    nk_from.launch(
        ((tot_q + 255) // 256, 1, 1),
        (256, 1, 1),
        [("u64", int(o_4d.data_ptr())), ("u64", int(o_bthd.data_ptr())), ("u32", bm), ("u32", h), ("u32", n), ("u32", d_head)],
        stream=raw_s,
    )
    gated = _alloc_like(s, (bmn, hd), "bfloat16")
    nk_sm = get_eq_aux_kernel(target, "sigmul", False)
    nk_sm.launch(
        ((bmn * hd + 255) // 256, 1, 1),
        (256, 1, 1),
        [("u64", int(o_bthd.data_ptr())), ("u64", int(g_lin.data_ptr())), ("u64", int(gated.data_ptr())), ("u32", bmn * hd)],
        stream=raw_s,
    )
    out_2d = _gemm_bf16(gated, w_o, trans_a=False, trans_b=True, bias=b_o, target=target, stream=stream)
    out = out_2d.reshape(s_shape)

    if return_saved:
        saved = {
            "ca": ca,
            "s_in": s_in,
            "mu_s": mu_s,
            "rs_s": rs_s,
            "q_4d": q_4d,
            "k_4d": k_4d,
            "v_4d": v_4d,
            "o_4d": o_4d,
            "lse": lse,
            "o_bthd": o_bthd,
            "g_lin": g_lin,
            "gated": gated,
            "z_norm": z_norm,
            "mu_z": mu_z,
            "rs_z": rs_z,
            "z_bias_5d": z_bias_5d,
            "z_proj_4d": z_proj_4d,
            "km_2d": km_2d,
            "is_3d": is_3d,
            "dims": (b_dim, m_rep, n, d_s, h, d_head),
        }
        return (out, z_proj_4d, saved) if return_z_proj else (out, saved)
    return (out, z_proj_4d) if return_z_proj else out


def attention_pair_bias_backward(
    dout: Any,
    s: Any,
    z: Any,
    saved: dict[str, Any],
    *,
    w_q: Any,
    w_k: Any,
    w_v: Any,
    w_g: Any,
    w_o: Any,
    w_z: Any = None,
    has_b_q: bool = False,
    has_b_k: bool = False,
    has_b_v: bool = False,
    has_b_z: bool = False,
    has_b_g: bool = False,
    has_b_o: bool = False,
    norm_s_weight: Any = None,
    norm_z_weight: Any = None,
    norm_kind: str = "layer_norm",
    is_cached_z_proj: bool = False,
    target: str | None = None,
    stream: Any = None,
) -> dict[str, Any]:
    """Full analytic backward for ``attention_pair_bias`` with fused FP32 ``dBias`` across ``M`` replicas."""
    b_dim, m_rep, n, d_s, h, d_head = saved["dims"]
    bm = b_dim * m_rep
    bmn = bm * n
    hd = h * d_head
    raw_s = _raw_stream(s, stream)
    sh = _stream_handle(s, stream)

    dout_2d = dout.reshape((bmn, d_s))
    dgated = _gemm_bf16(dout_2d, w_o, trans_a=False, trans_b=False, target=target, stream=stream)
    dw_o = _gemm_bf16(dout_2d, saved["gated"], trans_a=True, trans_b=False, target=target, stream=stream)
    db_o = _colsum_bias(dout_2d, "bfloat16", target=target, stream=stream) if has_b_o else None

    do_bthd = _alloc_like(s, (bmn, hd), "bfloat16")
    dg_lin = _alloc_like(s, (bmn, hd), "bfloat16")
    nk_smb = get_eq_aux_kernel(target, "sigmul", True)
    nk_smb.launch(
        ((bmn * hd + 255) // 256, 1, 1),
        (256, 1, 1),
        [
            ("u64", int(saved["o_bthd"].data_ptr())),
            ("u64", int(saved["g_lin"].data_ptr())),
            ("u64", int(dgated.data_ptr())),
            ("u64", int(do_bthd.data_ptr())),
            ("u64", int(dg_lin.data_ptr())),
            ("u32", bmn * hd),
        ],
        stream=raw_s,
    )

    do_4d = _alloc_like(s, (bm, h, n, d_head), "bfloat16")
    nk_to = get_eq_aux_kernel(target, "trans_bhtd", True)
    nk_to.launch(
        ((bm * hd * n + 255) // 256, 1, 1),
        (256, 1, 1),
        [("u64", int(do_bthd.data_ptr())), ("u64", int(do_4d.data_ptr())), ("u32", bm), ("u32", h), ("u32", n), ("u32", d_head)],
        stream=raw_s,
    )

    dq_4d, dk_4d, dv_4d, dsb_5d = saved["ca"].backward(
        saved["q_4d"],
        saved["k_4d"],
        saved["v_4d"],
        saved["o_4d"],
        saved["lse"],
        do_4d,
        score_bias=saved["z_bias_5d"],
        key_mask=saved["km_2d"],
        return_d_score_bias=True,
        stream=sh,
    )

    nk_from = get_eq_aux_kernel(target, "trans_bhtd", False)
    dq_lin = _alloc_like(s, (bmn, hd), "bfloat16")
    dk_lin = _alloc_like(s, (bmn, hd), "bfloat16")
    dv_lin = _alloc_like(s, (bmn, hd), "bfloat16")
    for src, dst in ((dq_4d, dq_lin), (dk_4d, dk_lin), (dv_4d, dv_lin)):
        nk_from.launch(
            ((bm * hd * n + 255) // 256, 1, 1),
            (256, 1, 1),
            [("u64", int(src.data_ptr())), ("u64", int(dst.data_ptr())), ("u32", bm), ("u32", h), ("u32", n), ("u32", d_head)],
            stream=raw_s,
        )

    s_in = saved["s_in"]
    dw_q = _gemm_bf16(dq_lin, s_in, trans_a=True, trans_b=False, target=target, stream=stream)
    dw_k = _gemm_bf16(dk_lin, s_in, trans_a=True, trans_b=False, target=target, stream=stream)
    dw_v = _gemm_bf16(dv_lin, s_in, trans_a=True, trans_b=False, target=target, stream=stream)
    dw_g = _gemm_bf16(dg_lin, s_in, trans_a=True, trans_b=False, target=target, stream=stream)
    db_q = _colsum_bias(dq_lin, "bfloat16", target=target, stream=stream) if has_b_q else None
    db_k = _colsum_bias(dk_lin, "bfloat16", target=target, stream=stream) if has_b_k else None
    db_v = _colsum_bias(dv_lin, "bfloat16", target=target, stream=stream) if has_b_v else None
    db_g = _colsum_bias(dg_lin, "bfloat16", target=target, stream=stream) if has_b_g else None

    ds_q = _gemm_bf16(dq_lin, w_q, trans_a=False, trans_b=False, target=target, stream=stream)
    ds_k = _gemm_bf16(dk_lin, w_k, trans_a=False, trans_b=False, target=target, stream=stream)
    ds_v = _gemm_bf16(dv_lin, w_v, trans_a=False, trans_b=False, target=target, stream=stream)
    ds_g = _gemm_bf16(dg_lin, w_g, trans_a=False, trans_b=False, target=target, stream=stream)
    ds_in = _add_bf16(
        _add_bf16(ds_q, ds_k, target=target, stream=stream),
        _add_bf16(ds_v, ds_g, target=target, stream=stream),
        target=target,
        stream=stream,
    )
    if norm_s_weight is not None:
        ds_2d, dnorm_s_w, dnorm_s_b = _norm_bwd_kind(
            s.reshape((bmn, d_s)),
            norm_s_weight,
            ds_in,
            saved["mu_s"],
            saved["rs_s"],
            norm_kind=norm_kind,
            target=target,
            stream=stream,
        )
    else:
        ds_2d, dnorm_s_w, dnorm_s_b = ds_in, None, None

    dsb_4d = dsb_5d.reshape((b_dim, h, n, n))
    dw_z, db_z, dnorm_z_w, dnorm_z_b = None, None, None, None
    if is_cached_z_proj:
        dz_out = dsb_4d
    else:
        d_z = int(z.shape[-1])
        dz_bnnh_f32 = _alloc_like(s, (b_dim * n * n, h), "float32")
        nk_zfr = get_eq_aux_kernel(target, "ztrans", False, "float32")
        nk_zfr.launch(
            ((b_dim * h * n * n + 255) // 256, 1, 1),
            (256, 1, 1),
            [("u64", int(dsb_4d.data_ptr())), ("u64", int(dz_bnnh_f32.data_ptr())), ("u32", b_dim), ("u32", n * n), ("u32", h)],
            stream=raw_s,
        )
        dz_bnnh_bf16 = _alloc_like(s, (b_dim * n * n, h), "bfloat16")
        nk_c = get_eq_aux_kernel(target, "cast", False)
        nk_c.launch(
            ((b_dim * h * n * n + 255) // 256, 1, 1),
            (256, 1, 1),
            [("u64", int(dz_bnnh_f32.data_ptr())), ("u64", int(dz_bnnh_bf16.data_ptr())), ("u32", b_dim * h * n * n)],
            stream=raw_s,
        )
        dw_z = _gemm_bf16(dz_bnnh_bf16, saved["z_norm"], trans_a=True, trans_b=False, target=target, stream=stream)
        db_z = _colsum_bias(dz_bnnh_f32, "bfloat16", target=target, stream=stream) if has_b_z else None
        dz_norm = _gemm_bf16(dz_bnnh_bf16, w_z, trans_a=False, trans_b=False, target=target, stream=stream)
        if norm_z_weight is not None:
            dz_2d, dnorm_z_w, dnorm_z_b = _norm_bwd_kind(
                z.reshape((b_dim * n * n, d_z)),
                norm_z_weight,
                dz_norm,
                saved["mu_z"],
                saved["rs_z"],
                norm_kind=norm_kind,
                target=target,
                stream=stream,
            )
        else:
            dz_2d = dz_norm
        dz_out = dz_2d.reshape((b_dim, n, n, d_z))

    return {
        "ds": ds_2d.reshape(tuple(int(v) for v in s.shape)),
        "dz": dz_out,
        "d_w_q": dw_q,
        "d_w_k": dw_k,
        "d_w_v": dw_v,
        "d_w_z": dw_z,
        "d_w_g": dw_g,
        "d_w_o": dw_o,
        "d_b_q": db_q,
        "d_b_k": db_k,
        "d_b_v": db_v,
        "d_b_z": db_z,
        "d_b_g": db_g,
        "d_b_o": db_o,
        "d_norm_s_weight": dnorm_s_w,
        "d_norm_s_bias": dnorm_s_b,
        "d_norm_z_weight": dnorm_z_w,
        "d_norm_z_bias": dnorm_z_b,
    }
