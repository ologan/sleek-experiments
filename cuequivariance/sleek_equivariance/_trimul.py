# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fused AlphaFold2/3 & Boltz-1 Triangle Multiplicative Update (outgoing & incoming, fwd + analytic bwd)."""
from __future__ import annotations

from typing import Any

from sleek.ptx import alloc_like as _alloc_like

from ._common import _add_bf16, _dt_str, _gemm_bf16, _layernorm_bwd, _layernorm_fwd, _raw_stream
from ._ptx_aux import get_eq_aux_kernel
from ._ptx_gemm import get_batched_tc_gemm_kernel

__all__ = ["triangle_multiplicative_update", "triangle_multiplicative_update_backward"]


def triangle_multiplicative_update(
    x: Any,
    *,
    direction: str = "outgoing",
    mask: Any = None,
    norm_in_weight: Any,
    norm_in_bias: Any,
    p_in_weight: Any,
    g_in_weight: Any,
    norm_out_weight: Any,
    norm_out_bias: Any,
    p_out_weight: Any,
    g_out_weight: Any,
    eps: float = 1e-5,
    return_saved: bool = False,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Fused AlphaFold2/3 & Boltz-1 Triangle Multiplicative Update on Blackwell (BF16).

    Fuses ``LayerNorm_in`` + ``sigmoid(g_in) * p_in * mask`` + ``(B,N,N,C)->(B,C,N,N)`` pack,
    runs a single-launch Blackwell Tensor Core batched GEMM writing directly to ``(B, N, N, C)``,
    and applies fused ``LayerNorm_out`` + ``p_out`` + ``sigmoid(g_out)`` gating.
    """
    if direction not in ("outgoing", "incoming"):
        raise ValueError(f"direction must be 'outgoing' or 'incoming', got {direction!r}")
    b_dim, n, n2, c_in = (int(v) for v in x.shape)
    if n != n2:
        raise ValueError(f"Expected square pair tensor [B, N, N, C], got {tuple(x.shape)}")
    c_hid = int(p_in_weight.shape[0]) // 2
    c_out = int(p_out_weight.shape[0])
    bnn = b_dim * n * n
    raw_s = _raw_stream(x, stream)

    x_2d = x.reshape((bnn, c_in))
    x_norm, mu_in, rstd_in = _layernorm_fwd(x_2d, norm_in_weight, norm_in_bias, eps, target=target, stream=stream)
    p_in = _gemm_bf16(x_norm, p_in_weight, trans_a=False, trans_b=True, target=target, stream=stream)
    g_in = _gemm_bf16(x_norm, g_in_weight, trans_a=False, trans_b=True, target=target, stream=stream)

    a_bc = _alloc_like(x, (b_dim, c_hid, n, n), "bfloat16")
    b_bc = _alloc_like(x, (b_dim, c_hid, n, n), "bfloat16")
    has_mask = mask is not None
    mask_dt = _dt_str(mask) if has_mask else ""
    nk_pack = get_eq_aux_kernel(target, "trimul_pack", has_mask, mask_dt)
    pack_args: list[tuple[str, Any]] = [("u64", int(p_in.data_ptr())), ("u64", int(g_in.data_ptr()))]
    if has_mask:
        pack_args.append(("u64", int(mask.data_ptr())))
    pack_args.extend(
        [
            ("u64", int(a_bc.data_ptr())),
            ("u64", int(b_bc.data_ptr())),
            ("u32", b_dim),
            ("u32", n * n),
            ("u32", c_hid),
        ]
    )
    nk_pack.launch(((bnn * c_hid + 255) // 256, 1, 1), (256, 1, 1), pack_args, stream=raw_s)

    z_bnnc = _alloc_like(x, (b_dim, n, n, c_hid), "bfloat16")
    trans_a = direction == "incoming"
    trans_b = direction == "outgoing"
    nk_btc = get_batched_tc_gemm_kernel(target, trans_a, trans_b, "bcnn", "bcnn", "bnnc")
    tiles_n = (n + 31) // 32
    nk_btc.launch(
        (tiles_n, tiles_n, b_dim * c_hid),
        (128, 1, 1),
        [
            ("u64", int(a_bc.data_ptr())),
            ("u64", int(b_bc.data_ptr())),
            ("u64", int(z_bnnc.data_ptr())),
            ("u32", b_dim),
            ("u32", c_hid),
            ("u32", n),
        ],
        stream=raw_s,
    )

    z_2d = z_bnnc.reshape((bnn, c_hid))
    z_norm, mu_out, rstd_out = _layernorm_fwd(z_2d, norm_out_weight, norm_out_bias, eps, target=target, stream=stream)
    y_lin = _gemm_bf16(z_norm, p_out_weight, trans_a=False, trans_b=True, target=target, stream=stream)
    g_out = _gemm_bf16(x_norm, g_out_weight, trans_a=False, trans_b=True, target=target, stream=stream)
    y_2d = _alloc_like(x, (bnn, c_out), "bfloat16")
    nk_sm = get_eq_aux_kernel(target, "sigmul", False)
    nk_sm.launch(
        ((bnn * c_out + 255) // 256, 1, 1),
        (256, 1, 1),
        [
            ("u64", int(y_lin.data_ptr())),
            ("u64", int(g_out.data_ptr())),
            ("u64", int(y_2d.data_ptr())),
            ("u32", bnn * c_out),
        ],
        stream=raw_s,
    )
    y = y_2d.reshape((b_dim, n, n, c_out))
    if not return_saved:
        return y
    saved = {
        "x_norm": x_norm,
        "mu_in": mu_in,
        "rstd_in": rstd_in,
        "p_in": p_in,
        "g_in": g_in,
        "a_bc": a_bc,
        "b_bc": b_bc,
        "z_bnnc": z_bnnc,
        "z_norm": z_norm,
        "mu_out": mu_out,
        "rstd_out": rstd_out,
        "y_lin": y_lin,
        "g_out": g_out,
    }
    return y, saved


def triangle_multiplicative_update_backward(
    dy: Any,
    x: Any,
    saved: dict[str, Any],
    *,
    direction: str = "outgoing",
    mask: Any = None,
    norm_in_weight: Any,
    p_in_weight: Any,
    g_in_weight: Any,
    norm_out_weight: Any,
    p_out_weight: Any,
    g_out_weight: Any,
    target: str | None = None,
    stream: Any = None,
) -> dict[str, Any]:
    """Full analytic backward for ``triangle_multiplicative_update`` (bit-deterministic, zero-spill)."""
    b_dim, n, _, c_in = (int(v) for v in x.shape)
    c_hid = int(p_in_weight.shape[0]) // 2
    c_out = int(p_out_weight.shape[0])
    bnn = b_dim * n * n
    raw_s = _raw_stream(x, stream)

    dy_2d = dy.reshape((bnn, c_out))
    dy_lin = _alloc_like(x, (bnn, c_out), "bfloat16")
    dg_out = _alloc_like(x, (bnn, c_out), "bfloat16")
    nk_smb = get_eq_aux_kernel(target, "sigmul", True)
    nk_smb.launch(
        ((bnn * c_out + 255) // 256, 1, 1),
        (256, 1, 1),
        [
            ("u64", int(saved["y_lin"].data_ptr())),
            ("u64", int(saved["g_out"].data_ptr())),
            ("u64", int(dy_2d.data_ptr())),
            ("u64", int(dy_lin.data_ptr())),
            ("u64", int(dg_out.data_ptr())),
            ("u32", bnn * c_out),
        ],
        stream=raw_s,
    )

    dz_norm = _gemm_bf16(dy_lin, p_out_weight, trans_a=False, trans_b=False, target=target, stream=stream)
    dp_out_w = _gemm_bf16(dy_lin, saved["z_norm"], trans_a=True, trans_b=False, target=target, stream=stream)
    dx_norm_gout = _gemm_bf16(dg_out, g_out_weight, trans_a=False, trans_b=False, target=target, stream=stream)
    dg_out_w = _gemm_bf16(dg_out, saved["x_norm"], trans_a=True, trans_b=False, target=target, stream=stream)

    dz_2d, dnorm_out_w, dnorm_out_b = _layernorm_bwd(
        saved["z_bnnc"].reshape((bnn, c_hid)),
        norm_out_weight,
        dz_norm,
        saved["mu_out"],
        saved["rstd_out"],
        target=target,
        stream=stream,
    )

    da_bnnc = _alloc_like(x, (b_dim, n, n, c_hid), "bfloat16")
    db_bnnc = _alloc_like(x, (b_dim, n, n, c_hid), "bfloat16")
    tiles_n = (n + 31) // 32
    if direction == "outgoing":
        nk_da = get_batched_tc_gemm_kernel(target, False, False, "bnnc", "bcnn", "bnnc")
        nk_db = get_batched_tc_gemm_kernel(target, True, False, "bnnc", "bcnn", "bnnc")
        nk_da.launch(
            (tiles_n, tiles_n, b_dim * c_hid),
            (128, 1, 1),
            [
                ("u64", int(dz_2d.data_ptr())),
                ("u64", int(saved["b_bc"].data_ptr())),
                ("u64", int(da_bnnc.data_ptr())),
                ("u32", b_dim),
                ("u32", c_hid),
                ("u32", n),
            ],
            stream=raw_s,
        )
        nk_db.launch(
            (tiles_n, tiles_n, b_dim * c_hid),
            (128, 1, 1),
            [
                ("u64", int(dz_2d.data_ptr())),
                ("u64", int(saved["a_bc"].data_ptr())),
                ("u64", int(db_bnnc.data_ptr())),
                ("u32", b_dim),
                ("u32", c_hid),
                ("u32", n),
            ],
            stream=raw_s,
        )
    else:
        nk_da = get_batched_tc_gemm_kernel(target, False, True, "bcnn", "bnnc", "bnnc")
        nk_db = get_batched_tc_gemm_kernel(target, False, False, "bcnn", "bnnc", "bnnc")
        nk_da.launch(
            (tiles_n, tiles_n, b_dim * c_hid),
            (128, 1, 1),
            [
                ("u64", int(saved["b_bc"].data_ptr())),
                ("u64", int(dz_2d.data_ptr())),
                ("u64", int(da_bnnc.data_ptr())),
                ("u32", b_dim),
                ("u32", c_hid),
                ("u32", n),
            ],
            stream=raw_s,
        )
        nk_db.launch(
            (tiles_n, tiles_n, b_dim * c_hid),
            (128, 1, 1),
            [
                ("u64", int(saved["a_bc"].data_ptr())),
                ("u64", int(dz_2d.data_ptr())),
                ("u64", int(db_bnnc.data_ptr())),
                ("u32", b_dim),
                ("u32", c_hid),
                ("u32", n),
            ],
            stream=raw_s,
        )

    dp_in = _alloc_like(x, (bnn, 2 * c_hid), "bfloat16")
    dg_in = _alloc_like(x, (bnn, 2 * c_hid), "bfloat16")
    has_mask = mask is not None
    mask_dt = _dt_str(mask) if has_mask else ""
    nk_gb = get_eq_aux_kernel(target, "trimul_bwd", has_mask, mask_dt)
    gb_args: list[tuple[str, Any]] = [
        ("u64", int(saved["p_in"].data_ptr())),
        ("u64", int(saved["g_in"].data_ptr())),
    ]
    if has_mask:
        gb_args.append(("u64", int(mask.data_ptr())))
    gb_args.extend(
        [
            ("u64", int(da_bnnc.data_ptr())),
            ("u64", int(db_bnnc.data_ptr())),
            ("u64", int(dp_in.data_ptr())),
            ("u64", int(dg_in.data_ptr())),
            ("u32", bnn),
            ("u32", c_hid),
        ]
    )
    nk_gb.launch(((bnn * c_hid + 255) // 256, 1, 1), (256, 1, 1), gb_args, stream=raw_s)

    dx_norm_p = _gemm_bf16(dp_in, p_in_weight, trans_a=False, trans_b=False, target=target, stream=stream)
    dp_in_w = _gemm_bf16(dp_in, saved["x_norm"], trans_a=True, trans_b=False, target=target, stream=stream)
    dx_norm_g = _gemm_bf16(dg_in, g_in_weight, trans_a=False, trans_b=False, target=target, stream=stream)
    dg_in_w = _gemm_bf16(dg_in, saved["x_norm"], trans_a=True, trans_b=False, target=target, stream=stream)

    dx_norm = _add_bf16(
        _add_bf16(dx_norm_gout, dx_norm_p, target=target, stream=stream),
        dx_norm_g,
        target=target,
        stream=stream,
    )
    dx_2d, dnorm_in_w, dnorm_in_b = _layernorm_bwd(
        x.reshape((bnn, c_in)),
        norm_in_weight,
        dx_norm,
        saved["mu_in"],
        saved["rstd_in"],
        target=target,
        stream=stream,
    )
    return {
        "dx": dx_2d.reshape((b_dim, n, n, c_in)),
        "d_norm_in_weight": dnorm_in_w,
        "d_norm_in_bias": dnorm_in_b,
        "d_p_in_weight": dp_in_w,
        "d_g_in_weight": dg_in_w,
        "d_norm_out_weight": dnorm_out_w,
        "d_norm_out_bias": dnorm_out_b,
        "d_p_out_weight": dp_out_w,
        "d_g_out_weight": dg_out_w,
    }
