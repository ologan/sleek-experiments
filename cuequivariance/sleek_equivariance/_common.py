# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared runtime helpers for ``sleek_equivariance`` (zero PyTorch, strictly public ``sleek`` APIs).

Centralizes dtype normalization, target/stream resolution via ``sleek.ptx``, Blackwell
Tensor Core BF16 GEMM dispatch, cached ``AttentionVariant`` compilation via ``sleek.compile``,
fused LayerNorm / RMSNorm forward & backward, and elementwise aux ops.
"""

import math
import threading
from typing import Any

import sleek
from sleek.ptx import alloc_like as _alloc_like, dtype_name as _ptx_dtype_name, resolve_stream, resolve_target

from ._ptx_aux import get_eq_aux_kernel

_NORM_BWD_MAX_CTAS = 64
_GEMM_CACHE: dict[tuple[str, str, str, str, str | None], Any] = {}
_GEMM_CACHE_LOCK = threading.RLock()
_ATTN_CACHE: dict[tuple[int, bool, bool, str], Any] = {}
_ATTN_CACHE_LOCK = threading.RLock()


def _resolve_eq_target(target: str | None) -> str:
    return str(resolve_target(target, fallback="sm_100f") or "sm_100f")


def _get_compiled_apb_attention(
    *,
    head_dim: int,
    key_mask: bool,
    score_bias_grad: bool,
    target: str | None = None,
):
    """Thread-safe process cache over public ``sleek.compile(AttentionVariant(...))``."""
    tgt = _resolve_eq_target(target)
    key = (int(head_dim), bool(key_mask), bool(score_bias_grad), tgt)
    hit = _ATTN_CACHE.get(key)
    if hit is not None:
        return hit
    with _ATTN_CACHE_LOCK:
        hit = _ATTN_CACHE.get(key)
        if hit is not None:
            return hit
        from sleek.dsl.attention import AttentionVariant

        var = AttentionVariant(
            head_dim=int(head_dim),
            causal=False,
            batched=True,
            key_mask=bool(key_mask),
            score_bias=True,
            score_bias_grad=bool(score_bias_grad),
        )
        ca = sleek.compile(var, target=tgt)
        _ATTN_CACHE[key] = ca
        return ca


def _dt_str(t: Any) -> str:
    name = _ptx_dtype_name(t)
    if name == "bool":
        return "uint8"
    if name in ("bfloat16", "float32", "float16", "uint8", "int32", "int64"):
        return name
    raise TypeError(f"Unsupported tensor dtype: {getattr(t, 'dtype', t)!r}")


def _raw_stream(ref: Any, stream: Any = None):
    return resolve_stream(ref=ref, stream=stream)


def _stream_handle(ref: Any, stream: Any = None) -> int | None:
    if stream is not None:
        cs = getattr(stream, "cuda_stream", None)
        return int(cs) if cs is not None else int(stream)
    eff = resolve_stream(ref=ref, stream=None)
    return None if eff is None else int(eff.cuda_stream)


def _get_bf16_gemm(
    target: str,
    dt_out: str,
    a_major: str,
    b_major: str,
    m: int,
    n: int,
    k: int,
    dt_bias: str | None = None,
):
    key = (target, a_major, b_major, dt_out, dt_bias)
    hit = _GEMM_CACHE.get(key)
    if hit is not None:
        return hit
    with _GEMM_CACHE_LOCK:
        hit = _GEMM_CACHE.get(key)
        if hit is not None:
            return hit
        from sleek.dsl import BF16, F32, dims, dt, f32, kernel, round_to

        M, N, K = dims(M=m, N=n, K=k)
        TA = BF16[M, K] if a_major == "K" else BF16[M, K].major(M)
        TB = BF16[N, K] if b_major == "K" else BF16[N, K].major(N)

        if dt_bias is not None:
            TBIAS = BF16 if dt_bias == "bfloat16" else F32

            @kernel(name=f"ag_gemm_eq_{a_major}{b_major}_bias_{dt_bias}_{dt_out}")
            def fn_b(a: TA, b: TB, bias: TBIAS[N]):
                acc = a @ b.T + f32(bias)
                if dt_out == "bfloat16":
                    return {"c": BF16(round_to(acc, dt.bf16))}
                return {"c": F32(acc)}

            prog = fn_b
        else:

            @kernel(name=f"ag_gemm_eq_{a_major}{b_major}_{dt_out}")
            def fn(a: TA, b: TB):
                acc = a @ b.T
                if dt_out == "bfloat16":
                    return {"c": BF16(round_to(acc, dt.bf16))}
                return {"c": F32(acc)}

            prog = fn

        compiled = sleek.compile(prog, target=target, allow_spill=False)
        _GEMM_CACHE[key] = compiled
        return compiled


def _gemm_bf16(
    a: Any,
    b: Any,
    *,
    trans_a: bool = False,
    trans_b: bool = True,
    dt_out: str = "bfloat16",
    bias: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Compute ``op(A) @ op(B) [+ bias]`` using Sleek's Blackwell Tensor Core GEMM (or zero-spill small GEMM)."""
    tgt = _resolve_eq_target(target)
    m = int(a.shape[1] if trans_a else a.shape[0])
    k = int(a.shape[0] if trans_a else a.shape[1])
    n = int(b.shape[0] if trans_b else b.shape[1])
    out = _alloc_like(a, (m, n), dt_out)
    use_tc = (
        m >= 16
        and n >= 16
        and k >= 16
        and (n % 8) == 0
        and (k % 8) == 0
        and (m % 8) == 0
        and (bias is None or _dt_str(bias) in ("bfloat16", "float32"))
    )
    if use_tc:
        a_major = "M" if trans_a else "K"
        b_major = "K" if trans_b else "N"
        dt_b = _dt_str(bias) if bias is not None else None
        k_g = _get_bf16_gemm(tgt, dt_out, a_major, b_major, m, n, k, dt_bias=dt_b)
        a_in = a.transpose(0, 1) if trans_a else a
        b_in = b if trans_b else b.transpose(0, 1)
        sh = _stream_handle(a, stream)
        if bias is not None:
            k_g(a=a_in, b=b_in, bias=bias, c=out, stream=sh)
        else:
            k_g(a=a_in, b=b_in, c=out, stream=sh)
        return out

    if trans_a and not trans_b and bias is None and (m * n) <= 4096 and k >= 512:
        nk = get_eq_aux_kernel(tgt, "gemm_kred", dt_out)
        nk.launch(
            (m * n, 1, 1),
            (256, 1, 1),
            [
                ("u64", int(a.data_ptr())),
                ("u64", int(b.data_ptr())),
                ("u64", int(out.data_ptr())),
                ("u32", m),
                ("u32", n),
                ("u32", k),
            ],
            stream=_raw_stream(a, stream),
        )
        return out

    nk = get_eq_aux_kernel(tgt, "gemm_sm", (trans_a, trans_b, dt_out, bias is not None))
    raw_s = _raw_stream(a, stream)
    args: list[tuple[str, Any]] = [("u64", int(a.data_ptr())), ("u64", int(b.data_ptr()))]
    if bias is not None:
        args.append(("u64", int(bias.data_ptr())))
    args.extend([("u64", int(out.data_ptr())), ("u32", m), ("u32", n), ("u32", k)])
    nk.launch(((m * n + 255) // 256, 1, 1), (256, 1, 1), args, stream=raw_s)
    return out


def _colsum_bias(dy_2d: Any, dt_out: str, target: str | None = None, stream: Any = None) -> Any:
    m, d = int(dy_2d.shape[0]), int(dy_2d.shape[1])
    out = _alloc_like(dy_2d, (d,), dt_out)
    nk = get_eq_aux_kernel(target, "colsum", _dt_str(dy_2d), dt_out)
    nk.launch(
        ((d + 255) // 256, 1, 1),
        (256, 1, 1),
        [("u64", int(dy_2d.data_ptr())), ("u64", int(out.data_ptr())), ("u32", m), ("u32", d)],
        stream=_raw_stream(dy_2d, stream),
    )
    return out


def _add_bf16(a: Any, b: Any, target: str | None = None, stream: Any = None) -> Any:
    n = int(math.prod(int(x) for x in a.shape))
    out = _alloc_like(a, tuple(int(x) for x in a.shape), "bfloat16")
    nk = get_eq_aux_kernel(target, "add_bf16")
    nk.launch(
        ((n + 255) // 256, 1, 1),
        (256, 1, 1),
        [("u64", int(a.data_ptr())), ("u64", int(b.data_ptr())), ("u64", int(out.data_ptr())), ("u32", n)],
        stream=_raw_stream(a, stream),
    )
    return out


def _layernorm_fwd(x_2d: Any, w: Any, b: Any, eps: float, target: str | None = None, stream: Any = None):
    m, d = int(x_2d.shape[0]), int(x_2d.shape[1])
    if d > 2048:
        raise ValueError(f"sleek_equivariance fused LayerNorm supports D <= 2048, got {d}")
    dt_w = _dt_str(w)
    y = _alloc_like(x_2d, (m, d), "bfloat16")
    mean = _alloc_like(x_2d, (m,), "float32")
    rstd = _alloc_like(x_2d, (m,), "float32")
    nk = get_eq_aux_kernel(target, "ln_fwd", dt_w)
    nk.launch(
        (m, 1, 1),
        (256, 1, 1),
        [
            ("u64", int(x_2d.data_ptr())),
            ("u64", int(w.data_ptr())),
            ("u64", int(b.data_ptr())),
            ("u64", int(y.data_ptr())),
            ("u64", int(mean.data_ptr())),
            ("u64", int(rstd.data_ptr())),
            ("u32", m),
            ("u32", d),
            ("f32", float(eps)),
            ("f32", 1.0 / float(d)),
        ],
        stream=_raw_stream(x_2d, stream),
    )
    return y, mean, rstd


def _layernorm_bwd(x_2d: Any, w: Any, dy_2d: Any, mean: Any, rstd: Any, target: str | None = None, stream: Any = None):
    m, d = int(x_2d.shape[0]), int(x_2d.shape[1])
    dt_w = _dt_str(w)
    gx = min(m, _NORM_BWD_MAX_CTAS)
    dx = _alloc_like(x_2d, (m, d), "bfloat16")
    dwp = _alloc_like(x_2d, (gx, d), "float32")
    dbp = _alloc_like(x_2d, (gx, d), "float32")
    dw = _alloc_like(w, (d,), dt_w)
    db = _alloc_like(w, (d,), dt_w)
    nk = get_eq_aux_kernel(target, "ln_bwd", dt_w)
    nk_red = get_eq_aux_kernel(target, "colsum", "float32", dt_w)
    raw_s = _raw_stream(x_2d, stream)
    nk.launch(
        (gx, 1, 1),
        (256, 1, 1),
        [
            ("u64", int(x_2d.data_ptr())),
            ("u64", int(w.data_ptr())),
            ("u64", int(dy_2d.data_ptr())),
            ("u64", int(mean.data_ptr())),
            ("u64", int(rstd.data_ptr())),
            ("u64", int(dx.data_ptr())),
            ("u64", int(dwp.data_ptr())),
            ("u64", int(dbp.data_ptr())),
            ("u32", m),
            ("u32", d),
            ("u32", gx),
            ("f32", 1.0 / float(d)),
        ],
        stream=raw_s,
    )
    nk_red.launch(
        ((d + 255) // 256, 1, 1),
        (256, 1, 1),
        [("u64", int(dwp.data_ptr())), ("u64", int(dw.data_ptr())), ("u32", gx), ("u32", d)],
        stream=raw_s,
    )
    nk_red.launch(
        ((d + 255) // 256, 1, 1),
        (256, 1, 1),
        [("u64", int(dbp.data_ptr())), ("u64", int(db.data_ptr())), ("u32", gx), ("u32", d)],
        stream=raw_s,
    )
    return dx, dw, db


def _rmsnorm_fwd(x_2d: Any, w: Any, eps: float, target: str | None = None, stream: Any = None):
    m, d = int(x_2d.shape[0]), int(x_2d.shape[1])
    if d > 2048:
        raise ValueError(f"sleek_equivariance fused RMSNorm supports D <= 2048, got {d}")
    dt_w = _dt_str(w)
    y = _alloc_like(x_2d, (m, d), "bfloat16")
    rstd = _alloc_like(x_2d, (m,), "float32")
    nk = get_eq_aux_kernel(target, "rmsnorm_fwd", dt_w)
    nk.launch(
        (m, 1, 1),
        (256, 1, 1),
        [
            ("u64", int(x_2d.data_ptr())),
            ("u64", int(w.data_ptr())),
            ("u64", int(y.data_ptr())),
            ("u64", int(rstd.data_ptr())),
            ("u32", m),
            ("u32", d),
            ("f32", float(eps)),
            ("f32", 1.0 / float(d)),
        ],
        stream=_raw_stream(x_2d, stream),
    )
    return y, None, rstd


def _rmsnorm_bwd(x_2d: Any, w: Any, dy_2d: Any, rstd: Any, target: str | None = None, stream: Any = None):
    m, d = int(x_2d.shape[0]), int(x_2d.shape[1])
    if d > 2048:
        raise ValueError(f"sleek_equivariance fused RMSNorm supports D <= 2048, got {d}")
    dt_w = _dt_str(w)
    gx = min(m, _NORM_BWD_MAX_CTAS)
    dx = _alloc_like(x_2d, (m, d), "bfloat16")
    dwp = _alloc_like(x_2d, (gx, d), "float32")
    dw = _alloc_like(w, (d,), dt_w)
    nk = get_eq_aux_kernel(target, "rmsnorm_bwd", dt_w)
    nk_red = get_eq_aux_kernel(target, "colsum", "float32", dt_w)
    raw_s = _raw_stream(x_2d, stream)
    nk.launch(
        (gx, 1, 1),
        (256, 1, 1),
        [
            ("u64", int(x_2d.data_ptr())),
            ("u64", int(w.data_ptr())),
            ("u64", int(dy_2d.data_ptr())),
            ("u64", int(rstd.data_ptr())),
            ("u64", int(dx.data_ptr())),
            ("u64", int(dwp.data_ptr())),
            ("u32", m),
            ("u32", d),
            ("u32", gx),
            ("f32", 1.0 / float(d)),
        ],
        stream=raw_s,
    )
    nk_red.launch(
        ((d + 255) // 256, 1, 1),
        (256, 1, 1),
        [("u64", int(dwp.data_ptr())), ("u64", int(dw.data_ptr())), ("u32", gx), ("u32", d)],
        stream=raw_s,
    )
    return dx, dw, None


def _norm_fwd_kind(x_2d: Any, w: Any, b: Any, *, norm_kind: str, eps: float, target: str | None, stream: Any):
    if norm_kind == "layer_norm":
        return _layernorm_fwd(x_2d, w, b, eps, target=target, stream=stream)
    if norm_kind == "rms_norm":
        return _rmsnorm_fwd(x_2d, w, eps, target=target, stream=stream)
    raise ValueError(f"norm_kind must be 'layer_norm' or 'rms_norm', got {norm_kind!r}")


def _norm_bwd_kind(x_2d: Any, w: Any, dy_2d: Any, mu: Any, rs: Any, *, norm_kind: str, target: str | None, stream: Any):
    if norm_kind == "layer_norm":
        return _layernorm_bwd(x_2d, w, dy_2d, mu, rs, target=target, stream=stream)
    if norm_kind == "rms_norm":
        return _rmsnorm_bwd(x_2d, w, dy_2d, rs, target=target, stream=stream)
    raise ValueError(f"norm_kind must be 'layer_norm' or 'rms_norm', got {norm_kind!r}")
