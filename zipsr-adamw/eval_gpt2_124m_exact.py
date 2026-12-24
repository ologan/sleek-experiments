# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""100% PyTorch-free Exact IEEE-754 FP32 (Zero-TF32) GPT-2 124M Evaluator & CUDA-Graphed FineWeb Val Runner.

Matches ``ref_bench_gpt2_124m_wsd_4k.py`` evaluation protocol to ``< 1e-4`` PPL using only public Sleek
APIs (``sleek``, ``sleek.ptx``, ``sleek.autograd``, ``sleek.quant``) and NumPy:

1. **Pure-PTX Exact IEEE-754 FP32 (Zero-TF32!) Engine** for LAMBADA OpenAI & WikiText-103:
   - ``sgemm_f32_nt_bias``: 64x128 (4x8 reg tile, 256 threads, BK=16) software-pipelined exact
     ``fma.rn.f32`` GEMM + optional bias (handles arbitrary ``M, N, K``, including ``V=50257``),
   - ``embed_add_f32``: exact FP32 ``wte[tok[b, t]] + wpe[t]``,
   - ``layernorm_f32``: exact FP32 two-pass LayerNorm (``eps=1e-5``, ``sqrt.rn.f32`` + ``div.rn.f32``),
   - ``gelu_tanh_f32``: exact FP32 ``0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))``,
   - ``add_f32``: vectorized exact FP32 residual addition,
   - ``causal_math_sdpa_f32``: zero-intermediate-matrix exact FP32 causal online-softmax SDPA
     directly from fused ``qkv[B, T, 3*D] -> out[B, T, D]`` (``scale = 1/sqrt(64) = 0.125``,
     exact `< 1 ULP` Cody-Waite ``expf``, ``fma.rn.f32`` matmul),
   - ``xent_nll_argmax_f32``: single-pass exact FP32 online log-sum-exp NLL, lowest-index ``argmax``,
     and full-logit ``isfinite`` check without copying ``[B*T, 50257]`` logits to host.
   Every PTX kernel compiles with ``allow_spill=False, lint=True`` (``0 B`` spills) across
   ``sm_120a``, ``sm_100f``, and ``sm_103f``.

2. **CUDA-Graphed Zero-PyTorch FineWeb-10B Validation Evaluator** (``FineWebValEvaluator`` /
   ``eval_fineweb_val_bf16``):
   - Runs Sleek BF16 forward (matching training precision & ``ref_bench_gpt2_124m_wsd_4k.py``
     BF16 autocast FineWeb val) captured once into a static ``CUDAGraph`` via
     ``ag.value_and_grad(..., argnums=())`` + ``capture_eval_step()`` + in-place ``load_state_dict()``
     using ``sleek.cuda.memcpy_batch`` (zero graph re-capture across live / Polyak / EDM2 weights).

3. **Seamless State Dict Ingestion**:
   - Accepts standard ``GPT2Small124M`` FP32 NumPy dicts (fused ``c_attn`` or split ``q/k/v_proj``,
     ``wte`` with 50257 or 50304 rows), live Sleek BF16/FP32 GPU/CPU params, and ``HostPolyakEMA``
     FP32 shadow dicts.
"""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import math
import time
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np
import sleek
import sleek.autograd as ag
from gpt2_124m_sleek import (
    SEQ_LEN,
    GPT2Config,
    build_gpt2_124m_loss_fn,
    from_gpt2_ref_numpy_dict,
    gpt2_124m_batch_specs,
    init_gpt2_124m_params,
    make_gpt2_124m_static_inputs,
    prepare_gpt2_microbatch,
)
from sleek import ptx
from sleek.quant import bf16_u16_to_f32

# ---------------------------------------------------------------------------
# Constants & FP32 Hex Helpers
# ---------------------------------------------------------------------------

SUPPORTED_PTX_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f")
_PTX_VERSION = "8.8"
_F32_NEG_INF_HEX = ptx.f32_hex(-float("inf"))
_F32_ZERO_HEX = ptx.f32_hex(0.0)
_F32_ONE_HEX = ptx.f32_hex(1.0)
_F32_HALF_HEX = ptx.f32_hex(0.5)
_F32_TWO_HEX = ptx.f32_hex(2.0)

# Cody-Waite exact expf constants (x <= 0, < 0.5 ULP error)
_F32_INV_LN2 = ptx.f32_hex(1.0 / math.log(2.0))
_F32_NEG_LN2_HI = "0fBF317200"  # -0.693145751953125 (exact 16-bit mantissa)
_F32_NEG_LN2_LO = ptx.f32_hex(-(math.log(2.0) - 0.693145751953125))
_F32_LN2_HI = "0f3F317200"
_F32_LN2_LO = ptx.f32_hex(math.log(2.0) - 0.693145751953125)
_F32_EXP_MIN_X = ptx.f32_hex(-87.0)  # exp(-87.0) = 1.64e-38 > 2^-126 (normal FP32)
_F32_EXP_C2 = ptx.f32_hex(0.5)
_F32_EXP_C3 = ptx.f32_hex(1.0 / 6.0)
_F32_EXP_C4 = ptx.f32_hex(1.0 / 24.0)
_F32_EXP_C5 = ptx.f32_hex(1.0 / 120.0)
_F32_EXP_C6 = ptx.f32_hex(1.0 / 720.0)

# Exact logf odd-series constants on [sqrt(0.5), sqrt(2)) (< 0.5 ULP error)
_F32_LOG_C3 = ptx.f32_hex(1.0 / 3.0)
_F32_LOG_C5 = ptx.f32_hex(1.0 / 5.0)
_F32_LOG_C7 = ptx.f32_hex(1.0 / 7.0)
_F32_LOG_C9 = ptx.f32_hex(1.0 / 9.0)

# GELU tanh constants
_F32_SQRT_2_OVER_PI = ptx.f32_hex(math.sqrt(2.0 / math.pi))
_F32_GELU_COEFF = ptx.f32_hex(0.044715)


# ---------------------------------------------------------------------------
# Reusable PTX Codegen Helpers (Exact FP32 Math)
# ---------------------------------------------------------------------------


def _emit_exact_exp_neg_f32(
    lines: list[str],
    x_reg: str,
    out_reg: str,
    *,
    kf: str,
    r: str,
    p: str,
    ki: str,
    ubits: str,
    p_uf: str,
) -> None:
    """Emit exact (< 0.5 ULP) IEEE-754 ``expf(x)`` for ``x <= 0.0`` (maps ``x < -87`` and ``-inf`` to ``0.0``)."""
    lines.extend(
        [
            f"    setp.lt.f32 {p_uf}, {x_reg}, {_F32_EXP_MIN_X};",
            f"    mul.rn.f32 {kf}, {x_reg}, {_F32_INV_LN2};",
            f"    cvt.rni.f32.f32 {kf}, {kf};",
            f"    cvt.rni.s32.f32 {ki}, {kf};",
            f"    fma.rn.f32 {r}, {kf}, {_F32_NEG_LN2_HI}, {x_reg};",
            f"    fma.rn.f32 {r}, {kf}, {_F32_NEG_LN2_LO}, {r};",
            f"    fma.rn.f32 {p}, {r}, {_F32_EXP_C6}, {_F32_EXP_C5};",
            f"    fma.rn.f32 {p}, {p}, {r}, {_F32_EXP_C4};",
            f"    fma.rn.f32 {p}, {p}, {r}, {_F32_EXP_C3};",
            f"    fma.rn.f32 {p}, {p}, {r}, {_F32_EXP_C2};",
            f"    fma.rn.f32 {p}, {p}, {r}, {_F32_ONE_HEX};",
            f"    fma.rn.f32 {p}, {p}, {r}, {_F32_ONE_HEX};",
            f"    max.s32 {ki}, {ki}, -126;",
            f"    add.s32 {ki}, {ki}, 127;",
            f"    shl.b32 {ubits}, {ki}, 23;",
            f"    mov.b32 {kf}, {ubits};",
            f"    mul.rn.f32 {out_reg}, {p}, {kf};",
            f"    selp.f32 {out_reg}, {_F32_ZERO_HEX}, {out_reg}, {p_uf};",
        ]
    )


def _emit_exact_log_pos_f32(
    lines: list[str],
    s_reg: str,
    out_reg: str,
    *,
    u32_a: str,
    u32_b: str,
    s32_e: str,
    f_a: str,
    f_b: str,
    f_c: str,
    f_d: str,
) -> None:
    """Emit exact (< 0.5 ULP) IEEE-754 ``logf(s)`` for positive normal ``s > 0``."""
    # Shift [sqrt(0.5), sqrt(2)) -> [1.0, 2.0): 0x3f800000 - 0x3f3504f3 = 0x004afb0d = 4913933
    lines.extend(
        [
            f"    mov.b32 {u32_a}, {s_reg};",
            f"    add.u32 {u32_b}, {u32_a}, 4913933;",
            f"    shr.u32 {u32_b}, {u32_b}, 23;",
            f"    sub.s32 {s32_e}, {u32_b}, 127;",
            f"    shl.b32 {u32_b}, {s32_e}, 23;",
            f"    sub.u32 {u32_a}, {u32_a}, {u32_b};",
            f"    mov.b32 {f_a}, {u32_a};",
            f"    sub.rn.f32 {f_b}, {f_a}, {_F32_ONE_HEX};",
            f"    add.rn.f32 {f_c}, {f_a}, {_F32_ONE_HEX};",
            f"    div.rn.f32 {f_a}, {f_b}, {f_c};",
            f"    mul.rn.f32 {f_b}, {f_a}, {f_a};",
            f"    fma.rn.f32 {f_c}, {f_b}, {_F32_LOG_C9}, {_F32_LOG_C7};",
            f"    fma.rn.f32 {f_c}, {f_c}, {f_b}, {_F32_LOG_C5};",
            f"    fma.rn.f32 {f_c}, {f_c}, {f_b}, {_F32_LOG_C3};",
            f"    fma.rn.f32 {f_c}, {f_c}, {f_b}, {_F32_ONE_HEX};",
            f"    mul.rn.f32 {f_a}, {f_a}, {_F32_TWO_HEX};",
            f"    mul.rn.f32 {f_c}, {f_a}, {f_c};",
            f"    cvt.rn.f32.s32 {f_d}, {s32_e};",
            f"    fma.rn.f32 {f_c}, {f_d}, {_F32_LN2_LO}, {f_c};",
            f"    fma.rn.f32 {out_reg}, {f_d}, {_F32_LN2_HI}, {f_c};",
        ]
    )


# ---------------------------------------------------------------------------
# Kernel 1: sgemm_f32_nt_bias  C[M, N] = A[M, K] @ B[N, K]^T (+ bias[N])
# ---------------------------------------------------------------------------


def generate_sgemm_f32_nt_bias_ptx(target: str) -> tuple[str, str]:
    """Generate software-pipelined 64x128 (4x8 reg tile, BK=16) exact IEEE-754 FP32 SGEMM + optional bias."""
    kname = "sleek_exact_sgemm_f32_nt_bias"
    lines: list[str] = [
        f".version {_PTX_VERSION}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_a,",
        "    .param .u64 p_b,",
        "    .param .u64 p_bias,",
        "    .param .u64 p_c,",
        "    .param .u32 p_m,",
        "    .param .u32 p_n,",
        "    .param .u32 p_k,",
        "    .param .u32 p_swap_mn",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 16 .f32 smem_a[1088];",  # 16 x 68 floats = 4,352 B
        "    .shared .align 16 .f32 smem_b[2112];",  # 16 x 132 floats = 8,448 B
        "    .reg .u64 %pa, %pb, %pbias, %pc, %ptr, %off64, %k_bytes;",
        "    .reg .u32 %M, %N, %K, %swap_mn, %r_tid, %tx, %ty, %bm, %bn;",
        "    .reg .u32 %ld_row_a, %ld_k, %ga_row, %gb_row0, %gb_row1;",
        "    .reg .u32 %k0, %k_next, %k_col, %k_rem, %row_c, %col0, %col1;",
        "    .reg .u32 %sm_a_wr, %sm_b0_wr, %sm_b1_wr, %sm_a_rd, %sm_b0_rd, %sm_b1_rd;",
        "    .reg .u32 %tmp_u0, %tmp_u1, %k_and3, %n_and3;",
        "    .reg .pred %p_swap, %p_k_pos, %p_k_next, %p_vec_ok, %p_ga, %p_gb0, %p_gb1;",
        "    .reg .pred %p_bias, %p_n_vec, %p_r, %p_c0, %p_c1, %p_c2, %p_c3, %p_e;",
        "    .reg .f32 %pa0, %pa1, %pa2, %pa3;",
        "    .reg .f32 %pb0, %pb1, %pb2, %pb3, %pb4, %pb5, %pb6, %pb7;",
        "    .reg .f32 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3;",
        "    .reg .f32 %bs0, %bs1, %bs2, %bs3;",
    ]
    # 32 accumulators c[0..3][0..7]
    acc_decls = [f"%c{r}{c}" for r in range(4) for c in range(8)]
    lines.append("    .reg .f32 " + ", ".join(acc_decls) + ";")
    lines.extend(
        [
            "",
            "    ld.param.u64 %pa, [p_a];",
            "    ld.param.u64 %pb, [p_b];",
            "    ld.param.u64 %pbias, [p_bias];",
            "    ld.param.u64 %pc, [p_c];",
            "    ld.param.u32 %M, [p_m];",
            "    ld.param.u32 %N, [p_n];",
            "    ld.param.u32 %K, [p_k];",
            "    ld.param.u32 %swap_mn, [p_swap_mn];",
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    and.b32 %tx, %r_tid, 15;",
            "    shr.u32 %ty, %r_tid, 4;",
            "    setp.ne.u32 %p_swap, %swap_mn, 0;",
            "    mov.u32 %tmp_u0, %ctaid.x;",
            "    mov.u32 %tmp_u1, %ctaid.y;",
            "    selp.u32 %bm, %tmp_u0, %tmp_u1, %p_swap;",
            "    selp.u32 %bn, %tmp_u1, %tmp_u0, %p_swap;",
            "    shl.b32 %bm, %bm, 6;",
            "    shl.b32 %bn, %bn, 7;",
            "",
            "    shr.u32 %ld_row_a, %r_tid, 2;",
            "    and.b32 %tmp_u0, %r_tid, 3;",
            "    shl.b32 %ld_k, %tmp_u0, 2;",
            "    add.u32 %ga_row, %bm, %ld_row_a;",
            "    add.u32 %gb_row0, %bn, %ld_row_a;",
            "    add.u32 %gb_row1, %gb_row0, 64;",
            "    setp.lt.u32 %p_ga, %ga_row, %M;",
            "    setp.lt.u32 %p_gb0, %gb_row0, %N;",
            "    setp.lt.u32 %p_gb1, %gb_row1, %N;",
            "",
            "    and.b32 %k_and3, %K, 3;",
            "    and.b32 %n_and3, %N, 3;",
            "    mul.wide.u32 %k_bytes, %K, 4;",
            "",
            "    // Precompute SMEM write offsets (transposed: As[k][m], stride 68; Bs[k][n], stride 132)",
            "    mov.u32 %tmp_u0, smem_a;",
            "    mad.lo.u32 %tmp_u1, %ld_k, 68, %ld_row_a;",
            "    shl.b32 %tmp_u1, %tmp_u1, 2;",
            "    add.u32 %sm_a_wr, %tmp_u0, %tmp_u1;",
            "",
            "    mov.u32 %tmp_u0, smem_b;",
            "    mad.lo.u32 %tmp_u1, %ld_k, 132, %ld_row_a;",
            "    shl.b32 %tmp_u1, %tmp_u1, 2;",
            "    add.u32 %sm_b0_wr, %tmp_u0, %tmp_u1;",
            "    add.u32 %sm_b1_wr, %sm_b0_wr, 256;",  # +64 floats = +256 B
            "",
            "    // Precompute SMEM read bases (k=0) for ld.shared.v4.f32",
            "    mov.u32 %tmp_u0, smem_a;",
            "    shl.b32 %tmp_u1, %ty, 4;",  # ty * 4 floats * 4 B = ty * 16 B
            "    add.u32 %sm_a_rd, %tmp_u0, %tmp_u1;",
            "",
            "    mov.u32 %tmp_u0, smem_b;",
            "    shl.b32 %tmp_u1, %tx, 4;",  # tx * 16 B
            "    add.u32 %sm_b0_rd, %tmp_u0, %tmp_u1;",
            "    add.u32 %sm_b1_rd, %sm_b0_rd, 256;",  # +64 floats = +256 B
            "",
            "    // Zero accumulators",
        ]
    )
    for r in range(4):
        for c in range(8):
            lines.append(f"    mov.f32 %c{r}{c}, {_F32_ZERO_HEX};")

    def _emit_load_tile(k_reg: str, tag: str) -> None:
        """Load global tile starting at column ``k_reg`` into ``%pa0..3, %pb0..7``."""
        lines.extend(
            [
                f"    add.u32 %k_col, {k_reg}, %ld_k;",
                f"    add.u32 %k_rem, {k_reg}, 16;",
                "    setp.eq.u32 %p_vec_ok, %k_and3, 0;",
                "    setp.le.and.u32 %p_vec_ok, %k_rem, %K, %p_vec_ok;",
                f"    @!%p_vec_ok bra L_SCALAR_{tag};",
                # Fast vectorized path (100% of tiles for GPT-2 K=768, 3072)
                f"    @!%p_ga bra L_ZA_{tag};",
                "    mul.wide.u32 %off64, %ga_row, %K;",
                "    cvt.u64.u32 %ptr, %k_col;",
                "    add.u64 %off64, %off64, %ptr;",
                "    shl.b64 %off64, %off64, 2;",
                "    add.u64 %ptr, %pa, %off64;",
                "    ld.global.v4.f32 {%pa0, %pa1, %pa2, %pa3}, [%ptr];",
                f"    bra L_B0_{tag};",
                f"L_ZA_{tag}:",
                f"    mov.f32 %pa0, {_F32_ZERO_HEX}; mov.f32 %pa1, {_F32_ZERO_HEX};",
                f"    mov.f32 %pa2, {_F32_ZERO_HEX}; mov.f32 %pa3, {_F32_ZERO_HEX};",
                f"L_B0_{tag}:",
                f"    @!%p_gb0 bra L_ZB0_{tag};",
                "    mul.wide.u32 %off64, %gb_row0, %K;",
                "    cvt.u64.u32 %ptr, %k_col;",
                "    add.u64 %off64, %off64, %ptr;",
                "    shl.b64 %off64, %off64, 2;",
                "    add.u64 %ptr, %pb, %off64;",
                "    ld.global.v4.f32 {%pb0, %pb1, %pb2, %pb3}, [%ptr];",
                f"    bra L_B1_{tag};",
                f"L_ZB0_{tag}:",
                f"    mov.f32 %pb0, {_F32_ZERO_HEX}; mov.f32 %pb1, {_F32_ZERO_HEX};",
                f"    mov.f32 %pb2, {_F32_ZERO_HEX}; mov.f32 %pb3, {_F32_ZERO_HEX};",
                f"L_B1_{tag}:",
                f"    @!%p_gb1 bra L_ZB1_{tag};",
                "    mul.wide.u32 %off64, %gb_row1, %K;",
                "    cvt.u64.u32 %ptr, %k_col;",
                "    add.u64 %off64, %off64, %ptr;",
                "    shl.b64 %off64, %off64, 2;",
                "    add.u64 %ptr, %pb, %off64;",
                "    ld.global.v4.f32 {%pb4, %pb5, %pb6, %pb7}, [%ptr];",
                f"    bra L_DONE_{tag};",
                f"L_ZB1_{tag}:",
                f"    mov.f32 %pb4, {_F32_ZERO_HEX}; mov.f32 %pb5, {_F32_ZERO_HEX};",
                f"    mov.f32 %pb6, {_F32_ZERO_HEX}; mov.f32 %pb7, {_F32_ZERO_HEX};",
                f"    bra L_DONE_{tag};",
                # Scalar tail path (handles arbitrary non-multiple-of-4/16 K)
                f"L_SCALAR_{tag}:",
                f"    mov.f32 %pa0, {_F32_ZERO_HEX}; mov.f32 %pa1, {_F32_ZERO_HEX};",
                f"    mov.f32 %pa2, {_F32_ZERO_HEX}; mov.f32 %pa3, {_F32_ZERO_HEX};",
                f"    mov.f32 %pb0, {_F32_ZERO_HEX}; mov.f32 %pb1, {_F32_ZERO_HEX};",
                f"    mov.f32 %pb2, {_F32_ZERO_HEX}; mov.f32 %pb3, {_F32_ZERO_HEX};",
                f"    mov.f32 %pb4, {_F32_ZERO_HEX}; mov.f32 %pb5, {_F32_ZERO_HEX};",
                f"    mov.f32 %pb6, {_F32_ZERO_HEX}; mov.f32 %pb7, {_F32_ZERO_HEX};",
            ]
        )
        # Scalar A
        lines.append(f"    @!%p_ga bra L_SC_B0_{tag};")
        lines.extend(
            [
                "    mul.wide.u32 %off64, %ga_row, %K;",
                "    cvt.u64.u32 %ptr, %k_col;",
                "    add.u64 %off64, %off64, %ptr;",
                "    shl.b64 %off64, %off64, 2;",
                "    add.u64 %ptr, %pa, %off64;",
            ]
        )
        for idx in range(4):
            lines.append(f"    add.u32 %tmp_u0, %k_col, {idx};")
            lines.append("    setp.lt.u32 %p_e, %tmp_u0, %K;")
            lines.append(f"    @%p_e ld.global.f32 %pa{idx}, [%ptr+{idx * 4}];")
        # Scalar B0
        lines.append(f"L_SC_B0_{tag}:")
        lines.append(f"    @!%p_gb0 bra L_SC_B1_{tag};")
        lines.extend(
            [
                "    mul.wide.u32 %off64, %gb_row0, %K;",
                "    cvt.u64.u32 %ptr, %k_col;",
                "    add.u64 %off64, %off64, %ptr;",
                "    shl.b64 %off64, %off64, 2;",
                "    add.u64 %ptr, %pb, %off64;",
            ]
        )
        for idx in range(4):
            lines.append(f"    add.u32 %tmp_u0, %k_col, {idx};")
            lines.append("    setp.lt.u32 %p_e, %tmp_u0, %K;")
            lines.append(f"    @%p_e ld.global.f32 %pb{idx}, [%ptr+{idx * 4}];")
        # Scalar B1
        lines.append(f"L_SC_B1_{tag}:")
        lines.append(f"    @!%p_gb1 bra L_DONE_{tag};")
        lines.extend(
            [
                "    mul.wide.u32 %off64, %gb_row1, %K;",
                "    cvt.u64.u32 %ptr, %k_col;",
                "    add.u64 %off64, %off64, %ptr;",
                "    shl.b64 %off64, %off64, 2;",
                "    add.u64 %ptr, %pb, %off64;",
            ]
        )
        for idx in range(4):
            lines.append(f"    add.u32 %tmp_u0, %k_col, {idx};")
            lines.append("    setp.lt.u32 %p_e, %tmp_u0, %K;")
            lines.append(f"    @%p_e ld.global.f32 %pb{idx + 4}, [%ptr+{idx * 4}];")
        lines.append(f"L_DONE_{tag}:")

    def _emit_store_smem() -> None:
        for idx in range(4):
            lines.append(f"    st.shared.f32 [%sm_a_wr+{idx * 272}], %pa{idx};")
        for idx in range(4):
            lines.append(f"    st.shared.f32 [%sm_b0_wr+{idx * 528}], %pb{idx};")
        for idx in range(4):
            lines.append(f"    st.shared.f32 [%sm_b1_wr+{idx * 528}], %pb{idx + 4};")

    lines.extend(
        [
            "    setp.eq.u32 %p_k_pos, %K, 0;",
            "    @%p_k_pos bra L_EPILOGUE;",
            "    mov.u32 %k0, 0;",
        ]
    )
    _emit_load_tile("%k0", "INIT")
    _emit_store_smem()
    lines.extend(
        [
            "    bar.sync 0;",
            "",
            "L_KLOOP:",
            "    add.u32 %k_next, %k0, 16;",
            "    setp.lt.u32 %p_k_next, %k_next, %K;",
            "    @!%p_k_next bra L_COMPUTE;",
        ]
    )
    _emit_load_tile("%k_next", "PREF")
    lines.append("L_COMPUTE:")
    # Unrolled BK=16 compute: 16 * 32 = 512 exact fma.rn.f32 instructions
    for kk in range(16):
        a_off = kk * 272
        b_off = kk * 528
        lines.append(f"    ld.shared.v4.f32 {{%a0, %a1, %a2, %a3}}, [%sm_a_rd+{a_off}];")
        lines.append(f"    ld.shared.v4.f32 {{%b0, %b1, %b2, %b3}}, [%sm_b0_rd+{b_off}];")
        for r in range(4):
            for c in range(4):
                lines.append(f"    fma.rn.f32 %c{r}{c}, %a{r}, %b{c}, %c{r}{c};")
        lines.append(f"    ld.shared.v4.f32 {{%b0, %b1, %b2, %b3}}, [%sm_b1_rd+{b_off}];")
        for r in range(4):
            for c in range(4):
                lines.append(f"    fma.rn.f32 %c{r}{c + 4}, %a{r}, %b{c}, %c{r}{c + 4};")

    lines.extend(
        [
            "    @!%p_k_next bra L_EPILOGUE;",
            "    bar.sync 0;",
        ]
    )
    _emit_store_smem()
    lines.extend(
        [
            "    bar.sync 0;",
            "    mov.u32 %k0, %k_next;",
            "    bra L_KLOOP;",
            "",
            "L_EPILOGUE:",
            "    shl.b32 %tmp_u0, %tx, 2;",
            "    add.u32 %col0, %bn, %tmp_u0;",
            "    add.u32 %col1, %col0, 64;",
            "    setp.ne.u64 %p_bias, %pbias, 0;",
            "    @!%p_bias bra L_STORE;",
            # Add bias to cols 0..3
            "    cvt.u64.u32 %off64, %col0;",
            "    shl.b64 %off64, %off64, 2;",
            "    add.u64 %ptr, %pbias, %off64;",
        ]
    )
    for c in range(4):
        lines.append(f"    add.u32 %tmp_u0, %col0, {c};")
        lines.append("    setp.lt.u32 %p_e, %tmp_u0, %N;")
        lines.append(f"    mov.f32 %bs{c}, {_F32_ZERO_HEX};")
        lines.append(f"    @%p_e ld.global.f32 %bs{c}, [%ptr+{c * 4}];")
    for r in range(4):
        for c in range(4):
            lines.append(f"    add.rn.f32 %c{r}{c}, %c{r}{c}, %bs{c};")
    # Add bias to cols 4..7
    lines.extend(
        [
            "    cvt.u64.u32 %off64, %col1;",
            "    shl.b64 %off64, %off64, 2;",
            "    add.u64 %ptr, %pbias, %off64;",
        ]
    )
    for c in range(4):
        lines.append(f"    add.u32 %tmp_u0, %col1, {c};")
        lines.append("    setp.lt.u32 %p_e, %tmp_u0, %N;")
        lines.append(f"    mov.f32 %bs{c}, {_F32_ZERO_HEX};")
        lines.append(f"    @%p_e ld.global.f32 %bs{c}, [%ptr+{c * 4}];")
    for r in range(4):
        for c in range(4):
            lines.append(f"    add.rn.f32 %c{r}{c + 4}, %c{r}{c + 4}, %bs{c};")

    # Store C[M, N] (vectorized v4 when N%4==0 and col+3<N, scalar otherwise for N=50257)
    lines.extend(
        [
            "L_STORE:",
            "    shl.b32 %tmp_u0, %ty, 2;",
            "    add.u32 %row_c, %bm, %tmp_u0;",
            "    setp.eq.u32 %p_n_vec, %n_and3, 0;",
            "    add.u32 %tmp_u0, %col0, 3;",
            "    setp.lt.and.u32 %p_c0, %tmp_u0, %N, %p_n_vec;",
            "    add.u32 %tmp_u1, %col1, 3;",
            "    setp.lt.and.u32 %p_c1, %tmp_u1, %N, %p_n_vec;",
        ]
    )
    for r in range(4):
        lbl_next = f"L_SR_{r + 1}"
        lbl_sc0 = f"L_SC0_{r}"
        lbl_h1 = f"L_H1_{r}"
        lbl_sc1 = f"L_SC1_{r}"
        lines.extend(
            [
                f"    add.u32 %tmp_u0, %row_c, {r};",
                "    setp.lt.u32 %p_r, %tmp_u0, %M;",
                f"    @!%p_r bra {lbl_next};",
                "    mul.wide.u32 %off64, %tmp_u0, %N;",
                # First half (col0..col0+3)
                "    cvt.u64.u32 %ptr, %col0;",
                "    add.u64 %ptr, %off64, %ptr;",
                "    shl.b64 %ptr, %ptr, 2;",
                "    add.u64 %ptr, %pc, %ptr;",
                f"    @!%p_c0 bra {lbl_sc0};",
                f"    st.global.v4.f32 [%ptr], {{%c{r}0, %c{r}1, %c{r}2, %c{r}3}};",
                f"    bra {lbl_h1};",
                f"{lbl_sc0}:",
            ]
        )
        for c in range(4):
            lines.append(f"    add.u32 %tmp_u1, %col0, {c};")
            lines.append("    setp.lt.u32 %p_e, %tmp_u1, %N;")
            lines.append(f"    @%p_e st.global.f32 [%ptr+{c * 4}], %c{r}{c};")
        # Second half (col1..col1+3)
        lines.extend(
            [
                f"{lbl_h1}:",
                "    cvt.u64.u32 %ptr, %col1;",
                "    add.u64 %ptr, %off64, %ptr;",
                "    shl.b64 %ptr, %ptr, 2;",
                "    add.u64 %ptr, %pc, %ptr;",
                f"    @!%p_c1 bra {lbl_sc1};",
                f"    st.global.v4.f32 [%ptr], {{%c{r}4, %c{r}5, %c{r}6, %c{r}7}};",
                f"    bra {lbl_next};",
                f"{lbl_sc1}:",
            ]
        )
        for c in range(4):
            lines.append(f"    add.u32 %tmp_u1, %col1, {c};")
            lines.append("    setp.lt.u32 %p_e, %tmp_u1, %N;")
            lines.append(f"    @%p_e st.global.f32 [%ptr+{c * 4}], %c{r}{c + 4};")
        lines.append(f"{lbl_next}:")

    lines.extend(["    ret;", "}", ""])
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Kernel 2: embed_add_f32  x[b, t, d] = wte[tok[b, t], d] + wpe[t, d]
# ---------------------------------------------------------------------------


def generate_embed_add_f32_ptx(target: str) -> tuple[str, str]:
    """Generate exact FP32 token + position embedding lookup and sum."""
    kname = "sleek_exact_embed_add_f32"
    lines: list[str] = [
        f".version {_PTX_VERSION}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_wte,",
        "    .param .u64 p_wpe,",
        "    .param .u64 p_tok,",
        "    .param .u64 p_out,",
        "    .param .u32 p_t,",
        "    .param .u32 p_d",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .u64 %pwte, %pwpe, %ptok, %pout, %off64, %ptr_wte, %ptr_wpe, %ptr_out;",
        "    .reg .u32 %T, %D, %row, %t_pos, %tok_id, %d, %r_tid;",
        "    .reg .f32 %vt, %vp, %vs;",
        "    .reg .pred %p_loop;",
        "",
        "    ld.param.u64 %pwte, [p_wte];",
        "    ld.param.u64 %pwpe, [p_wpe];",
        "    ld.param.u64 %ptok, [p_tok];",
        "    ld.param.u64 %pout, [p_out];",
        "    ld.param.u32 %T, [p_t];",
        "    ld.param.u32 %D, [p_d];",
        "",
        "    mov.u32 %row, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    rem.u32 %t_pos, %row, %T;",
        "",
        "    cvt.u64.u32 %off64, %row;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %ptr_out, %ptok, %off64;",
        "    ld.global.u32 %tok_id, [%ptr_out];",
        "",
        "    mul.wide.u32 %off64, %tok_id, %D;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %ptr_wte, %pwte, %off64;",
        "",
        "    mul.wide.u32 %off64, %t_pos, %D;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %ptr_wpe, %pwpe, %off64;",
        "",
        "    mul.wide.u32 %off64, %row, %D;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %ptr_out, %pout, %off64;",
        "",
        "    mov.u32 %d, %r_tid;",
        "L_DLOOP:",
        "    setp.lt.u32 %p_loop, %d, %D;",
        "    @!%p_loop bra L_EXIT;",
        "    cvt.u64.u32 %off64, %d;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %pwte, %ptr_wte, %off64;",
        "    add.u64 %pwpe, %ptr_wpe, %off64;",
        "    add.u64 %pout, %ptr_out, %off64;",
        "    ld.global.f32 %vt, [%pwte];",
        "    ld.global.f32 %vp, [%pwpe];",
        "    add.rn.f32 %vs, %vt, %vp;",
        "    st.global.f32 [%pout], %vs;",
        "    add.u32 %d, %d, 256;",
        "    bra L_DLOOP;",
        "L_EXIT:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Kernel 3: layernorm_f32  exact FP32 LayerNorm (eps=1e-5)
# ---------------------------------------------------------------------------


def generate_layernorm_f32_ptx(target: str) -> tuple[str, str]:
    """Generate exact two-pass FP32 LayerNorm with ``sqrt.rn.f32`` + ``div.rn.f32``."""
    kname = "sleek_exact_layernorm_f32"
    lines: list[str] = [
        f".version {_PTX_VERSION}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w,",
        "    .param .u64 p_b,",
        "    .param .u64 p_y,",
        "    .param .u32 p_d,",
        "    .param .f32 p_eps",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 16 .f32 smem_red[8];",
        "    .shared .align 16 .f32 smem_bcast[2];",
        "    .reg .u64 %px, %pw, %pb, %py, %row_x, %row_y, %off64, %ptr;",
        "    .reg .u32 %D, %row, %r_tid, %lane, %warp, %d, %sm_ptr;",
        "    .reg .f32 %eps, %inv_d, %sum, %val, %shf, %mean, %var, %diff, %inv_std, %w, %b, %out;",
        "    .reg .pred %p_loop, %p_l0, %p_w0, %p_t0;",
        "",
        "    ld.param.u64 %px, [p_x];",
        "    ld.param.u64 %pw, [p_w];",
        "    ld.param.u64 %pb, [p_b];",
        "    ld.param.u64 %py, [p_y];",
        "    ld.param.u32 %D, [p_d];",
        "    ld.param.f32 %eps, [p_eps];",
        "",
        "    mov.u32 %row, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    setp.eq.u32 %p_l0, %lane, 0;",
        "    setp.eq.u32 %p_w0, %warp, 0;",
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "",
        "    cvt.rn.f32.u32 %val, %D;",
        f"    div.rn.f32 %inv_d, {_F32_ONE_HEX}, %val;",
        "",
        "    mul.wide.u32 %off64, %row, %D;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %row_x, %px, %off64;",
        "    add.u64 %row_y, %py, %off64;",
        "",
        "    // Pass 1: mean",
        f"    mov.f32 %sum, {_F32_ZERO_HEX};",
        "    mov.u32 %d, %r_tid;",
        "L_P1:",
        "    setp.lt.u32 %p_loop, %d, %D;",
        "    @!%p_loop bra L_P1_RED;",
        "    cvt.u64.u32 %off64, %d;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %ptr, %row_x, %off64;",
        "    ld.global.f32 %val, [%ptr];",
        "    add.rn.f32 %sum, %sum, %val;",
        "    add.u32 %d, %d, 256;",
        "    bra L_P1;",
        "L_P1_RED:",
    ]
    for delta in (16, 8, 4, 2, 1):
        lines.append(f"    shfl.sync.bfly.b32 %shf, %sum, {delta}, 31, 0xffffffff;")
        lines.append("    add.rn.f32 %sum, %sum, %shf;")
    lines.extend(
        [
            "    @!%p_l0 bra L_P1_BAR1;",
            "    mov.u32 %sm_ptr, smem_red;",
            "    shl.b32 %d, %warp, 2;",
            "    add.u32 %sm_ptr, %sm_ptr, %d;",
            "    st.shared.f32 [%sm_ptr], %sum;",
            "L_P1_BAR1:",
            "    bar.sync 0;",
            "    @!%p_w0 bra L_P1_BAR2;",
            f"    mov.f32 %sum, {_F32_ZERO_HEX};",
            "    setp.lt.u32 %p_loop, %lane, 8;",
            "    @!%p_loop bra L_P1_W0RED;",
            "    mov.u32 %sm_ptr, smem_red;",
            "    shl.b32 %d, %lane, 2;",
            "    add.u32 %sm_ptr, %sm_ptr, %d;",
            "    ld.shared.f32 %sum, [%sm_ptr];",
            "L_P1_W0RED:",
        ]
    )
    for delta in (4, 2, 1):
        lines.append(f"    shfl.sync.bfly.b32 %shf, %sum, {delta}, 31, 0xffffffff;")
        lines.append("    add.rn.f32 %sum, %sum, %shf;")
    lines.extend(
        [
            "    @!%p_t0 bra L_P1_BAR2;",
            "    mul.rn.f32 %mean, %sum, %inv_d;",
            "    mov.u32 %sm_ptr, smem_bcast;",
            "    st.shared.f32 [%sm_ptr], %mean;",
            "L_P1_BAR2:",
            "    bar.sync 0;",
            "    mov.u32 %sm_ptr, smem_bcast;",
            "    ld.shared.f32 %mean, [%sm_ptr];",
            "",
            "    // Pass 2: variance",
            f"    mov.f32 %sum, {_F32_ZERO_HEX};",
            "    mov.u32 %d, %r_tid;",
            "L_P2:",
            "    setp.lt.u32 %p_loop, %d, %D;",
            "    @!%p_loop bra L_P2_RED;",
            "    cvt.u64.u32 %off64, %d;",
            "    shl.b64 %off64, %off64, 2;",
            "    add.u64 %ptr, %row_x, %off64;",
            "    ld.global.f32 %val, [%ptr];",
            "    sub.rn.f32 %diff, %val, %mean;",
            "    fma.rn.f32 %sum, %diff, %diff, %sum;",
            "    add.u32 %d, %d, 256;",
            "    bra L_P2;",
            "L_P2_RED:",
        ]
    )
    for delta in (16, 8, 4, 2, 1):
        lines.append(f"    shfl.sync.bfly.b32 %shf, %sum, {delta}, 31, 0xffffffff;")
        lines.append("    add.rn.f32 %sum, %sum, %shf;")
    lines.extend(
        [
            "    @!%p_l0 bra L_P2_BAR1;",
            "    mov.u32 %sm_ptr, smem_red;",
            "    shl.b32 %d, %warp, 2;",
            "    add.u32 %sm_ptr, %sm_ptr, %d;",
            "    st.shared.f32 [%sm_ptr], %sum;",
            "L_P2_BAR1:",
            "    bar.sync 0;",
            "    @!%p_w0 bra L_P2_BAR2;",
            f"    mov.f32 %sum, {_F32_ZERO_HEX};",
            "    setp.lt.u32 %p_loop, %lane, 8;",
            "    @!%p_loop bra L_P2_W0RED;",
            "    mov.u32 %sm_ptr, smem_red;",
            "    shl.b32 %d, %lane, 2;",
            "    add.u32 %sm_ptr, %sm_ptr, %d;",
            "    ld.shared.f32 %sum, [%sm_ptr];",
            "L_P2_W0RED:",
        ]
    )
    for delta in (4, 2, 1):
        lines.append(f"    shfl.sync.bfly.b32 %shf, %sum, {delta}, 31, 0xffffffff;")
        lines.append("    add.rn.f32 %sum, %sum, %shf;")
    lines.extend(
        [
            "    @!%p_t0 bra L_P2_BAR2;",
            "    mul.rn.f32 %var, %sum, %inv_d;",
            "    add.rn.f32 %var, %var, %eps;",
            "    sqrt.rn.f32 %var, %var;",
            f"    div.rn.f32 %inv_std, {_F32_ONE_HEX}, %var;",
            "    mov.u32 %sm_ptr, smem_bcast;",
            "    st.shared.f32 [%sm_ptr+4], %inv_std;",
            "L_P2_BAR2:",
            "    bar.sync 0;",
            "    mov.u32 %sm_ptr, smem_bcast;",
            "    ld.shared.f32 %inv_std, [%sm_ptr+4];",
            "",
            "    // Pass 3: normalize + affine",
            "    mov.u32 %d, %r_tid;",
            "L_P3:",
            "    setp.lt.u32 %p_loop, %d, %D;",
            "    @!%p_loop bra L_EXIT;",
            "    cvt.u64.u32 %off64, %d;",
            "    shl.b64 %off64, %off64, 2;",
            "    add.u64 %ptr, %row_x, %off64;",
            "    ld.global.f32 %val, [%ptr];",
            "    add.u64 %ptr, %pw, %off64;",
            "    ld.global.f32 %w, [%ptr];",
            "    add.u64 %ptr, %pb, %off64;",
            "    ld.global.f32 %b, [%ptr];",
            "    sub.rn.f32 %diff, %val, %mean;",
            "    mul.rn.f32 %diff, %diff, %inv_std;",
            "    fma.rn.f32 %out, %diff, %w, %b;",
            "    add.u64 %ptr, %row_y, %off64;",
            "    st.global.f32 [%ptr], %out;",
            "    add.u32 %d, %d, 256;",
            "    bra L_P3;",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Kernel 4: gelu_tanh_f32  exact FP32 GELU(approximate="tanh")
# ---------------------------------------------------------------------------


def generate_gelu_tanh_f32_ptx(target: str) -> tuple[str, str]:
    """Generate exact (< 1 ULP) FP32 ``0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))``."""
    kname = "sleek_exact_gelu_tanh_f32"
    neg_two_hex = ptx.f32_hex(-2.0)
    lines: list[str] = [
        f".version {_PTX_VERSION}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_y,",
        "    .param .u32 p_n",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .u64 %px, %py, %off64, %ptr;",
        "    .reg .u32 %N, %idx, %tmp, %exp_ubits;",
        "    .reg .s32 %exp_ki;",
        "    .reg .f32 %x, %x2, %x3, %inner, %u, %abs_u, %z, %e, %denom, %inv, %sig_neg, %sig, %y;",
        "    .reg .f32 %exp_kf, %exp_r, %exp_p;",
        "    .reg .pred %p_ok, %p_neg, %p_uf;",
        "",
        "    ld.param.u64 %px, [p_x];",
        "    ld.param.u64 %py, [p_y];",
        "    ld.param.u32 %N, [p_n];",
        "",
        "    mov.u32 %tmp, %ctaid.x;",
        "    shl.b32 %tmp, %tmp, 8;",
        "    mov.u32 %idx, %tid.x;",
        "    add.u32 %idx, %idx, %tmp;",
        "    setp.lt.u32 %p_ok, %idx, %N;",
        "    @!%p_ok bra L_EXIT;",
        "",
        "    cvt.u64.u32 %off64, %idx;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %ptr, %px, %off64;",
        "    ld.global.f32 %x, [%ptr];",
        "    mul.rn.f32 %x2, %x, %x;",
        "    mul.rn.f32 %x3, %x2, %x;",
        f"    fma.rn.f32 %inner, %x3, {_F32_GELU_COEFF}, %x;",
        f"    mul.rn.f32 %u, %inner, {_F32_SQRT_2_OVER_PI};",
        "    // 0.5 * (1 + tanh(u)) = 1/(1+exp(-2u)) if u >= 0 else exp(2u)/(1+exp(2u))",
        "    abs.f32 %abs_u, %u;",
        f"    mul.rn.f32 %z, %abs_u, {neg_two_hex};",
    ]
    _emit_exact_exp_neg_f32(
        lines,
        "%z",
        "%e",
        kf="%exp_kf",
        r="%exp_r",
        p="%exp_p",
        ki="%exp_ki",
        ubits="%exp_ubits",
        p_uf="%p_uf",
    )
    lines.extend(
        [
            f"    add.rn.f32 %denom, {_F32_ONE_HEX}, %e;",
            f"    div.rn.f32 %inv, {_F32_ONE_HEX}, %denom;",
            "    mul.rn.f32 %sig_neg, %e, %inv;",
            f"    setp.lt.f32 %p_neg, %u, {_F32_ZERO_HEX};",
            "    selp.f32 %sig, %sig_neg, %inv, %p_neg;",
            "    mul.rn.f32 %y, %x, %sig;",
            "    add.u64 %ptr, %py, %off64;",
            "    st.global.f32 [%ptr], %y;",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Kernel 5: add_f32  out[i] = a[i] + b[i] (supports in-place out == a)
# ---------------------------------------------------------------------------


def generate_add_f32_ptx(target: str) -> tuple[str, str]:
    """Generate vectorized exact FP32 residual addition ``out = a + b``."""
    kname = "sleek_exact_add_f32"
    lines: list[str] = [
        f".version {_PTX_VERSION}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_a,",
        "    .param .u64 p_b,",
        "    .param .u64 p_out,",
        "    .param .u32 p_n",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .u64 %pa, %pb, %pout, %off64, %ptr;",
        "    .reg .u32 %N, %idx4, %tmp, %rem;",
        "    .reg .f32 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3;",
        "    .reg .pred %p_v4, %p_e;",
        "",
        "    ld.param.u64 %pa, [p_a];",
        "    ld.param.u64 %pb, [p_b];",
        "    ld.param.u64 %pout, [p_out];",
        "    ld.param.u32 %N, [p_n];",
        "",
        "    mov.u32 %tmp, %ctaid.x;",
        "    shl.b32 %tmp, %tmp, 8;",
        "    mov.u32 %idx4, %tid.x;",
        "    add.u32 %idx4, %idx4, %tmp;",
        "    shl.b32 %idx4, %idx4, 2;",
        "    add.u32 %rem, %idx4, 3;",
        "    setp.lt.u32 %p_v4, %rem, %N;",
        "    @!%p_v4 bra L_TAIL;",
        "",
        "    cvt.u64.u32 %off64, %idx4;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %ptr, %pa, %off64;",
        "    ld.global.v4.f32 {%a0, %a1, %a2, %a3}, [%ptr];",
        "    add.u64 %ptr, %pb, %off64;",
        "    ld.global.v4.f32 {%b0, %b1, %b2, %b3}, [%ptr];",
        "    add.rn.f32 %a0, %a0, %b0;",
        "    add.rn.f32 %a1, %a1, %b1;",
        "    add.rn.f32 %a2, %a2, %b2;",
        "    add.rn.f32 %a3, %a3, %b3;",
        "    add.u64 %ptr, %pout, %off64;",
        "    st.global.v4.f32 [%ptr], {%a0, %a1, %a2, %a3};",
        "    ret;",
        "",
        "L_TAIL:",
    ]
    for c in range(4):
        lines.extend(
            [
                f"    add.u32 %tmp, %idx4, {c};",
                "    setp.lt.u32 %p_e, %tmp, %N;",
                f"    @!%p_e bra L_T{c + 1};",
                "    cvt.u64.u32 %off64, %tmp;",
                "    shl.b64 %off64, %off64, 2;",
                "    add.u64 %ptr, %pa, %off64;",
                "    ld.global.f32 %a0, [%ptr];",
                "    add.u64 %ptr, %pb, %off64;",
                "    ld.global.f32 %b0, [%ptr];",
                "    add.rn.f32 %a0, %a0, %b0;",
                "    add.u64 %ptr, %pout, %off64;",
                "    st.global.f32 [%ptr], %a0;",
                f"L_T{c + 1}:",
            ]
        )
    lines.extend(["    ret;", "}", ""])
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Kernel 6: causal_math_sdpa_f32  qkv[B, T, 3*D] -> out[B, T, D] (dh = 64)
# ---------------------------------------------------------------------------


def generate_causal_math_sdpa_f32_ptx(target: str) -> tuple[str, str]:
    """Generate 4-row/warp (``BR=32, BC=32``) zero-shuffle exact FP32 causal SDPA for ``dh=64``.

    Architecture:
      - 8 warps/CTA, each warp computes 4 query rows simultaneously (``BR=32`` rows/CTA, ``BC=32`` keys/tile).
      - Reuses every ``K`` and ``V`` SMEM load 4x across the warp's 4 query rows (4x less DRAM & SMEM traffic).
      - ``Q`` cached in ``smem_q[32][68]``, ``K`` transposed in ``smem_k[64][36]``, ``V`` in ``smem_v[32][68]``,
        ``P`` in ``smem_p[32][32]`` (30 KiB total SMEM, 0 bank conflicts, 0 shuffles in QK^T and PV).
      - Exact IEEE-754 ``fma.rn.f32`` + exact (< 0.5 ULP) Cody-Waite ``expf``.
    """
    kname = "sleek_exact_causal_math_sdpa_f32"
    scale_hex = ptx.f32_hex(1.0 / math.sqrt(64.0))  # 0.125 exact
    lines: list[str] = [
        f".version {_PTX_VERSION}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_qkv,",
        "    .param .u64 p_out,",
        "    .param .u32 p_t,",
        "    .param .u32 p_h",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 16 .f32 smem_q[2176];",  # 32 x 68 floats = 8,704 B
        "    .shared .align 16 .f32 smem_k[2304];",  # 64 x 36 floats = 9,216 B (transposed K[d][j])
        "    .shared .align 16 .f32 smem_v[2176];",  # 32 x 68 floats = 8,704 B
        "    .shared .align 16 .f32 smem_p[1024];",  # 32 x 32 floats = 4,096 B
        "    .reg .u64 %pqkv, %pout, %q_base, %k_base, %v_base, %o_base;",
        "    .reg .u64 %off64, %ptr, %stride_d_b;",
        "    .reg .u32 %T, %H, %D, %stride_qkv, %b, %h, %q_blk, %r_tid, %warp, %lane;",
        "    .reg .u32 %qi_base, %qi_r, %q_max, %k_start, %k_row, %k_col, %gk, %j, %j_lim, %j_lim_max;",
        "    .reg .u32 %sm_k_wr, %sm_v_wr, %sm_q_rd, %sm_k_rd, %sm_v_rd, %sm_p_base, %sm_p_lane;",
        "    .reg .u32 %tmp_u0, %tmp_u1, %d_off, %qk_q, %qk_k, %exp_ubits;",
        "    .reg .s32 %exp_ki;",
        "    .reg .f32 %q0, %q1, %q2, %q3, %shf, %m_tile, %m_new, %alpha, %p_l, %l_tile, %inv_l;",
        "    .reg .f32 %s0, %s1, %s2, %s3;",
        "    .reg .f32 %o0_0, %o0_1, %o1_0, %o1_1, %o2_0, %o2_1, %o3_0, %o3_1;",
        "    .reg .f32 %m0, %m1, %m2, %m3, %l0, %l1, %l2, %l3;",
        "    .reg .f32 %p0, %p1, %p2, %p3;",
        "    .reg .f32 %kv0, %kv1, %kv2, %kv3, %kv4, %kv5, %kv6, %kv7;",
        "    .reg .f32 %exp_x, %exp_kf, %exp_r, %exp_p;",
        "    .reg .pred %p_ok, %p_gk, %p_kloop, %p_wactive, %p_ractive, %p_jloop, %p_first, %p_uf, %p_jvalid;",
        "",
        "    ld.param.u64 %pqkv, [p_qkv];",
        "    ld.param.u64 %pout, [p_out];",
        "    ld.param.u32 %T, [p_t];",
        "    ld.param.u32 %H, [p_h];",
        "",
        "    shl.b32 %D, %H, 6;",
        "    mul.lo.u32 %stride_qkv, %D, 3;",
        "    mul.wide.u32 %stride_d_b, %D, 4;",
        "",
        "    mov.u32 %q_blk, %ctaid.x;",
        "    mov.u32 %h, %ctaid.y;",
        "    mov.u32 %b, %ctaid.z;",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    and.b32 %lane, %r_tid, 31;",
        "",
        "    // 32 query rows per CTA, 4 query rows per warp",
        "    shl.b32 %tmp_u0, %q_blk, 5;",  # q_blk * 32
        "    shl.b32 %tmp_u1, %warp, 2;",   # warp * 4
        "    add.u32 %qi_base, %tmp_u0, %tmp_u1;",
        "    add.u32 %q_max, %tmp_u0, 31;",
        "    sub.u32 %tmp_u1, %T, 1;",
        "    min.u32 %q_max, %q_max, %tmp_u1;",
        "",
        "    // Base pointers for (b, h)",
        "    mul.lo.u32 %tmp_u1, %b, %T;",
        "    mul.wide.u32 %off64, %tmp_u1, %stride_qkv;",
        "    shl.b32 %k_row, %h, 6;",
        "    cvt.u64.u32 %ptr, %k_row;",
        "    add.u64 %off64, %off64, %ptr;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %q_base, %pqkv, %off64;",
        "    add.u64 %k_base, %q_base, %stride_d_b;",
        "    add.u64 %v_base, %k_base, %stride_d_b;",
        "",
        "    mul.wide.u32 %off64, %tmp_u1, %D;",
        "    add.u64 %off64, %off64, %ptr;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %o_base, %pout, %off64;",
        "",
        "    // Tile loader coordinates: 256 threads load 32 x 64 floats (8 floats/thread = 2 x v4)",
        "    shr.u32 %k_row, %r_tid, 3;",
        "    and.b32 %tmp_u1, %r_tid, 7;",
        "    shl.b32 %k_col, %tmp_u1, 3;",
        "    mad.lo.u32 %tmp_u1, %k_row, 68, %k_col;",
        "    shl.b32 %tmp_u1, %tmp_u1, 2;",
        "    mov.u32 %sm_v_wr, smem_v;",
        "    add.u32 %sm_v_wr, %sm_v_wr, %tmp_u1;",
        "",
        "    // Collaborative load of Q[q_blk*32 .. q_blk*32+31, 0..63] into smem_q[32][68]",
        "    mov.u32 %sm_q_rd, smem_q;",
        "    add.u32 %sm_q_rd, %sm_q_rd, %tmp_u1;",  # reuse %sm_q_rd temporarily as Q write addr
        "    add.u32 %gk, %tmp_u0, %k_row;",
        "    setp.lt.u32 %p_ok, %gk, %T;",
        "    @!%p_ok bra L_Q_ZERO;",
        "    mul.wide.u32 %off64, %gk, %stride_qkv;",
        "    cvt.u64.u32 %ptr, %k_col;",
        "    add.u64 %off64, %off64, %ptr;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %ptr, %q_base, %off64;",
        "    ld.global.v4.f32 {%kv0, %kv1, %kv2, %kv3}, [%ptr];",
        "    ld.global.v4.f32 {%kv4, %kv5, %kv6, %kv7}, [%ptr+16];",
        "    st.shared.v4.f32 [%sm_q_rd], {%kv0, %kv1, %kv2, %kv3};",
        "    st.shared.v4.f32 [%sm_q_rd+16], {%kv4, %kv5, %kv6, %kv7};",
        "    bra L_Q_BAR;",
        "L_Q_ZERO:",
        f"    mov.f32 %kv0, {_F32_ZERO_HEX}; mov.f32 %kv1, {_F32_ZERO_HEX};",
        f"    mov.f32 %kv2, {_F32_ZERO_HEX}; mov.f32 %kv3, {_F32_ZERO_HEX};",
        "    st.shared.v4.f32 [%sm_q_rd], {%kv0, %kv1, %kv2, %kv3};",
        "    st.shared.v4.f32 [%sm_q_rd+16], {%kv0, %kv1, %kv2, %kv3};",
        "L_Q_BAR:",
        "    bar.sync 0;",
        "",
        "    // Precompute permanent SMEM pointers for this warp/lane",
        "    mov.u32 %tmp_u0, smem_q;",
        "    mul.lo.u32 %tmp_u1, %warp, 1088;",  # warp * 4 * 68 * 4 B = warp * 1088 B
        "    add.u32 %sm_q_rd, %tmp_u0, %tmp_u1;",
        "    mov.u32 %tmp_u0, smem_p;",
        "    shl.b32 %tmp_u1, %warp, 9;",       # warp * 32 * 4 * 4 B = warp * 512 B
        "    add.u32 %sm_p_base, %tmp_u0, %tmp_u1;",
        "    shl.b32 %tmp_u0, %lane, 4;",       # lane * 4 floats * 4 B = lane * 16 B (transposed smem_p[j][r])
        "    add.u32 %sm_p_lane, %sm_p_base, %tmp_u0;",
        "    shl.b32 %tmp_u0, %lane, 2;",
        "    mov.u32 %tmp_u1, smem_k;",
        "    add.u32 %sm_k_rd, %tmp_u1, %tmp_u0;",
        "    mad.lo.u32 %tmp_u1, %k_col, 36, %k_row;",
        "    shl.b32 %tmp_u1, %tmp_u1, 2;",
        "    mov.u32 %tmp_u0, smem_k;",
        "    add.u32 %sm_k_wr, %tmp_u0, %tmp_u1;",
        "",
        "    // Initialize 4 query rows' online softmax state and accumulators",
    ]
    for r in range(4):
        lines.append(
            f"    mov.f32 %o{r}_0, {_F32_ZERO_HEX}; mov.f32 %o{r}_1, {_F32_ZERO_HEX}; "
            f"mov.f32 %l{r}, {_F32_ZERO_HEX}; mov.f32 %m{r}, {_F32_NEG_INF_HEX};"
        )
    lines.extend(
        [
            "",
            "    mov.u32 %k_start, 0;",
            "L_KV_LOOP:",
            "    setp.le.u32 %p_kloop, %k_start, %q_max;",
            "    @!%p_kloop bra L_EPILOGUE;",
            "",
            "    // Collaborative load of K (transposed smem_k[d][j]) and V (smem_v[j][d])",
            "    add.u32 %gk, %k_start, %k_row;",
            "    setp.lt.u32 %p_gk, %gk, %T;",
            "    @!%p_gk bra L_KV_ZERO;",
            "    mul.wide.u32 %off64, %gk, %stride_qkv;",
            "    cvt.u64.u32 %ptr, %k_col;",
            "    add.u64 %off64, %off64, %ptr;",
            "    shl.b64 %off64, %off64, 2;",
            "    add.u64 %ptr, %k_base, %off64;",
            "    ld.global.v4.f32 {%kv0, %kv1, %kv2, %kv3}, [%ptr];",
            "    ld.global.v4.f32 {%kv4, %kv5, %kv6, %kv7}, [%ptr+16];",
        ]
    )
    for r in range(8):
        lines.append(f"    st.shared.f32 [%sm_k_wr+{r * 144}], %kv{r};")
    lines.extend(
        [
            "    add.u64 %ptr, %v_base, %off64;",
            "    ld.global.v4.f32 {%kv0, %kv1, %kv2, %kv3}, [%ptr];",
            "    ld.global.v4.f32 {%kv4, %kv5, %kv6, %kv7}, [%ptr+16];",
            "    st.shared.v4.f32 [%sm_v_wr], {%kv0, %kv1, %kv2, %kv3};",
            "    st.shared.v4.f32 [%sm_v_wr+16], {%kv4, %kv5, %kv6, %kv7};",
            "    bra L_KV_BAR1;",
            "L_KV_ZERO:",
            f"    mov.f32 %kv0, {_F32_ZERO_HEX}; mov.f32 %kv1, {_F32_ZERO_HEX};",
            f"    mov.f32 %kv2, {_F32_ZERO_HEX}; mov.f32 %kv3, {_F32_ZERO_HEX};",
        ]
    )
    for r in range(8):
        lines.append(f"    st.shared.f32 [%sm_k_wr+{r * 144}], %kv0;")
    lines.extend(
        [
            "    st.shared.v4.f32 [%sm_v_wr], {%kv0, %kv1, %kv2, %kv3};",
            "    st.shared.v4.f32 [%sm_v_wr+16], {%kv0, %kv1, %kv2, %kv3};",
            "L_KV_BAR1:",
            "    bar.sync 0;",
            "",
            "    // Skip tile if warp's max valid query row < k_start or qi_base >= T",
            "    add.u32 %tmp_u0, %qi_base, 3;",
            "    sub.u32 %tmp_u1, %T, 1;",
            "    min.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    setp.lt.u32 %p_wactive, %qi_base, %T;",
            "    setp.le.and.u32 %p_wactive, %k_start, %tmp_u0, %p_wactive;",
            "    @!%p_wactive bra L_TILE_END;",
            "    sub.u32 %tmp_u1, %tmp_u0, %k_start;",
            "    add.u32 %tmp_u1, %tmp_u1, 1;",
            "    min.u32 %j_lim_max, %tmp_u1, 32;",
            "",
            "    // 4-row QK^T: 16 iterations of d+=4, reusing each K load 4x across all 4 query rows (0 shuffles)",
            f"    mov.f32 %s0, {_F32_ZERO_HEX}; mov.f32 %s1, {_F32_ZERO_HEX};",
            f"    mov.f32 %s2, {_F32_ZERO_HEX}; mov.f32 %s3, {_F32_ZERO_HEX};",
            "    mov.u32 %qk_q, %sm_q_rd;",
            "    mov.u32 %qk_k, %sm_k_rd;",
            "    mov.u32 %d_off, 0;",
            "L_QK_DLOOP:",
            "    setp.lt.u32 %p_jloop, %d_off, 64;",
            "    @!%p_jloop bra L_QK_DONE;",
            "    ld.shared.f32 %kv0, [%qk_k];",
            "    ld.shared.f32 %kv1, [%qk_k+144];",
            "    ld.shared.f32 %kv2, [%qk_k+288];",
            "    ld.shared.f32 %kv3, [%qk_k+432];",
        ]
    )
    for r in range(4):
        lines.append(f"    ld.shared.v4.f32 {{%q0, %q1, %q2, %q3}}, [%qk_q+{r * 272}];")
        for k_sub in range(4):
            lines.append(f"    fma.rn.f32 %s{r}, %q{k_sub}, %kv{k_sub}, %s{r};")
    lines.extend(
        [
            "    add.u32 %qk_q, %qk_q, 16;",
            "    add.u32 %qk_k, %qk_k, 576;",
            "    add.u32 %d_off, %d_off, 4;",
            "    bra L_QK_DLOOP;",
            "L_QK_DONE:",
        ]
    )

    # Per-row online softmax for r = 0..3 -> writes transposed smem_p[warp][lane][r]
    for r in range(4):
        p_off = r * 4
        lines.extend(
            [
                f"    // Row {r} online softmax",
                f"    add.u32 %qi_r, %qi_base, {r};",
                "    setp.lt.u32 %p_ractive, %qi_r, %T;",
                "    setp.le.and.u32 %p_ractive, %k_start, %qi_r, %p_ractive;",
                f"    @!%p_ractive bra L_R{r}_ZERO;",
                "    sub.u32 %tmp_u0, %qi_r, %k_start;",
                "    add.u32 %tmp_u0, %tmp_u0, 1;",
                "    min.u32 %j_lim, %tmp_u0, 32;",
                "    setp.lt.u32 %p_jvalid, %lane, %j_lim;",
                f"    mul.rn.f32 %s{r}, %s{r}, {scale_hex};",
                f"    selp.f32 %s{r}, %s{r}, {_F32_NEG_INF_HEX}, %p_jvalid;",
                f"    mov.f32 %m_tile, %s{r};",
            ]
        )
        for delta in (16, 8, 4, 2, 1):
            lines.append(f"    shfl.sync.bfly.b32 %shf, %m_tile, {delta}, 31, 0xffffffff;")
            lines.append("    max.NaN.f32 %m_tile, %m_tile, %shf;")
        lines.extend(
            [
                "    setp.eq.u32 %p_first, %k_start, 0;",
                f"    max.NaN.f32 %m_new, %m{r}, %m_tile;",
                "    selp.f32 %m_new, %m_tile, %m_new, %p_first;",
                f"    sub.rn.f32 %exp_x, %m{r}, %m_new;",
            ]
        )
        _emit_exact_exp_neg_f32(
            lines,
            "%exp_x",
            "%alpha",
            kf="%exp_kf",
            r="%exp_r",
            p="%exp_p",
            ki="%exp_ki",
            ubits="%exp_ubits",
            p_uf="%p_uf",
        )
        lines.extend(
            [
                f"    selp.f32 %alpha, {_F32_ZERO_HEX}, %alpha, %p_first;",
                f"    mul.rn.f32 %l{r}, %l{r}, %alpha;",
                f"    mul.rn.f32 %o{r}_0, %o{r}_0, %alpha;",
                f"    mul.rn.f32 %o{r}_1, %o{r}_1, %alpha;",
                f"    mov.f32 %m{r}, %m_new;",
                f"    sub.rn.f32 %exp_x, %s{r}, %m_new;",
            ]
        )
        _emit_exact_exp_neg_f32(
            lines,
            "%exp_x",
            "%p_l",
            kf="%exp_kf",
            r="%exp_r",
            p="%exp_p",
            ki="%exp_ki",
            ubits="%exp_ubits",
            p_uf="%p_uf",
        )
        lines.extend(
            [
                f"    selp.f32 %p_l, %p_l, {_F32_ZERO_HEX}, %p_jvalid;",
                f"    st.shared.f32 [%sm_p_lane+{p_off}], %p_l;",
                "    mov.f32 %l_tile, %p_l;",
            ]
        )
        for delta in (16, 8, 4, 2, 1):
            lines.append(f"    shfl.sync.bfly.b32 %shf, %l_tile, {delta}, 31, 0xffffffff;")
            lines.append("    add.rn.f32 %l_tile, %l_tile, %shf;")
        lines.extend(
            [
                f"    add.rn.f32 %l{r}, %l{r}, %l_tile;",
                f"    bra L_R{r}_DONE;",
                f"L_R{r}_ZERO:",
                f"    mov.f32 %p_l, {_F32_ZERO_HEX};",
                f"    st.shared.f32 [%sm_p_lane+{p_off}], %p_l;",
                f"L_R{r}_DONE:",
            ]
        )

    lines.extend(
        [
            "    bar.warp.sync 0xffffffff;",
            "",
            "    // 4-row unrolled-by-4 PV: load V once, reuse 4x across all 4 query rows!",
            "    mov.u32 %tmp_u0, smem_v;",
            "    shl.b32 %tmp_u1, %lane, 2;",
            "    add.u32 %sm_v_rd, %tmp_u0, %tmp_u1;",
            "    mov.u32 %j, 0;",
            "L_PV_LOOP:",
            "    setp.lt.u32 %p_jloop, %j, %j_lim_max;",
            "    @!%p_jloop bra L_TILE_END;",
            "    shl.b32 %tmp_u0, %j, 4;",
            "    add.u32 %tmp_u0, %sm_p_base, %tmp_u0;",
        ]
    )
    for jj in range(4):
        v_off = jj * 272
        lines.append(f"    ld.shared.v4.f32 {{%p0, %p1, %p2, %p3}}, [%tmp_u0+{jj * 16}];")
        lines.append(f"    ld.shared.f32 %kv0, [%sm_v_rd+{v_off}];")
        lines.append(f"    ld.shared.f32 %kv1, [%sm_v_rd+{v_off + 128}];")
        for r in range(4):
            lines.append(f"    fma.rn.f32 %o{r}_0, %p{r}, %kv0, %o{r}_0;")
            lines.append(f"    fma.rn.f32 %o{r}_1, %p{r}, %kv1, %o{r}_1;")
    lines.extend(
        [
            "    add.u32 %sm_v_rd, %sm_v_rd, 1088;",
            "    add.u32 %j, %j, 4;",
            "    bra L_PV_LOOP;",
            "",
            "L_TILE_END:",
            "    bar.sync 0;",
            "    add.u32 %k_start, %k_start, 32;",
            "    bra L_KV_LOOP;",
            "",
            "L_EPILOGUE:",
        ]
    )
    for r in range(4):
        lines.extend(
            [
                f"    add.u32 %qi_r, %qi_base, {r};",
                "    setp.lt.u32 %p_ok, %qi_r, %T;",
                f"    @!%p_ok bra L_ST_{r}_DONE;",
                f"    div.rn.f32 %inv_l, {_F32_ONE_HEX}, %l{r};",
                f"    mul.rn.f32 %o{r}_0, %o{r}_0, %inv_l;",
                f"    mul.rn.f32 %o{r}_1, %o{r}_1, %inv_l;",
                "    mul.wide.u32 %off64, %qi_r, %D;",
                "    cvt.u64.u32 %ptr, %lane;",
                "    add.u64 %off64, %off64, %ptr;",
                "    shl.b64 %off64, %off64, 2;",
                "    add.u64 %ptr, %o_base, %off64;",
                f"    st.global.f32 [%ptr], %o{r}_0;",
                f"    st.global.f32 [%ptr+128], %o{r}_1;",
                f"L_ST_{r}_DONE:",
            ]
        )
    lines.extend(["    ret;", "}", ""])
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Kernel 7: xent_nll_argmax_f32  online exact FP32 NLL + argmax + isfinite
# ---------------------------------------------------------------------------


def generate_xent_nll_argmax_f32_ptx(target: str) -> tuple[str, str]:
    """Generate 128-bit vectorized (``ld.global.v4.f32``) exact FP32 online LSE NLL, lowest-index argmax, and nonfinite detector.

    Handles arbitrary unaligned row bases (e.g. ``V=50257``, where consecutive rows start at
    ``+0, +4, +8, +12 mod 16``) via a branch-light head-peel (0..3 scalars) -> 16-byte-aligned
    ``ld.global.v4.f32`` main loop -> tail-peel (0..3 scalars), with exact IEEE-754 FP32 math and
    ``0 B`` spills across ``sm_120a`` / ``sm_100f`` / ``sm_103f``.
    """
    kname = "sleek_exact_xent_nll_argmax_f32"
    lines: list[str] = [
        f".version {_PTX_VERSION}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_logits,",
        "    .param .u64 p_targets,",
        "    .param .u64 p_nll,",
        "    .param .u64 p_argmax,",
        "    .param .u64 p_nonfinite,",
        "    .param .u32 p_v",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 16 .f32 smem_m[8];",
        "    .shared .align 16 .f32 smem_s[8];",
        "    .shared .align 16 .u32 smem_idx[8];",
        "    .shared .align 16 .u32 smem_nf[8];",
        "    .reg .u64 %plog, %ptgt, %pnll, %parg, %pnf, %row_ptr, %aligned_ptr, %off64, %ptr;",
        "    .reg .u32 %V, %row, %r_tid, %lane, %warp, %head, %rem, %n_vec, %vec_end, %vi, %v_base, %v_tail;",
        "    .reg .u32 %idx_t, %idx_b, %idx4, %nf_t, %nf_b;",
        "    .reg .u32 %u_bits, %sm_ptr, %tmp_u0, %exp_ubits, %tgt;",
        "    .reg .s32 %exp_ki;",
        "    .reg .f32 %val, %v0, %v1, %v2, %v3, %m4, %m_t, %s_t, %m_b, %s_b, %m_hi, %m_lo, %s_hi, %s_lo;",
        "    .reg .f32 %exp_x, %exp_kf, %exp_r, %exp_p, %exp_out;",
        "    .reg .f32 %log_s, %lse, %tgt_val, %nll;",
        "    .reg .pred %p_ok, %p_gt, %p_eq, %p_lt_idx, %p_take_b, %p_nf, %p_uf;",
        "    .reg .pred %p_sa0, %p_sb0, %p_ge, %p_l0, %p_w0, %p_t0, %p_tgt_ok;",
        "",
        "    ld.param.u64 %plog, [p_logits];",
        "    ld.param.u64 %ptgt, [p_targets];",
        "    ld.param.u64 %pnll, [p_nll];",
        "    ld.param.u64 %parg, [p_argmax];",
        "    ld.param.u64 %pnf, [p_nonfinite];",
        "    ld.param.u32 %V, [p_v];",
        "",
        "    mov.u32 %row, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    setp.eq.u32 %p_l0, %lane, 0;",
        "    setp.eq.u32 %p_w0, %warp, 0;",
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "",
        "    mul.wide.u32 %off64, %row, %V;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %row_ptr, %plog, %off64;",
        "",
        f"    mov.f32 %m_t, {_F32_NEG_INF_HEX};",
        f"    mov.f32 %s_t, {_F32_ZERO_HEX};",
        "    mov.u32 %idx_t, 2147483647;",
        "    mov.u32 %nf_t, 0;",
        "",
        "    // Compute 16-byte alignment peel: head in [0..3], n_vec full v4 loads, tail in [0..3]",
        "    cvt.u32.u64 %tmp_u0, %row_ptr;",
        "    and.b32 %tmp_u0, %tmp_u0, 15;",
        "    sub.u32 %head, 16, %tmp_u0;",
        "    and.b32 %head, %head, 15;",
        "    shr.u32 %head, %head, 2;",
        "    min.u32 %head, %head, %V;",
        "    sub.u32 %rem, %V, %head;",
        "    shr.u32 %n_vec, %rem, 2;",
        "    shl.b32 %tmp_u0, %n_vec, 2;",
        "    add.u32 %vec_end, %head, %tmp_u0;",
        "    cvt.u64.u32 %off64, %head;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %aligned_ptr, %row_ptr, %off64;",
        "",
        "    // 1. Head peel [0, head): at most 3 elements, handled by threads 0..head-1",
        "    setp.lt.u32 %p_ok, %r_tid, %head;",
        "    @!%p_ok bra L_V4_INIT;",
        "    cvt.u64.u32 %off64, %r_tid;",
        "    shl.b64 %off64, %off64, 2;",
        "    add.u64 %ptr, %row_ptr, %off64;",
        "    ld.global.f32 %val, [%ptr];",
        "    mov.b32 %u_bits, %val;",
        "    and.b32 %u_bits, %u_bits, 0x7F800000;",
        "    setp.eq.u32 %p_nf, %u_bits, 0x7F800000;",
        "    selp.u32 %nf_t, 1, 0, %p_nf;",
        "    mov.f32 %m_t, %val;",
        f"    mov.f32 %s_t, {_F32_ONE_HEX};",
        "    mov.u32 %idx_t, %r_tid;",
        "",
        "    // 2. Main 128-bit ld.global.v4.f32 loop over 16B-aligned [head, vec_end)",
        "L_V4_INIT:",
        "    mov.u32 %vi, %r_tid;",
        "L_V4_LOOP:",
        "    setp.lt.u32 %p_ok, %vi, %n_vec;",
        "    @!%p_ok bra L_TAIL;",
        "    cvt.u64.u32 %off64, %vi;",
        "    shl.b64 %off64, %off64, 4;",
        "    add.u64 %ptr, %aligned_ptr, %off64;",
        "    ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%ptr];",
    ]
    for lane_k in range(4):
        lines.extend(
            [
                f"    mov.b32 %u_bits, %v{lane_k};",
                "    and.b32 %u_bits, %u_bits, 0x7F800000;",
                "    setp.eq.u32 %p_nf, %u_bits, 0x7F800000;",
                "    selp.u32 %tmp_u0, 1, 0, %p_nf;",
                "    or.b32 %nf_t, %nf_t, %tmp_u0;",
            ]
        )
    lines.extend(
        [
            "    shl.b32 %tmp_u0, %vi, 2;",
            "    add.u32 %v_base, %head, %tmp_u0;",
            "    mov.f32 %m4, %v0;",
            "    mov.u32 %idx4, %v_base;",
            "    setp.gt.f32 %p_gt, %v1, %m4;",
            "    add.u32 %tmp_u0, %v_base, 1;",
            "    selp.f32 %m4, %v1, %m4, %p_gt;",
            "    selp.u32 %idx4, %tmp_u0, %idx4, %p_gt;",
            "    setp.gt.f32 %p_gt, %v2, %m4;",
            "    add.u32 %tmp_u0, %v_base, 2;",
            "    selp.f32 %m4, %v2, %m4, %p_gt;",
            "    selp.u32 %idx4, %tmp_u0, %idx4, %p_gt;",
            "    setp.gt.f32 %p_gt, %v3, %m4;",
            "    add.u32 %tmp_u0, %v_base, 3;",
            "    selp.f32 %m4, %v3, %m4, %p_gt;",
            "    selp.u32 %idx4, %tmp_u0, %idx4, %p_gt;",
            f"    setp.eq.f32 %p_sa0, %s_t, {_F32_ZERO_HEX};",
            "    @%p_sa0 bra L_V4_FIRST;",
            "    setp.gt.f32 %p_gt, %m4, %m_t;",
            "    @!%p_gt bra L_V4_ACCUM;",
            "    sub.rn.f32 %exp_x, %m_t, %m4;",
        ]
    )
    _emit_exact_exp_neg_f32(
        lines,
        "%exp_x",
        "%exp_out",
        kf="%exp_kf",
        r="%exp_r",
        p="%exp_p",
        ki="%exp_ki",
        ubits="%exp_ubits",
        p_uf="%p_uf",
    )
    lines.extend(
        [
            "    mul.rn.f32 %s_t, %s_t, %exp_out;",
            "L_V4_FIRST:",
            "    mov.f32 %m_t, %m4;",
            "    mov.u32 %idx_t, %idx4;",
            "L_V4_ACCUM:",
        ]
    )
    for lane_k in range(4):
        lines.append(f"    sub.rn.f32 %exp_x, %v{lane_k}, %m_t;")
        _emit_exact_exp_neg_f32(
            lines,
            "%exp_x",
            "%exp_out",
            kf="%exp_kf",
            r="%exp_r",
            p="%exp_p",
            ki="%exp_ki",
            ubits="%exp_ubits",
            p_uf="%p_uf",
        )
        lines.append("    add.rn.f32 %s_t, %s_t, %exp_out;")
    lines.extend(
        [
            "    add.u32 %vi, %vi, 256;",
            "    bra L_V4_LOOP;",
            "",
            "    // 3. Tail peel [vec_end, V): at most 3 scalar elements",
            "L_TAIL:",
            "    add.u32 %v_tail, %vec_end, %r_tid;",
            "    setp.lt.u32 %p_ok, %v_tail, %V;",
            "    @!%p_ok bra L_WARP_RED;",
            "    cvt.u64.u32 %off64, %v_tail;",
            "    shl.b64 %off64, %off64, 2;",
            "    add.u64 %ptr, %row_ptr, %off64;",
            "    ld.global.f32 %val, [%ptr];",
            "    mov.b32 %u_bits, %val;",
            "    and.b32 %u_bits, %u_bits, 0x7F800000;",
            "    setp.eq.u32 %p_nf, %u_bits, 0x7F800000;",
            "    selp.u32 %tmp_u0, 1, 0, %p_nf;",
            "    or.b32 %nf_t, %nf_t, %tmp_u0;",
            f"    setp.eq.f32 %p_sa0, %s_t, {_F32_ZERO_HEX};",
            "    @!%p_sa0 bra L_TAIL_MERGE;",
            "    mov.f32 %m_t, %val;",
            f"    mov.f32 %s_t, {_F32_ONE_HEX};",
            "    mov.u32 %idx_t, %v_tail;",
            "    bra L_WARP_RED;",
            "L_TAIL_MERGE:",
            "    setp.gt.f32 %p_gt, %val, %m_t;",
            "    @%p_gt bra L_TAIL_NEW_MAX;",
            "    sub.rn.f32 %exp_x, %val, %m_t;",
        ]
    )
    _emit_exact_exp_neg_f32(
        lines,
        "%exp_x",
        "%exp_out",
        kf="%exp_kf",
        r="%exp_r",
        p="%exp_p",
        ki="%exp_ki",
        ubits="%exp_ubits",
        p_uf="%p_uf",
    )
    lines.extend(
        [
            "    add.rn.f32 %s_t, %s_t, %exp_out;",
            "    bra L_WARP_RED;",
            "L_TAIL_NEW_MAX:",
            "    sub.rn.f32 %exp_x, %m_t, %val;",
        ]
    )
    _emit_exact_exp_neg_f32(
        lines,
        "%exp_x",
        "%exp_out",
        kf="%exp_kf",
        r="%exp_r",
        p="%exp_p",
        ki="%exp_ki",
        ubits="%exp_ubits",
        p_uf="%p_uf",
    )
    lines.extend(
        [
            f"    fma.rn.f32 %s_t, %s_t, %exp_out, {_F32_ONE_HEX};",
            "    mov.f32 %m_t, %val;",
            "    mov.u32 %idx_t, %v_tail;",
            "",
            "L_WARP_RED:",
        ]
    )

    def _emit_merge_step(delta: int, tag: str) -> None:
        lines.extend(
            [
                f"    shfl.sync.bfly.b32 %m_b, %m_t, {delta}, 31, 0xffffffff;",
                f"    shfl.sync.bfly.b32 %s_b, %s_t, {delta}, 31, 0xffffffff;",
                f"    shfl.sync.bfly.b32 %idx_b, %idx_t, {delta}, 31, 0xffffffff;",
                f"    shfl.sync.bfly.b32 %nf_b, %nf_t, {delta}, 31, 0xffffffff;",
                "    or.b32 %nf_t, %nf_t, %nf_b;",
                f"    setp.eq.f32 %p_sb0, %s_b, {_F32_ZERO_HEX};",
                f"    @%p_sb0 bra L_MRG_DONE_{tag};",
                f"    setp.eq.f32 %p_sa0, %s_t, {_F32_ZERO_HEX};",
                f"    @!%p_sa0 bra L_MRG_BOTH_{tag};",
                "    mov.f32 %m_t, %m_b;",
                "    mov.f32 %s_t, %s_b;",
                "    mov.u32 %idx_t, %idx_b;",
                f"    bra L_MRG_DONE_{tag};",
                f"L_MRG_BOTH_{tag}:",
                "    setp.gt.f32 %p_gt, %m_b, %m_t;",
                "    setp.eq.f32 %p_eq, %m_b, %m_t;",
                "    setp.lt.and.u32 %p_lt_idx, %idx_b, %idx_t, %p_eq;",
                "    or.pred %p_take_b, %p_gt, %p_lt_idx;",
                "    selp.u32 %idx_t, %idx_b, %idx_t, %p_take_b;",
                "    setp.ge.f32 %p_ge, %m_t, %m_b;",
                "    selp.f32 %m_hi, %m_t, %m_b, %p_ge;",
                "    selp.f32 %m_lo, %m_b, %m_t, %p_ge;",
                "    selp.f32 %s_hi, %s_t, %s_b, %p_ge;",
                "    selp.f32 %s_lo, %s_b, %s_t, %p_ge;",
                "    sub.rn.f32 %exp_x, %m_lo, %m_hi;",
            ]
        )
        _emit_exact_exp_neg_f32(
            lines,
            "%exp_x",
            "%exp_out",
            kf="%exp_kf",
            r="%exp_r",
            p="%exp_p",
            ki="%exp_ki",
            ubits="%exp_ubits",
            p_uf="%p_uf",
        )
        lines.extend(
            [
                "    fma.rn.f32 %s_t, %s_lo, %exp_out, %s_hi;",
                "    mov.f32 %m_t, %m_hi;",
                f"L_MRG_DONE_{tag}:",
            ]
        )

    for delta in (16, 8, 4, 2, 1):
        _emit_merge_step(delta, f"W{delta}")

    lines.extend(
        [
            "    @!%p_l0 bra L_CTA_BAR;",
            "    shl.b32 %tmp_u0, %warp, 2;",
            "    mov.u32 %sm_ptr, smem_m;   add.u32 %sm_ptr, %sm_ptr, %tmp_u0; st.shared.f32 [%sm_ptr], %m_t;",
            "    mov.u32 %sm_ptr, smem_s;   add.u32 %sm_ptr, %sm_ptr, %tmp_u0; st.shared.f32 [%sm_ptr], %s_t;",
            "    mov.u32 %sm_ptr, smem_idx; add.u32 %sm_ptr, %sm_ptr, %tmp_u0; st.shared.u32 [%sm_ptr], %idx_t;",
            "    mov.u32 %sm_ptr, smem_nf;  add.u32 %sm_ptr, %sm_ptr, %tmp_u0; st.shared.u32 [%sm_ptr], %nf_t;",
            "L_CTA_BAR:",
            "    bar.sync 0;",
            "    @!%p_w0 bra L_EXIT;",
            f"    mov.f32 %m_t, {_F32_NEG_INF_HEX};",
            f"    mov.f32 %s_t, {_F32_ZERO_HEX};",
            "    mov.u32 %idx_t, 2147483647;",
            "    mov.u32 %nf_t, 0;",
            "    setp.lt.u32 %p_ok, %lane, 8;",
            "    @!%p_ok bra L_W0_RED;",
            "    shl.b32 %tmp_u0, %lane, 2;",
            "    mov.u32 %sm_ptr, smem_m;   add.u32 %sm_ptr, %sm_ptr, %tmp_u0; ld.shared.f32 %m_t, [%sm_ptr];",
            "    mov.u32 %sm_ptr, smem_s;   add.u32 %sm_ptr, %sm_ptr, %tmp_u0; ld.shared.f32 %s_t, [%sm_ptr];",
            "    mov.u32 %sm_ptr, smem_idx; add.u32 %sm_ptr, %sm_ptr, %tmp_u0; ld.shared.u32 %idx_t, [%sm_ptr];",
            "    mov.u32 %sm_ptr, smem_nf;  add.u32 %sm_ptr, %sm_ptr, %tmp_u0; ld.shared.u32 %nf_t, [%sm_ptr];",
            "L_W0_RED:",
        ]
    )
    for delta in (4, 2, 1):
        _emit_merge_step(delta, f"C{delta}")

    lines.extend(
        [
            "    @!%p_t0 bra L_EXIT;",
            "    setp.ne.u32 %p_nf, %nf_t, 0;",
            "    @%p_nf st.global.u32 [%pnf], 1;",
            "    cvt.u64.u32 %off64, %row;",
            "    shl.b64 %off64, %off64, 2;",
            "    add.u64 %ptr, %parg, %off64;",
            "    st.global.u32 [%ptr], %idx_t;",
            "    add.u64 %ptr, %ptgt, %off64;",
            "    ld.global.u32 %tgt, [%ptr];",
            "    setp.lt.u32 %p_tgt_ok, %tgt, %V;",
            f"    mov.f32 %nll, {_F32_ZERO_HEX};",
            "    @!%p_tgt_ok bra L_ST_NLL;",
        ]
    )
    _emit_exact_log_pos_f32(
        lines,
        "%s_t",
        "%log_s",
        u32_a="%u_bits",
        u32_b="%tmp_u0",
        s32_e="%exp_ki",
        f_a="%exp_x",
        f_b="%exp_kf",
        f_c="%exp_r",
        f_d="%exp_p",
    )
    lines.extend(
        [
            "    add.rn.f32 %lse, %m_t, %log_s;",
            "    cvt.u64.u32 %ptr, %tgt;",
            "    shl.b64 %ptr, %ptr, 2;",
            "    add.u64 %ptr, %row_ptr, %ptr;",
            "    ld.global.f32 %tgt_val, [%ptr];",
            "    sub.rn.f32 %nll, %lse, %tgt_val;",
            "L_ST_NLL:",
            "    add.u64 %ptr, %pnll, %off64;",
            "    st.global.f32 [%ptr], %nll;",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


# ---------------------------------------------------------------------------
# Kernel Registry, Cross-Arch Compilation & Caching
# ---------------------------------------------------------------------------

_KERNEL_GENERATORS: dict[str, Any] = {
    "sgemm_f32_nt_bias": generate_sgemm_f32_nt_bias_ptx,
    "embed_add_f32": generate_embed_add_f32_ptx,
    "layernorm_f32": generate_layernorm_f32_ptx,
    "gelu_tanh_f32": generate_gelu_tanh_f32_ptx,
    "add_f32": generate_add_f32_ptx,
    "causal_math_sdpa_f32": generate_causal_math_sdpa_f32_ptx,
    "xent_nll_argmax_f32": generate_xent_nll_argmax_f32_ptx,
}


def verify_all_kernels_compile(
    targets: Sequence[str] = SUPPORTED_PTX_TARGETS,
) -> dict[str, dict[str, dict[str, int]]]:
    """Compile and lint all 7 exact FP32 PTX kernels across targets in parallel, asserting ``0 B`` spills."""
    items: list[tuple[str, str, ptx.CompilePtxSpec]] = []
    report: dict[str, dict[str, dict[str, int]]] = {}
    for tgt in targets:
        tgt_s = str(tgt)
        report[tgt_s] = {}
        for short_name, gen_fn in _KERNEL_GENERATORS.items():
            _, ptx_src = gen_fn(tgt_s)
            items.append(
                (
                    tgt_s,
                    short_name,
                    ptx.CompilePtxSpec(
                        ptx_src=ptx_src,
                        target=tgt_s,
                        allow_spill=False,
                        lint=True,
                    ),
                )
            )
    compiled = ptx.compile_ptx_batch([sp for _, _, sp in items])
    for (tgt_s, short_name, _), (_, stats) in zip(items, compiled, strict=True):
        report[tgt_s][short_name] = dict(stats)
    return report


@functools.lru_cache(maxsize=8)
def _get_compiled_kernels(target: str) -> dict[str, ptx.NativeKernel]:
    """Compile once and cache ``NativeKernel`` handles for all 7 exact FP32 kernels."""
    kernels: dict[str, ptx.NativeKernel] = {}
    for short_name, gen_fn in _KERNEL_GENERATORS.items():
        kname, ptx_src = gen_fn(target)

        def _build(_src: str = ptx_src, _tgt: str = target) -> bytes:
            cubin, _ = ptx.compile_ptx_to_cubin(
                _src,
                _tgt,
                allow_spill=False,
                lint=True,
            )
            return cubin

        kernels[short_name] = ptx.get_native_kernel(
            "gpt2_124m_exact_fp32",
            (short_name, target),
            kname,
            _build,
        )
    return kernels


# ---------------------------------------------------------------------------
# State Dict Normalization & Dataset Loaders
# ---------------------------------------------------------------------------


def _to_f32_contiguous(val: Any) -> np.ndarray:
    """Convert any NumPy array or Sleek Tensor (FP32 / BF16 / FP16, CPU or CUDA) to contiguous FP32 NumPy."""
    if isinstance(val, np.ndarray):
        if val.dtype == np.uint16:
            return np.ascontiguousarray(bf16_u16_to_f32(val), dtype=np.float32)
        return np.ascontiguousarray(val, dtype=np.float32)
    arr = val.cpu().numpy()
    if hasattr(val, "dtype") and str(val.dtype.name) == "bfloat16":
        return np.ascontiguousarray(bf16_u16_to_f32(arr.view(np.uint16)), dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def normalize_gpt2_state_dict(
    ref_sd: Mapping[str, Any],
    cfg: GPT2Config | None = None,
) -> dict[str, np.ndarray]:
    """Normalize any GPT-2 124M state dict (ref FP32, Sleek BF16/FP32, HostPolyakEMA) to canonical FP32 NumPy.

    Accepts:
      - ``wte.weight`` of shape ``[50257, D]`` or ``[50304, D]`` (sliced to ``[:vocab_size]``),
      - Either fused ``blocks.{i}.attn.c_attn.{weight,bias}`` OR split ``q_proj``/``k_proj``/``v_proj``,
      - NumPy arrays (``float32``, ``uint16`` BF16 raw bits, ``float16``, ``float64``) or ``sleek.Tensor``s.
    """
    c = cfg if cfg is not None else GPT2Config()
    d = int(c.n_embd)
    inter = int(c.mlp_inter)
    v_sz = int(c.vocab_size)
    seq_len = int(c.seq_len)

    wte_raw = _to_f32_contiguous(ref_sd["wte.weight"])
    if wte_raw.ndim != 2 or wte_raw.shape[0] < v_sz or wte_raw.shape[1] != d:
        raise ValueError(f"Expected wte.weight shape [>={v_sz}, {d}], got {wte_raw.shape}")
    wte = np.ascontiguousarray(wte_raw[:v_sz], dtype=np.float32)

    wpe = _to_f32_contiguous(ref_sd["wpe.weight"])
    if wpe.shape != (seq_len, d):
        raise ValueError(f"Expected wpe.weight shape ({seq_len}, {d}), got {wpe.shape}")

    out: dict[str, np.ndarray] = {
        "wte.weight": wte,
        "wpe.weight": wpe,
    }
    for i in range(int(c.n_layer)):
        p = f"blocks.{i}"
        out[f"{p}.ln_1.weight"] = _to_f32_contiguous(ref_sd[f"{p}.ln_1.weight"])
        out[f"{p}.ln_1.bias"] = _to_f32_contiguous(ref_sd[f"{p}.ln_1.bias"])

        if f"{p}.attn.c_attn.weight" in ref_sd:
            c_attn_w = _to_f32_contiguous(ref_sd[f"{p}.attn.c_attn.weight"])
            c_attn_b = _to_f32_contiguous(ref_sd[f"{p}.attn.c_attn.bias"])
        else:
            c_attn_w = np.ascontiguousarray(
                np.concatenate(
                    [
                        _to_f32_contiguous(ref_sd[f"{p}.attn.q_proj.weight"]),
                        _to_f32_contiguous(ref_sd[f"{p}.attn.k_proj.weight"]),
                        _to_f32_contiguous(ref_sd[f"{p}.attn.v_proj.weight"]),
                    ],
                    axis=0,
                ),
                dtype=np.float32,
            )
            c_attn_b = np.ascontiguousarray(
                np.concatenate(
                    [
                        _to_f32_contiguous(ref_sd[f"{p}.attn.q_proj.bias"]),
                        _to_f32_contiguous(ref_sd[f"{p}.attn.k_proj.bias"]),
                        _to_f32_contiguous(ref_sd[f"{p}.attn.v_proj.bias"]),
                    ],
                    axis=0,
                ),
                dtype=np.float32,
            )
        if c_attn_w.shape != (3 * d, d) or c_attn_b.shape != (3 * d,):
            raise ValueError(f"{p}.attn.c_attn bad shapes: w={c_attn_w.shape}, b={c_attn_b.shape}")
        out[f"{p}.attn.c_attn.weight"] = c_attn_w
        out[f"{p}.attn.c_attn.bias"] = c_attn_b

        out[f"{p}.attn.c_proj.weight"] = _to_f32_contiguous(ref_sd[f"{p}.attn.c_proj.weight"])
        out[f"{p}.attn.c_proj.bias"] = _to_f32_contiguous(ref_sd[f"{p}.attn.c_proj.bias"])
        out[f"{p}.ln_2.weight"] = _to_f32_contiguous(ref_sd[f"{p}.ln_2.weight"])
        out[f"{p}.ln_2.bias"] = _to_f32_contiguous(ref_sd[f"{p}.ln_2.bias"])

        c_fc_w = _to_f32_contiguous(ref_sd[f"{p}.mlp.c_fc.weight"])
        c_fc_b = _to_f32_contiguous(ref_sd[f"{p}.mlp.c_fc.bias"])
        c_proj_w = _to_f32_contiguous(ref_sd[f"{p}.mlp.c_proj.weight"])
        c_proj_b = _to_f32_contiguous(ref_sd[f"{p}.mlp.c_proj.bias"])
        if c_fc_w.shape != (inter, d) or c_fc_b.shape != (inter,):
            raise ValueError(f"{p}.mlp.c_fc bad shapes: w={c_fc_w.shape}, b={c_fc_b.shape}")
        if c_proj_w.shape != (d, inter) or c_proj_b.shape != (d,):
            raise ValueError(f"{p}.mlp.c_proj bad shapes: w={c_proj_w.shape}, b={c_proj_b.shape}")
        out[f"{p}.mlp.c_fc.weight"] = c_fc_w
        out[f"{p}.mlp.c_fc.bias"] = c_fc_b
        out[f"{p}.mlp.c_proj.weight"] = c_proj_w
        out[f"{p}.mlp.c_proj.bias"] = c_proj_b

    out["ln_f.weight"] = _to_f32_contiguous(ref_sd["ln_f.weight"])
    out["ln_f.bias"] = _to_f32_contiguous(ref_sd["ln_f.bias"])
    return out


def load_lambada_openai_json(path: str | Path) -> list[dict[str, Any]]:
    """Load pre-tokenized LAMBADA OpenAI items from ``/data/eval/lambada_openai_gpt2.json``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items_raw = raw["items"] if isinstance(raw, dict) and "items" in raw else raw
    out: list[dict[str, Any]] = []
    for it in items_raw:
        ct = it["ctx_toks"] if "ctx_toks" in it else it["context_tokens"]
        tt = it["tgt_toks"] if "tgt_toks" in it else it["target_tokens"]
        out.append(
            {
                "ctx_toks": [int(x) for x in ct],
                "tgt_toks": [int(x) for x in tt],
                "max_len": min(SEQ_LEN, len(ct) + len(tt)),
            }
        )
    return out


def load_wikitext103_tokens_npy(path: str | Path) -> np.ndarray:
    """Load pre-tokenized WikiText-103 tokens from ``/data/eval/wikitext103_raw_val_gpt2.npy``."""
    arr = np.load(Path(path), allow_pickle=False)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D WikiText-103 token array, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.int32)


def _extract_lambada_ct_tt(item: Mapping[str, Any]) -> tuple[list[int], list[int]]:
    ct = item["ctx_toks"] if "ctx_toks" in item else item["context_tokens"]
    tt = item["tgt_toks"] if "tgt_toks" in item else item["target_tokens"]
    return list(ct), list(tt)


# ---------------------------------------------------------------------------
# Reusable Pure-PTX Exact FP32 Forward Engine
# ---------------------------------------------------------------------------


def _default_lm_head_chunk_tokens(device: str) -> int:
    """Pick FP32 LM-head logit chunk size by GPU VRAM (8192 on >=32 GiB / B200, 2048 on 16 GiB GPUs)."""
    if str(device).startswith("cuda"):
        try:
            total_mem = int(sleek.cuda.get_device_properties().total_memory)
            if total_mem >= 32 * (1 << 30):
                return 8192
        except (OSError, RuntimeError, AttributeError, sleek.CudaError):
            pass
    return 2048


class GPT2ExactFP32Engine:
    """Reusable pure-PTX exact IEEE-754 FP32 (zero-TF32) GPU forward engine for GPT-2 124M.

    Allocates GPU weights and scratch workspaces once and reuses them across batches and checkpoints.
    """

    def __init__(
        self,
        cfg: GPT2Config | None = None,
        *,
        device: str = "cuda",
        target: str | None = None,
        lm_head_chunk_tokens: int | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else GPT2Config()
        if int(self.cfg.head_dim) != 64:
            raise ValueError(f"GPT2ExactFP32Engine requires head_dim=64, got {self.cfg.head_dim}")
        self.device = str(device)
        resolved = target if target is not None else ptx.resolve_target()
        if resolved is None:
            raise RuntimeError("Could not resolve CUDA target architecture for PTX compilation")
        self.target = str(resolved)
        self.lm_head_chunk_tokens = (
            max(1, int(lm_head_chunk_tokens))
            if lm_head_chunk_tokens is not None
            else _default_lm_head_chunk_tokens(self.device)
        )
        self._kernels = _get_compiled_kernels(self.target)

        # Persistent GPU weight buffers (allocated on first load_state_dict)
        self._weights: dict[str, sleek.Tensor] = {}
        self._loaded = False

        # Reusable dynamic activation & output workspaces
        self._cap_tokens = 0
        self._tok_buf: sleek.Tensor | None = None
        self._tgt_buf: sleek.Tensor | None = None
        self._x_buf: sleek.Tensor | None = None
        self._ln_buf: sleek.Tensor | None = None
        self._qkv_buf: sleek.Tensor | None = None
        self._attn_buf: sleek.Tensor | None = None
        self._proj_buf: sleek.Tensor | None = None
        self._mlp_buf: sleek.Tensor | None = None
        self._nll_buf: sleek.Tensor | None = None
        self._arg_buf: sleek.Tensor | None = None
        self._nf_buf: sleek.Tensor = sleek.zeros((1,), dtype=sleek.uint32, device=self.device)

        self._cap_logits_rows = 0
        self._logits_buf: sleek.Tensor | None = None

    def load_state_dict(self, ref_sd: Mapping[str, Any]) -> None:
        """Load FP32/BF16 weights into GPU FP32 buffers (reuses existing allocations when present)."""
        sd = normalize_gpt2_state_dict(ref_sd, self.cfg)
        if not self._weights:
            for k, arr in sd.items():
                self._weights[k] = sleek.from_numpy(arr).to(self.device)
        else:
            for k, arr in sd.items():
                self._weights[k].copy_(sleek.from_numpy(arr))
        sleek.cuda.synchronize()
        self._loaded = True

    def _ensure_token_capacity(self, m: int) -> None:
        if m <= self._cap_tokens:
            return
        d = int(self.cfg.n_embd)
        inter = int(self.cfg.mlp_inter)
        self._tok_buf = ptx.alloc_empty((m,), sleek.int32, device=self.device)
        self._tgt_buf = ptx.alloc_empty((m,), sleek.int32, device=self.device)
        self._x_buf = ptx.alloc_empty((m, d), sleek.float32, device=self.device)
        self._ln_buf = ptx.alloc_empty((m, d), sleek.float32, device=self.device)
        self._qkv_buf = ptx.alloc_empty((m, 3 * d), sleek.float32, device=self.device)
        self._attn_buf = ptx.alloc_empty((m, d), sleek.float32, device=self.device)
        self._proj_buf = ptx.alloc_empty((m, d), sleek.float32, device=self.device)
        self._mlp_buf = ptx.alloc_empty((m, inter), sleek.float32, device=self.device)
        self._nll_buf = ptx.alloc_empty((m,), sleek.float32, device=self.device)
        self._arg_buf = ptx.alloc_empty((m,), sleek.int32, device=self.device)
        self._cap_tokens = m

    def _ensure_logits_capacity(self, rows: int) -> None:
        if rows <= self._cap_logits_rows:
            return
        v_sz = int(self.cfg.vocab_size)
        self._logits_buf = ptx.alloc_empty((rows, v_sz), sleek.float32, device=self.device)
        self._cap_logits_rows = rows

    def _launch_sgemm(
        self,
        a_ptr: int,
        b_ptr: int,
        bias_ptr: int,
        c_ptr: int,
        m: int,
        n: int,
        k: int,
        stream: Any,
    ) -> None:
        gm = (m + 63) // 64
        gn = (n + 127) // 128
        # L2-cache-friendly dispatch: iterate over smaller matrix along ctaid.x so larger matrix stays L2-resident!
        swap_mn = 1 if n > m else 0
        grid = (gm, gn, 1) if swap_mn else (gn, gm, 1)
        self._kernels["sgemm_f32_nt_bias"].launch(
            grid,
            (256, 1, 1),
            [
                ("u64", a_ptr),
                ("u64", b_ptr),
                ("u64", bias_ptr),
                ("u64", c_ptr),
                ("u32", m),
                ("u32", n),
                ("u32", k),
                ("u32", swap_mn),
            ],
            stream=stream,
        )

    def _run_hidden_on_stream(self, b: int, t: int, stream: Any) -> int:
        """Run exact FP32 GPT-2 trunk on ``self._tok_buf[:b*t]``, returning device ptr to final ``ln_f`` output."""
        if not self._loaded:
            raise RuntimeError("GPT2ExactFP32Engine.load_state_dict() must be called before forward")
        c = self.cfg
        m = b * t
        d = int(c.n_embd)
        h = int(c.n_head)
        inter = int(c.mlp_inter)
        eps = float(c.ln_eps)
        w = self._weights

        assert self._tok_buf is not None
        assert self._x_buf is not None and self._ln_buf is not None
        assert self._qkv_buf is not None and self._attn_buf is not None
        assert self._proj_buf is not None and self._mlp_buf is not None

        x_ptr = int(self._x_buf.data_ptr())
        ln_ptr = int(self._ln_buf.data_ptr())
        qkv_ptr = int(self._qkv_buf.data_ptr())
        attn_ptr = int(self._attn_buf.data_ptr())
        proj_ptr = int(self._proj_buf.data_ptr())
        mlp_ptr = int(self._mlp_buf.data_ptr())
        tok_ptr = int(self._tok_buf.data_ptr())

        k_emb = self._kernels["embed_add_f32"]
        k_ln = self._kernels["layernorm_f32"]
        k_sdpa = self._kernels["causal_math_sdpa_f32"]
        k_gelu = self._kernels["gelu_tanh_f32"]
        k_add = self._kernels["add_f32"]

        # 1. wte[tok] + wpe[pos]
        k_emb.launch(
            (m, 1, 1),
            (256, 1, 1),
            [
                ("u64", int(w["wte.weight"].data_ptr())),
                ("u64", int(w["wpe.weight"].data_ptr())),
                ("u64", tok_ptr),
                ("u64", x_ptr),
                ("u32", t),
                ("u32", d),
            ],
            stream=stream,
        )

        add_grid = ((m * d + 1023) // 1024, 1, 1)
        gelu_grid = ((m * inter + 255) // 256, 1, 1)
        sdpa_grid = ((t + 31) // 32, h, b)

        # 2. Transformer blocks
        for i in range(int(c.n_layer)):
            p = f"blocks.{i}"
            # Pre-LN 1
            k_ln.launch(
                (m, 1, 1),
                (256, 1, 1),
                [
                    ("u64", x_ptr),
                    ("u64", int(w[f"{p}.ln_1.weight"].data_ptr())),
                    ("u64", int(w[f"{p}.ln_1.bias"].data_ptr())),
                    ("u64", ln_ptr),
                    ("u32", d),
                    ("f32", eps),
                ],
                stream=stream,
            )
            # QKV projection: [m, d] @ [3d, d]^T + bias
            self._launch_sgemm(
                ln_ptr,
                int(w[f"{p}.attn.c_attn.weight"].data_ptr()),
                int(w[f"{p}.attn.c_attn.bias"].data_ptr()),
                qkv_ptr,
                m,
                3 * d,
                d,
                stream,
            )
            # Exact FP32 Causal Math SDPA: qkv[b, t, 3d] -> attn[b, t, d]
            k_sdpa.launch(
                sdpa_grid,
                (256, 1, 1),
                [("u64", qkv_ptr), ("u64", attn_ptr), ("u32", t), ("u32", h)],
                stream=stream,
            )
            # Output projection + residual add
            self._launch_sgemm(
                attn_ptr,
                int(w[f"{p}.attn.c_proj.weight"].data_ptr()),
                int(w[f"{p}.attn.c_proj.bias"].data_ptr()),
                proj_ptr,
                m,
                d,
                d,
                stream,
            )
            k_add.launch(
                add_grid,
                (256, 1, 1),
                [("u64", x_ptr), ("u64", proj_ptr), ("u64", x_ptr), ("u32", m * d)],
                stream=stream,
            )

            # Pre-LN 2
            k_ln.launch(
                (m, 1, 1),
                (256, 1, 1),
                [
                    ("u64", x_ptr),
                    ("u64", int(w[f"{p}.ln_2.weight"].data_ptr())),
                    ("u64", int(w[f"{p}.ln_2.bias"].data_ptr())),
                    ("u64", ln_ptr),
                    ("u32", d),
                    ("f32", eps),
                ],
                stream=stream,
            )
            # MLP c_fc + GELU(tanh) + c_proj + residual add
            self._launch_sgemm(
                ln_ptr,
                int(w[f"{p}.mlp.c_fc.weight"].data_ptr()),
                int(w[f"{p}.mlp.c_fc.bias"].data_ptr()),
                mlp_ptr,
                m,
                inter,
                d,
                stream,
            )
            k_gelu.launch(
                gelu_grid,
                (256, 1, 1),
                [("u64", mlp_ptr), ("u64", mlp_ptr), ("u32", m * inter)],
                stream=stream,
            )
            self._launch_sgemm(
                mlp_ptr,
                int(w[f"{p}.mlp.c_proj.weight"].data_ptr()),
                int(w[f"{p}.mlp.c_proj.bias"].data_ptr()),
                proj_ptr,
                m,
                d,
                inter,
                stream,
            )
            k_add.launch(
                add_grid,
                (256, 1, 1),
                [("u64", x_ptr), ("u64", proj_ptr), ("u64", x_ptr), ("u32", m * d)],
                stream=stream,
            )

        # 3. Final LayerNorm -> ln_ptr
        k_ln.launch(
            (m, 1, 1),
            (256, 1, 1),
            [
                ("u64", x_ptr),
                ("u64", int(w["ln_f.weight"].data_ptr())),
                ("u64", int(w["ln_f.bias"].data_ptr())),
                ("u64", ln_ptr),
                ("u32", d),
                ("f32", eps),
            ],
            stream=stream,
        )
        return ln_ptr

    def forward_logits(self, tok_ids: np.ndarray) -> np.ndarray:
        """Compute exact FP32 logits ``[B, T, vocab_size]`` as a NumPy FP32 array."""
        tok_arr = np.ascontiguousarray(tok_ids, dtype=np.int32)
        if tok_arr.ndim != 2:
            raise ValueError(f"tok_ids must be 2D [B, T], got shape {tok_arr.shape}")
        b, t = int(tok_arr.shape[0]), int(tok_arr.shape[1])
        m = b * t
        d = int(self.cfg.n_embd)
        v_sz = int(self.cfg.vocab_size)

        self._ensure_token_capacity(m)
        self._ensure_logits_capacity(m)
        assert self._tok_buf is not None and self._logits_buf is not None

        stream = sleek.cuda.current_stream()
        tok_host = sleek.from_numpy(tok_arr.reshape(-1))
        sleek.cuda.memcpy_batch(
            [int(self._tok_buf.data_ptr())],
            [int(tok_host.data_ptr())],
            [m * 4],
            stream=stream,
        )
        ln_ptr = self._run_hidden_on_stream(b, t, stream)
        self._launch_sgemm(
            ln_ptr,
            int(self._weights["wte.weight"].data_ptr()),
            0,
            int(self._logits_buf.data_ptr()),
            m,
            v_sz,
            d,
            stream,
        )
        sleek.cuda.synchronize()
        full = self._logits_buf.cpu().numpy()
        return np.ascontiguousarray(full[:m, :v_sz].reshape(b, t, v_sz), dtype=np.float32)

    def forward_nll_argmax(
        self,
        tok_ids: np.ndarray,
        targets: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Run exact FP32 forward + chunked LM head + fused NLL/argmax/isfinite.

        Returns ``(nll[B, T] float32, argmax[B, T] int32, has_nonfinite_logits bool)``.
        Targets ``< 0`` skip NLL (output ``0.0``) while still checking ``isfinite`` across all ``V`` logits.
        """
        tok_arr = np.ascontiguousarray(tok_ids, dtype=np.int32)
        tgt_arr = np.ascontiguousarray(targets, dtype=np.int32)
        if tok_arr.ndim != 2 or tgt_arr.shape != tok_arr.shape:
            raise ValueError(f"Expected matching 2D tok_ids {tok_arr.shape} and targets {tgt_arr.shape}")
        b, t = int(tok_arr.shape[0]), int(tok_arr.shape[1])
        m = b * t
        d = int(self.cfg.n_embd)
        v_sz = int(self.cfg.vocab_size)
        chunk_m = min(m, self.lm_head_chunk_tokens)

        self._ensure_token_capacity(m)
        self._ensure_logits_capacity(chunk_m)
        assert self._tok_buf is not None and self._tgt_buf is not None
        assert self._nll_buf is not None and self._arg_buf is not None
        assert self._logits_buf is not None

        stream = sleek.cuda.current_stream()
        tok_host = sleek.from_numpy(tok_arr.reshape(-1))
        tgt_host = sleek.from_numpy(tgt_arr.reshape(-1))
        self._nf_buf.zero_()
        sleek.cuda.memcpy_batch(
            [int(self._tok_buf.data_ptr()), int(self._tgt_buf.data_ptr())],
            [int(tok_host.data_ptr()), int(tgt_host.data_ptr())],
            [m * 4, m * 4],
            stream=stream,
        )

        ln_ptr = self._run_hidden_on_stream(b, t, stream)
        wte_ptr = int(self._weights["wte.weight"].data_ptr())
        logits_ptr = int(self._logits_buf.data_ptr())
        tgt_base = int(self._tgt_buf.data_ptr())
        nll_base = int(self._nll_buf.data_ptr())
        arg_base = int(self._arg_buf.data_ptr())
        nf_ptr = int(self._nf_buf.data_ptr())
        k_xent = self._kernels["xent_nll_argmax_f32"]

        for off in range(0, m, chunk_m):
            rows = min(chunk_m, m - off)
            self._launch_sgemm(
                ln_ptr + off * d * 4,
                wte_ptr,
                0,
                logits_ptr,
                rows,
                v_sz,
                d,
                stream,
            )
            k_xent.launch(
                (rows, 1, 1),
                (256, 1, 1),
                [
                    ("u64", logits_ptr),
                    ("u64", tgt_base + off * 4),
                    ("u64", nll_base + off * 4),
                    ("u64", arg_base + off * 4),
                    ("u64", nf_ptr),
                    ("u32", v_sz),
                ],
                stream=stream,
            )

        sleek.cuda.synchronize()
        nll_np = self._nll_buf.cpu().numpy()[:m].reshape(b, t).copy()
        arg_np = self._arg_buf.cpu().numpy()[:m].reshape(b, t).copy()
        nf_flag = bool(int(self._nf_buf.cpu().numpy()[0]) != 0)
        return nll_np, arg_np, nf_flag

    def eval_lambada_openai(
        self,
        lambada_items: Sequence[Mapping[str, Any]],
        *,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """Evaluate LAMBADA OpenAI matching ``ref_bench_gpt2_124m_wsd_4k.py:544-598`` exactly."""
        t0 = time.perf_counter()
        seq_limit = int(self.cfg.seq_len)
        total = len(lambada_items)
        if total == 0:
            raise ValueError("lambada_items must be non-empty")

        def _item_max_len(idx: int) -> int:
            it = lambada_items[idx]
            if "max_len" in it:
                return int(it["max_len"])
            ct, tt = _extract_lambada_ct_tt(it)
            return min(seq_limit, len(ct) + len(tt))

        order = sorted(range(total), key=_item_max_len)
        total_nll = 0.0
        exact_hits = 0
        nonfinite = 0
        max_pdiff = 0.0

        for b_start in range(0, total, int(batch_size)):
            idxs = order[b_start : b_start + int(batch_size)]
            seqs: list[list[int]] = []
            ctx_lens: list[int] = []
            tgt_lens: list[int] = []
            for ii in idxs:
                ct, tt = _extract_lambada_ct_tt(lambada_items[ii])
                seq = ct + tt
                if len(seq) > seq_limit:
                    keep_ctx = max(1, seq_limit - len(tt))
                    ct = ct[-keep_ctx:]
                    seq = ct + tt
                seqs.append(seq)
                ctx_lens.append(len(ct))
                tgt_lens.append(len(tt))

            mlen = max(len(s) for s in seqs)
            b_cur = len(seqs)
            tok_np = np.zeros((b_cur, mlen), dtype=np.int32)
            for i, s in enumerate(seqs):
                tok_np[i, : len(s)] = s

            # Shifted targets: position t predicts tok[t+1]; last position mlen-1 has target=-1
            # so nonfinite check still covers ALL [b_cur, mlen, V] logits!
            tgt_np = np.full((b_cur, mlen), -1, dtype=np.int32)
            if mlen > 1:
                tgt_np[:, :-1] = tok_np[:, 1:]

            nll_mat, arg_mat, has_nf = self.forward_nll_argmax(tok_np, tgt_np)
            if has_nf:
                nonfinite += 1

            for i in range(b_cur):
                s_idx = ctx_lens[i] - 1
                e_idx = s_idx + tgt_lens[i]
                ex_nll = float(np.sum(nll_mat[i, s_idx:e_idx], dtype=np.float64))
                hit = bool(np.all(arg_mat[i, s_idx:e_idx] == tok_np[i, s_idx + 1 : e_idx + 1]))
                total_nll += ex_nll
                exact_hits += int(hit)
                if b_start == 0 and i < 4:
                    u_seq = np.asarray(seqs[i], dtype=np.int32).reshape(1, -1)
                    u_tgt = np.full_like(u_seq, -1)
                    if u_seq.shape[1] > 1:
                        u_tgt[:, :-1] = u_seq[:, 1:]
                    u_nll_mat, _, _ = self.forward_nll_argmax(u_seq, u_tgt)
                    u_nll = float(np.sum(u_nll_mat[0, s_idx:e_idx], dtype=np.float64))
                    max_pdiff = max(max_pdiff, abs(ex_nll - u_nll))

        mean_nll = total_nll / float(total)
        lambada_ppl = math.exp(min(mean_nll, 100.0))
        return {
            "lambada_ppl": float(lambada_ppl),
            "lambada_acc": float(exact_hits / float(total)),
            "lambada_exact_hits": int(exact_hits),
            "lambada_examples": int(total),
            "lambada_mean_word_nll": float(mean_nll),
            "lambada_nonfinite_logits": int(nonfinite),
            "lambada_max_batched_diff": float(max_pdiff),
            "eval_wall_s": round(time.perf_counter() - t0, 3),
        }

    def eval_wikitext103(
        self,
        wt103_tokens: np.ndarray,
        *,
        batch_size: int = 8,
    ) -> dict[str, Any]:
        """Evaluate WikiText-103 val PPL matching ``ref_bench_gpt2_124m_wsd_4k.py:600-625`` exactly."""
        t0 = time.perf_counter()
        seq_len = int(self.cfg.seq_len)
        toks = np.asarray(wt103_tokens, dtype=np.int32).reshape(-1)
        n_chunks = (int(toks.size) - 1) // seq_len
        if n_chunks <= 0:
            raise ValueError(f"wt103_tokens length {toks.size} too short for seq_len={seq_len}")

        wt_nll = 0.0
        wt_toks = 0
        nonfinite = 0
        for c_start in range(0, n_chunks, int(batch_size)):
            c_end = min(n_chunks, c_start + int(batch_size))
            xs = [toks[ci * seq_len : (ci + 1) * seq_len] for ci in range(c_start, c_end)]
            ys = [toks[ci * seq_len + 1 : (ci + 1) * seq_len + 1] for ci in range(c_start, c_end)]
            x_np = np.stack(xs, axis=0)
            y_np = np.stack(ys, axis=0)
            nll_mat, _, has_nf = self.forward_nll_argmax(x_np, y_np)
            if has_nf:
                nonfinite += 1
            wt_nll += float(np.sum(nll_mat, dtype=np.float64))
            wt_toks += int(y_np.size)

        mean_nll = wt_nll / float(max(1, wt_toks))
        wt103_ppl = math.exp(min(mean_nll, 100.0))
        return {
            "wikitext103_val_ppl": float(wt103_ppl),
            "wikitext103_val_tokens": int(wt_toks),
            "wikitext103_mean_nll": float(mean_nll),
            "wikitext103_nonfinite_logits": int(nonfinite),
            "eval_wall_s": round(time.perf_counter() - t0, 3),
        }

    def eval_fineweb_val_fp32(
        self,
        val_reader: Any,
        *,
        val_batches: int,
    ) -> dict[str, Any]:
        """Evaluate FineWeb validation loss in exact FP32 (optional diagnostic counterpart to BF16 val)."""
        t0 = time.perf_counter()
        if hasattr(val_reader, "reset"):
            val_reader.reset()
        fw_sum = 0.0
        total_toks = 0
        for _ in range(int(val_batches)):
            vx, vy = val_reader.next_microbatch()
            nll_mat, _, _ = self.forward_nll_argmax(vx, vy)
            fw_sum += float(np.mean(nll_mat, dtype=np.float64))
            total_toks += int(np.asarray(vy).size)
        return {
            "fineweb_val_loss": float(fw_sum / float(val_batches)),
            "fineweb_val_batches": int(val_batches),
            "fineweb_val_tokens": int(total_toks),
            "eval_wall_s": round(time.perf_counter() - t0, 3),
        }

    def close(self) -> None:
        self._weights.clear()
        self._tok_buf = None
        self._tgt_buf = None
        self._x_buf = None
        self._ln_buf = None
        self._qkv_buf = None
        self._attn_buf = None
        self._proj_buf = None
        self._mlp_buf = None
        self._nll_buf = None
        self._arg_buf = None
        self._logits_buf = None
        self._cap_tokens = 0
        self._cap_logits_rows = 0
        self._loaded = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> None:
        self.close()


# ---------------------------------------------------------------------------
# CUDA-Graphed Zero-PyTorch FineWeb-10B BF16 Validation Evaluator
# ---------------------------------------------------------------------------


def iter_packed_fineweb_val_batches(
    val_reader: Any,
    *,
    val_batches: int,
    eval_batch_size: int,
    seq_len: int,
):
    """Yield ``(x_cat[eval_bs, seq_len], y_cat[eval_bs, seq_len], valid_sub_batches, reader_bs)``.

    Concatenates ``pack_factor = eval_batch_size // reader_bs`` consecutive ``val_reader`` batches per
    step so ``eval_batch_size=64`` over a ``BS=16, consume_lookahead=True`` reader evaluates the **exact
    bit-identical** token stream as ``ref_bench``'s ``640 x 16 x 1024`` loop with 4x fewer graph launches.
    Any partial final pack pads trailing rows with ``targets = -100`` (``ignore_index``) so
    ``linear_cross_entropy`` averages strictly over valid tokens.
    """
    n_batches = int(val_batches)
    eval_bs = int(eval_batch_size)
    seq = int(seq_len)
    if n_batches <= 0:
        raise ValueError(f"val_batches must be > 0, got {val_batches}")
    if eval_bs <= 0:
        raise ValueError(f"eval_batch_size must be > 0, got {eval_batch_size}")

    consumed = 0
    reader_bs: int | None = None
    pack_factor: int | None = None
    while consumed < n_batches:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        target_take = pack_factor if pack_factor is not None else 1
        while len(xs) < target_take and consumed < n_batches:
            vx, vy = val_reader.next_microbatch()
            vx_arr = np.asarray(vx, dtype=np.int32)
            vy_arr = np.asarray(vy, dtype=np.int32)
            if vx_arr.ndim != 2 or int(vx_arr.shape[1]) != seq or vy_arr.shape != vx_arr.shape:
                raise ValueError(
                    f"Reader batch shape {vx_arr.shape}/{vy_arr.shape} incompatible with seq_len={seq}"
                )
            cur_bs = int(vx_arr.shape[0])
            if reader_bs is None:
                reader_bs = cur_bs
                if eval_bs < reader_bs or (eval_bs % reader_bs) != 0:
                    raise ValueError(
                        f"FineWebValEvaluator batch_size={eval_bs} must be a positive multiple of "
                        f"val_reader batch_size={reader_bs}"
                    )
                pack_factor = eval_bs // reader_bs
                target_take = pack_factor
            elif cur_bs != reader_bs:
                raise ValueError(f"Inconsistent val_reader batch_size: got {cur_bs}, expected {reader_bs}")
            xs.append(vx_arr)
            ys.append(vy_arr)
            consumed += 1

        assert reader_bs is not None and pack_factor is not None
        valid_subs = len(xs)
        if pack_factor == 1:
            yield np.ascontiguousarray(xs[0], dtype=np.int32), np.ascontiguousarray(ys[0], dtype=np.int32), 1, reader_bs
        elif valid_subs == pack_factor:
            yield (
                np.ascontiguousarray(np.concatenate(xs, axis=0), dtype=np.int32),
                np.ascontiguousarray(np.concatenate(ys, axis=0), dtype=np.int32),
                valid_subs,
                reader_bs,
            )
        else:
            x_pad = np.zeros((eval_bs, seq), dtype=np.int32)
            y_pad = np.full((eval_bs, seq), -100, dtype=np.int32)
            n_valid_rows = valid_subs * reader_bs
            x_pad[:n_valid_rows] = np.concatenate(xs, axis=0)
            y_pad[:n_valid_rows] = np.concatenate(ys, axis=0)
            yield x_pad, y_pad, valid_subs, reader_bs


class FineWebValEvaluator:
    """Reusable CUDA-Graphed zero-PyTorch BF16 FineWeb validation evaluator.

    Uses ``gpt2_124m_sleek`` (``precision_mode="bf16"``) compiled forward-only via
    ``ag.value_and_grad(..., argnums=())`` and captured into a single uploaded ``CUDAGraph``
    (``capture_eval_step()``). Supports:
      - Zero-CSR forward-only batch upload (pre-allocated static zero ``tok_offsets``/``tok_pos``;
        avoids CPU ``argsort`` CSR construction on every val batch because forward-only
        ``_lower_embedding`` reads only ``wte.weight`` and ``input_ids``),
      - Multi-batch packing (e.g. ``batch_size=64`` packing 4 consecutive ``BS=16`` ``ref_bench``
        microbatches per graph launch -> 4x fewer launches & syncs with bit-identical token stream),
      - In-place ``load_state_dict()`` with zero re-capture across live & ``HostPolyakEMA`` weights.
    """

    def __init__(
        self,
        batch_size: int,
        cfg: GPT2Config | None = None,
        *,
        device: str = "cuda",
        enable_pdl: bool = True,
    ) -> None:
        base_cfg = cfg if cfg is not None else GPT2Config(precision_mode="bf16")
        # FineWeb val always evaluates in BF16 (matching ref_bench_gpt2_124m_wsd_4k.py BF16 autocast)
        self.cfg = dataclasses.replace(base_cfg, precision_mode="bf16")
        self.batch_size = int(batch_size)
        self.device = str(device)
        self.enable_pdl = bool(enable_pdl)

        # Allocate persistent GPU parameter tensors matching gpt2_124m_sleek's exact layout
        self._params: dict[str, sleek.Tensor] = init_gpt2_124m_params(self.cfg, seed=0, device=self.device)
        self._param_names: tuple[str, ...] = tuple(self._params.keys())
        self._param_dst_ptrs: list[int] = [int(self._params[k].data_ptr()) for k in self._param_names]
        self._param_nbytes: list[int] = [
            int(self._params[k].numel()) * int(self._params[k].element_size()) for k in self._param_names
        ]

        # Static wpe position indices & batch input GPU buffers + ring-buffered pinned host staging for
        # race-free overlapped HtoD + single-sync async loss DtoH accumulation.
        # tok_offsets / tok_pos stay static zeros on GPU (forward-only embedding never reads CSR!).
        self._static_in = make_gpt2_124m_static_inputs(self.cfg, self.batch_size, device=self.device)
        batch_specs = gpt2_124m_batch_specs(self.cfg, self.batch_size)
        self._batch_keys: tuple[str, ...] = tuple(batch_specs.keys())
        self._batch_gpu: dict[str, sleek.Tensor] = {
            k: sleek.zeros(shape, dtype=sleek.int32, device=self.device) for k, (shape, _) in batch_specs.items()
        }
        self._ring_slots = 4
        self._batch_host_ring: list[dict[str, sleek.Tensor]] = [
            {
                k: sleek.zeros(shape, dtype=sleek.int32, device="cpu", pin_memory=True)
                for k, (shape, _) in batch_specs.items()
            }
            for _ in range(self._ring_slots)
        ]
        self._batch_host_np_ring: list[dict[str, np.ndarray]] = [
            {k: slot_map[k].numpy() for k in self._batch_keys} for slot_map in self._batch_host_ring
        ]
        self._upload_done_events: list[Any] = [sleek.cuda.Event(enable_timing=False) for _ in range(self._ring_slots)]
        self._batch_host: dict[str, sleek.Tensor] = self._batch_host_ring[0]
        self._batch_host_np: dict[str, np.ndarray] = self._batch_host_np_ring[0]
        self._batch_dst_ptrs: list[int] = [int(self._batch_gpu[k].data_ptr()) for k in self._batch_keys]
        self._batch_ring_src_ptrs: list[list[int]] = [
            [int(slot_map[k].data_ptr()) for k in self._batch_keys] for slot_map in self._batch_host_ring
        ]
        self._batch_src_ptrs: list[int] = self._batch_ring_src_ptrs[0]
        self._batch_nbytes: list[int] = [int(self._batch_gpu[k].numel()) * 4 for k in self._batch_keys]
        # Fast forward-only upload list: ONLY input_ids and targets (zero CSR host prep or HtoD!)
        self._fwd_batch_keys: tuple[str, str] = ("input_ids", "targets")
        self._fwd_dst_ptrs: list[int] = [int(self._batch_gpu[k].data_ptr()) for k in self._fwd_batch_keys]
        self._fwd_ring_src_ptrs: list[list[int]] = [
            [int(slot_map[k].data_ptr()) for k in self._fwd_batch_keys] for slot_map in self._batch_host_ring
        ]
        self._fwd_src_ptrs: list[int] = self._fwd_ring_src_ptrs[0]
        self._fwd_nbytes: list[int] = [int(self._batch_gpu[k].numel()) * 4 for k in self._fwd_batch_keys]
        # Preallocated pinned host scalar loss buffer for zero-per-batch-sync async DtoH accumulation
        self._loss_host_cap = 640
        self._loss_host: sleek.Tensor | None = sleek.zeros(
            (self._loss_host_cap,), dtype=sleek.float32, device="cpu", pin_memory=True
        )
        self._loss_host_np: np.ndarray | None = self._loss_host.numpy()

        # Compile forward-only AutogradStep and capture CUDA Graph once
        all_inputs: dict[str, sleek.Tensor] = {**self._params, **self._static_in, **self._batch_gpu}
        specs = {k: (tuple(int(dim) for dim in v.shape), str(v.dtype.name)) for k, v in all_inputs.items()}
        loss_fn = build_gpt2_124m_loss_fn(self.cfg, self.batch_size)
        step = ag.value_and_grad(
            lambda *vs: loss_fn(**{v.name: v for v in vs}),
            specs=specs,
            argnums=(),
            optimize=True,
            act_grad_dtype="bfloat16",
        )
        self._runner = step.compile_gpu(all_inputs, device=self.device, enable_pdl=self.enable_pdl)
        # GPU batch buffers are already valid zeros -> capture forward-only CUDAGraph directly (no CSR build)
        self._runner.capture_eval_step(warmup=1)
        sleek.cuda.synchronize()
        self._loaded = False

    def _ensure_loss_host_capacity(self, needed: int) -> None:
        if self._loss_host is not None and self._loss_host_np is not None and needed <= self._loss_host_cap:
            return
        new_cap = max(int(needed), self._loss_host_cap * 2, 64)
        self._loss_host = sleek.zeros((new_cap,), dtype=sleek.float32, device="cpu", pin_memory=True)
        self._loss_host_np = self._loss_host.numpy()
        self._loss_host_cap = new_cap

    def _upload_ids_targets(self, input_ids: np.ndarray, targets: np.ndarray, *, slot: int = 0, stream: Any = None) -> None:
        """Upload only ``input_ids`` and ``targets`` (zero CPU CSR build; static zero ``tok_offsets``/``tok_pos``)."""
        host_np = self._batch_host_np_ring[slot]
        np.copyto(host_np["input_ids"], np.asarray(input_ids, dtype=np.int32).reshape(-1))
        np.copyto(host_np["targets"], np.asarray(targets, dtype=np.int32).reshape(-1))
        sleek.cuda.memcpy_batch(
            self._fwd_dst_ptrs,
            self._fwd_ring_src_ptrs[slot],
            self._fwd_nbytes,
            stream=sleek.cuda.current_stream() if stream is None else stream,
        )

    def _upload_microbatch(self, mb: Mapping[str, np.ndarray], *, slot: int = 0, stream: Any = None) -> None:
        host_np = self._batch_host_np_ring[slot]
        for k in self._batch_keys:
            np.copyto(host_np[k], mb[k])
        sleek.cuda.memcpy_batch(
            self._batch_dst_ptrs,
            self._batch_ring_src_ptrs[slot],
            self._batch_nbytes,
            stream=sleek.cuda.current_stream() if stream is None else stream,
        )

    def load_state_dict(self, ref_sd: Mapping[str, Any]) -> None:
        """Update persistent GPU parameters in-place (zero CUDAGraph re-capture)."""
        sd = normalize_gpt2_state_dict(ref_sd, self.cfg)
        cpu_params = from_gpt2_ref_numpy_dict(sd, self.cfg, device="cpu")
        src_tensors: list[sleek.Tensor] = []
        src_ptrs: list[int] = []
        for k in self._param_names:
            arr = np.ascontiguousarray(cpu_params[k])
            t_cpu = sleek.from_numpy(arr)
            src_tensors.append(t_cpu)
            src_ptrs.append(int(t_cpu.data_ptr()))
        sleek.cuda.memcpy_batch(
            self._param_dst_ptrs,
            src_ptrs,
            self._param_nbytes,
            stream=sleek.cuda.current_stream(),
        )
        sleek.cuda.synchronize()
        # Keep src_tensors alive until synchronized above
        del src_tensors
        self._loaded = True

    def eval_batches(
        self,
        val_reader: Any,
        *,
        val_batches: int,
        use_csr: bool = False,
    ) -> dict[str, Any]:
        """Replay captured forward-only CUDAGraph over ``val_batches`` batches from ``val_reader``.

        Automatically packs ``self.batch_size // val_reader.batch_size`` consecutive microbatches per
        graph replay (preserving exact ``ref_bench`` token stream & mean loss) and skips CPU CSR
        construction unless ``use_csr=True`` is explicitly requested for parity testing.
        """
        if not self._loaded:
            raise RuntimeError("FineWebValEvaluator.load_state_dict() must be called before eval_batches")
        t0 = time.perf_counter()
        if hasattr(val_reader, "reset"):
            val_reader.reset()
        n_batches = int(val_batches)
        if n_batches <= 0:
            raise ValueError(f"val_batches must be > 0, got {val_batches}")

        fw_weighted_sum = 0.0
        n_launches = 0
        reader_bs = self.batch_size
        stream = sleek.cuda.current_stream()
        loss_t = self._runner.loss_tensor()
        use_async_loss = str(loss_t.dtype.name) == "float32" and int(loss_t.element_size()) == 4
        valid_subs_list: list[int] = []
        loss_dev_ptr = int(loss_t.data_ptr())
        loss_host_base = 0
        if use_async_loss:
            self._ensure_loss_host_capacity(n_batches)
            assert self._loss_host is not None and self._loss_host_np is not None
            loss_host_base = int(self._loss_host.data_ptr())

        for x_cat, y_cat, valid_subs, cur_reader_bs in iter_packed_fineweb_val_batches(
            val_reader,
            val_batches=n_batches,
            eval_batch_size=self.batch_size,
            seq_len=int(self.cfg.seq_len),
        ):
            reader_bs = cur_reader_bs
            slot = n_launches % self._ring_slots
            if n_launches >= self._ring_slots:
                self._upload_done_events[slot].synchronize()
            if use_csr:
                mb = prepare_gpt2_microbatch(x_cat, y_cat, vocab_padded=self.cfg.vocab_padded)
                self._upload_microbatch(mb, slot=slot, stream=stream)
            else:
                self._upload_ids_targets(x_cat, y_cat, slot=slot, stream=stream)
            self._upload_done_events[slot].record(stream)
            self._runner.eval_step()
            if use_async_loss:
                sleek.cuda.memcpy_batch(
                    [loss_host_base + n_launches * 4],
                    [loss_dev_ptr],
                    [4],
                    stream=stream,
                )
                valid_subs_list.append(int(valid_subs))
            else:
                fw_weighted_sum += float(self._runner.loss()) * float(valid_subs)
            n_launches += 1

        sleek.cuda.synchronize()
        if use_async_loss and n_launches > 0:
            assert self._loss_host_np is not None
            losses_view = self._loss_host_np[:n_launches]
            for i, v_subs in enumerate(valid_subs_list):
                fw_weighted_sum += float(losses_view[i]) * float(v_subs)
        return {
            "fineweb_val_loss": float(fw_weighted_sum / float(n_batches)),
            "fineweb_val_batches": n_batches,
            "fineweb_val_tokens": int(n_batches * reader_bs * self.cfg.seq_len),
            "fineweb_val_graph_launches": int(n_launches),
            "fineweb_val_pack_factor": int(self.batch_size // reader_bs),
            "eval_wall_s": round(time.perf_counter() - t0, 3),
        }

    def close(self) -> None:
        if hasattr(self, "_runner") and self._runner is not None:
            with contextlib.suppress(Exception):
                self._runner.close()
            self._runner = None
        self._params.clear()
        self._static_in.clear()
        self._batch_gpu.clear()
        self._batch_host_ring.clear()
        self._batch_host_np_ring.clear()
        self._upload_done_events.clear()
        self._batch_host = {}
        self._batch_host_np = {}
        self._loss_host = None
        self._loss_host_np = None
        self._loaded = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Public Top-Level Functional Evaluators
# ---------------------------------------------------------------------------


def eval_lambada_openai_fp32(
    ref_sd: Mapping[str, Any],
    lambada_items: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
    device: str = "cuda",
    cfg: GPT2Config | None = None,
    engine: GPT2ExactFP32Engine | None = None,
    lm_head_chunk_tokens: int | None = None,
) -> dict[str, Any]:
    """Evaluate LAMBADA OpenAI under exact IEEE-754 FP32 MATH SDPA (zero TF32, zero PyTorch)."""
    if engine is not None:
        engine.load_state_dict(ref_sd)
        return engine.eval_lambada_openai(lambada_items, batch_size=batch_size)
    with GPT2ExactFP32Engine(cfg=cfg, device=device, lm_head_chunk_tokens=lm_head_chunk_tokens) as eng:
        eng.load_state_dict(ref_sd)
        return eng.eval_lambada_openai(lambada_items, batch_size=batch_size)


def eval_wikitext103_fp32(
    ref_sd: Mapping[str, Any],
    wt103_tokens: np.ndarray,
    *,
    batch_size: int = 8,
    device: str = "cuda",
    cfg: GPT2Config | None = None,
    engine: GPT2ExactFP32Engine | None = None,
    lm_head_chunk_tokens: int | None = None,
) -> dict[str, Any]:
    """Evaluate WikiText-103 val PPL under exact IEEE-754 FP32 MATH SDPA (zero TF32, zero PyTorch)."""
    if engine is not None:
        engine.load_state_dict(ref_sd)
        return engine.eval_wikitext103(wt103_tokens, batch_size=batch_size)
    with GPT2ExactFP32Engine(cfg=cfg, device=device, lm_head_chunk_tokens=lm_head_chunk_tokens) as eng:
        eng.load_state_dict(ref_sd)
        return eng.eval_wikitext103(wt103_tokens, batch_size=batch_size)


def eval_fineweb_val_bf16(
    ref_sd: Mapping[str, Any],
    val_reader: Any,
    *,
    val_batches: int,
    batch_size: int | None = None,
    device: str = "cuda",
    cfg: GPT2Config | None = None,
    evaluator: FineWebValEvaluator | None = None,
    use_csr: bool = False,
) -> dict[str, Any]:
    """Evaluate FineWeb-10B val loss via CUDA-Graphed zero-PyTorch Sleek BF16 forward."""
    bs = int(batch_size) if batch_size is not None else int(getattr(val_reader, "batch_size", 8))
    if evaluator is not None:
        evaluator.load_state_dict(ref_sd)
        return evaluator.eval_batches(val_reader, val_batches=val_batches, use_csr=use_csr)
    with FineWebValEvaluator(batch_size=bs, cfg=cfg, device=device) as ev:
        ev.load_state_dict(ref_sd)
        return ev.eval_batches(val_reader, val_batches=val_batches, use_csr=use_csr)


def eval_state_dict(
    ref_sd: Mapping[str, Any],
    *,
    val_reader: Any | None = None,
    val_batches: int = 0,
    lambada_items: Sequence[Mapping[str, Any]] | None = None,
    wt103_tokens: np.ndarray | None = None,
    device: str = "cuda",
    lambada_bs: int = 32,
    wt103_bs: int = 8,
    cfg: GPT2Config | None = None,
    fp32_engine: GPT2ExactFP32Engine | None = None,
    fw_evaluator: FineWebValEvaluator | None = None,
    lm_head_chunk_tokens: int | None = None,
) -> dict[str, Any]:
    """Full zero-PyTorch evaluation suite matching ``ref_bench_gpt2_124m_wsd_4k.py:eval_state_dict``."""
    t0 = time.perf_counter()
    out: dict[str, Any] = {}

    if val_reader is not None and int(val_batches) > 0:
        fw_res = eval_fineweb_val_bf16(
            ref_sd,
            val_reader,
            val_batches=int(val_batches),
            device=device,
            cfg=cfg,
            evaluator=fw_evaluator,
        )
        out["fineweb_val_loss"] = round(float(fw_res["fineweb_val_loss"]), 6)
        out["fineweb_val_batches"] = int(fw_res["fineweb_val_batches"])
        out["fineweb_val_tokens"] = int(fw_res["fineweb_val_tokens"])
        out["fineweb_val_graph_launches"] = int(fw_res.get("fineweb_val_graph_launches", val_batches))
        out["fineweb_eval_wall_s"] = float(fw_res.get("eval_wall_s", 0.0))

    if lambada_items is not None or wt103_tokens is not None:
        owned = fp32_engine is None
        eng = (
            fp32_engine
            if fp32_engine is not None
            else GPT2ExactFP32Engine(cfg=cfg, device=device, lm_head_chunk_tokens=lm_head_chunk_tokens)
        )
        try:
            eng.load_state_dict(ref_sd)
            if lambada_items is not None:
                lam = eng.eval_lambada_openai(lambada_items, batch_size=lambada_bs)
                out["lambada_ppl"] = round(float(lam["lambada_ppl"]), 4)
                out["lambada_ppl_exact"] = float(lam["lambada_ppl"])
                out["lambada_acc"] = round(float(lam["lambada_acc"]), 6)
                out["lambada_exact_hits"] = int(lam["lambada_exact_hits"])
                out["lambada_examples"] = int(lam["lambada_examples"])
                out["lambada_mean_word_nll"] = round(float(lam["lambada_mean_word_nll"]), 6)
                out["lambada_nonfinite_logits"] = int(lam["lambada_nonfinite_logits"])
                out["lambada_max_batched_diff"] = round(float(lam["lambada_max_batched_diff"]), 8)
                out["lambada_eval_wall_s"] = float(lam.get("eval_wall_s", 0.0))
            if wt103_tokens is not None:
                wt = eng.eval_wikitext103(wt103_tokens, batch_size=wt103_bs)
                out["wikitext103_val_ppl"] = round(float(wt["wikitext103_val_ppl"]), 4)
                out["wikitext103_val_ppl_exact"] = float(wt["wikitext103_val_ppl"])
                out["wikitext103_val_tokens"] = int(wt["wikitext103_val_tokens"])
                out["wikitext103_eval_wall_s"] = float(wt.get("eval_wall_s", 0.0))
            else:
                out["wikitext103_val_ppl"] = None
                out["wikitext103_val_tokens"] = 0
                out["wikitext103_eval_wall_s"] = 0.0
        finally:
            if owned:
                eng.close()

    out["eval_wall_s"] = round(time.perf_counter() - t0, 2)
    return out


__all__ = [
    "SUPPORTED_PTX_TARGETS",
    "FineWebValEvaluator",
    "GPT2ExactFP32Engine",
    "eval_fineweb_val_bf16",
    "eval_lambada_openai_fp32",
    "eval_state_dict",
    "eval_wikitext103_fp32",
    "generate_add_f32_ptx",
    "generate_causal_math_sdpa_f32_ptx",
    "generate_embed_add_f32_ptx",
    "generate_gelu_tanh_f32_ptx",
    "generate_layernorm_f32_ptx",
    "generate_sgemm_f32_nt_bias_ptx",
    "generate_xent_nll_argmax_f32_ptx",
    "iter_packed_fineweb_val_batches",
    "load_lambada_openai_json",
    "load_wikitext103_tokens_npy",
    "normalize_gpt2_state_dict",
    "verify_all_kernels_compile",
]
