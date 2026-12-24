# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Standalone Clean-Room Blackwell ``ZipSRAdamW`` (4-bit preconditioner-space SR) & ``TorchZipSRAdamW``.

Built strictly on Sleek's generic public primitives:
  - ``sleek.quant``: ``NF4_CODEBOOK``, ``supports_hw_bf16_sr``, ``lowbias32_np``,
    ``sr_f32_to_bf16_u16_np``, ``emit_ptx_lowbias32``, ``emit_ptx_decode16``,
    ``emit_ptx_bracket16``, ``emit_ptx_load_elem``, ``emit_ptx_store_param``.
  - ``sleek.autograd.StaticArenaOptimizer``: static 16-byte-aligned scalar arena, fused GPU
    L2 gradient-norm clipping, pure-PTX ``tick_u32``, ``set_lr``, ``grad_norm``, ``locality_domain``,
    and ``CUDAGraph``-safe checkpointing.
  - ``sleek.ptx``: ``compile_ptx_to_cubin``, ``NativeKernel``, ``resolve_target``, ``resolve_stream``,
    ``get_native_kernel``; and ``sleek.arena.{Arena, Layout}``.

Compresses AdamW optimizer state from ``12.0 B/param`` (FP32 master + m + v) down to
``~1.0625 B/param`` (``11.3x`` smaller) with:
  - 4-bit NormalFloat (NF4) first-moment quantization (``block_size=128``, optional targeted SR),
  - 4-bit Zero-Inclusive Preconditioner-Space Stochastic Rounding (``mode="zipsr"``, Update-SR)
    or Zero-Excluding EDEN calibration (``mode="ze_eden"``) or baseline state-space RTN
    (``mode="naive_rtn"``) for second moments,
  - Masterless BF16 parameter updates with unbiased stochastic rounding (native hardware
    ``cvt.rs.bf16x2.f32`` on ``sm_100a``/``sm_103a``; exact IEEE-safe software bit-add SR on
    ``sm_120a``/``sm_121a``/``sm_100f``/``sm_103f``),
  - 100% PyTorch-free core (``SLEEK_DSL_BLOCK=torch`` clean); ``TorchZipSRAdamW`` is resolved
    lazily via PEP 562 ``__getattr__`` only when explicitly requested.
"""
from __future__ import annotations

import functools
import importlib.util
import math
import struct
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import sleek
import sleek.autograd as ag
import sleek.quant as sq
from sleek.arena import Arena, Layout
from sleek.ptx import get_native_kernel, resolve_stream, resolve_target
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16


def _load_v4_ext_mod() -> Any:
    mod_name = "zipsr_v4_ext_ptx"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    path = Path(__file__).resolve().with_name("zipsr_v4_ext_ptx.py")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_v4_ext = _load_v4_ext_mod()
CAUTIOUS_COUNT_DESC_BYTES = _v4_ext.CAUTIOUS_COUNT_DESC_BYTES
ZIPSR_V4_EXT_BLOCKS_PER_WARP = _v4_ext.ZIPSR_V4_EXT_BLOCKS_PER_WARP
bf16_half_ulp_f32_np = _v4_ext.bf16_half_ulp_f32_np
compile_cast_bf16_to_f32_cubin = _v4_ext.compile_cast_bf16_to_f32_cubin
compile_fp32_master_adamw_mt_cubin = _v4_ext.compile_fp32_master_adamw_mt_cubin
compile_zero_u32_cubin = _v4_ext.compile_zero_u32_cubin
compile_zipsr_cautious_count_cubin = _v4_ext.compile_zipsr_cautious_count_cubin
compile_zipsr_v4_ext_cubin = _v4_ext.compile_zipsr_v4_ext_cubin
compile_zipsr_v4_ext_mt_cubin = _v4_ext.compile_zipsr_v4_ext_mt_cubin
encode_ulp_kahan_i8_np = _v4_ext.encode_ulp_kahan_i8_np
fp32_master_step_numpy_param = _v4_ext.fp32_master_step_numpy_param
generate_fp32_master_adamw_mt_ptx = _v4_ext.generate_fp32_master_adamw_mt_ptx
generate_zero_u32_ptx = _v4_ext.generate_zero_u32_ptx
generate_zipsr_cautious_count_ptx = _v4_ext.generate_zipsr_cautious_count_ptx
generate_zipsr_v4_ext_ptx = _v4_ext.generate_zipsr_v4_ext_ptx
zipsr_v4_ext_step_numpy_param = _v4_ext.zipsr_v4_ext_step_numpy_param


def _resolve_explicit_target(
    target: str | None,
    *,
    use_hw_cvt_rs: bool | None = None,
    is_numpy: bool = False,
) -> str:
    """Resolve effective SM target, guaranteeing an explicit ``target`` overrides ``SLEEK_TARGET``."""
    if target is not None:
        explicit = str(target).strip()
        if explicit:
            return explicit
    if is_numpy:
        return "cpu"
    prefer_arch = use_hw_cvt_rs is not False
    return str(resolve_target(None, prefer_arch_specific=prefer_arch))


def _resolve_fp32_param_set(
    param_specs: Mapping[str, tuple[tuple[int, ...], str]],
    *,
    fp32_param_tokens: tuple[str, ...] = (),
    fp32_param_names: set[str] | tuple[str, ...] | list[str] | None = None,
    promote_native_fp32: bool = False,
) -> frozenset[str]:
    names = set(fp32_param_names or ())
    toks = tuple(str(t).lower() for t in fp32_param_tokens if t)
    out: set[str] = set()
    for nm, (_sh, dt) in param_specs.items():
        if nm in names or (promote_native_fp32 and str(dt) == "float32"):
            out.add(nm)
        elif toks:
            nm_l = nm.lower()
            if any(tok in nm_l for tok in toks):
                out.add(nm)
    return frozenset(out)


def _is_cautious_exempt(name: str, exempt_tokens: tuple[str, ...]) -> bool:
    if not exempt_tokens:
        return False
    nm_l = name.lower()
    return any(tok.lower() in nm_l for tok in exempt_tokens if tok)

if TYPE_CHECKING:
    TorchZipSRAdamW: Any

# Zero-inclusive 16-level non-negative second-moment codebook on [0, 1] for ZIP-SR.
# Spans 4 orders of magnitude in v (2 orders of magnitude in sqrt(v)) while retaining exact 0.0.
ZIPSR_V_CODEBOOK: tuple[float, ...] = (
    0.0,
    1.0e-4,
    3.5e-4,
    1.0e-3,
    2.8e-3,
    7.0e-3,
    1.6e-2,
    3.4e-2,
    6.8e-2,
    1.25e-1,
    2.15e-1,
    3.35e-1,
    4.85e-1,
    6.55e-1,
    8.30e-1,
    1.0,
)

# Zero-excluding 16-level positive second-moment codebook on (0, 1] for ZE-EDEN calibration.
ZE_EDEN_V_CODEBOOK: tuple[float, ...] = (
    1.0e-4,
    3.0e-4,
    8.0e-4,
    2.0e-3,
    5.0e-3,
    1.1e-2,
    2.3e-2,
    4.5e-2,
    8.5e-2,
    1.45e-1,
    2.30e-1,
    3.45e-1,
    4.90e-1,
    6.55e-1,
    8.25e-1,
    1.0,
)

ZIPSR_BLOCK_SIZE = 128

_NF4_F32 = np.asarray(sq.NF4_CODEBOOK, dtype=np.float32)
_ZIP_V_F32 = np.asarray(ZIPSR_V_CODEBOOK, dtype=np.float32)
_ZE_V_F32 = np.asarray(ZE_EDEN_V_CODEBOOK, dtype=np.float32)


def generate_zipsr_ptx(
    *,
    target: str,
    dt_p: str,
    dt_g: str,
    mode: str = "zipsr",
    stochastic_rounding: bool = True,
    sr_first_moment: bool = False,
    use_hw_cvt_rs: bool | None = None,
    device_seed: bool = False,
) -> tuple[str, str]:
    """Generate clean-room PTX 8.8 for 1-warp-per-128-elem block ZipSR / ZE-EDEN / naive-RTN 4-bit AdamW.

    Returns ``(kernel_name, ptx_source)``. Native ``cvt.rs.bf16x2.f32`` is emitted only when
    ``target`` is arch-specific ``sm_100a`` or ``sm_103a`` (and ``use_hw_cvt_rs`` is not ``False``);
    portable ``sm_100f``/``sm_103f`` and workstation ``sm_120a``/``sm_121a`` use exact IEEE-safe
    software bit-add stochastic rounding.
    """
    if mode not in ("zipsr", "ze_eden", "naive_rtn"):
        raise ValueError(f"Unsupported ZipSR mode {mode!r}; expected 'zipsr', 'ze_eden', or 'naive_rtn'")
    hw_rs = sq.supports_hw_bf16_sr(target) if use_hw_cvt_rs is None else bool(use_hw_cvt_rs)
    if hw_rs and not sq.supports_hw_bf16_sr(target):
        hw_rs = False

    v_cb = ZIPSR_V_CODEBOOK if mode in ("zipsr", "naive_rtn") else ZE_EDEN_V_CODEBOOK
    dseed_tag = "_dseed" if device_seed else ""
    kname = f"sleek_zipsr_{mode}_{dt_p}_{dt_g}_srw{int(stochastic_rounding)}_srm{int(sr_first_moment)}_hw{int(hw_rs)}{dseed_tag}"

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_param,",
        "    .param .u64 p_grad,",
        "    .param .u64 p_mq,",
        "    .param .u64 p_vq,",
        "    .param .u64 p_sm,",
        "    .param .u64 p_sv,",
        "    .param .u64 p_lr,",
        "    .param .u64 p_inv_bc1,",
        "    .param .u64 p_inv_bc2,",
        "    .param .u64 p_inv_bc2_next,",
        "    .param .u64 p_clip_scale,",
        "    .param .u64 p_step_u32,",
        "    .param .u32 p_numel,",
        "    .param .u64 p_seed_u32," if device_seed else "    .param .u32 p_seed,",
        "    .param .u32 p_param_id,",
        "    .param .f32 p_wd,",
        "    .param .f32 p_b1,",
        "    .param .f32 p_b2,",
        "    .param .f32 p_eps",
        ") {",
        "    .reg .pred %p_valid<4>, %p_cb, %p_b0, %p_b1, %p_b2, %p_b3, %p_fin, %p_up, %p_pos, %p_l0;",
        "    .reg .b16 %tmp_h0, %sr_u16, %rn_u16, %mq_u16, %vq_u16;",
        "    .reg .u32 %r_tid, %r_ctaid, %lane, %warp_local, %blk_id, %base, %numel, %seed, %pid, %step;",
        "    .reg .u32 %idx<4>, %mq_raw, %vq_raw, %mq_pack, %vq_pack, %nib, %q_idx;",
        "    .reg .u32 %tmp_u<4>, %rng_u0;",
        "    .reg .b32 %rs_d, %rs_r;",
        "    .reg .u64 %rd_p, %rd_g, %rd_mq, %rd_vq, %rd_sm, %rd_sv, %rd_sc, %tmp_rd0;",
        "    .reg .f32 %lr, %inv_bc1, %inv_bc2, %inv_bc2_n, %clip_s, %wd, %b1, %b2, %one_m_b1, %one_m_b2, %eps;",
        "    .reg .f32 %sm_old, %sv_old, %sm_new, %sv_new, %inv_sm, %inv_sv, %decay;",
        "    .reg .f32 %m<4>, %v<4>, %am_lane, %av_lane, %shfl_v;",
        "    .reg .f32 %pval, %gval, %m_old, %v_old, %m_hat, %v_hat, %denom, %upd, %p_new;",
        "    .reg .f32 %u_norm, %q_lo, %q_hi, %v_lo, %v_hi, %psi_lo, %psi_hi, %psi_v, %p_hi, %u_rand;",
        "    .reg .f32 %tmp_f<4>, %cb_l0_<8>, %cb_l1_<4>, %cb_l2_<2>;",
    ]
    if mode == "ze_eden":
        lines.append("    .reg .f32 %sum_sv_true, %sum_sv_hat, %eden_ratio, %vhat_k;")
    lines.extend(
        [
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    and.b32 %lane, %r_tid, 31;",
            "    shr.u32 %warp_local, %r_tid, 5;",
            "    shl.b32 %blk_id, %r_ctaid, 2;",
            "    add.u32 %blk_id, %blk_id, %warp_local;",
            "    shl.b32 %base, %blk_id, 7;",  # 128 elems per warp
            "    ld.param.u32 %numel, [p_numel];",
            "    setp.ge.u32 %p_l0, %base, %numel;",
            "    @%p_l0 bra EXIT;",
            "",
            "    ld.param.u64 %rd_p, [p_param];",
            "    ld.param.u64 %rd_g, [p_grad];",
            "    ld.param.u64 %rd_mq, [p_mq];",
            "    ld.param.u64 %rd_vq, [p_vq];",
            "    ld.param.u64 %rd_sm, [p_sm];",
            "    ld.param.u64 %rd_sv, [p_sv];",
            "    ld.param.u64 %rd_sc, [p_lr];          ld.global.f32 %lr, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc1];     ld.global.f32 %inv_bc1, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc2];     ld.global.f32 %inv_bc2, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc2_next]; ld.global.f32 %inv_bc2_n, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_clip_scale];  ld.global.f32 %clip_s, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_step_u32];    ld.global.u32 %step, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_seed_u32];    ld.global.u32 %seed, [%rd_sc];"
            if device_seed
            else "    ld.param.u32 %seed, [p_seed];",
            "    ld.param.u32 %pid, [p_param_id];",
            "    ld.param.f32 %wd, [p_wd];",
            "    ld.param.f32 %b1, [p_b1];",
            "    ld.param.f32 %b2, [p_b2];",
            "    ld.param.f32 %eps, [p_eps];",
            "    sub.f32 %one_m_b1, 0f3F800000, %b1;",
            "    sub.f32 %one_m_b2, 0f3F800000, %b2;",
            "    mul.f32 %tmp_f0, %lr, %wd;",
            "    sub.f32 %decay, 0f3F800000, %tmp_f0;",
            "",
            "    // Load per-block scales",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %tmp_rd0, %rd_sm, %tmp_rd0;",
            "    ld.global.f32 %sm_old, [%tmp_rd0];",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %tmp_rd0, %rd_sv, %tmp_rd0;",
            "    ld.global.f32 %sv_old, [%tmp_rd0];",
            "",
            "    // Load 4 packed 4-bit nibbles (2 bytes = u16) per lane for m_q and v_q",
            "    shl.b32 %tmp_u0, %blk_id, 6;",
            "    shl.b32 %tmp_u1, %lane, 1;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    add.u64 %tmp_rd0, %rd_mq, %tmp_rd0;",
            "    ld.global.u16 %mq_u16, [%tmp_rd0];",
            "    cvt.u32.u16 %mq_raw, %mq_u16;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    add.u64 %tmp_rd0, %rd_vq, %tmp_rd0;",
            "    ld.global.u16 %vq_u16, [%tmp_rd0];",
            "    cvt.u32.u16 %vq_raw, %vq_u16;",
            "",
            "    mov.f32 %am_lane, 0f00000000;",
            "    mov.f32 %av_lane, 0f00000000;",
        ]
    )

    for k in range(4):
        lines.extend(
            [
                f"    // --- Element k={k} ---",
                "    shl.b32 %tmp_u0, %lane, 2;",
                f"    add.u32 %idx{k}, %base, %tmp_u0;",
                f"    add.u32 %idx{k}, %idx{k}, {k};",
                f"    setp.lt.u32 %p_valid{k}, %idx{k}, %numel;",
            ]
        )
        sq.emit_ptx_load_elem(lines, dt_p, "%rd_p", f"%idx{k}", "%pval", f"%p_valid{k}")
        sq.emit_ptx_load_elem(lines, dt_g, "%rd_g", f"%idx{k}", "%gval", f"%p_valid{k}")
        lines.append("    mul.f32 %gval, %gval, %clip_s;")
        lines.append(f"    shr.u32 %nib, %mq_raw, {4 * k};")
        lines.append("    and.b32 %nib, %nib, 15;")
        sq.emit_ptx_decode16(lines, sq.NF4_CODEBOOK, "%nib", "%m_old", "cb")
        lines.append("    mul.f32 %m_old, %m_old, %sm_old;")
        lines.append(f"    shr.u32 %nib, %vq_raw, {4 * k};")
        lines.append("    and.b32 %nib, %nib, 15;")
        sq.emit_ptx_decode16(lines, v_cb, "%nib", "%v_old", "cb")
        lines.append("    mul.f32 %v_old, %v_old, %sv_old;")
        lines.extend(
            [
                f"    mul.f32 %m{k}, %b1, %m_old;",
                f"    fma.rn.f32 %m{k}, %one_m_b1, %gval, %m{k};",
                "    mul.f32 %tmp_f0, %gval, %gval;",
                f"    mul.f32 %v{k}, %b2, %v_old;",
                f"    fma.rn.f32 %v{k}, %one_m_b2, %tmp_f0, %v{k};",
                f"    max.f32 %v{k}, %v{k}, 0f00000000;",
                f"    mul.f32 %m_hat, %m{k}, %inv_bc1;",
                f"    mul.f32 %v_hat, %v{k}, %inv_bc2;",
                "    sqrt.rn.f32 %denom, %v_hat;",
                "    add.f32 %denom, %denom, %eps;",
                "    div.rn.f32 %upd, %m_hat, %denom;",
                "    mul.f32 %p_new, %pval, %decay;",
                "    neg.f32 %upd, %upd;",
                "    fma.rn.f32 %p_new, %lr, %upd, %p_new;",
            ]
        )
        if dt_p == "bfloat16" and stochastic_rounding:
            sq.emit_ptx_lowbias32(lines, "%rng_u0", "%seed", "%step", "%pid", f"%idx{k}", "0x00000000")
        else:
            lines.append("    mov.u32 %rng_u0, 0;")
        sq.emit_ptx_store_param(
            lines,
            dt_p,
            "%rd_p",
            f"%idx{k}",
            "%p_new",
            "%rng_u0",
            f"%p_valid{k}",
            stochastic_rounding=stochastic_rounding,
            use_hw_cvt_rs=hw_rs,
        )
        lines.extend(
            [
                f"    abs.f32 %tmp_f0, %m{k};",
                f"    selp.f32 %tmp_f0, %tmp_f0, 0f00000000, %p_valid{k};",
                "    max.f32 %am_lane, %am_lane, %tmp_f0;",
                f"    selp.f32 %tmp_f1, %v{k}, 0f00000000, %p_valid{k};",
                "    max.f32 %av_lane, %av_lane, %tmp_f1;",
            ]
        )

    lines.append("")
    lines.append("    // Warp-wide max reduction for 128-element block scales")
    lines.append("    mov.f32 %sm_new, %am_lane;")
    lines.append("    mov.f32 %sv_new, %av_lane;")
    for off in (16, 8, 4, 2, 1):
        lines.append(f"    shfl.sync.bfly.b32 %shfl_v, %sm_new, {off}, 31, 0xffffffff;")
        lines.append("    max.f32 %sm_new, %sm_new, %shfl_v;")
        lines.append(f"    shfl.sync.bfly.b32 %shfl_v, %sv_new, {off}, 31, 0xffffffff;")
        lines.append("    max.f32 %sv_new, %sv_new, %shfl_v;")

    lines.extend(
        [
            "    setp.gt.f32 %p_pos, %sm_new, 0f00000000;",
            "    div.rn.f32 %tmp_f0, 0f3F800000, %sm_new;",
            "    selp.f32 %inv_sm, %tmp_f0, 0f00000000, %p_pos;",
            "    setp.gt.f32 %p_pos, %sv_new, 0f00000000;",
            "    div.rn.f32 %tmp_f0, 0f3F800000, %sv_new;",
            "    selp.f32 %inv_sv, %tmp_f0, 0f00000000, %p_pos;",
            "",
            "    mov.u32 %mq_pack, 0;",
            "    mov.u32 %vq_pack, 0;",
        ]
    )
    if mode == "ze_eden":
        lines.extend(
            [
                "    mov.f32 %sum_sv_true, 0f00000000;",
                "    mov.f32 %sum_sv_hat, 0f00000000;",
            ]
        )

    for k in range(4):
        lines.append(f"    // --- Quantize m[{k}] (NF4) ---")
        lines.append(f"    mul.f32 %u_norm, %m{k}, %inv_sm;")
        sq.emit_ptx_bracket16(lines, sq.NF4_CODEBOOK, "%u_norm", "%q_idx", "%q_lo", "%q_hi")
        if sr_first_moment:
            sq.emit_ptx_lowbias32(lines, "%rng_u0", "%seed", "%step", "%pid", f"%idx{k}", "0xBF58476D")
            lines.extend(
                [
                    "    shr.u32 %tmp_u0, %rng_u0, 8;",
                    "    cvt.rn.f32.u32 %u_rand, %tmp_u0;",
                    "    mul.f32 %u_rand, %u_rand, 0f33800000;",
                    "    sub.f32 %tmp_f1, %u_norm, %q_lo;",
                    "    sub.f32 %tmp_f2, %q_hi, %q_lo;",
                    "    max.f32 %tmp_f2, %tmp_f2, 0f0D800000;",
                    "    div.rn.f32 %p_hi, %tmp_f1, %tmp_f2;",
                    "    max.f32 %p_hi, %p_hi, 0f00000000;",
                    "    min.f32 %p_hi, %p_hi, 0f3F800000;",
                    "    setp.lt.f32 %p_up, %u_rand, %p_hi;",
                ]
            )
        else:
            lines.extend(
                [
                    "    add.f32 %tmp_f1, %q_lo, %q_hi;",
                    "    mul.f32 %tmp_f1, %tmp_f1, 0f3F000000;",
                    "    setp.ge.f32 %p_up, %u_norm, %tmp_f1;",
                ]
            )
        lines.extend(
            [
                "    add.u32 %tmp_u0, %q_idx, 1;",
                "    selp.u32 %q_idx, %tmp_u0, %q_idx, %p_up;",
                "    setp.gt.f32 %p_pos, %sm_new, 0f00000000;",
                "    selp.u32 %q_idx, %q_idx, 7, %p_pos;",
                f"    selp.u32 %q_idx, %q_idx, 7, %p_valid{k};",
                f"    shl.b32 %tmp_u0, %q_idx, {4 * k};",
                "    or.b32 %mq_pack, %mq_pack, %tmp_u0;",
            ]
        )

        lines.append(f"    // --- Quantize v[{k}] ({mode}) ---")
        lines.append(f"    mul.f32 %u_norm, %v{k}, %inv_sv;")
        sq.emit_ptx_bracket16(lines, v_cb, "%u_norm", "%q_idx", "%q_lo", "%q_hi")
        if mode == "zipsr":
            sq.emit_ptx_lowbias32(lines, "%rng_u0", "%seed", "%step", "%pid", f"%idx{k}", "0x9E3779B9")
            lines.extend(
                [
                    "    shr.u32 %tmp_u0, %rng_u0, 8;",
                    "    cvt.rn.f32.u32 %u_rand, %tmp_u0;",
                    "    mul.f32 %u_rand, %u_rand, 0f33800000;",
                    "    mul.f32 %v_lo, %sv_new, %q_lo;",
                    "    mul.f32 %v_hi, %sv_new, %q_hi;",
                    "    mul.f32 %tmp_f0, %v_lo, %inv_bc2_n;",
                    "    sqrt.rn.f32 %psi_lo, %tmp_f0;",
                    "    add.f32 %psi_lo, %psi_lo, %eps;",
                    "    mul.f32 %tmp_f0, %v_hi, %inv_bc2_n;",
                    "    sqrt.rn.f32 %psi_hi, %tmp_f0;",
                    "    add.f32 %psi_hi, %psi_hi, %eps;",
                    f"    mul.f32 %tmp_f0, %v{k}, %inv_bc2_n;",
                    "    sqrt.rn.f32 %psi_v, %tmp_f0;",
                    "    add.f32 %psi_v, %psi_v, %eps;",
                    "    sub.f32 %tmp_f1, %psi_hi, %psi_v;",
                    "    mul.f32 %tmp_f1, %psi_lo, %tmp_f1;",
                    "    sub.f32 %tmp_f2, %psi_hi, %psi_lo;",
                    "    mul.f32 %tmp_f2, %psi_v, %tmp_f2;",
                    "    setp.gt.f32 %p_pos, %tmp_f2, 0f0D800000;",
                    "    max.f32 %tmp_f2, %tmp_f2, 0f0D800000;",
                    "    div.rn.f32 %p_hi, %tmp_f1, %tmp_f2;",
                    "    selp.f32 %p_hi, %p_hi, 0f3F800000, %p_pos;",
                    "    max.f32 %p_hi, %p_hi, 0f00000000;",
                    "    min.f32 %p_hi, %p_hi, 0f3F800000;",
                    "    setp.ge.f32 %p_up, %u_rand, %p_hi;",
                ]
            )
        elif mode == "ze_eden":
            lines.extend(
                [
                    "    mul.f32 %v_lo, %sv_new, %q_lo;",
                    "    mul.f32 %v_hi, %sv_new, %q_hi;",
                    "    mul.f32 %tmp_f0, %v_lo, %inv_bc2_n;",
                    "    sqrt.rn.f32 %psi_lo, %tmp_f0;",
                    "    add.f32 %psi_lo, %psi_lo, %eps;",
                    "    mul.f32 %tmp_f0, %v_hi, %inv_bc2_n;",
                    "    sqrt.rn.f32 %psi_hi, %tmp_f0;",
                    "    add.f32 %psi_hi, %psi_hi, %eps;",
                    f"    mul.f32 %tmp_f0, %v{k}, %inv_bc2_n;",
                    "    sqrt.rn.f32 %psi_v, %tmp_f0;",
                    "    add.f32 %psi_v, %psi_v, %eps;",
                    "    add.f32 %tmp_f1, %psi_lo, %psi_hi;",
                    "    mul.f32 %tmp_f1, %psi_v, %tmp_f1;",
                    "    mul.f32 %tmp_f2, %psi_lo, %psi_hi;",
                    "    mul.f32 %tmp_f2, %tmp_f2, 0f40000000;",
                    "    setp.ge.f32 %p_up, %tmp_f1, %tmp_f2;",
                    "    selp.f32 %vhat_k, %v_hi, %v_lo, %p_up;",
                    f"    sqrt.rn.f32 %tmp_f0, %v{k};",
                    f"    selp.f32 %tmp_f0, %tmp_f0, 0f00000000, %p_valid{k};",
                    "    add.f32 %sum_sv_true, %sum_sv_true, %tmp_f0;",
                    "    sqrt.rn.f32 %tmp_f1, %vhat_k;",
                    f"    selp.f32 %tmp_f1, %tmp_f1, 0f00000000, %p_valid{k};",
                    "    add.f32 %sum_sv_hat, %sum_sv_hat, %tmp_f1;",
                ]
            )
        else:
            lines.extend(
                [
                    "    add.f32 %tmp_f1, %q_lo, %q_hi;",
                    "    mul.f32 %tmp_f1, %tmp_f1, 0f3F000000;",
                    "    setp.ge.f32 %p_up, %u_norm, %tmp_f1;",
                ]
            )

        lines.extend(
            [
                "    add.u32 %tmp_u0, %q_idx, 1;",
                "    selp.u32 %q_idx, %tmp_u0, %q_idx, %p_up;",
                "    setp.gt.f32 %p_pos, %sv_new, 0f00000000;",
                "    selp.u32 %q_idx, %q_idx, 0, %p_pos;",
                f"    selp.u32 %q_idx, %q_idx, 0, %p_valid{k};",
                f"    shl.b32 %tmp_u0, %q_idx, {4 * k};",
                "    or.b32 %vq_pack, %vq_pack, %tmp_u0;",
            ]
        )

    if mode == "ze_eden":
        for off in (16, 8, 4, 2, 1):
            lines.append(f"    shfl.sync.bfly.b32 %shfl_v, %sum_sv_true, {off}, 31, 0xffffffff;")
            lines.append("    add.f32 %sum_sv_true, %sum_sv_true, %shfl_v;")
            lines.append(f"    shfl.sync.bfly.b32 %shfl_v, %sum_sv_hat, {off}, 31, 0xffffffff;")
            lines.append("    add.f32 %sum_sv_hat, %sum_sv_hat, %shfl_v;")
        lines.extend(
            [
                "    setp.gt.f32 %p_pos, %sum_sv_hat, 0f0D800000;",
                "    div.rn.f32 %eden_ratio, %sum_sv_true, %sum_sv_hat;",
                "    max.f32 %eden_ratio, %eden_ratio, 0f3F000000;",
                "    min.f32 %eden_ratio, %eden_ratio, 0f40000000;",
                "    mul.f32 %eden_ratio, %eden_ratio, %eden_ratio;",
                "    selp.f32 %eden_ratio, %eden_ratio, 0f3F800000, %p_pos;",
                "    mul.f32 %sv_new, %sv_new, %eden_ratio;",
            ]
        )

    lines.extend(
        [
            "",
            "    // Store packed 4-bit nibbles (coalesced u16 per lane)",
            "    shl.b32 %tmp_u0, %blk_id, 6;",
            "    shl.b32 %tmp_u1, %lane, 1;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    cvt.u16.u32 %mq_u16, %mq_pack;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    add.u64 %tmp_rd0, %rd_mq, %tmp_rd0;",
            "    st.global.u16 [%tmp_rd0], %mq_u16;",
            "    cvt.u16.u32 %vq_u16, %vq_pack;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    add.u64 %tmp_rd0, %rd_vq, %tmp_rd0;",
            "    st.global.u16 [%tmp_rd0], %vq_u16;",
            "",
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    @!%p_l0 bra EXIT;",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %tmp_rd0, %rd_sm, %tmp_rd0;",
            "    st.global.f32 [%tmp_rd0], %sm_new;",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %tmp_rd0, %rd_sv, %tmp_rd0;",
            "    st.global.f32 [%tmp_rd0], %sv_new;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


def _f32_const_init(vals: tuple[float, ...]) -> str:
    return ", ".join(sq.f32_hex(float(v)) for v in vals)


def _emit_hoisted_lowbias32(lines: list[str], out_reg: str, idx_reg: str, salt_hex: str) -> None:
    """Emit exact ``lowbias32`` using loop-invariant ``%rng_base = seed ^ (step * C1) ^ (pid * C2)``."""
    lines.extend(
        [
            f"    mul.lo.u32 %tmp_u0, {idx_reg}, 0xC2B2AE3D;",
            f"    xor.b32 {out_reg}, %rng_base, %tmp_u0;",
            f"    xor.b32 {out_reg}, {out_reg}, {salt_hex};",
            f"    shr.u32 %tmp_u0, {out_reg}, 16;",
            f"    xor.b32 {out_reg}, {out_reg}, %tmp_u0;",
            f"    mul.lo.u32 {out_reg}, {out_reg}, 0x7FEB352D;",
            f"    shr.u32 %tmp_u0, {out_reg}, 15;",
            f"    xor.b32 {out_reg}, {out_reg}, %tmp_u0;",
            f"    mul.lo.u32 {out_reg}, {out_reg}, 0x846CA68B;",
            f"    shr.u32 %tmp_u0, {out_reg}, 16;",
            f"    xor.b32 {out_reg}, {out_reg}, %tmp_u0;",
        ]
    )


def _emit_bf16x2_sr_pack(
    lines: list[str],
    lo_f32: str,
    hi_f32: str,
    rand_u32: str,
    out_b32: str,
    *,
    stochastic: bool,
    use_hw_cvt_rs: bool,
) -> None:
    """Pack two FP32 values (``lo_f32`` -> ``[15:0]``, ``hi_f32`` -> ``[31:16]``) into ``.b32`` bf16x2."""
    if not stochastic:
        lines.extend(
            [
                f"    cvt.rn.bf16.f32 %sr_h0, {lo_f32};",
                f"    cvt.rn.bf16.f32 %sr_h1, {hi_f32};",
                f"    mov.b32 {out_b32}, {{%sr_h0, %sr_h1}};",
            ]
        )
        return
    if use_hw_cvt_rs:
        lines.append(f"    mov.b32 %rs_r, {rand_u32};")
        lines.append(f"    cvt.rs.bf16x2.f32 {out_b32}, {hi_f32}, {lo_f32}, %rs_r;")
        return
    lines.extend(
        [
            f"    mov.b32 %tmp_u0, {lo_f32};",
            "    and.b32 %tmp_u1, %tmp_u0, 0x7F800000;",
            "    setp.lt.u32 %p_fin, %tmp_u1, 0x7F800000;",
            f"    and.b32 %tmp_u1, {rand_u32}, 0x0000FFFF;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    shr.u32 %tmp_u0, %tmp_u0, 16;",
            "    cvt.u16.u32 %sr_h0, %tmp_u0;",
            f"    cvt.rn.bf16.f32 %rn_h0, {lo_f32};",
            "    selp.b16 %sr_h0, %sr_h0, %rn_h0, %p_fin;",
            f"    mov.b32 %tmp_u0, {hi_f32};",
            "    and.b32 %tmp_u1, %tmp_u0, 0x7F800000;",
            "    setp.lt.u32 %p_fin, %tmp_u1, 0x7F800000;",
            f"    shr.u32 %tmp_u1, {rand_u32}, 16;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    shr.u32 %tmp_u0, %tmp_u0, 16;",
            "    cvt.u16.u32 %sr_h1, %tmp_u0;",
            f"    cvt.rn.bf16.f32 %rn_h0, {hi_f32};",
            "    selp.b16 %sr_h1, %sr_h1, %rn_h0, %p_fin;",
            f"    mov.b32 {out_b32}, {{%sr_h0, %sr_h1}};",
        ]
    )


def generate_zipsr_v2_ptx(
    *,
    target: str,
    stochastic_rounding: bool = True,
    use_hw_cvt_rs: bool | None = None,
    device_seed: bool = False,
) -> tuple[str, str]:
    """Generate vectorized clean-room PTX 8.8 (v2) for BF16/BF16 4-bit ZipSR-AdamW (0 B spills).

    Eliminates every ``div.rn``/``sqrt.rn``, collapses 4x scalar ``u16`` L2 sector replay via
    alignment-guarded 64-bit ``ld/st.global.v2.u32``, replaces 462 register ``selp`` codebook
    trees with interleaved warp-register ``shfl.sync.idx.b32`` LUTs initialized once from
    ``.const``, uses direct 4-step NF4 midpoint binary search, and pairs weight BF16-SR into
    native ``cvt.rs.bf16x2.f32`` (``sm_100a``/``sm_103a``) or packed IEEE-safe SW bit-add SR.
    """
    hw_rs = sq.supports_hw_bf16_sr(target) if use_hw_cvt_rs is None else bool(use_hw_cvt_rs)
    if hw_rs and not sq.supports_hw_bf16_sr(target):
        hw_rs = False

    nf4_cb = tuple(float(x) for x in sq.NF4_CODEBOOK)
    nf4_mids = tuple(0.5 * (nf4_cb[i] + nf4_cb[i + 1]) for i in range(15)) + (2.0,)
    v_cb = tuple(float(x) for x in ZIPSR_V_CODEBOOK)
    sv_cb = tuple(math.sqrt(x) for x in v_cb)

    dseed_tag = "_dseed" if device_seed else ""
    kname = f"sleek_zipsr_v2_bfloat16_bfloat16_srw{int(stochastic_rounding)}_hw{int(hw_rs)}{dseed_tag}"
    c_nf4_m7 = sq.f32_hex(nf4_mids[7])
    c_nf4_m3 = sq.f32_hex(nf4_mids[3])
    c_nf4_m11 = sq.f32_hex(nf4_mids[11])
    c_sv_8 = sq.f32_hex(sv_cb[8])
    c_sv_4 = sq.f32_hex(sv_cb[4])
    c_sv_12 = sq.f32_hex(sv_cb[12])

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".const .align 16 .f32 c_nf4[16]     = {{{_f32_const_init(nf4_cb)}}};",
        f".const .align 16 .f32 c_nf4_mid[16] = {{{_f32_const_init(nf4_mids)}}};",
        f".const .align 16 .f32 c_v[16]       = {{{_f32_const_init(v_cb)}}};",
        f".const .align 16 .f32 c_sv[16]      = {{{_f32_const_init(sv_cb)}}};",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_param,",
        "    .param .u64 p_grad,",
        "    .param .u64 p_mq,",
        "    .param .u64 p_vq,",
        "    .param .u64 p_sm,",
        "    .param .u64 p_sv,",
        "    .param .u64 p_lr,",
        "    .param .u64 p_inv_bc1,",
        "    .param .u64 p_inv_bc2,",
        "    .param .u64 p_inv_bc2_next,",
        "    .param .u64 p_clip_scale,",
        "    .param .u64 p_step_u32,",
        "    .param .u32 p_numel,",
        "    .param .u64 p_seed_u32," if device_seed else "    .param .u32 p_seed,",
        "    .param .u32 p_param_id,",
        "    .param .f32 p_wd,",
        "    .param .f32 p_b1,",
        "    .param .f32 p_b2,",
        "    .param .f32 p_eps",
        ") {",
        "    .reg .pred %p_full, %p_align, %p_valid<4>, %p_b<4>, %p_fin, %p_up, %p_pos, %p_mpos, %p_spos, %p_l0;",
        "    .reg .b16 %sr_h0, %sr_h1, %rn_h0, %tmp_h0, %mq_u16, %vq_u16;",
        "    .reg .b32 %p01, %p23, %g01, %g23, %o01, %o23, %rs_r;",
        "    .reg .u32 %r_tid, %r_ctaid, %lane, %warp_local, %blk_id, %base, %idx0, %numel, %seed, %pid, %step, %rng_base;",
        "    .reg .u32 %mq_raw, %vq_raw, %mq_pack, %vq_pack, %nib<4>, %qm<4>, %qv<4>, %probe<4>, %tmp_u<4>, %rng_u0;",
        "    .reg .u64 %rd_p, %rd_g, %rd_mq, %rd_vq, %rd_sm, %rd_sv, %rd_sc, %rd_c, %tmp_rd0, %rd_p_lane, %rd_g_lane;",
        "    .reg .f32 %lut_nf4, %lut_nf4_mid, %lut_v, %lut_sv;",
        "    .reg .f32 %lr, %inv_bc1, %inv_bc2, %inv_bc2_n, %s_inv_bc2, %s_inv_bc2_n;",
        "    .reg .f32 %clip_s, %wd, %b1, %b2, %one_m_b1, %one_m_b2, %eps, %decay;",
        "    .reg .f32 %sm_old, %sv_old, %sm_new, %sv_new, %s_max, %inv_sm, %inv_s_max, %s_scale_n;",
        "    .reg .f32 %p<4>, %g<4>, %m<4>, %s<4>, %mold<4>, %vold<4>, %pnew<4>, %un<4>, %mv<4>, %qlo<4>, %qhi<4>;",
        "    .reg .f32 %am_lane, %as_lane, %shfl_v, %v_tmp, %m_hat, %denom, %upd, %a_lo, %a_v, %s_vn, %u_rand, %tmp_f<4>;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    mov.u32 %r_ctaid, %ctaid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp_local, %r_tid, 5;",
        "    shl.b32 %blk_id, %r_ctaid, 2;",
        "    add.u32 %blk_id, %blk_id, %warp_local;",
        "    shl.b32 %base, %blk_id, 7;",
        "    ld.param.u32 %numel, [p_numel];",
        "    setp.ge.u32 %p_l0, %base, %numel;",
        "    @%p_l0 bra EXIT;",
        "",
        "    and.b32 %tmp_u0, %lane, 15;",
        "    shl.b32 %tmp_u0, %tmp_u0, 2;",
        "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
        "    mov.u64 %rd_c, c_nf4;     add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_nf4,     [%rd_c];",
        "    mov.u64 %rd_c, c_nf4_mid; add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_nf4_mid, [%rd_c];",
        "    mov.u64 %rd_c, c_v;       add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_v,       [%rd_c];",
        "    mov.u64 %rd_c, c_sv;      add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_sv,      [%rd_c];",
        "",
        "    ld.param.u64 %rd_p, [p_param];",
        "    ld.param.u64 %rd_g, [p_grad];",
        "    ld.param.u64 %rd_mq, [p_mq];",
        "    ld.param.u64 %rd_vq, [p_vq];",
        "    ld.param.u64 %rd_sm, [p_sm];",
        "    ld.param.u64 %rd_sv, [p_sv];",
        "    ld.param.u64 %rd_sc, [p_lr];           ld.global.f32 %lr, [%rd_sc];",
        "    ld.param.u64 %rd_sc, [p_inv_bc1];      ld.global.f32 %inv_bc1, [%rd_sc];",
        "    ld.param.u64 %rd_sc, [p_inv_bc2];      ld.global.f32 %inv_bc2, [%rd_sc];",
        "    ld.param.u64 %rd_sc, [p_inv_bc2_next]; ld.global.f32 %inv_bc2_n, [%rd_sc];",
        "    ld.param.u64 %rd_sc, [p_clip_scale];   ld.global.f32 %clip_s, [%rd_sc];",
        "    ld.param.u64 %rd_sc, [p_step_u32];     ld.global.u32 %step, [%rd_sc];",
        "    ld.param.u64 %rd_sc, [p_seed_u32];     ld.global.u32 %seed, [%rd_sc];"
        if device_seed
        else "    ld.param.u32 %seed, [p_seed];",
        "    ld.param.u32 %pid, [p_param_id];",
        "    ld.param.f32 %wd, [p_wd];",
        "    ld.param.f32 %b1, [p_b1];",
        "    ld.param.f32 %b2, [p_b2];",
        "    ld.param.f32 %eps, [p_eps];",
        "    sub.f32 %one_m_b1, 0f3F800000, %b1;",
        "    sub.f32 %one_m_b2, 0f3F800000, %b2;",
        "    mul.f32 %tmp_f0, %lr, %wd;",
        "    sub.f32 %decay, 0f3F800000, %tmp_f0;",
        "    sqrt.approx.f32 %s_inv_bc2, %inv_bc2;",
        "    sqrt.approx.f32 %s_inv_bc2_n, %inv_bc2_n;",
        "    mul.lo.u32 %tmp_u0, %step, 0x9E3779B1;",
        "    mul.lo.u32 %tmp_u1, %pid, 0x85EBCA77;",
        "    xor.b32 %rng_base, %seed, %tmp_u0;",
        "    xor.b32 %rng_base, %rng_base, %tmp_u1;",
        "",
        "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
        "    add.u64 %rd_c, %rd_sm, %tmp_rd0; ld.global.f32 %sm_old, [%rd_c];",
        "    add.u64 %rd_c, %rd_sv, %tmp_rd0; ld.global.f32 %sv_old, [%rd_c];",
        "    shl.b32 %tmp_u0, %blk_id, 6;",
        "    shl.b32 %tmp_u1, %lane, 1;",
        "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
        "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
        "    add.u64 %rd_c, %rd_mq, %tmp_rd0; ld.global.u16 %mq_u16, [%rd_c]; cvt.u32.u16 %mq_raw, %mq_u16;",
        "    add.u64 %rd_c, %rd_vq, %tmp_rd0; ld.global.u16 %vq_u16, [%rd_c]; cvt.u32.u16 %vq_raw, %vq_u16;",
        "",
        "    shl.b32 %tmp_u0, %lane, 2;",
        "    add.u32 %idx0, %base, %tmp_u0;",
        "    mul.wide.u32 %tmp_rd0, %idx0, 2;",
        "    add.u64 %rd_p_lane, %rd_p, %tmp_rd0;",
        "    add.u64 %rd_g_lane, %rd_g, %tmp_rd0;",
        "",
        "    add.u32 %tmp_u0, %base, 128;",
        "    setp.le.u32 %p_full, %tmp_u0, %numel;",
        "    or.b64 %tmp_rd0, %rd_p, %rd_g;",
        "    cvt.u32.u64 %tmp_u0, %tmp_rd0;",
        "    and.b32 %tmp_u0, %tmp_u0, 7;",
        "    setp.eq.u32 %p_align, %tmp_u0, 0;",
        "    and.pred %p_full, %p_full, %p_align;",
        "    @!%p_full bra TAIL_LOAD;",
        "    ld.global.v2.u32 {%p01, %p23}, [%rd_p_lane];",
        "    ld.global.v2.u32 {%g01, %g23}, [%rd_g_lane];",
        "    shl.b32 %tmp_u0, %p01, 16;          mov.b32 %p0, %tmp_u0;",
        "    and.b32 %tmp_u0, %p01, 0xFFFF0000;  mov.b32 %p1, %tmp_u0;",
        "    shl.b32 %tmp_u0, %p23, 16;          mov.b32 %p2, %tmp_u0;",
        "    and.b32 %tmp_u0, %p23, 0xFFFF0000;  mov.b32 %p3, %tmp_u0;",
        "    shl.b32 %tmp_u0, %g01, 16;          mov.b32 %g0, %tmp_u0;",
        "    and.b32 %tmp_u0, %g01, 0xFFFF0000;  mov.b32 %g1, %tmp_u0;",
        "    shl.b32 %tmp_u0, %g23, 16;          mov.b32 %g2, %tmp_u0;",
        "    and.b32 %tmp_u0, %g23, 0xFFFF0000;  mov.b32 %g3, %tmp_u0;",
        "    bra AFTER_LOAD;",
        "TAIL_LOAD:",
    ]
    for k in range(4):
        lines.extend(
            [
                f"    add.u32 %tmp_u0, %idx0, {k};",
                f"    setp.lt.u32 %p_valid{k}, %tmp_u0, %numel;",
                f"    mov.f32 %p{k}, 0f00000000;",
                f"    mov.f32 %g{k}, 0f00000000;",
                "    mov.u16 %tmp_h0, 0;",
                f"    @%p_valid{k} ld.global.u16 %tmp_h0, [%rd_p_lane + {2 * k}];",
                f"    @%p_valid{k} cvt.f32.bf16 %p{k}, %tmp_h0;",
                "    mov.u16 %tmp_h0, 0;",
                f"    @%p_valid{k} ld.global.u16 %tmp_h0, [%rd_g_lane + {2 * k}];",
                f"    @%p_valid{k} cvt.f32.bf16 %g{k}, %tmp_h0;",
            ]
        )

    lines.extend(
        [
            "AFTER_LOAD:",
            "    and.b32 %nib0, %mq_raw, 15;",
            "    bfe.u32 %nib1, %mq_raw, 4, 4;",
            "    bfe.u32 %nib2, %mq_raw, 8, 4;",
            "    bfe.u32 %nib3, %mq_raw, 12, 4;",
            "    shfl.sync.idx.b32 %mold0, %lut_nf4, %nib0, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %mold1, %lut_nf4, %nib1, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %mold2, %lut_nf4, %nib2, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %mold3, %lut_nf4, %nib3, 31, 0xffffffff;",
            "    and.b32 %nib0, %vq_raw, 15;",
            "    bfe.u32 %nib1, %vq_raw, 4, 4;",
            "    bfe.u32 %nib2, %vq_raw, 8, 4;",
            "    bfe.u32 %nib3, %vq_raw, 12, 4;",
            "    shfl.sync.idx.b32 %vold0, %lut_v, %nib0, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %vold1, %lut_v, %nib1, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %vold2, %lut_v, %nib2, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %vold3, %lut_v, %nib3, 31, 0xffffffff;",
            "",
            "    mov.f32 %am_lane, 0f00000000;",
            "    mov.f32 %as_lane, 0f00000000;",
        ]
    )

    for k in range(4):
        lines.extend(
            [
                f"    mul.f32 %g{k}, %g{k}, %clip_s;",
                f"    mul.f32 %mold{k}, %mold{k}, %sm_old;",
                f"    mul.f32 %vold{k}, %vold{k}, %sv_old;",
                f"    mul.f32 %m{k}, %b1, %mold{k};",
                f"    fma.rn.f32 %m{k}, %one_m_b1, %g{k}, %m{k};",
                f"    mul.f32 %tmp_f0, %g{k}, %g{k};",
                f"    mul.f32 %v_tmp, %b2, %vold{k};",
                "    fma.rn.f32 %v_tmp, %one_m_b2, %tmp_f0, %v_tmp;",
                "    max.f32 %v_tmp, %v_tmp, 0f00000000;",
                f"    sqrt.approx.f32 %s{k}, %v_tmp;",
                f"    mul.f32 %m_hat, %m{k}, %inv_bc1;",
                f"    fma.rn.f32 %denom, %s{k}, %s_inv_bc2, %eps;",
                "    rcp.approx.ftz.f32 %tmp_f0, %denom;",
                "    mul.f32 %upd, %m_hat, %tmp_f0;",
                f"    mul.f32 %pnew{k}, %p{k}, %decay;",
                "    neg.f32 %upd, %upd;",
                f"    fma.rn.f32 %pnew{k}, %lr, %upd, %pnew{k};",
                f"    abs.f32 %tmp_f0, %m{k};",
                "    max.f32 %am_lane, %am_lane, %tmp_f0;",
                f"    max.f32 %as_lane, %as_lane, %s{k};",
            ]
        )

    if stochastic_rounding:
        _emit_hoisted_lowbias32(lines, "%rng_u0", "%idx0", "0x00000000")
    else:
        lines.append("    mov.u32 %rng_u0, 0;")
    _emit_bf16x2_sr_pack(lines, "%pnew0", "%pnew1", "%rng_u0", "%o01", stochastic=stochastic_rounding, use_hw_cvt_rs=hw_rs)
    if stochastic_rounding:
        lines.append("    add.u32 %tmp_u2, %idx0, 2;")
        _emit_hoisted_lowbias32(lines, "%rng_u0", "%tmp_u2", "0x00000000")
    else:
        lines.append("    mov.u32 %rng_u0, 0;")
    _emit_bf16x2_sr_pack(lines, "%pnew2", "%pnew3", "%rng_u0", "%o23", stochastic=stochastic_rounding, use_hw_cvt_rs=hw_rs)

    lines.extend(
        [
            "    @!%p_full bra TAIL_STORE;",
            "    st.global.v2.u32 [%rd_p_lane], {%o01, %o23};",
            "    bra AFTER_STORE;",
            "TAIL_STORE:",
            "    mov.b32 {%sr_h0, %sr_h1}, %o01;",
            "    @%p_valid0 st.global.u16 [%rd_p_lane + 0], %sr_h0;",
            "    @%p_valid1 st.global.u16 [%rd_p_lane + 2], %sr_h1;",
            "    mov.b32 {%sr_h0, %sr_h1}, %o23;",
            "    @%p_valid2 st.global.u16 [%rd_p_lane + 4], %sr_h0;",
            "    @%p_valid3 st.global.u16 [%rd_p_lane + 6], %sr_h1;",
            "AFTER_STORE:",
            "",
            "    mov.f32 %sm_new, %am_lane;",
            "    mov.f32 %s_max, %as_lane;",
        ]
    )
    for off in (16, 8, 4, 2, 1):
        lines.append(f"    shfl.sync.bfly.b32 %shfl_v, %sm_new, {off}, 31, 0xffffffff;")
        lines.append("    max.f32 %sm_new, %sm_new, %shfl_v;")
        lines.append(f"    shfl.sync.bfly.b32 %shfl_v, %s_max, {off}, 31, 0xffffffff;")
        lines.append("    max.f32 %s_max, %s_max, %shfl_v;")

    lines.extend(
        [
            "    mul.f32 %sv_new, %s_max, %s_max;",
            "    setp.gt.f32 %p_mpos, %sm_new, 0f04000000;",
            "    max.f32 %tmp_f1, %sm_new, 0f04000000;",
            "    rcp.approx.f32 %tmp_f0, %tmp_f1;",
            "    selp.f32 %inv_sm, %tmp_f0, 0f00000000, %p_mpos;",
            "    setp.gt.f32 %p_spos, %s_max, 0f04000000;",
            "    max.f32 %tmp_f1, %s_max, 0f04000000;",
            "    rcp.approx.f32 %tmp_f0, %tmp_f1;",
            "    selp.f32 %inv_s_max, %tmp_f0, 0f00000000, %p_spos;",
            "    mul.f32 %s_scale_n, %s_max, %s_inv_bc2_n;",
            "",
        ]
    )

    for k in range(4):
        lines.extend(
            [
                f"    mul.f32 %un{k}, %m{k}, %inv_sm;",
                f"    setp.ge.f32 %p_b0, %un{k}, {c_nf4_m7};",
                f"    selp.u32 %qm{k}, 8, 0, %p_b0;",
                f"    selp.f32 %mv{k}, {c_nf4_m11}, {c_nf4_m3}, %p_b0;",
                f"    setp.ge.f32 %p_b1, %un{k}, %mv{k};",
                f"    add.u32 %tmp_u0, %qm{k}, 4;",
                f"    selp.u32 %qm{k}, %tmp_u0, %qm{k}, %p_b1;",
                f"    add.u32 %probe{k}, %qm{k}, 1;",
            ]
        )
    for k in range(4):
        lines.append(f"    shfl.sync.idx.b32 %mv{k}, %lut_nf4_mid, %probe{k}, 31, 0xffffffff;")
    for k in range(4):
        lines.extend(
            [
                f"    setp.ge.f32 %p_b2, %un{k}, %mv{k};",
                f"    add.u32 %tmp_u0, %qm{k}, 2;",
                f"    selp.u32 %qm{k}, %tmp_u0, %qm{k}, %p_b2;",
            ]
        )
    for k in range(4):
        lines.append(f"    shfl.sync.idx.b32 %mv{k}, %lut_nf4_mid, %qm{k}, 31, 0xffffffff;")
    lines.append("    mov.u32 %mq_pack, 0;")
    for k in range(4):
        lines.extend(
            [
                f"    setp.ge.f32 %p_b3, %un{k}, %mv{k};",
                f"    add.u32 %tmp_u0, %qm{k}, 1;",
                f"    selp.u32 %qm{k}, %tmp_u0, %qm{k}, %p_b3;",
                f"    selp.u32 %qm{k}, %qm{k}, 7, %p_mpos;",
                f"    shl.b32 %tmp_u0, %qm{k}, {4 * k};" if k > 0 else "    mov.u32 %tmp_u0, %qm0;",
                "    or.b32 %mq_pack, %mq_pack, %tmp_u0;",
            ]
        )

    for k in range(4):
        lines.extend(
            [
                f"    mul.f32 %un{k}, %s{k}, %inv_s_max;",
                f"    setp.ge.f32 %p_b0, %un{k}, {c_sv_8};",
                f"    selp.u32 %qv{k}, 8, 0, %p_b0;",
                f"    selp.f32 %mv{k}, {c_sv_12}, {c_sv_4}, %p_b0;",
                f"    setp.ge.f32 %p_b1, %un{k}, %mv{k};",
                f"    add.u32 %tmp_u0, %qv{k}, 4;",
                f"    selp.u32 %qv{k}, %tmp_u0, %qv{k}, %p_b1;",
                f"    add.u32 %probe{k}, %qv{k}, 2;",
            ]
        )
    for k in range(4):
        lines.append(f"    shfl.sync.idx.b32 %mv{k}, %lut_sv, %probe{k}, 31, 0xffffffff;")
    for k in range(4):
        lines.extend(
            [
                f"    setp.ge.f32 %p_b2, %un{k}, %mv{k};",
                f"    selp.u32 %qv{k}, %probe{k}, %qv{k}, %p_b2;",
                f"    add.u32 %probe{k}, %qv{k}, 1;",
            ]
        )
    for k in range(4):
        lines.append(f"    shfl.sync.idx.b32 %mv{k}, %lut_sv, %probe{k}, 31, 0xffffffff;")
    for k in range(4):
        lines.extend(
            [
                f"    setp.ge.f32 %p_b3, %un{k}, %mv{k};",
                f"    selp.u32 %qv{k}, %probe{k}, %qv{k}, %p_b3;",
                f"    min.u32 %qv{k}, %qv{k}, 14;",
                f"    add.u32 %probe{k}, %qv{k}, 1;",
            ]
        )
    for k in range(4):
        lines.append(f"    shfl.sync.idx.b32 %qlo{k}, %lut_sv, %qv{k}, 31, 0xffffffff;")
    for k in range(4):
        lines.append(f"    shfl.sync.idx.b32 %qhi{k}, %lut_sv, %probe{k}, 31, 0xffffffff;")

    lines.append("    mov.u32 %vq_pack, 0;")
    for k in range(4):
        if k == 0:
            _emit_hoisted_lowbias32(lines, "%rng_u0", "%idx0", "0x9E3779B9")
        else:
            lines.append(f"    add.u32 %tmp_u2, %idx0, {k};")
            _emit_hoisted_lowbias32(lines, "%rng_u0", "%tmp_u2", "0x9E3779B9")
        lines.extend(
            [
                "    shr.u32 %tmp_u0, %rng_u0, 8;",
                "    cvt.rn.f32.u32 %u_rand, %tmp_u0;",
                "    mul.f32 %u_rand, %u_rand, 0f33800000;",
                f"    mul.f32 %s_vn, %s{k}, %s_inv_bc2_n;",
                f"    fma.rn.f32 %a_lo, %s_scale_n, %qlo{k}, %eps;",
                "    add.f32 %a_v, %s_vn, %eps;",
                "    neg.f32 %tmp_f0, %s_vn;",
                f"    fma.rn.f32 %tmp_f1, %s_scale_n, %qhi{k}, %tmp_f0;",
                "    mul.f32 %tmp_f1, %a_lo, %tmp_f1;",
                f"    sub.f32 %tmp_f2, %qhi{k}, %qlo{k};",
                "    mul.f32 %tmp_f2, %tmp_f2, %s_scale_n;",
                "    mul.f32 %tmp_f2, %a_v, %tmp_f2;",
                "    setp.gt.f32 %p_pos, %tmp_f2, 0f00000000;",
                "    mul.f32 %tmp_f3, %u_rand, %tmp_f2;",
                "    setp.ge.f32 %p_up, %tmp_f3, %tmp_f1;",
                "    and.pred %p_up, %p_up, %p_pos;",
                f"    selp.u32 %qv{k}, %probe{k}, %qv{k}, %p_up;",
                f"    selp.u32 %qv{k}, %qv{k}, 0, %p_spos;",
                f"    shl.b32 %tmp_u0, %qv{k}, {4 * k};" if k > 0 else "    mov.u32 %tmp_u0, %qv0;",
                "    or.b32 %vq_pack, %vq_pack, %tmp_u0;",
            ]
        )

    lines.extend(
        [
            "",
            "    shl.b32 %tmp_u0, %blk_id, 6;",
            "    shl.b32 %tmp_u1, %lane, 1;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    cvt.u16.u32 %mq_u16, %mq_pack;",
            "    add.u64 %rd_c, %rd_mq, %tmp_rd0; st.global.u16 [%rd_c], %mq_u16;",
            "    cvt.u16.u32 %vq_u16, %vq_pack;",
            "    add.u64 %rd_c, %rd_vq, %tmp_rd0; st.global.u16 [%rd_c], %vq_u16;",
            "",
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    @!%p_l0 bra EXIT;",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %rd_c, %rd_sm, %tmp_rd0; st.global.f32 [%rd_c], %sm_new;",
            "    add.u64 %rd_c, %rd_sv, %tmp_rd0; st.global.f32 [%rd_c], %sv_new;",
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


ZIPSR_V3_BLOCKS_PER_WARP: int = 4


@functools.lru_cache(maxsize=2)
def _build_zipsr_v3_o1_tables() -> dict[str, list[Any]]:
    """Build exact O(1) direct-indexed LUT tables for NF4 (32 linear bins) & sqrt(v) (28 log-bit buckets)."""
    nf4 = [float(x) for x in sq.NF4_CODEBOOK]
    nf4_mids = [float(np.float32(0.5 * (nf4[i] + nf4[i + 1]))) for i in range(15)] + [2.0]
    m_cand: list[int] = []
    m_mid: list[float] = []
    for b in range(32):
        lo = -1.0 + b / 16.0
        q_lo = sum(1 for m in nf4_mids[:15] if m <= lo)
        m_cand.append(q_lo)
        m_mid.append(nf4_mids[q_lo])

    v_cb = [float(x) for x in ZIPSR_V_CODEBOOK]
    sv = [float(np.float32(math.sqrt(x))) for x in v_cb]
    v_c: list[int] = []
    v_s0: list[float] = []
    v_s1: list[float] = []
    v_s2: list[float] = []
    for b in range(32):
        bb = min(b, 27)
        lo = 0.0 if bb == 0 else struct.unpack("<f", struct.pack("<I", (bb + 480) << 21))[0]
        c = 0
        for j in range(14):
            if sv[j] <= lo:
                c = j
        v_c.append(c)
        v_s0.append(sv[c])
        v_s1.append(sv[c + 1])
        v_s2.append(sv[min(c + 2, 15)])

    return {
        "nf4": nf4,
        "v_cb": v_cb,
        "m_cand": m_cand,
        "m_mid": m_mid,
        "v_c": v_c,
        "v_s0": v_s0,
        "v_s1": v_s1,
        "v_s2": v_s2,
    }


def _emit_v3_lowbias32(lines: list[str], out_reg: str, idx_reg: str) -> None:
    lines.extend(
        [
            f"    mul.lo.u32 %tmp_u0, {idx_reg}, 0xC2B2AE3D;",
            f"    xor.b32 {out_reg}, %rng_base, %tmp_u0;",
            f"    shr.u32 %tmp_u0, {out_reg}, 16;",
            f"    xor.b32 {out_reg}, {out_reg}, %tmp_u0;",
            f"    mul.lo.u32 {out_reg}, {out_reg}, 0x7FEB352D;",
            f"    shr.u32 %tmp_u0, {out_reg}, 15;",
            f"    xor.b32 {out_reg}, {out_reg}, %tmp_u0;",
            f"    mul.lo.u32 {out_reg}, {out_reg}, 0x846CA68B;",
            f"    shr.u32 %tmp_u0, {out_reg}, 16;",
            f"    xor.b32 {out_reg}, {out_reg}, %tmp_u0;",
        ]
    )


def _emit_v3_prng_next(lines: list[str], state_reg: str, out_reg: str) -> None:
    """Fast Weyl + Murmur3 finalizer step advancing a 32-bit PRNG state with full 23-bit uniformity."""
    lines.extend(
        [
            f"    add.u32 {state_reg}, {state_reg}, 0x9E3779B9;",
            f"    shr.u32 %tmp_u0, {state_reg}, 16;",
            f"    xor.b32 {out_reg}, {state_reg}, %tmp_u0;",
            f"    mul.lo.u32 {out_reg}, {out_reg}, 0x85EBCA6B;",
            f"    shr.u32 %tmp_u0, {out_reg}, 13;",
            f"    xor.b32 {out_reg}, {out_reg}, %tmp_u0;",
        ]
    )


def generate_zipsr_v3_ptx(
    *,
    target: str,
    stochastic_rounding: bool = True,
    use_hw_cvt_rs: bool | None = None,
    multi_tensor: bool = False,
    blocks_per_warp: int = ZIPSR_V3_BLOCKS_PER_WARP,
    device_seed: bool = False,
) -> tuple[str, str]:
    """Generate clean-room ``v3`` O(1)-LUT + ``.ftz`` + multi-block (and optional fused multi-tensor) PTX 8.8.

    Builds on ``v2`` with four hardware-grounded optimizations:
      1. O(1) exact direct-indexed quantization via CTA-shared ``LDS.64``/``LDS.128`` tables
         (32 linear NF4 bins + 28 IEEE-754 log-bit ``sqrt(v)`` buckets, zero collisions, 1 exact
         boundary comparison) plus shared-loaded ``c_nf4``/``c_v`` (zero divergent ``LDC`` replays).
      2. ``sqrt.approx.ftz.f32`` and ``rcp.approx.ftz.f32`` (eliminates ``ptxas`` subnormal-guard
         expansion on strictly positive/clamped scales), warp-hoisted AdamW factors, and
         ``s_scale_n``-cancelled preconditioner-space ``p_lo`` with zero-``I2FP`` ``u_12`` ``LOP3+FFMA``.
      3. Single ``lowbias32`` seed per thread + fast Weyl/Murmur3 steps (retaining full 23-bit
         uniform resolution for ``v`` stochastic rounding down to ``P(v->0) ~ 1e-6``).
      4. Uniform ``bra.uni`` multi-block loop (``blocks_per_warp=8``) amortizing prologue & shared-LUT
         init across 32 blocks per CTA, plus an optional capturable fused multi-tensor variant
         (``multi_tensor=True``) dispatching an entire parameter group in one kernel launch.
    """
    hw_rs = sq.supports_hw_bf16_sr(target) if use_hw_cvt_rs is None else bool(use_hw_cvt_rs)
    if hw_rs and not sq.supports_hw_bf16_sr(target):
        hw_rs = False
    tables = _build_zipsr_v3_o1_tables()
    mt_tag = "_mt" if multi_tensor else ""
    dseed_tag = "_dseed" if device_seed else ""
    kname = f"sleek_zipsr_v3_k{int(blocks_per_warp)}{mt_tag}{dseed_tag}_bfloat16_bfloat16_srw{int(stochastic_rounding)}_hw{int(hw_rs)}"

    def _u32_init(vals: list[int]) -> str:
        return ", ".join(str(int(v)) for v in vals)

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".const .align 16 .f32 c_nf4[16]    = {{{_f32_const_init(tables['nf4'])}}};",
        f".const .align 16 .f32 c_v[16]      = {{{_f32_const_init(tables['v_cb'])}}};",
        f".const .align 16 .u32 c_m_cand[32] = {{{_u32_init(tables['m_cand'])}}};",
        f".const .align 16 .f32 c_m_mid[32]  = {{{_f32_const_init(tables['m_mid'])}}};",
        f".const .align 16 .u32 c_v_c[32]    = {{{_u32_init(tables['v_c'])}}};",
        f".const .align 16 .f32 c_v_s0[32]   = {{{_f32_const_init(tables['v_s0'])}}};",
        f".const .align 16 .f32 c_v_s1[32]   = {{{_f32_const_init(tables['v_s1'])}}};",
        f".const .align 16 .f32 c_v_s2[32]   = {{{_f32_const_init(tables['v_s2'])}}};",
        "",
        f".visible .entry {kname}(",
    ]
    if multi_tensor:
        lines.extend(
            [
                "    .param .u64 p_desc,",
                "    .param .u64 p_blk_ends,",
                "    .param .u32 p_num_tensors,",
                "    .param .u32 p_total_blocks,",
                "    .param .u64 p_lr,",
                "    .param .u64 p_inv_bc1,",
                "    .param .u64 p_inv_bc2,",
                "    .param .u64 p_inv_bc2_next,",
                "    .param .u64 p_clip_scale,",
                "    .param .u64 p_step_u32,",
                "    .param .u64 p_seed_u32," if device_seed else "    .param .u32 p_seed,",
                "    .param .f32 p_wd,",
                "    .param .f32 p_b1,",
                "    .param .f32 p_b2,",
                "    .param .f32 p_eps",
            ]
        )
    else:
        lines.extend(
            [
                "    .param .u64 p_param,",
                "    .param .u64 p_grad,",
                "    .param .u64 p_mq,",
                "    .param .u64 p_vq,",
                "    .param .u64 p_sm,",
                "    .param .u64 p_sv,",
                "    .param .u64 p_lr,",
                "    .param .u64 p_inv_bc1,",
                "    .param .u64 p_inv_bc2,",
                "    .param .u64 p_inv_bc2_next,",
                "    .param .u64 p_clip_scale,",
                "    .param .u64 p_step_u32,",
                "    .param .u32 p_numel,",
                "    .param .u64 p_seed_u32," if device_seed else "    .param .u32 p_seed,",
                "    .param .u32 p_param_id,",
                "    .param .f32 p_wd,",
                "    .param .f32 p_b1,",
                "    .param .f32 p_b2,",
                "    .param .f32 p_eps",
            ]
        )
    lines.extend(
        [
            ") {",
            "    .shared .align 16 .u32 sm_m[64];",
            "    .shared .align 16 .u32 sm_v[128];",
            "    .shared .align 16 .f32 sm_nf4[16];",
            "    .shared .align 16 .f32 sm_v_deq[16];",
            "    .reg .pred %p_full, %p_align, %p_valid<4>, %p_b0, %p_fin, %p_up, %p_pos, %p_mpos, %p_spos, %p_l0, %p_loop;",
            "    .reg .b16 %sr_h0, %sr_h1, %rn_h0, %tmp_h0, %mq_u16, %vq_u16;",
            "    .reg .b32 %p01, %p23, %g01, %g23, %o01, %o23, %rs_r;",
            "    .reg .u32 %r_tid, %r_ctaid, %lane, %warp_local, %blk_start, %blk_end_w, %g_blk, %blk_id, %base, %idx0, %numel, %seed, %pid, %step, %rng_step, %rng_base;",
            "    .reg .u32 %ntensors, %tot_blks, %bs_lo, %bs_hi, %bs_mid, %bs_val, %t_blk_start, %cur_t_end, %t_idx;",
            "    .reg .u32 %mq_raw, %vq_raw, %mq_pack, %vq_pack, %nib<4>, %qm<4>, %qv<4>, %bin<4>, %tmp_u<4>, %rng_s, %rng_u0;",
            "    .reg .s32 %sbin<4>;",
            "    .reg .u64 %rd_desc, %rd_ends, %rd_p, %rd_g, %rd_mq, %rd_vq, %rd_sm, %rd_sv, %rd_sc, %rd_c, %tmp_rd0, %rd_p_lane, %rd_g_lane;",
            "    .reg .f32 %lut_nf4, %lut_v, %lut_m_mid, %lut_v_s0, %lut_v_s1, %lut_v_s2;",
            "    .reg .u32 %lut_m_cand, %lut_v_c, %sm_off, %sm_m_base, %sm_v_base, %sm_addr;",
            "    .reg .f32 %lr, %inv_bc1, %inv_bc2, %inv_bc2_n, %s_inv_bc2, %s_inv_bc2_n;",
            "    .reg .f32 %clip_s, %wd, %b1, %b2, %one_m_b1_c, %one_m_b2_c2, %b1_sm, %b2_sv, %neg_lr_inv_bc1, %eps, %eps_hat, %decay;",
            "    .reg .f32 %sm_old, %sv_old, %sm_new, %sv_new, %s_max, %inv_sm, %inv_s_max, %s_scale_n;",
            "    .reg .f32 %p<4>, %g<4>, %m<4>, %s<4>, %mold<4>, %vold<4>, %pnew<4>, %un<4>, %mv<4>, %sa<4>, %sb<4>, %sc<4>, %qlo<4>, %qhi<4>;",
            "    .reg .f32 %am_lane, %as_lane, %shfl_v, %v_tmp, %denom, %a_lo, %a_v, %u_12, %neg_f2, %tmp_f<4>;",
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    and.b32 %lane, %r_tid, 31;",
            "    shr.u32 %warp_local, %r_tid, 5;",
            "",
            "    setp.lt.u32 %p_l0, %r_tid, 32;",
            "    @!%p_l0 bra SKIP_SM_INIT;",
            "    shl.b32 %tmp_u0, %r_tid, 2;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    mov.u64 %rd_c, c_m_cand; add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.u32 %lut_m_cand, [%rd_c];",
            "    mov.u64 %rd_c, c_m_mid;  add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_m_mid,  [%rd_c];",
            "    mov.u64 %rd_c, c_v_c;    add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.u32 %lut_v_c,    [%rd_c];",
            "    mov.u64 %rd_c, c_v_s0;   add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_v_s0,   [%rd_c];",
            "    mov.u64 %rd_c, c_v_s1;   add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_v_s1,   [%rd_c];",
            "    mov.u64 %rd_c, c_v_s2;   add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_v_s2,   [%rd_c];",
            "    mov.u32 %sm_m_base, sm_m;",
            "    mov.u32 %sm_v_base, sm_v;",
            "    shl.b32 %sm_off, %r_tid, 3;",
            "    add.u32 %sm_addr, %sm_m_base, %sm_off;",
            "    mov.b32 %tmp_u1, %lut_m_mid;",
            "    st.shared.v2.u32 [%sm_addr], {%lut_m_cand, %tmp_u1};",
            "    shl.b32 %sm_off, %r_tid, 4;",
            "    add.u32 %sm_addr, %sm_v_base, %sm_off;",
            "    mov.b32 %tmp_u1, %lut_v_s0;",
            "    mov.b32 %tmp_u2, %lut_v_s1;",
            "    mov.b32 %tmp_u3, %lut_v_s2;",
            "    st.shared.v4.u32 [%sm_addr], {%lut_v_c, %tmp_u1, %tmp_u2, %tmp_u3};",
            "    setp.lt.u32 %p_l0, %r_tid, 16;",
            "    @!%p_l0 bra SKIP_SM_INIT;",
            "    mov.u64 %rd_c, c_nf4; add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_nf4, [%rd_c];",
            "    mov.u64 %rd_c, c_v;   add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_v,   [%rd_c];",
            "    mov.u32 %sm_addr, sm_nf4;   add.u32 %sm_addr, %sm_addr, %tmp_u0; st.shared.f32 [%sm_addr], %lut_nf4;",
            "    mov.u32 %sm_addr, sm_v_deq; add.u32 %sm_addr, %sm_addr, %tmp_u0; st.shared.f32 [%sm_addr], %lut_v;",
            "SKIP_SM_INIT:",
            "    bar.sync 0;",
            "    mov.u32 %sm_m_base, sm_m;",
            "    mov.u32 %sm_v_base, sm_v;",
            "",
            "    shl.b32 %tmp_u0, %r_ctaid, 2;",
            "    add.u32 %tmp_u0, %tmp_u0, %warp_local;",
            f"    mul.lo.u32 %blk_start, %tmp_u0, {int(blocks_per_warp)};" if int(blocks_per_warp) > 1 else "    mov.u32 %blk_start, %tmp_u0;",
            f"    add.u32 %blk_end_w, %blk_start, {int(blocks_per_warp)};",
        ]
    )
    if multi_tensor:
        lines.extend(
            [
                "    ld.param.u32 %tot_blks, [p_total_blocks];",
                "    setp.ge.u32 %p_l0, %blk_start, %tot_blks;",
                "    @%p_l0 bra.uni EXIT;",
                "    min.u32 %blk_end_w, %blk_end_w, %tot_blks;",
            ]
        )
    else:
        lines.extend(
            [
                "    ld.param.u32 %numel, [p_numel];",
                "    add.u32 %tmp_u0, %numel, 127;",
                "    shr.u32 %tot_blks, %tmp_u0, 7;",
                "    setp.ge.u32 %p_l0, %blk_start, %tot_blks;",
                "    @%p_l0 bra.uni EXIT;",
                "    min.u32 %blk_end_w, %blk_end_w, %tot_blks;",
            ]
        )

    lines.extend(
        [
            "    and.b32 %tmp_u0, %lane, 15;",
            "    shl.b32 %tmp_u0, %tmp_u0, 2;",
            "    mov.u32 %sm_addr, sm_nf4;   add.u32 %sm_addr, %sm_addr, %tmp_u0; ld.shared.f32 %lut_nf4, [%sm_addr];",
            "    mov.u32 %sm_addr, sm_v_deq; add.u32 %sm_addr, %sm_addr, %tmp_u0; ld.shared.f32 %lut_v,   [%sm_addr];",
            "",
            "    ld.param.u64 %rd_sc, [p_lr];           ld.global.f32 %lr, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc1];      ld.global.f32 %inv_bc1, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc2];      ld.global.f32 %inv_bc2, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc2_next]; ld.global.f32 %inv_bc2_n, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_clip_scale];   ld.global.f32 %clip_s, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_step_u32];     ld.global.u32 %step, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_seed_u32];     ld.global.u32 %seed, [%rd_sc];"
            if device_seed
            else "    ld.param.u32 %seed, [p_seed];",
            "    ld.param.f32 %wd, [p_wd];",
            "    ld.param.f32 %b1, [p_b1];",
            "    ld.param.f32 %b2, [p_b2];",
            "    ld.param.f32 %eps, [p_eps];",
            "    sub.f32 %tmp_f0, 0f3F800000, %b1;",
            "    mul.f32 %one_m_b1_c, %tmp_f0, %clip_s;",
            "    sub.f32 %tmp_f0, 0f3F800000, %b2;",
            "    mul.f32 %tmp_f1, %clip_s, %clip_s;",
            "    mul.f32 %one_m_b2_c2, %tmp_f0, %tmp_f1;",
            "    mul.f32 %tmp_f0, %lr, %wd;",
            "    sub.f32 %decay, 0f3F800000, %tmp_f0;",
            "    mul.f32 %neg_lr_inv_bc1, %lr, %inv_bc1;",
            "    neg.f32 %neg_lr_inv_bc1, %neg_lr_inv_bc1;",
            "    sqrt.approx.ftz.f32 %s_inv_bc2, %inv_bc2;",
            "    sqrt.approx.ftz.f32 %s_inv_bc2_n, %inv_bc2_n;",
            "    mul.lo.u32 %tmp_u0, %step, 0x9E3779B1;",
            "    xor.b32 %rng_step, %seed, %tmp_u0;",
        ]
    )

    if multi_tensor:
        lines.extend(
            [
                "    mov.u32 %g_blk, %blk_start;",
                "    mov.u32 %cur_t_end, 0;",
                "",
                "BLK_LOOP:",
                "    setp.lt.u32 %p_l0, %g_blk, %cur_t_end;",
                "    @%p_l0 bra.uni SAME_TENSOR;",
                "    ld.param.u64 %rd_ends, [p_blk_ends];",
                "    ld.param.u32 %ntensors, [p_num_tensors];",
                "    mov.u32 %bs_lo, 0;",
                "    mov.u32 %bs_hi, %ntensors;",
                "BS_LOOP:",
                "    setp.ge.u32 %p_l0, %bs_lo, %bs_hi;",
                "    @%p_l0 bra.uni BS_DONE;",
                "    add.u32 %bs_mid, %bs_lo, %bs_hi;",
                "    shr.u32 %bs_mid, %bs_mid, 1;",
                "    mul.wide.u32 %tmp_rd0, %bs_mid, 4;",
                "    add.u64 %rd_c, %rd_ends, %tmp_rd0;",
                "    ld.global.u32 %bs_val, [%rd_c];",
                "    setp.le.u32 %p_l0, %bs_val, %g_blk;",
                "    add.u32 %tmp_u0, %bs_mid, 1;",
                "    selp.u32 %bs_lo, %tmp_u0, %bs_lo, %p_l0;",
                "    selp.u32 %bs_hi, %bs_hi, %bs_mid, %p_l0;",
                "    bra.uni BS_LOOP;",
                "BS_DONE:",
                "    mov.u32 %t_idx, %bs_lo;",
                "    mul.wide.u32 %tmp_rd0, %t_idx, 4;",
                "    add.u64 %rd_c, %rd_ends, %tmp_rd0;",
                "    ld.global.u32 %cur_t_end, [%rd_c];",
                "SAME_TENSOR:",
                "    ld.param.u64 %rd_desc, [p_desc];",
                "    mul.wide.u32 %tmp_rd0, %t_idx, 64;",
                "    add.u64 %rd_c, %rd_desc, %tmp_rd0;",
                "    ld.global.v2.u64 {%rd_p, %rd_g}, [%rd_c + 0];",
                "    ld.global.v2.u64 {%rd_mq, %rd_vq}, [%rd_c + 16];",
                "    ld.global.v2.u64 {%rd_sm, %rd_sv}, [%rd_c + 32];",
                "    ld.global.v4.u32 {%t_blk_start, %numel, %pid, %tmp_u0}, [%rd_c + 48];",
                "    or.b64 %tmp_rd0, %rd_p, %rd_g;",
                "    cvt.u32.u64 %tmp_u0, %tmp_rd0;",
                "    and.b32 %tmp_u0, %tmp_u0, 7;",
                "    setp.eq.u32 %p_align, %tmp_u0, 0;",
                "    mul.lo.u32 %tmp_u1, %pid, 0x85EBCA77;",
                "    xor.b32 %rng_base, %rng_step, %tmp_u1;",
                "    sub.u32 %blk_id, %g_blk, %t_blk_start;",
            ]
        )
    else:
        lines.extend(
            [
                "    ld.param.u64 %rd_p, [p_param];",
                "    ld.param.u64 %rd_g, [p_grad];",
                "    ld.param.u64 %rd_mq, [p_mq];",
                "    ld.param.u64 %rd_vq, [p_vq];",
                "    ld.param.u64 %rd_sm, [p_sm];",
                "    ld.param.u64 %rd_sv, [p_sv];",
                "    ld.param.u32 %pid, [p_param_id];",
                "    or.b64 %tmp_rd0, %rd_p, %rd_g;",
                "    cvt.u32.u64 %tmp_u0, %tmp_rd0;",
                "    and.b32 %tmp_u0, %tmp_u0, 7;",
                "    setp.eq.u32 %p_align, %tmp_u0, 0;",
                "    mul.lo.u32 %tmp_u1, %pid, 0x85EBCA77;",
                "    xor.b32 %rng_base, %rng_step, %tmp_u1;",
                "    mov.u32 %blk_id, %blk_start;",
                "",
                "BLK_LOOP:",
            ]
        )

    lines.extend(
        [
            "    shl.b32 %base, %blk_id, 7;",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %rd_c, %rd_sm, %tmp_rd0; ld.global.f32 %sm_old, [%rd_c];",
            "    add.u64 %rd_c, %rd_sv, %tmp_rd0; ld.global.f32 %sv_old, [%rd_c];",
            "    mul.f32 %b1_sm, %b1, %sm_old;",
            "    mul.f32 %b2_sv, %b2, %sv_old;",
            "    shl.b32 %tmp_u0, %blk_id, 6;",
            "    shl.b32 %tmp_u1, %lane, 1;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    add.u64 %rd_c, %rd_mq, %tmp_rd0; ld.global.u16 %mq_u16, [%rd_c]; cvt.u32.u16 %mq_raw, %mq_u16;",
            "    add.u64 %rd_c, %rd_vq, %tmp_rd0; ld.global.u16 %vq_u16, [%rd_c]; cvt.u32.u16 %vq_raw, %vq_u16;",
            "",
            "    shl.b32 %tmp_u0, %lane, 2;",
            "    add.u32 %idx0, %base, %tmp_u0;",
            "    mul.wide.u32 %tmp_rd0, %idx0, 2;",
            "    add.u64 %rd_p_lane, %rd_p, %tmp_rd0;",
            "    add.u64 %rd_g_lane, %rd_g, %tmp_rd0;",
            "",
            "    add.u32 %tmp_u0, %base, 128;",
            "    setp.le.u32 %p_full, %tmp_u0, %numel;",
            "    and.pred %p_full, %p_full, %p_align;",
            "    @!%p_full bra.uni TAIL_LOAD;",
            "    ld.global.v2.u32 {%p01, %p23}, [%rd_p_lane];",
            "    ld.global.v2.u32 {%g01, %g23}, [%rd_g_lane];",
            "    shl.b32 %tmp_u0, %p01, 16;          mov.b32 %p0, %tmp_u0;",
            "    and.b32 %tmp_u0, %p01, 0xFFFF0000;  mov.b32 %p1, %tmp_u0;",
            "    shl.b32 %tmp_u0, %p23, 16;          mov.b32 %p2, %tmp_u0;",
            "    and.b32 %tmp_u0, %p23, 0xFFFF0000;  mov.b32 %p3, %tmp_u0;",
            "    shl.b32 %tmp_u0, %g01, 16;          mov.b32 %g0, %tmp_u0;",
            "    and.b32 %tmp_u0, %g01, 0xFFFF0000;  mov.b32 %g1, %tmp_u0;",
            "    shl.b32 %tmp_u0, %g23, 16;          mov.b32 %g2, %tmp_u0;",
            "    and.b32 %tmp_u0, %g23, 0xFFFF0000;  mov.b32 %g3, %tmp_u0;",
            "    bra.uni AFTER_LOAD;",
            "TAIL_LOAD:",
        ]
    )
    for k in range(4):
        lines.extend(
            [
                f"    add.u32 %tmp_u0, %idx0, {k};",
                f"    setp.lt.u32 %p_valid{k}, %tmp_u0, %numel;",
                f"    mov.f32 %p{k}, 0f00000000;",
                f"    mov.f32 %g{k}, 0f00000000;",
                "    mov.u16 %tmp_h0, 0;",
                f"    @%p_valid{k} ld.global.u16 %tmp_h0, [%rd_p_lane + {2 * k}];",
                f"    @%p_valid{k} cvt.f32.bf16 %p{k}, %tmp_h0;",
                "    mov.u16 %tmp_h0, 0;",
                f"    @%p_valid{k} ld.global.u16 %tmp_h0, [%rd_g_lane + {2 * k}];",
                f"    @%p_valid{k} cvt.f32.bf16 %g{k}, %tmp_h0;",
            ]
        )

    lines.extend(
        [
            "AFTER_LOAD:",
            "    and.b32 %nib0, %mq_raw, 15;",
            "    bfe.u32 %nib1, %mq_raw, 4, 4;",
            "    bfe.u32 %nib2, %mq_raw, 8, 4;",
            "    shr.u32 %nib3, %mq_raw, 12;",
            "    shfl.sync.idx.b32 %mold0, %lut_nf4, %nib0, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %mold1, %lut_nf4, %nib1, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %mold2, %lut_nf4, %nib2, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %mold3, %lut_nf4, %nib3, 31, 0xffffffff;",
            "    and.b32 %nib0, %vq_raw, 15;",
            "    bfe.u32 %nib1, %vq_raw, 4, 4;",
            "    bfe.u32 %nib2, %vq_raw, 8, 4;",
            "    shr.u32 %nib3, %vq_raw, 12;",
            "    shfl.sync.idx.b32 %vold0, %lut_v, %nib0, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %vold1, %lut_v, %nib1, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %vold2, %lut_v, %nib2, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %vold3, %lut_v, %nib3, 31, 0xffffffff;",
            "",
            "    mov.f32 %am_lane, 0f00000000;",
            "    mov.f32 %as_lane, 0f00000000;",
        ]
    )

    for k in range(4):
        lines.extend(
            [
                f"    mul.f32 %m{k}, %b1_sm, %mold{k};",
                f"    fma.rn.f32 %m{k}, %one_m_b1_c, %g{k}, %m{k};",
                f"    mul.f32 %tmp_f0, %g{k}, %g{k};",
                f"    mul.f32 %v_tmp, %b2_sv, %vold{k};",
                "    fma.rn.f32 %v_tmp, %one_m_b2_c2, %tmp_f0, %v_tmp;",
                "    max.f32 %v_tmp, %v_tmp, 0f00000000;",
                f"    sqrt.approx.ftz.f32 %s{k}, %v_tmp;",
                f"    fma.rn.f32 %denom, %s{k}, %s_inv_bc2, %eps;",
                "    rcp.approx.ftz.f32 %tmp_f0, %denom;",
                f"    mul.f32 %tmp_f1, %m{k}, %tmp_f0;",
                f"    mul.f32 %pnew{k}, %p{k}, %decay;",
                f"    fma.rn.f32 %pnew{k}, %tmp_f1, %neg_lr_inv_bc1, %pnew{k};",
                f"    abs.f32 %tmp_f0, %m{k};",
                "    max.f32 %am_lane, %am_lane, %tmp_f0;",
                f"    max.f32 %as_lane, %as_lane, %s{k};",
            ]
        )

    _emit_v3_lowbias32(lines, "%rng_s", "%idx0")
    if stochastic_rounding:
        _emit_bf16x2_sr_pack(lines, "%pnew0", "%pnew1", "%rng_s", "%o01", stochastic=True, use_hw_cvt_rs=hw_rs)
        _emit_v3_prng_next(lines, "%rng_s", "%rng_u0")
        _emit_bf16x2_sr_pack(lines, "%pnew2", "%pnew3", "%rng_u0", "%o23", stochastic=True, use_hw_cvt_rs=hw_rs)
    else:
        _emit_bf16x2_sr_pack(lines, "%pnew0", "%pnew1", "%rng_s", "%o01", stochastic=False, use_hw_cvt_rs=hw_rs)
        _emit_bf16x2_sr_pack(lines, "%pnew2", "%pnew3", "%rng_s", "%o23", stochastic=False, use_hw_cvt_rs=hw_rs)

    lines.extend(
        [
            "    @!%p_full bra.uni TAIL_STORE;",
            "    st.global.v2.u32 [%rd_p_lane], {%o01, %o23};",
            "    bra.uni AFTER_STORE;",
            "TAIL_STORE:",
            "    mov.b32 {%sr_h0, %sr_h1}, %o01;",
            "    @%p_valid0 st.global.u16 [%rd_p_lane + 0], %sr_h0;",
            "    @%p_valid1 st.global.u16 [%rd_p_lane + 2], %sr_h1;",
            "    mov.b32 {%sr_h0, %sr_h1}, %o23;",
            "    @%p_valid2 st.global.u16 [%rd_p_lane + 4], %sr_h0;",
            "    @%p_valid3 st.global.u16 [%rd_p_lane + 6], %sr_h1;",
            "AFTER_STORE:",
            "",
            "    mov.f32 %sm_new, %am_lane;",
            "    mov.f32 %s_max, %as_lane;",
        ]
    )
    for off in (16, 8, 4, 2, 1):
        lines.append(f"    shfl.sync.bfly.b32 %shfl_v, %sm_new, {off}, 31, 0xffffffff;")
        lines.append("    max.f32 %sm_new, %sm_new, %shfl_v;")
        lines.append(f"    shfl.sync.bfly.b32 %shfl_v, %s_max, {off}, 31, 0xffffffff;")
        lines.append("    max.f32 %s_max, %s_max, %shfl_v;")

    lines.extend(
        [
            "    mul.f32 %sv_new, %s_max, %s_max;",
            "    setp.gt.f32 %p_mpos, %sm_new, 0f04000000;",
            "    max.f32 %tmp_f1, %sm_new, 0f04000000;",
            "    rcp.approx.ftz.f32 %tmp_f0, %tmp_f1;",
            "    selp.f32 %inv_sm, %tmp_f0, 0f00000000, %p_mpos;",
            "    setp.gt.f32 %p_spos, %s_max, 0f04000000;",
            "    max.f32 %tmp_f1, %s_max, 0f04000000;",
            "    rcp.approx.ftz.f32 %tmp_f0, %tmp_f1;",
            "    selp.f32 %inv_s_max, %tmp_f0, 0f00000000, %p_spos;",
            "    mul.f32 %s_scale_n, %tmp_f1, %s_inv_bc2_n;",
            "    rcp.approx.ftz.f32 %tmp_f0, %s_scale_n;",
            "    mul.f32 %eps_hat, %eps, %tmp_f0;",
            "",
        ]
    )

    for k in range(4):
        lines.extend(
            [
                f"    mul.f32 %un{k}, %m{k}, %inv_sm;",
                f"    fma.rn.f32 %tmp_f0, %un{k}, 0f41800000, 0f41800000;",
                f"    cvt.rzi.u32.f32 %bin{k}, %tmp_f0;",
                f"    min.u32 %bin{k}, %bin{k}, 31;",
            ]
        )
    for k in range(4):
        lines.extend(
            [
                f"    shl.b32 %sm_off, %bin{k}, 3;",
                "    add.u32 %sm_addr, %sm_m_base, %sm_off;",
                f"    ld.shared.v2.u32 {{%qm{k}, %tmp_u0}}, [%sm_addr];",
                f"    mov.b32 %mv{k}, %tmp_u0;",
            ]
        )
    lines.append("    mov.u32 %mq_pack, 0;")
    for k in range(4):
        lines.extend(
            [
                f"    setp.ge.f32 %p_b0, %un{k}, %mv{k};",
                f"    add.u32 %tmp_u0, %qm{k}, 1;",
                f"    selp.u32 %qm{k}, %tmp_u0, %qm{k}, %p_b0;",
                f"    selp.u32 %qm{k}, %qm{k}, 7, %p_mpos;",
                f"    shl.b32 %tmp_u0, %qm{k}, {4 * k};" if k > 0 else "    mov.u32 %tmp_u0, %qm0;",
                "    or.b32 %mq_pack, %mq_pack, %tmp_u0;",
            ]
        )

    for k in range(4):
        lines.extend(
            [
                f"    mul.f32 %un{k}, %s{k}, %inv_s_max;",
                f"    mov.b32 %tmp_u0, %un{k};",
                "    shr.u32 %tmp_u0, %tmp_u0, 21;",
                f"    sub.s32 %sbin{k}, %tmp_u0, 480;",
                f"    max.s32 %sbin{k}, %sbin{k}, 0;",
                f"    min.s32 %sbin{k}, %sbin{k}, 27;",
            ]
        )
    for k in range(4):
        lines.extend(
            [
                f"    shl.b32 %sm_off, %sbin{k}, 4;",
                "    add.u32 %sm_addr, %sm_v_base, %sm_off;",
                f"    ld.shared.v4.u32 {{%qv{k}, %tmp_u1, %tmp_u2, %tmp_u3}}, [%sm_addr];",
                f"    mov.b32 %sa{k}, %tmp_u1;",
                f"    mov.b32 %sb{k}, %tmp_u2;",
                f"    mov.b32 %sc{k}, %tmp_u3;",
            ]
        )
    lines.append("    mov.u32 %vq_pack, 0;")
    for k in range(4):
        _emit_v3_prng_next(lines, "%rng_s", "%rng_u0")
        lines.extend(
            [
                f"    setp.ge.f32 %p_b0, %un{k}, %sb{k};",
                f"    add.u32 %tmp_u0, %qv{k}, 1;",
                f"    selp.u32 %qv{k},  %tmp_u0, %qv{k},  %p_b0;",
                f"    selp.f32 %qlo{k}, %sb{k},  %sa{k},  %p_b0;",
                f"    selp.f32 %qhi{k}, %sc{k},  %sb{k},  %p_b0;",
                "    and.b32 %tmp_u0, %rng_u0, 0x007FFFFF;",
                "    or.b32  %tmp_u0, %tmp_u0, 0x3F800000;",
                "    mov.b32 %u_12, %tmp_u0;",
                f"    add.f32 %a_lo, %qlo{k}, %eps_hat;",
                f"    sub.f32 %tmp_f0, %qhi{k}, %un{k};",
                "    mul.f32 %tmp_f1, %a_lo, %tmp_f0;",
                f"    add.f32 %a_v, %un{k}, %eps_hat;",
                f"    sub.f32 %tmp_f2, %qhi{k}, %qlo{k};",
                "    mul.f32 %tmp_f2, %a_v, %tmp_f2;",
                "    setp.gt.f32 %p_pos, %tmp_f2, 0f00000000;",
                "    neg.f32 %neg_f2, %tmp_f2;",
                "    fma.rn.f32 %tmp_f3, %u_12, %tmp_f2, %neg_f2;",
                "    setp.ge.f32 %p_up, %tmp_f3, %tmp_f1;",
                "    and.pred %p_up, %p_up, %p_pos;",
                f"    add.u32 %tmp_u0, %qv{k}, 1;",
                f"    selp.u32 %qv{k}, %tmp_u0, %qv{k}, %p_up;",
                f"    selp.u32 %qv{k}, %qv{k}, 0, %p_spos;",
                f"    shl.b32 %tmp_u0, %qv{k}, {4 * k};" if k > 0 else "    mov.u32 %tmp_u0, %qv0;",
                "    or.b32 %vq_pack, %vq_pack, %tmp_u0;",
            ]
        )

    lines.extend(
        [
            "",
            "    shl.b32 %tmp_u0, %blk_id, 6;",
            "    shl.b32 %tmp_u1, %lane, 1;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    cvt.u16.u32 %mq_u16, %mq_pack;",
            "    add.u64 %rd_c, %rd_mq, %tmp_rd0; st.global.u16 [%rd_c], %mq_u16;",
            "    cvt.u16.u32 %vq_u16, %vq_pack;",
            "    add.u64 %rd_c, %rd_vq, %tmp_rd0; st.global.u16 [%rd_c], %vq_u16;",
            "",
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %rd_c, %rd_sm, %tmp_rd0; @%p_l0 st.global.f32 [%rd_c], %sm_new;",
            "    add.u64 %rd_c, %rd_sv, %tmp_rd0; @%p_l0 st.global.f32 [%rd_c], %sv_new;",
        ]
    )
    if int(blocks_per_warp) > 1:
        if multi_tensor:
            lines.extend(
                [
                    "    add.u32 %g_blk, %g_blk, 1;",
                    "    setp.lt.u32 %p_loop, %g_blk, %blk_end_w;",
                    "    @%p_loop bra.uni BLK_LOOP;",
                ]
            )
        else:
            lines.extend(
                [
                    "    add.u32 %blk_id, %blk_id, 1;",
                    "    setp.lt.u32 %p_loop, %blk_id, %blk_end_w;",
                    "    @%p_loop bra.uni BLK_LOOP;",
                ]
            )
    lines.extend(
        [
            "EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return kname, "\n".join(lines)


def _emit_v4_pcg_lcg_step(lines: list[str], state_reg: str) -> None:
    """Single-``IMAD`` 32-bit PCG-LCG step (full 2^32 period; top 23 bits via ``>> 9``)."""
    lines.append(f"    mad.lo.u32 {state_reg}, {state_reg}, 747796405, 2891336453;")


def generate_zipsr_v4_ptx(
    *,
    target: str,
    stochastic_rounding: bool = True,
    use_hw_cvt_rs: bool | None = None,
    multi_tensor: bool = False,
    blocks_per_warp: int = ZIPSR_V3_BLOCKS_PER_WARP,
    use_pdl: bool = True,
    scalar_abi: str = "sleek",
    device_seed: bool = False,
) -> tuple[str, str]:
    """Generate clean-room ``v4`` Blackwell-native ``.f32x2`` + ``redux.sync.max.u32`` + PDL PTX 8.8.

    Builds on ``v3`` with five Blackwell-native optimizations verified via ``ptxas`` SASS, ``ncu``, and ``nsys``:
      1. Native PTX 8.8 ``.f32x2`` vector SIMD (``FMUL2``/``FFMA2``/``FADD2`` — 38 packed ops on ``sm_100a``/``sm_100f``,
         auto-lowering cleanly to scalar FP32 on ``sm_120a``) across AdamW moments, weight update, NF4 scaling, and
         division-free preconditioner-space ``v`` stochastic rounding.
      2. Single-instruction hardware warp max reduction (``redux.sync.max.u32`` -> ``CREDUX.MAX`` on ``sm_100*``,
         ``REDUX`` on ``sm_120a``), replacing ``10 SHFL.BFLY + 10 FMNMX`` (20 insts -> 2 insts, bit-exact on
         non-negative IEEE-754 floats).
      3. Blackwell Programmatic Dependent Launch (PDL): CTA-local shared-memory O(1) LUT setup and ``bar.sync 0``
         execute before ``griddepcontrol.wait`` (``ACQBULK``), overlapping kernel dispatch & prologue with the
         upstream kernel's tail; single-site ``griddepcontrol.launch_dependents`` (``PREEXIT``) on the active path
         keeps ``R2UR = 0`` and ``48`` registers on ``sm_100*`` (``40`` registers / ``91.3%`` occ on ``sm_120a``).
      4. Scaled-domain NF4 O(1) LUT (``16*mid + 16``, eliminating ``FMUL`` + ``4x SEL(..., 7)``), exact zero-guard
         ``v`` SR (``>`` eliminating ``4x FSETP.GT`` + ``4x SEL(..., 0)``), hoisted ``eps / sqrt(inv_bc2_next)``
         (``-1 MUFU.RCP``), and dropped redundant ``max(v, 0)``.
      5. ``lowbias32`` per-block seed + single-``IMAD`` PCG-LCG PRNG with ``LEA.HI`` 23-bit IEEE uniform synthesis
         and 2x2 interleaved ``LDS.128`` scheduling (retaining zero-bank-conflict ``SHFL.IDX`` dequantization).
    """
    hw_rs = sq.supports_hw_bf16_sr(target) if use_hw_cvt_rs is None else bool(use_hw_cvt_rs)
    if hw_rs and not sq.supports_hw_bf16_sr(target):
        hw_rs = False
    tables = _build_zipsr_v3_o1_tables()
    m_mid_scaled = (
        np.asarray(tables["m_mid"], dtype=np.float32) * np.float32(16.0) + np.float32(16.0)
    ).astype(np.float32)
    if scalar_abi not in ("sleek", "plugin_0d"):
        raise ValueError(f"Unsupported scalar_abi {scalar_abi!r}; expected 'sleek' or 'plugin_0d'")
    is_plug = scalar_abi == "plugin_0d"
    eff_dseed = bool(device_seed) and (not is_plug)
    mt_tag = "_mt" if multi_tensor else ""
    pdl_tag = "_pdl" if use_pdl else ""
    abi_tag = "_plug0d" if is_plug else ""
    dseed_tag = "_dseed" if eff_dseed else ""
    kname = (
        f"sleek_zipsr_v4_k{int(blocks_per_warp)}{mt_tag}{pdl_tag}{abi_tag}{dseed_tag}"
        f"_bfloat16_bfloat16_srw{int(stochastic_rounding)}_hw{int(hw_rs)}"
    )

    def _u32_init(vals: list[int]) -> str:
        return ", ".join(str(int(v)) for v in vals)

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".const .align 16 .f32 c_nf4[16]     = {{{_f32_const_init(tables['nf4'])}}};",
        f".const .align 16 .f32 c_v[16]       = {{{_f32_const_init(tables['v_cb'])}}};",
        f".const .align 16 .u32 c_m_cand[32]  = {{{_u32_init(tables['m_cand'])}}};",
        f".const .align 16 .f32 c_m_mids[32]  = {{{_f32_const_init(m_mid_scaled)}}};",
        f".const .align 16 .u32 c_v_c[32]     = {{{_u32_init(tables['v_c'])}}};",
        f".const .align 16 .f32 c_v_s0[32]    = {{{_f32_const_init(tables['v_s0'])}}};",
        f".const .align 16 .f32 c_v_s1[32]    = {{{_f32_const_init(tables['v_s1'])}}};",
        f".const .align 16 .f32 c_v_s2[32]    = {{{_f32_const_init(tables['v_s2'])}}};",
        "",
        f".visible .entry {kname}(",
    ]
    scalar_params = (
        [
            "    .param .u64 p_lr,",
            "    .param .u64 p_inv_bc1,",
            "    .param .u64 p_inv_bc2,",
            "    .param .u64 p_step_f32,",
        ]
        if is_plug
        else [
            "    .param .u64 p_lr,",
            "    .param .u64 p_inv_bc1,",
            "    .param .u64 p_inv_bc2,",
            "    .param .u64 p_inv_bc2_next,",
            "    .param .u64 p_clip_scale,",
            "    .param .u64 p_step_u32,",
        ]
    )
    if multi_tensor:
        lines.extend(
            [
                "    .param .u64 p_desc,",
                "    .param .u64 p_blk_ends,",
                "    .param .u32 p_num_tensors,",
                "    .param .u32 p_total_blocks,",
                *scalar_params,
                "    .param .u64 p_seed_u32," if eff_dseed else "    .param .u32 p_seed,",
                "    .param .f32 p_wd,",
                "    .param .f32 p_b1,",
                "    .param .f32 p_b2,",
                "    .param .f32 p_eps",
            ]
        )
    else:
        lines.extend(
            [
                "    .param .u64 p_param,",
                "    .param .u64 p_grad,",
                "    .param .u64 p_mq,",
                "    .param .u64 p_vq,",
                "    .param .u64 p_sm,",
                "    .param .u64 p_sv,",
                *scalar_params,
                "    .param .u32 p_numel,",
                "    .param .u64 p_seed_u32," if eff_dseed else "    .param .u32 p_seed,",
                "    .param .u32 p_param_id,",
                "    .param .f32 p_wd,",
                "    .param .f32 p_b1,",
                "    .param .f32 p_b2,",
                "    .param .f32 p_eps",
            ]
        )
    lines.extend(
        [
            ") {",
            "    .shared .align 16 .u32 sm_m[64];",
            "    .shared .align 16 .u32 sm_v[128];",
            "    .shared .align 16 .f32 sm_nf4[16];",
            "    .shared .align 16 .f32 sm_v_deq[16];",
            "    .reg .pred %p_full, %p_align, %p_valid<4>, %p_b0, %p_fin, %p_up, %p_mpos, %p_spos, %p_l0, %p_loop;",
            "    .reg .b16 %sr_h0, %sr_h1, %rn_h0, %tmp_h0, %mq_u16, %vq_u16;",
            "    .reg .b32 %p01, %p23, %g01, %g23, %o01, %o23, %rs_r;",
            "    .reg .u32 %r_tid, %r_ctaid, %lane, %warp_local, %blk_start, %blk_end_w, %g_blk, %blk_id, %base, %idx0, %numel, %seed, %pid, %step, %rng_step, %rng_base;",
            "    .reg .u32 %ntensors, %tot_blks, %bs_lo, %bs_hi, %bs_mid, %bs_val, %t_blk_start, %cur_t_end, %t_idx;",
            "    .reg .u32 %mq_raw, %vq_raw, %mq_pack, %vq_pack, %nib<4>, %qm<4>, %qv<2>, %bin<4>, %tmp_u<4>, %rng_s, %rng_u0;",
            "    .reg .s32 %sbin<2>;",
            "    .reg .u64 %rd_desc, %rd_ends, %rd_p, %rd_g, %rd_mq, %rd_vq, %rd_sm, %rd_sv, %rd_sc, %rd_c, %tmp_rd0, %rd_p_lane, %rd_g_lane;",
            "    .reg .b64 %v_p01, %v_p23, %v_g01, %v_g23, %v_mold01, %v_mold23, %v_vold01, %v_vold23;",
            "    .reg .b64 %v_m01, %v_m23, %v_v01, %v_v23, %v_s01, %v_s23, %v_invd01, %v_invd23, %v_pnew01, %v_pnew23;",
            "    .reg .b64 %v_k0, %v_k1, %v_c16, %v_c1, %v_un, %v_qlo, %v_qhi, %v_alo, %v_av, %v_d1, %v_d2, %v_num, %v_den, %v_u12, %v_lhs, %v_eh;",
            "    .reg .f32 %lut_nf4, %lut_v, %lut_m_mid, %lut_v_s0, %lut_v_s1, %lut_v_s2;",
            "    .reg .u32 %lut_m_cand, %lut_v_c, %sm_off, %sm_m_base, %sm_v_base, %sm_addr;",
            "    .reg .f32 %lr, %inv_bc1, %inv_bc2, %inv_bc2_n, %s_inv_bc2, %eps_over_sbc2n;",
            "    .reg .f32 %clip_s, %wd, %b1, %b2, %one_m_b1_c, %one_m_b2_c2, %b1_sm, %b2_sv, %neg_lr_inv_bc1, %eps, %eps_hat, %decay;",
            "    .reg .f32 %sm_old, %sv_old, %sm_new, %sv_new, %s_max, %inv_sm16, %inv_s_max;",
            "    .reg .f32 %p<4>, %g<4>, %m<4>, %s<4>, %mold<4>, %vold<4>, %pnew<4>, %smv<4>, %mv<4>, %sa<2>, %sb<2>, %sc<2>, %qlo<2>, %qhi<2>;",
            "    .reg .f32 %am_lane, %as_lane, %inv_d<4>, %u_12, %u_12b, %tmp_f<4>;",
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    and.b32 %lane, %r_tid, 31;",
            "    shr.u32 %warp_local, %r_tid, 5;",
            "",
            "    setp.lt.u32 %p_l0, %r_tid, 32;",
            "    @!%p_l0 bra SKIP_SM_INIT;",
            "    shl.b32 %tmp_u0, %r_tid, 2;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    mov.u64 %rd_c, c_m_cand; add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.u32 %lut_m_cand, [%rd_c];",
            "    mov.u64 %rd_c, c_m_mids; add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_m_mid,  [%rd_c];",
            "    mov.u64 %rd_c, c_v_c;    add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.u32 %lut_v_c,    [%rd_c];",
            "    mov.u64 %rd_c, c_v_s0;   add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_v_s0,   [%rd_c];",
            "    mov.u64 %rd_c, c_v_s1;   add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_v_s1,   [%rd_c];",
            "    mov.u64 %rd_c, c_v_s2;   add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_v_s2,   [%rd_c];",
            "    mov.u32 %sm_m_base, sm_m;",
            "    mov.u32 %sm_v_base, sm_v;",
            "    shl.b32 %sm_off, %r_tid, 3;",
            "    add.u32 %sm_addr, %sm_m_base, %sm_off;",
            "    mov.b32 %tmp_u1, %lut_m_mid;",
            "    st.shared.v2.u32 [%sm_addr], {%lut_m_cand, %tmp_u1};",
            "    shl.b32 %sm_off, %r_tid, 4;",
            "    add.u32 %sm_addr, %sm_v_base, %sm_off;",
            "    mov.b32 %tmp_u1, %lut_v_s0;",
            "    mov.b32 %tmp_u2, %lut_v_s1;",
            "    mov.b32 %tmp_u3, %lut_v_s2;",
            "    st.shared.v4.u32 [%sm_addr], {%lut_v_c, %tmp_u1, %tmp_u2, %tmp_u3};",
            "    setp.lt.u32 %p_l0, %r_tid, 16;",
            "    @!%p_l0 bra SKIP_SM_INIT;",
            "    mov.u64 %rd_c, c_nf4; add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_nf4, [%rd_c];",
            "    mov.u64 %rd_c, c_v;   add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_v,   [%rd_c];",
            "    mov.u32 %sm_addr, sm_nf4;   add.u32 %sm_addr, %sm_addr, %tmp_u0; st.shared.f32 [%sm_addr], %lut_nf4;",
            "    mov.u32 %sm_addr, sm_v_deq; add.u32 %sm_addr, %sm_addr, %tmp_u0; st.shared.f32 [%sm_addr], %lut_v;",
            "SKIP_SM_INIT:",
            "    bar.sync 0;",
            "    mov.u32 %sm_m_base, sm_m;",
            "    mov.u32 %sm_v_base, sm_v;",
            "    shl.b32 %tmp_u0, %r_ctaid, 2;",
            "    add.u32 %tmp_u0, %tmp_u0, %warp_local;",
            f"    mul.lo.u32 %blk_start, %tmp_u0, {int(blocks_per_warp)};"
            if int(blocks_per_warp) > 1
            else "    mov.u32 %blk_start, %tmp_u0;",
            f"    add.u32 %blk_end_w, %blk_start, {int(blocks_per_warp)};",
            "    and.b32 %tmp_u0, %lane, 15;",
            "    shl.b32 %tmp_u0, %tmp_u0, 2;",
            "    mov.u32 %sm_addr, sm_nf4;   add.u32 %sm_addr, %sm_addr, %tmp_u0; ld.shared.f32 %lut_nf4, [%sm_addr];",
            "    mov.u32 %sm_addr, sm_v_deq; add.u32 %sm_addr, %sm_addr, %tmp_u0; ld.shared.f32 %lut_v,   [%sm_addr];",
        ]
    )
    if multi_tensor:
        lines.extend(
            [
                "    ld.param.u32 %tot_blks, [p_total_blocks];",
                "    setp.ge.u32 %p_l0, %blk_start, %tot_blks;",
                "    @%p_l0 bra.uni EARLY_EXIT;",
                "    min.u32 %blk_end_w, %blk_end_w, %tot_blks;",
            ]
        )
    else:
        lines.extend(
            [
                "    ld.param.u32 %numel, [p_numel];",
                "    add.u32 %tmp_u0, %numel, 127;",
                "    shr.u32 %tot_blks, %tmp_u0, 7;",
                "    setp.ge.u32 %p_l0, %blk_start, %tot_blks;",
                "    @%p_l0 bra.uni EARLY_EXIT;",
                "    min.u32 %blk_end_w, %blk_end_w, %tot_blks;",
            ]
        )

    if not eff_dseed:
        lines.append("    ld.param.u32 %seed, [p_seed];")
    lines.extend(
        [
            "    ld.param.f32 %wd, [p_wd];",
            "    ld.param.f32 %b1, [p_b1];",
            "    ld.param.f32 %b2, [p_b2];",
            "    ld.param.f32 %eps, [p_eps];",
        ]
    )
    if use_pdl:
        lines.append("    griddepcontrol.wait;")

    if is_plug:
        # Plugin 0-D scalar ABI: inv_bc2_t = 1/sqrt(1 - beta2^t), step_t = float32(step - 1), clip_scale = 1.0
        lines.extend(
            [
                "    ld.param.u64 %rd_sc, [p_lr];       ld.global.f32 %lr, [%rd_sc];",
                "    ld.param.u64 %rd_sc, [p_inv_bc1];  ld.global.f32 %inv_bc1, [%rd_sc];",
                "    ld.param.u64 %rd_sc, [p_inv_bc2];  ld.global.f32 %s_inv_bc2, [%rd_sc];",
                "    ld.param.u64 %rd_sc, [p_step_f32]; ld.global.f32 %tmp_f0, [%rd_sc];",
                "    cvt.rni.u32.f32 %step, %tmp_f0;",
                "    add.u32 %step, %step, 1;",
                "    sub.f32 %one_m_b1_c, 0f3F800000, %b1;",
                "    sub.f32 %one_m_b2_c2, 0f3F800000, %b2;",
                "    mul.f32 %tmp_f0, %lr, %wd;",
                "    sub.f32 %decay, 0f3F800000, %tmp_f0;",
                "    mul.f32 %neg_lr_inv_bc1, %lr, %inv_bc1;",
                "    neg.f32 %neg_lr_inv_bc1, %neg_lr_inv_bc1;",
                "    mul.f32 %tmp_f0, %s_inv_bc2, %s_inv_bc2;",
                "    rcp.approx.ftz.f32 %tmp_f0, %tmp_f0;",
                "    sub.f32 %tmp_f0, 0f3F800000, %tmp_f0;",
                "    mul.f32 %tmp_f0, %tmp_f0, %b2;",
                "    sub.f32 %tmp_f0, 0f3F800000, %tmp_f0;",
                "    max.f32 %tmp_f0, %tmp_f0, 0f0D800000;",
                "    sqrt.approx.ftz.f32 %tmp_f0, %tmp_f0;",
                "    mul.f32 %eps_over_sbc2n, %eps, %tmp_f0;",
                "    mul.lo.u32 %tmp_u0, %step, 0x9E3779B1;",
                "    xor.b32 %rng_step, %seed, %tmp_u0;",
                "    mov.f32 %tmp_f0, 0f41800000;",
                "    mov.b64 %v_c16, {%tmp_f0, %tmp_f0};",
                "    mov.f32 %tmp_f1, 0f3F800000;",
                "    mov.b64 %v_c1, {%tmp_f1, %tmp_f1};",
            ]
        )
    else:
        lines.extend(
            [
                "    ld.param.u64 %rd_sc, [p_lr];           ld.global.f32 %lr, [%rd_sc];",
                "    ld.param.u64 %rd_sc, [p_inv_bc1];      ld.global.f32 %inv_bc1, [%rd_sc];",
                "    ld.param.u64 %rd_sc, [p_inv_bc2];      ld.global.f32 %inv_bc2, [%rd_sc];",
                "    ld.param.u64 %rd_sc, [p_inv_bc2_next]; ld.global.f32 %inv_bc2_n, [%rd_sc];",
                "    ld.param.u64 %rd_sc, [p_clip_scale];   ld.global.f32 %clip_s, [%rd_sc];",
                "    ld.param.u64 %rd_sc, [p_step_u32];     ld.global.u32 %step, [%rd_sc];",
                *(["    ld.param.u64 %rd_sc, [p_seed_u32];     ld.global.u32 %seed, [%rd_sc];"] if eff_dseed else []),
                "    sub.f32 %tmp_f0, 0f3F800000, %b1;",
                "    mul.f32 %one_m_b1_c, %tmp_f0, %clip_s;",
                "    sub.f32 %tmp_f0, 0f3F800000, %b2;",
                "    mul.f32 %tmp_f1, %clip_s, %clip_s;",
                "    mul.f32 %one_m_b2_c2, %tmp_f0, %tmp_f1;",
                "    mul.f32 %tmp_f0, %lr, %wd;",
                "    sub.f32 %decay, 0f3F800000, %tmp_f0;",
                "    mul.f32 %neg_lr_inv_bc1, %lr, %inv_bc1;",
                "    neg.f32 %neg_lr_inv_bc1, %neg_lr_inv_bc1;",
                "    sqrt.approx.ftz.f32 %s_inv_bc2, %inv_bc2;",
                "    sqrt.approx.ftz.f32 %tmp_f0, %inv_bc2_n;",
                "    rcp.approx.ftz.f32 %tmp_f0, %tmp_f0;",
                "    mul.f32 %eps_over_sbc2n, %eps, %tmp_f0;",
                "    mul.lo.u32 %tmp_u0, %step, 0x9E3779B1;",
                "    xor.b32 %rng_step, %seed, %tmp_u0;",
                "    mov.f32 %tmp_f0, 0f41800000;",
                "    mov.b64 %v_c16, {%tmp_f0, %tmp_f0};",
                "    mov.f32 %tmp_f1, 0f3F800000;",
                "    mov.b64 %v_c1, {%tmp_f1, %tmp_f1};",
            ]
        )

    if multi_tensor:
        lines.extend(
            [
                "    mov.u32 %g_blk, %blk_start;",
                "    mov.u32 %cur_t_end, 0;",
                "",
                "BLK_LOOP:",
                "    setp.lt.u32 %p_l0, %g_blk, %cur_t_end;",
                "    @%p_l0 bra.uni SAME_TENSOR;",
                "    ld.param.u64 %rd_ends, [p_blk_ends];",
                "    ld.param.u32 %ntensors, [p_num_tensors];",
                "    mov.u32 %bs_lo, 0;",
                "    mov.u32 %bs_hi, %ntensors;",
                "BS_LOOP:",
                "    setp.ge.u32 %p_l0, %bs_lo, %bs_hi;",
                "    @%p_l0 bra.uni BS_DONE;",
                "    add.u32 %bs_mid, %bs_lo, %bs_hi;",
                "    shr.u32 %bs_mid, %bs_mid, 1;",
                "    mul.wide.u32 %tmp_rd0, %bs_mid, 4;",
                "    add.u64 %rd_c, %rd_ends, %tmp_rd0;",
                "    ld.global.nc.u32 %bs_val, [%rd_c];",
                "    setp.le.u32 %p_l0, %bs_val, %g_blk;",
                "    add.u32 %tmp_u0, %bs_mid, 1;",
                "    selp.u32 %bs_lo, %tmp_u0, %bs_lo, %p_l0;",
                "    selp.u32 %bs_hi, %bs_hi, %bs_mid, %p_l0;",
                "    bra.uni BS_LOOP;",
                "BS_DONE:",
                "    mov.u32 %t_idx, %bs_lo;",
                "    mul.wide.u32 %tmp_rd0, %t_idx, 4;",
                "    add.u64 %rd_c, %rd_ends, %tmp_rd0;",
                "    ld.global.nc.u32 %cur_t_end, [%rd_c];",
                "SAME_TENSOR:",
                "    ld.param.u64 %rd_desc, [p_desc];",
                "    mul.wide.u32 %tmp_rd0, %t_idx, 64;",
                "    add.u64 %rd_c, %rd_desc, %tmp_rd0;",
                "    ld.global.nc.v2.u64 {%rd_p, %rd_g}, [%rd_c + 0];",
                "    ld.global.nc.v2.u64 {%rd_mq, %rd_vq}, [%rd_c + 16];",
                "    ld.global.nc.v2.u64 {%rd_sm, %rd_sv}, [%rd_c + 32];",
                "    ld.global.nc.v4.u32 {%t_blk_start, %numel, %pid, %tmp_u0}, [%rd_c + 48];",
                "    or.b64 %tmp_rd0, %rd_p, %rd_g;",
                "    cvt.u32.u64 %tmp_u0, %tmp_rd0;",
                "    and.b32 %tmp_u0, %tmp_u0, 7;",
                "    setp.eq.u32 %p_align, %tmp_u0, 0;",
                "    mul.lo.u32 %tmp_u1, %pid, 0x85EBCA77;",
                "    xor.b32 %rng_base, %rng_step, %tmp_u1;",
                "    sub.u32 %blk_id, %g_blk, %t_blk_start;",
            ]
        )
    else:
        lines.extend(
            [
                "    ld.param.u64 %rd_p, [p_param];",
                "    ld.param.u64 %rd_g, [p_grad];",
                "    ld.param.u64 %rd_mq, [p_mq];",
                "    ld.param.u64 %rd_vq, [p_vq];",
                "    ld.param.u64 %rd_sm, [p_sm];",
                "    ld.param.u64 %rd_sv, [p_sv];",
                "    ld.param.u32 %pid, [p_param_id];",
                "    or.b64 %tmp_rd0, %rd_p, %rd_g;",
                "    cvt.u32.u64 %tmp_u0, %tmp_rd0;",
                "    and.b32 %tmp_u0, %tmp_u0, 7;",
                "    setp.eq.u32 %p_align, %tmp_u0, 0;",
                "    mul.lo.u32 %tmp_u1, %pid, 0x85EBCA77;",
                "    xor.b32 %rng_base, %rng_step, %tmp_u1;",
                "    mov.u32 %blk_id, %blk_start;",
                "",
                "BLK_LOOP:",
            ]
        )

    lines.extend(
        [
            "    shl.b32 %base, %blk_id, 7;",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %rd_c, %rd_sm, %tmp_rd0; ld.global.f32 %sm_old, [%rd_c];",
            "    add.u64 %rd_c, %rd_sv, %tmp_rd0; ld.global.f32 %sv_old, [%rd_c];",
            "    mul.f32 %b1_sm, %b1, %sm_old;",
            "    mul.f32 %b2_sv, %b2, %sv_old;",
            "    shl.b32 %tmp_u0, %blk_id, 6;",
            "    shl.b32 %tmp_u1, %lane, 1;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    add.u64 %rd_c, %rd_mq, %tmp_rd0; ld.global.u16 %mq_u16, [%rd_c]; cvt.u32.u16 %mq_raw, %mq_u16;",
            "    add.u64 %rd_c, %rd_vq, %tmp_rd0; ld.global.u16 %vq_u16, [%rd_c]; cvt.u32.u16 %vq_raw, %vq_u16;",
            "",
            "    shl.b32 %tmp_u0, %lane, 2;",
            "    add.u32 %idx0, %base, %tmp_u0;",
            "    mul.wide.u32 %tmp_rd0, %idx0, 2;",
            "    add.u64 %rd_p_lane, %rd_p, %tmp_rd0;",
            "    add.u64 %rd_g_lane, %rd_g, %tmp_rd0;",
            "",
            "    add.u32 %tmp_u0, %base, 128;",
            "    setp.le.u32 %p_full, %tmp_u0, %numel;",
            "    and.pred %p_full, %p_full, %p_align;",
            "    @!%p_full bra.uni TAIL_LOAD;",
            "    ld.global.v2.u32 {%p01, %p23}, [%rd_p_lane];",
            "    ld.global.v2.u32 {%g01, %g23}, [%rd_g_lane];",
            "    shl.b32 %tmp_u0, %p01, 16;          mov.b32 %p0, %tmp_u0;",
            "    and.b32 %tmp_u0, %p01, 0xFFFF0000;  mov.b32 %p1, %tmp_u0;",
            "    shl.b32 %tmp_u0, %p23, 16;          mov.b32 %p2, %tmp_u0;",
            "    and.b32 %tmp_u0, %p23, 0xFFFF0000;  mov.b32 %p3, %tmp_u0;",
            "    shl.b32 %tmp_u0, %g01, 16;          mov.b32 %g0, %tmp_u0;",
            "    and.b32 %tmp_u0, %g01, 0xFFFF0000;  mov.b32 %g1, %tmp_u0;",
            "    shl.b32 %tmp_u0, %g23, 16;          mov.b32 %g2, %tmp_u0;",
            "    and.b32 %tmp_u0, %g23, 0xFFFF0000;  mov.b32 %g3, %tmp_u0;",
            "    bra.uni AFTER_LOAD;",
            "TAIL_LOAD:",
        ]
    )
    for k in range(4):
        lines.extend(
            [
                f"    add.u32 %tmp_u0, %idx0, {k};",
                f"    setp.lt.u32 %p_valid{k}, %tmp_u0, %numel;",
                f"    mov.f32 %p{k}, 0f00000000;",
                f"    mov.f32 %g{k}, 0f00000000;",
                "    mov.u16 %tmp_h0, 0;",
                f"    @%p_valid{k} ld.global.u16 %tmp_h0, [%rd_p_lane + {2 * k}];",
                f"    @%p_valid{k} cvt.f32.bf16 %p{k}, %tmp_h0;",
                "    mov.u16 %tmp_h0, 0;",
                f"    @%p_valid{k} ld.global.u16 %tmp_h0, [%rd_g_lane + {2 * k}];",
                f"    @%p_valid{k} cvt.f32.bf16 %g{k}, %tmp_h0;",
            ]
        )

    lines.extend(
        [
            "AFTER_LOAD:",
            "    mov.b64 %v_g01, {%g0, %g1};",
            "    mov.b64 %v_g23, {%g2, %g3};",
            "    and.b32 %nib0, %mq_raw, 15;",
            "    bfe.u32 %nib1, %mq_raw, 4, 4;",
            "    bfe.u32 %nib2, %mq_raw, 8, 4;",
            "    shr.u32 %nib3, %mq_raw, 12;",
            "    shfl.sync.idx.b32 %mold0, %lut_nf4, %nib0, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %mold1, %lut_nf4, %nib1, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %mold2, %lut_nf4, %nib2, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %mold3, %lut_nf4, %nib3, 31, 0xffffffff;",
            "    mov.b64 %v_mold01, {%mold0, %mold1};",
            "    mov.b64 %v_mold23, {%mold2, %mold3};",
            "    mov.b64 %v_k0, {%b1_sm, %b1_sm};",
            "    mov.b64 %v_k1, {%one_m_b1_c, %one_m_b1_c};",
            "    mul.rn.f32x2 %v_m01, %v_k0, %v_mold01;",
            "    mul.rn.f32x2 %v_m23, %v_k0, %v_mold23;",
            "    fma.rn.f32x2 %v_m01, %v_k1, %v_g01, %v_m01;",
            "    fma.rn.f32x2 %v_m23, %v_k1, %v_g23, %v_m23;",
            "    mul.rn.f32x2 %v_g01, %v_g01, %v_g01;",
            "    mul.rn.f32x2 %v_g23, %v_g23, %v_g23;",
            "    and.b32 %nib0, %vq_raw, 15;",
            "    bfe.u32 %nib1, %vq_raw, 4, 4;",
            "    bfe.u32 %nib2, %vq_raw, 8, 4;",
            "    shr.u32 %nib3, %vq_raw, 12;",
            "    shfl.sync.idx.b32 %vold0, %lut_v, %nib0, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %vold1, %lut_v, %nib1, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %vold2, %lut_v, %nib2, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %vold3, %lut_v, %nib3, 31, 0xffffffff;",
            "    mov.b64 %v_vold01, {%vold0, %vold1};",
            "    mov.b64 %v_vold23, {%vold2, %vold3};",
            "    mov.b64 %v_k0, {%b2_sv, %b2_sv};",
            "    mov.b64 %v_k1, {%one_m_b2_c2, %one_m_b2_c2};",
            "    mul.rn.f32x2 %v_v01, %v_k0, %v_vold01;",
            "    mul.rn.f32x2 %v_v23, %v_k0, %v_vold23;",
            "    fma.rn.f32x2 %v_v01, %v_k1, %v_g01, %v_v01;",
            "    fma.rn.f32x2 %v_v23, %v_k1, %v_g23, %v_v23;",
            "    mov.b64 {%tmp_f0, %tmp_f1}, %v_v01;",
            "    mov.b64 {%tmp_f2, %tmp_f3}, %v_v23;",
            "    sqrt.approx.ftz.f32 %s0, %tmp_f0;",
            "    sqrt.approx.ftz.f32 %s1, %tmp_f1;",
            "    sqrt.approx.ftz.f32 %s2, %tmp_f2;",
            "    sqrt.approx.ftz.f32 %s3, %tmp_f3;",
            "    mov.b64 %v_s01, {%s0, %s1};",
            "    mov.b64 %v_s23, {%s2, %s3};",
            "    mov.b64 %v_k0, {%s_inv_bc2, %s_inv_bc2};",
            "    mov.b64 %v_k1, {%eps, %eps};",
            "    fma.rn.f32x2 %v_v01, %v_s01, %v_k0, %v_k1;",
            "    fma.rn.f32x2 %v_v23, %v_s23, %v_k0, %v_k1;",
            "    mov.b64 {%tmp_f0, %tmp_f1}, %v_v01;",
            "    mov.b64 {%tmp_f2, %tmp_f3}, %v_v23;",
            "    rcp.approx.ftz.f32 %inv_d0, %tmp_f0;",
            "    rcp.approx.ftz.f32 %inv_d1, %tmp_f1;",
            "    rcp.approx.ftz.f32 %inv_d2, %tmp_f2;",
            "    rcp.approx.ftz.f32 %inv_d3, %tmp_f3;",
            "    mov.b64 %v_invd01, {%inv_d0, %inv_d1};",
            "    mov.b64 %v_invd23, {%inv_d2, %inv_d3};",
            "    mul.rn.f32x2 %v_invd01, %v_m01, %v_invd01;",
            "    mul.rn.f32x2 %v_invd23, %v_m23, %v_invd23;",
            "    mov.b64 %v_p01, {%p0, %p1};",
            "    mov.b64 %v_p23, {%p2, %p3};",
            "    mov.b64 %v_k0, {%decay, %decay};",
            "    mov.b64 %v_k1, {%neg_lr_inv_bc1, %neg_lr_inv_bc1};",
            "    mul.rn.f32x2 %v_pnew01, %v_p01, %v_k0;",
            "    mul.rn.f32x2 %v_pnew23, %v_p23, %v_k0;",
            "    fma.rn.f32x2 %v_pnew01, %v_invd01, %v_k1, %v_pnew01;",
            "    fma.rn.f32x2 %v_pnew23, %v_invd23, %v_k1, %v_pnew23;",
            "    mov.b64 {%pnew0, %pnew1}, %v_pnew01;",
            "    mov.b64 {%pnew2, %pnew3}, %v_pnew23;",
            "    mov.b64 {%m0, %m1}, %v_m01;",
            "    mov.b64 {%m2, %m3}, %v_m23;",
            "    abs.f32 %tmp_f0, %m0; abs.f32 %tmp_f1, %m1; max.f32 %am_lane, %tmp_f0, %tmp_f1;",
            "    abs.f32 %tmp_f2, %m2; abs.f32 %tmp_f3, %m3; max.f32 %tmp_f2, %tmp_f2, %tmp_f3;",
            "    max.f32 %am_lane, %am_lane, %tmp_f2;",
            "    max.f32 %as_lane, %s0, %s1; max.f32 %tmp_f0, %s2, %s3; max.f32 %as_lane, %as_lane, %tmp_f0;",
        ]
    )

    _emit_v3_lowbias32(lines, "%rng_s", "%idx0")
    if stochastic_rounding:
        _emit_bf16x2_sr_pack(lines, "%pnew0", "%pnew1", "%rng_s", "%o01", stochastic=True, use_hw_cvt_rs=hw_rs)
        _emit_v4_pcg_lcg_step(lines, "%rng_s")
        lines.extend(
            [
                "    shr.u32 %tmp_u0, %rng_s, 16;",
                "    xor.b32 %rng_u0, %rng_s, %tmp_u0;",
            ]
        )
        _emit_bf16x2_sr_pack(lines, "%pnew2", "%pnew3", "%rng_u0", "%o23", stochastic=True, use_hw_cvt_rs=hw_rs)
    else:
        _emit_bf16x2_sr_pack(lines, "%pnew0", "%pnew1", "%rng_s", "%o01", stochastic=False, use_hw_cvt_rs=hw_rs)
        _emit_bf16x2_sr_pack(lines, "%pnew2", "%pnew3", "%rng_s", "%o23", stochastic=False, use_hw_cvt_rs=hw_rs)

    lines.extend(
        [
            "    @!%p_full bra.uni TAIL_STORE;",
            "    st.global.v2.u32 [%rd_p_lane], {%o01, %o23};",
            "    bra.uni AFTER_STORE;",
            "TAIL_STORE:",
            "    mov.b32 {%sr_h0, %sr_h1}, %o01;",
            "    @%p_valid0 st.global.u16 [%rd_p_lane + 0], %sr_h0;",
            "    @%p_valid1 st.global.u16 [%rd_p_lane + 2], %sr_h1;",
            "    mov.b32 {%sr_h0, %sr_h1}, %o23;",
            "    @%p_valid2 st.global.u16 [%rd_p_lane + 4], %sr_h0;",
            "    @%p_valid3 st.global.u16 [%rd_p_lane + 6], %sr_h1;",
            "AFTER_STORE:",
            "",
            "    mov.b32 %tmp_u0, %am_lane;",
            "    redux.sync.max.u32 %tmp_u0, %tmp_u0, 0xffffffff;",
            "    mov.b32 %sm_new, %tmp_u0;",
            "    mov.b32 %tmp_u1, %as_lane;",
            "    redux.sync.max.u32 %tmp_u1, %tmp_u1, 0xffffffff;",
            "    mov.b32 %s_max, %tmp_u1;",
            "",
            "    mul.f32 %sv_new, %s_max, %s_max;",
            "    setp.gt.f32 %p_mpos, %sm_new, 0f04000000;",
            "    max.f32 %tmp_f1, %sm_new, 0f04000000;",
            "    rcp.approx.ftz.f32 %tmp_f0, %tmp_f1;",
            "    mul.f32 %tmp_f0, %tmp_f0, 0f41800000;",
            "    selp.f32 %inv_sm16, %tmp_f0, 0f00000000, %p_mpos;",
            "    setp.gt.f32 %p_spos, %s_max, 0f04000000;",
            "    max.f32 %tmp_f1, %s_max, 0f04000000;",
            "    rcp.approx.ftz.f32 %tmp_f0, %tmp_f1;",
            "    selp.f32 %inv_s_max, %tmp_f0, 0f00000000, %p_spos;",
            "    mul.f32 %eps_hat, %eps_over_sbc2n, %inv_s_max;",
            "",
            "    mov.b64 %v_k0, {%inv_sm16, %inv_sm16};",
            "    fma.rn.f32x2 %v_m01, %v_m01, %v_k0, %v_c16;",
            "    fma.rn.f32x2 %v_m23, %v_m23, %v_k0, %v_c16;",
            "    mov.b64 {%smv0, %smv1}, %v_m01;",
            "    mov.b64 {%smv2, %smv3}, %v_m23;",
        ]
    )
    for k in range(4):
        lines.extend(
            [
                f"    cvt.rzi.u32.f32 %bin{k}, %smv{k};",
                f"    min.u32 %bin{k}, %bin{k}, 31;",
            ]
        )
    for k in range(4):
        lines.extend(
            [
                f"    shl.b32 %sm_off, %bin{k}, 3;",
                "    add.u32 %sm_addr, %sm_m_base, %sm_off;",
                f"    ld.shared.v2.u32 {{%qm{k}, %tmp_u0}}, [%sm_addr];",
                f"    mov.b32 %mv{k}, %tmp_u0;",
            ]
        )
    lines.append("    mov.u32 %mq_pack, 0;")
    for k in range(4):
        lines.extend(
            [
                f"    setp.ge.f32 %p_b0, %smv{k}, %mv{k};",
                f"    add.u32 %tmp_u0, %qm{k}, 1;",
                f"    selp.u32 %qm{k}, %tmp_u0, %qm{k}, %p_b0;",
                f"    shl.b32 %tmp_u0, %qm{k}, {4 * k};" if k > 0 else "    mov.u32 %tmp_u0, %qm0;",
                "    or.b32 %mq_pack, %mq_pack, %tmp_u0;",
            ]
        )

    lines.extend(
        [
            "    mov.b64 %v_k0, {%inv_s_max, %inv_s_max};",
            "    mul.rn.f32x2 %v_s01, %v_s01, %v_k0;",
            "    mul.rn.f32x2 %v_s23, %v_s23, %v_k0;",
            "    mov.b64 %v_eh, {%eps_hat, %eps_hat};",
            "    mov.b64 {%s0, %s1}, %v_s01;",
            "    mov.b64 {%s2, %s3}, %v_s23;",
            "    mov.u32 %vq_pack, 0;",
        ]
    )
    for pair_idx in range(2):
        k0 = 2 * pair_idx
        k1 = 2 * pair_idx + 1
        for loc, k in enumerate((k0, k1)):
            lines.extend(
                [
                    f"    mov.b32 %tmp_u0, %s{k};",
                    "    shr.u32 %tmp_u0, %tmp_u0, 21;",
                    f"    sub.s32 %sbin{loc}, %tmp_u0, 480;",
                    f"    max.s32 %sbin{loc}, %sbin{loc}, 0;",
                    f"    min.s32 %sbin{loc}, %sbin{loc}, 27;",
                    f"    shl.b32 %sm_off, %sbin{loc}, 4;",
                    "    add.u32 %sm_addr, %sm_v_base, %sm_off;",
                    f"    ld.shared.v4.u32 {{%qv{loc}, %tmp_u1, %tmp_u2, %tmp_u3}}, [%sm_addr];",
                    f"    mov.b32 %sa{loc}, %tmp_u1;",
                    f"    mov.b32 %sb{loc}, %tmp_u2;",
                    f"    mov.b32 %sc{loc}, %tmp_u3;",
                ]
            )
        for loc, k in enumerate((k0, k1)):
            lines.extend(
                [
                    f"    setp.ge.f32 %p_b0, %s{k}, %sb{loc};",
                    f"    add.u32 %tmp_u0, %qv{loc}, 1;",
                    f"    selp.u32 %qv{loc}, %tmp_u0, %qv{loc}, %p_b0;",
                    f"    selp.f32 %qlo{loc}, %sb{loc}, %sa{loc}, %p_b0;",
                    f"    selp.f32 %qhi{loc}, %sc{loc}, %sb{loc}, %p_b0;",
                ]
            )
        _emit_v4_pcg_lcg_step(lines, "%rng_s")
        lines.extend(
            [
                "    shr.u32 %tmp_u0, %rng_s, 16;",
                "    xor.b32 %tmp_u0, %rng_s, %tmp_u0;",
                "    shr.u32 %tmp_u0, %tmp_u0, 9;",
                "    or.b32  %tmp_u0, %tmp_u0, 0x3F800000;",
                "    mov.b32 %u_12, %tmp_u0;",
            ]
        )
        _emit_v4_pcg_lcg_step(lines, "%rng_s")
        lines.extend(
            [
                "    shr.u32 %tmp_u1, %rng_s, 16;",
                "    xor.b32 %tmp_u1, %rng_s, %tmp_u1;",
                "    shr.u32 %tmp_u1, %tmp_u1, 9;",
                "    or.b32  %tmp_u1, %tmp_u1, 0x3F800000;",
                "    mov.b32 %u_12b, %tmp_u1;",
                f"    mov.b64 %v_un, {{%s{k0}, %s{k1}}};",
                "    mov.b64 %v_qlo, {%qlo0, %qlo1};",
                "    mov.b64 %v_qhi, {%qhi0, %qhi1};",
                "    add.rn.f32x2 %v_alo, %v_qlo, %v_eh;",
                "    sub.rn.f32x2 %v_d1,  %v_qhi, %v_un;",
                "    mul.rn.f32x2 %v_num, %v_alo, %v_d1;",
                "    add.rn.f32x2 %v_av,  %v_un,  %v_eh;",
                "    sub.rn.f32x2 %v_d2,  %v_qhi, %v_qlo;",
                "    mul.rn.f32x2 %v_den, %v_av,  %v_d2;",
                "    mov.b64 %v_u12, {%u_12, %u_12b};",
                "    sub.rn.f32x2 %v_u12, %v_u12, %v_c1;",
                "    mul.rn.f32x2 %v_lhs, %v_u12, %v_den;",
                "    mov.b64 {%tmp_f0, %tmp_f1}, %v_lhs;",
                "    mov.b64 {%tmp_f2, %tmp_f3}, %v_num;",
                "    setp.gt.f32 %p_up, %tmp_f0, %tmp_f2;",
                "    add.u32 %tmp_u0, %qv0, 1;",
                "    selp.u32 %qv0, %tmp_u0, %qv0, %p_up;",
                "    setp.gt.f32 %p_up, %tmp_f1, %tmp_f3;",
                "    add.u32 %tmp_u0, %qv1, 1;",
                "    selp.u32 %qv1, %tmp_u0, %qv1, %p_up;",
                f"    shl.b32 %tmp_u0, %qv0, {4 * k0};" if k0 > 0 else "    mov.u32 %tmp_u0, %qv0;",
                "    or.b32 %vq_pack, %vq_pack, %tmp_u0;",
                f"    shl.b32 %tmp_u0, %qv1, {4 * k1};",
                "    or.b32 %vq_pack, %vq_pack, %tmp_u0;",
            ]
        )

    lines.extend(
        [
            "",
            "    shl.b32 %tmp_u0, %blk_id, 6;",
            "    shl.b32 %tmp_u1, %lane, 1;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    cvt.u16.u32 %mq_u16, %mq_pack;",
            "    add.u64 %rd_c, %rd_mq, %tmp_rd0; st.global.u16 [%rd_c], %mq_u16;",
            "    cvt.u16.u32 %vq_u16, %vq_pack;",
            "    add.u64 %rd_c, %rd_vq, %tmp_rd0; st.global.u16 [%rd_c], %vq_u16;",
            "",
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %rd_c, %rd_sm, %tmp_rd0; @%p_l0 st.global.f32 [%rd_c], %sm_new;",
            "    add.u64 %rd_c, %rd_sv, %tmp_rd0; @%p_l0 st.global.f32 [%rd_c], %sv_new;",
        ]
    )
    if int(blocks_per_warp) > 1:
        idx_reg = "%g_blk" if multi_tensor else "%blk_id"
        lines.extend(
            [
                f"    add.u32 {idx_reg}, {idx_reg}, 1;",
                f"    setp.lt.u32 %p_loop, {idx_reg}, %blk_end_w;",
                "    @%p_loop bra.uni BLK_LOOP;",
            ]
        )
    if use_pdl:
        lines.extend(
            [
                "    griddepcontrol.launch_dependents;",
                "    ret;",
                "EARLY_EXIT:",
                "    ret;",
            ]
        )
    else:
        lines.extend(
            [
                "EARLY_EXIT:",
                "    ret;",
            ]
        )
    lines.extend(["}", ""])
    return kname, "\n".join(lines)


def _is_v3_fast_path(kernel_version: str, mode: str, dt_p: str, dt_g: str, sr_first_moment: bool) -> bool:
    return (
        kernel_version == "v3"
        and mode == "zipsr"
        and dt_p == "bfloat16"
        and dt_g == "bfloat16"
        and not sr_first_moment
    )


def _is_v4_fast_path(kernel_version: str, mode: str, dt_p: str, dt_g: str, sr_first_moment: bool) -> bool:
    return (
        kernel_version == "v4"
        and mode == "zipsr"
        and dt_p == "bfloat16"
        and dt_g == "bfloat16"
        and not sr_first_moment
    )


def _is_mt_fast_path(kernel_version: str, mode: str, dt_p: str, dt_g: str, sr_first_moment: bool) -> bool:
    return _is_v4_fast_path(kernel_version, mode, dt_p, dt_g, sr_first_moment) or _is_v3_fast_path(
        kernel_version, mode, dt_p, dt_g, sr_first_moment
    )


@functools.lru_cache(maxsize=64)
def compile_zipsr_v3_mt_cubin(
    target: str,
    stochastic_rounding: bool,
    use_hw_cvt_rs: bool | None = None,
    allow_spill: bool = False,
    blocks_per_warp: int = ZIPSR_V3_BLOCKS_PER_WARP,
    device_seed: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile & spill-check the capturable fused multi-tensor ``v3`` ZipSR kernel."""
    kname, ptx = generate_zipsr_v3_ptx(
        target=target,
        stochastic_rounding=stochastic_rounding,
        use_hw_cvt_rs=use_hw_cvt_rs,
        multi_tensor=True,
        blocks_per_warp=blocks_per_warp,
        device_seed=device_seed,
    )
    cubin, stats = sleek.compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=64)
def compile_zipsr_v4_mt_cubin(
    target: str,
    stochastic_rounding: bool,
    use_hw_cvt_rs: bool | None = None,
    allow_spill: bool = False,
    blocks_per_warp: int = ZIPSR_V3_BLOCKS_PER_WARP,
    use_pdl: bool = True,
    scalar_abi: str = "sleek",
    device_seed: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile, fence-lint, and spill-check the fused multi-tensor ``v4`` (``.f32x2`` + PDL) kernel."""
    kname, ptx = generate_zipsr_v4_ptx(
        target=target,
        stochastic_rounding=stochastic_rounding,
        use_hw_cvt_rs=use_hw_cvt_rs,
        multi_tensor=True,
        blocks_per_warp=blocks_per_warp,
        use_pdl=use_pdl,
        scalar_abi=scalar_abi,
        device_seed=device_seed,
    )
    cubin, stats = sleek.compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill, lint=True)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=128)
def compile_zipsr_cubin(
    target: str,
    dt_p: str,
    dt_g: str,
    mode: str,
    stochastic_rounding: bool,
    sr_first_moment: bool,
    use_hw_cvt_rs: bool | None = None,
    allow_spill: bool = False,
    kernel_version: str = "v4",
    use_pdl: bool = True,
    scalar_abi: str = "sleek",
    device_seed: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile & spill-check a ZipSR-AdamW kernel for any Blackwell target.

    ``kernel_version="v4"`` (default) selects the Blackwell-native ``.f32x2`` + ``redux.sync.max.u32`` +
    PDL + O(1) LUT kernel for BF16/BF16 ``mode="zipsr"`` (``sr_first_moment=False``) and falls back
    cleanly to ``"v1"`` for other dtypes/modes. Pass ``"v3"``, ``"v2"``, or ``"v1"`` for exact ablations.
    """
    if kernel_version not in ("v1", "v2", "v3", "v4"):
        raise ValueError(f"Unsupported kernel_version {kernel_version!r}; expected 'v1', 'v2', 'v3', or 'v4'")
    do_lint = False
    if _is_v4_fast_path(kernel_version, mode, dt_p, dt_g, sr_first_moment):
        kname, ptx = generate_zipsr_v4_ptx(
            target=target,
            stochastic_rounding=stochastic_rounding,
            use_hw_cvt_rs=use_hw_cvt_rs,
            multi_tensor=False,
            use_pdl=use_pdl,
            scalar_abi=scalar_abi,
            device_seed=device_seed,
        )
        do_lint = True
    elif _is_v3_fast_path(kernel_version, mode, dt_p, dt_g, sr_first_moment):
        kname, ptx = generate_zipsr_v3_ptx(
            target=target,
            stochastic_rounding=stochastic_rounding,
            use_hw_cvt_rs=use_hw_cvt_rs,
            multi_tensor=False,
            device_seed=device_seed,
        )
    elif (
        kernel_version == "v2"
        and mode == "zipsr"
        and dt_p == "bfloat16"
        and dt_g == "bfloat16"
        and not sr_first_moment
    ):
        kname, ptx = generate_zipsr_v2_ptx(
            target=target,
            stochastic_rounding=stochastic_rounding,
            use_hw_cvt_rs=use_hw_cvt_rs,
            device_seed=device_seed,
        )
    else:
        kname, ptx = generate_zipsr_ptx(
            target=target,
            dt_p=dt_p,
            dt_g=dt_g,
            mode=mode,
            stochastic_rounding=stochastic_rounding,
            sr_first_moment=sr_first_moment,
            use_hw_cvt_rs=use_hw_cvt_rs,
            device_seed=device_seed,
        )
    cubin, stats = sleek.compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill, lint=do_lint)
    return kname, cubin, stats, ptx


def zipsr_step_numpy_param(
    param: np.ndarray,
    grad: np.ndarray,
    mq: np.ndarray,
    vq: np.ndarray,
    sm: np.ndarray,
    sv: np.ndarray,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    inv_bc1: float,
    inv_bc2: float,
    inv_bc2_next: float,
    clip_scale: float,
    step_u32: int,
    seed: int,
    param_id: int,
    mode: str,
    stochastic_rounding: bool,
    sr_first_moment: bool,
    is_bf16_u16: bool = False,
    kernel_version: str = "v1",
) -> None:
    """Bit-faithful CPU NumPy oracle for one ZipSR / ZE-EDEN / naive-RTN parameter update."""
    n = int(param.size)
    n_blocks = (n + ZIPSR_BLOCK_SIZE - 1) // ZIPSR_BLOCK_SIZE
    v_cb = _ZIP_V_F32 if mode in ("zipsr", "naive_rtn") else _ZE_V_F32
    use_v3_prng = kernel_version == "v3" and mode == "zipsr" and is_bf16_u16 and not sr_first_moment
    use_v4_prng = kernel_version == "v4" and mode == "zipsr" and is_bf16_u16 and not sr_first_moment

    def _v3_prng_step_np(st: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(over="ignore"):
            st_n = (st + np.uint32(0x9E3779B9)).astype(np.uint32)
            out = (st_n ^ (st_n >> np.uint32(16))) * np.uint32(0x85EBCA6B)
            out = (out ^ (out >> np.uint32(13))).astype(np.uint32)
        return st_n, out

    def _v4_lcg_step_np(st: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            return (st * np.uint32(747796405) + np.uint32(2891336453)).astype(np.uint32)

    if is_bf16_u16:
        p_flat = bf16_u16_to_f32(param.reshape(-1)).astype(np.float32)
    else:
        p_flat = np.asarray(param.reshape(-1), dtype=np.float32)
    g_flat = (np.asarray(grad.reshape(-1), dtype=np.float32) * np.float32(clip_scale)).astype(np.float32)

    mq_u8 = mq.reshape(-1)
    vq_u8 = vq.reshape(-1)
    mq_nib = np.empty(n_blocks * ZIPSR_BLOCK_SIZE, dtype=np.uint8)
    mq_nib[0::2] = mq_u8 & np.uint8(0x0F)
    mq_nib[1::2] = (mq_u8 >> np.uint8(4)) & np.uint8(0x0F)
    vq_nib = np.empty(n_blocks * ZIPSR_BLOCK_SIZE, dtype=np.uint8)
    vq_nib[0::2] = vq_u8 & np.uint8(0x0F)
    vq_nib[1::2] = (vq_u8 >> np.uint8(4)) & np.uint8(0x0F)

    sm_b = np.repeat(sm.astype(np.float32), ZIPSR_BLOCK_SIZE)[:n]
    sv_b = np.repeat(sv.astype(np.float32), ZIPSR_BLOCK_SIZE)[:n]
    m_old = _NF4_F32[mq_nib[:n]] * sm_b
    v_old = v_cb[vq_nib[:n]] * sv_b

    b1 = np.float32(beta1)
    b2 = np.float32(beta2)
    m_new = (b1 * m_old + (np.float32(1.0) - b1) * g_flat).astype(np.float32)
    v_new = np.maximum((b2 * v_old + (np.float32(1.0) - b2) * (g_flat * g_flat)).astype(np.float32), np.float32(0.0))

    m_hat = m_new * np.float32(inv_bc1)
    v_hat = v_new * np.float32(inv_bc2)
    denom = np.sqrt(v_hat) + np.float32(eps)
    p_new = (p_flat * np.float32(1.0 - lr * weight_decay) - np.float32(lr) * (m_hat / denom)).astype(np.float32)

    idx_arr = np.arange(n, dtype=np.uint32)
    v3_rng_state: np.ndarray | None = None
    if use_v3_prng or use_v4_prng:
        idx0_full = np.arange(0, n_blocks * ZIPSR_BLOCK_SIZE, 4, dtype=np.uint32)
        v3_rng_state = sq.lowbias32_np(seed, step_u32, param_id, idx0_full, 0)
    if is_bf16_u16:
        if stochastic_rounding:
            if (use_v3_prng or use_v4_prng) and v3_rng_state is not None:
                r0 = v3_rng_state
                if use_v4_prng:
                    v3_rng_state = _v4_lcg_step_np(v3_rng_state)
                    r1 = (v3_rng_state ^ (v3_rng_state >> np.uint32(16))).astype(np.uint32)
                else:
                    v3_rng_state, r1 = _v3_prng_step_np(v3_rng_state)
                r_w_full = np.empty(n_blocks * ZIPSR_BLOCK_SIZE, dtype=np.uint32)
                r_w_full[0::4] = r0 & np.uint32(0xFFFF)
                r_w_full[1::4] = r0 >> np.uint32(16)
                r_w_full[2::4] = r1 & np.uint32(0xFFFF)
                r_w_full[3::4] = r1 >> np.uint32(16)
                param.reshape(-1)[:] = sq.sr_f32_to_bf16_u16_np(p_new, r_w_full[:n])
            else:
                r_w = sq.lowbias32_np(seed, step_u32, param_id, idx_arr, 0)
                param.reshape(-1)[:] = sq.sr_f32_to_bf16_u16_np(p_new, r_w)
        else:
            param.reshape(-1)[:] = f32_to_bf16_u16(p_new)
    elif param.dtype == np.float32:
        param.reshape(-1)[:] = p_new
    else:
        param.reshape(-1)[:] = p_new.astype(param.dtype)

    pad = n_blocks * ZIPSR_BLOCK_SIZE - n
    m_pad = np.pad(m_new, (0, pad), constant_values=0.0).reshape(n_blocks, ZIPSR_BLOCK_SIZE)
    v_pad = np.pad(v_new, (0, pad), constant_values=0.0).reshape(n_blocks, ZIPSR_BLOCK_SIZE)
    valid_mask = np.zeros(n_blocks * ZIPSR_BLOCK_SIZE, dtype=bool)
    valid_mask[:n] = True
    valid_2d = valid_mask.reshape(n_blocks, ZIPSR_BLOCK_SIZE)

    sm_new = np.max(np.abs(m_pad), axis=1).astype(np.float32)
    sv_new = np.max(v_pad, axis=1).astype(np.float32)

    inv_sm = np.where(sm_new > 0.0, np.float32(1.0) / np.where(sm_new > 0.0, sm_new, np.float32(1.0)), np.float32(0.0))
    u_m = np.clip(m_pad * inv_sm[:, None], np.float32(-1.0), np.float32(1.0))
    idx_m = np.clip(np.searchsorted(_NF4_F32, u_m, side="right") - 1, 0, 14)
    qlo_m = _NF4_F32[idx_m]
    qhi_m = _NF4_F32[idx_m + 1]
    if sr_first_moment:
        idx_full = np.arange(n_blocks * ZIPSR_BLOCK_SIZE, dtype=np.uint32).reshape(n_blocks, ZIPSR_BLOCK_SIZE)
        r_m = sq.lowbias32_np(seed, step_u32, param_id, idx_full, 0xBF58476D)
        u_rm = (r_m >> np.uint32(8)).astype(np.float32) * np.float32(2.0**-24)
        p_hi_m = np.clip((u_m - qlo_m) / np.maximum(qhi_m - qlo_m, np.float32(1e-30)), np.float32(0.0), np.float32(1.0))
        up_m = u_rm < p_hi_m
    else:
        up_m = u_m >= np.float32(0.5) * (qlo_m + qhi_m)
    mq_q = np.where(up_m, idx_m + 1, idx_m)
    mq_q = np.where((sm_new[:, None] > 0.0) & valid_2d, mq_q, 7).astype(np.uint8)

    inv_sv = np.where(sv_new > 0.0, np.float32(1.0) / np.where(sv_new > 0.0, sv_new, np.float32(1.0)), np.float32(0.0))
    u_v = np.clip(v_pad * inv_sv[:, None], v_cb[0], v_cb[15])
    idx_v = np.clip(np.searchsorted(v_cb, u_v, side="right") - 1, 0, 14)
    qlo_v = v_cb[idx_v]
    qhi_v = v_cb[idx_v + 1]
    if mode == "zipsr":
        if use_v4_prng and v3_rng_state is not None:
            r_v_full = np.empty(n_blocks * ZIPSR_BLOCK_SIZE, dtype=np.uint32)
            for k in range(4):
                v3_rng_state = _v4_lcg_step_np(v3_rng_state)
                r_v_full[k::4] = (v3_rng_state ^ (v3_rng_state >> np.uint32(16))).astype(np.uint32)
            u12 = ((r_v_full >> np.uint32(9)) | np.uint32(0x3F800000)).view(np.float32)
            u_rv = (u12 - np.float32(1.0)).reshape(n_blocks, ZIPSR_BLOCK_SIZE)
        elif use_v3_prng and v3_rng_state is not None:
            r_v_full = np.empty(n_blocks * ZIPSR_BLOCK_SIZE, dtype=np.uint32)
            for k in range(4):
                v3_rng_state, rk = _v3_prng_step_np(v3_rng_state)
                r_v_full[k::4] = rk
            u12 = ((r_v_full & np.uint32(0x007FFFFF)) | np.uint32(0x3F800000)).view(np.float32)
            u_rv = (u12 - np.float32(1.0)).reshape(n_blocks, ZIPSR_BLOCK_SIZE)
        else:
            idx_full = np.arange(n_blocks * ZIPSR_BLOCK_SIZE, dtype=np.uint32).reshape(n_blocks, ZIPSR_BLOCK_SIZE)
            r_v = sq.lowbias32_np(seed, step_u32, param_id, idx_full, 0x9E3779B9)
            u_rv = (r_v >> np.uint32(8)).astype(np.float32) * np.float32(2.0**-24)
        v_lo = sv_new[:, None] * qlo_v
        v_hi = sv_new[:, None] * qhi_v
        a_lo = np.sqrt(v_lo * np.float32(inv_bc2_next)) + np.float32(eps)
        a_hi = np.sqrt(v_hi * np.float32(inv_bc2_next)) + np.float32(eps)
        a_v = np.sqrt(v_pad * np.float32(inv_bc2_next)) + np.float32(eps)
        num_lo = a_lo * (a_hi - a_v)
        den_lo = a_v * (a_hi - a_lo)
        p_lo_v = np.where(
            den_lo > np.float32(1e-30),
            num_lo / np.maximum(den_lo, np.float32(1e-30)),
            np.float32(1.0),
        )
        p_lo_v = np.clip(p_lo_v, np.float32(0.0), np.float32(1.0))
        up_v = (u_rv > p_lo_v) if use_v4_prng else (u_rv >= p_lo_v)
    elif mode == "ze_eden":
        v_lo = sv_new[:, None] * qlo_v
        v_hi = sv_new[:, None] * qhi_v
        a_lo = np.sqrt(v_lo * np.float32(inv_bc2_next)) + np.float32(eps)
        a_hi = np.sqrt(v_hi * np.float32(inv_bc2_next)) + np.float32(eps)
        a_v = np.sqrt(v_pad * np.float32(inv_bc2_next)) + np.float32(eps)
        up_v = (a_v * (a_lo + a_hi)) >= (np.float32(2.0) * a_lo * a_hi)
        v_hat_q = np.where(up_v, v_hi, v_lo)
        sum_true = np.sum(np.where(valid_2d, np.sqrt(v_pad), np.float32(0.0)), axis=1)
        sum_hat = np.sum(np.where(valid_2d, np.sqrt(v_hat_q), np.float32(0.0)), axis=1)
        ratio = np.where(
            sum_hat > np.float32(1e-30),
            sum_true / np.maximum(sum_hat, np.float32(1e-30)),
            np.float32(1.0),
        )
        ratio = np.clip(ratio, np.float32(0.5), np.float32(2.0))
        sv_new = (sv_new * (ratio * ratio)).astype(np.float32)
    else:
        up_v = u_v >= np.float32(0.5) * (qlo_v + qhi_v)

    vq_q = np.where(up_v, idx_v + 1, idx_v)
    vq_q = np.where((sv_new[:, None] > 0.0) & valid_2d, vq_q, 0).astype(np.uint8)

    mq_flat = mq_q.reshape(-1)
    vq_flat = vq_q.reshape(-1)
    mq.reshape(-1)[:] = mq_flat[0::2] | (mq_flat[1::2] << np.uint8(4))
    vq.reshape(-1)[:] = vq_flat[0::2] | (vq_flat[1::2] << np.uint8(4))
    sm[:] = sm_new
    sv[:] = sv_new


class ZipSRAdamW(ag.StaticArenaOptimizer):
    """Static-arena, 100% ``CUDAGraph``-capturable 4-bit ZipSR-AdamW optimizer built on ``StaticArenaOptimizer``.

    Compresses AdamW optimizer state from ``12.0 B/param`` down to ``~1.0625 B/param`` (``11.3x`` smaller)
    using blockwise (``B=128``) 4-bit NF4 first moments, 4-bit Zero-Inclusive Preconditioner-Space Stochastic
    Rounding (``mode="zipsr"``) or Zero-Excluding EDEN calibration (``mode="ze_eden"``) second moments, and
    masterless BF16 stochastic rounding (auto-selecting native hardware ``cvt.rs.bf16x2.f32`` on
    ``sm_100a``/``sm_103a``).
    """

    def __init__(
        self,
        params: dict[str, Any],
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        param_lr_scales: Mapping[str, float] | None = None,
        param_wd_scales: Mapping[str, float] | None = None,
        max_grad_norm: float | None = None,
        mode: str = "zipsr",
        weight_mode: str = "bf16_sr_noeco",
        allow_tail_kahan: bool = False,
        block_size: int = ZIPSR_BLOCK_SIZE,
        stochastic_rounding: bool = True,
        sr_first_moment: bool = False,
        sr_param_names: set[str] | tuple[str, ...] | list[str] | None = None,
        use_cautious: bool = False,
        cautious_mode: str = "per_tensor",
        cautious_2d_only: bool = True,
        cautious_exempt_tokens: tuple[str, ...] | list[str] = (),
        fp32_param_tokens: tuple[str, ...] | list[str] = (),
        fp32_param_names: set[str] | tuple[str, ...] | list[str] | None = None,
        promote_native_fp32: bool = False,
        seed: int = 0,
        use_hw_cvt_rs: bool | None = None,
        target: str | None = None,
        allow_spill: bool = False,
        locality_domain: int | None = None,
        kernel_version: str = "v4",
        use_pdl: bool = True,
    ) -> None:
        if int(block_size) != ZIPSR_BLOCK_SIZE:
            raise ValueError(f"ZipSRAdamW currently supports block_size={ZIPSR_BLOCK_SIZE}, got {block_size}")
        if mode not in ("zipsr", "ze_eden", "naive_rtn"):
            raise ValueError(f"ZipSRAdamW mode must be 'zipsr', 'ze_eden', or 'naive_rtn', got {mode!r}")
        if weight_mode not in ("bf16_sr_noeco", "bf16_int8_kahan", "bf16_sr_tail_kahan"):
            raise ValueError(
                "ZipSRAdamW weight_mode must be 'bf16_sr_noeco', 'bf16_int8_kahan', "
                f"or 'bf16_sr_tail_kahan', got {weight_mode!r}"
            )
        if cautious_mode not in ("per_tensor", "blockwise_clamped"):
            raise ValueError(
                f"ZipSRAdamW cautious_mode must be 'per_tensor' or 'blockwise_clamped', got {cautious_mode!r}"
            )
        if kernel_version not in ("v1", "v2", "v3", "v4"):
            raise ValueError(f"ZipSRAdamW kernel_version must be 'v1', 'v2', 'v3', or 'v4', got {kernel_version!r}")
        eff_allow_tail_kahan = bool(allow_tail_kahan) or (str(weight_mode) == "bf16_sr_tail_kahan")
        if eff_allow_tail_kahan and (mode != "zipsr" or kernel_version != "v4"):
            raise ValueError(
                "ZipSRAdamW dynamic tail Kahan (allow_tail_kahan=True / weight_mode='bf16_sr_tail_kahan') "
                f"requires mode='zipsr' and kernel_version='v4', got mode={mode!r}, kernel_version={kernel_version!r}"
            )

        self._init_base(
            params,
            name="ZipSRAdamW",
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            param_lr_scales=param_lr_scales,
            param_wd_scales=param_wd_scales,
            max_grad_norm=max_grad_norm,
            seed=seed,
            use_hw_cvt_rs=use_hw_cvt_rs,
            allow_spill=allow_spill,
            locality_domain=locality_domain,
        )
        self.mode = str(mode)
        self.weight_mode = str(weight_mode)
        self.allow_tail_kahan = bool(eff_allow_tail_kahan)
        self.use_kahan = self.weight_mode == "bf16_int8_kahan"
        self._has_kahan_arena = bool(self.use_kahan or self.allow_tail_kahan)
        self._initial_use_kahan = bool(self.use_kahan)
        self.block_size = int(block_size)
        self._initial_stochastic_rounding = bool(stochastic_rounding) and (not self.use_kahan)
        self.stochastic_rounding = self._initial_stochastic_rounding
        self.sr_first_moment = bool(sr_first_moment)
        self.sr_param_names = frozenset(sr_param_names or ())
        self.use_cautious = bool(use_cautious)
        self.cautious_mode = str(cautious_mode)
        self.cautious_2d_only = bool(cautious_2d_only)
        self.cautious_exempt_tokens = tuple(str(t) for t in cautious_exempt_tokens)
        self.fp32_param_tokens = tuple(str(t) for t in fp32_param_tokens)
        self.fp32_param_names = frozenset(fp32_param_names or ())
        self.promote_native_fp32 = bool(promote_native_fp32)
        self.kernel_version = str(kernel_version)
        self.use_pdl = bool(use_pdl)
        self._mt_desc_buf: Any = None
        self._mt_ends_buf: Any = None
        self._fp32_desc_buf: Any = None
        self._fp32_ends_buf: Any = None
        self._caut_cnt_buf: Any = None
        self._caut_desc_buf: Any = None
        self._caut_ends_buf: Any = None
        self._s_seed: Any = None
        self._tail_kahan_update_idx: int | None = None
        self._tail_kahan_nk_sr: Any = None
        self._tail_kahan_nk_kh: Any = None

        self.target = _resolve_explicit_target(
            target,
            use_hw_cvt_rs=use_hw_cvt_rs,
            is_numpy=self.is_numpy,
        )

        p_specs: dict[str, tuple[tuple[int, ...], str]] = {
            k: (
                tuple(int(d) for d in v.shape),
                ("bfloat16" if (self.is_numpy and v.dtype == np.uint16) else str(v.dtype.name)),
            )
            for k, v in self.params.items()
        }
        self._fp32_params: frozenset[str] = _resolve_fp32_param_set(
            p_specs,
            fp32_param_tokens=self.fp32_param_tokens,
            fp32_param_names=self.fp32_param_names,
            promote_native_fp32=self.promote_native_fp32,
        )
        self._fp32_names: tuple[str, ...] = tuple(nm for nm in self.param_names if nm in self._fp32_params)
        self._fp32_bf16_names: tuple[str, ...] = tuple(
            nm for nm in self._fp32_names if p_specs[nm][1] != "float32"
        )
        self._zipsr_names: tuple[str, ...] = tuple(nm for nm in self.param_names if nm not in self._fp32_params)

        self._n_blocks: dict[str, int] = {}
        for nm, p in self.params.items():
            numel = int(p.size) if self.is_numpy else int(p.numel())
            self._n_blocks[nm] = max(1, (numel + self.block_size - 1) // self.block_size)

        self.q_arena: Any = None
        self.scale_arena: Any = None
        self.kahan_q_arena: Any = None
        self.fp32_mv_arena: Any = None
        self.fp32_master_arena: Any = None

        if self.is_numpy:
            self._np_mq = {
                nm: np.full(self._n_blocks[nm] * (self.block_size // 2), 0x77, dtype=np.uint8)
                for nm in self._zipsr_names
            }
            self._np_vq = {
                nm: np.zeros(self._n_blocks[nm] * (self.block_size // 2), dtype=np.uint8)
                for nm in self._zipsr_names
            }
            self._np_sm = {nm: np.zeros(self._n_blocks[nm], dtype=np.float32) for nm in self._zipsr_names}
            self._np_sv = {nm: np.zeros(self._n_blocks[nm], dtype=np.float32) for nm in self._zipsr_names}
            self._np_cq = (
                {nm: np.zeros(self._n_blocks[nm] * self.block_size, dtype=np.uint8) for nm in self._zipsr_names}
                if self._has_kahan_arena
                else {}
            )
            self._np_fp32_m = {nm: np.zeros(self.params[nm].shape, dtype=np.float32) for nm in self._fp32_names}
            self._np_fp32_v = {nm: np.zeros(self.params[nm].shape, dtype=np.float32) for nm in self._fp32_names}
            self._np_fp32_master: dict[str, np.ndarray] = {}
            for nm in self._fp32_names:
                p_arr = self.params[nm]
                if p_arr.dtype == np.uint16:
                    self._np_fp32_master[nm] = bf16_u16_to_f32(p_arr).astype(np.float32)
                elif p_arr.dtype == np.float32:
                    self._np_fp32_master[nm] = p_arr
                else:
                    self._np_fp32_master[nm] = np.asarray(p_arr, dtype=np.float32).copy()
            self.state_bytes = self.estimate_state_bytes(
                p_specs,
                max_grad_norm=self.max_grad_norm,
                weight_mode=self.weight_mode,
                allow_tail_kahan=self.allow_tail_kahan,
                fp32_param_tokens=self.fp32_param_tokens,
                fp32_param_names=self.fp32_param_names,
                promote_native_fp32=self.promote_native_fp32,
            )
            return

        # Packed 4-bit uint8 Arena (m_q, v_q) + Per-block FP32 scales (+ optional int8 Kahan residual)
        if self._zipsr_names:
            q_items = [(nm, (self._n_blocks[nm] * (self.block_size // 2),)) for nm in self._zipsr_names]
            self.q_layout = Layout([("q", q_items)], align=16)
            self.q_arena = Arena(
                self.q_layout,
                {"m_q": sleek.uint8, "v_q": sleek.uint8},
                device="cuda",
                locality_domain=self.locality_domain,
            )
            self.q_arena.storage("m_q").fill_(0x77)
            self.q_arena.storage("v_q").fill_(0)

            sc_blk_items = [(nm, (self._n_blocks[nm],)) for nm in self._zipsr_names]
            self.scale_layout = Layout([("scales", sc_blk_items)], align=16)
            self.scale_arena = Arena(
                self.scale_layout,
                {"s_m": sleek.float32, "s_v": sleek.float32},
                device="cuda",
                locality_domain=self.locality_domain,
            )
            self.scale_arena.storage("s_m").fill_(0.0)
            self.scale_arena.storage("s_v").fill_(0.0)
            if self._has_kahan_arena:
                kq_items = [(nm, (self._n_blocks[nm] * self.block_size,)) for nm in self._zipsr_names]
                self.kahan_q_layout = Layout([("kahan_q", kq_items)], align=16)
                self.kahan_q_arena = Arena(
                    self.kahan_q_layout,
                    {"c_q": sleek.uint8},
                    device="cuda",
                    locality_domain=self.locality_domain,
                )
                self.kahan_q_arena.storage("c_q").fill_(0)
                if self.allow_tail_kahan and (not self.use_kahan):
                    any_zipsr_caut = any(self._use_cautious_for(nm) for nm in self._zipsr_names)
                    compile_zipsr_v4_ext_mt_cubin(
                        self.target,
                        self._initial_stochastic_rounding,
                        self.use_hw_cvt_rs,
                        self.allow_spill,
                        blocks_per_warp=ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                        use_pdl=self.use_pdl,
                        use_kahan=False,
                        use_cautious=any_zipsr_caut,
                        cautious_mode=self.cautious_mode,
                        scalar_abi="sleek",
                    )
                    compile_zipsr_v4_ext_mt_cubin(
                        self.target,
                        False,
                        self.use_hw_cvt_rs,
                        self.allow_spill,
                        blocks_per_warp=ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                        use_pdl=self.use_pdl,
                        use_kahan=True,
                        use_cautious=any_zipsr_caut,
                        cautious_mode=self.cautious_mode,
                        scalar_abi="sleek",
                    )

        # Selective FP32-master AdamW Arena for protected params (routers, norms, embeds, SSM scalars)
        if self._fp32_names:
            mv_items = [(nm, tuple(int(d) for d in self.params[nm].shape)) for nm in self._fp32_names]
            self.fp32_mv_layout = Layout([("fp32_mv", mv_items)], align=16)
            self.fp32_mv_arena = Arena(
                self.fp32_mv_layout,
                {"m": sleek.float32, "v": sleek.float32},
                device="cuda",
                locality_domain=self.locality_domain,
            )
            self.fp32_mv_arena.storage("m").fill_(0.0)
            self.fp32_mv_arena.storage("v").fill_(0.0)

        if self._fp32_bf16_names:
            ms_items = [(nm, tuple(int(d) for d in self.params[nm].shape)) for nm in self._fp32_bf16_names]
            self.fp32_master_layout = Layout([("fp32_master", ms_items)], align=16)
            self.fp32_master_arena = Arena(
                self.fp32_master_layout,
                {"master": sleek.float32},
                device="cuda",
                locality_domain=self.locality_domain,
            )
            self._sync_fp32_masters_from_params_gpu()

        self._init_gpu_scalars(alloc_step_u32=True)
        self._s_seed = sleek.zeros(
            (1,),
            dtype=sleek.uint32,
            device="cuda",
            locality_domain=self.locality_domain,
        )
        self._s_seed.fill_(self.seed)

        self.state_bytes = self.estimate_state_bytes(
            p_specs,
            max_grad_norm=self.max_grad_norm,
            weight_mode=self.weight_mode,
            allow_tail_kahan=self.allow_tail_kahan,
            fp32_param_tokens=self.fp32_param_tokens,
            fp32_param_names=self.fp32_param_names,
            promote_native_fp32=self.promote_native_fp32,
        )

    @property
    def uses_hw_bf16_sr(self) -> bool:
        """True iff the active ZipSR kernel uses native hardware ``cvt.rs.bf16x2.f32``."""
        return bool(
            self.stochastic_rounding
            and (not self.use_kahan)
            and (self.use_hw_cvt_rs is not False)
            and sq.supports_hw_bf16_sr(self.target)
        )

    @property
    def kahan_active(self) -> bool:
        """True iff per-element int8 ULP Kahan compensation (``_kh1``) is currently active."""
        return bool(self.use_kahan)

    def activate_tail_kahan(self, *, stream: Any = None) -> bool:
        """Switch dynamically from BF16-SR (``_kh0``) to int8 ULP Kahan (``_kh1``) with zero momentum loss.

        Idempotent: on first activation, zeroes ``kahan_q_arena`` (or CPU ``_np_cq``), swaps the active
        bound kernel ``_kh0 -> _kh1``, disables stochastic rounding, leaves ``(m_q, v_q, s_m, s_v)``
        100% untouched, and returns ``True``. Subsequent calls are no-ops returning ``False``.
        """
        if not self._has_kahan_arena:
            raise RuntimeError(
                "ZipSRAdamW.activate_tail_kahan() requires allow_tail_kahan=True "
                "or weight_mode='bf16_sr_tail_kahan'"
            )
        if self.use_kahan:
            return False
        if self.is_numpy:
            for nm in self._zipsr_names:
                self._np_cq[nm].fill(0)
        elif self.kahan_q_arena is not None:
            if stream is not None:
                with sleek.cuda.stream(stream):
                    self.kahan_q_arena.storage("c_q").fill_(0)
            else:
                self.kahan_q_arena.storage("c_q").fill_(0)
        self.use_kahan = True
        self.stochastic_rounding = False
        if (
            (not self.is_numpy)
            and self._tail_kahan_update_idx is not None
            and self._tail_kahan_nk_kh is not None
            and self._tail_kahan_update_idx < len(self._bound_updates)
        ):
            _old_nk, grid, block, args, pdl_flag = self._bound_updates[self._tail_kahan_update_idx]
            self._bound_updates[self._tail_kahan_update_idx] = (
                self._tail_kahan_nk_kh,
                grid,
                block,
                args,
                pdl_flag,
            )
        return True

    def tail_kahan_local_dispatch(
        self,
        kahan_flag: Any,
        *,
        kh1_kernel: Any | None = None,
    ) -> list[tuple[list[Any], Any]]:
        """Build a ``sleek.graph.ParameterizedGraph`` ``local_dispatch`` table for ``_kh0 -> _kh1``.

        Pass the returned list as ``local_dispatch=...`` to ``GraphTrace.launch(nk_kh0, ..., local_dispatch=...)``
        so toggling an integer input ``kahan_flag`` from ``0`` to ``1`` switches the kernel node from
        ``_kh0`` (BF16-SR) to ``_kh1`` (int8 ULP Kahan) in ~1 us with zero CUDA Graph recapture.
        """
        from sleek.graph import SymGuard, SymInt
        from sleek.graph.sym import GUARD_NE

        if not self.allow_tail_kahan:
            return []
        if not isinstance(kahan_flag, SymInt):
            raise TypeError(
                f"tail_kahan_local_dispatch expects a sleek.graph.SymInt scalar flag, "
                f"got {type(kahan_flag).__name__}"
            )
        alt_k = kh1_kernel if kh1_kernel is not None else self._tail_kahan_nk_kh
        if alt_k is None:
            raise RuntimeError(
                "ZipSRAdamW.tail_kahan_local_dispatch() requires prepare(grads) first "
                "(or an explicit kh1_kernel)"
            )
        guard = SymGuard(
            kind=GUARD_NE,
            lhs=kahan_flag,
            rhs=SymInt.const(0),
            reason="zipsr_tail_kahan",
            scope="local:zipsr_tail_kahan",
        )
        return [([guard], alt_k)]

    def trace_step_into_graph(
        self,
        ctx: Any,
        grads: dict[str, Any],
        *,
        kahan_flag: Any | None = None,
        include_clip: bool = True,
        include_tick: bool = True,
    ) -> None:
        """Record the fused ``ZipSRAdamW`` step into a ``sleek.graph.GraphTrace`` with optional tail-Kahan ``local_dispatch``."""
        if self.is_numpy:
            raise RuntimeError("ZipSRAdamW.trace_step_into_graph() requires CUDA tensors")
        self.prepare(grads)

        eff_pdl = bool(self.use_pdl)
        if include_clip and self.max_grad_norm is not None:
            if not getattr(self, "_clip_uses_fused", False):
                raise RuntimeError(
                    "ZipSRAdamW.trace_step_into_graph(include_clip=True) requires fused contiguous "
                    "BF16/FP32 gradients"
                )
            p_specs = {
                nm: (tuple(int(d) for d in self.params[nm].shape), str(self.params[nm].dtype.name))
                for nm in self.param_names
            }
            g_specs = {
                nm: (tuple(int(d) for d in grads[nm].shape), str(grads[nm].dtype.name))
                for nm in self.param_names
            }
            shared_cache: dict[tuple[Any, ...], Any] = {}
            ag.StaticArenaOptimizer.precompile_shared_kernels(
                shared_cache,
                p_specs,
                g_specs,
                target=self.target,
                max_grad_norm=self.max_grad_norm,
                use_u32_tick=True,
                allow_spill=self.allow_spill,
            )
            s1_kname, s1_cubin, _, _ = shared_cache[("mt_grad_sumsq_s1", self.target)]
            s2_kname, s2_cubin, _, _ = shared_cache[("mt_grad_sumsq_s2", self.target)]
            nk_s1 = get_native_kernel("zipsr_exp", ("mt_grad_sumsq_s1", self.target), s1_kname, s1_cubin)
            nk_s2 = get_native_kernel("zipsr_exp", ("mt_grad_sumsq_s2", self.target), s2_kname, s2_cubin)
            n_active = int(self._clip_desc_buf.shape[0])
            num_blocks = int(self._clip_part_sq_buf.numel())
            total_chunks = sum(
                (int(grads[nm].numel()) + 1023) // 1024
                for nm in self.param_names
                if int(grads[nm].numel()) > 0
            )
            ctx.launch(
                nk_s1,
                grid=(num_blocks, 1, 1),
                block=(256, 1, 1),
                args=[
                    self._clip_desc_buf,
                    self._clip_ends_buf,
                    self._clip_part_sq_buf,
                    ("u32", n_active),
                    ("u32", total_chunks),
                ],
                pdl=eff_pdl,
            )
            ctx.launch(
                nk_s2,
                grid=(1, 1, 1),
                block=(256, 1, 1),
                args=[self._clip_part_sq_buf, self._s_total_sq, ("u32", num_blocks)],
                pdl=eff_pdl,
            )

        if self._caut_cnt_buf is not None:
            zkname, zcubin, _, _ = compile_zero_u32_cubin(self.target, eff_pdl, self.allow_spill)
            nk_zero = get_native_kernel("zipsr_exp", ("zero_u32", self.target, eff_pdl), zkname, zcubin)
            n_caut = int(self._caut_cnt_buf.numel())
            z_grid_x = max(1, (n_caut + 127) // 128)
            ctx.launch(
                nk_zero,
                grid=(z_grid_x, 1, 1),
                block=(128, 1, 1),
                args=[self._caut_cnt_buf, ("u32", n_caut)],
                pdl=eff_pdl,
            )

        if include_tick:
            with_clip = self.max_grad_norm is not None
            tk_name, tk_cubin, _, _ = ag.StaticArenaOptimizer.compile_tick_u32_cubin(
                self.target, with_clip, self.allow_spill
            )
            nk_tick = get_native_kernel("zipsr_exp", ("tick_u32", self.target, with_clip), tk_name, tk_cubin)
            if with_clip:
                assert self.max_grad_norm is not None
                tick_args: list[Any] = [
                    self._step_buf,
                    self._s_b1p,
                    self._s_b2p,
                    self._s_inv_bc1,
                    self._s_inv_bc2,
                    self._s_inv_bc2_next,
                    self._s_total_sq,
                    self._s_grad_norm,
                    self._s_clip_scale,
                    ("f32", float(self.max_grad_norm)),
                    ("f32", self.beta1),
                    ("f32", self.beta2),
                ]
            else:
                tick_args = [
                    self._step_buf,
                    self._s_b1p,
                    self._s_b2p,
                    self._s_inv_bc1,
                    self._s_inv_bc2,
                    self._s_inv_bc2_next,
                    ("f32", self.beta1),
                    ("f32", self.beta2),
                ]
            ctx.launch(nk_tick, grid=(1, 1, 1), block=(1, 1, 1), args=tick_args, pdl=eff_pdl)

        for idx, (nk, grid, block, args, pdl_flag) in enumerate(self._bound_updates):
            if (
                idx == self._tail_kahan_update_idx
                and self.allow_tail_kahan
                and (kahan_flag is not None)
                and self._tail_kahan_nk_sr is not None
                and self._tail_kahan_nk_kh is not None
            ):
                ctx.launch(
                    self._tail_kahan_nk_sr,
                    grid=grid,
                    block=block,
                    args=args,
                    pdl=pdl_flag,
                    local_dispatch=self.tail_kahan_local_dispatch(kahan_flag),
                )
            else:
                ctx.launch(nk, grid=grid, block=block, args=args, pdl=pdl_flag)

    def build_parameterized_apply_graph(
        self,
        grads: dict[str, Any],
        *,
        upgrade_pdl: bool | None = None,
        include_clip: bool = True,
        include_tick: bool = True,
        name: str = "zipsr_apply_graph",
    ) -> Any:
        """Build a ``sleek.graph.ParameterizedGraph`` for the optimizer apply step with ~1 us ``_kh0 -> _kh1`` switching.

        Invoke the returned graph as ``pg(opt._step_buf, int(opt.kahan_active))``.
        """
        from sleek.graph import ParameterizedGraph

        self.prepare(grads)

        def _apply_step(ctx: Any, anchor: Any, kahan_flag: Any) -> Any:
            del anchor
            self.trace_step_into_graph(
                ctx,
                grads,
                kahan_flag=kahan_flag,
                include_clip=include_clip,
                include_tick=include_tick,
            )
            return ctx.alloc((1,), sleek.uint32, name="step_done")

        pg = ParameterizedGraph(
            _apply_step,
            upgrade_pdl=(self.use_pdl if upgrade_pdl is None else bool(upgrade_pdl)),
            name=name,
        )
        # Pre-compile variant 0 with lr=0.0 (live weights bit-unchanged, 0 param copies) and restore
        # optimizer state so the caller's first pg(...) executes exactly 1 step with zero warmup side effects.
        prev_lr = float(self.lr)
        saved_state = self.state_dict()
        try:
            self.set_lr(0.0)
            pg(self._step_buf, int(self.kahan_active))
            sleek.cuda.synchronize()
        finally:
            self.load_state_dict(saved_state)
            self.set_lr(prev_lr)
        return pg

    def set_seed(self, seed: int) -> None:
        """Update PRNG seed in-place on device with zero CUDA Graph recapture."""
        self.seed = int(seed) & 0xFFFFFFFF
        if not self.is_numpy and self._s_seed is not None:
            self._s_seed.fill_(self.seed)

    def _sync_fp32_masters_from_params_gpu(self) -> None:
        if not self._fp32_bf16_names or self.fp32_master_arena is None:
            return
        kname, cubin, _, _ = compile_cast_bf16_to_f32_cubin(self.target, self.allow_spill)
        nk_cast = get_native_kernel("zipsr_exp", ("cast_bf16_to_f32", self.target), kname, cubin)
        for nm in self._fp32_bf16_names:
            p = self.params[nm]
            dst = self.fp32_master_arena.view("master", nm)
            numel = int(p.numel())
            grid_x = (numel + 255) // 256
            nk_cast.launch((grid_x, 1, 1), (256, 1, 1), [p, dst, ("u32", numel)])

    def _has_non_unit_scales(self) -> bool:
        return any(v != 1.0 for v in self.param_lr_scales.values()) or any(
            v != 1.0 for v in self.param_wd_scales.values()
        )

    def _needs_v4_ext(self) -> bool:
        return bool(
            self._has_kahan_arena or self.use_cautious or self._fp32_names or self._has_non_unit_scales()
        )

    def _use_cautious_for(self, name: str) -> bool:
        if not self.use_cautious:
            return False
        if self.cautious_2d_only and len(self.params[name].shape) < 2:
            return False
        return not _is_cautious_exempt(name, self.cautious_exempt_tokens)

    @staticmethod
    def estimate_state_bytes(
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        *,
        max_grad_norm: float | None = None,
        block_size: int = ZIPSR_BLOCK_SIZE,
        weight_mode: str = "bf16_sr_noeco",
        allow_tail_kahan: bool = False,
        fp32_param_tokens: tuple[str, ...] | list[str] = (),
        fp32_param_names: set[str] | tuple[str, ...] | list[str] | None = None,
        promote_native_fp32: bool = False,
    ) -> int:
        """Exact GPU optimizer state bytes across ZipSR 4-bit, optional int8 Kahan, and selective FP32."""
        use_kahan = str(weight_mode) in ("bf16_int8_kahan", "bf16_sr_tail_kahan") or bool(allow_tail_kahan)
        fp32_set = _resolve_fp32_param_set(
            param_specs,
            fp32_param_tokens=tuple(str(t) for t in fp32_param_tokens),
            fp32_param_names=fp32_param_names,
            promote_native_fp32=promote_native_fp32,
        )
        q_items = []
        s_items = []
        kq_items = []
        fp32_mv_items = []
        fp32_ms_items = []
        for nm, (sh, dt) in param_specs.items():
            if nm in fp32_set:
                fp32_mv_items.append((nm, tuple(int(d) for d in sh)))
                if str(dt) != "float32":
                    fp32_ms_items.append((nm, tuple(int(d) for d in sh)))
                continue
            numel = int(math.prod(sh)) if sh else 1
            nb = max(1, (numel + int(block_size) - 1) // int(block_size))
            q_items.append((nm, (nb * (int(block_size) // 2),)))
            s_items.append((nm, (nb,)))
            if use_kahan:
                kq_items.append((nm, (nb * int(block_size),)))
        total = 0
        if q_items:
            q_layout = Layout([("q", q_items)], align=16)
            s_layout = Layout([("scales", s_items)], align=16)
            total += int(q_layout.total) * 2 + int(s_layout.total) * 4 * 2
            if use_kahan:
                kq_layout = Layout([("kahan_q", kq_items)], align=16)
                total += int(kq_layout.total)
        if fp32_mv_items:
            mv_layout = Layout([("fp32_mv", fp32_mv_items)], align=16)
            total += int(mv_layout.total) * 4 * 2
        if fp32_ms_items:
            ms_layout = Layout([("fp32_master", fp32_ms_items)], align=16)
            total += int(ms_layout.total) * 4
        sc_bytes = ag.StaticArenaOptimizer.estimate_scalar_and_clip_bytes(
            param_specs, max_grad_norm=max_grad_norm, has_step_u32=True
        )
        return total + sc_bytes + 4

    def explain(self) -> str:
        """Pure-CPU summary showing exact byte budget and compression vs FP32-master AdamW."""
        total_elems = self.total_params
        fp32_master_state = total_elems * 12
        ratio = fp32_master_state / max(1, self.state_bytes)
        clip_s = f", max_grad_norm={self.max_grad_norm:g}" if self.max_grad_norm is not None else ""
        ext_parts: list[str] = []
        if self.allow_tail_kahan:
            ext_parts.append(f"tail_kahan(active={self.use_kahan})")
        elif self.use_kahan:
            ext_parts.append("weight_mode='bf16_int8_kahan'")
        if self.use_cautious:
            n_caut = sum(1 for nm in self.param_names if self._use_cautious_for(nm))
            ext_parts.append(f"cautious={n_caut}/{len(self.param_names)}({self.cautious_mode})")
        if self._fp32_names:
            fp32_elems = sum(
                int(self.params[nm].size) if self.is_numpy else int(self.params[nm].numel())
                for nm in self._fp32_names
            )
            ext_parts.append(f"fp32_params={len(self._fp32_names)} ({100.0 * fp32_elems / max(1, total_elems):.2f}%)")
        ext_s = (", " + ", ".join(ext_parts)) if ext_parts else ""
        grp_s = self._param_groups_explain_suffix()
        return (
            f"ZipSRAdamW(mode={self.mode!r}, params={len(self.param_names)}, elems={total_elems:,}, "
            f"lr={self.lr:g}, betas=({self.beta1:g}, {self.beta2:g}), wd={self.weight_decay:g}, "
            f"eps={self.eps:g}{clip_s}, stochastic_rounding={self.stochastic_rounding}, "
            f"sr_first_moment={self.sr_first_moment}{ext_s}{grp_s}, block_size={self.block_size}, target={self.target!r})\n"
            f"  optimizer_state : {self.state_bytes:,} B ({self.state_bytes / (1 << 20):.3f} MiB, "
            f"{self.bytes_per_param:.3f} B/param vs 12.000 B/param FP32-master AdamW -> {ratio:.2f}x smaller)"
        )

    def reset_state(self) -> None:
        """Reset all optimizer moments, scales, Kahan residuals, FP32 masters, and step counters in-place."""
        self.step_count = 0
        self._last_np_grad_norm = 0.0
        self.use_kahan = self._initial_use_kahan
        self.stochastic_rounding = self._initial_stochastic_rounding
        if self.is_numpy:
            for nm in self._zipsr_names:
                self._np_mq[nm].fill(0x77)
                self._np_vq[nm].fill(0)
                self._np_sm[nm].fill(0.0)
                self._np_sv[nm].fill(0.0)
                if self._has_kahan_arena:
                    self._np_cq[nm].fill(0)
            for nm in self._fp32_names:
                self._np_fp32_m[nm].fill(0.0)
                self._np_fp32_v[nm].fill(0.0)
                p_arr = self.params[nm]
                if p_arr.dtype == np.uint16:
                    self._np_fp32_master[nm][...] = bf16_u16_to_f32(p_arr).astype(np.float32)
                elif p_arr.dtype == np.float32:
                    self._np_fp32_master[nm] = p_arr
                else:
                    self._np_fp32_master[nm][...] = np.asarray(p_arr, dtype=np.float32)
            return

        if (
            self._tail_kahan_update_idx is not None
            and self._tail_kahan_nk_sr is not None
            and (not self.use_kahan)
            and self._tail_kahan_update_idx < len(self._bound_updates)
        ):
            _old_nk, grid, block, args, pdl_flag = self._bound_updates[self._tail_kahan_update_idx]
            self._bound_updates[self._tail_kahan_update_idx] = (
                self._tail_kahan_nk_sr,
                grid,
                block,
                args,
                pdl_flag,
            )

        if self.q_arena is not None:
            self.q_arena.storage("m_q").fill_(0x77)
            self.q_arena.storage("v_q").fill_(0)
        if self.scale_arena is not None:
            self.scale_arena.storage("s_m").fill_(0.0)
            self.scale_arena.storage("s_v").fill_(0.0)
        if self.kahan_q_arena is not None:
            self.kahan_q_arena.storage("c_q").fill_(0)
        if self.fp32_mv_arena is not None:
            self.fp32_mv_arena.storage("m").fill_(0.0)
            self.fp32_mv_arena.storage("v").fill_(0.0)
        if self.fp32_master_arena is not None:
            self._sync_fp32_masters_from_params_gpu()
        if self._caut_cnt_buf is not None:
            self._caut_cnt_buf.fill_(0)
        self._load_gpu_scalar_state(
            {"inv_bc2_next": np.array([1.0], dtype=np.float32)}, step_val=0, lr_val=self.lr
        )
        self._s_total_sq.fill_(0.0)
        self._s_param_sq.fill_(0.0)
        sleek.cuda.synchronize()

    def _use_sr_m(self, name: str) -> bool:
        return self.sr_first_moment or (name in self.sr_param_names)

    def prepare(self, grads: dict[str, Any]) -> None:
        if self.is_numpy:
            return
        gkey = tuple(int(grads[nm].data_ptr()) for nm in self.param_names)
        if gkey == self._bound_key and self._bound_tick is not None:
            return

        clip_ops = self._build_clip_ops(grads, target=self.target)
        self._bound_tick = self._build_tick_u32_callable(target=self.target)

        has_f32_zipsr_grad = any(str(grads[nm].dtype.name) == "float32" for nm in self._zipsr_names)
        use_ext = (self._needs_v4_ext() or has_f32_zipsr_grad) and self.kernel_version == "v4"
        updates: list[tuple[sleek.NativeKernel, tuple[int, int, int], tuple[int, int, int], list[Any], bool]] = []
        mt_names: list[str] = []
        per_tensor_names: list[str] = []
        for nm in self._zipsr_names:
            p = self.params[nm]
            g = grads[nm]
            dt_p = str(p.dtype.name)
            dt_g = str(g.dtype.name)
            sr_m = self._use_sr_m(nm)
            if (
                use_ext
                and self.mode == "zipsr"
                and dt_p == "bfloat16"
                and dt_g in ("bfloat16", "float32")
                and not sr_m
            ) or ((not use_ext) and _is_mt_fast_path(self.kernel_version, self.mode, dt_p, dt_g, sr_m)):
                mt_names.append(nm)
            else:
                per_tensor_names.append(nm)

        min_mt = 1 if self.kernel_version == "v4" else 2
        caut_zipsr_names = [nm for nm in mt_names if self._use_cautious_for(nm)] if (use_ext and len(mt_names) >= min_mt) else []
        caut_fp32_names = [nm for nm in self._fp32_names if self._use_cautious_for(nm)]
        all_caut_names = caut_zipsr_names + caut_fp32_names
        caut_slot: dict[str, int] = {}
        if self.use_cautious and self.cautious_mode == "per_tensor" and all_caut_names:
            caut_slot = {nm: idx for idx, nm in enumerate(all_caut_names)}
            self._caut_cnt_buf = sleek.zeros(
                (len(all_caut_names),),
                dtype=sleek.uint32,
                device="cuda",
                locality_domain=self.locality_domain,
            )
            c_desc = bytearray()
            c_ends: list[int] = []
            c_cur = 0
            for nm in all_caut_names:
                p = self.params[nm]
                g = grads[nm]
                is_fp32_m = nm in self._fp32_params
                g_is_f32 = str(g.dtype.name) == "float32"
                flags = (1 if is_fp32_m else 0) | (2 if g_is_f32 else 0)
                m_ptr = (
                    int(self.fp32_mv_arena.view("m", nm).data_ptr())
                    if is_fp32_m
                    else int(self.q_arena.view("m_q", nm).data_ptr())
                )
                sm_ptr = 0 if is_fp32_m else int(self.scale_arena.view("s_m", nm).data_ptr())
                n_blocks = self._n_blocks[nm]
                c_desc.extend(
                    struct.pack(
                        "<4Q4I",
                        int(g.data_ptr()),
                        m_ptr,
                        sm_ptr,
                        0,
                        c_cur,
                        int(p.numel()),
                        flags,
                        int(caut_slot[nm]),
                    )
                )
                c_cur += n_blocks
                c_ends.append(c_cur)
            self._caut_desc_buf = sleek.from_numpy(np.frombuffer(c_desc, dtype=np.uint8).copy()).to("cuda")
            self._caut_ends_buf = sleek.from_numpy(np.asarray(c_ends, dtype=np.uint32)).to("cuda")
            ckname, ccubin, _, _ = compile_zipsr_cautious_count_cubin(
                self.target,
                True,
                self.allow_spill,
                blocks_per_warp=ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                use_pdl=self.use_pdl,
                scalar_abi="sleek",
            )
            nk_cc = get_native_kernel(
                "zipsr_exp",
                ("zipsr_cautious_count_mt", self.target, self.use_pdl, "sleek"),
                ckname,
                ccubin,
            )
            c_blks_per_cta = 4 * ZIPSR_V4_EXT_BLOCKS_PER_WARP
            c_grid_x = (c_cur + c_blks_per_cta - 1) // c_blks_per_cta
            c_args: list[Any] = [
                self._caut_desc_buf,
                self._caut_ends_buf,
                self._caut_cnt_buf,
                ("u32", len(all_caut_names)),
                ("u32", c_cur),
                self._s_clip_scale,
                ("f32", self.beta1),
            ]
            updates.append((nk_cc, (c_grid_x, 1, 1), (128, 1, 1), c_args, self.use_pdl))
        else:
            self._caut_cnt_buf = None
            self._caut_desc_buf = None
            self._caut_ends_buf = None

        self._tail_kahan_update_idx = None
        self._tail_kahan_nk_sr = None
        self._tail_kahan_nk_kh = None
        if len(mt_names) >= min_mt:
            if use_ext:
                any_zipsr_caut = bool(caut_zipsr_names)
                desc_bytes = bytearray()
                blk_ends: list[int] = []
                cur_blk = 0
                c_cnt_base = int(self._caut_cnt_buf.data_ptr()) if self._caut_cnt_buf is not None else 0
                for nm in mt_names:
                    p = self.params[nm]
                    g = grads[nm]
                    n_blocks = self._n_blocks[nm]
                    cq_ptr = int(self.kahan_q_arena.view("c_q", nm).data_ptr()) if self._has_kahan_arena else 0
                    ccnt_ptr = (c_cnt_base + 4 * caut_slot[nm]) if (nm in caut_slot) else 0
                    flags = (1 if self._use_cautious_for(nm) else 0) | (2 if str(g.dtype.name) == "float32" else 0)
                    desc_bytes.extend(
                        struct.pack(
                            "<8Q4I2f2I",
                            int(p.data_ptr()),
                            int(g.data_ptr()),
                            int(self.q_arena.view("m_q", nm).data_ptr()),
                            int(self.q_arena.view("v_q", nm).data_ptr()),
                            int(self.scale_arena.view("s_m", nm).data_ptr()),
                            int(self.scale_arena.view("s_v", nm).data_ptr()),
                            cq_ptr,
                            ccnt_ptr,
                            cur_blk,
                            int(p.numel()),
                            int(self._param_ids[nm]),
                            flags,
                            float(self.lr_scale_for(nm)),
                            float(self.wd_scale_for(nm)),
                            0,
                            0,
                        )
                    )
                    cur_blk += n_blocks
                    blk_ends.append(cur_blk)
                self._mt_desc_buf = sleek.from_numpy(np.frombuffer(desc_bytes, dtype=np.uint8).copy()).to("cuda")
                self._mt_ends_buf = sleek.from_numpy(np.asarray(blk_ends, dtype=np.uint32)).to("cuda")
                if self.allow_tail_kahan and (not self._initial_use_kahan):
                    sr_kname, sr_cubin, _, _ = compile_zipsr_v4_ext_mt_cubin(
                        self.target,
                        self._initial_stochastic_rounding,
                        self.use_hw_cvt_rs,
                        self.allow_spill,
                        blocks_per_warp=ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                        use_pdl=self.use_pdl,
                        use_kahan=False,
                        use_cautious=any_zipsr_caut,
                        cautious_mode=self.cautious_mode,
                        scalar_abi="sleek",
                    )
                    nk_sr = get_native_kernel(
                        "zipsr_exp",
                        (
                            "zipsr_v4_ext_mt",
                            self.target,
                            self._initial_stochastic_rounding,
                            self.use_hw_cvt_rs,
                            self.use_pdl,
                            False,
                            any_zipsr_caut,
                            self.cautious_mode,
                            "sleek",
                        ),
                        sr_kname,
                        sr_cubin,
                    )
                    kh_kname, kh_cubin, _, _ = compile_zipsr_v4_ext_mt_cubin(
                        self.target,
                        False,
                        self.use_hw_cvt_rs,
                        self.allow_spill,
                        blocks_per_warp=ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                        use_pdl=self.use_pdl,
                        use_kahan=True,
                        use_cautious=any_zipsr_caut,
                        cautious_mode=self.cautious_mode,
                        scalar_abi="sleek",
                    )
                    nk_kh = get_native_kernel(
                        "zipsr_exp",
                        (
                            "zipsr_v4_ext_mt",
                            self.target,
                            False,
                            self.use_hw_cvt_rs,
                            self.use_pdl,
                            True,
                            any_zipsr_caut,
                            self.cautious_mode,
                            "sleek",
                        ),
                        kh_kname,
                        kh_cubin,
                    )
                    self._tail_kahan_nk_sr = nk_sr
                    self._tail_kahan_nk_kh = nk_kh
                    self._tail_kahan_update_idx = len(updates)
                    nk_mt = nk_kh if self.use_kahan else nk_sr
                else:
                    kname, cubin, _, _ = compile_zipsr_v4_ext_mt_cubin(
                        self.target,
                        self.stochastic_rounding,
                        self.use_hw_cvt_rs,
                        self.allow_spill,
                        blocks_per_warp=ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                        use_pdl=self.use_pdl,
                        use_kahan=self.use_kahan,
                        use_cautious=any_zipsr_caut,
                        cautious_mode=self.cautious_mode,
                        scalar_abi="sleek",
                    )
                    nk_mt = get_native_kernel(
                        "zipsr_exp",
                        (
                            "zipsr_v4_ext_mt",
                            self.target,
                            self.stochastic_rounding,
                            self.use_hw_cvt_rs,
                            self.use_pdl,
                            self.use_kahan,
                            any_zipsr_caut,
                            self.cautious_mode,
                            "sleek",
                        ),
                        kname,
                        cubin,
                    )
                mt_pdl = self.use_pdl
                blks_per_cta = 4 * ZIPSR_V4_EXT_BLOCKS_PER_WARP
            else:
                desc_bytes = bytearray()
                blk_ends = []
                cur_blk = 0
                for nm in mt_names:
                    p = self.params[nm]
                    g = grads[nm]
                    n_blocks = self._n_blocks[nm]
                    desc_bytes.extend(
                        struct.pack(
                            "<6Q4I",
                            int(p.data_ptr()),
                            int(g.data_ptr()),
                            int(self.q_arena.view("m_q", nm).data_ptr()),
                            int(self.q_arena.view("v_q", nm).data_ptr()),
                            int(self.scale_arena.view("s_m", nm).data_ptr()),
                            int(self.scale_arena.view("s_v", nm).data_ptr()),
                            cur_blk,
                            int(p.numel()),
                            int(self._param_ids[nm]),
                            0,
                        )
                    )
                    cur_blk += n_blocks
                    blk_ends.append(cur_blk)
                self._mt_desc_buf = sleek.from_numpy(np.frombuffer(desc_bytes, dtype=np.uint8).copy()).to("cuda")
                self._mt_ends_buf = sleek.from_numpy(np.asarray(blk_ends, dtype=np.uint32)).to("cuda")
                if self.kernel_version == "v4":
                    kname, cubin, _, _ = compile_zipsr_v4_mt_cubin(
                        self.target,
                        self.stochastic_rounding,
                        self.use_hw_cvt_rs,
                        self.allow_spill,
                        use_pdl=self.use_pdl,
                        device_seed=True,
                    )
                    nk_mt = get_native_kernel(
                        "zipsr_exp",
                        ("zipsr_v4_mt", self.target, self.stochastic_rounding, self.use_hw_cvt_rs, self.use_pdl, True),
                        kname,
                        cubin,
                    )
                    mt_pdl = self.use_pdl
                else:
                    kname, cubin, _, _ = compile_zipsr_v3_mt_cubin(
                        self.target,
                        self.stochastic_rounding,
                        self.use_hw_cvt_rs,
                        self.allow_spill,
                        device_seed=True,
                    )
                    nk_mt = get_native_kernel(
                        "zipsr_exp",
                        ("zipsr_v3_mt", self.target, self.stochastic_rounding, self.use_hw_cvt_rs, True),
                        kname,
                        cubin,
                    )
                    mt_pdl = False
                blks_per_cta = 4 * ZIPSR_V3_BLOCKS_PER_WARP

            grid_x = (cur_blk + blks_per_cta - 1) // blks_per_cta
            mt_args: list[Any] = [
                self._mt_desc_buf,
                self._mt_ends_buf,
                ("u32", len(mt_names)),
                ("u32", cur_blk),
                self._s_lr,
                self._s_inv_bc1,
                self._s_inv_bc2,
                self._s_inv_bc2_next,
                self._s_clip_scale,
                self._step_buf,
                self._s_seed,
                ("f32", self.weight_decay),
                ("f32", self.beta1),
                ("f32", self.beta2),
                ("f32", self.eps),
            ]
            updates.append((nk_mt, (grid_x, 1, 1), (128, 1, 1), mt_args, mt_pdl))
        else:
            per_tensor_names = list(self._zipsr_names)

        for nm in per_tensor_names:
            p = self.params[nm]
            g = grads[nm]
            dt_p = str(p.dtype.name)
            dt_g = str(g.dtype.name)
            sr_m = self._use_sr_m(nm)
            is_v4_k = _is_v4_fast_path(self.kernel_version, self.mode, dt_p, dt_g, sr_m)
            eff_pdl = bool(self.use_pdl and is_v4_k)
            kname, cubin, _, _ = compile_zipsr_cubin(
                self.target,
                dt_p,
                dt_g,
                self.mode,
                self.stochastic_rounding,
                sr_m,
                self.use_hw_cvt_rs,
                self.allow_spill,
                self.kernel_version,
                eff_pdl,
                "sleek",
                True,
            )
            nk = get_native_kernel(
                "zipsr_exp",
                (
                    "zipsr",
                    self.kernel_version,
                    self.target,
                    dt_p,
                    dt_g,
                    self.mode,
                    self.stochastic_rounding,
                    sr_m,
                    self.use_hw_cvt_rs,
                    eff_pdl,
                    True,
                ),
                kname,
                cubin,
            )
            numel = int(p.numel())
            n_blocks = self._n_blocks[nm]
            blks_per_cta = (
                4 * ZIPSR_V3_BLOCKS_PER_WARP
                if _is_mt_fast_path(self.kernel_version, self.mode, dt_p, dt_g, sr_m)
                else 4
            )
            grid_x = (n_blocks + blks_per_cta - 1) // blks_per_cta
            args: list[Any] = [
                p,
                g,
                self.q_arena.view("m_q", nm),
                self.q_arena.view("v_q", nm),
                self.scale_arena.view("s_m", nm),
                self.scale_arena.view("s_v", nm),
                self._s_lr,
                self._s_inv_bc1,
                self._s_inv_bc2,
                self._s_inv_bc2_next,
                self._s_clip_scale,
                self._step_buf,
                ("u32", numel),
                self._s_seed,
                ("u32", self._param_ids[nm]),
                ("f32", self.effective_wd_for(nm)),
                ("f32", self.beta1),
                ("f32", self.beta2),
                ("f32", self.eps),
            ]
            updates.append((nk, (grid_x, 1, 1), (128, 1, 1), args, eff_pdl))

        # Selective FP32-master AdamW fused multi-tensor PDL launch
        if self._fp32_names:
            f_desc = bytearray()
            f_ends: list[int] = []
            f_cur = 0
            any_fp32_caut = bool(caut_fp32_names)
            for nm in self._fp32_names:
                p = self.params[nm]
                g = grads[nm]
                dt_p = str(p.dtype.name)
                dt_g = str(g.dtype.name)
                if dt_p not in ("bfloat16", "float32") or dt_g not in ("bfloat16", "float32"):
                    raise ValueError(f"FP32-protected ZipSR param {nm!r} requires bf16/fp32, got {dt_p}/{dt_g}")
                p_is_bf16 = dt_p == "bfloat16"
                g_is_bf16 = dt_g == "bfloat16"
                caut_on = self._use_cautious_for(nm)
                flags = (1 if caut_on else 0) | (2 if p_is_bf16 else 0) | (4 if g_is_bf16 else 0)
                w_ptr = (
                    int(self.fp32_master_arena.view("master", nm).data_ptr())
                    if p_is_bf16
                    else int(p.data_ptr())
                )
                n_blocks = self._n_blocks[nm]
                f_desc.extend(
                    struct.pack(
                        "<5Q4I2f",
                        int(p.data_ptr()),
                        int(g.data_ptr()),
                        w_ptr,
                        int(self.fp32_mv_arena.view("m", nm).data_ptr()),
                        int(self.fp32_mv_arena.view("v", nm).data_ptr()),
                        f_cur,
                        int(p.numel()),
                        flags,
                        int(caut_slot.get(nm, 0)),
                        float(self.lr_scale_for(nm)),
                        float(self.wd_scale_for(nm)),
                    )
                )
                f_cur += n_blocks
                f_ends.append(f_cur)
            self._fp32_desc_buf = sleek.from_numpy(np.frombuffer(f_desc, dtype=np.uint8).copy()).to("cuda")
            self._fp32_ends_buf = sleek.from_numpy(np.asarray(f_ends, dtype=np.uint32)).to("cuda")
            fkname, fcubin, _, _ = compile_fp32_master_adamw_mt_cubin(
                self.target,
                self.allow_spill,
                blocks_per_warp=ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                use_pdl=self.use_pdl,
                use_cautious=any_fp32_caut,
                cautious_mode=self.cautious_mode,
            )
            nk_fp32 = get_native_kernel(
                "zipsr_exp",
                ("fp32_master_mt", self.target, self.use_pdl, any_fp32_caut, self.cautious_mode),
                fkname,
                fcubin,
            )
            f_blks_per_cta = 4 * ZIPSR_V4_EXT_BLOCKS_PER_WARP
            f_grid_x = (f_cur + f_blks_per_cta - 1) // f_blks_per_cta
            f_args: list[Any] = [
                self._fp32_desc_buf,
                self._fp32_ends_buf,
            ]
            if any_fp32_caut and self.cautious_mode == "per_tensor":
                f_args.append(self._caut_cnt_buf)
            f_args.extend(
                [
                    ("u32", len(self._fp32_names)),
                    ("u32", f_cur),
                    self._s_lr,
                    self._s_inv_bc1,
                    self._s_inv_bc2,
                    self._s_clip_scale,
                    ("f32", self.weight_decay),
                    ("f32", self.beta1),
                    ("f32", self.beta2),
                    ("f32", self.eps),
                ]
            )
            updates.append((nk_fp32, (f_grid_x, 1, 1), (128, 1, 1), f_args, self.use_pdl))

        self._bound_clip_ops = clip_ops
        self._bound_updates = updates
        self._bound_key = gkey

    @staticmethod
    def precompile_kernels(
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        grad_specs: dict[str, tuple[tuple[int, ...], str]] | None = None,
        *,
        target: str | None = None,
        max_grad_norm: float | None = None,
        mode: str = "zipsr",
        weight_mode: str = "bf16_sr_noeco",
        allow_tail_kahan: bool = False,
        stochastic_rounding: bool = True,
        sr_first_moment: bool = False,
        sr_param_names: set[str] | tuple[str, ...] | list[str] | None = None,
        use_cautious: bool = False,
        cautious_mode: str = "per_tensor",
        cautious_2d_only: bool = True,
        cautious_exempt_tokens: tuple[str, ...] | list[str] = (),
        fp32_param_tokens: tuple[str, ...] | list[str] = (),
        fp32_param_names: set[str] | tuple[str, ...] | list[str] | None = None,
        promote_native_fp32: bool = False,
        param_lr_scales: Mapping[str, float] | None = None,
        param_wd_scales: Mapping[str, float] | None = None,
        use_hw_cvt_rs: bool | None = None,
        allow_spill: bool = False,
        kernel_version: str = "v4",
        use_pdl: bool = True,
    ) -> dict[tuple[Any, ...], Any]:
        """Precompile all ``ZipSRAdamW`` GPU cubins & clip kernels on CPU without touching any GPU."""
        eff_target = _resolve_explicit_target(target, use_hw_cvt_rs=use_hw_cvt_rs, is_numpy=False)
        cache: dict[tuple[Any, ...], Any] = {}
        g_specs = grad_specs or param_specs
        sr_set = frozenset(sr_param_names or ())
        is_tail_kahan = (str(weight_mode) == "bf16_sr_tail_kahan") or (
            bool(allow_tail_kahan) and str(weight_mode) != "bf16_int8_kahan"
        )
        use_kahan = str(weight_mode) == "bf16_int8_kahan"
        has_kahan_arena = bool(use_kahan or is_tail_kahan)
        eff_sr = bool(stochastic_rounding) and (not use_kahan)
        exempt_t = tuple(str(t) for t in cautious_exempt_tokens)
        fp32_set = _resolve_fp32_param_set(
            param_specs,
            fp32_param_tokens=tuple(str(t) for t in fp32_param_tokens),
            fp32_param_names=fp32_param_names,
            promote_native_fp32=promote_native_fp32,
        )
        has_scales = bool(
            (param_lr_scales and any(float(v) != 1.0 for v in param_lr_scales.values()))
            or (param_wd_scales and any(float(v) != 1.0 for v in param_wd_scales.values()))
        )
        has_f32_zipsr_grad = any(g_specs[nm][1] == "float32" for nm in param_specs if nm not in fp32_set)
        use_ext = bool(has_kahan_arena or use_cautious or fp32_set or has_scales or has_f32_zipsr_grad) and (
            kernel_version == "v4"
        )

        ag.StaticArenaOptimizer.precompile_shared_kernels(
            cache,
            param_specs,
            g_specs,
            target=eff_target,
            max_grad_norm=max_grad_norm,
            use_u32_tick=True,
            allow_spill=allow_spill,
        )
        mt_count = 0
        any_zipsr_caut = False
        for nm, (psh, dt_p) in param_specs.items():
            if nm in fp32_set:
                continue
            _gsh, dt_g = g_specs[nm]
            sr_m = bool(sr_first_moment) or (nm in sr_set)
            if use_ext and mode == "zipsr" and dt_p == "bfloat16" and dt_g in ("bfloat16", "float32") and not sr_m:
                mt_count += 1
                if bool(use_cautious) and (not cautious_2d_only or len(psh) >= 2) and (not _is_cautious_exempt(nm, exempt_t)):
                    any_zipsr_caut = True
                continue
            if _is_mt_fast_path(kernel_version, mode, dt_p, dt_g, sr_m):
                mt_count += 1
            eff_pdl = bool(use_pdl and _is_v4_fast_path(kernel_version, mode, dt_p, dt_g, sr_m))
            key = ("zipsr", eff_target, dt_p, dt_g, mode, eff_sr, sr_m, use_hw_cvt_rs)
            if key not in cache:
                cache[key] = compile_zipsr_cubin(
                    eff_target,
                    dt_p,
                    dt_g,
                    mode,
                    eff_sr,
                    sr_m,
                    use_hw_cvt_rs,
                    allow_spill,
                    kernel_version,
                    eff_pdl,
                    "sleek",
                    True,
                )
        any_fp32_caut = bool(use_cautious) and any(
            (not cautious_2d_only or len(param_specs[nm][0]) >= 2)
            and (not _is_cautious_exempt(nm, exempt_t))
            for nm in fp32_set
        )
        min_mt = 1 if kernel_version == "v4" else 2
        if bool(use_cautious) and str(cautious_mode) == "per_tensor" and (any_zipsr_caut or any_fp32_caut):
            cache[("zipsr_cautious_count_mt", eff_target, bool(use_pdl))] = compile_zipsr_cautious_count_cubin(
                eff_target,
                True,
                allow_spill,
                blocks_per_warp=ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                use_pdl=bool(use_pdl),
                scalar_abi="sleek",
            )
            cache[("zero_u32", eff_target, bool(use_pdl))] = compile_zero_u32_cubin(
                eff_target,
                bool(use_pdl),
                allow_spill,
            )
        if mt_count >= min_mt:
            if use_ext:
                mt_key = (
                    "zipsr_v4_ext_mt",
                    eff_target,
                    eff_sr,
                    use_hw_cvt_rs,
                    bool(use_pdl),
                    use_kahan,
                    any_zipsr_caut,
                    str(cautious_mode),
                )
                cache[mt_key] = compile_zipsr_v4_ext_mt_cubin(
                    eff_target,
                    eff_sr,
                    use_hw_cvt_rs,
                    allow_spill,
                    blocks_per_warp=ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                    use_pdl=bool(use_pdl),
                    use_kahan=use_kahan,
                    use_cautious=any_zipsr_caut,
                    cautious_mode=str(cautious_mode),
                    scalar_abi="sleek",
                )
                if is_tail_kahan:
                    kh_key = (
                        "zipsr_v4_ext_mt",
                        eff_target,
                        False,
                        use_hw_cvt_rs,
                        bool(use_pdl),
                        True,
                        any_zipsr_caut,
                        str(cautious_mode),
                    )
                    cache[kh_key] = compile_zipsr_v4_ext_mt_cubin(
                        eff_target,
                        False,
                        use_hw_cvt_rs,
                        allow_spill,
                        blocks_per_warp=ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                        use_pdl=bool(use_pdl),
                        use_kahan=True,
                        use_cautious=any_zipsr_caut,
                        cautious_mode=str(cautious_mode),
                        scalar_abi="sleek",
                    )
            elif kernel_version == "v4":
                mt_key = ("zipsr_v4_mt", eff_target, eff_sr, use_hw_cvt_rs, bool(use_pdl))
                cache[mt_key] = compile_zipsr_v4_mt_cubin(
                    eff_target,
                    eff_sr,
                    use_hw_cvt_rs,
                    allow_spill,
                    use_pdl=bool(use_pdl),
                    device_seed=True,
                )
            else:
                mt_key = ("zipsr_v3_mt", eff_target, eff_sr, use_hw_cvt_rs)
                cache[mt_key] = compile_zipsr_v3_mt_cubin(
                    eff_target,
                    eff_sr,
                    use_hw_cvt_rs,
                    allow_spill,
                    device_seed=True,
                )
        if fp32_set:
            cache[("fp32_master_mt", eff_target, bool(use_pdl), any_fp32_caut, str(cautious_mode))] = (
                compile_fp32_master_adamw_mt_cubin(
                    eff_target,
                    allow_spill,
                    blocks_per_warp=ZIPSR_V4_EXT_BLOCKS_PER_WARP,
                    use_pdl=bool(use_pdl),
                    use_cautious=any_fp32_caut,
                    cautious_mode=str(cautious_mode),
                )
            )
            if any(param_specs[nm][1] != "float32" for nm in fp32_set):
                cache[("cast_bf16_to_f32", eff_target)] = compile_cast_bf16_to_f32_cubin(
                    eff_target, allow_spill
                )
        return cache

    def state_dict(self) -> dict[str, np.ndarray]:
        """Serialize packed 4-bit states, optional Kahan residuals, FP32 masters, and step counters."""
        if self.is_numpy:
            b1p = float(self.beta1**self.step_count) if self.step_count > 0 else 1.0
            b2p = float(self.beta2**self.step_count) if self.step_count > 0 else 1.0
            out: dict[str, np.ndarray] = {
                "step_count": np.array([self.step_count], dtype=np.int64),
                "lr": np.array([self.lr], dtype=np.float32),
                "b1p": np.array([b1p], dtype=np.float32),
                "b2p": np.array([b2p], dtype=np.float32),
                "grad_norm": np.array([self._last_np_grad_norm], dtype=np.float32),
            }
            for nm in self._zipsr_names:
                out[f"m_q.{nm}"] = self._np_mq[nm].copy()
                out[f"v_q.{nm}"] = self._np_vq[nm].copy()
                out[f"s_m.{nm}"] = self._np_sm[nm].copy()
                out[f"s_v.{nm}"] = self._np_sv[nm].copy()
                if self._has_kahan_arena:
                    out[f"c_q.{nm}"] = self._np_cq[nm].copy()
            if self.allow_tail_kahan:
                out["kahan_active"] = np.array([int(self.use_kahan)], dtype=np.uint8)
            for nm in self._fp32_names:
                out[f"fp32_m.{nm}"] = self._np_fp32_m[nm].copy()
                out[f"fp32_v.{nm}"] = self._np_fp32_v[nm].copy()
                if nm in self._fp32_bf16_names:
                    out[f"fp32_master.{nm}"] = self._np_fp32_master[nm].copy()
            return out

        out = self._gpu_scalar_state_dict()
        for nm in self._zipsr_names:
            out[f"m_q.{nm}"] = np.ascontiguousarray(self.q_arena.view("m_q", nm).cpu().numpy(), dtype=np.uint8).copy()
            out[f"v_q.{nm}"] = np.ascontiguousarray(self.q_arena.view("v_q", nm).cpu().numpy(), dtype=np.uint8).copy()
            out[f"s_m.{nm}"] = np.ascontiguousarray(self.scale_arena.view("s_m", nm).cpu().numpy(), dtype=np.float32).copy()
            out[f"s_v.{nm}"] = np.ascontiguousarray(self.scale_arena.view("s_v", nm).cpu().numpy(), dtype=np.float32).copy()
            if self._has_kahan_arena:
                out[f"c_q.{nm}"] = np.ascontiguousarray(self.kahan_q_arena.view("c_q", nm).cpu().numpy(), dtype=np.uint8).copy()
        if self.allow_tail_kahan:
            out["kahan_active"] = np.array([int(self.use_kahan)], dtype=np.uint8)
        for nm in self._fp32_names:
            out[f"fp32_m.{nm}"] = np.ascontiguousarray(self.fp32_mv_arena.view("m", nm).cpu().numpy(), dtype=np.float32).copy()
            out[f"fp32_v.{nm}"] = np.ascontiguousarray(self.fp32_mv_arena.view("v", nm).cpu().numpy(), dtype=np.float32).copy()
            if nm in self._fp32_bf16_names:
                out[f"fp32_master.{nm}"] = np.ascontiguousarray(
                    self.fp32_master_arena.view("master", nm).cpu().numpy(), dtype=np.float32
                ).copy()
        return out

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        """Restore packed 4-bit, Kahan, and FP32 states in-place into static Arenas (CUDAGraph-safe)."""
        if "step_count" not in state or "lr" not in state:
            raise ValueError("ZipSRAdamW.load_state_dict: missing required 'step_count' or 'lr'")
        step_val = int(np.asarray(state["step_count"]).reshape(-1)[0])
        lr_val = float(np.asarray(state["lr"]).reshape(-1)[0])
        self.step_count = step_val
        self.lr = lr_val

        if self.allow_tail_kahan and "kahan_active" in state:
            kh_on = bool(int(np.asarray(state["kahan_active"]).reshape(-1)[0]))
            self.use_kahan = kh_on
            self.stochastic_rounding = False if kh_on else self._initial_stochastic_rounding
            if (
                (not self.is_numpy)
                and self._tail_kahan_update_idx is not None
                and self._tail_kahan_update_idx < len(self._bound_updates)
            ):
                target_nk = self._tail_kahan_nk_kh if kh_on else self._tail_kahan_nk_sr
                if target_nk is not None:
                    _old_nk, grid, block, args, pdl_flag = self._bound_updates[self._tail_kahan_update_idx]
                    self._bound_updates[self._tail_kahan_update_idx] = (target_nk, grid, block, args, pdl_flag)

        for nm in self._zipsr_names:
            req = ("m_q", "v_q", "s_m", "s_v", "c_q") if self.use_kahan else ("m_q", "v_q", "s_m", "s_v")
            for prefix in req:
                key = f"{prefix}.{nm}"
                if key not in state:
                    raise ValueError(f"ZipSRAdamW.load_state_dict: missing {key!r}")
        for nm in self._fp32_names:
            for prefix in ("fp32_m", "fp32_v"):
                key = f"{prefix}.{nm}"
                if key not in state:
                    raise ValueError(f"ZipSRAdamW.load_state_dict: missing {key!r}")
            if nm in self._fp32_bf16_names and f"fp32_master.{nm}" not in state:
                raise ValueError(f"ZipSRAdamW.load_state_dict: missing 'fp32_master.{nm}'")

        if self.is_numpy:
            if "grad_norm" in state:
                self._last_np_grad_norm = float(np.asarray(state["grad_norm"]).reshape(-1)[0])
            for nm in self._zipsr_names:
                self._np_mq[nm][...] = np.asarray(state[f"m_q.{nm}"], dtype=np.uint8)
                self._np_vq[nm][...] = np.asarray(state[f"v_q.{nm}"], dtype=np.uint8)
                self._np_sm[nm][...] = np.asarray(state[f"s_m.{nm}"], dtype=np.float32)
                self._np_sv[nm][...] = np.asarray(state[f"s_v.{nm}"], dtype=np.float32)
                if self._has_kahan_arena:
                    if f"c_q.{nm}" in state:
                        self._np_cq[nm][...] = np.asarray(state[f"c_q.{nm}"], dtype=np.uint8)
                    else:
                        self._np_cq[nm].fill(0)
            for nm in self._fp32_names:
                self._np_fp32_m[nm][...] = np.asarray(state[f"fp32_m.{nm}"], dtype=np.float32)
                self._np_fp32_v[nm][...] = np.asarray(state[f"fp32_v.{nm}"], dtype=np.float32)
                if nm in self._fp32_bf16_names:
                    self._np_fp32_master[nm][...] = np.asarray(state[f"fp32_master.{nm}"], dtype=np.float32)
            return

        self._load_gpu_scalar_state(state, step_val=step_val, lr_val=lr_val)
        for nm in self._zipsr_names:
            self.q_arena.view("m_q", nm).copy_(
                sleek.from_numpy(np.ascontiguousarray(state[f"m_q.{nm}"], dtype=np.uint8)).to("cuda")
            )
            self.q_arena.view("v_q", nm).copy_(
                sleek.from_numpy(np.ascontiguousarray(state[f"v_q.{nm}"], dtype=np.uint8)).to("cuda")
            )
            self.scale_arena.view("s_m", nm).copy_(
                sleek.from_numpy(np.ascontiguousarray(state[f"s_m.{nm}"], dtype=np.float32)).to("cuda")
            )
            self.scale_arena.view("s_v", nm).copy_(
                sleek.from_numpy(np.ascontiguousarray(state[f"s_v.{nm}"], dtype=np.float32)).to("cuda")
            )
            if self._has_kahan_arena:
                if f"c_q.{nm}" in state:
                    self.kahan_q_arena.view("c_q", nm).copy_(
                        sleek.from_numpy(np.ascontiguousarray(state[f"c_q.{nm}"], dtype=np.uint8)).to("cuda")
                    )
                else:
                    self.kahan_q_arena.view("c_q", nm).fill_(0)
        for nm in self._fp32_names:
            self.fp32_mv_arena.view("m", nm).copy_(
                sleek.from_numpy(np.ascontiguousarray(state[f"fp32_m.{nm}"], dtype=np.float32)).to("cuda")
            )
            self.fp32_mv_arena.view("v", nm).copy_(
                sleek.from_numpy(np.ascontiguousarray(state[f"fp32_v.{nm}"], dtype=np.float32)).to("cuda")
            )
            if nm in self._fp32_bf16_names:
                self.fp32_master_arena.view("master", nm).copy_(
                    sleek.from_numpy(np.ascontiguousarray(state[f"fp32_master.{nm}"], dtype=np.float32)).to("cuda")
                )
        sleek.cuda.synchronize()

    def step(self, grads: dict[str, Any], *, lr: float | None = None) -> None:
        """Apply one 4-bit ZipSR-AdamW (+ optional Kahan / selective FP32) step in-place."""
        if lr is not None and float(lr) != self.lr:
            self.set_lr(float(lr))

        if self.is_numpy:
            self.step_count += 1
            t = self.step_count
            b1p = float(np.float32(self.beta1) ** t)
            b2p = float(np.float32(self.beta2) ** t)
            inv_bc1 = float(np.float32(1.0) / (np.float32(1.0) - np.float32(b1p)))
            inv_bc2 = float(np.float32(1.0) / (np.float32(1.0) - np.float32(b2p)))
            inv_bc2_next = float(np.float32(1.0) / (np.float32(1.0) - np.float32(b2p * self.beta2)))
            clip_scale = self._compute_np_clip_scale(grads, dtype=np.float32)
            use_ext = self._needs_v4_ext() and self.kernel_version == "v4"
            for nm in self._zipsr_names:
                if use_ext and self.mode == "zipsr" and not self._use_sr_m(nm):
                    zipsr_v4_ext_step_numpy_param(
                        self.params[nm],
                        grads[nm],
                        self._np_mq[nm],
                        self._np_vq[nm],
                        self._np_sm[nm],
                        self._np_sv[nm],
                        lr=self.lr,
                        beta1=self.beta1,
                        beta2=self.beta2,
                        eps=self.eps,
                        weight_decay=self.weight_decay,
                        inv_bc1=inv_bc1,
                        inv_bc2=inv_bc2,
                        inv_bc2_next=inv_bc2_next,
                        clip_scale=clip_scale,
                        step_u32=t,
                        seed=self.seed,
                        param_id=self._param_ids[nm],
                        stochastic_rounding=self.stochastic_rounding,
                        lr_scale=self.lr_scale_for(nm),
                        wd_scale=self.wd_scale_for(nm),
                        use_cautious=self._use_cautious_for(nm),
                        cautious_mode=self.cautious_mode,
                        use_kahan=self.use_kahan,
                        cq=(self._np_cq[nm] if self.use_kahan else None),
                        is_bf16_u16=(self.params[nm].dtype == np.uint16),
                    )
                else:
                    zipsr_step_numpy_param(
                        self.params[nm],
                        grads[nm],
                        self._np_mq[nm],
                        self._np_vq[nm],
                        self._np_sm[nm],
                        self._np_sv[nm],
                        lr=self.lr * self.lr_scale_for(nm),
                        beta1=self.beta1,
                        beta2=self.beta2,
                        eps=self.eps,
                        weight_decay=self.effective_wd_for(nm),
                        inv_bc1=inv_bc1,
                        inv_bc2=inv_bc2,
                        inv_bc2_next=inv_bc2_next,
                        clip_scale=clip_scale,
                        step_u32=t,
                        seed=self.seed,
                        param_id=self._param_ids[nm],
                        mode=self.mode,
                        stochastic_rounding=self.stochastic_rounding,
                        sr_first_moment=self._use_sr_m(nm),
                        is_bf16_u16=(self.params[nm].dtype == np.uint16),
                        kernel_version=self.kernel_version,
                    )
            for nm in self._fp32_names:
                fp32_master_step_numpy_param(
                    self.params[nm],
                    grads[nm],
                    self._np_fp32_master[nm],
                    self._np_fp32_m[nm],
                    self._np_fp32_v[nm],
                    lr=self.lr,
                    beta1=self.beta1,
                    beta2=self.beta2,
                    eps=self.eps,
                    weight_decay=self.weight_decay,
                    inv_bc1=inv_bc1,
                    inv_bc2=inv_bc2,
                    clip_scale=clip_scale,
                    lr_scale=self.lr_scale_for(nm),
                    wd_scale=self.wd_scale_for(nm),
                    use_cautious=self._use_cautious_for(nm),
                    cautious_mode=self.cautious_mode,
                    is_bf16_u16=(self.params[nm].dtype == np.uint16),
                )
            return

        self.prepare(grads)
        self.step_count += 1
        self._launch_clip_ops()
        if self._caut_cnt_buf is not None:
            self._caut_cnt_buf.fill_(0)
        self._bound_tick()
        for nk, grid, block, args, pdl_flag in self._bound_updates:
            nk.launch(grid, block, args, pdl=pdl_flag)


# --------------------------------------------------------------------------- Lazy PyTorch Drop-In (Zero Top-Level Import)

_TORCH_ZIPSR_CLS: type | None = None


def _build_torch_zipsr_class() -> type:
    global _TORCH_ZIPSR_CLS
    if _TORCH_ZIPSR_CLS is not None:
        return _TORCH_ZIPSR_CLS

    import torch

    dt_map: dict[torch.dtype, str] = {
        torch.bfloat16: "bfloat16",
        torch.float32: "float32",
        torch.float16: "float16",
    }

    def _is_capturing() -> bool:
        fn = getattr(torch.cuda, "is_current_stream_capturing", None)
        return bool(fn()) if fn is not None else False

    def _extract_named_params(params: Any) -> tuple[Any, dict[int, str]]:
        param_names: dict[int, str] = {}
        if isinstance(params, torch.Tensor):
            return [params], param_names
        plist = list(params)
        if not plist:
            return plist, param_names
        first = plist[0]
        if isinstance(first, tuple) and len(first) == 2 and isinstance(first[0], str):
            tensors = []
            for nm, p in plist:
                param_names[id(p)] = str(nm)
                tensors.append(p)
            return tensors, param_names
        if isinstance(first, dict):
            out_groups: list[dict[str, Any]] = []
            for grp in plist:
                g = dict(grp)
                g_params = list(g["params"])
                if g_params and isinstance(g_params[0], tuple) and len(g_params[0]) == 2 and isinstance(g_params[0][0], str):
                    tensors = []
                    for nm, p in g_params:
                        param_names[id(p)] = str(nm)
                        tensors.append(p)
                    g["params"] = tensors
                elif "names" in g:
                    names_seq = list(g.pop("names"))
                    for nm, p in zip(names_seq, g_params, strict=True):
                        param_names[id(p)] = str(nm)
                    g["params"] = g_params
                else:
                    g["params"] = g_params
                out_groups.append(g)
            return out_groups, param_names
        return plist, param_names

    class TorchZipSRAdamW(torch.optim.Optimizer):
        """Drop-in ``torch.optim.Optimizer`` for 4-bit ZipSR-AdamW (100% ``torch.cuda.CUDAGraph``-capturable)."""

        def __init__(
            self,
            params: Any,
            lr: float = 1e-3,
            betas: tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-8,
            weight_decay: float = 0.01,
            *,
            mode: str = "zipsr",
            stochastic_rounding: bool = True,
            sr_first_moment: bool = False,
            sr_param_names: set[str] | Iterable[str] | None = None,
            max_grad_norm: float | None = None,
            seed: int = 0,
            use_hw_cvt_rs: bool | None = None,
            target: str | None = None,
            allow_spill: bool = False,
            kernel_version: str = "v4",
            use_pdl: bool = True,
        ) -> None:
            if lr < 0.0:
                raise ValueError(f"Invalid learning rate: {lr}")
            if eps < 0.0:
                raise ValueError(f"Invalid epsilon value: {eps}")
            if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
                raise ValueError(f"Invalid betas: {betas}")
            if mode not in ("zipsr", "ze_eden", "naive_rtn"):
                raise ValueError(f"Unsupported mode {mode!r}; expected 'zipsr', 'ze_eden', or 'naive_rtn'")
            if kernel_version not in ("v1", "v2", "v3", "v4"):
                raise ValueError(f"Unsupported kernel_version {kernel_version!r}; expected 'v1', 'v2', 'v3', or 'v4'")
            if max_grad_norm is not None and float(max_grad_norm) <= 0.0:
                raise ValueError(f"max_grad_norm must be > 0, got {max_grad_norm}")
            parsed_params, param_names = _extract_named_params(params)
            defaults = {
                "lr": float(lr),
                "betas": (float(betas[0]), float(betas[1])),
                "eps": float(eps),
                "weight_decay": float(weight_decay),
                "sr_first_moment": bool(sr_first_moment),
            }
            super().__init__(parsed_params, defaults)
            self._param_names: dict[int, str] = param_names
            self.mode = str(mode)
            self.stochastic_rounding = bool(stochastic_rounding)
            self.sr_param_names = frozenset(sr_param_names or ())
            self.max_grad_norm: float | None = None if max_grad_norm is None else float(max_grad_norm)
            self.seed: int = int(seed) & 0xFFFFFFFF
            self.use_hw_cvt_rs: bool | None = use_hw_cvt_rs
            self._explicit_target: str | None = target
            self.allow_spill: bool = bool(allow_spill)
            self.kernel_version: str = str(kernel_version)
            self.use_pdl: bool = bool(use_pdl)
            self._param_id_counter: int = 0
            self._group_state: dict[int, dict[str, Any]] = {}
            self._clip_bufs: dict[str, torch.Tensor] | None = None
            self._mt_cache: dict[int, tuple[tuple[tuple[int, int], ...], torch.Tensor, torch.Tensor, int]] = {}

        def _resolve_eff_target(self) -> str:
            return _resolve_explicit_target(
                self._explicit_target,
                use_hw_cvt_rs=self.use_hw_cvt_rs,
                is_numpy=False,
            )

        @property
        def uses_hw_bf16_sr(self) -> bool:
            """True iff the resolved target emits native hardware ``cvt.rs.bf16x2.f32``."""
            return bool(
                self.stochastic_rounding
                and (self.use_hw_cvt_rs is not False)
                and sq.supports_hw_bf16_sr(self._resolve_eff_target())
            )

        def _use_sr_m(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
            if bool(group["sr_first_moment"]):
                return True
            if not self.sr_param_names:
                return False
            nm = self._param_names.get(id(p), getattr(p, "_sleek_name", ""))
            return nm in self.sr_param_names

        def _ensure_clip_bufs(self, device: torch.device) -> dict[str, torch.Tensor]:
            if self._clip_bufs is None or self._clip_bufs["raw"].device != device:
                raw = torch.zeros((3, 4), dtype=torch.float32, device=device)
                raw[2, 0] = 1.0
                self._clip_bufs = {
                    "raw": raw,
                    "total_sq": raw[0, :1],
                    "grad_norm": raw[1, :1],
                    "clip_scale": raw[2, :1],
                }
            return self._clip_bufs

        def _ensure_group_state(self, gi: int, group: dict[str, Any], device: torch.device) -> dict[str, Any]:
            gs = self._group_state.get(gi)
            if gs is None or gs["raw"].device != device:
                raw = torch.zeros((6, 4), dtype=torch.float32, device=device)
                lr_val = float(group["lr"])
                raw[0, 0] = lr_val
                raw[1:6, 0] = 1.0
                step_buf = torch.zeros((1,), dtype=torch.int32, device=device)
                gs = {
                    "raw": raw,
                    "lr": raw[0, :1],
                    "b1p": raw[1, :1],
                    "b2p": raw[2, :1],
                    "inv_bc1": raw[3, :1],
                    "inv_bc2": raw[4, :1],
                    "inv_bc2_next": raw[5, :1],
                    "step_buf": step_buf,
                    "last_lr": lr_val,
                }
                self._group_state[gi] = gs
            elif (not _is_capturing()) and float(group["lr"]) != gs["last_lr"]:
                lr_val = float(group["lr"])
                gs["lr"].fill_(lr_val)
                gs["last_lr"] = lr_val
            return gs

        def _ensure_param_state(self, p: torch.Tensor) -> dict[str, Any]:
            st = self.state[p]
            if not st:
                numel = int(p.numel())
                n_blocks = max(1, (numel + ZIPSR_BLOCK_SIZE - 1) // ZIPSR_BLOCK_SIZE)
                self._param_id_counter += 1
                st["param_id"] = self._param_id_counter
                st["n_blocks"] = n_blocks
                st["m_q"] = torch.full((n_blocks * 64,), 0x77, dtype=torch.uint8, device=p.device)
                st["v_q"] = torch.zeros((n_blocks * 64,), dtype=torch.uint8, device=p.device)
                st["s_m"] = torch.zeros((n_blocks,), dtype=torch.float32, device=p.device)
                st["s_v"] = torch.zeros((n_blocks,), dtype=torch.float32, device=p.device)
            return st

        def _launch_tick_u32(
            self,
            *,
            target: str,
            gs: dict[str, Any],
            clip_bufs: dict[str, torch.Tensor],
            beta1: float,
            beta2: float,
            with_clip: bool,
            stream: Any,
        ) -> None:
            tk_name, tk_cubin, _, _ = ag.StaticArenaOptimizer.compile_tick_u32_cubin(
                target, with_clip, self.allow_spill
            )
            tk_nk = get_native_kernel("zipsr_exp", ("tick_u32", target, with_clip), tk_name, tk_cubin)
            if with_clip:
                assert self.max_grad_norm is not None
                args: list[Any] = [
                    gs["step_buf"],
                    gs["b1p"],
                    gs["b2p"],
                    gs["inv_bc1"],
                    gs["inv_bc2"],
                    gs["inv_bc2_next"],
                    clip_bufs["total_sq"],
                    clip_bufs["grad_norm"],
                    clip_bufs["clip_scale"],
                    ("f32", float(self.max_grad_norm)),
                    ("f32", float(beta1)),
                    ("f32", float(beta2)),
                ]
            else:
                args = [
                    gs["step_buf"],
                    gs["b1p"],
                    gs["b2p"],
                    gs["inv_bc1"],
                    gs["inv_bc2"],
                    gs["inv_bc2_next"],
                    ("f32", float(beta1)),
                    ("f32", float(beta2)),
                ]
            tk_nk.launch((1, 1, 1), (1, 1, 1), args, stream=stream)

        def set_lr(self, lr: float) -> None:
            lr_val = float(lr)
            for gi, group in enumerate(self.param_groups):
                group["lr"] = lr_val
                gs = self._group_state.get(gi)
                if gs is not None:
                    gs["lr"].fill_(lr_val)
                    gs["last_lr"] = lr_val

        def grad_norm(self) -> float:
            if self._clip_bufs is None:
                return 0.0
            return float(self._clip_bufs["grad_norm"].item())

        @property
        def step_count(self) -> int:
            gs = self._group_state.get(0)
            return 0 if gs is None else int(gs["step_buf"].item())

        @property
        def state_bytes(self) -> int:
            seen: set[int] = set()
            total = 0

            def _add(t: Any) -> None:
                nonlocal total
                if isinstance(t, torch.Tensor):
                    ptr = int(t.data_ptr())
                    if ptr not in seen:
                        seen.add(ptr)
                        total += int(t.numel()) * int(t.element_size())

            for st in self.state.values():
                for v in st.values():
                    _add(v)
            for gs in self._group_state.values():
                _add(gs.get("raw"))
                _add(gs.get("step_buf"))
            if self._clip_bufs is not None:
                _add(self._clip_bufs.get("raw"))
            return total

        def _get_or_build_mt_buffers(
            self,
            gi: int,
            v3_pairs: list[tuple[torch.Tensor, torch.Tensor]],
            device: torch.device,
        ) -> tuple[torch.Tensor, torch.Tensor, int]:
            key = tuple((int(p.data_ptr()), int(g.data_ptr())) for p, g in v3_pairs)
            cached = self._mt_cache.get(gi)
            if cached is not None and cached[0] == key:
                return cached[1], cached[2], cached[3]
            if _is_capturing():
                raise RuntimeError(
                    "TorchZipSRAdamW: parameter/grad addresses changed during CUDA Graph capture; "
                    "run at least 1 warmup step with fixed grad buffers before capture."
                )
            desc_bytes = bytearray()
            blk_ends: list[int] = []
            cur_blk = 0
            for p, g in v3_pairs:
                st = self._ensure_param_state(p)
                n_blocks = int(st["n_blocks"])
                desc_bytes.extend(
                    struct.pack(
                        "<6Q4I",
                        int(p.data_ptr()),
                        int(g.data_ptr()),
                        int(st["m_q"].data_ptr()),
                        int(st["v_q"].data_ptr()),
                        int(st["s_m"].data_ptr()),
                        int(st["s_v"].data_ptr()),
                        cur_blk,
                        int(p.numel()),
                        int(st["param_id"]),
                        0,
                    )
                )
                cur_blk += n_blocks
                blk_ends.append(cur_blk)
            desc_gpu = torch.from_numpy(np.frombuffer(desc_bytes, dtype=np.uint8).copy()).to(device=device)
            ends_gpu = torch.from_numpy(np.asarray(blk_ends, dtype=np.int32)).to(device=device)
            self._mt_cache[gi] = (key, desc_gpu, ends_gpu, cur_blk)
            return desc_gpu, ends_gpu, cur_blk

        def prepare(self) -> None:
            """Eagerly allocate state buffers and precompile PTX kernels before ``torch.cuda.CUDAGraph`` capture."""
            eff_target = self._resolve_eff_target()
            ag.StaticArenaOptimizer.compile_tick_u32_cubin(eff_target, self.max_grad_norm is not None, self.allow_spill)
            if self.max_grad_norm is not None and len(self.param_groups) > 1:
                ag.StaticArenaOptimizer.compile_tick_u32_cubin(eff_target, False, self.allow_spill)
            for gi, group in enumerate(self.param_groups):
                mt_cnt = 0
                mt_ready_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
                first_dev: torch.device | None = None
                for p in group["params"]:
                    if not p.is_cuda:
                        raise RuntimeError("TorchZipSRAdamW requires CUDA tensors")
                    if p.dtype not in dt_map:
                        raise TypeError(f"TorchZipSRAdamW: unsupported param dtype {p.dtype}")
                    first_dev = p.device
                    self._ensure_clip_bufs(p.device)
                    self._ensure_group_state(gi, group, p.device)
                    self._ensure_param_state(p)
                    dt_p = dt_map[p.dtype]
                    dt_g = dt_map[p.grad.dtype] if (p.grad is not None and p.grad.dtype in dt_map) else dt_p
                    sr_m = self._use_sr_m(p, group)
                    if _is_mt_fast_path(self.kernel_version, self.mode, dt_p, dt_g, sr_m):
                        mt_cnt += 1
                        if p.grad is not None and p.grad.is_contiguous():
                            mt_ready_pairs.append((p, p.grad))
                    eff_pdl = bool(self.use_pdl and _is_v4_fast_path(self.kernel_version, self.mode, dt_p, dt_g, sr_m))
                    kname, cubin, _, _ = compile_zipsr_cubin(
                        eff_target,
                        dt_p,
                        dt_g,
                        self.mode,
                        self.stochastic_rounding,
                        sr_m,
                        self.use_hw_cvt_rs,
                        self.allow_spill,
                        self.kernel_version,
                        eff_pdl,
                    )
                    get_native_kernel(
                        "zipsr_exp",
                        ("zipsr", self.kernel_version, eff_target, dt_p, dt_g, self.mode, self.stochastic_rounding, sr_m, self.use_hw_cvt_rs, eff_pdl),
                        kname,
                        cubin,
                    )
                min_mt = 1 if self.kernel_version == "v4" else 2
                if mt_cnt >= min_mt:
                    if self.kernel_version == "v4":
                        mt_kname, mt_cubin, _, _ = compile_zipsr_v4_mt_cubin(
                            eff_target,
                            self.stochastic_rounding,
                            self.use_hw_cvt_rs,
                            self.allow_spill,
                            use_pdl=self.use_pdl,
                        )
                        get_native_kernel(
                            "zipsr_exp",
                            ("zipsr_v4_mt", eff_target, self.stochastic_rounding, self.use_hw_cvt_rs, self.use_pdl),
                            mt_kname,
                            mt_cubin,
                        )
                    else:
                        mt_kname, mt_cubin, _, _ = compile_zipsr_v3_mt_cubin(
                            eff_target,
                            self.stochastic_rounding,
                            self.use_hw_cvt_rs,
                            self.allow_spill,
                        )
                        get_native_kernel(
                            "zipsr_exp",
                            ("zipsr_v3_mt", eff_target, self.stochastic_rounding, self.use_hw_cvt_rs),
                            mt_kname,
                            mt_cubin,
                        )
                    if first_dev is not None and len(mt_ready_pairs) == mt_cnt:
                        self._get_or_build_mt_buffers(gi, mt_ready_pairs, first_dev)

        def explain(self) -> str:
            n_elems = sum(int(p.numel()) for g in self.param_groups for p in g["params"])
            est = sum(
                max(1, (int(p.numel()) + 127) // 128) * (64 * 2 + 4 * 2)
                for g in self.param_groups
                for p in g["params"]
            )
            used = self.state_bytes or est
            ratio = (n_elems * 12) / max(1, used)
            clip_s = f", max_grad_norm={self.max_grad_norm:g}" if self.max_grad_norm is not None else ""
            return (
                f"TorchZipSRAdamW(mode={self.mode!r}, elems={n_elems:,}, "
                f"stochastic_rounding={self.stochastic_rounding}{clip_s}, "
                f"state_bytes={used:,} B ({used / (1 << 20):.3f} MiB, {ratio:.2f}x smaller than FP32-master AdamW))"
            )

        @torch.no_grad()
        def step(self, closure: Callable[[], Any] | None = None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            eff_target = self._resolve_eff_target()
            active_by_group: list[tuple[int, dict[str, Any], list[tuple[torch.Tensor, torch.Tensor]]]] = []
            all_grads: list[torch.Tensor] = []
            first_ref: torch.Tensor | None = None

            for gi, group in enumerate(self.param_groups):
                pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if not p.is_cuda:
                        raise RuntimeError("TorchZipSRAdamW requires CUDA tensors")
                    if p.dtype not in dt_map:
                        raise TypeError(f"TorchZipSRAdamW: unsupported param dtype {p.dtype}")
                    g = p.grad if p.grad.is_contiguous() else p.grad.contiguous()
                    if g.dtype not in dt_map:
                        raise TypeError(f"TorchZipSRAdamW: unsupported grad dtype {g.dtype}")
                    if not p.is_contiguous():
                        raise ValueError("TorchZipSRAdamW requires contiguous parameters")
                    if first_ref is None:
                        first_ref = p
                    pairs.append((p, g))
                    all_grads.append(g)
                if pairs:
                    active_by_group.append((gi, group, pairs))

            if not active_by_group or first_ref is None:
                return loss

            clip_bufs = self._ensure_clip_bufs(first_ref.device)
            if self.max_grad_norm is not None:
                total_sq = clip_bufs["total_sq"]
                total_sq.zero_()
                for g in all_grads:
                    n_g = torch.linalg.vector_norm(g, dtype=torch.float32)
                    total_sq.add_(n_g * n_g)

            raw_stream = resolve_stream(ref=first_ref, stream=int(torch.cuda.current_stream(first_ref.device).cuda_stream))

            for idx_g, (gi, group, pairs) in enumerate(active_by_group):
                beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
                eps = float(group["eps"])
                wd = float(group["weight_decay"])
                gs = self._ensure_group_state(gi, group, first_ref.device)
                do_clip_tick = (self.max_grad_norm is not None) and (idx_g == 0)
                self._launch_tick_u32(
                    target=eff_target,
                    gs=gs,
                    clip_bufs=clip_bufs,
                    beta1=beta1,
                    beta2=beta2,
                    with_clip=do_clip_tick,
                    stream=raw_stream,
                )

                mt_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
                other_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
                if self.kernel_version in ("v3", "v4") and self.mode == "zipsr":
                    for p, g in pairs:
                        if _is_mt_fast_path(self.kernel_version, self.mode, dt_map[p.dtype], dt_map[g.dtype], self._use_sr_m(p, group)):
                            mt_pairs.append((p, g))
                        else:
                            other_pairs.append((p, g))
                else:
                    other_pairs = pairs

                min_mt = 1 if self.kernel_version == "v4" else 2
                if len(mt_pairs) >= min_mt:
                    desc_gpu, ends_gpu, total_blocks = self._get_or_build_mt_buffers(gi, mt_pairs, first_ref.device)
                    if self.kernel_version == "v4":
                        mt_kname, mt_cubin, _, _ = compile_zipsr_v4_mt_cubin(
                            eff_target,
                            self.stochastic_rounding,
                            self.use_hw_cvt_rs,
                            self.allow_spill,
                            use_pdl=self.use_pdl,
                        )
                        nk_mt = get_native_kernel(
                            "zipsr_exp",
                            ("zipsr_v4_mt", eff_target, self.stochastic_rounding, self.use_hw_cvt_rs, self.use_pdl),
                            mt_kname,
                            mt_cubin,
                        )
                        mt_pdl = self.use_pdl
                    else:
                        mt_kname, mt_cubin, _, _ = compile_zipsr_v3_mt_cubin(
                            eff_target,
                            self.stochastic_rounding,
                            self.use_hw_cvt_rs,
                            self.allow_spill,
                        )
                        nk_mt = get_native_kernel(
                            "zipsr_exp",
                            ("zipsr_v3_mt", eff_target, self.stochastic_rounding, self.use_hw_cvt_rs),
                            mt_kname,
                            mt_cubin,
                        )
                        mt_pdl = False
                    blks_per_cta = 4 * ZIPSR_V3_BLOCKS_PER_WARP
                    grid_x = (total_blocks + blks_per_cta - 1) // blks_per_cta
                    nk_mt.launch(
                        (grid_x, 1, 1),
                        (128, 1, 1),
                        [
                            desc_gpu,
                            ends_gpu,
                            ("u32", len(mt_pairs)),
                            ("u32", total_blocks),
                            gs["lr"],
                            gs["inv_bc1"],
                            gs["inv_bc2"],
                            gs["inv_bc2_next"],
                            clip_bufs["clip_scale"],
                            gs["step_buf"],
                            ("u32", self.seed),
                            ("f32", wd),
                            ("f32", beta1),
                            ("f32", beta2),
                            ("f32", eps),
                        ],
                        stream=raw_stream,
                        pdl=mt_pdl,
                    )
                else:
                    other_pairs = pairs

                for p, g in other_pairs:
                    st = self._ensure_param_state(p)
                    numel = int(p.numel())
                    n_blocks = int(st["n_blocks"])
                    dt_p = dt_map[p.dtype]
                    dt_g = dt_map[g.dtype]
                    sr_m = self._use_sr_m(p, group)
                    eff_pdl = bool(self.use_pdl and _is_v4_fast_path(self.kernel_version, self.mode, dt_p, dt_g, sr_m))
                    kname, cubin, _, _ = compile_zipsr_cubin(
                        eff_target,
                        dt_p,
                        dt_g,
                        self.mode,
                        self.stochastic_rounding,
                        sr_m,
                        self.use_hw_cvt_rs,
                        self.allow_spill,
                        self.kernel_version,
                        eff_pdl,
                    )
                    nk = get_native_kernel(
                        "zipsr_exp",
                        ("zipsr", self.kernel_version, eff_target, dt_p, dt_g, self.mode, self.stochastic_rounding, sr_m, self.use_hw_cvt_rs, eff_pdl),
                        kname,
                        cubin,
                    )
                    blks_per_cta = (
                        4 * ZIPSR_V3_BLOCKS_PER_WARP
                        if _is_mt_fast_path(self.kernel_version, self.mode, dt_p, dt_g, sr_m)
                        else 4
                    )
                    grid_x = (n_blocks + blks_per_cta - 1) // blks_per_cta
                    nk.launch(
                        (grid_x, 1, 1),
                        (128, 1, 1),
                        [
                            p,
                            g,
                            st["m_q"],
                            st["v_q"],
                            st["s_m"],
                            st["s_v"],
                            gs["lr"],
                            gs["inv_bc1"],
                            gs["inv_bc2"],
                            gs["inv_bc2_next"],
                            clip_bufs["clip_scale"],
                            gs["step_buf"],
                            ("u32", numel),
                            ("u32", self.seed),
                            ("u32", int(st["param_id"])),
                            ("f32", wd),
                            ("f32", beta1),
                            ("f32", beta2),
                            ("f32", eps),
                        ],
                        stream=raw_stream,
                        pdl=eff_pdl,
                    )
            return loss

    _TORCH_ZIPSR_CLS = TorchZipSRAdamW
    return TorchZipSRAdamW


def __getattr__(name: str) -> Any:
    if name == "TorchZipSRAdamW":
        cls = _build_torch_zipsr_class()
        globals()["TorchZipSRAdamW"] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CAUTIOUS_COUNT_DESC_BYTES",
    "ZE_EDEN_V_CODEBOOK",
    "ZIPSR_BLOCK_SIZE",
    "ZIPSR_V3_BLOCKS_PER_WARP",
    "ZIPSR_V4_EXT_BLOCKS_PER_WARP",
    "ZIPSR_V_CODEBOOK",
    "TorchZipSRAdamW",
    "ZipSRAdamW",
    "bf16_half_ulp_f32_np",
    "compile_cast_bf16_to_f32_cubin",
    "compile_fp32_master_adamw_mt_cubin",
    "compile_zero_u32_cubin",
    "compile_zipsr_cautious_count_cubin",
    "compile_zipsr_cubin",
    "compile_zipsr_v3_mt_cubin",
    "compile_zipsr_v4_ext_cubin",
    "compile_zipsr_v4_ext_mt_cubin",
    "compile_zipsr_v4_mt_cubin",
    "encode_ulp_kahan_i8_np",
    "fp32_master_step_numpy_param",
    "generate_fp32_master_adamw_mt_ptx",
    "generate_zero_u32_ptx",
    "generate_zipsr_cautious_count_ptx",
    "generate_zipsr_ptx",
    "generate_zipsr_v2_ptx",
    "generate_zipsr_v3_ptx",
    "generate_zipsr_v4_ext_ptx",
    "generate_zipsr_v4_ptx",
    "zipsr_step_numpy_param",
    "zipsr_v4_ext_step_numpy_param",
]
