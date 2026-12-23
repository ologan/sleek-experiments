#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Head-to-head Blackwell benchmark: Sleek PTX ZipSR-AdamW vs. official ``zipsr-adamw==0.2.7``.

Compares Sleek's published pure-PTX ``ZipSRAdamW`` (and an isolated clean-room ``div.rn``-free
Sleek PTX ablation) directly against the official ``zipsr-adamw==0.2.7`` PyPI wheel (Triton v3)
and PyTorch ``torch.optim.AdamW(fused=True, capturable=True)`` on the exact same GPU, driver,
L2-flush budget, and CUDA Graph timing harness.

Benchmarks included:
  1. Sub-ULP BF16-SR unbiasedness & 4-bit state sanity gate on 2D ``(128, 128)`` BF16 weights
     (50 steps @ lr=1e-3, wd=0.0, expected mean 0.9500 vs. BF16-RTN freeze at 1.0000).
  2. Single-tensor L2-flushed CUDA Graph throughput & effective bandwidth at the exact published
     blog shapes:
       - ``16.78M`` (``4096 x 4096``, constant init matching blog post)
       - ``67.11M`` (``8192 x 8192``, constant init matching blog post)
       - ``67.11M_rand`` (``8192 x 8192``, realistic N(0, 0.02) weights & N(0, 1e-2) grads)
  3. Multi-tensor 2D LLM trunk (``64 x (1024, 1024) = 67.11M`` BF16 params) in BOTH CUDA Graph
     (``capturable=True``) and Eager step modes (exercising ``zipsr-adamw``'s bucketed
     multi-tensor Triton launcher).
  4. Pure-CPU PTX instruction breakdown & 0 B spill audit for Sleek's own baseline vs.
     clean-room ``nodiv`` experimental kernel.

Usage (local RTX 5070 Ti under sleek-ref + isolated zipsr-027-overlay):
  PYTHONPATH=/data/agent/sleek/venvs/zipsr-027-overlay \\
    /data/agent/sleek/venvs/sleek-ref/bin/python bench_vs_official_027.py \\
    --output results_vs_official_027_rtx5070ti.json
"""
from __future__ import annotations

import argparse
import collections
import functools
import importlib.util
import inspect
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- Safe Dual-Import (Zero Shadowing)


def _import_official_zipsr() -> Any:
    """Import the official PyPI ``zipsr-adamw==0.2.7`` wheel without local ``zipsr_adamw.py`` shadowing."""
    here_resolved = HERE.resolve()
    cwd_resolved = Path.cwd().resolve()
    cleaned: list[str] = []
    for entry in sys.path:
        if entry == "" and cwd_resolved == here_resolved:
            continue
        try:
            if entry and Path(entry).resolve() == here_resolved:
                continue
        except OSError:
            pass
        cleaned.append(entry)
    sys.path[:] = cleaned

    if "zipsr_adamw" in sys.modules:
        existing_file = getattr(sys.modules["zipsr_adamw"], "__file__", "") or ""
        if existing_file and Path(existing_file).resolve().parent == here_resolved:
            del sys.modules["zipsr_adamw"]

    import zipsr_adamw as official

    pkg_file = Path(official.__file__).resolve()
    if pkg_file.parent == here_resolved:
        raise RuntimeError(f"Shadowed official zipsr_adamw wheel with local file: {pkg_file}")
    ver = str(getattr(official, "__version__", "unknown"))
    if ver != "0.2.7":
        raise RuntimeError(f"Expected official zipsr-adamw==0.2.7, got {ver!r} at {pkg_file}")
    return official


def _load_local_sleek_zipsr() -> Any:
    """Load local standalone Sleek ``zipsr_adamw.py`` under alias ``sleek_zipsr_exp``."""
    mod_name = "sleek_zipsr_exp"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    local_py = HERE / "zipsr_adamw.py"
    spec = importlib.util.spec_from_file_location(mod_name, local_py)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Could not load local Sleek ZipSR module at {local_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- Clean-Room Experimental No-Div Sleek PTX


def _count_ptx_ops(ptx: str) -> dict[str, int]:
    ops = collections.Counter(m.group(1) for m in re.finditer(r"^\s+([a-z0-9_.]+)[\s;]", ptx, re.MULTILINE))
    return {
        "total_lines": len(ptx.splitlines()),
        "div_rn_f32": int(ops["div.rn.f32"]),
        "sqrt_rn_f32": int(ops["sqrt.rn.f32"]),
        "sqrt_approx_f32": int(ops["sqrt.approx.f32"] + ops["sqrt.approx.ftz.f32"]),
        "rcp_approx_f32": int(ops["rcp.approx.f32"] + ops["rcp.approx.ftz.f32"]),
        "selp_f32": int(ops["selp.f32"]),
        "selp_u32": int(ops["selp.u32"]),
        "setp_total": int(sum(v for k, v in ops.items() if k.startswith("setp."))),
        "shfl_idx": int(ops["shfl.sync.idx.b32"]),
        "fma_rn_f32": int(ops["fma.rn.f32"]),
        "mul_f32": int(ops["mul.f32"]),
        "f32x2_ops": int(ops["fma.rn.f32x2"] + ops["mul.rn.f32x2"] + ops["add.rn.f32x2"] + ops["sub.rn.f32x2"]),
        "redux_sync": int(ops["redux.sync.max.u32"]),
        "pdl_ops": int(ops["griddepcontrol.wait"] + ops["griddepcontrol.launch_dependents"]),
    }


def generate_zipsr_nodiv_exp_ptx(
    *,
    target: str,
    dt_p: str = "bfloat16",
    dt_g: str = "bfloat16",
    stochastic_rounding: bool = True,
    use_hw_cvt_rs: bool | None = None,
) -> tuple[str, str]:
    """Clean-room experimental Sleek PTX for 4-bit ZipSR-AdamW with zero ``div.rn`` and zero ``sqrt.rn``.

    Applies textbook algebraic simplifications to Sleek's own baseline PTX:
      1. Computes ``s_k = sqrt.approx.f32(v_k)`` once per element and reuses it across both
         the AdamW preconditioner and ZIP-SR quantization (eliminating 10 of 16 sqrts per thread).
      2. Replaces inner-loop ``div.rn.f32`` with ``rcp.approx.ftz.f32`` + ``mul.f32`` for the
         AdamW step, and replaces the ZIP-SR probability division ``u_rand >= num / den`` with
         the algebraically equivalent division-free cross-multiply ``u_rand * den >= num``.
      3. Brackets ``sqrt(v_k) / sqrt(sv_new)`` directly against the compile-time square-root
         codebook ``sqrt(ZIPSR_V_CODEBOOK)``, eliminating per-element ``sqrt(v_lo)`` / ``sqrt(v_hi)``.
    """
    import sleek.quant as sq

    sleek_zipsr = _load_local_sleek_zipsr()
    v_cb = sleek_zipsr.ZIPSR_V_CODEBOOK
    sqrt_v_cb = tuple(math.sqrt(float(x)) for x in v_cb)

    hw_rs = sq.supports_hw_bf16_sr(target) if use_hw_cvt_rs is None else bool(use_hw_cvt_rs)
    if hw_rs and not sq.supports_hw_bf16_sr(target):
        hw_rs = False

    kname = f"sleek_zipsr_nodiv_exp_{dt_p}_{dt_g}_srw{int(stochastic_rounding)}_hw{int(hw_rs)}"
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
        "    .param .u32 p_seed,",
        "    .param .u32 p_param_id,",
        "    .param .f32 p_wd,",
        "    .param .f32 p_b1,",
        "    .param .f32 p_b2,",
        "    .param .f32 p_eps",
        ") {",
        "    .reg .pred %p_valid<4>, %p_cb, %p_b0, %p_b1, %p_b2, %p_b3, %p_fin, %p_up, %p_pos, %p_spos, %p_l0;",
        "    .reg .b16 %tmp_h0, %sr_u16, %rn_u16, %mq_u16, %vq_u16;",
        "    .reg .u32 %r_tid, %r_ctaid, %lane, %warp_local, %blk_id, %base, %numel, %seed, %pid, %step;",
        "    .reg .u32 %idx<4>, %mq_raw, %vq_raw, %mq_pack, %vq_pack, %nib, %q_idx;",
        "    .reg .u32 %tmp_u<4>, %rng_u0;",
        "    .reg .b32 %rs_d, %rs_r;",
        "    .reg .u64 %rd_p, %rd_g, %rd_mq, %rd_vq, %rd_sm, %rd_sv, %rd_sc, %tmp_rd0;",
        "    .reg .f32 %lr, %inv_bc1, %inv_bc2, %inv_bc2_n, %s_inv_bc2, %s_inv_bc2_n;",
        "    .reg .f32 %clip_s, %wd, %b1, %b2, %one_m_b1, %one_m_b2, %eps, %decay;",
        "    .reg .f32 %sm_old, %sv_old, %sm_new, %sv_new, %s_max, %inv_sm, %inv_s_max, %s_scale_n;",
        "    .reg .f32 %m<4>, %s<4>, %am_lane, %as_lane, %shfl_v;",
        "    .reg .f32 %pval, %gval, %m_old, %v_old, %v_tmp, %m_hat, %denom, %upd, %p_new;",
        "    .reg .f32 %u_norm, %q_lo, %q_hi, %psi_lo, %psi_hi, %psi_v, %u_rand;",
        "    .reg .f32 %tmp_f<4>, %cb_l0_<8>, %cb_l1_<4>, %cb_l2_<2>;",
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
        "    ld.param.u32 %seed, [p_seed];",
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
        "",
        "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
        "    add.u64 %tmp_rd0, %rd_sm, %tmp_rd0;",
        "    ld.global.f32 %sm_old, [%tmp_rd0];",
        "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
        "    add.u64 %tmp_rd0, %rd_sv, %tmp_rd0;",
        "    ld.global.f32 %sv_old, [%tmp_rd0];",
        "",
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
        "    mov.f32 %as_lane, 0f00000000;",
    ]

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
                "    mul.f32 %v_tmp, %b2, %v_old;",
                "    fma.rn.f32 %v_tmp, %one_m_b2, %tmp_f0, %v_tmp;",
                "    max.f32 %v_tmp, %v_tmp, 0f00000000;",
                f"    sqrt.approx.f32 %s{k}, %v_tmp;",
                f"    mul.f32 %m_hat, %m{k}, %inv_bc1;",
                f"    fma.rn.f32 %denom, %s{k}, %s_inv_bc2, %eps;",
                "    rcp.approx.ftz.f32 %tmp_f0, %denom;",
                "    mul.f32 %upd, %m_hat, %tmp_f0;",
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
                f"    selp.f32 %tmp_f1, %s{k}, 0f00000000, %p_valid{k};",
                "    max.f32 %as_lane, %as_lane, %tmp_f1;",
            ]
        )

    lines.extend(
        [
            "",
            "    // Warp-wide max reduction for 128-element block scales (|m| and sqrt(v))",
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
            "    setp.gt.f32 %p_pos, %sm_new, 0f04000000;",
            "    max.f32 %tmp_f1, %sm_new, 0f04000000;",
            "    rcp.approx.f32 %tmp_f0, %tmp_f1;",
            "    selp.f32 %inv_sm, %tmp_f0, 0f00000000, %p_pos;",
            "    setp.gt.f32 %p_spos, %s_max, 0f04000000;",
            "    max.f32 %tmp_f1, %s_max, 0f04000000;",
            "    rcp.approx.f32 %tmp_f0, %tmp_f1;",
            "    selp.f32 %inv_s_max, %tmp_f0, 0f00000000, %p_spos;",
            "    mul.f32 %s_scale_n, %s_max, %s_inv_bc2_n;",
            "",
            "    mov.u32 %mq_pack, 0;",
            "    mov.u32 %vq_pack, 0;",
        ]
    )

    for k in range(4):
        lines.append(f"    // --- Quantize m[{k}] (NF4) ---")
        lines.append(f"    mul.f32 %u_norm, %m{k}, %inv_sm;")
        sq.emit_ptx_bracket16(lines, sq.NF4_CODEBOOK, "%u_norm", "%q_idx", "%q_lo", "%q_hi")
        lines.extend(
            [
                "    add.f32 %tmp_f1, %q_lo, %q_hi;",
                "    mul.f32 %tmp_f1, %tmp_f1, 0f3F000000;",
                "    setp.ge.f32 %p_up, %u_norm, %tmp_f1;",
                "    add.u32 %tmp_u0, %q_idx, 1;",
                "    selp.u32 %q_idx, %tmp_u0, %q_idx, %p_up;",
                "    setp.gt.f32 %p_pos, %sm_new, 0f04000000;",
                "    selp.u32 %q_idx, %q_idx, 7, %p_pos;",
                f"    selp.u32 %q_idx, %q_idx, 7, %p_valid{k};",
                f"    shl.b32 %tmp_u0, %q_idx, {4 * k};",
                "    or.b32 %mq_pack, %mq_pack, %tmp_u0;",
            ]
        )

        lines.append(f"    // --- Quantize v[{k}] (division-free cross-multiply ZIP-SR) ---")
        lines.append(f"    mul.f32 %u_norm, %s{k}, %inv_s_max;")
        sq.emit_ptx_bracket16(lines, sqrt_v_cb, "%u_norm", "%q_idx", "%q_lo", "%q_hi")
        sq.emit_ptx_lowbias32(lines, "%rng_u0", "%seed", "%step", "%pid", f"%idx{k}", "0x9E3779B9")
        lines.extend(
            [
                "    shr.u32 %tmp_u0, %rng_u0, 8;",
                "    cvt.rn.f32.u32 %u_rand, %tmp_u0;",
                "    mul.f32 %u_rand, %u_rand, 0f33800000;",
                "    fma.rn.f32 %psi_lo, %s_scale_n, %q_lo, %eps;",
                "    fma.rn.f32 %psi_hi, %s_scale_n, %q_hi, %eps;",
                f"    fma.rn.f32 %psi_v, %s{k}, %s_inv_bc2_n, %eps;",
                "    sub.f32 %tmp_f1, %psi_hi, %psi_v;",
                "    mul.f32 %tmp_f1, %psi_lo, %tmp_f1;",
                "    sub.f32 %tmp_f2, %psi_hi, %psi_lo;",
                "    mul.f32 %tmp_f2, %psi_v, %tmp_f2;",
                "    setp.gt.f32 %p_pos, %tmp_f2, 0f00000000;",
                "    mul.f32 %tmp_f3, %u_rand, %tmp_f2;",
                "    setp.ge.f32 %p_up, %tmp_f3, %tmp_f1;",
                "    and.pred %p_up, %p_up, %p_pos;",
                "    add.u32 %tmp_u0, %q_idx, 1;",
                "    selp.u32 %q_idx, %tmp_u0, %q_idx, %p_up;",
                "    selp.u32 %q_idx, %q_idx, 0, %p_spos;",
                f"    selp.u32 %q_idx, %q_idx, 0, %p_valid{k};",
                f"    shl.b32 %tmp_u0, %q_idx, {4 * k};",
                "    or.b32 %vq_pack, %vq_pack, %tmp_u0;",
            ]
        )

    lines.extend(
        [
            "",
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


@functools.lru_cache(maxsize=32)
def compile_zipsr_nodiv_exp_cubin(
    target: str,
    dt_p: str = "bfloat16",
    dt_g: str = "bfloat16",
    stochastic_rounding: bool = True,
    use_hw_cvt_rs: bool | None = None,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    import sleek

    kname, ptx = generate_zipsr_nodiv_exp_ptx(
        target=target,
        dt_p=dt_p,
        dt_g=dt_g,
        stochastic_rounding=stochastic_rounding,
        use_hw_cvt_rs=use_hw_cvt_rs,
    )
    cubin, stats = sleek.compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill)
    return kname, cubin, stats, ptx


def _make_nodiv_exp_optimizer(
    params: dict[str, Any],
    *,
    lr: float = 1e-3,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    stochastic_rounding: bool = True,
    seed: int = 0,
    use_hw_cvt_rs: bool | None = None,
    target: str | None = None,
    allow_spill: bool = False,
) -> Any:
    """Instantiate Sleek's experimental ``div.rn``-free ZipSR-AdamW ablation optimizer."""
    from sleek.ptx import get_native_kernel

    sleek_zipsr = _load_local_sleek_zipsr()

    class _ZipSRNoDivExpAdamW(sleek_zipsr.ZipSRAdamW):
        def prepare(self, grads: dict[str, Any]) -> None:
            if self.is_numpy:
                return
            gkey = tuple(int(grads[nm].data_ptr()) for nm in self.param_names)
            if gkey == self._bound_key and self._bound_tick is not None:
                return
            clip_ops = self._build_clip_ops(grads, target=self.target)
            self._bound_tick = self._build_tick_u32_callable(target=self.target)
            updates = []
            for nm in self.param_names:
                p = self.params[nm]
                g = grads[nm]
                dt_p = str(p.dtype.name)
                dt_g = str(g.dtype.name)
                kname, cubin, _, _ = compile_zipsr_nodiv_exp_cubin(
                    self.target,
                    dt_p,
                    dt_g,
                    self.stochastic_rounding,
                    self.use_hw_cvt_rs,
                    self.allow_spill,
                )
                nk = get_native_kernel(
                    "zipsr_nodiv_exp",
                    ("zipsr_nodiv", self.target, dt_p, dt_g, self.stochastic_rounding, self.use_hw_cvt_rs),
                    kname,
                    cubin,
                )
                numel = int(p.numel())
                n_blocks = self._n_blocks[nm]
                grid_x = (n_blocks + 3) // 4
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
                    ("u32", self.seed),
                    ("u32", self._param_ids[nm]),
                    ("f32", self.weight_decay),
                    ("f32", self.beta1),
                    ("f32", self.beta2),
                    ("f32", self.eps),
                ]
                updates.append((nk, (grid_x, 1, 1), (128, 1, 1), args, False))
            self._bound_clip_ops = clip_ops
            self._bound_updates = updates
            self._bound_key = gkey

    return _ZipSRNoDivExpAdamW(
        params,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        mode="zipsr",
        stochastic_rounding=stochastic_rounding,
        seed=seed,
        use_hw_cvt_rs=use_hw_cvt_rs,
        target=target,
        allow_spill=allow_spill,
    )


# --------------------------------------------------------------------------- Helpers


def _to_sleek_bf16(arr: np.ndarray) -> Any:
    import sleek
    from sleek.quant import f32_to_bf16_u16

    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).view(*arr.shape)


def _from_sleek_bf16(t: Any) -> np.ndarray:
    import sleek
    from sleek.quant import bf16_u16_to_f32

    return bf16_u16_to_f32(t.view(sleek.uint16).cpu().numpy())


def _torch_opt_state_bytes(opt: Any) -> int:
    """Exact deduplicated GPU byte count of optimizer state tensors (handles nested dicts/subclasses)."""
    import torch

    if hasattr(opt, "state_bytes") and isinstance(opt.state_bytes, int):
        return int(opt.state_bytes)

    seen: set[int] = set()
    total = 0

    def _walk(obj: Any) -> None:
        nonlocal total
        if isinstance(obj, torch.Tensor):
            try:
                ptr = int(obj.data_ptr())
                nbytes = int(obj.numel()) * int(obj.element_size())
            except (RuntimeError, ValueError):
                return
            if ptr not in seen:
                seen.add(ptr)
                total += nbytes
            return
        if isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _walk(v)

    for sd in getattr(opt, "state", {}).values():
        _walk(sd)
    return total


def _time_sleek_graph(opt: Any, grads: dict[str, Any], *, label: str, flush_l2_mb: int, warmup: int = 5, reps: int = 25) -> dict[str, Any]:
    import sleek

    opt.prepare(grads)
    rep = sleek.cuda.time_graph(
        lambda: opt.step(grads),
        warmup=warmup,
        reps=reps,
        graph_iters=1,
        flush_l2_mb=flush_l2_mb,
        label=label,
    )
    return {
        "median_us": round(float(rep.median_us), 2),
        "min_us": round(float(rep.min_us), 2),
        "p95_us": round(float(rep.p95_us), 2),
    }


def _time_sleek_eager(opt: Any, grads: dict[str, Any], *, flush_l2_mb: int, warmup: int = 5, reps: int = 25) -> dict[str, Any]:
    import sleek
    import torch

    opt.prepare(grads)
    flush_buf = torch.empty((flush_l2_mb * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda")
    for _ in range(warmup):
        flush_buf.zero_()
        opt.step(grads)
    sleek.cuda.synchronize()
    torch.cuda.synchronize()

    gpu_us: list[float] = []
    wall_us: list[float] = []
    for _ in range(reps):
        flush_buf.zero_()
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        e0.record()
        opt.step(grads)
        e1.record()
        e1.synchronize()
        wall_us.append((time.perf_counter() - t0) * 1e6)
        gpu_us.append(float(e0.elapsed_time(e1)) * 1000.0)
    g_arr = np.asarray(gpu_us, dtype=np.float64)
    w_arr = np.asarray(wall_us, dtype=np.float64)
    return {
        "median_us": round(float(np.median(g_arr)), 2),
        "min_us": round(float(np.min(g_arr)), 2),
        "p95_us": round(float(np.percentile(g_arr, 95)), 2),
        "wall_median_us": round(float(np.median(w_arr)), 2),
    }


def _time_torch_graph(
    fn: Any,
    *,
    flush_l2_mb: int,
    pre_capture_steps: int = 3,
    warmup: int = 5,
    reps: int = 25,
) -> dict[str, Any]:
    """Capture ``fn()`` in a CUDA Graph after eager Triton/state warmup, then time L2-flushed replays."""
    import torch

    flush_buf = torch.empty((flush_l2_mb * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda")
    t_warm0 = time.perf_counter()
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        for _ in range(pre_capture_steps):
            fn()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()
    warmup_jit_s = time.perf_counter() - t_warm0

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cap_stream):
        fn()
    for _ in range(warmup):
        flush_buf.zero_()
        g.replay()
    torch.cuda.synchronize()

    times_us: list[float] = []
    for _ in range(reps):
        flush_buf.zero_()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        times_us.append(float(e0.elapsed_time(e1)) * 1000.0)
    arr = np.asarray(times_us, dtype=np.float64)
    return {
        "median_us": round(float(np.median(arr)), 2),
        "min_us": round(float(np.min(arr)), 2),
        "p95_us": round(float(np.percentile(arr, 95)), 2),
        "pre_capture_warmup_s": round(warmup_jit_s, 3),
    }


def _time_torch_eager(
    fn: Any,
    *,
    flush_l2_mb: int,
    warmup: int = 5,
    reps: int = 25,
) -> dict[str, Any]:
    """Time eager ``fn()`` calls with L2 flush before every trial (GPU event + wall time)."""
    import torch

    flush_buf = torch.empty((flush_l2_mb * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda")
    t_warm0 = time.perf_counter()
    for _ in range(warmup):
        flush_buf.zero_()
        fn()
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t_warm0

    gpu_us: list[float] = []
    wall_us: list[float] = []
    for _ in range(reps):
        flush_buf.zero_()
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        wall_us.append((time.perf_counter() - t0) * 1e6)
        gpu_us.append(float(e0.elapsed_time(e1)) * 1000.0)
    g_arr = np.asarray(gpu_us, dtype=np.float64)
    w_arr = np.asarray(wall_us, dtype=np.float64)
    return {
        "median_us": round(float(np.median(g_arr)), 2),
        "min_us": round(float(np.min(g_arr)), 2),
        "p95_us": round(float(np.percentile(g_arr, 95)), 2),
        "wall_median_us": round(float(np.median(w_arr)), 2),
        "warmup_s": round(warmup_s, 3),
    }


# --------------------------------------------------------------------------- CPU Audit


def run_cpu_audit(*, targets: tuple[str, ...] = ("sm_120a", "sm_100a", "sm_100f")) -> dict[str, Any]:
    """Pure-CPU compile & 0 B spill audit comparing Sleek v1 baseline, nodiv ablation, and v2."""
    sleek_zipsr = _load_local_sleek_zipsr()
    out: dict[str, Any] = {}
    for tgt in targets:
        _, _, st_base, ptx_base = sleek_zipsr.compile_zipsr_cubin(
            tgt, "bfloat16", "bfloat16", "zipsr", True, False, None, False, "v1"
        )
        assert st_base["stack_bytes"] == 0 and st_base["spill_stores"] == 0 and st_base["spill_loads"] == 0
        _, _, st_ed, ptx_ed = sleek_zipsr.compile_zipsr_cubin(
            tgt, "bfloat16", "bfloat16", "ze_eden", True, False, None, False, "v1"
        )
        assert st_ed["stack_bytes"] == 0 and st_ed["spill_stores"] == 0 and st_ed["spill_loads"] == 0
        _, _, st_nd, ptx_nd = compile_zipsr_nodiv_exp_cubin(tgt, "bfloat16", "bfloat16", True)
        assert st_nd["stack_bytes"] == 0 and st_nd["spill_stores"] == 0 and st_nd["spill_loads"] == 0
        _, _, st_v2, ptx_v2 = sleek_zipsr.compile_zipsr_cubin(
            tgt, "bfloat16", "bfloat16", "zipsr", True, False, None, False, "v2"
        )
        assert st_v2["stack_bytes"] == 0 and st_v2["spill_stores"] == 0 and st_v2["spill_loads"] == 0
        _, _, st_v3, ptx_v3 = sleek_zipsr.compile_zipsr_cubin(
            tgt, "bfloat16", "bfloat16", "zipsr", True, False, None, False, "v3"
        )
        assert st_v3["stack_bytes"] == 0 and st_v3["spill_stores"] == 0 and st_v3["spill_loads"] == 0
        _, _, st_v3_mt, ptx_v3_mt = sleek_zipsr.compile_zipsr_v3_mt_cubin(tgt, True, None, False)
        assert st_v3_mt["stack_bytes"] == 0 and st_v3_mt["spill_stores"] == 0 and st_v3_mt["spill_loads"] == 0
        _, _, st_v4, ptx_v4 = sleek_zipsr.compile_zipsr_cubin(
            tgt, "bfloat16", "bfloat16", "zipsr", True, False, None, False, "v4", True
        )
        assert st_v4["stack_bytes"] == 0 and st_v4["spill_stores"] == 0 and st_v4["spill_loads"] == 0
        _, _, st_v4_mt, ptx_v4_mt = sleek_zipsr.compile_zipsr_v4_mt_cubin(tgt, True, None, False, use_pdl=True)
        assert st_v4_mt["stack_bytes"] == 0 and st_v4_mt["spill_stores"] == 0 and st_v4_mt["spill_loads"] == 0
        ops_base = _count_ptx_ops(ptx_base)
        ops_ed = _count_ptx_ops(ptx_ed)
        ops_nd = _count_ptx_ops(ptx_nd)
        ops_v2 = _count_ptx_ops(ptx_v2)
        ops_v3 = _count_ptx_ops(ptx_v3)
        ops_v3_mt = _count_ptx_ops(ptx_v3_mt)
        ops_v4 = _count_ptx_ops(ptx_v4)
        ops_v4_mt = _count_ptx_ops(ptx_v4_mt)
        assert ops_nd["div_rn_f32"] == 0 and ops_nd["sqrt_rn_f32"] == 0
        assert ops_v2["div_rn_f32"] == 0 and ops_v2["sqrt_rn_f32"] == 0
        assert ops_v3["div_rn_f32"] == 0 and ops_v3["sqrt_rn_f32"] == 0
        assert ops_v3_mt["div_rn_f32"] == 0 and ops_v3_mt["sqrt_rn_f32"] == 0
        assert ops_v4["div_rn_f32"] == 0 and ops_v4["sqrt_rn_f32"] == 0
        assert ops_v4_mt["div_rn_f32"] == 0 and ops_v4_mt["sqrt_rn_f32"] == 0
        out[tgt] = {
            "sleek_zipsr_baseline": {"regs": int(st_base["regs"]), "stack_bytes": 0, **ops_base},
            "sleek_ze_eden_baseline": {"regs": int(st_ed["regs"]), "stack_bytes": 0, **ops_ed},
            "sleek_zipsr_nodiv_exp": {"regs": int(st_nd["regs"]), "stack_bytes": 0, **ops_nd},
            "sleek_zipsr_v2": {"regs": int(st_v2["regs"]), "stack_bytes": 0, **ops_v2},
            "sleek_zipsr_v3": {"regs": int(st_v3["regs"]), "stack_bytes": 0, **ops_v3},
            "sleek_zipsr_v3_mt": {"regs": int(st_v3_mt["regs"]), "stack_bytes": 0, **ops_v3_mt},
            "sleek_zipsr_v4": {"regs": int(st_v4["regs"]), "stack_bytes": 0, **ops_v4},
            "sleek_zipsr_v4_mt": {"regs": int(st_v4_mt["regs"]), "stack_bytes": 0, **ops_v4_mt},
        }
        print(
            f"  [PTX AUDIT {tgt:7s}] v1: {st_base['regs']}r/0B | v2: {st_v2['regs']}r/0B | "
            f"v3: {st_v3['regs']}r/0B | v4: {st_v4['regs']}r/0B (f32x2={ops_v4['f32x2_ops']}, redux={ops_v4['redux_sync']}) | "
            f"v4_mt: {st_v4_mt['regs']}r/0B"
        )
    return out


# --------------------------------------------------------------------------- Main GPU Benchmark Runner


def run_head_to_head(
    *,
    include_nodiv_exp: bool = True,
    hw_target: str | None = None,
    sw_target: str | None = None,
    aot_target: str | None = None,
    flush_l2_mb: int | None = None,
    warmup: int = 5,
    reps: int = 25,
) -> dict[str, Any]:
    """Run full verified head-to-head suite on the active CUDA GPU (RTX 5070 Ti or B200)."""
    official = _import_official_zipsr()
    sleek_zipsr = _load_local_sleek_zipsr()

    import sleek
    import sleek.autograd as ag
    import torch
    import triton

    t0_all = time.perf_counter()
    props = sleek.cuda.get_device_properties()
    drv = sleek.cuda.driver_version()
    cap = (int(props.major), int(props.minor))

    is_datacenter = cap in ((10, 0), (10, 3))
    if hw_target is None:
        hw_target = f"sm_{cap[0]}{cap[1]}a"
    if sw_target is None:
        sw_target = f"sm_{cap[0]}{cap[1]}f" if is_datacenter else hw_target
    if aot_target is None:
        aot_target = "sm_100f" if is_datacenter else hw_target
    if flush_l2_mb is None:
        flush_l2_mb = 128 if is_datacenter else 64

    print(
        f"GPU: {props.name} (sm_{cap[0]}{cap[1]}, {props.total_memory / (1 << 30):.2f} GiB, "
        f"driver {drv[0]}.{drv[1]}) | torch={torch.__version__} triton={triton.__version__} "
        f"sleek={sleek.__version__} zipsr-adamw={official.__version__}"
    )
    print(f"Targets: hw={hw_target} sw={sw_target} aot={aot_target} | flush_l2_mb={flush_l2_mb}")

    # Inspect public constructor defaults (runtime introspection only; zero source reading)
    _probe_p = torch.full((128, 128), 0.5, dtype=torch.bfloat16, requires_grad=True)
    _probe_opt = official.ZipSRAdamW([_probe_p], warn_untagged_params=False)
    official_defaults = {
        "version": str(official.__version__),
        "mode": getattr(_probe_opt, "mode", None),
        "use_cautious": getattr(_probe_opt, "use_cautious", None),
        "use_triton": getattr(_probe_opt, "use_triton", None),
        "triton_kernel_version": getattr(_probe_opt, "triton_kernel_version", None),
        "block_size": getattr(_probe_opt, "block_size", None),
        "capturable": getattr(_probe_opt, "capturable", None),
        "signature_params": list(inspect.signature(official.ZipSRAdamW.__init__).parameters.keys()),
    }
    del _probe_opt, _probe_p

    # ------------------------------------------------------------------ 1. Sub-ULP BF16-SR & 4-bit State Gate
    print("\n=== 1. Sub-ULP BF16-SR Unbiasedness & 4-Bit State Gate (2D 128x128, 50 steps @ lr=1e-3) ===")
    shape_sr = (128, 128)
    n_sr = 128 * 128
    steps_sr = 50
    lr_sr = 1e-3  # BF16 ULP at 1.0 is 7.8125e-3 (7.8x larger than step!)
    expected_mean = 1.0 - steps_sr * lr_sr  # 0.9500
    w0_np = np.ones(shape_sr, dtype=np.float32)
    g1_np = np.ones(shape_sr, dtype=np.float32)

    g_sleek_sr = _to_sleek_bf16(g1_np)
    sr_sleek_specs: list[tuple[str, Any]] = [
        (
            "sleek_bf16_rtn",
            lambda w: ag.AdamW({"w": w}, lr=lr_sr, weight_decay=0.0, master_weights=False, stochastic_rounding=False, target=aot_target),
        ),
        (
            "sleek_zipsr_baseline_hw",
            lambda w: sleek_zipsr.ZipSRAdamW(
                {"w": w}, lr=lr_sr, weight_decay=0.0, mode="zipsr", stochastic_rounding=True, target=hw_target, seed=17, kernel_version="v1"
            ),
        ),
        (
            "sleek_zipsr_v2_hw",
            lambda w: sleek_zipsr.ZipSRAdamW(
                {"w": w}, lr=lr_sr, weight_decay=0.0, mode="zipsr", stochastic_rounding=True, target=hw_target, seed=17, kernel_version="v2"
            ),
        ),
        (
            "sleek_zipsr_v3_hw",
            lambda w: sleek_zipsr.ZipSRAdamW(
                {"w": w}, lr=lr_sr, weight_decay=0.0, mode="zipsr", stochastic_rounding=True, target=hw_target, seed=17, kernel_version="v3"
            ),
        ),
        (
            "sleek_zipsr_v4_hw",
            lambda w: sleek_zipsr.ZipSRAdamW(
                {"w": w}, lr=lr_sr, weight_decay=0.0, mode="zipsr", stochastic_rounding=True, target=hw_target, seed=17, kernel_version="v4", use_pdl=True
            ),
        ),
    ]
    if is_datacenter:
        sr_sleek_specs.extend(
            [
                (
                    "sleek_zipsr_baseline_sw",
                    lambda w: sleek_zipsr.ZipSRAdamW(
                        {"w": w},
                        lr=lr_sr,
                        weight_decay=0.0,
                        mode="zipsr",
                        stochastic_rounding=True,
                        target=sw_target,
                        use_hw_cvt_rs=False,
                        seed=17,
                        kernel_version="v1",
                    ),
                ),
                (
                    "sleek_zipsr_v2_sw",
                    lambda w: sleek_zipsr.ZipSRAdamW(
                        {"w": w},
                        lr=lr_sr,
                        weight_decay=0.0,
                        mode="zipsr",
                        stochastic_rounding=True,
                        target=sw_target,
                        use_hw_cvt_rs=False,
                        seed=17,
                        kernel_version="v2",
                    ),
                ),
                (
                    "sleek_zipsr_v3_sw",
                    lambda w: sleek_zipsr.ZipSRAdamW(
                        {"w": w},
                        lr=lr_sr,
                        weight_decay=0.0,
                        mode="zipsr",
                        stochastic_rounding=True,
                        target=sw_target,
                        use_hw_cvt_rs=False,
                        seed=17,
                        kernel_version="v3",
                    ),
                ),
                (
                    "sleek_zipsr_v4_sw",
                    lambda w: sleek_zipsr.ZipSRAdamW(
                        {"w": w},
                        lr=lr_sr,
                        weight_decay=0.0,
                        mode="zipsr",
                        stochastic_rounding=True,
                        target=sw_target,
                        use_hw_cvt_rs=False,
                        seed=17,
                        kernel_version="v4",
                        use_pdl=True,
                    ),
                ),
            ]
        )
    if include_nodiv_exp:
        sr_sleek_specs.append(
            (
                "sleek_zipsr_nodiv_exp",
                lambda w: _make_nodiv_exp_optimizer(
                    {"w": w}, lr=lr_sr, weight_decay=0.0, stochastic_rounding=True, target=hw_target, seed=17
                ),
            )
        )

    sr_results: dict[str, Any] = {"steps": steps_sr, "lr": lr_sr, "shape": list(shape_sr), "expected_mean": expected_mean, "variants": {}}
    for vname, make_opt in sr_sleek_specs:
        w_s = _to_sleek_bf16(w0_np)
        opt = make_opt(w_s)
        for _ in range(steps_sr):
            opt.step({"w": g_sleek_sr})
        sleek.cuda.synchronize()
        mean_val = float(np.mean(_from_sleek_bf16(w_s)))
        st_bpp = round(opt.state_bytes / n_sr, 4)
        sr_results["variants"][vname] = {"final_mean": round(mean_val, 5), "state_bytes_per_param": st_bpp}
        print(f"  {vname:28s}: mean={mean_val:.5f} (expected {expected_mean:.4f}) | state={st_bpp:.4f} B/p")
        del opt, w_s
    del g_sleek_sr
    sleek.cuda.empty_cache()

    g_torch_sr = torch.ones(shape_sr, dtype=torch.bfloat16, device="cuda")
    sr_torch_specs: list[tuple[str, Any]] = [
        (
            "torch_fused_bf16_rtn",
            lambda p: torch.optim.AdamW([p], lr=lr_sr, weight_decay=0.0, fused=True, capturable=True),
        ),
        (
            "official_zipsr_027_sr_adamw",
            lambda p: official.ZipSRAdamW(
                [p], lr=lr_sr, weight_decay=0.0, mode="bf16_sr_noeco", use_cautious=False, capturable=True, warn_untagged_params=False
            ),
        ),
        (
            "official_zipsr_027_sr_default",
            lambda p: official.ZipSRAdamW(
                [p], lr=lr_sr, weight_decay=0.0, mode="bf16_sr_noeco", use_cautious=True, capturable=True, warn_untagged_params=False
            ),
        ),
        (
            "official_zipsr_027_kahan",
            lambda p: official.ZipSRAdamW(
                [p], lr=lr_sr, weight_decay=0.0, mode="bf16_int8_kahan", use_cautious=False, capturable=True, warn_untagged_params=False
            ),
        ),
    ]
    for vname, make_opt in sr_torch_specs:
        p = torch.ones(shape_sr, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        p.grad = g_torch_sr.clone()
        opt = make_opt(p)
        for _ in range(steps_sr):
            opt.step()
        torch.cuda.synchronize()
        mean_val = float(p.detach().float().mean().item())
        st_bytes = _torch_opt_state_bytes(opt)
        st_bpp = round(st_bytes / n_sr, 4)
        sr_results["variants"][vname] = {"final_mean": round(mean_val, 5), "state_bytes_per_param": st_bpp}
        print(f"  {vname:28s}: mean={mean_val:.5f} (expected {expected_mean:.4f}) | state={st_bpp:.4f} B/p")
        del opt, p
    del g_torch_sr
    torch.cuda.empty_cache()

    # Assert correctness gates
    assert sr_results["variants"]["sleek_bf16_rtn"]["final_mean"] == 1.0
    assert sr_results["variants"]["torch_fused_bf16_rtn"]["final_mean"] == 1.0
    assert abs(sr_results["variants"]["sleek_zipsr_baseline_hw"]["final_mean"] - expected_mean) < 0.015
    assert abs(sr_results["variants"]["sleek_zipsr_v2_hw"]["final_mean"] - expected_mean) < 0.015
    assert abs(sr_results["variants"]["sleek_zipsr_v3_hw"]["final_mean"] - expected_mean) < 0.015
    assert abs(sr_results["variants"]["sleek_zipsr_v4_hw"]["final_mean"] - expected_mean) < 0.015
    assert abs(sr_results["variants"]["official_zipsr_027_sr_adamw"]["final_mean"] - expected_mean) < 0.015
    assert 1.00 <= sr_results["variants"]["official_zipsr_027_sr_adamw"]["state_bytes_per_param"] <= 1.20, (
        f"official zipsr-adamw unexpectedly fell back from 4-bit state: {sr_results['variants']['official_zipsr_027_sr_adamw']}"
    )
    if include_nodiv_exp:
        assert abs(sr_results["variants"]["sleek_zipsr_nodiv_exp"]["final_mean"] - expected_mean) < 0.015
    sr_results["pass"] = True

    # ------------------------------------------------------------------ 2. Single-Tensor L2-Flushed CUDA Graph Head-to-Head
    print(f"\n=== 2. Single-Tensor L2-Flushed CUDA Graph Head-to-Head (flush={flush_l2_mb} MiB, warmup={warmup}, reps={reps}) ===")
    single_cases: list[tuple[str, tuple[int, int], str]] = [
        ("16.78M", (4096, 4096), "const"),
        ("67.11M", (8192, 8192), "const"),
        ("67.11M_rand", (8192, 8192), "rand"),
    ]
    single_out: dict[str, Any] = {}

    for case_name, shape, init_kind in single_cases:
        n_params = int(math.prod(shape))
        print(f"\n  -- Case {case_name}: shape={shape} ({n_params:,} BF16 params, init={init_kind}) --")
        if init_kind == "const":
            w_np = np.full(shape, 0.5, dtype=np.float32)
            g_np = np.full(shape, 1e-3, dtype=np.float32)
        else:
            rng = np.random.default_rng(2026)
            w_np = (rng.standard_normal(shape) * 0.02).astype(np.float32)
            g_np = (rng.standard_normal(shape) * 0.01).astype(np.float32)

        variants: dict[str, Any] = {}

        # A. Pure Sleek variants
        g_sleek = _to_sleek_bf16(g_np)
        sleek_specs: list[tuple[str, float, Any]] = [
            (
                "sleek_adamw_fp32_master",
                28.0,
                lambda w: ag.AdamW({"w": w}, lr=1e-3, weight_decay=0.01, master_weights=True, stochastic_rounding=False, target=aot_target),
            ),
            (
                "sleek_adamw_sr_hw" if is_datacenter else "sleek_adamw_sr_sw",
                22.0,
                lambda w: ag.AdamW({"w": w}, lr=1e-3, weight_decay=0.01, master_weights=False, stochastic_rounding=True, target=hw_target),
            ),
        ]
        if is_datacenter:
            sleek_specs.append(
                (
                    "sleek_adamw_sr_sw",
                    22.0,
                    lambda w: ag.AdamW(
                        {"w": w}, lr=1e-3, weight_decay=0.01, master_weights=False, stochastic_rounding=True, target=sw_target, use_hw_cvt_rs=False
                    ),
                )
            )
        sleek_specs.append(
            (
                "sleek_zipsr_baseline_hw" if is_datacenter else "sleek_zipsr_baseline_sw",
                8.125,
                lambda w: sleek_zipsr.ZipSRAdamW(
                    {"w": w}, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v1"
                ),
            )
        )
        if is_datacenter:
            sleek_specs.append(
                (
                    "sleek_zipsr_baseline_sw",
                    8.125,
                    lambda w: sleek_zipsr.ZipSRAdamW(
                        {"w": w},
                        lr=1e-3,
                        weight_decay=0.01,
                        mode="zipsr",
                        stochastic_rounding=True,
                        target=sw_target,
                        use_hw_cvt_rs=False,
                        kernel_version="v1",
                    ),
                )
            )
        sleek_specs.append(
            (
                "sleek_ze_eden_baseline",
                8.125,
                lambda w: sleek_zipsr.ZipSRAdamW({"w": w}, lr=1e-3, weight_decay=0.01, mode="ze_eden", stochastic_rounding=True, target=hw_target),
            )
        )
        if include_nodiv_exp:
            sleek_specs.append(
                (
                    "sleek_zipsr_nodiv_exp",
                    8.125,
                    lambda w: _make_nodiv_exp_optimizer({"w": w}, lr=1e-3, weight_decay=0.01, stochastic_rounding=True, target=hw_target),
                )
            )
        sleek_specs.append(
            (
                "sleek_zipsr_v2_hw" if is_datacenter else "sleek_zipsr_v2_sw",
                8.125,
                lambda w: sleek_zipsr.ZipSRAdamW(
                    {"w": w}, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v2"
                ),
            )
        )
        if is_datacenter:
            sleek_specs.append(
                (
                    "sleek_zipsr_v2_sw",
                    8.125,
                    lambda w: sleek_zipsr.ZipSRAdamW(
                        {"w": w},
                        lr=1e-3,
                        weight_decay=0.01,
                        mode="zipsr",
                        stochastic_rounding=True,
                        target=sw_target,
                        use_hw_cvt_rs=False,
                        kernel_version="v2",
                    ),
                )
            )
        sleek_specs.append(
            (
                "sleek_zipsr_v3_hw" if is_datacenter else "sleek_zipsr_v3_sw",
                8.125,
                lambda w: sleek_zipsr.ZipSRAdamW(
                    {"w": w}, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v3"
                ),
            )
        )
        if is_datacenter:
            sleek_specs.append(
                (
                    "sleek_zipsr_v3_sw",
                    8.125,
                    lambda w: sleek_zipsr.ZipSRAdamW(
                        {"w": w},
                        lr=1e-3,
                        weight_decay=0.01,
                        mode="zipsr",
                        stochastic_rounding=True,
                        target=sw_target,
                        use_hw_cvt_rs=False,
                        kernel_version="v3",
                    ),
                )
            )
        sleek_specs.append(
            (
                "sleek_zipsr_v4_hw" if is_datacenter else "sleek_zipsr_v4_sw",
                8.125,
                lambda w: sleek_zipsr.ZipSRAdamW(
                    {"w": w}, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v4", use_pdl=True
                ),
            )
        )
        if is_datacenter:
            sleek_specs.append(
                (
                    "sleek_zipsr_v4_sw",
                    8.125,
                    lambda w: sleek_zipsr.ZipSRAdamW(
                        {"w": w},
                        lr=1e-3,
                        weight_decay=0.01,
                        mode="zipsr",
                        stochastic_rounding=True,
                        target=sw_target,
                        use_hw_cvt_rs=False,
                        kernel_version="v4",
                        use_pdl=True,
                    ),
                )
            )

        for vname, traffic_bpp, make_opt in sleek_specs:
            w_s = _to_sleek_bf16(w_np)
            opt = make_opt(w_s)
            t = _time_sleek_graph(opt, {"w": g_sleek}, label=f"{case_name}_{vname}", flush_l2_mb=flush_l2_mb, warmup=warmup, reps=reps)
            med_us = t["median_us"]
            gb_s = round((n_params * traffic_bpp / 1e9) / (med_us / 1e6), 1)
            bps = round((n_params / 1e9) / (med_us / 1e6), 2)
            st_bytes = int(opt.state_bytes)
            variants[vname] = {
                **t,
                "state_bytes": st_bytes,
                "state_bytes_per_param": round(st_bytes / n_params, 4),
                "traffic_bytes_per_param": traffic_bpp,
                "eff_bandwidth_gb_s": gb_s,
                "billion_params_per_s": bps,
            }
            print(
                f"    {vname:30s}: {med_us:8.2f} us (min {t['min_us']:7.2f}) | {gb_s:7.1f} GB/s | "
                f"{bps:6.2f} B/s | state={st_bytes / (1 << 20):6.1f} MiB ({st_bytes / n_params:.4f} B/p)"
            )
            del opt, w_s
            sleek.cuda.empty_cache()
        del g_sleek
        sleek.cuda.empty_cache()

        # B. PyTorch & official zipsr-adamw==0.2.7 variants
        torch_specs: list[tuple[str, torch.dtype, float, Any]] = [
            (
                "torch_fused_adamw_fp32",
                torch.float32,
                28.0,
                lambda p: torch.optim.AdamW([p], lr=1e-3, weight_decay=0.01, fused=True, capturable=True),
            ),
            (
                "torch_fused_adamw_bf16_rtn",
                torch.bfloat16,
                14.0,
                lambda p: torch.optim.AdamW([p], lr=1e-3, weight_decay=0.01, fused=True, capturable=True),
            ),
            (
                "sleek_torch_zipsr_baseline",
                torch.bfloat16,
                8.125,
                lambda p: sleek_zipsr.TorchZipSRAdamW(
                    [p], lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v1"
                ),
            ),
            (
                "sleek_torch_zipsr_v2",
                torch.bfloat16,
                8.125,
                lambda p: sleek_zipsr.TorchZipSRAdamW(
                    [p], lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v2"
                ),
            ),
            (
                "sleek_torch_zipsr_v3",
                torch.bfloat16,
                8.125,
                lambda p: sleek_zipsr.TorchZipSRAdamW(
                    [p], lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v3"
                ),
            ),
            (
                "sleek_torch_zipsr_v4",
                torch.bfloat16,
                8.125,
                lambda p: sleek_zipsr.TorchZipSRAdamW(
                    [p], lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v4", use_pdl=True
                ),
            ),
            (
                "official_zipsr_027_sr_adamw",
                torch.bfloat16,
                8.125,
                lambda p: official.ZipSRAdamW(
                    [p], lr=1e-3, weight_decay=0.01, mode="bf16_sr_noeco", use_cautious=False, capturable=True, warn_untagged_params=False
                ),
            ),
            (
                "official_zipsr_027_sr_default",
                torch.bfloat16,
                8.125,
                lambda p: official.ZipSRAdamW(
                    [p], lr=1e-3, weight_decay=0.01, mode="bf16_sr_noeco", use_cautious=True, capturable=True, warn_untagged_params=False
                ),
            ),
            (
                "official_zipsr_027_kahan",
                torch.bfloat16,
                10.125,  # +2B R/W INT8 Kahan residual
                lambda p: official.ZipSRAdamW(
                    [p], lr=1e-3, weight_decay=0.01, mode="bf16_int8_kahan", use_cautious=False, capturable=True, warn_untagged_params=False
                ),
            ),
        ]

        for vname, tdt, traffic_bpp, make_opt in torch_specs:
            p = torch.from_numpy(w_np).to(device="cuda", dtype=tdt).requires_grad_(True)
            p.grad = torch.from_numpy(g_np).to(device="cuda", dtype=tdt)
            p_before = float(p.detach().float().abs().sum().item())
            opt = make_opt(p)
            if hasattr(opt, "prepare"):
                opt.prepare()
            try:
                t = _time_torch_graph(opt.step, flush_l2_mb=flush_l2_mb, pre_capture_steps=3, warmup=warmup, reps=reps)
                p_after = float(p.detach().float().abs().sum().item())
                med_us = t["median_us"]
                gb_s = round((n_params * traffic_bpp / 1e9) / (med_us / 1e6), 1)
                bps = round((n_params / 1e9) / (med_us / 1e6), 2)
                st_bytes = _torch_opt_state_bytes(opt)
                variants[vname] = {
                    **t,
                    "state_bytes": st_bytes,
                    "state_bytes_per_param": round(st_bytes / n_params, 4),
                    "traffic_bytes_per_param": traffic_bpp,
                    "eff_bandwidth_gb_s": gb_s,
                    "billion_params_per_s": bps,
                    "param_changed": bool(p_after != p_before),
                }
                print(
                    f"    {vname:30s}: {med_us:8.2f} us (min {t['min_us']:7.2f}) | {gb_s:7.1f} GB/s | "
                    f"{bps:6.2f} B/s | state={st_bytes / (1 << 20):6.1f} MiB ({st_bytes / n_params:.4f} B/p) "
                    f"[warm={t['pre_capture_warmup_s']:.2f}s]"
                )
            except Exception as exc:  # noqa: BLE001
                variants[vname] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"    {vname:30s}: ERROR {type(exc).__name__}: {exc}")
            del opt, p
            torch.cuda.empty_cache()

        sleek_fp32_us = variants["sleek_adamw_fp32_master"]["median_us"]
        torch_fp32_us = variants["torch_fused_adamw_fp32"]["median_us"]
        for vrec in variants.values():
            if "median_us" in vrec:
                vrec["speedup_vs_sleek_fp32"] = round(sleek_fp32_us / max(1e-6, vrec["median_us"]), 3)
                vrec["speedup_vs_torch_fp32"] = round(torch_fp32_us / max(1e-6, vrec["median_us"]), 3)

        single_out[case_name] = {
            "shape": list(shape),
            "params": n_params,
            "init": init_kind,
            "flush_l2_mb": flush_l2_mb,
            "variants": variants,
        }

    # ------------------------------------------------------------------ 3. Multi-Tensor 2D LLM Trunk (64 x 1024x1024 = 67.11M)
    print("\n=== 3. Multi-Tensor 2D LLM Trunk (64 x 1024x1024 = 67.11M BF16 params, CUDA Graph + Eager) ===")
    n_tensors = 64
    mt_shape = (1024, 1024)
    mt_total = n_tensors * 1024 * 1024
    rng_mt = np.random.default_rng(2027)
    w_mt_base = (rng_mt.standard_normal(mt_shape) * 0.02).astype(np.float32)
    g_mt_base = (rng_mt.standard_normal(mt_shape) * 0.01).astype(np.float32)

    mt_out: dict[str, Any] = {
        "num_tensors": n_tensors,
        "tensor_shape": list(mt_shape),
        "params": mt_total,
        "flush_l2_mb": flush_l2_mb,
        "cuda_graph": {},
        "eager": {},
    }

    # Sleek multi-tensor
    g_sleek_mt = {f"w{i}": _to_sleek_bf16(g_mt_base) for i in range(n_tensors)}
    sleek_mt_specs: list[tuple[str, float, Any]] = [
        (
            "sleek_adamw_fp32_master",
            28.0,
            lambda pmap: ag.AdamW(pmap, lr=1e-3, weight_decay=0.01, master_weights=True, stochastic_rounding=False, target=aot_target),
        ),
        (
            "sleek_zipsr_baseline",
            8.125,
            lambda pmap: sleek_zipsr.ZipSRAdamW(
                pmap, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v1"
            ),
        ),
        (
            "sleek_zipsr_v2",
            8.125,
            lambda pmap: sleek_zipsr.ZipSRAdamW(
                pmap, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v2"
            ),
        ),
        (
            "sleek_zipsr_v3",
            8.125,
            lambda pmap: sleek_zipsr.ZipSRAdamW(
                pmap, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v3"
            ),
        ),
        (
            "sleek_zipsr_v4",
            8.125,
            lambda pmap: sleek_zipsr.ZipSRAdamW(
                pmap, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v4", use_pdl=True
            ),
        ),
    ]
    if include_nodiv_exp:
        sleek_mt_specs.append(
            (
                "sleek_zipsr_nodiv_exp",
                8.125,
                lambda pmap: _make_nodiv_exp_optimizer(pmap, lr=1e-3, weight_decay=0.01, stochastic_rounding=True, target=hw_target),
            )
        )
    for vname, traffic_bpp, make_opt in sleek_mt_specs:
        pmap = {f"w{i}": _to_sleek_bf16(w_mt_base) for i in range(n_tensors)}
        opt = make_opt(pmap)
        tg = _time_sleek_graph(opt, g_sleek_mt, label=f"mt_{vname}", flush_l2_mb=flush_l2_mb, warmup=warmup, reps=reps)
        te = _time_sleek_eager(opt, g_sleek_mt, flush_l2_mb=flush_l2_mb, warmup=warmup, reps=reps)
        st_bytes = int(opt.state_bytes)
        for bucket_name, timing in (("cuda_graph", tg), ("eager", te)):
            med_us = timing["median_us"]
            mt_out[bucket_name][vname] = {
                **timing,
                "state_bytes": st_bytes,
                "state_bytes_per_param": round(st_bytes / mt_total, 4),
                "eff_bandwidth_gb_s": round((mt_total * traffic_bpp / 1e9) / (med_us / 1e6), 1),
                "billion_params_per_s": round((mt_total / 1e9) / (med_us / 1e6), 2),
            }
        print(
            f"    {vname:30s}: graph={tg['median_us']:8.2f} us | eager={te['median_us']:8.2f} us "
            f"(wall={te['wall_median_us']:8.2f} us) | state={st_bytes / n_tensors / (1 << 20):.2f} MiB/t"
        )
        del opt, pmap
        sleek.cuda.empty_cache()
    del g_sleek_mt
    sleek.cuda.empty_cache()

    # PyTorch + official zipsr-adamw==0.2.7 multi-tensor
    torch_mt_specs: list[tuple[str, torch.dtype, float, Any, Any]] = [
        (
            "torch_fused_adamw_fp32",
            torch.float32,
            28.0,
            lambda plist: torch.optim.AdamW(plist, lr=1e-3, weight_decay=0.01, fused=True, capturable=True),
            lambda plist: torch.optim.AdamW(plist, lr=1e-3, weight_decay=0.01, fused=True, capturable=False),
        ),
        (
            "sleek_torch_zipsr_baseline",
            torch.bfloat16,
            8.125,
            lambda plist: sleek_zipsr.TorchZipSRAdamW(
                plist, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v1"
            ),
            lambda plist: sleek_zipsr.TorchZipSRAdamW(
                plist, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v1"
            ),
        ),
        (
            "sleek_torch_zipsr_v2",
            torch.bfloat16,
            8.125,
            lambda plist: sleek_zipsr.TorchZipSRAdamW(
                plist, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v2"
            ),
            lambda plist: sleek_zipsr.TorchZipSRAdamW(
                plist, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v2"
            ),
        ),
        (
            "sleek_torch_zipsr_v3",
            torch.bfloat16,
            8.125,
            lambda plist: sleek_zipsr.TorchZipSRAdamW(
                plist, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v3"
            ),
            lambda plist: sleek_zipsr.TorchZipSRAdamW(
                plist, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v3"
            ),
        ),
        (
            "sleek_torch_zipsr_v4",
            torch.bfloat16,
            8.125,
            lambda plist: sleek_zipsr.TorchZipSRAdamW(
                plist, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v4", use_pdl=True
            ),
            lambda plist: sleek_zipsr.TorchZipSRAdamW(
                plist, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_target, kernel_version="v4", use_pdl=True
            ),
        ),
        (
            "official_zipsr_027_sr_adamw",
            torch.bfloat16,
            8.125,
            lambda plist: official.ZipSRAdamW(
                plist, lr=1e-3, weight_decay=0.01, mode="bf16_sr_noeco", use_cautious=False, capturable=True, warn_untagged_params=False
            ),
            lambda plist: official.ZipSRAdamW(
                plist, lr=1e-3, weight_decay=0.01, mode="bf16_sr_noeco", use_cautious=False, capturable=False, warn_untagged_params=False
            ),
        ),
        (
            "official_zipsr_027_sr_default",
            torch.bfloat16,
            8.125,
            lambda plist: official.ZipSRAdamW(
                plist, lr=1e-3, weight_decay=0.01, mode="bf16_sr_noeco", use_cautious=True, capturable=True, warn_untagged_params=False
            ),
            lambda plist: official.ZipSRAdamW(
                plist, lr=1e-3, weight_decay=0.01, mode="bf16_sr_noeco", use_cautious=True, capturable=False, warn_untagged_params=False
            ),
        ),
    ]
    for vname, tdt, traffic_bpp, make_graph_opt, make_eager_opt in torch_mt_specs:
        # Graph mode
        plist_g = [torch.from_numpy(w_mt_base).to(device="cuda", dtype=tdt).requires_grad_(True) for _ in range(n_tensors)]
        for p in plist_g:
            p.grad = torch.from_numpy(g_mt_base).to(device="cuda", dtype=tdt)
        opt_g = make_graph_opt(plist_g)
        if hasattr(opt_g, "prepare"):
            opt_g.prepare()
        try:
            tg = _time_torch_graph(opt_g.step, flush_l2_mb=flush_l2_mb, pre_capture_steps=3, warmup=warmup, reps=reps)
            st_g = _torch_opt_state_bytes(opt_g)
            mt_out["cuda_graph"][vname] = {
                **tg,
                "state_bytes": st_g,
                "state_bytes_per_param": round(st_g / mt_total, 4),
                "eff_bandwidth_gb_s": round((mt_total * traffic_bpp / 1e9) / (tg["median_us"] / 1e6), 1),
                "billion_params_per_s": round((mt_total / 1e9) / (tg["median_us"] / 1e6), 2),
            }
        except Exception as exc:  # noqa: BLE001
            mt_out["cuda_graph"][vname] = {"error": f"{type(exc).__name__}: {exc}"}
        del opt_g, plist_g
        torch.cuda.empty_cache()

        # Eager mode (uses bucketed multi-tensor launcher for official zipsr-adamw!)
        plist_e = [torch.from_numpy(w_mt_base).to(device="cuda", dtype=tdt).requires_grad_(True) for _ in range(n_tensors)]
        for p in plist_e:
            p.grad = torch.from_numpy(g_mt_base).to(device="cuda", dtype=tdt)
        opt_e = make_eager_opt(plist_e)
        if hasattr(opt_e, "prepare"):
            opt_e.prepare()
        try:
            te = _time_torch_eager(opt_e.step, flush_l2_mb=flush_l2_mb, warmup=warmup, reps=reps)
            st_e = _torch_opt_state_bytes(opt_e)
            mt_out["eager"][vname] = {
                **te,
                "state_bytes": st_e,
                "state_bytes_per_param": round(st_e / mt_total, 4),
                "eff_bandwidth_gb_s": round((mt_total * traffic_bpp / 1e9) / (te["median_us"] / 1e6), 1),
                "billion_params_per_s": round((mt_total / 1e9) / (te["median_us"] / 1e6), 2),
            }
        except Exception as exc:  # noqa: BLE001
            mt_out["eager"][vname] = {"error": f"{type(exc).__name__}: {exc}"}
        del opt_e, plist_e
        torch.cuda.empty_cache()

        g_str = (
            f"{mt_out['cuda_graph'][vname]['median_us']:8.2f} us"
            if "median_us" in mt_out["cuda_graph"][vname]
            else f"ERR: {mt_out['cuda_graph'][vname].get('error')}"
        )
        e_str = (
            f"{mt_out['eager'][vname]['median_us']:8.2f} us (wall={mt_out['eager'][vname]['wall_median_us']:8.2f} us)"
            if "median_us" in mt_out["eager"][vname]
            else f"ERR: {mt_out['eager'][vname].get('error')}"
        )
        print(f"    {vname:30s}: graph={g_str} | eager={e_str}")

    for bucket_name in ("cuda_graph", "eager"):
        bdict = mt_out[bucket_name]
        s_fp32 = bdict["sleek_adamw_fp32_master"]["median_us"]
        t_fp32 = bdict["torch_fused_adamw_fp32"]["median_us"]
        for vrec in bdict.values():
            if "median_us" in vrec:
                vrec["speedup_vs_sleek_fp32"] = round(s_fp32 / max(1e-6, vrec["median_us"]), 3)
                vrec["speedup_vs_torch_fp32"] = round(t_fp32 / max(1e-6, vrec["median_us"]), 3)

    # ------------------------------------------------------------------ 3b. Blackwell PDL Sequential Chain A/B (64 x 1M in CUDAGraph)
    print("\n=== 3b. Blackwell PDL Dependent-Launch Chain A/B (64 x 1M sequential launches in sleek.cuda.CUDAGraph) ===")
    pdl_ab: dict[str, Any] = {"num_kernels": n_tensors, "tensor_shape": list(mt_shape), "params": mt_total}
    n_sub = 1024 * 1024
    n_sub_blk = n_sub // 128
    grid_sub = ((n_sub_blk + 4 * sleek_zipsr.ZIPSR_V3_BLOCKS_PER_WARP - 1) // (4 * sleek_zipsr.ZIPSR_V3_BLOCKS_PER_WARP), 1, 1)
    p_flat = _to_sleek_bf16(np.tile(w_mt_base.reshape(-1), n_tensors))
    g_flat = _to_sleek_bf16(np.tile(g_mt_base.reshape(-1), n_tensors))
    mq_flat = sleek.zeros((n_tensors * n_sub_blk * 64,), dtype=sleek.uint8, device="cuda")
    vq_flat = sleek.zeros((n_tensors * n_sub_blk * 64,), dtype=sleek.uint8, device="cuda")
    sm_flat = sleek.zeros((n_tensors * n_sub_blk,), dtype=sleek.float32, device="cuda")
    sv_flat = sleek.zeros((n_tensors * n_sub_blk,), dtype=sleek.float32, device="cuda")
    s_lr = sleek.from_numpy(np.array([1e-3], dtype=np.float32)).to("cuda")
    s_ibc1 = sleek.from_numpy(np.array([1.0 / (1.0 - 0.9)], dtype=np.float32)).to("cuda")
    s_ibc2 = sleek.from_numpy(np.array([1.0 / (1.0 - 0.999)], dtype=np.float32)).to("cuda")
    s_ibc2n = sleek.from_numpy(np.array([1.0 / (1.0 - 0.999**2)], dtype=np.float32)).to("cuda")
    s_clip = sleek.from_numpy(np.array([1.0], dtype=np.float32)).to("cuda")
    s_step = sleek.from_numpy(np.array([1], dtype=np.uint32)).to("cuda")
    flush_pdl = sleek.zeros((flush_l2_mb * 1024 * 1024 // 4,), dtype=sleek.float32, device="cuda")
    pdl_args_list = [
        [
            ("u64", int(p_flat.data_ptr()) + i * n_sub * 2),
            ("u64", int(g_flat.data_ptr()) + i * n_sub * 2),
            ("u64", int(mq_flat.data_ptr()) + i * n_sub_blk * 64),
            ("u64", int(vq_flat.data_ptr()) + i * n_sub_blk * 64),
            ("u64", int(sm_flat.data_ptr()) + i * n_sub_blk * 4),
            ("u64", int(sv_flat.data_ptr()) + i * n_sub_blk * 4),
            s_lr, s_ibc1, s_ibc2, s_ibc2n, s_clip, s_step,
            ("u32", n_sub), ("u32", 12345), ("u32", i),
            ("f32", 0.01), ("f32", 0.9), ("f32", 0.999), ("f32", 1e-8),
        ]
        for i in range(n_tensors)
    ]
    for pdl_flag, tag in ((False, "v4_chain_pdl_off"), (True, "v4_chain_pdl_on")):
        kn, cb, _, _ = sleek_zipsr.compile_zipsr_cubin(
            hw_target, "bfloat16", "bfloat16", "zipsr", True, False, None, False, "v4", pdl_flag
        )
        nk_c = sleek.ptx.NativeKernel(cb, kn)
        st_pdl = sleek.cuda.Stream()
        cg_pdl = sleek.cuda.CUDAGraph()
        with sleek.cuda.graph(cg_pdl, stream=st_pdl):
            for a_i in pdl_args_list:
                nk_c.launch(grid_sub, (128, 1, 1), a_i, stream=st_pdl, pdl=pdl_flag)
        if pdl_flag:
            cg_pdl.upgrade_pdl_edges()
        g_meta = cg_pdl.to_dict()
        for _ in range(warmup):
            flush_pdl.fill_(0.0)
            cg_pdl.replay(stream=st_pdl)
        sleek.cuda.synchronize()
        ts_pdl: list[float] = []
        for _ in range(reps):
            flush_pdl.fill_(0.0)
            sleek.cuda.synchronize()
            e0 = sleek.cuda.Event(enable_timing=True)
            e1 = sleek.cuda.Event(enable_timing=True)
            e0.record(st_pdl)
            cg_pdl.replay(stream=st_pdl)
            e1.record(st_pdl)
            e1.synchronize()
            ts_pdl.append(float(e0.elapsed_time(e1)) * 1000.0)
        arr_pdl = np.asarray(ts_pdl, dtype=np.float64)
        pdl_ab[tag] = {
            "median_us": round(float(np.median(arr_pdl)), 2),
            "min_us": round(float(np.min(arr_pdl)), 2),
            "p95_us": round(float(np.percentile(arr_pdl, 95)), 2),
            "graph_nodes": int(g_meta["nodes"]),
            "pdl_edges": int(g_meta["pdl_edges"]),
        }
        print(
            f"    {tag:24s}: median={pdl_ab[tag]['median_us']:8.2f} us (min {pdl_ab[tag]['min_us']:7.2f}) | "
            f"nodes={g_meta['nodes']} pdl_edges={g_meta['pdl_edges']}"
        )
    pdl_ab["pdl_speedup"] = round(pdl_ab["v4_chain_pdl_off"]["median_us"] / max(1e-6, pdl_ab["v4_chain_pdl_on"]["median_us"]), 3)
    pdl_ab["pdl_saved_us"] = round(pdl_ab["v4_chain_pdl_off"]["median_us"] - pdl_ab["v4_chain_pdl_on"]["median_us"], 2)
    print(f"    PDL chain gain: {pdl_ab['pdl_saved_us']:+.2f} us saved ({pdl_ab['pdl_speedup']:.3f}x)")
    del p_flat, g_flat, mq_flat, vq_flat, sm_flat, sv_flat, flush_pdl
    sleek.cuda.empty_cache()

    # ------------------------------------------------------------------ 4. Own Sleek PTX Instruction Breakdown (if online)
    ptx_audit: dict[str, Any] = {}
    if os.environ.get("SLEEK_PTX_OFFLINE") != "1":
        print("\n=== 4. Own Sleek PTX Instruction Breakdown ===")
        ptx_audit = run_cpu_audit(targets=(hw_target,))

    elapsed_s = round(time.perf_counter() - t0_all, 2)
    return {
        "gpu": props.name,
        "sm": f"sm_{cap[0]}{cap[1]}",
        "vram_gib": round(props.total_memory / (1 << 30), 2),
        "driver": f"{drv[0]}.{drv[1]}",
        "versions": {
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "torch_cuda": str(torch.version.cuda),
            "triton": str(triton.__version__),
            "sleek": str(sleek.__version__),
            "zipsr_adamw": str(official.__version__),
        },
        "targets": {"hw": hw_target, "sw": sw_target, "aot": aot_target},
        "official_defaults": official_defaults,
        "worker_elapsed_s": elapsed_s,
        "sub_ulp_gate": sr_results,
        "single_tensor": single_out,
        "multi_tensor_64x1024": mt_out,
        "pdl_chain_64x1024": pdl_ab,
        "sleek_ptx_audit": ptx_audit,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Head-to-head: Sleek PTX ZipSR-AdamW vs. official zipsr-adamw==0.2.7")
    ap.add_argument("--cpu-audit-only", action="store_true", help="Run pure-CPU 0 B spill & PTX instruction audit only")
    ap.add_argument("--no-nodiv-exp", action="store_true", help="Skip the experimental clean-room nodiv Sleek PTX ablation")
    ap.add_argument("--flush-l2-mb", type=int, default=None, help="Override L2 flush size in MiB (default: 64 local, 128 B200)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--output", type=Path, default=None, help="Write JSON results to this file")
    args = ap.parse_args()

    if args.cpu_audit_only:
        res = run_cpu_audit(targets=("sm_120a", "sm_100a", "sm_100f"))
        if args.output:
            args.output.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return 0

    res = run_head_to_head(
        include_nodiv_exp=not args.no_nodiv_exp,
        flush_l2_mb=args.flush_l2_mb,
        warmup=args.warmup,
        reps=args.reps,
    )
    if args.output:
        args.output.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved head-to-head results -> {args.output} ({res['worker_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
