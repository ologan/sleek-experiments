# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Clean-room Blackwell ``v4_ext`` PTX 8.8 kernels for ``ZipSRAdamW`` Round 108/109 extensions.

Provides four 0-spill, ``<=64``-register, ``fence_lint``/``pdl_lint``-clean PTX 8.8 kernels built
strictly on public Sleek primitives (``sleek.compile_ptx_to_cubin``, ``sleek.quant``):

1. ``generate_zipsr_cautious_count_ptx``:
   Lightweight fused PDL Pass-1 kernel (single-tensor and multi-tensor) that computes exact
   per-tensor Cautious active counts ``c_cnt[slot] = sum_{i=0..N-1} I(m_i * g_i > 0)`` across all
   Cautious-enabled tensors (both ZipSR NF4-m tensors and FP32-master tensors) via Blackwell
   ``redux.sync.add.u32`` + CTA-level shared-memory merge + 1 deterministic ``atom.global.add.u32``
   per interior CTA, emitting ``griddepcontrol.launch_dependents``.
2. ``generate_zipsr_v4_ext_ptx``:
   Fused single-tensor / multi-tensor 4-bit ZipSR-AdamW kernel (``B=128``, 1 warp/block,
   ``.f32x2`` vector SIMD, ``redux.sync.max.u32``, PDL ``griddepcontrol.wait`` /
   ``launch_dependents``) supporting:
     - Both ``scalar_abi="sleek"`` (with mutable device ``p_seed_u32`` pointer for zero-recapture
       multi-seed CUDA graphs) and ``scalar_abi="plugin_0d"`` (``ZipSRKernelBackend`` ABI),
     - Per-tensor ``lr_scale`` and ``wd_scale`` inside a 16-byte-aligned 96-byte descriptor,
     - Exact per-tensor Cautious masking (Liang et al., 2024; reads Pass-1 ``c_cnt[slot]``) as
       well as ``cautious_mode="blockwise_clamped"`` (``min(n_valid / max(1, cnt_128), 4.0)``),
     - Exact per-element ULP-relative signed ``int8`` Kahan weight residual compensation
       (``weight_mode="bf16_int8_kahan"``, ``+1.00 B/param``, ZERO ``s_c`` scale tensor,
       exact ``2.0625 B/param`` total state, deterministic RN BF16 store),
     - Hardened PCG-LCG PRNG with ``x ^ (x >> 16)`` output permutation on all 4 ``v`` draws.
3. ``generate_fp32_master_adamw_mt_ptx``:
   Fused multi-tensor FP32-master AdamW PDL kernel (64-byte descriptor) for selectively protected
   parameters (routers, norms, embeddings, SSM scalars) with per-tensor ``lr_scale``/``wd_scale``,
   exact per-tensor or clamped-blockwise Cautious masking, and exact RN BF16 writeback.
4. ``generate_cast_bf16_to_f32_ptx``:
   Minimal GPU-side BF16 -> FP32 master-weight initializer for zero-host-sync ``reset_state()``.
"""
from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np
import sleek
import sleek.quant as sq
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

ZIPSR_BLOCK_SIZE = 128
ZIPSR_V4_EXT_BLOCKS_PER_WARP = 4
ZIPSR_V4_EXT_DESC_BYTES = 96
CAUTIOUS_COUNT_DESC_BYTES = 48
FP32_MT_DESC_BYTES = 64
CAUTIOUS_BLOCKWISE_SCALE_CAP = 4.0

_ZIPSR_V_CODEBOOK: tuple[float, ...] = (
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
_NF4_F32 = np.asarray(sq.NF4_CODEBOOK, dtype=np.float32)
_ZIP_V_F32 = np.asarray(_ZIPSR_V_CODEBOOK, dtype=np.float32)


def _validate_cautious_mode(cautious_mode: str) -> str:
    mode = str(cautious_mode)
    if mode not in ("per_tensor", "blockwise_clamped"):
        raise ValueError(
            f"Unsupported cautious_mode {cautious_mode!r}; expected 'per_tensor' or 'blockwise_clamped'"
        )
    return mode


def _validate_scalar_abi(scalar_abi: str) -> str:
    abi = str(scalar_abi)
    if abi not in ("sleek", "plugin_0d"):
        raise ValueError(f"Unsupported scalar_abi {scalar_abi!r}; expected 'sleek' or 'plugin_0d'")
    return abi


def _f32_const_init(vals: Any) -> str:
    return ", ".join(sq.f32_hex(float(v)) for v in vals)


def _u32_init(vals: list[int]) -> str:
    return ", ".join(str(int(v)) for v in vals)


def bf16_half_ulp_f32_np(w_u16: np.ndarray) -> np.ndarray:
    """Exact FP32 half-ULP for every finite BF16 bit pattern (normal, subnormal, zero); 0 for Inf/NaN."""
    u16 = np.asarray(w_u16, dtype=np.uint16)
    exp = ((u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint32)
    e_eff = np.maximum(exp, np.uint32(1))
    norm_bits = ((exp - np.uint32(8)) << np.uint32(23)).astype(np.uint32)
    sub_bits = (np.uint32(1) << (np.uint32(14) + e_eff)).astype(np.uint32)
    hu_bits = np.where(exp < np.uint32(255), np.where(exp < np.uint32(9), sub_bits, norm_bits), np.uint32(0))
    return hu_bits.astype(np.uint32).view(np.float32)


def encode_ulp_kahan_i8_np(p_new: np.ndarray, w_u16: np.ndarray) -> np.ndarray:
    """Exact per-element ULP-relative signed ``int8`` Kahan encoder (``[-127, 127]``, zero scale tensor)."""
    p_f32 = np.asarray(p_new, dtype=np.float32)
    u16 = np.asarray(w_u16, dtype=np.uint16)
    w_f32 = bf16_u16_to_f32(u16).astype(np.float32)
    with np.errstate(invalid="ignore"):
        r = (p_f32 - w_f32).astype(np.float32)
    exp = ((u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint32)
    e_eff = np.maximum(exp, np.uint32(1))
    fin = exp < np.uint32(255)
    is_small = exp < np.uint32(8)
    s1 = np.where(is_small, np.float32(65536.0), np.float32(1.0))
    s2_exp = np.where(is_small, np.uint32(246) - e_eff, np.uint32(262) - exp)
    s2 = np.where(fin, (s2_exp << np.uint32(23)).astype(np.uint32), np.uint32(0)).view(np.float32)
    q = ((r * s1) * s2) * np.float32(127.0)
    q = np.where(fin, q, np.float32(0.0))
    return np.rint(np.clip(q, np.float32(-127.0), np.float32(127.0))).astype(np.int8)


@functools.lru_cache(maxsize=2)
def _build_v4_o1_tables() -> dict[str, Any]:
    """O(1) shared-memory lookup tables for NF4 and sqrt(v) codebook bracketing."""
    nf4 = tuple(float(x) for x in sq.NF4_CODEBOOK)
    m_mids = tuple(0.5 * (nf4[i] + nf4[i + 1]) for i in range(15))
    m_cand: list[int] = []
    m_mid_tbl: list[float] = []
    for b in range(32):
        lo_u = -1.0 + b / 16.0
        hi_u = -1.0 + (b + 1) / 16.0
        in_bin = [i for i, m in enumerate(m_mids) if lo_u <= m < hi_u]
        c = sum(1 for m in m_mids if m < lo_u)
        m_cand.append(c)
        m_mid_tbl.append(m_mids[in_bin[0]] if in_bin else 2.0)

    v_cb = _ZIPSR_V_CODEBOOK
    sv = tuple(math.sqrt(x) for x in v_cb)
    v_c: list[int] = []
    v_s0: list[float] = []
    v_s1: list[float] = []
    v_s2: list[float] = []
    for sb in range(32):
        u_bits = (sb + 480) << 21
        lo_s = float(np.uint32(u_bits).view(np.float32)) if sb > 0 else 0.0
        c = 0
        for i in range(1, 15):
            if sv[i] <= lo_s:
                c = i
        v_c.append(c)
        v_s0.append(sv[c])
        v_s1.append(sv[min(c + 1, 15)])
        v_s2.append(sv[min(c + 2, 15)])
    return {
        "nf4": nf4,
        "v_cb": v_cb,
        "m_cand": m_cand,
        "m_mid": m_mid_tbl,
        "v_c": v_c,
        "v_s0": v_s0,
        "v_s1": v_s1,
        "v_s2": v_s2,
    }


def _emit_v4_lowbias32(lines: list[str], out_reg: str, idx_reg: str) -> None:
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


def _emit_v4_pcg_lcg_step(lines: list[str], state_reg: str) -> None:
    lines.append(f"    mad.lo.u32 {state_reg}, {state_reg}, 747796405, 2891336453;")


def _emit_v4_pcg_lcg_u12(lines: list[str], state_reg: str, tmp_u: str, out_f32: str) -> None:
    """Advance PCG-LCG, apply ``x ^ (x >> 16)`` permutation, and map top 23 bits to FP32 in ``[1, 2)``."""
    _emit_v4_pcg_lcg_step(lines, state_reg)
    lines.extend(
        [
            f"    shr.u32 {tmp_u}, {state_reg}, 16;",
            f"    xor.b32 {tmp_u}, {state_reg}, {tmp_u};",
            f"    shr.u32 {tmp_u}, {tmp_u}, 9;",
            f"    or.b32  {tmp_u}, {tmp_u}, 0x3F800000;",
            f"    mov.b32 {out_f32}, {tmp_u};",
        ]
    )


def _emit_bf16x2_pack(
    lines: list[str],
    lo_f32: str,
    hi_f32: str,
    rand_u32: str,
    out_b32: str,
    *,
    stochastic: bool,
    use_hw_cvt_rs: bool,
) -> None:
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


def _emit_per_tensor_cautious_scale(lines: list[str], rd_ccnt: str, numel_reg: str) -> None:
    """Compute exact per-tensor ``c_scale = float(N) / max(1.0, float(c_cnt))`` (0 if ``c_cnt == 0``)."""
    lines.extend(
        [
            f"    ld.global.u32 %c_cnt, [{rd_ccnt}];",
            "    setp.gt.u32 %p_b0, %c_cnt, 0;",
            "    max.u32 %tmp_u1, %c_cnt, 1;",
            f"    cvt.rn.f32.u32 %f_nvalid, {numel_reg};",
            "    cvt.rn.f32.u32 %tmp_f0, %tmp_u1;",
            "    rcp.approx.ftz.f32 %tmp_f1, %tmp_f0;",
            "    mul.f32 %tmp_f2, %tmp_f0, %tmp_f1;",
            "    sub.f32 %tmp_f2, 0f40000000, %tmp_f2;",
            "    mul.f32 %tmp_f1, %tmp_f1, %tmp_f2;",
            "    mul.f32 %tmp_f0, %f_nvalid, %tmp_f1;",
            "    selp.f32 %c_scale, %tmp_f0, 0f00000000, %p_b0;",
        ]
    )


def generate_zipsr_cautious_count_ptx(
    *,
    target: str,
    multi_tensor: bool = True,
    blocks_per_warp: int = ZIPSR_V4_EXT_BLOCKS_PER_WARP,
    use_pdl: bool = True,
    scalar_abi: str = "sleek",
) -> tuple[str, str]:
    """Generate lightweight fused PDL Pass-1 kernel for exact per-tensor Cautious active counts.

    Computes ``c_cnt[slot] = sum_{i=0..N-1} I(m_new_i * g_i > 0)`` across all Cautious-enabled
    tensors (both ZipSR NF4-m and FP32-master tensors) using ``redux.sync.add.u32`` + CTA-level
    shared-memory merge + 1 deterministic ``atom.global.add.u32`` per interior CTA.

    Descriptor layout for ``multi_tensor=True`` (``<4Q4I``, 48 bytes, 16-byte aligned):
      +0 : g_ptr (u64, BF16 if flags&2 == 0 else FP32)
      +8 : m_ptr (u64, NF4 packed m_q if flags&1 == 0 else FP32 m)
      +16: sm_ptr (u64, per-block s_m if flags&1 == 0 else unused)
      +24: pad64 (u64)
      +32: t_blk_start (u32), +36: numel (u32), +40: flags (u32: bit0=is_fp32_m, bit1=g_is_f32),
      +44: cnt_slot (u32: index into ``p_c_cnt`` uint32 array)
    """
    abi = _validate_scalar_abi(scalar_abi)
    is_plug = abi == "plugin_0d"
    tables = _build_v4_o1_tables()
    mt_tag = "mt" if multi_tensor else "s1"
    abi_tag = "plug0d" if is_plug else "sleek"
    kname = f"sleek_zipsr_cautious_count_{mt_tag}_k{int(blocks_per_warp)}_pdl{int(use_pdl)}_{abi_tag}"

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".const .align 16 .f32 c_nf4[16] = {{{_f32_const_init(tables['nf4'])}}};",
        "",
        f".visible .entry {kname}(",
    ]
    if multi_tensor:
        lines.extend(
            [
                "    .param .u64 p_desc,",
                "    .param .u64 p_blk_ends,",
                "    .param .u64 p_c_cnt,",
                "    .param .u32 p_num_tensors,",
                "    .param .u32 p_total_blocks,",
            ]
        )
        if not is_plug:
            lines.append("    .param .u64 p_clip_scale,")
        lines.append("    .param .f32 p_b1")
    else:
        lines.extend(
            [
                "    .param .u64 p_grad,",
                "    .param .u64 p_m,",
                "    .param .u64 p_sm,",
                "    .param .u64 p_c_cnt,",
            ]
        )
        if not is_plug:
            lines.append("    .param .u64 p_clip_scale,")
        lines.extend(
            [
                "    .param .u32 p_numel,",
                "    .param .u32 p_flags,",
                "    .param .f32 p_b1",
            ]
        )

    lines.extend(
        [
            ") {",
            "    .shared .align 16 .f32 sm_nf4[16];",
            "    .shared .align 16 .u32 sm_slot[4];",
            "    .shared .align 16 .u32 sm_acc[4];",
            "    .reg .pred %p_l0, %p_loop, %p_full, %p_align, %p_fp32m, %p_gf32, %p_valid<4>, %p_ca<4>, %p_eq, %p_pos;",
            "    .reg .b16 %tmp_h0, %mq_u16;",
            "    .reg .b32 %g01, %g23;",
            "    .reg .u32 %r_tid, %r_ctaid, %lane, %warp_local, %blk_start, %blk_end_w, %g_blk, %blk_id, %base, %idx0, %numel;",
            "    .reg .u32 %ntensors, %tot_blks, %bs_lo, %bs_hi, %bs_mid, %bs_val, %t_blk_start, %cur_t_end, %t_idx, %t_flags, %cnt_slot;",
            "    .reg .u32 %mq_raw, %nib<4>, %c_cnt, %w_slot, %w_acc, %sm_addr, %tmp_u<4>;",
            "    .reg .u32 %cs<4>, %ca<4>;",
            "    .reg .u64 %rd_desc, %rd_ends, %rd_ccnt, %rd_g, %rd_m, %rd_sm, %rd_c, %rd_g_l, %rd_m_l, %tmp_rd0;",
            "    .reg .b64 %v_g01, %v_g23, %v_mold01, %v_mold23, %v_m01, %v_m23, %v_k0, %v_k1;",
            "    .reg .f32 %lut_nf4, %b1, %clip_s, %one_m_b1_c, %sm_old, %b1_sm;",
            "    .reg .f32 %g<4>, %mold<4>, %tmp_f<4>;",
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    and.b32 %lane, %r_tid, 31;",
            "    shr.u32 %warp_local, %r_tid, 5;",
            "    setp.lt.u32 %p_l0, %r_tid, 16;",
            "    @!%p_l0 bra SKIP_NF4_INIT;",
            "    shl.b32 %tmp_u0, %r_tid, 2;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    mov.u64 %rd_c, c_nf4; add.u64 %rd_c, %rd_c, %tmp_rd0; ld.const.f32 %lut_nf4, [%rd_c];",
            "    mov.u32 %sm_addr, sm_nf4; add.u32 %sm_addr, %sm_addr, %tmp_u0; st.shared.f32 [%sm_addr], %lut_nf4;",
            "SKIP_NF4_INIT:",
            "    bar.sync 0;",
            "    and.b32 %tmp_u0, %lane, 15;",
            "    shl.b32 %tmp_u0, %tmp_u0, 2;",
            "    mov.u32 %sm_addr, sm_nf4; add.u32 %sm_addr, %sm_addr, %tmp_u0; ld.shared.f32 %lut_nf4, [%sm_addr];",
            "    shl.b32 %tmp_u0, %r_ctaid, 2;",
            "    add.u32 %tmp_u0, %tmp_u0, %warp_local;",
            f"    mul.lo.u32 %blk_start, %tmp_u0, {int(blocks_per_warp)};"
            if int(blocks_per_warp) > 1
            else "    mov.u32 %blk_start, %tmp_u0;",
            f"    add.u32 %blk_end_w, %blk_start, {int(blocks_per_warp)};",
            "    ld.param.f32 %b1, [p_b1];",
            "    ld.param.u64 %rd_ccnt, [p_c_cnt];",
        ]
    )
    if multi_tensor:
        lines.append("    ld.param.u32 %tot_blks, [p_total_blocks];")
    else:
        lines.extend(
            [
                "    ld.param.u32 %numel, [p_numel];",
                "    add.u32 %tmp_u0, %numel, 127;",
                "    shr.u32 %tot_blks, %tmp_u0, 7;",
            ]
        )

    if use_pdl:
        lines.append("    griddepcontrol.wait;")

    if is_plug:
        lines.append("    sub.f32 %one_m_b1_c, 0f3F800000, %b1;")
    else:
        lines.extend(
            [
                "    ld.param.u64 %rd_c, [p_clip_scale];",
                "    ld.global.f32 %clip_s, [%rd_c];",
                "    sub.f32 %tmp_f0, 0f3F800000, %b1;",
                "    mul.f32 %one_m_b1_c, %tmp_f0, %clip_s;",
            ]
        )

    lines.extend(
        [
            "    mov.u32 %w_slot, 0xFFFFFFFF;",
            "    mov.u32 %w_acc, 0;",
            "    setp.ge.u32 %p_l0, %blk_start, %tot_blks;",
            "    @%p_l0 bra.uni WARP_DONE;",
            "    min.u32 %blk_end_w, %blk_end_w, %tot_blks;",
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
                f"    mul.wide.u32 %tmp_rd0, %t_idx, {CAUTIOUS_COUNT_DESC_BYTES};",
                "    add.u64 %rd_c, %rd_desc, %tmp_rd0;",
                "    ld.global.nc.v2.u64 {%rd_g, %rd_m}, [%rd_c + 0];",
                "    ld.global.nc.u64 %rd_sm, [%rd_c + 16];",
                "    ld.global.nc.v4.u32 {%t_blk_start, %numel, %t_flags, %cnt_slot}, [%rd_c + 32];",
                "    and.b32 %tmp_u0, %t_flags, 1; setp.ne.u32 %p_fp32m, %tmp_u0, 0;",
                "    and.b32 %tmp_u0, %t_flags, 2; setp.ne.u32 %p_gf32, %tmp_u0, 0;",
                "    sub.u32 %blk_id, %g_blk, %t_blk_start;",
            ]
        )
    else:
        lines.extend(
            [
                "    ld.param.u64 %rd_g, [p_grad];",
                "    ld.param.u64 %rd_m, [p_m];",
                "    ld.param.u64 %rd_sm, [p_sm];",
                "    ld.param.u32 %t_flags, [p_flags];",
                "    and.b32 %tmp_u0, %t_flags, 1; setp.ne.u32 %p_fp32m, %tmp_u0, 0;",
                "    and.b32 %tmp_u0, %t_flags, 2; setp.ne.u32 %p_gf32, %tmp_u0, 0;",
                "    mov.u32 %cnt_slot, 0;",
                "    mov.u32 %blk_id, %blk_start;",
                "",
                "BLK_LOOP:",
            ]
        )

    lines.extend(
        [
            "    shl.b32 %base, %blk_id, 7;",
            "    shl.b32 %tmp_u0, %lane, 2;",
            "    add.u32 %idx0, %base, %tmp_u0;",
            "    @%p_gf32 bra.uni CC_G_F32_OFF;",
            "    mul.wide.u32 %tmp_rd0, %idx0, 2;",
            "    add.u64 %rd_g_l, %rd_g, %tmp_rd0;",
            "    bra.uni CC_G_OFF_DONE;",
            "CC_G_F32_OFF:",
            "    mul.wide.u32 %tmp_rd0, %idx0, 4;",
            "    add.u64 %rd_g_l, %rd_g, %tmp_rd0;",
            "CC_G_OFF_DONE:",
            "    cvt.u32.u64 %tmp_u1, %rd_g;",
            "    selp.u32 %tmp_u2, 15, 7, %p_gf32;",
            "    and.b32 %tmp_u1, %tmp_u1, %tmp_u2;",
            "    setp.eq.u32 %p_align, %tmp_u1, 0;",
            "    add.u32 %tmp_u0, %base, 128;",
            "    setp.le.u32 %p_full, %tmp_u0, %numel;",
            "    and.pred %p_full, %p_full, %p_align;",
            "    @!%p_full bra.uni CC_G_TAIL;",
            "    @%p_gf32 bra.uni CC_G_F32_FAST;",
            "    ld.global.v2.u32 {%g01, %g23}, [%rd_g_l];",
            "    shl.b32 %tmp_u0, %g01, 16;          mov.b32 %g0, %tmp_u0;",
            "    and.b32 %tmp_u0, %g01, 0xFFFF0000;  mov.b32 %g1, %tmp_u0;",
            "    shl.b32 %tmp_u0, %g23, 16;          mov.b32 %g2, %tmp_u0;",
            "    and.b32 %tmp_u0, %g23, 0xFFFF0000;  mov.b32 %g3, %tmp_u0;",
            "    bra.uni CC_G_DONE;",
            "CC_G_F32_FAST:",
            "    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%rd_g_l];",
            "    bra.uni CC_G_DONE;",
            "CC_G_TAIL:",
        ]
    )
    for k in range(4):
        lines.extend(
            [
                f"    add.u32 %tmp_u0, %idx0, {k};",
                f"    setp.lt.u32 %p_valid{k}, %tmp_u0, %numel;",
                f"    mov.f32 %g{k}, 0f00000000;",
                f"    @!%p_valid{k} bra CC_G_SKIP_{k};",
                f"    @%p_gf32 bra CC_G_F32_T_{k};",
                f"    ld.global.u16 %tmp_h0, [%rd_g_l + {2 * k}];",
                f"    cvt.f32.bf16 %g{k}, %tmp_h0;",
                f"    bra CC_G_SKIP_{k};",
                f"CC_G_F32_T_{k}:",
                f"    ld.global.f32 %g{k}, [%rd_g_l + {4 * k}];",
                f"CC_G_SKIP_{k}:",
            ]
        )

    lines.extend(
        [
            "CC_G_DONE:",
            "    mov.b64 %v_g01, {%g0, %g1};",
            "    mov.b64 %v_g23, {%g2, %g3};",
            "    @%p_fp32m bra.uni CC_M_FP32;",
            "    mul.wide.u32 %tmp_rd0, %blk_id, 4;",
            "    add.u64 %rd_c, %rd_sm, %tmp_rd0; ld.global.f32 %sm_old, [%rd_c];",
            "    mul.f32 %b1_sm, %b1, %sm_old;",
            "    shl.b32 %tmp_u0, %blk_id, 6;",
            "    shl.b32 %tmp_u1, %lane, 1;",
            "    add.u32 %tmp_u0, %tmp_u0, %tmp_u1;",
            "    cvt.u64.u32 %tmp_rd0, %tmp_u0;",
            "    add.u64 %rd_c, %rd_m, %tmp_rd0; ld.global.u16 %mq_u16, [%rd_c]; cvt.u32.u16 %mq_raw, %mq_u16;",
            "    and.b32 %nib0, %mq_raw, 15;",
            "    bfe.u32 %nib1, %mq_raw, 4, 4;",
            "    bfe.u32 %nib2, %mq_raw, 8, 4;",
            "    shr.u32 %nib3, %mq_raw, 12;",
            "    shfl.sync.idx.b32 %mold0, %lut_nf4, %nib0, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %mold1, %lut_nf4, %nib1, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %mold2, %lut_nf4, %nib2, 31, 0xffffffff;",
            "    shfl.sync.idx.b32 %mold3, %lut_nf4, %nib3, 31, 0xffffffff;",
            "    bra.uni CC_M_COMP;",
            "CC_M_FP32:",
            "    mov.f32 %b1_sm, %b1;",
            "    mul.wide.u32 %tmp_rd0, %idx0, 4;",
            "    add.u64 %rd_m_l, %rd_m, %tmp_rd0;",
            "    mov.f32 %mold0, 0f00000000; mov.f32 %mold1, 0f00000000;",
            "    mov.f32 %mold2, 0f00000000; mov.f32 %mold3, 0f00000000;",
            "    add.u32 %tmp_u0, %idx0, 0; setp.lt.u32 %p_valid0, %tmp_u0, %numel;",
            "    add.u32 %tmp_u0, %idx0, 1; setp.lt.u32 %p_valid1, %tmp_u0, %numel;",
            "    add.u32 %tmp_u0, %idx0, 2; setp.lt.u32 %p_valid2, %tmp_u0, %numel;",
            "    add.u32 %tmp_u0, %idx0, 3; setp.lt.u32 %p_valid3, %tmp_u0, %numel;",
            "    @%p_valid0 ld.global.f32 %mold0, [%rd_m_l + 0];",
            "    @%p_valid1 ld.global.f32 %mold1, [%rd_m_l + 4];",
            "    @%p_valid2 ld.global.f32 %mold2, [%rd_m_l + 8];",
            "    @%p_valid3 ld.global.f32 %mold3, [%rd_m_l + 12];",
            "CC_M_COMP:",
            "    mov.b64 %v_mold01, {%mold0, %mold1};",
            "    mov.b64 %v_mold23, {%mold2, %mold3};",
            "    mov.b64 %v_k0, {%b1_sm, %b1_sm};",
            "    mov.b64 %v_k1, {%one_m_b1_c, %one_m_b1_c};",
            "    mul.rn.f32x2 %v_m01, %v_k0, %v_mold01;",
            "    mul.rn.f32x2 %v_m23, %v_k0, %v_mold23;",
            "    fma.rn.f32x2 %v_m01, %v_k1, %v_g01, %v_m01;",
            "    fma.rn.f32x2 %v_m23, %v_k1, %v_g23, %v_m23;",
            "    mul.rn.f32x2 %v_k0, %v_m01, %v_g01;",
            "    mul.rn.f32x2 %v_k1, %v_m23, %v_g23;",
            "    mov.b64 {%tmp_f0, %tmp_f1}, %v_k0;",
            "    mov.b64 {%tmp_f2, %tmp_f3}, %v_k1;",
            "    setp.gt.f32 %p_ca0, %tmp_f0, 0f00000000;",
            "    setp.gt.f32 %p_ca1, %tmp_f1, 0f00000000;",
            "    setp.gt.f32 %p_ca2, %tmp_f2, 0f00000000;",
            "    setp.gt.f32 %p_ca3, %tmp_f3, 0f00000000;",
            "    selp.u32 %c_cnt, 1, 0, %p_ca0;",
            "    selp.u32 %tmp_u0, 1, 0, %p_ca1; add.u32 %c_cnt, %c_cnt, %tmp_u0;",
            "    selp.u32 %tmp_u0, 1, 0, %p_ca2; add.u32 %c_cnt, %c_cnt, %tmp_u0;",
            "    selp.u32 %tmp_u0, 1, 0, %p_ca3; add.u32 %c_cnt, %c_cnt, %tmp_u0;",
            "    redux.sync.add.u32 %c_cnt, %c_cnt, 0xffffffff;",
        ]
    )

    if multi_tensor:
        lines.extend(
            [
                "    setp.eq.u32 %p_l0, %w_slot, 0xFFFFFFFF;",
                "    setp.eq.u32 %p_eq, %w_slot, %cnt_slot;",
                "    or.pred %p_l0, %p_l0, %p_eq;",
                "    @%p_l0 bra.uni CC_NO_FLUSH;",
                "    setp.eq.u32 %p_l0, %lane, 0;",
                "    setp.gt.u32 %p_pos, %w_acc, 0;",
                "    and.pred %p_l0, %p_l0, %p_pos;",
                "    @!%p_l0 bra.uni CC_FLUSH_ZERO;",
                "    mul.wide.u32 %tmp_rd0, %w_slot, 4;",
                "    add.u64 %rd_c, %rd_ccnt, %tmp_rd0;",
                "    atom.global.add.u32 %tmp_u0, [%rd_c], %w_acc;",
                "CC_FLUSH_ZERO:",
                "    mov.u32 %w_acc, 0;",
                "CC_NO_FLUSH:",
                "    mov.u32 %w_slot, %cnt_slot;",
                "    add.u32 %w_acc, %w_acc, %c_cnt;",
            ]
        )
    else:
        lines.extend(
            [
                "    mov.u32 %w_slot, 0;",
                "    add.u32 %w_acc, %w_acc, %c_cnt;",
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

    lines.extend(
        [
            "WARP_DONE:",
            "    setp.eq.u32 %p_l0, %lane, 0;",
            "    @!%p_l0 bra.uni AFTER_SM_PUT;",
            "    shl.b32 %tmp_u0, %warp_local, 2;",
            "    mov.u32 %sm_addr, sm_slot; add.u32 %sm_addr, %sm_addr, %tmp_u0; st.shared.u32 [%sm_addr], %w_slot;",
            "    mov.u32 %sm_addr, sm_acc;  add.u32 %sm_addr, %sm_addr, %tmp_u0; st.shared.u32 [%sm_addr], %w_acc;",
            "AFTER_SM_PUT:",
            "    bar.sync 0;",
            "    setp.eq.u32 %p_l0, %r_tid, 0;",
            "    @!%p_l0 bra.uni AFTER_CTA_ATOM;",
            "    mov.u32 %sm_addr, sm_acc;",
            "    ld.shared.v4.u32 {%ca0, %ca1, %ca2, %ca3}, [%sm_addr];",
        ]
    )
    if multi_tensor:
        lines.extend(
            [
                "    mov.u32 %sm_addr, sm_slot;",
                "    ld.shared.v4.u32 {%cs0, %cs1, %cs2, %cs3}, [%sm_addr];",
            ]
        )
        # Merge matching slots across the 4 warps -> 1 single atom.global.add.u32 per interior CTA!
        for i in range(3):
            for j in range(i + 1, 4):
                lines.extend(
                    [
                        f"    setp.ne.u32 %p_l0, %cs{i}, 0xFFFFFFFF;",
                        f"    setp.eq.u32 %p_eq, %cs{i}, %cs{j};",
                        "    and.pred %p_l0, %p_l0, %p_eq;",
                        f"    add.u32 %tmp_u0, %ca{i}, %ca{j};",
                        f"    selp.u32 %ca{i}, %tmp_u0, %ca{i}, %p_l0;",
                        f"    selp.u32 %cs{j}, 0xFFFFFFFF, %cs{j}, %p_l0;",
                    ]
                )
        for i in range(4):
            lines.extend(
                [
                    f"    setp.ne.u32 %p_l0, %cs{i}, 0xFFFFFFFF;",
                    f"    setp.gt.u32 %p_pos, %ca{i}, 0;",
                    "    and.pred %p_l0, %p_l0, %p_pos;",
                    f"    @!%p_l0 bra CTA_ATOM_SKIP_{i};",
                    f"    mul.wide.u32 %tmp_rd0, %cs{i}, 4;",
                    "    add.u64 %rd_c, %rd_ccnt, %tmp_rd0;",
                    f"    atom.global.add.u32 %tmp_u0, [%rd_c], %ca{i};",
                    f"CTA_ATOM_SKIP_{i}:",
                ]
            )
    else:
        lines.extend(
            [
                "    add.u32 %ca0, %ca0, %ca1;",
                "    add.u32 %ca2, %ca2, %ca3;",
                "    add.u32 %ca0, %ca0, %ca2;",
                "    setp.gt.u32 %p_pos, %ca0, 0;",
                "    @%p_pos atom.global.add.u32 %tmp_u0, [%rd_ccnt], %ca0;",
            ]
        )

    lines.extend(
        [
            "AFTER_CTA_ATOM:",
            "    bar.sync 0;",
        ]
    )
    if use_pdl:
        lines.append("    griddepcontrol.launch_dependents;")
    lines.extend(["    ret;", "}", ""])
    return kname, "\n".join(lines)


def generate_zipsr_v4_ext_ptx(
    *,
    target: str,
    stochastic_rounding: bool = True,
    use_hw_cvt_rs: bool | None = None,
    multi_tensor: bool = True,
    blocks_per_warp: int = ZIPSR_V4_EXT_BLOCKS_PER_WARP,
    use_pdl: bool = True,
    use_kahan: bool = False,
    use_cautious: bool = False,
    cautious_mode: str = "per_tensor",
    scalar_abi: str = "sleek",
) -> tuple[str, str]:
    """Generate clean-room ``v4_ext`` PTX 8.8 (single/multi-tensor, ULP Kahan, exact/clamped Cautious)."""
    c_mode = _validate_cautious_mode(cautious_mode)
    abi = _validate_scalar_abi(scalar_abi)
    is_plug = abi == "plugin_0d"
    is_caut_pt = bool(use_cautious) and (c_mode == "per_tensor")
    is_caut_blk = bool(use_cautious) and (c_mode == "blockwise_clamped")
    eff_sr = bool(stochastic_rounding) and (not use_kahan)
    hw_rs = sq.supports_hw_bf16_sr(target) if use_hw_cvt_rs is None else bool(use_hw_cvt_rs)
    if hw_rs and not sq.supports_hw_bf16_sr(target):
        hw_rs = False
    tables = _build_v4_o1_tables()
    m_mid_scaled = (
        np.asarray(tables["m_mid"], dtype=np.float32) * np.float32(16.0) + np.float32(16.0)
    ).astype(np.float32)
    inv_127_hex = sq.f32_hex(1.0 / 127.0)
    c127_hex = sq.f32_hex(127.0)
    neg127_hex = sq.f32_hex(-127.0)
    cap4_hex = sq.f32_hex(CAUTIOUS_BLOCKWISE_SCALE_CAP)

    mt_tag = "mt" if multi_tensor else "s1"
    abi_tag = "plug0d" if is_plug else "sleek"
    ca_tag = ("pt" if is_caut_pt else "bc") if use_cautious else "0"
    kname = (
        f"sleek_zipsr_v4ext_{mt_tag}_k{int(blocks_per_warp)}_pdl{int(use_pdl)}"
        f"_kh{int(use_kahan)}_ca{ca_tag}_{abi_tag}_srw{int(eff_sr)}_hw{int(hw_rs)}"
    )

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
    seed_param = "    .param .u32 p_seed," if is_plug else "    .param .u64 p_seed_u32,"

    if multi_tensor:
        lines.extend(
            [
                "    .param .u64 p_desc,",
                "    .param .u64 p_blk_ends,",
                "    .param .u32 p_num_tensors,",
                "    .param .u32 p_total_blocks,",
                *scalar_params,
                seed_param,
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
            ]
        )
        if use_kahan:
            lines.append("    .param .u64 p_cq,")
        if is_caut_pt:
            lines.append("    .param .u64 p_c_cnt,")
        lines.extend(
            [
                *scalar_params,
                "    .param .u32 p_numel,",
                seed_param,
                "    .param .u32 p_param_id,",
                "    .param .u32 p_flags,",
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
            "    .reg .pred %p_full, %p_align, %p_gf32, %p_valid<4>, %p_b0, %p_fin, %p_up, %p_mpos, %p_spos, %p_l0, %p_loop;",
        ]
    )
    if use_cautious:
        lines.append("    .reg .pred %p_caut, %p_ca<4>;")
    lines.extend(
        [
            "    .reg .b16 %sr_h0, %sr_h1, %rn_h0, %tmp_h0, %mq_u16, %vq_u16;",
            "    .reg .b32 %p01, %p23, %g01, %g23, %o01, %o23, %rs_r;",
            "    .reg .u32 %r_tid, %r_ctaid, %lane, %warp_local, %blk_start, %blk_end_w, %g_blk, %blk_id, %base, %idx0, %numel, %seed, %pid, %step, %rng_step, %rng_base;",
            "    .reg .u32 %ntensors, %tot_blks, %bs_lo, %bs_hi, %bs_mid, %bs_val, %t_blk_start, %cur_t_end, %t_idx, %t_flags;",
            "    .reg .u32 %mq_raw, %vq_raw, %mq_pack, %vq_pack, %nib<4>, %qm<4>, %qv<2>, %bin<4>, %tmp_u<4>, %rng_s, %rng_u0;",
            "    .reg .s32 %sbin<2>;",
            "    .reg .u64 %rd_desc, %rd_ends, %rd_p, %rd_g, %rd_mq, %rd_vq, %rd_sm, %rd_sv, %rd_sc, %rd_c, %tmp_rd0, %rd_p_lane, %rd_g_lane;",
            "    .reg .b64 %v_p01, %v_p23, %v_g01, %v_g23, %v_mold01, %v_mold23, %v_vold01, %v_vold23;",
            "    .reg .b64 %v_m01, %v_m23, %v_v01, %v_v23, %v_s01, %v_s23, %v_invd01, %v_invd23, %v_pnew01, %v_pnew23;",
            "    .reg .b64 %v_k0, %v_k1, %v_c16, %v_c1, %v_un, %v_qlo, %v_qhi, %v_alo, %v_av, %v_d1, %v_d2, %v_num, %v_den, %v_u12, %v_lhs, %v_eh;",
            "    .reg .f32 %lut_nf4, %lut_v, %lut_m_mid, %lut_v_s0, %lut_v_s1, %lut_v_s2;",
            "    .reg .u32 %lut_m_cand, %lut_v_c, %sm_off, %sm_m_base, %sm_v_base, %sm_addr;",
            "    .reg .f32 %lr, %lr_scale, %wd_scale, %lr_eff, %wd_eff, %inv_bc1, %inv_bc2, %inv_bc2_n, %s_inv_bc2, %eps_over_sbc2n;",
            "    .reg .f32 %clip_s, %wd, %b1, %b2, %one_m_b1_c, %one_m_b2_c2, %b1_sm, %b2_sv, %neg_lr_inv_bc1, %eps, %eps_hat, %decay;",
            "    .reg .f32 %sm_old, %sv_old, %sm_new, %sv_new, %s_max, %inv_sm16, %inv_s_max;",
            "    .reg .f32 %p<4>, %g<4>, %m<4>, %s<4>, %mold<4>, %vold<4>, %pnew<4>, %smv<4>, %mv<4>, %sa<2>, %sb<2>, %sc<2>, %qlo<2>, %qhi<2>;",
            "    .reg .f32 %am_lane, %as_lane, %inv_d<4>, %u_12, %u_12b, %tmp_f<4>;",
        ]
    )
    if use_cautious:
        lines.extend(
            [
                "    .reg .u32 %c_cnt;",
                "    .reg .f32 %f_nvalid, %c_scale;",
            ]
        )
    if is_caut_pt:
        lines.append("    .reg .u64 %rd_ccnt;")
    if use_kahan:
        lines.extend(
            [
                "    .reg .u64 %rd_cq, %rd_cq_lane;",
                "    .reg .u32 %cq_raw, %cq_pack;",
                "    .reg .s32 %tmp_s0;",
            ]
        )

    lines.extend(
        [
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

    if is_plug:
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
                "    mul.f32 %tmp_f0, %s_inv_bc2, %s_inv_bc2;",
                "    rcp.approx.ftz.f32 %tmp_f0, %tmp_f0;",
                "    sub.f32 %tmp_f0, 0f3F800000, %tmp_f0;",
                "    mul.f32 %tmp_f0, %tmp_f0, %b2;",
                "    sub.f32 %tmp_f0, 0f3F800000, %tmp_f0;",
                "    max.f32 %tmp_f0, %tmp_f0, 0f0D800000;",
                "    sqrt.approx.ftz.f32 %tmp_f0, %tmp_f0;",
                "    mul.f32 %eps_over_sbc2n, %eps, %tmp_f0;",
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
                "    ld.param.u64 %rd_sc, [p_seed_u32];     ld.global.u32 %seed, [%rd_sc];",
                "    sub.f32 %tmp_f0, 0f3F800000, %b1;",
                "    mul.f32 %one_m_b1_c, %tmp_f0, %clip_s;",
                "    sub.f32 %tmp_f0, 0f3F800000, %b2;",
                "    mul.f32 %tmp_f1, %clip_s, %clip_s;",
                "    mul.f32 %one_m_b2_c2, %tmp_f0, %tmp_f1;",
                "    sqrt.approx.ftz.f32 %s_inv_bc2, %inv_bc2;",
                "    sqrt.approx.ftz.f32 %tmp_f0, %inv_bc2_n;",
                "    rcp.approx.ftz.f32 %tmp_f0, %tmp_f0;",
                "    mul.f32 %eps_over_sbc2n, %eps, %tmp_f0;",
            ]
        )

    lines.extend(
        [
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
                f"    mul.wide.u32 %tmp_rd0, %t_idx, {ZIPSR_V4_EXT_DESC_BYTES};",
                "    add.u64 %rd_c, %rd_desc, %tmp_rd0;",
                "    ld.global.nc.v2.u64 {%rd_p, %rd_g}, [%rd_c + 0];",
                "    ld.global.nc.v2.u64 {%rd_mq, %rd_vq}, [%rd_c + 16];",
                "    ld.global.nc.v2.u64 {%rd_sm, %rd_sv}, [%rd_c + 32];",
            ]
        )
        if use_kahan and is_caut_pt:
            lines.append("    ld.global.nc.v2.u64 {%rd_cq, %rd_ccnt}, [%rd_c + 48];")
        elif use_kahan:
            lines.append("    ld.global.nc.u64 %rd_cq, [%rd_c + 48];")
        elif is_caut_pt:
            lines.append("    ld.global.nc.u64 %rd_ccnt, [%rd_c + 56];")
        lines.extend(
            [
                "    ld.global.nc.v4.u32 {%t_blk_start, %numel, %pid, %t_flags}, [%rd_c + 64];",
                "    ld.global.nc.v2.f32 {%lr_scale, %wd_scale}, [%rd_c + 80];",
                "    mul.f32 %lr_eff, %lr, %lr_scale;",
                "    mul.f32 %wd_eff, %wd, %wd_scale;",
                "    mul.f32 %tmp_f0, %lr_eff, %wd_eff;",
                "    sub.f32 %decay, 0f3F800000, %tmp_f0;",
                "    mul.f32 %neg_lr_inv_bc1, %lr_eff, %inv_bc1;",
                "    neg.f32 %neg_lr_inv_bc1, %neg_lr_inv_bc1;",
                "    and.b32 %tmp_u0, %t_flags, 2;",
                "    setp.ne.u32 %p_gf32, %tmp_u0, 0;",
                "    cvt.u32.u64 %tmp_u0, %rd_p;",
                "    and.b32 %tmp_u0, %tmp_u0, 7;",
                "    cvt.u32.u64 %tmp_u1, %rd_g;",
                "    selp.u32 %tmp_u2, 15, 7, %p_gf32;",
                "    and.b32 %tmp_u1, %tmp_u1, %tmp_u2;",
                "    or.b32 %tmp_u0, %tmp_u0, %tmp_u1;",
            ]
        )
        if use_kahan:
            lines.extend(
                [
                    "    cvt.u32.u64 %tmp_u1, %rd_cq;",
                    "    and.b32 %tmp_u1, %tmp_u1, 3;",
                    "    or.b32 %tmp_u0, %tmp_u0, %tmp_u1;",
                ]
            )
        lines.extend(
            [
                "    setp.eq.u32 %p_align, %tmp_u0, 0;",
                "    mul.lo.u32 %tmp_u1, %pid, 0x85EBCA77;",
                "    xor.b32 %rng_base, %rng_step, %tmp_u1;",
                "    sub.u32 %blk_id, %g_blk, %t_blk_start;",
            ]
        )
        if is_caut_pt:
            lines.extend(
                [
                    "    and.b32 %tmp_u0, %t_flags, 1;",
                    "    setp.ne.u32 %p_caut, %tmp_u0, 0;",
                    "    mov.f32 %c_scale, 0f3F800000;",
                    "    @!%p_caut bra.uni CAUT_SCALE_DONE;",
                ]
            )
            _emit_per_tensor_cautious_scale(lines, "%rd_ccnt", "%numel")
            lines.append("CAUT_SCALE_DONE:")
    else:
        lines.extend(
            [
                "    ld.param.u64 %rd_p, [p_param];",
                "    ld.param.u64 %rd_g, [p_grad];",
                "    ld.param.u64 %rd_mq, [p_mq];",
                "    ld.param.u64 %rd_vq, [p_vq];",
                "    ld.param.u64 %rd_sm, [p_sm];",
                "    ld.param.u64 %rd_sv, [p_sv];",
            ]
        )
        if use_kahan:
            lines.append("    ld.param.u64 %rd_cq, [p_cq];")
        if is_caut_pt:
            lines.append("    ld.param.u64 %rd_ccnt, [p_c_cnt];")
        lines.extend(
            [
                "    ld.param.u32 %pid, [p_param_id];",
                "    ld.param.u32 %t_flags, [p_flags];",
                "    mul.f32 %tmp_f0, %lr, %wd;",
                "    sub.f32 %decay, 0f3F800000, %tmp_f0;",
                "    mul.f32 %neg_lr_inv_bc1, %lr, %inv_bc1;",
                "    neg.f32 %neg_lr_inv_bc1, %neg_lr_inv_bc1;",
                "    and.b32 %tmp_u0, %t_flags, 2;",
                "    setp.ne.u32 %p_gf32, %tmp_u0, 0;",
                "    cvt.u32.u64 %tmp_u0, %rd_p;",
                "    and.b32 %tmp_u0, %tmp_u0, 7;",
                "    cvt.u32.u64 %tmp_u1, %rd_g;",
                "    selp.u32 %tmp_u2, 15, 7, %p_gf32;",
                "    and.b32 %tmp_u1, %tmp_u1, %tmp_u2;",
                "    or.b32 %tmp_u0, %tmp_u0, %tmp_u1;",
            ]
        )
        if use_kahan:
            lines.extend(
                [
                    "    cvt.u32.u64 %tmp_u1, %rd_cq;",
                    "    and.b32 %tmp_u1, %tmp_u1, 3;",
                    "    or.b32 %tmp_u0, %tmp_u0, %tmp_u1;",
                ]
            )
        lines.extend(
            [
                "    setp.eq.u32 %p_align, %tmp_u0, 0;",
                "    mul.lo.u32 %tmp_u1, %pid, 0x85EBCA77;",
                "    xor.b32 %rng_base, %rng_step, %tmp_u1;",
            ]
        )
        if is_caut_pt:
            lines.extend(
                [
                    "    and.b32 %tmp_u0, %t_flags, 1;",
                    "    setp.ne.u32 %p_caut, %tmp_u0, 0;",
                    "    mov.f32 %c_scale, 0f3F800000;",
                    "    @!%p_caut bra.uni CAUT_SCALE_DONE;",
                ]
            )
            _emit_per_tensor_cautious_scale(lines, "%rd_ccnt", "%numel")
            lines.append("CAUT_SCALE_DONE:")
        lines.extend(
            [
                "    mov.u32 %blk_id, %blk_start;",
                "",
                "BLK_LOOP:",
            ]
        )

    lines.extend(
        [
            "",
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
            "    @%p_gf32 bra.uni G_F32_OFF;",
            "    add.u64 %rd_g_lane, %rd_g, %tmp_rd0;",
            "    bra.uni G_OFF_DONE;",
            "G_F32_OFF:",
            "    mul.wide.u32 %tmp_rd0, %idx0, 4;",
            "    add.u64 %rd_g_lane, %rd_g, %tmp_rd0;",
            "G_OFF_DONE:",
        ]
    )
    if use_kahan:
        lines.extend(
            [
                "    cvt.u64.u32 %tmp_rd0, %idx0;",
                "    add.u64 %rd_cq_lane, %rd_cq, %tmp_rd0;",
            ]
        )

    lines.extend(
        [
            "",
            "    add.u32 %tmp_u0, %base, 128;",
            "    setp.le.u32 %p_full, %tmp_u0, %numel;",
            "    and.pred %p_full, %p_full, %p_align;",
            "    @!%p_full bra.uni TAIL_LOAD;",
            "    ld.global.v2.u32 {%p01, %p23}, [%rd_p_lane];",
            "    shl.b32 %tmp_u0, %p01, 16;          mov.b32 %p0, %tmp_u0;",
            "    and.b32 %tmp_u0, %p01, 0xFFFF0000;  mov.b32 %p1, %tmp_u0;",
            "    shl.b32 %tmp_u0, %p23, 16;          mov.b32 %p2, %tmp_u0;",
            "    and.b32 %tmp_u0, %p23, 0xFFFF0000;  mov.b32 %p3, %tmp_u0;",
        ]
    )
    if use_kahan:
        lines.append("    ld.global.u32 %cq_raw, [%rd_cq_lane];")
    lines.extend(
        [
            "    @%p_gf32 bra.uni LOAD_GF32_FAST;",
            "    ld.global.v2.u32 {%g01, %g23}, [%rd_g_lane];",
            "    shl.b32 %tmp_u0, %g01, 16;          mov.b32 %g0, %tmp_u0;",
            "    and.b32 %tmp_u0, %g01, 0xFFFF0000;  mov.b32 %g1, %tmp_u0;",
            "    shl.b32 %tmp_u0, %g23, 16;          mov.b32 %g2, %tmp_u0;",
            "    and.b32 %tmp_u0, %g23, 0xFFFF0000;  mov.b32 %g3, %tmp_u0;",
            "    bra.uni AFTER_LOAD;",
            "LOAD_GF32_FAST:",
            "    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%rd_g_lane];",
            "    bra.uni AFTER_LOAD;",
            "TAIL_LOAD:",
        ]
    )
    if use_kahan:
        lines.append("    mov.u32 %cq_raw, 0;")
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
            ]
        )
        if use_kahan:
            lines.extend(
                [
                    "    mov.u32 %tmp_u0, 0;",
                    f"    @%p_valid{k} ld.global.u8 %tmp_u0, [%rd_cq_lane + {k}];",
                    f"    shl.b32 %tmp_u0, %tmp_u0, {8 * k};" if k > 0 else "    // byte 0",
                    "    or.b32 %cq_raw, %cq_raw, %tmp_u0;",
                ]
            )
        lines.extend(
            [
                f"    @!%p_valid{k} bra SKIP_G_TAIL_{k};",
                f"    @%p_gf32 bra LOAD_GF32_TAIL_{k};",
                f"    ld.global.u16 %tmp_h0, [%rd_g_lane + {2 * k}];",
                f"    cvt.f32.bf16 %g{k}, %tmp_h0;",
                f"    bra SKIP_G_TAIL_{k};",
                f"LOAD_GF32_TAIL_{k}:",
                f"    ld.global.f32 %g{k}, [%rd_g_lane + {4 * k}];",
                f"SKIP_G_TAIL_{k}:",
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
        ]
    )
    if use_cautious:
        # Compute sign-alignment predicates m_k * g_k > 0 BEFORE squaring v_g01/v_g23.
        lines.extend(
            [
                "    mul.rn.f32x2 %v_k0, %v_m01, %v_g01;",
                "    mul.rn.f32x2 %v_k1, %v_m23, %v_g23;",
                "    mov.b64 {%tmp_f0, %tmp_f1}, %v_k0;",
                "    mov.b64 {%tmp_f2, %tmp_f3}, %v_k1;",
                "    setp.gt.f32 %p_ca0, %tmp_f0, 0f00000000;",
                "    setp.gt.f32 %p_ca1, %tmp_f1, 0f00000000;",
                "    setp.gt.f32 %p_ca2, %tmp_f2, 0f00000000;",
                "    setp.gt.f32 %p_ca3, %tmp_f3, 0f00000000;",
            ]
        )
        if is_caut_blk:
            lines.extend(
                [
                    "    selp.u32 %c_cnt, 1, 0, %p_ca0;",
                    "    selp.u32 %tmp_u0, 1, 0, %p_ca1; add.u32 %c_cnt, %c_cnt, %tmp_u0;",
                    "    selp.u32 %tmp_u0, 1, 0, %p_ca2; add.u32 %c_cnt, %c_cnt, %tmp_u0;",
                    "    selp.u32 %tmp_u0, 1, 0, %p_ca3; add.u32 %c_cnt, %c_cnt, %tmp_u0;",
                    "    redux.sync.add.u32 %c_cnt, %c_cnt, 0xffffffff;",
                    "    sub.u32 %tmp_u0, %numel, %base;",
                    "    min.u32 %tmp_u0, %tmp_u0, 128;",
                    "    cvt.rn.f32.u32 %f_nvalid, %tmp_u0;",
                    "    setp.gt.u32 %p_b0, %c_cnt, 0;",
                    "    max.u32 %tmp_u1, %c_cnt, 1;",
                    "    cvt.rn.f32.u32 %tmp_f0, %tmp_u1;",
                    "    rcp.approx.ftz.f32 %tmp_f0, %tmp_f0;",
                    "    mul.f32 %tmp_f0, %f_nvalid, %tmp_f0;",
                    f"    min.f32 %tmp_f0, %tmp_f0, {cap4_hex};",
                    "    selp.f32 %c_scale, %tmp_f0, 0f00000000, %p_b0;",
                    "    and.b32 %tmp_u0, %t_flags, 1;",
                    "    setp.ne.u32 %p_caut, %tmp_u0, 0;",
                ]
            )

    lines.extend(
        [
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
            "    mov.b64 {%m0, %m1}, %v_m01;",
            "    mov.b64 {%m2, %m3}, %v_m23;",
        ]
    )
    if use_cautious:
        for k in range(4):
            lines.extend(
                [
                    f"    mul.f32 %tmp_f{k}, %m{k}, %c_scale;",
                    f"    selp.f32 %tmp_f{k}, %tmp_f{k}, 0f00000000, %p_ca{k};",
                    f"    selp.f32 %tmp_f{k}, %tmp_f{k}, %m{k}, %p_caut;",
                ]
            )
        lines.extend(
            [
                "    mov.b64 %v_k0, {%tmp_f0, %tmp_f1};",
                "    mov.b64 %v_k1, {%tmp_f2, %tmp_f3};",
                "    mul.rn.f32x2 %v_invd01, %v_k0, %v_invd01;",
                "    mul.rn.f32x2 %v_invd23, %v_k1, %v_invd23;",
            ]
        )
    else:
        lines.extend(
            [
                "    mul.rn.f32x2 %v_invd01, %v_m01, %v_invd01;",
                "    mul.rn.f32x2 %v_invd23, %v_m23, %v_invd23;",
            ]
        )

    if use_kahan:
        # Exact per-element ULP-relative Kahan decode:
        #   p_eff = f32(w_old) + (f32(int8(c_old)) * (1/127)) * half_ulp(w_old)
        # ZERO s_c scale tensor, exact across ALL 65,536 BF16 bit patterns (normal, subnormal, zero, Inf/NaN).
        for k in range(4):
            lines.extend(
                [
                    f"    bfe.s32 %tmp_s0, %cq_raw, {8 * k}, 8;",
                    "    cvt.rn.f32.s32 %tmp_f0, %tmp_s0;",
                    f"    mul.f32 %tmp_f0, %tmp_f0, {inv_127_hex};",
                    f"    mov.b32 %tmp_u0, %p{k};",
                    "    bfe.u32 %tmp_u0, %tmp_u0, 23, 8;",
                    "    setp.lt.u32 %p_b0, %tmp_u0, 9;",
                    "    setp.lt.u32 %p_fin, %tmp_u0, 255;",
                    "    sub.u32 %tmp_u1, %tmp_u0, 8;",
                    "    shl.b32 %tmp_u1, %tmp_u1, 23;",
                    "    max.u32 %tmp_u2, %tmp_u0, 1;",
                    "    add.u32 %tmp_u2, %tmp_u2, 14;",
                    "    shl.b32 %tmp_u2, 1, %tmp_u2;",
                    "    selp.u32 %tmp_u1, %tmp_u2, %tmp_u1, %p_b0;",
                    "    selp.u32 %tmp_u1, %tmp_u1, 0, %p_fin;",
                    "    mov.b32 %tmp_f1, %tmp_u1;",
                    f"    fma.rn.f32 %p{k}, %tmp_f0, %tmp_f1, %p{k};",
                ]
            )

    lines.extend(
        [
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
            "    abs.f32 %tmp_f0, %m0; abs.f32 %tmp_f1, %m1; max.f32 %am_lane, %tmp_f0, %tmp_f1;",
            "    abs.f32 %tmp_f2, %m2; abs.f32 %tmp_f3, %m3; max.f32 %tmp_f2, %tmp_f2, %tmp_f3;",
            "    max.f32 %am_lane, %am_lane, %tmp_f2;",
            "    max.f32 %as_lane, %s0, %s1; max.f32 %tmp_f0, %s2, %s3; max.f32 %as_lane, %as_lane, %tmp_f0;",
        ]
    )

    _emit_v4_lowbias32(lines, "%rng_s", "%idx0")
    if eff_sr:
        _emit_bf16x2_pack(lines, "%pnew0", "%pnew1", "%rng_s", "%o01", stochastic=True, use_hw_cvt_rs=hw_rs)
        _emit_v4_pcg_lcg_step(lines, "%rng_s")
        lines.extend(
            [
                "    shr.u32 %tmp_u0, %rng_s, 16;",
                "    xor.b32 %rng_u0, %rng_s, %tmp_u0;",
            ]
        )
        _emit_bf16x2_pack(lines, "%pnew2", "%pnew3", "%rng_u0", "%o23", stochastic=True, use_hw_cvt_rs=hw_rs)
    else:
        _emit_bf16x2_pack(lines, "%pnew0", "%pnew1", "%rng_s", "%o01", stochastic=False, use_hw_cvt_rs=hw_rs)
        _emit_bf16x2_pack(lines, "%pnew2", "%pnew3", "%rng_s", "%o23", stochastic=False, use_hw_cvt_rs=hw_rs)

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
        ]
    )

    if use_kahan:
        # Exact per-element ULP-relative Kahan encode:
        #   r_new = p_new - f32(w_new)
        #   c_new = clamp(round_rn((r_new / half_ulp(w_new)) * 127.0), -127, 127)
        # Division-free exact power-of-2 bit math; ZERO warp reduction, ZERO s_c writes!
        lines.extend(
            [
                "    shl.b32 %tmp_u0, %o01, 16;          mov.b32 %p0, %tmp_u0;",
                "    and.b32 %tmp_u0, %o01, 0xFFFF0000;  mov.b32 %p1, %tmp_u0;",
                "    shl.b32 %tmp_u0, %o23, 16;          mov.b32 %p2, %tmp_u0;",
                "    and.b32 %tmp_u0, %o23, 0xFFFF0000;  mov.b32 %p3, %tmp_u0;",
                "    mov.u32 %cq_pack, 0;",
            ]
        )
        for k in range(4):
            lines.extend(
                [
                    f"    mov.b32 %tmp_u0, %p{k};",
                    f"    sub.f32 %tmp_f0, %pnew{k}, %p{k};",
                    "    bfe.u32 %tmp_u0, %tmp_u0, 23, 8;",
                    "    setp.lt.u32 %p_b0, %tmp_u0, 8;",
                    "    setp.lt.u32 %p_fin, %tmp_u0, 255;",
                    "    selp.f32 %tmp_f1, 0f47800000, 0f3F800000, %p_b0;",
                    "    mul.f32 %tmp_f0, %tmp_f0, %tmp_f1;",
                    "    max.u32 %tmp_u1, %tmp_u0, 1;",
                    "    sub.u32 %tmp_u2, 246, %tmp_u1;",
                    "    sub.u32 %tmp_u1, 262, %tmp_u0;",
                    "    selp.u32 %tmp_u1, %tmp_u2, %tmp_u1, %p_b0;",
                    "    shl.b32 %tmp_u1, %tmp_u1, 23;",
                    "    mov.b32 %tmp_f1, %tmp_u1;",
                    "    mul.f32 %tmp_f0, %tmp_f0, %tmp_f1;",
                    f"    mul.f32 %tmp_f0, %tmp_f0, {c127_hex};",
                    "    selp.f32 %tmp_f0, %tmp_f0, 0f00000000, %p_fin;",
                    f"    max.f32 %tmp_f0, %tmp_f0, {neg127_hex};",
                    f"    min.f32 %tmp_f0, %tmp_f0, {c127_hex};",
                    "    cvt.rni.s32.f32 %tmp_s0, %tmp_f0;",
                    "    and.b32 %tmp_u0, %tmp_s0, 0xFF;",
                    f"    shl.b32 %tmp_u0, %tmp_u0, {8 * k};" if k > 0 else "    // byte 0",
                    "    or.b32 %cq_pack, %cq_pack, %tmp_u0;",
                ]
            )
        lines.extend(
            [
                "    @!%p_full bra.uni TAIL_CQ_STORE;",
                "    st.global.u32 [%rd_cq_lane], %cq_pack;",
                "    bra.uni AFTER_CQ_STORE;",
                "TAIL_CQ_STORE:",
                "    and.b32 %tmp_u0, %cq_pack, 0xFF;",
                "    @%p_valid0 st.global.u8 [%rd_cq_lane + 0], %tmp_u0;",
                "    bfe.u32 %tmp_u0, %cq_pack, 8, 8;",
                "    @%p_valid1 st.global.u8 [%rd_cq_lane + 1], %tmp_u0;",
                "    bfe.u32 %tmp_u0, %cq_pack, 16, 8;",
                "    @%p_valid2 st.global.u8 [%rd_cq_lane + 2], %tmp_u0;",
                "    shr.u32 %tmp_u0, %cq_pack, 24;",
                "    @%p_valid3 st.global.u8 [%rd_cq_lane + 3], %tmp_u0;",
                "AFTER_CQ_STORE:",
            ]
        )

    lines.extend(
        [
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
        _emit_v4_pcg_lcg_u12(lines, "%rng_s", "%tmp_u0", "%u_12")
        _emit_v4_pcg_lcg_u12(lines, "%rng_s", "%tmp_u1", "%u_12b")
        lines.extend(
            [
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
        lines.extend(["EARLY_EXIT:", "    ret;"])
    lines.extend(["}", ""])
    return kname, "\n".join(lines)


def generate_fp32_master_adamw_mt_ptx(
    *,
    target: str,
    blocks_per_warp: int = ZIPSR_V4_EXT_BLOCKS_PER_WARP,
    use_pdl: bool = True,
    use_cautious: bool = False,
    cautious_mode: str = "per_tensor",
) -> tuple[str, str]:
    """Generate fused multi-tensor FP32-master AdamW PDL PTX 8.8 (64-byte descriptor).

    Descriptor layout (``<5Q4I2f``, 64 bytes, 16-byte aligned):
      +0 : p (u64, model parameter pointer — BF16 if flags&2 else FP32)
      +8 : g (u64, gradient pointer — BF16 if flags&4 else FP32)
      +16: w_master (u64, FP32 master pointer; equals p when flags&2 == 0)
      +24: m (u64, FP32 first-moment pointer)
      +32: v (u64, FP32 second-moment pointer)
      +40: t_blk_start (u32), +44: numel (u32)
      +48: flags (u32: bit0=cautious, bit1=p_is_bf16, bit2=g_is_bf16), +52: cnt_slot (u32)
      +56: lr_scale (f32), +60: wd_scale (f32)
    """
    c_mode = _validate_cautious_mode(cautious_mode)
    is_caut_pt = bool(use_cautious) and (c_mode == "per_tensor")
    is_caut_blk = bool(use_cautious) and (c_mode == "blockwise_clamped")
    cap4_hex = sq.f32_hex(CAUTIOUS_BLOCKWISE_SCALE_CAP)
    ca_tag = ("pt" if is_caut_pt else "bc") if use_cautious else "0"
    kname = f"sleek_fp32_master_adamw_mt_k{int(blocks_per_warp)}_pdl{int(use_pdl)}_ca{ca_tag}"

    lines: list[str] = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_desc,",
        "    .param .u64 p_blk_ends,",
    ]
    if is_caut_pt:
        lines.append("    .param .u64 p_c_cnt,")
    lines.extend(
        [
            "    .param .u32 p_num_tensors,",
            "    .param .u32 p_total_blocks,",
            "    .param .u64 p_lr,",
            "    .param .u64 p_inv_bc1,",
            "    .param .u64 p_inv_bc2,",
            "    .param .u64 p_clip_scale,",
            "    .param .f32 p_wd,",
            "    .param .f32 p_b1,",
            "    .param .f32 p_b2,",
            "    .param .f32 p_eps",
            ") {",
            "    .reg .pred %p_l0, %p_loop, %p_full, %p_align, %p_valid<4>, %p_pbf16, %p_gbf16;",
        ]
    )
    if use_cautious:
        lines.append("    .reg .pred %p_caut, %p_ca<4>, %p_b0;")
    lines.extend(
        [
            "    .reg .b16 %h_tmp;",
            "    .reg .b32 %g01, %g23, %o01, %o23;",
            "    .reg .u32 %r_tid, %r_ctaid, %lane, %warp_local, %blk_start, %blk_end_w, %g_blk, %blk_id, %base, %idx0, %numel;",
            "    .reg .u32 %ntensors, %tot_blks, %bs_lo, %bs_hi, %bs_mid, %bs_val, %t_blk_start, %cur_t_end, %t_idx, %t_flags, %tmp_u<4>;",
            "    .reg .u64 %rd_desc, %rd_ends, %rd_p, %rd_g, %rd_w, %rd_m, %rd_v, %rd_sc, %rd_c, %tmp_rd0;",
            "    .reg .u64 %rd_w_l, %rd_m_l, %rd_v_l, %rd_p_l, %rd_g_l;",
            "    .reg .b64 %v_w01, %v_w23, %v_m01, %v_m23, %v_v01, %v_v23, %v_g01, %v_g23, %v_k0, %v_k1;",
            "    .reg .f32 %lr, %lr_scale, %wd_scale, %lr_eff, %wd_eff, %inv_bc1, %inv_bc2, %s_inv_bc2, %clip_s;",
            "    .reg .f32 %wd, %b1, %b2, %one_m_b1_c, %one_m_b2_c2, %eps, %decay, %neg_lr_inv_bc1;",
            "    .reg .f32 %w<4>, %g<4>, %m<4>, %v<4>, %mupd<4>, %tmp_f<4>;",
        ]
    )
    if use_cautious:
        lines.extend(
            [
                "    .reg .u32 %c_cnt;",
                "    .reg .f32 %f_nvalid, %c_scale;",
            ]
        )
    if is_caut_pt:
        lines.extend(
            [
                "    .reg .u32 %cnt_slot;",
                "    .reg .u64 %rd_ccnt;",
            ]
        )

    lines.extend(
        [
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    and.b32 %lane, %r_tid, 31;",
            "    shr.u32 %warp_local, %r_tid, 5;",
            "    shl.b32 %tmp_u0, %r_ctaid, 2;",
            "    add.u32 %tmp_u0, %tmp_u0, %warp_local;",
            f"    mul.lo.u32 %blk_start, %tmp_u0, {int(blocks_per_warp)};"
            if int(blocks_per_warp) > 1
            else "    mov.u32 %blk_start, %tmp_u0;",
            f"    add.u32 %blk_end_w, %blk_start, {int(blocks_per_warp)};",
            "    ld.param.u32 %tot_blks, [p_total_blocks];",
            "    setp.ge.u32 %p_l0, %blk_start, %tot_blks;",
            "    @%p_l0 bra.uni EARLY_EXIT;",
            "    min.u32 %blk_end_w, %blk_end_w, %tot_blks;",
            "    ld.param.f32 %wd, [p_wd];",
            "    ld.param.f32 %b1, [p_b1];",
            "    ld.param.f32 %b2, [p_b2];",
            "    ld.param.f32 %eps, [p_eps];",
        ]
    )
    if is_caut_pt:
        lines.append("    ld.param.u64 %rd_ccnt, [p_c_cnt];")
    if use_pdl:
        lines.append("    griddepcontrol.wait;")

    lines.extend(
        [
            "    ld.param.u64 %rd_sc, [p_lr];         ld.global.f32 %lr, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc1];    ld.global.f32 %inv_bc1, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_inv_bc2];    ld.global.f32 %inv_bc2, [%rd_sc];",
            "    ld.param.u64 %rd_sc, [p_clip_scale]; ld.global.f32 %clip_s, [%rd_sc];",
            "    sub.f32 %tmp_f0, 0f3F800000, %b1;",
            "    mul.f32 %one_m_b1_c, %tmp_f0, %clip_s;",
            "    sub.f32 %tmp_f0, 0f3F800000, %b2;",
            "    mul.f32 %tmp_f1, %clip_s, %clip_s;",
            "    mul.f32 %one_m_b2_c2, %tmp_f0, %tmp_f1;",
            "    sqrt.rn.f32 %s_inv_bc2, %inv_bc2;",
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
            f"    mul.wide.u32 %tmp_rd0, %t_idx, {FP32_MT_DESC_BYTES};",
            "    add.u64 %rd_c, %rd_desc, %tmp_rd0;",
            "    ld.global.nc.v2.u64 {%rd_p, %rd_g}, [%rd_c + 0];",
            "    ld.global.nc.v2.u64 {%rd_w, %rd_m}, [%rd_c + 16];",
            "    ld.global.nc.u64 %rd_v, [%rd_c + 32];",
            "    ld.global.nc.v2.u32 {%t_blk_start, %numel}, [%rd_c + 40];",
            "    ld.global.nc.v4.u32 {%t_flags, %tmp_u0, %tmp_u1, %tmp_u2}, [%rd_c + 48];",
            "    mov.b32 %lr_scale, %tmp_u1;",
            "    mov.b32 %wd_scale, %tmp_u2;",
            "    and.b32 %tmp_u1, %t_flags, 2; setp.ne.u32 %p_pbf16, %tmp_u1, 0;",
            "    and.b32 %tmp_u1, %t_flags, 4; setp.ne.u32 %p_gbf16, %tmp_u1, 0;",
        ]
    )
    if is_caut_pt:
        lines.extend(
            [
                "    mov.u32 %cnt_slot, %tmp_u0;",
                "    and.b32 %tmp_u0, %t_flags, 1;",
                "    setp.ne.u32 %p_caut, %tmp_u0, 0;",
                "    mov.f32 %c_scale, 0f3F800000;",
                "    @!%p_caut bra.uni FP32_CAUT_SCALE_DONE;",
                "    mul.wide.u32 %tmp_rd0, %cnt_slot, 4;",
                "    add.u64 %rd_c, %rd_ccnt, %tmp_rd0;",
            ]
        )
        _emit_per_tensor_cautious_scale(lines, "%rd_c", "%numel")
        lines.append("FP32_CAUT_SCALE_DONE:")

    lines.extend(
        [
            "    mul.f32 %lr_eff, %lr, %lr_scale;",
            "    mul.f32 %wd_eff, %wd, %wd_scale;",
            "    mul.f32 %tmp_f0, %lr_eff, %wd_eff;",
            "    sub.f32 %decay, 0f3F800000, %tmp_f0;",
            "    mul.f32 %neg_lr_inv_bc1, %lr_eff, %inv_bc1;",
            "    neg.f32 %neg_lr_inv_bc1, %neg_lr_inv_bc1;",
            "    sub.u32 %blk_id, %g_blk, %t_blk_start;",
            "    shl.b32 %base, %blk_id, 7;",
            "    shl.b32 %tmp_u0, %lane, 2;",
            "    add.u32 %idx0, %base, %tmp_u0;",
            "    mul.wide.u32 %tmp_rd0, %idx0, 4;",
            "    add.u64 %rd_w_l, %rd_w, %tmp_rd0;",
            "    add.u64 %rd_m_l, %rd_m, %tmp_rd0;",
            "    add.u64 %rd_v_l, %rd_v, %tmp_rd0;",
            "    @%p_pbf16 bra.uni P_IS_BF16_ADDR;",
            "    add.u64 %rd_p_l, %rd_p, %tmp_rd0;",
            "    bra.uni G_ADDR_CALC;",
            "P_IS_BF16_ADDR:",
            "    mul.wide.u32 %tmp_rd0, %idx0, 2;",
            "    add.u64 %rd_p_l, %rd_p, %tmp_rd0;",
            "G_ADDR_CALC:",
            "    @%p_gbf16 bra.uni G_IS_BF16_ADDR;",
            "    mul.wide.u32 %tmp_rd0, %idx0, 4;",
            "    add.u64 %rd_g_l, %rd_g, %tmp_rd0;",
            "    bra.uni LOAD_ELEMS;",
            "G_IS_BF16_ADDR:",
            "    mul.wide.u32 %tmp_rd0, %idx0, 2;",
            "    add.u64 %rd_g_l, %rd_g, %tmp_rd0;",
            "LOAD_ELEMS:",
            "    or.b64 %tmp_rd0, %rd_p, %rd_g;",
            "    or.b64 %tmp_rd0, %tmp_rd0, %rd_w;",
            "    or.b64 %tmp_rd0, %tmp_rd0, %rd_m;",
            "    or.b64 %tmp_rd0, %tmp_rd0, %rd_v;",
            "    cvt.u32.u64 %tmp_u0, %tmp_rd0;",
            "    and.b32 %tmp_u0, %tmp_u0, 15;",
            "    setp.eq.u32 %p_align, %tmp_u0, 0;",
            "    add.u32 %tmp_u0, %base, 128;",
            "    setp.le.u32 %p_full, %tmp_u0, %numel;",
            "    and.pred %p_full, %p_full, %p_align;",
            "    @!%p_full bra.uni TAIL_PATH;",
            "",
            "    // --- 16-byte-aligned interior fast path (v4.f32 / v2.u32 + .f32x2 SIMD + exact sqrt.rn/div.rn) ---",
            "    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%rd_w_l];",
            "    ld.global.v4.f32 {%m0, %m1, %m2, %m3}, [%rd_m_l];",
            "    ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%rd_v_l];",
            "    @%p_gbf16 bra.uni FAST_LOAD_GBF16;",
            "    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%rd_g_l];",
            "    bra.uni FAST_COMPUTE;",
            "FAST_LOAD_GBF16:",
            "    ld.global.v2.u32 {%g01, %g23}, [%rd_g_l];",
            "    shl.b32 %tmp_u0, %g01, 16;          mov.b32 %g0, %tmp_u0;",
            "    and.b32 %tmp_u0, %g01, 0xFFFF0000;  mov.b32 %g1, %tmp_u0;",
            "    shl.b32 %tmp_u0, %g23, 16;          mov.b32 %g2, %tmp_u0;",
            "    and.b32 %tmp_u0, %g23, 0xFFFF0000;  mov.b32 %g3, %tmp_u0;",
            "FAST_COMPUTE:",
            "    mov.b64 %v_m01, {%m0, %m1};",
            "    mov.b64 %v_m23, {%m2, %m3};",
            "    mov.b64 %v_g01, {%g0, %g1};",
            "    mov.b64 %v_g23, {%g2, %g3};",
            "    mov.b64 %v_k0, {%b1, %b1};",
            "    mov.b64 %v_k1, {%one_m_b1_c, %one_m_b1_c};",
            "    mul.rn.f32x2 %v_m01, %v_k0, %v_m01;",
            "    mul.rn.f32x2 %v_m23, %v_k0, %v_m23;",
            "    fma.rn.f32x2 %v_m01, %v_k1, %v_g01, %v_m01;",
            "    fma.rn.f32x2 %v_m23, %v_k1, %v_g23, %v_m23;",
            "    mov.b64 {%m0, %m1}, %v_m01;",
            "    mov.b64 {%m2, %m3}, %v_m23;",
            "    st.global.v4.f32 [%rd_m_l], {%m0, %m1, %m2, %m3};",
        ]
    )
    if use_cautious:
        lines.extend(
            [
                "    mul.rn.f32x2 %v_k0, %v_m01, %v_g01;",
                "    mul.rn.f32x2 %v_k1, %v_m23, %v_g23;",
                "    mov.b64 {%tmp_f0, %tmp_f1}, %v_k0;",
                "    mov.b64 {%tmp_f2, %tmp_f3}, %v_k1;",
                "    setp.gt.f32 %p_ca0, %tmp_f0, 0f00000000;",
                "    setp.gt.f32 %p_ca1, %tmp_f1, 0f00000000;",
                "    setp.gt.f32 %p_ca2, %tmp_f2, 0f00000000;",
                "    setp.gt.f32 %p_ca3, %tmp_f3, 0f00000000;",
            ]
        )
    lines.extend(
        [
            "    mul.rn.f32x2 %v_g01, %v_g01, %v_g01;",
            "    mul.rn.f32x2 %v_g23, %v_g23, %v_g23;",
            "    mov.b64 %v_v01, {%v0, %v1};",
            "    mov.b64 %v_v23, {%v2, %v3};",
            "    mov.b64 %v_k0, {%b2, %b2};",
            "    mov.b64 %v_k1, {%one_m_b2_c2, %one_m_b2_c2};",
            "    mul.rn.f32x2 %v_v01, %v_k0, %v_v01;",
            "    mul.rn.f32x2 %v_v23, %v_k0, %v_v23;",
            "    fma.rn.f32x2 %v_v01, %v_k1, %v_g01, %v_v01;",
            "    fma.rn.f32x2 %v_v23, %v_k1, %v_g23, %v_v23;",
            "    mov.b64 {%v0, %v1}, %v_v01;",
            "    mov.b64 {%v2, %v3}, %v_v23;",
            "    max.f32 %v0, %v0, 0f00000000;",
            "    max.f32 %v1, %v1, 0f00000000;",
            "    max.f32 %v2, %v2, 0f00000000;",
            "    max.f32 %v3, %v3, 0f00000000;",
            "    st.global.v4.f32 [%rd_v_l], {%v0, %v1, %v2, %v3};",
        ]
    )
    if use_cautious:
        if is_caut_blk:
            lines.extend(
                [
                    "    selp.u32 %c_cnt, 1, 0, %p_ca0;",
                    "    selp.u32 %tmp_u0, 1, 0, %p_ca1; add.u32 %c_cnt, %c_cnt, %tmp_u0;",
                    "    selp.u32 %tmp_u0, 1, 0, %p_ca2; add.u32 %c_cnt, %c_cnt, %tmp_u0;",
                    "    selp.u32 %tmp_u0, 1, 0, %p_ca3; add.u32 %c_cnt, %c_cnt, %tmp_u0;",
                    "    redux.sync.add.u32 %c_cnt, %c_cnt, 0xffffffff;",
                    "    setp.gt.u32 %p_b0, %c_cnt, 0;",
                    "    max.u32 %tmp_u1, %c_cnt, 1;",
                    "    cvt.rn.f32.u32 %tmp_f0, %tmp_u1;",
                    "    rcp.approx.ftz.f32 %tmp_f0, %tmp_f0;",
                    "    mul.f32 %tmp_f0, 0f43000000, %tmp_f0;",
                    f"    min.f32 %tmp_f0, %tmp_f0, {cap4_hex};",
                    "    selp.f32 %c_scale, %tmp_f0, 0f00000000, %p_b0;",
                    "    and.b32 %tmp_u0, %t_flags, 1;",
                    "    setp.ne.u32 %p_caut, %tmp_u0, 0;",
                ]
            )
        lines.extend(
            [
                "    mov.b64 %v_k0, {%c_scale, %c_scale};",
                "    mul.rn.f32x2 %v_k1, %v_m01, %v_k0;",
                "    mov.b64 {%tmp_f0, %tmp_f1}, %v_k1;",
                "    selp.f32 %tmp_f0, %tmp_f0, 0f00000000, %p_ca0;",
                "    selp.f32 %mupd0, %tmp_f0, %m0, %p_caut;",
                "    selp.f32 %tmp_f1, %tmp_f1, 0f00000000, %p_ca1;",
                "    selp.f32 %mupd1, %tmp_f1, %m1, %p_caut;",
                "    mul.rn.f32x2 %v_k1, %v_m23, %v_k0;",
                "    mov.b64 {%tmp_f2, %tmp_f3}, %v_k1;",
                "    selp.f32 %tmp_f2, %tmp_f2, 0f00000000, %p_ca2;",
                "    selp.f32 %mupd2, %tmp_f2, %m2, %p_caut;",
                "    selp.f32 %tmp_f3, %tmp_f3, 0f00000000, %p_ca3;",
                "    selp.f32 %mupd3, %tmp_f3, %m3, %p_caut;",
            ]
        )
    else:
        for k in range(4):
            lines.append(f"    mov.f32 %mupd{k}, %m{k};")
    lines.extend(
        [
            "    sqrt.rn.f32 %tmp_f0, %v0;",
            "    sqrt.rn.f32 %tmp_f1, %v1;",
            "    sqrt.rn.f32 %tmp_f2, %v2;",
            "    sqrt.rn.f32 %tmp_f3, %v3;",
            "    mov.b64 %v_v01, {%tmp_f0, %tmp_f1};",
            "    mov.b64 %v_v23, {%tmp_f2, %tmp_f3};",
            "    mov.b64 %v_k0, {%s_inv_bc2, %s_inv_bc2};",
            "    mov.b64 %v_k1, {%eps, %eps};",
            "    fma.rn.f32x2 %v_v01, %v_v01, %v_k0, %v_k1;",
            "    fma.rn.f32x2 %v_v23, %v_v23, %v_k0, %v_k1;",
            "    mov.b64 {%tmp_f0, %tmp_f1}, %v_v01;",
            "    mov.b64 {%tmp_f2, %tmp_f3}, %v_v23;",
            "    div.rn.f32 %tmp_f0, %mupd0, %tmp_f0;",
            "    div.rn.f32 %tmp_f1, %mupd1, %tmp_f1;",
            "    div.rn.f32 %tmp_f2, %mupd2, %tmp_f2;",
            "    div.rn.f32 %tmp_f3, %mupd3, %tmp_f3;",
            "    mov.b64 %v_w01, {%w0, %w1};",
            "    mov.b64 %v_w23, {%w2, %w3};",
            "    mov.b64 %v_g01, {%tmp_f0, %tmp_f1};",
            "    mov.b64 %v_g23, {%tmp_f2, %tmp_f3};",
            "    mov.b64 %v_k0, {%decay, %decay};",
            "    mov.b64 %v_k1, {%neg_lr_inv_bc1, %neg_lr_inv_bc1};",
            "    mul.rn.f32x2 %v_w01, %v_w01, %v_k0;",
            "    mul.rn.f32x2 %v_w23, %v_w23, %v_k0;",
            "    fma.rn.f32x2 %v_w01, %v_g01, %v_k1, %v_w01;",
            "    fma.rn.f32x2 %v_w23, %v_g23, %v_k1, %v_w23;",
            "    mov.b64 {%w0, %w1}, %v_w01;",
            "    mov.b64 {%w2, %w3}, %v_w23;",
            "    st.global.v4.f32 [%rd_w_l], {%w0, %w1, %w2, %w3};",
            "    @!%p_pbf16 bra.uni BLK_NEXT;",
            "    cvt.rn.bf16x2.f32 %o01, %w1, %w0;",
            "    cvt.rn.bf16x2.f32 %o23, %w3, %w2;",
            "    st.global.v2.u32 [%rd_p_l], {%o01, %o23};",
            "    bra.uni BLK_NEXT;",
            "",
            "TAIL_PATH:",
        ]
    )
    for k in range(4):
        lines.extend(
            [
                f"    add.u32 %tmp_u0, %idx0, {k};",
                f"    setp.lt.u32 %p_valid{k}, %tmp_u0, %numel;",
                f"    mov.f32 %w{k}, 0f00000000;",
                f"    mov.f32 %m{k}, 0f00000000;",
                f"    mov.f32 %v{k}, 0f00000000;",
                f"    mov.f32 %g{k}, 0f00000000;",
                f"    @%p_valid{k} ld.global.f32 %w{k}, [%rd_w_l + {4 * k}];",
                f"    @%p_valid{k} ld.global.f32 %m{k}, [%rd_m_l + {4 * k}];",
                f"    @%p_valid{k} ld.global.f32 %v{k}, [%rd_v_l + {4 * k}];",
                f"    @!%p_valid{k} bra SKIP_G_{k};",
                f"    @%p_gbf16 bra LOAD_GBF16_{k};",
                f"    ld.global.f32 %g{k}, [%rd_g_l + {4 * k}];",
                f"    bra SKIP_G_{k};",
                f"LOAD_GBF16_{k}:",
                f"    ld.global.u16 %h_tmp, [%rd_g_l + {2 * k}];",
                f"    cvt.f32.bf16 %g{k}, %h_tmp;",
                f"SKIP_G_{k}:",
                f"    mul.f32 %m{k}, %b1, %m{k};",
                f"    fma.rn.f32 %m{k}, %one_m_b1_c, %g{k}, %m{k};",
                f"    mul.f32 %tmp_f0, %g{k}, %g{k};",
                f"    mul.f32 %v{k}, %b2, %v{k};",
                f"    fma.rn.f32 %v{k}, %one_m_b2_c2, %tmp_f0, %v{k};",
                f"    max.f32 %v{k}, %v{k}, 0f00000000;",
            ]
        )

    if use_cautious:
        lines.extend(
            [
                "    mul.f32 %tmp_f0, %m0, %g0; setp.gt.f32 %p_ca0, %tmp_f0, 0f00000000;",
                "    mul.f32 %tmp_f1, %m1, %g1; setp.gt.f32 %p_ca1, %tmp_f1, 0f00000000;",
                "    mul.f32 %tmp_f2, %m2, %g2; setp.gt.f32 %p_ca2, %tmp_f2, 0f00000000;",
                "    mul.f32 %tmp_f3, %m3, %g3; setp.gt.f32 %p_ca3, %tmp_f3, 0f00000000;",
            ]
        )
        if is_caut_blk:
            lines.extend(
                [
                    "    selp.u32 %c_cnt, 1, 0, %p_ca0;",
                    "    selp.u32 %tmp_u0, 1, 0, %p_ca1; add.u32 %c_cnt, %c_cnt, %tmp_u0;",
                    "    selp.u32 %tmp_u0, 1, 0, %p_ca2; add.u32 %c_cnt, %c_cnt, %tmp_u0;",
                    "    selp.u32 %tmp_u0, 1, 0, %p_ca3; add.u32 %c_cnt, %c_cnt, %tmp_u0;",
                    "    redux.sync.add.u32 %c_cnt, %c_cnt, 0xffffffff;",
                    "    sub.u32 %tmp_u0, %numel, %base;",
                    "    min.u32 %tmp_u0, %tmp_u0, 128;",
                    "    cvt.rn.f32.u32 %f_nvalid, %tmp_u0;",
                    "    setp.gt.u32 %p_b0, %c_cnt, 0;",
                    "    max.u32 %tmp_u1, %c_cnt, 1;",
                    "    cvt.rn.f32.u32 %tmp_f0, %tmp_u1;",
                    "    rcp.approx.ftz.f32 %tmp_f0, %tmp_f0;",
                    "    mul.f32 %tmp_f0, %f_nvalid, %tmp_f0;",
                    f"    min.f32 %tmp_f0, %tmp_f0, {cap4_hex};",
                    "    selp.f32 %c_scale, %tmp_f0, 0f00000000, %p_b0;",
                    "    and.b32 %tmp_u0, %t_flags, 1;",
                    "    setp.ne.u32 %p_caut, %tmp_u0, 0;",
                ]
            )
        for k in range(4):
            lines.extend(
                [
                    f"    mul.f32 %tmp_f0, %m{k}, %c_scale;",
                    f"    selp.f32 %tmp_f0, %tmp_f0, 0f00000000, %p_ca{k};",
                    f"    selp.f32 %mupd{k}, %tmp_f0, %m{k}, %p_caut;",
                ]
            )
    else:
        for k in range(4):
            lines.append(f"    mov.f32 %mupd{k}, %m{k};")

    for k in range(4):
        lines.extend(
            [
                f"    sqrt.rn.f32 %tmp_f0, %v{k};",
                "    fma.rn.f32 %tmp_f0, %tmp_f0, %s_inv_bc2, %eps;",
                f"    div.rn.f32 %tmp_f1, %mupd{k}, %tmp_f0;",
                f"    mul.f32 %w{k}, %w{k}, %decay;",
                f"    fma.rn.f32 %w{k}, %tmp_f1, %neg_lr_inv_bc1, %w{k};",
                f"    @%p_valid{k} st.global.f32 [%rd_w_l + {4 * k}], %w{k};",
                f"    @%p_valid{k} st.global.f32 [%rd_m_l + {4 * k}], %m{k};",
                f"    @%p_valid{k} st.global.f32 [%rd_v_l + {4 * k}], %v{k};",
                f"    @!%p_valid{k} bra SKIP_P_{k};",
                f"    @!%p_pbf16 bra SKIP_P_{k};",
                f"    cvt.rn.bf16.f32 %h_tmp, %w{k};",
                f"    st.global.u16 [%rd_p_l + {2 * k}], %h_tmp;",
                f"SKIP_P_{k}:",
            ]
        )

    lines.append("BLK_NEXT:")
    if int(blocks_per_warp) > 1:
        lines.extend(
            [
                "    add.u32 %g_blk, %g_blk, 1;",
                "    setp.lt.u32 %p_loop, %g_blk, %blk_end_w;",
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
        lines.extend(["EARLY_EXIT:", "    ret;"])
    lines.extend(["}", ""])
    return kname, "\n".join(lines)


def generate_cast_bf16_to_f32_ptx(*, target: str) -> tuple[str, str]:
    """Minimal pure-PTX BF16 -> FP32 copy for zero-host-sync master-weight initialization."""
    kname = "sleek_zipsr_cast_bf16_to_f32"
    lines = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_src,",
        "    .param .u64 p_dst,",
        "    .param .u32 p_numel",
        ") {",
        "    .reg .pred %p_oob;",
        "    .reg .b16 %h0;",
        "    .reg .f32 %f0;",
        "    .reg .u32 %idx, %numel;",
        "    .reg .u64 %rd_src, %rd_dst, %off2, %off4;",
        "    mov.u32 %idx, %ctaid.x;",
        "    shl.b32 %idx, %idx, 8;",
        "    mov.u32 %numel, %tid.x;",
        "    add.u32 %idx, %idx, %numel;",
        "    ld.param.u32 %numel, [p_numel];",
        "    setp.ge.u32 %p_oob, %idx, %numel;",
        "    @%p_oob bra EXIT;",
        "    ld.param.u64 %rd_src, [p_src];",
        "    ld.param.u64 %rd_dst, [p_dst];",
        "    mul.wide.u32 %off2, %idx, 2;",
        "    mul.wide.u32 %off4, %idx, 4;",
        "    add.u64 %rd_src, %rd_src, %off2;",
        "    add.u64 %rd_dst, %rd_dst, %off4;",
        "    ld.global.u16 %h0, [%rd_src];",
        "    cvt.f32.bf16 %f0, %h0;",
        "    st.global.f32 [%rd_dst], %f0;",
        "EXIT:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def generate_zero_u32_ptx(*, target: str, use_pdl: bool = True) -> tuple[str, str]:
    """Minimal pure-PTX PDL-safe uint32 buffer zeroing kernel (for ParameterizedGraph Cautious count reset)."""
    kname = f"sleek_zipsr_zero_u32_pdl{int(use_pdl)}"
    lines = [
        ".version 8.8",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dst,",
        "    .param .u32 p_numel",
        ") {",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %idx, %numel;",
        "    .reg .u64 %rd_dst, %off4;",
        "    mov.u32 %idx, %ctaid.x;",
        "    shl.b32 %idx, %idx, 7;",
        "    mov.u32 %numel, %tid.x;",
        "    add.u32 %idx, %idx, %numel;",
        "    ld.param.u32 %numel, [p_numel];",
        "    setp.ge.u32 %p_oob, %idx, %numel;",
        "    @%p_oob bra.uni EARLY_EXIT;",
        "    ld.param.u64 %rd_dst, [p_dst];",
        *(["    griddepcontrol.wait;"] if use_pdl else []),
        "    mul.wide.u32 %off4, %idx, 4;",
        "    add.u64 %rd_dst, %rd_dst, %off4;",
        "    st.global.u32 [%rd_dst], 0;",
        *(["    griddepcontrol.launch_dependents;"] if use_pdl else []),
        "    ret;",
        "EARLY_EXIT:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


@functools.lru_cache(maxsize=32)
def compile_zero_u32_cubin(
    target: str,
    use_pdl: bool = True,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    kname, ptx = generate_zero_u32_ptx(target=target, use_pdl=use_pdl)
    cubin, stats = sleek.compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill, lint=True)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=64)
def compile_zipsr_cautious_count_cubin(
    target: str,
    multi_tensor: bool = True,
    allow_spill: bool = False,
    blocks_per_warp: int = ZIPSR_V4_EXT_BLOCKS_PER_WARP,
    use_pdl: bool = True,
    scalar_abi: str = "sleek",
) -> tuple[str, bytes, dict[str, int], str]:
    kname, ptx = generate_zipsr_cautious_count_ptx(
        target=target,
        multi_tensor=multi_tensor,
        blocks_per_warp=blocks_per_warp,
        use_pdl=use_pdl,
        scalar_abi=scalar_abi,
    )
    cubin, stats = sleek.compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill, lint=True)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=128)
def compile_zipsr_v4_ext_cubin(
    target: str,
    stochastic_rounding: bool,
    use_hw_cvt_rs: bool | None = None,
    allow_spill: bool = False,
    multi_tensor: bool = True,
    blocks_per_warp: int = ZIPSR_V4_EXT_BLOCKS_PER_WARP,
    use_pdl: bool = True,
    use_kahan: bool = False,
    use_cautious: bool = False,
    cautious_mode: str = "per_tensor",
    scalar_abi: str = "sleek",
) -> tuple[str, bytes, dict[str, int], str]:
    kname, ptx = generate_zipsr_v4_ext_ptx(
        target=target,
        stochastic_rounding=stochastic_rounding,
        use_hw_cvt_rs=use_hw_cvt_rs,
        multi_tensor=multi_tensor,
        blocks_per_warp=blocks_per_warp,
        use_pdl=use_pdl,
        use_kahan=use_kahan,
        use_cautious=use_cautious,
        cautious_mode=cautious_mode,
        scalar_abi=scalar_abi,
    )
    cubin, stats = sleek.compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill, lint=True)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=128)
def compile_zipsr_v4_ext_mt_cubin(
    target: str,
    stochastic_rounding: bool,
    use_hw_cvt_rs: bool | None = None,
    allow_spill: bool = False,
    blocks_per_warp: int = ZIPSR_V4_EXT_BLOCKS_PER_WARP,
    use_pdl: bool = True,
    use_kahan: bool = False,
    use_cautious: bool = False,
    cautious_mode: str = "per_tensor",
    scalar_abi: str = "sleek",
) -> tuple[str, bytes, dict[str, int], str]:
    return compile_zipsr_v4_ext_cubin(
        target=target,
        stochastic_rounding=stochastic_rounding,
        use_hw_cvt_rs=use_hw_cvt_rs,
        allow_spill=allow_spill,
        multi_tensor=True,
        blocks_per_warp=blocks_per_warp,
        use_pdl=use_pdl,
        use_kahan=use_kahan,
        use_cautious=use_cautious,
        cautious_mode=cautious_mode,
        scalar_abi=scalar_abi,
    )


@functools.lru_cache(maxsize=64)
def compile_fp32_master_adamw_mt_cubin(
    target: str,
    allow_spill: bool = False,
    blocks_per_warp: int = ZIPSR_V4_EXT_BLOCKS_PER_WARP,
    use_pdl: bool = True,
    use_cautious: bool = False,
    cautious_mode: str = "per_tensor",
) -> tuple[str, bytes, dict[str, int], str]:
    kname, ptx = generate_fp32_master_adamw_mt_ptx(
        target=target,
        blocks_per_warp=blocks_per_warp,
        use_pdl=use_pdl,
        use_cautious=use_cautious,
        cautious_mode=cautious_mode,
    )
    cubin, stats = sleek.compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill, lint=True)
    return kname, cubin, stats, ptx


@functools.lru_cache(maxsize=16)
def compile_cast_bf16_to_f32_cubin(
    target: str,
    allow_spill: bool = False,
) -> tuple[str, bytes, dict[str, int], str]:
    kname, ptx = generate_cast_bf16_to_f32_ptx(target=target)
    cubin, stats = sleek.compile_ptx_to_cubin(ptx, target=target, allow_spill=allow_spill, lint=True)
    return kname, cubin, stats, ptx


def _apply_cautious_np(m_new: np.ndarray, g_flat: np.ndarray, cautious_mode: str = "per_tensor") -> np.ndarray:
    """Apply exact per-tensor Cautious (Liang et al., 2024) or clamped blockwise (B=128, <=4.0) masking."""
    mode = _validate_cautious_mode(cautious_mode)
    n = int(m_new.size)
    if mode == "per_tensor":
        mask = (m_new * g_flat) > np.float32(0.0)
        cnt = int(np.sum(mask))
        if cnt > 0:
            scale = np.float32(float(n) / float(cnt))
            return np.where(mask, m_new * scale, np.float32(0.0)).astype(np.float32)
        return np.zeros_like(m_new, dtype=np.float32)

    n_blocks = (n + ZIPSR_BLOCK_SIZE - 1) // ZIPSR_BLOCK_SIZE
    out = np.empty_like(m_new, dtype=np.float32)
    for b in range(n_blocks):
        s = b * ZIPSR_BLOCK_SIZE
        e = min(n, s + ZIPSR_BLOCK_SIZE)
        m_b = m_new[s:e]
        g_b = g_flat[s:e]
        mask = (m_b * g_b) > np.float32(0.0)
        cnt = int(np.sum(mask))
        if cnt > 0:
            scale = np.float32(min(float(e - s) / float(cnt), CAUTIOUS_BLOCKWISE_SCALE_CAP))
            out[s:e] = np.where(mask, m_b * scale, np.float32(0.0))
        else:
            out[s:e] = np.float32(0.0)
    return out


def fp32_master_step_numpy_param(
    param: np.ndarray,
    grad: np.ndarray,
    master: np.ndarray,
    m_buf: np.ndarray,
    v_buf: np.ndarray,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    inv_bc1: float,
    inv_bc2: float,
    clip_scale: float,
    lr_scale: float = 1.0,
    wd_scale: float = 1.0,
    use_cautious: bool = False,
    cautious_mode: str = "per_tensor",
    is_bf16_u16: bool = False,
) -> None:
    """Exact CPU NumPy oracle for the selective FP32-master AdamW path (zero SR jitter)."""
    g_raw = grad.reshape(-1)
    if g_raw.dtype == np.uint16:
        g_flat = (bf16_u16_to_f32(g_raw) * np.float32(clip_scale)).astype(np.float32)
    else:
        g_flat = (np.asarray(g_raw, dtype=np.float32) * np.float32(clip_scale)).astype(np.float32)

    b1 = np.float32(beta1)
    b2 = np.float32(beta2)
    m_flat = m_buf.reshape(-1)
    v_flat = v_buf.reshape(-1)
    w_flat = master.reshape(-1)

    m_new = (b1 * m_flat + (np.float32(1.0) - b1) * g_flat).astype(np.float32)
    v_new = np.maximum((b2 * v_flat + (np.float32(1.0) - b2) * (g_flat * g_flat)).astype(np.float32), np.float32(0.0))
    m_upd = _apply_cautious_np(m_new, g_flat, cautious_mode) if use_cautious else m_new

    lr_eff = np.float32(float(lr) * float(lr_scale))
    wd_eff = np.float32(float(weight_decay) * float(wd_scale))
    decay = np.float32(1.0) - lr_eff * wd_eff
    denom = np.sqrt(v_new) * np.sqrt(np.float32(inv_bc2)) + np.float32(eps)
    w_new = (w_flat * decay - lr_eff * np.float32(inv_bc1) * (m_upd / denom)).astype(np.float32)

    m_flat[:] = m_new
    v_flat[:] = v_new
    w_flat[:] = w_new
    if is_bf16_u16:
        param.reshape(-1)[:] = f32_to_bf16_u16(w_new)
    elif param.dtype == np.float32:
        if param is not master:
            param.reshape(-1)[:] = w_new
    else:
        param.reshape(-1)[:] = w_new.astype(param.dtype)


def zipsr_v4_ext_step_numpy_param(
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
    stochastic_rounding: bool,
    lr_scale: float = 1.0,
    wd_scale: float = 1.0,
    use_cautious: bool = False,
    cautious_mode: str = "per_tensor",
    use_kahan: bool = False,
    cq: np.ndarray | None = None,
    sc: np.ndarray | None = None,
    is_bf16_u16: bool = False,
) -> None:
    """Bit-faithful CPU NumPy oracle for ``v4_ext`` (per-param LR/WD, exact/clamped cautious, ULP int8 Kahan)."""
    del sc  # Per-element ULP-relative Kahan needs zero s_c scale tensor.
    n = int(param.size)
    n_blocks = (n + ZIPSR_BLOCK_SIZE - 1) // ZIPSR_BLOCK_SIZE

    def _v4_lcg(st: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            return (st * np.uint32(747796405) + np.uint32(2891336453)).astype(np.uint32)

    if is_bf16_u16:
        p_u16_old = param.reshape(-1)
        p_flat = bf16_u16_to_f32(p_u16_old).astype(np.float32)
    else:
        p_u16_old = None
        p_flat = np.asarray(param.reshape(-1), dtype=np.float32)
    g_raw = grad.reshape(-1)
    if g_raw.dtype == np.uint16:
        g_flat = (bf16_u16_to_f32(g_raw) * np.float32(clip_scale)).astype(np.float32)
    else:
        g_flat = (np.asarray(g_raw, dtype=np.float32) * np.float32(clip_scale)).astype(np.float32)

    if use_kahan and is_bf16_u16:
        assert cq is not None and p_u16_old is not None
        cq_i8 = cq.view(np.int8).reshape(-1)[:n].astype(np.float32)
        half_ulp_old = bf16_half_ulp_f32_np(p_u16_old)
        w_full = (p_flat + (cq_i8 * np.float32(1.0 / 127.0)) * half_ulp_old).astype(np.float32)
    else:
        w_full = p_flat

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
    v_old = _ZIP_V_F32[vq_nib[:n]] * sv_b

    b1 = np.float32(beta1)
    b2 = np.float32(beta2)
    m_new = (b1 * m_old + (np.float32(1.0) - b1) * g_flat).astype(np.float32)
    v_new = np.maximum((b2 * v_old + (np.float32(1.0) - b2) * (g_flat * g_flat)).astype(np.float32), np.float32(0.0))

    m_upd = _apply_cautious_np(m_new, g_flat, cautious_mode) if use_cautious else m_new

    lr_eff = np.float32(float(lr) * float(lr_scale))
    wd_eff = np.float32(float(weight_decay) * float(wd_scale))
    decay = np.float32(1.0) - lr_eff * wd_eff
    denom = np.sqrt(v_new) * np.sqrt(np.float32(inv_bc2)) + np.float32(eps)
    p_new = (w_full * decay - lr_eff * np.float32(inv_bc1) * (m_upd / denom)).astype(np.float32)

    idx0_full = np.arange(0, n_blocks * ZIPSR_BLOCK_SIZE, 4, dtype=np.uint32)
    rng_state = sq.lowbias32_np(seed, step_u32, param_id, idx0_full, 0)
    eff_sr = bool(stochastic_rounding) and (not use_kahan)

    if is_bf16_u16:
        if eff_sr:
            r0 = rng_state
            rng_state = _v4_lcg(rng_state)
            r1 = (rng_state ^ (rng_state >> np.uint32(16))).astype(np.uint32)
            r_w_full = np.empty(n_blocks * ZIPSR_BLOCK_SIZE, dtype=np.uint32)
            r_w_full[0::4] = r0 & np.uint32(0xFFFF)
            r_w_full[1::4] = r0 >> np.uint32(16)
            r_w_full[2::4] = r1 & np.uint32(0xFFFF)
            r_w_full[3::4] = r1 >> np.uint32(16)
            param.reshape(-1)[:] = sq.sr_f32_to_bf16_u16_np(p_new, r_w_full[:n])
        else:
            p_u16 = f32_to_bf16_u16(p_new)
            param.reshape(-1)[:] = p_u16
            if use_kahan:
                assert cq is not None
                q_i8 = encode_ulp_kahan_i8_np(p_new, p_u16)
                cq_out = cq.reshape(-1)
                cq_out[:n] = q_i8.view(np.uint8)
                if cq_out.size > n:
                    cq_out[n:] = np.uint8(0)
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
    up_m = u_m >= np.float32(0.5) * (qlo_m + qhi_m)
    mq_q = np.where(up_m, idx_m + 1, idx_m)
    mq_q = np.where((sm_new[:, None] > 0.0) & valid_2d, mq_q, 7).astype(np.uint8)

    inv_sv = np.where(sv_new > 0.0, np.float32(1.0) / np.where(sv_new > 0.0, sv_new, np.float32(1.0)), np.float32(0.0))
    u_v = np.clip(v_pad * inv_sv[:, None], _ZIP_V_F32[0], _ZIP_V_F32[15])
    idx_v = np.clip(np.searchsorted(_ZIP_V_F32, u_v, side="right") - 1, 0, 14)
    qlo_v = _ZIP_V_F32[idx_v]
    qhi_v = _ZIP_V_F32[idx_v + 1]

    r_v_full = np.empty(n_blocks * ZIPSR_BLOCK_SIZE, dtype=np.uint32)
    for k in range(4):
        rng_state = _v4_lcg(rng_state)
        r_v_full[k::4] = (rng_state ^ (rng_state >> np.uint32(16))).astype(np.uint32)
    u12 = ((r_v_full >> np.uint32(9)) | np.uint32(0x3F800000)).view(np.float32)
    u_rv = (u12 - np.float32(1.0)).reshape(n_blocks, ZIPSR_BLOCK_SIZE)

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
    up_v = u_rv > p_lo_v

    vq_q = np.where(up_v, idx_v + 1, idx_v)
    vq_q = np.where((sv_new[:, None] > 0.0) & valid_2d, vq_q, 0).astype(np.uint8)

    mq_flat = mq_q.reshape(-1)
    vq_flat = vq_q.reshape(-1)
    mq.reshape(-1)[:] = mq_flat[0::2] | (mq_flat[1::2] << np.uint8(4))
    vq.reshape(-1)[:] = vq_flat[0::2] | (vq_flat[1::2] << np.uint8(4))
    sm[:] = sm_new
    sv[:] = sv_new
