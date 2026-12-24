# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch **Looped H-Net Smol** Architecture, Pure-PTX Helpers, Native ``ag.Trainer`` & Oracle.

Clean-room Blackwell implementation unifying:
  - All 6 controlled Round 104 variants: ``bpe_smol``, ``looped_bpe_smol``, ``hnet1_smol``,
    ``hnet2_smol``, ``looped_hnet1_smol``, ``looped_hnet2_smol``.
  - All 4 RQ2 depth-routing regimes: ``fixed``, ``ouro`` (survival exit gate + valid-masked KL
    prior), ``fixed_prior`` (Popescu et al. 2026 decoupled fixed-prior mixture), and
    ``entropy_coupled`` (zero-parameter Axis-1 -> Axis-2 spatial-surprise Boltzmann depth routing).
  - All 6 RQ3 design/failure-mode switches: Prelude/Coda layers (``0/1``), TBPTT
    ``detach_prelude`` (``True/False``), ``injection_mode`` (``none`` / ``huginn`` /
    ``loopformer``), ``core_lr_scale``, ``pos_mode`` (``chunk_index_3_1`` / ``byte_offset_3_1`` /
    ``pure_nope`` / ``all_rope``), and static-capacity ``m_cap_ratio``.
  - Native Phase 0 ``ag.Trainer`` with ``ag.wsd_lr``, ``(loss, aux_dict)`` telemetry,
    ``eval_step(return_aux=True)``, ``verify_graph_parity(strict=True)``, and test-time loop-depth
    override ``build_eval_model_with_depth(r_test)`` sharing 100% identical parameter shapes.
  - Exact ``float64`` NumPy reference oracle ``forward_ref_f64`` and ``$0.00`` CPU 3B VRAM
    planner ``plan_vram_3b_matrix``.

Hard Invariants:
  - 100% PyTorch-free (``SLEEK_DSL_BLOCK=torch``), zero ``torch``, zero private ``sleek._*``.
  - Hermetic sibling loading of ``../hnet-repro/`` & ``../looped-smol/`` via
    ``_isolated_short_names`` without clobbering ``sys.modules["config"]`` or ``sys.modules["model"]``.
  - Every custom GPU helper is pure PTX 8.8/9.5 compiled with ``allow_spill=False, lint=True``,
    zero dynamic allocations, zero host syncs, and zero non-deterministic float atomics.
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import struct
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import sleek.autograd as ag
from sleek.ptx import (
    NativeKernel,
    compile_ptx_to_cubin,
    dtype_name,
    emit_cta_reduce_sum_256,
    emit_ld_elem,
    emit_st_elem,
    emit_warp_reduce_sum,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

# ---------------------------------------------------------------------------
# Hermetic Local & Sibling Module Loaders (Zero sys.modules Shadowing!)
# ---------------------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent
_EXPERIMENTS_DIR = _THIS_DIR.parent
_HNET_REPRO_DIR = _EXPERIMENTS_DIR / "hnet-repro"
_LOOPED_SMOL_DIR = _EXPERIMENTS_DIR / "looped-smol"

_TRANSIENT_SHORT_NAMES: tuple[str, ...] = (
    "config",
    "protocols",
    "model",
    "ptx_helpers",
    "mamba2_block",
    "dc",
    "hnet_model",
)


def _load_local_module(mod_name: str) -> ModuleType:
    path = _THIS_DIR / f"{mod_name}.py"
    ns_key = f"looped_hnet_smol.{mod_name}"
    cached = sys.modules.get(ns_key)
    if cached is not None:
        return cached
    existing = sys.modules.get(mod_name)
    existing_file = getattr(existing, "__file__", None) if existing is not None else None
    if existing is not None and existing_file and Path(existing_file).resolve() == path:
        sys.modules[ns_key] = existing
        return existing
    spec = importlib.util.spec_from_file_location(ns_key, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate local module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[ns_key] = mod
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def _isolated_short_names(names: Sequence[str]) -> Iterator[None]:
    sentinel = object()
    saved: dict[str, Any] = {nm: sys.modules.get(nm, sentinel) for nm in names}
    try:
        yield
    finally:
        for nm, prev in saved.items():
            if prev is sentinel:
                sys.modules.pop(nm, None)
            else:
                sys.modules[nm] = prev


def _load_sibling_group(
    group_key: str,
    directory: Path,
    ordered_names: Sequence[str],
) -> dict[str, ModuleType]:
    prefix = f"_lhns_dep_{group_key}_"
    if all((prefix + nm) in sys.modules for nm in ordered_names):
        return {nm: sys.modules[prefix + nm] for nm in ordered_names}

    loaded: dict[str, ModuleType] = {}
    with _isolated_short_names(_TRANSIENT_SHORT_NAMES):
        for nm in ordered_names:
            ns_key = prefix + nm
            existing = sys.modules.get(ns_key)
            if existing is not None:
                mod = existing
            else:
                path = directory / f"{nm}.py"
                spec = importlib.util.spec_from_file_location(ns_key, path)
                if spec is None or spec.loader is None:
                    raise ImportError(f"Could not load sibling module {path}")
                mod = importlib.util.module_from_spec(spec)
                sys.modules[ns_key] = mod
                sys.modules[nm] = mod
                spec.loader.exec_module(mod)
            sys.modules[nm] = mod
            loaded[nm] = mod
    return loaded


def load_hnet_repro_modules() -> dict[str, ModuleType]:
    """Hermetically load ``hnet-repro`` primitives without mutating ``sys.modules``."""
    return _load_sibling_group(
        "hnet_repro",
        _HNET_REPRO_DIR,
        ("config", "ptx_helpers", "mamba2_block", "dc", "hnet_model"),
    )


def load_looped_smol_modules() -> dict[str, ModuleType]:
    """Hermetically load ``looped-smol`` protocols without mutating ``sys.modules``."""
    return _load_sibling_group("looped_smol", _LOOPED_SMOL_DIR, ("protocols",))


_cfg_mod = _load_local_module("config")
LoopedHNetConfig = _cfg_mod.LoopedHNetConfig
StageSpec = _cfg_mod.StageSpec
VARIANTS = _cfg_mod.VARIANTS
get_preset = _cfg_mod.get_preset

_hr_mods = load_hnet_repro_modules()
_hr_cfg = _hr_mods["config"]
_hr_dc = _hr_mods["dc"]
_hr_m2 = _hr_mods["mamba2_block"]
_hr_mdl = _hr_mods["hnet_model"]

HNetMamba2Config = _hr_cfg.HNetMamba2Config
HNetStageConfig = _hr_cfg.HNetStageConfig
RoutingModule = _hr_dc.RoutingModule
ChunkLayer = _hr_dc.ChunkLayer
DeChunkLayer = _hr_dc.DeChunkLayer
dynamic_doc_attention = _hr_dc.dynamic_doc_attention
dynamic_doc_attention_f64 = _hr_dc.dynamic_doc_attention_f64
segment_broadcast_numpy = _hr_dc.segment_broadcast_numpy
mamba2_block_forward = _hr_m2.mamba2_block_forward
mamba2_block_prefill_numpy = _hr_m2.mamba2_block_prefill_numpy
mamba2_init_params = _hr_m2.mamba2_init_params
mamba2_param_specs = _hr_m2.mamba2_param_specs
mamba2_param_wd_scales = _hr_m2.mamba2_param_wd_scales
mxfp8_quantize_dequantize_numpy = _hr_m2.mxfp8_quantize_dequantize_numpy

_ls_mods = load_looped_smol_modules()
CoreBlockProtocol = _ls_mods["protocols"].CoreBlockProtocol
CoreSpec = _ls_mods["protocols"].CoreSpec

__all__ = [
    "LoopedHNetSmolModel",
    "batch_to_cuda",
    "causal_pchunk_depth_weights",
    "causal_pchunk_depth_weights_numpy",
    "compile_all_model_r110_ptx",
    "compile_all_model_v3_ptx",
    "compose_byte_offsets",
    "entropy_coupled_depth_weights",
    "entropy_coupled_depth_weights_numpy",
    "entropy_coupled_v2_depth_weights",
    "entropy_coupled_v2_depth_weights_numpy",
    "gather_rope_by_pos",
    "load_hnet_repro_modules",
    "load_looped_smol_modules",
    "params_to_cuda",
    "plan_vram_3b_matrix",
]


# ---------------------------------------------------------------------------
# Pure-PTX 8.8/9.5 Zero-Spill Deterministic GPU Helpers (Public sleek.ptx Only)
# ---------------------------------------------------------------------------

_FP32_OR_BF16 = ("float32", "bfloat16")


def _ptx_ver(target: str) -> str:
    t = str(target).strip()
    return "9.5" if t.startswith(("sm_107", "sm_110")) else "8.8"


def _f32_hex(val: float) -> str:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0f{bits:08X}"


def _elem_shift(dt: str) -> int:
    if dt == "float32":
        return 2
    if dt == "bfloat16":
        return 1
    raise TypeError(f"Unsupported dtype {dt!r}; expected float32 or bfloat16")


def _check_dt(x: Any, name: str) -> str:
    dt = dtype_name(x)
    if dt not in _FP32_OR_BF16:
        raise TypeError(f"{name} must be float32 or bfloat16, got {dt!r}")
    return dt


def _load_r104_kernel(key: tuple[Any, ...], kname: str, ptx_src: str, target: str) -> NativeKernel:
    def _compile() -> bytes:
        cubin, _ = compile_ptx_to_cubin(ptx_src, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("r104_lhns", (*key, target), kname, _compile)


# --- 1. r104_gather_rope_by_pos & r104_compose_byte_offsets ---


def _gather_rope_by_pos_ptx(target: str) -> tuple[str, str]:
    tgt = str(target).strip()
    kname = "r104_gather_rope_by_pos"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_cos_tab,",
        "    .param .u64 p_sin_tab,",
        "    .param .u64 p_pos,",
        "    .param .u64 p_cos_out,",
        "    .param .u64 p_sin_out,",
        "    .param .u32 p_Lfull,",
        "    .param .u32 p_H",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_neg, %p_hi;",
        "    .reg .u32 %r_row, %r_bx, %r_tid, %r_h, %r_H, %r_Lfull, %r_Lmax, %r_idx;",
        "    .reg .s32 %r_pos;",
        "    .reg .u64 %rd_base, %rd_off, %rd_ptr, %rd_s_off, %rd_d_off, %rd_h;",
        "    .reg .f32 %f_c, %f_s;",
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_bx, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_h, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_H, [p_H];",
        "    setp.ge.u32 %p_oob, %r_h, %r_H;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u32 %r_Lfull, [p_Lfull];",
        "    sub.u32 %r_Lmax, %r_Lfull, 1;",
        "    cvt.u64.u32 %rd_off, %r_row;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_pos];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.s32 %r_pos, [%rd_ptr];",
        "    setp.lt.s32 %p_neg, %r_pos, 0;",
        "    selp.s32 %r_pos, 0, %r_pos, %p_neg;",
        "    cvt.u32.s32 %r_idx, %r_pos;",
        "    setp.gt.u32 %p_hi, %r_idx, %r_Lmax;",
        "    selp.u32 %r_idx, %r_Lmax, %r_idx, %p_hi;",
        "",
        "    cvt.u64.u32 %rd_h, %r_h;",
        "    mul.wide.u32 %rd_s_off, %r_idx, %r_H;",
        "    add.u64 %rd_s_off, %rd_s_off, %rd_h;",
        "    shl.b64 %rd_s_off, %rd_s_off, 2;",
        "    mul.wide.u32 %rd_d_off, %r_row, %r_H;",
        "    add.u64 %rd_d_off, %rd_d_off, %rd_h;",
        "    shl.b64 %rd_d_off, %rd_d_off, 2;",
        "",
        "    ld.param.u64 %rd_base, [p_cos_tab];",
        "    add.u64 %rd_ptr, %rd_base, %rd_s_off;",
        "    ld.global.f32 %f_c, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_cos_out];",
        "    add.u64 %rd_ptr, %rd_base, %rd_d_off;",
        "    st.global.f32 [%rd_ptr], %f_c;",
        "",
        "    ld.param.u64 %rd_base, [p_sin_tab];",
        "    add.u64 %rd_ptr, %rd_base, %rd_s_off;",
        "    ld.global.f32 %f_s, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_sin_out];",
        "    add.u64 %rd_ptr, %rd_base, %rd_d_off;",
        "    st.global.f32 [%rd_ptr], %f_s;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _compose_byte_offsets_ptx(target: str) -> tuple[str, str]:
    tgt = str(target).strip()
    kname = "r104_compose_byte_offsets"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_s0,",
        "    .param .u64 p_s1,",
        "    .param .u64 p_out,",
        "    .param .u32 p_M0,",
        "    .param .u32 p_M1",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_neg, %p_hi;",
        "    .reg .u32 %r_b, %r_bx, %r_tid, %r_j, %r_M0, %r_M1, %r_M0max, %r_idx;",
        "    .reg .s32 %r_v1, %r_out;",
        "    .reg .u64 %rd_base, %rd_off, %rd_j, %rd_ptr;",
        "",
        "    mov.u32 %r_b, %ctaid.x;",
        "    mov.u32 %r_bx, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_j, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_M1, [p_M1];",
        "    setp.ge.u32 %p_oob, %r_j, %r_M1;",
        "    @%p_oob bra DONE;",
        "",
        "    mul.wide.u32 %rd_off, %r_b, %r_M1;",
        "    cvt.u64.u32 %rd_j, %r_j;",
        "    add.u64 %rd_off, %rd_off, %rd_j;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_s1];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.s32 %r_v1, [%rd_ptr];",
        "    setp.lt.s32 %p_neg, %r_v1, 0;",
        "    @%p_neg bra WRITE_NEG;",
        "",
        "    ld.param.u32 %r_M0, [p_M0];",
        "    sub.u32 %r_M0max, %r_M0, 1;",
        "    cvt.u32.s32 %r_idx, %r_v1;",
        "    setp.gt.u32 %p_hi, %r_idx, %r_M0max;",
        "    selp.u32 %r_idx, %r_M0max, %r_idx, %p_hi;",
        "    mul.wide.u32 %rd_j, %r_b, %r_M0;",
        "    cvt.u64.u32 %rd_ptr, %r_idx;",
        "    add.u64 %rd_j, %rd_j, %rd_ptr;",
        "    shl.b64 %rd_j, %rd_j, 2;",
        "    ld.param.u64 %rd_base, [p_s0];",
        "    add.u64 %rd_ptr, %rd_base, %rd_j;",
        "    ld.global.s32 %r_out, [%rd_ptr];",
        "    bra STORE;",
        "",
        "WRITE_NEG:",
        "    mov.s32 %r_out, -1;",
        "STORE:",
        "    ld.param.u64 %rd_base, [p_out];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.s32 [%rd_ptr], %r_out;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


# --- 2. r104_loopformer_mix (fwd + bwd_h + bwd_s) ---


def _loopformer_mix_fwd_ptx(target: str, *, dt: str) -> tuple[str, str]:
    tgt = str(target).strip()
    sh = _elem_shift(dt)
    kname = f"r104_lf_mix_fwd_{dt}"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_hcur,",
        "    .param .u64 p_hpre,",
        "    .param .u64 p_alpha,",
        "    .param .u64 p_beta,",
        "    .param .u64 p_out,",
        "    .param .u32 p_N,",
        "    .param .u32 p_k",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_i, %r_N, %r_k;",
        "    .reg .u64 %rd_base, %rd_off, %rd_ptr, %rd_k;",
        "    .reg .f32 %f_a, %f_b, %f_hc, %f_hp, %f_y;",
        *(["    .reg .b16 %h0;"] if dt == "bfloat16" else []),
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_N, [p_N];",
        "    setp.ge.u32 %p_oob, %r_i, %r_N;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u32 %r_k, [p_k];",
        "    cvt.u64.u32 %rd_k, %r_k;",
        "    shl.b64 %rd_k, %rd_k, 2;",
        "    ld.param.u64 %rd_base, [p_alpha];",
        "    add.u64 %rd_ptr, %rd_base, %rd_k;",
        "    ld.global.f32 %f_a, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_beta];",
        "    add.u64 %rd_ptr, %rd_base, %rd_k;",
        "    ld.global.f32 %f_b, [%rd_ptr];",
        "",
        "    cvt.u64.u32 %rd_off, %r_i;",
        f"    shl.b64 %rd_off, %rd_off, {sh};",
        "    ld.param.u64 %rd_base, [p_hcur];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_ld_elem(dt, "%f_hc", "%rd_ptr", "%h0"),
        "    ld.param.u64 %rd_base, [p_hpre];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_ld_elem(dt, "%f_hp", "%rd_ptr", "%h0"),
        "    mul.f32 %f_y, %f_a, %f_hc;",
        "    fma.rn.f32 %f_y, %f_b, %f_hp, %f_y;",
        "    ld.param.u64 %rd_base, [p_out];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_st_elem(dt, "%f_y", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _loopformer_mix_bwd_h_ptx(target: str, *, dy_dt: str, dh_dt: str) -> tuple[str, str]:
    tgt = str(target).strip()
    dysh, dhsh = _elem_shift(dy_dt), _elem_shift(dh_dt)
    need_h16 = "bfloat16" in (dy_dt, dh_dt)
    kname = f"r104_lf_mix_bwdh_{dy_dt}_{dh_dt}"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dy,",
        "    .param .u64 p_alpha,",
        "    .param .u64 p_beta,",
        "    .param .u64 p_dhcur,",
        "    .param .u64 p_dhpre,",
        "    .param .u32 p_N,",
        "    .param .u32 p_k",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_null;",
        "    .reg .u32 %r_bx, %r_tid, %r_i, %r_N, %r_k;",
        "    .reg .u64 %rd_base, %rd_off_dy, %rd_off_dh, %rd_ptr, %rd_k;",
        "    .reg .f32 %f_a, %f_b, %f_dy, %f_v;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_N, [p_N];",
        "    setp.ge.u32 %p_oob, %r_i, %r_N;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u32 %r_k, [p_k];",
        "    cvt.u64.u32 %rd_k, %r_k;",
        "    shl.b64 %rd_k, %rd_k, 2;",
        "    ld.param.u64 %rd_base, [p_alpha];",
        "    add.u64 %rd_ptr, %rd_base, %rd_k;",
        "    ld.global.f32 %f_a, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_beta];",
        "    add.u64 %rd_ptr, %rd_base, %rd_k;",
        "    ld.global.f32 %f_b, [%rd_ptr];",
        "",
        "    cvt.u64.u32 %rd_off_dy, %r_i;",
        f"    shl.b64 %rd_off_dy, %rd_off_dy, {dysh};",
        "    ld.param.u64 %rd_base, [p_dy];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off_dy;",
        *emit_ld_elem(dy_dt, "%f_dy", "%rd_ptr", "%h0"),
        "    cvt.u64.u32 %rd_off_dh, %r_i;",
        f"    shl.b64 %rd_off_dh, %rd_off_dh, {dhsh};",
        "",
        "    ld.param.u64 %rd_base, [p_dhcur];",
        "    setp.eq.u64 %p_null, %rd_base, 0;",
        "    @%p_null bra DO_PRE;",
        "    mul.f32 %f_v, %f_dy, %f_a;",
        "    add.u64 %rd_ptr, %rd_base, %rd_off_dh;",
        *emit_st_elem(dh_dt, "%f_v", "%rd_ptr", "%h0"),
        "DO_PRE:",
        "    ld.param.u64 %rd_base, [p_dhpre];",
        "    setp.eq.u64 %p_null, %rd_base, 0;",
        "    @%p_null bra DONE;",
        "    mul.f32 %f_v, %f_dy, %f_b;",
        "    add.u64 %rd_ptr, %rd_base, %rd_off_dh;",
        *emit_st_elem(dh_dt, "%f_v", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _loopformer_mix_bwd_s_ptx(target: str, *, h_dt: str, dy_dt: str) -> tuple[str, str]:
    tgt = str(target).strip()
    hsh, dysh = _elem_shift(h_dt), _elem_shift(dy_dt)
    need_h16 = "bfloat16" in (h_dt, dy_dt)
    kname = f"r104_lf_mix_bwds_{h_dt}_{dy_dt}"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_hcur,",
        "    .param .u64 p_hpre,",
        "    .param .u64 p_dy,",
        "    .param .u64 p_da,",
        "    .param .u64 p_db,",
        "    .param .u32 p_N,",
        "    .param .u32 p_R,",
        "    .param .u32 p_k",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_a[8];",
        "    .shared .align 4 .f32 sm_b[8];",
        "    .reg .pred %p_done, %p_l0, %p_t0, %p_null, %p_zdone, %p_match;",
        "    .reg .u32 %r_tid, %r_i, %r_N, %r_R, %r_k, %r_j, %lane, %warp;",
        "    .reg .u64 %rd_i, %rd_off, %rd_hc, %rd_hp, %rd_dy, %rd_da, %rd_db, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_hc, %f_hp, %f_dy, %f_sa, %f_sb, %f_z, %sh;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_N, [p_N];",
        "    ld.param.u32 %r_R, [p_R];",
        "    ld.param.u32 %r_k, [p_k];",
        "    ld.param.u64 %rd_hc, [p_hcur];",
        "    ld.param.u64 %rd_hp, [p_hpre];",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "",
        "    mov.f32 %f_sa, 0f00000000;",
        "    mov.f32 %f_sb, 0f00000000;",
        "    mov.u32 %r_i, %r_tid;",
        "LOOP_I:",
        "    setp.ge.u32 %p_done, %r_i, %r_N;",
        "    @%p_done bra END_I;",
        "    cvt.u64.u32 %rd_i, %r_i;",
        f"    shl.b64 %rd_off, %rd_i, {dysh};",
        "    add.u64 %rd_ptr, %rd_dy, %rd_off;",
        *emit_ld_elem(dy_dt, "%f_dy", "%rd_ptr", "%h0"),
        f"    shl.b64 %rd_off, %rd_i, {hsh};",
        "    add.u64 %rd_ptr, %rd_hc, %rd_off;",
        *emit_ld_elem(h_dt, "%f_hc", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_hp, %rd_off;",
        *emit_ld_elem(h_dt, "%f_hp", "%rd_ptr", "%h0"),
        "    fma.rn.f32 %f_sa, %f_dy, %f_hc, %f_sa;",
        "    fma.rn.f32 %f_sb, %f_dy, %f_hp, %f_sb;",
        "    add.u32 %r_i, %r_i, 256;",
        "    bra LOOP_I;",
        "END_I:",
        *emit_cta_reduce_sum_256("%f_sa", "sm_a", label="AFTER_LF_A"),
        *emit_cta_reduce_sum_256("%f_sb", "sm_b", label="AFTER_LF_B"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    ld.param.u64 %rd_da, [p_da];",
        "    ld.param.u64 %rd_db, [p_db];",
        "    mov.u32 %r_j, 0;",
        "LOOP_Z:",
        "    setp.ge.u32 %p_zdone, %r_j, %r_R;",
        "    @%p_zdone bra DONE;",
        "    cvt.u64.u32 %rd_off, %r_j;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    setp.eq.u32 %p_match, %r_j, %r_k;",
        "    setp.eq.u64 %p_null, %rd_da, 0;",
        "    @%p_null bra WR_B;",
        "    selp.f32 %f_z, %f_sa, 0f00000000, %p_match;",
        "    add.u64 %rd_ptr, %rd_da, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_z;",
        "WR_B:",
        "    setp.eq.u64 %p_null, %rd_db, 0;",
        "    @%p_null bra NEXT_Z;",
        "    selp.f32 %f_z, %f_sb, 0f00000000, %p_match;",
        "    add.u64 %rd_ptr, %rd_db, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_z;",
        "NEXT_Z:",
        "    add.u32 %r_j, %r_j, 1;",
        "    bra LOOP_Z;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


# --- 3. r104_row_dot_bias (Ouro gate without TMA N=1 violation) ---


def _row_dot_bias_fwd_ptx(target: str, *, x_dt: str) -> tuple[str, str]:
    tgt = str(target).strip()
    xsh = _elem_shift(x_dt)
    kname = f"r104_row_dot_fwd_{x_dt}"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_w,",
        "    .param .u64 p_b,",
        "    .param .u64 p_z,",
        "    .param .u32 p_D",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_dot[8];",
        "    .reg .pred %p_done, %p_l0, %p_t0;",
        "    .reg .u32 %r_row, %r_tid, %r_D, %r_d, %lane, %warp;",
        "    .reg .u64 %rd_xrow, %rd_w, %rd_b, %rd_z, %rd_off, %rd_d, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_x, %f_w, %f_b, %f_acc, %sh;",
        *(["    .reg .b16 %h0;"] if x_dt == "bfloat16" else []),
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_D, [p_D];",
        "    mul.wide.u32 %rd_off, %r_row, %r_D;",
        f"    shl.b64 %rd_off, %rd_off, {xsh};",
        "    ld.param.u64 %rd_xrow, [p_x];",
        "    add.u64 %rd_xrow, %rd_xrow, %rd_off;",
        "    ld.param.u64 %rd_w, [p_w];",
        "",
        "    mov.f32 %f_acc, 0f00000000;",
        "    mov.u32 %r_d, %r_tid;",
        "LOOP_D:",
        "    setp.ge.u32 %p_done, %r_d, %r_D;",
        "    @%p_done bra END_D;",
        "    cvt.u64.u32 %rd_d, %r_d;",
        f"    shl.b64 %rd_off, %rd_d, {xsh};",
        "    add.u64 %rd_ptr, %rd_xrow, %rd_off;",
        *emit_ld_elem(x_dt, "%f_x", "%rd_ptr", "%h0"),
        "    shl.b64 %rd_off, %rd_d, 2;",
        "    add.u64 %rd_ptr, %rd_w, %rd_off;",
        "    ld.global.f32 %f_w, [%rd_ptr];",
        "    fma.rn.f32 %f_acc, %f_x, %f_w, %f_acc;",
        "    add.u32 %r_d, %r_d, 256;",
        "    bra LOOP_D;",
        "END_D:",
        *emit_cta_reduce_sum_256("%f_acc", "sm_dot", label="AFTER_RDB_FWD"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    ld.param.u64 %rd_b, [p_b];",
        "    ld.global.f32 %f_b, [%rd_b];",
        "    add.f32 %f_acc, %f_acc, %f_b;",
        "    ld.param.u64 %rd_z, [p_z];",
        "    cvt.u64.u32 %rd_off, %r_row;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_z, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_acc;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _row_dot_bias_bwd_x_ptx(target: str, *, dx_dt: str) -> tuple[str, str]:
    tgt = str(target).strip()
    dxsh = _elem_shift(dx_dt)
    kname = f"r104_row_dot_bwdx_{dx_dt}"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dz,",
        "    .param .u64 p_w,",
        "    .param .u64 p_dx,",
        "    .param .u32 p_D",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_row, %r_bx, %r_tid, %r_d, %r_D;",
        "    .reg .u64 %rd_base, %rd_off, %rd_d, %rd_ptr;",
        "    .reg .f32 %f_dz, %f_w, %f_dx;",
        *(["    .reg .b16 %h0;"] if dx_dt == "bfloat16" else []),
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_bx, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_d, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_D, [p_D];",
        "    setp.ge.u32 %p_oob, %r_d, %r_D;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u64 %rd_base, [p_dz];",
        "    cvt.u64.u32 %rd_off, %r_row;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_dz, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_w];",
        "    cvt.u64.u32 %rd_d, %r_d;",
        "    shl.b64 %rd_off, %rd_d, 2;",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_w, [%rd_ptr];",
        "    mul.f32 %f_dx, %f_dz, %f_w;",
        "    mul.wide.u32 %rd_off, %r_row, %r_D;",
        "    add.u64 %rd_off, %rd_off, %rd_d;",
        f"    shl.b64 %rd_off, %rd_off, {dxsh};",
        "    ld.param.u64 %rd_base, [p_dx];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_st_elem(dx_dt, "%f_dx", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _row_dot_bias_bwd_w_ptx(target: str, *, x_dt: str) -> tuple[str, str]:
    tgt = str(target).strip()
    xsh = _elem_shift(x_dt)
    kname = f"r104_row_dot_bwdw_{x_dt}"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_dz,",
        "    .param .u64 p_dw,",
        "    .param .u32 p_M,",
        "    .param .u32 p_D",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_w[8];",
        "    .reg .pred %p_done, %p_l0, %p_t0;",
        "    .reg .u32 %r_d, %r_tid, %r_m, %r_M, %r_D, %lane, %warp;",
        "    .reg .u64 %rd_x, %rd_dz, %rd_dw, %rd_d, %rd_off, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_x, %f_dz, %f_acc, %sh;",
        *(["    .reg .b16 %h0;"] if x_dt == "bfloat16" else []),
        "",
        "    mov.u32 %r_d, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u32 %r_D, [p_D];",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_dz, [p_dz];",
        "    cvt.u64.u32 %rd_d, %r_d;",
        "",
        "    mov.f32 %f_acc, 0f00000000;",
        "    mov.u32 %r_m, %r_tid;",
        "LOOP_M:",
        "    setp.ge.u32 %p_done, %r_m, %r_M;",
        "    @%p_done bra END_M;",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_dz, %rd_off;",
        "    ld.global.f32 %f_dz, [%rd_ptr];",
        "    mul.wide.u32 %rd_off, %r_m, %r_D;",
        "    add.u64 %rd_off, %rd_off, %rd_d;",
        f"    shl.b64 %rd_off, %rd_off, {xsh};",
        "    add.u64 %rd_ptr, %rd_x, %rd_off;",
        *emit_ld_elem(x_dt, "%f_x", "%rd_ptr", "%h0"),
        "    fma.rn.f32 %f_acc, %f_dz, %f_x, %f_acc;",
        "    add.u32 %r_m, %r_m, 256;",
        "    bra LOOP_M;",
        "END_M:",
        *emit_cta_reduce_sum_256("%f_acc", "sm_w", label="AFTER_RDB_W"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    ld.param.u64 %rd_dw, [p_dw];",
        "    shl.b64 %rd_off, %rd_d, 2;",
        "    add.u64 %rd_ptr, %rd_dw, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_acc;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _row_dot_bias_bwd_b_ptx(target: str) -> tuple[str, str]:
    tgt = str(target).strip()
    kname = "r104_row_dot_bwdb"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dz,",
        "    .param .u64 p_db,",
        "    .param .u32 p_M",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_b[8];",
        "    .reg .pred %p_done, %p_l0, %p_t0;",
        "    .reg .u32 %r_tid, %r_m, %r_M, %lane, %warp;",
        "    .reg .u64 %rd_dz, %rd_db, %rd_off, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_dz, %f_acc, %sh;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u64 %rd_dz, [p_dz];",
        "",
        "    mov.f32 %f_acc, 0f00000000;",
        "    mov.u32 %r_m, %r_tid;",
        "LOOP_M:",
        "    setp.ge.u32 %p_done, %r_m, %r_M;",
        "    @%p_done bra END_M;",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_dz, %rd_off;",
        "    ld.global.f32 %f_dz, [%rd_ptr];",
        "    add.f32 %f_acc, %f_acc, %f_dz;",
        "    add.u32 %r_m, %r_m, 256;",
        "    bra LOOP_M;",
        "END_M:",
        *emit_cta_reduce_sum_256("%f_acc", "sm_b", label="AFTER_RDB_B"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    ld.param.u64 %rd_db, [p_db];",
        "    st.global.f32 [%rd_db], %f_acc;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


# --- 4. r104_kl_term_1step (valid-masked smooth Ouro KL-to-prior) ---


def _kl_term_fwd_ptx(target: str) -> tuple[str, str]:
    tgt = str(target).strip()
    kname = "r104_kl_term_fwd"
    ln2_hex = _f32_hex(math.log(2.0))
    eps_hex = _f32_hex(1e-6)
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_pk,",
        "    .param .u64 p_doc,",
        "    .param .u64 p_loss,",
        "    .param .u64 p_nval,",
        "    .param .u32 p_M,",
        "    .param .f32 p_log_pi,",
        "    .param .f32 p_weight",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_kl[8];",
        "    .shared .align 4 .f32 sm_nv[8];",
        "    .reg .pred %p_done, %p_l0, %p_t0, %p_hasdoc, %p_skip, %p_vpos;",
        "    .reg .u32 %r_tid, %r_m, %r_M, %lane, %warp;",
        "    .reg .s32 %r_doc;",
        "    .reg .u64 %rd_pk, %rd_doc, %rd_off, %rd_ptr, %rd_out, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_p, %f_ps, %f_lg, %f_log_pi, %f_w, %f_kl, %f_nv, %f_res, %sh;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u64 %rd_pk, [p_pk];",
        "    ld.param.u64 %rd_doc, [p_doc];",
        "    setp.ne.u64 %p_hasdoc, %rd_doc, 0;",
        "    ld.param.f32 %f_log_pi, [p_log_pi];",
        "    ld.param.f32 %f_w, [p_weight];",
        "",
        "    mov.f32 %f_kl, 0f00000000;",
        "    mov.f32 %f_nv, 0f00000000;",
        "    mov.u32 %r_m, %r_tid;",
        "LOOP_M:",
        "    setp.ge.u32 %p_done, %r_m, %r_M;",
        "    @%p_done bra END_M;",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    @!%p_hasdoc bra IS_VALID;",
        "    add.u64 %rd_ptr, %rd_doc, %rd_off;",
        "    ld.global.s32 %r_doc, [%rd_ptr];",
        "    setp.lt.s32 %p_skip, %r_doc, 0;",
        "    @%p_skip bra NEXT_M;",
        "IS_VALID:",
        "    add.u64 %rd_ptr, %rd_pk, %rd_off;",
        "    ld.global.f32 %f_p, [%rd_ptr];",
        f"    add.f32 %f_ps, %f_p, {eps_hex};",
        "    lg2.approx.f32 %f_lg, %f_ps;",
        f"    mul.f32 %f_lg, %f_lg, {ln2_hex};",
        "    sub.f32 %f_lg, %f_lg, %f_log_pi;",
        "    fma.rn.f32 %f_kl, %f_p, %f_lg, %f_kl;",
        "    add.f32 %f_nv, %f_nv, 0f3F800000;",
        "NEXT_M:",
        "    add.u32 %r_m, %r_m, 256;",
        "    bra LOOP_M;",
        "END_M:",
        *emit_cta_reduce_sum_256("%f_kl", "sm_kl", label="AFTER_KL_SUM"),
        *emit_cta_reduce_sum_256("%f_nv", "sm_nv", label="AFTER_KL_NV"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    setp.gt.f32 %p_vpos, %f_nv, 0f00000000;",
        "    @!%p_vpos bra ZERO_OUT;",
        "    div.rn.f32 %f_res, %f_kl, %f_nv;",
        "    mul.f32 %f_res, %f_res, %f_w;",
        "    bra STORE_OUT;",
        "ZERO_OUT:",
        "    mov.f32 %f_res, 0f00000000;",
        "STORE_OUT:",
        "    ld.param.u64 %rd_out, [p_loss];",
        "    st.global.f32 [%rd_out], %f_res;",
        "    ld.param.u64 %rd_out, [p_nval];",
        "    st.global.f32 [%rd_out], %f_nv;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _kl_term_bwd_ptx(target: str) -> tuple[str, str]:
    tgt = str(target).strip()
    kname = "r104_kl_term_bwd"
    ln2_hex = _f32_hex(math.log(2.0))
    eps_hex = _f32_hex(1e-6)
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_pk,",
        "    .param .u64 p_doc,",
        "    .param .u64 p_nval,",
        "    .param .u64 p_dloss,",
        "    .param .u64 p_dpk,",
        "    .param .u32 p_M,",
        "    .param .f32 p_log_pi,",
        "    .param .f32 p_weight",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_hasdoc, %p_skip, %p_vzero;",
        "    .reg .u32 %r_bx, %r_tid, %r_m, %r_M;",
        "    .reg .s32 %r_doc;",
        "    .reg .u64 %rd_base, %rd_off, %rd_ptr;",
        "    .reg .f32 %f_p, %f_ps, %f_lg, %f_rat, %f_log_pi, %f_w, %f_dl, %f_nv, %f_sc, %f_out;",
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_m, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_M, [p_M];",
        "    setp.ge.u32 %p_oob, %r_m, %r_M;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_nval];",
        "    ld.global.f32 %f_nv, [%rd_base];",
        "    setp.le.f32 %p_vzero, %f_nv, 0f00000000;",
        "    @%p_vzero bra WRITE_ZERO;",
        "",
        "    ld.param.u64 %rd_base, [p_doc];",
        "    setp.ne.u64 %p_hasdoc, %rd_base, 0;",
        "    @!%p_hasdoc bra DO_GRAD;",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.s32 %r_doc, [%rd_ptr];",
        "    setp.lt.s32 %p_skip, %r_doc, 0;",
        "    @%p_skip bra WRITE_ZERO;",
        "",
        "DO_GRAD:",
        "    ld.param.u64 %rd_base, [p_dloss];",
        "    ld.global.f32 %f_dl, [%rd_base];",
        "    ld.param.f32 %f_w, [p_weight];",
        "    ld.param.f32 %f_log_pi, [p_log_pi];",
        "    mul.f32 %f_sc, %f_dl, %f_w;",
        "    div.rn.f32 %f_sc, %f_sc, %f_nv;",
        "    ld.param.u64 %rd_base, [p_pk];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_p, [%rd_ptr];",
        f"    add.f32 %f_ps, %f_p, {eps_hex};",
        "    lg2.approx.f32 %f_lg, %f_ps;",
        f"    mul.f32 %f_lg, %f_lg, {ln2_hex};",
        "    sub.f32 %f_lg, %f_lg, %f_log_pi;",
        "    div.rn.f32 %f_rat, %f_p, %f_ps;",
        "    add.f32 %f_out, %f_lg, %f_rat;",
        "    mul.f32 %f_out, %f_out, %f_sc;",
        "    bra STORE;",
        "",
        "WRITE_ZERO:",
        "    mov.f32 %f_out, 0f00000000;",
        "STORE:",
        "    ld.param.u64 %rd_base, [p_dpk];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_out;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


# --- 5. r104_entropy_coupled_weights (Zero-param Axis-1 -> Axis-2 Boltzmann depth) ---


def _entropy_coupled_weights_ptx(target: str) -> tuple[str, str]:
    tgt = str(target).strip()
    kname = "r104_entropy_coupled_weights"
    log2e_hex = _f32_hex(1.0 / math.log(2.0))
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_starts,",
        "    .param .u64 p_ends,",
        "    .param .u64 p_doc,",
        "    .param .u64 p_pchunk,",
        "    .param .u64 p_out,",
        "    .param .u32 p_M,",
        "    .param .u32 p_R,",
        "    .param .f32 p_inv_ntgt,",
        "    .param .f32 p_inv_temp",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_inv, %p_done, %p_gt, %p_r1;",
        "    .reg .u32 %r_bx, %r_tid, %r_m, %r_M, %r_R, %r_k, %r_rm1;",
        "    .reg .s32 %r_st, %r_en, %r_doc, %r_len;",
        "    .reg .u64 %rd_base, %rd_off, %rd_out, %rd_k, %rd_ptr;",
        "    .reg .f32 %f_len, %f_inv_n, %f_inv_t, %f_slen, %f_p, %f_sprob, %f_s;",
        "    .reg .f32 %f_rm1, %f_u, %f_diff, %f_logit, %f_mx, %f_sum, %f_ex, %f_w, %f_unif;",
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_m, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_M, [p_M];",
        "    setp.ge.u32 %p_oob, %r_m, %r_M;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u32 %r_R, [p_R];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    mul.wide.u32 %rd_off, %r_m, %r_R;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_out, %rd_out, %rd_off;",
        "",
        "    setp.le.u32 %p_r1, %r_R, 1;",
        "    @%p_r1 bra WRITE_R1;",
        "",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_doc];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.s32 %r_doc, [%rd_ptr];",
        "    setp.lt.s32 %p_inv, %r_doc, 0;",
        "    @%p_inv bra WRITE_UNIF;",
        "",
        "    ld.param.u64 %rd_base, [p_starts];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.s32 %r_st, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_ends];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.s32 %r_en, [%rd_ptr];",
        "    sub.s32 %r_len, %r_en, %r_st;",
        "    max.s32 %r_len, %r_len, 1;",
        "    cvt.rn.f32.s32 %f_len, %r_len;",
        "    ld.param.f32 %f_inv_n, [p_inv_ntgt];",
        "    sub.f32 %f_slen, %f_len, 0f3F800000;",
        "    mul.f32 %f_slen, %f_slen, %f_inv_n;",
        "    sub.f32 %f_slen, 0f3F800000, %f_slen;",
        "    max.f32 %f_slen, %f_slen, 0f00000000;",
        "    min.f32 %f_slen, %f_slen, 0f3F800000;",
        "",
        "    ld.param.u64 %rd_base, [p_pchunk];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_p, [%rd_ptr];",
        "    sub.f32 %f_sprob, %f_p, 0f3F000000;",
        "    mul.f32 %f_sprob, %f_sprob, 0f40000000;",
        "    max.f32 %f_sprob, %f_sprob, 0f00000000;",
        "    min.f32 %f_sprob, %f_sprob, 0f3F800000;",
        "",
        "    mul.f32 %f_s, %f_slen, 0f3F400000;",
        "    fma.rn.f32 %f_s, %f_sprob, 0f3E800000, %f_s;",
        "    max.f32 %f_s, %f_s, 0f00000000;",
        "    min.f32 %f_s, %f_s, 0f3F800000;",
        "",
        "    sub.u32 %r_rm1, %r_R, 1;",
        "    cvt.rn.f32.u32 %f_rm1, %r_rm1;",
        "    ld.param.f32 %f_inv_t, [p_inv_temp];",
        "",
        "    // Pass 1: max logit",
        "    mov.f32 %f_mx, 0fFF7FFFFF;",
        "    mov.u32 %r_k, 0;",
        "LOOP_MAX:",
        "    setp.ge.u32 %p_done, %r_k, %r_R;",
        "    @%p_done bra END_MAX;",
        "    cvt.rn.f32.u32 %f_u, %r_k;",
        "    div.rn.f32 %f_u, %f_u, %f_rm1;",
        "    sub.f32 %f_diff, %f_u, %f_s;",
        "    mul.f32 %f_logit, %f_diff, %f_diff;",
        "    mul.f32 %f_logit, %f_logit, %f_inv_t;",
        "    neg.f32 %f_logit, %f_logit;",
        "    setp.gt.f32 %p_gt, %f_logit, %f_mx;",
        "    selp.f32 %f_mx, %f_logit, %f_mx, %p_gt;",
        "    add.u32 %r_k, %r_k, 1;",
        "    bra LOOP_MAX;",
        "END_MAX:",
        "",
        "    // Pass 2: sum exp(logit - max)",
        "    mov.f32 %f_sum, 0f00000000;",
        "    mov.u32 %r_k, 0;",
        "LOOP_SUM:",
        "    setp.ge.u32 %p_done, %r_k, %r_R;",
        "    @%p_done bra END_SUM;",
        "    cvt.rn.f32.u32 %f_u, %r_k;",
        "    div.rn.f32 %f_u, %f_u, %f_rm1;",
        "    sub.f32 %f_diff, %f_u, %f_s;",
        "    mul.f32 %f_logit, %f_diff, %f_diff;",
        "    mul.f32 %f_logit, %f_logit, %f_inv_t;",
        "    neg.f32 %f_logit, %f_logit;",
        "    sub.f32 %f_logit, %f_logit, %f_mx;",
        f"    mul.f32 %f_logit, %f_logit, {log2e_hex};",
        "    ex2.approx.f32 %f_ex, %f_logit;",
        "    add.f32 %f_sum, %f_sum, %f_ex;",
        "    add.u32 %r_k, %r_k, 1;",
        "    bra LOOP_SUM;",
        "END_SUM:",
        "",
        "    // Pass 3: write normalized weights",
        "    mov.u32 %r_k, 0;",
        "LOOP_WR:",
        "    setp.ge.u32 %p_done, %r_k, %r_R;",
        "    @%p_done bra DONE;",
        "    cvt.rn.f32.u32 %f_u, %r_k;",
        "    div.rn.f32 %f_u, %f_u, %f_rm1;",
        "    sub.f32 %f_diff, %f_u, %f_s;",
        "    mul.f32 %f_logit, %f_diff, %f_diff;",
        "    mul.f32 %f_logit, %f_logit, %f_inv_t;",
        "    neg.f32 %f_logit, %f_logit;",
        "    sub.f32 %f_logit, %f_logit, %f_mx;",
        f"    mul.f32 %f_logit, %f_logit, {log2e_hex};",
        "    ex2.approx.f32 %f_ex, %f_logit;",
        "    div.rn.f32 %f_w, %f_ex, %f_sum;",
        "    cvt.u64.u32 %rd_k, %r_k;",
        "    shl.b64 %rd_k, %rd_k, 2;",
        "    add.u64 %rd_ptr, %rd_out, %rd_k;",
        "    st.global.f32 [%rd_ptr], %f_w;",
        "    add.u32 %r_k, %r_k, 1;",
        "    bra LOOP_WR;",
        "",
        "WRITE_R1:",
        "    st.global.f32 [%rd_out], 0f3F800000;",
        "    bra DONE;",
        "",
        "WRITE_UNIF:",
        "    cvt.rn.f32.u32 %f_unif, %r_R;",
        "    rcp.rn.f32 %f_unif, %f_unif;",
        "    mov.u32 %r_k, 0;",
        "LOOP_UNIF:",
        "    setp.ge.u32 %p_done, %r_k, %r_R;",
        "    @%p_done bra DONE;",
        "    cvt.u64.u32 %rd_k, %r_k;",
        "    shl.b64 %rd_k, %rd_k, 2;",
        "    add.u64 %rd_ptr, %rd_out, %rd_k;",
        "    st.global.f32 [%rd_ptr], %f_unif;",
        "    add.u32 %r_k, %r_k, 1;",
        "    bra LOOP_UNIF;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _entropy_coupled_v2_weights_ptx(target: str) -> tuple[str, str]:
    """Unconfounded zero-mean standardized surprise + absolute step-index kernel (1 CTA/seq)."""
    tgt = str(target).strip()
    kname = "r107_entropy_coupled_v2_weights"
    log2e_hex = _f32_hex(1.0 / math.log(2.0))
    eps_var_hex = _f32_hex(1e-4)
    neg40_hex = _f32_hex(-40.0)
    pos40_hex = _f32_hex(40.0)
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_starts,",
        "    .param .u64 p_ends,",
        "    .param .u64 p_doc,",
        "    .param .u64 p_pchunk,",
        "    .param .u64 p_out,",
        "    .param .u32 p_S,",
        "    .param .u32 p_R,",
        "    .param .u32 p_R_train,",
        "    .param .f32 p_inv_ntgt,",
        "    .param .f32 p_inv_temp,",
        "    .param .f32 p_z_scale",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_sum[8];",
        "    .shared .align 4 .f32 sm_sq[8];",
        "    .shared .align 4 .f32 sm_cnt[8];",
        "    .reg .pred %p_r1, %p_sdone, %p_inv, %p_done, %p_gt, %p_l0, %p_cpos;",
        "    .reg .u32 %r_b, %r_tid, %lane, %warp, %r_S, %r_R, %r_Rtr, %r_s, %r_k, %r_rtr_m1;",
        "    .reg .s32 %r_st, %r_en, %r_doc, %r_len;",
        "    .reg .u64 %rd_starts, %rd_ends, %rd_doc, %rd_pchunk, %rd_out;",
        "    .reg .u64 %rd_b0, %rd_idx, %rd_off, %rd_out_row, %rd_k, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_len, %f_inv_n, %f_inv_t, %f_zsc, %f_slen, %f_p, %f_sprob, %f_s;",
        "    .reg .f32 %f_sum, %f_sq, %f_cnt, %f_mu, %f_var, %f_inv_std, %f_z, %f_arg, %f_utgt;",
        "    .reg .f32 %f_inv_rtr, %f_u, %f_diff, %f_logit, %f_mx, %f_esum, %f_ex, %f_w, %f_unif, %sh;",
        "",
        "    mov.u32 %r_b, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_S, [p_S];",
        "    ld.param.u32 %r_R, [p_R];",
        "    ld.param.u32 %r_Rtr, [p_R_train];",
        "    ld.param.u64 %rd_starts, [p_starts];",
        "    ld.param.u64 %rd_ends, [p_ends];",
        "    ld.param.u64 %rd_doc, [p_doc];",
        "    ld.param.u64 %rd_pchunk, [p_pchunk];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.f32 %f_inv_n, [p_inv_ntgt];",
        "    ld.param.f32 %f_inv_t, [p_inv_temp];",
        "    ld.param.f32 %f_zsc, [p_z_scale];",
        "    mul.wide.u32 %rd_b0, %r_b, %r_S;",
        "",
        "    setp.le.u32 %p_r1, %r_R, 1;",
        "    @%p_r1 bra LOOP_R1;",
        "",
        "    // Pass 1: per-sequence mean & variance over valid (doc >= 0) chunks",
        "    mov.f32 %f_sum, 0f00000000;",
        "    mov.f32 %f_sq, 0f00000000;",
        "    mov.f32 %f_cnt, 0f00000000;",
        "    mov.u32 %r_s, %r_tid;",
        "LOOP_STATS:",
        "    setp.ge.u32 %p_sdone, %r_s, %r_S;",
        "    @%p_sdone bra END_STATS;",
        "    cvt.u64.u32 %rd_idx, %r_s;",
        "    add.u64 %rd_idx, %rd_b0, %rd_idx;",
        "    shl.b64 %rd_off, %rd_idx, 2;",
        "    add.u64 %rd_ptr, %rd_doc, %rd_off;",
        "    ld.global.s32 %r_doc, [%rd_ptr];",
        "    setp.lt.s32 %p_inv, %r_doc, 0;",
        "    @%p_inv bra NEXT_STATS;",
        "    add.u64 %rd_ptr, %rd_starts, %rd_off;",
        "    ld.global.s32 %r_st, [%rd_ptr];",
        "    add.u64 %rd_ptr, %rd_ends, %rd_off;",
        "    ld.global.s32 %r_en, [%rd_ptr];",
        "    sub.s32 %r_len, %r_en, %r_st;",
        "    max.s32 %r_len, %r_len, 1;",
        "    cvt.rn.f32.s32 %f_len, %r_len;",
        "    sub.f32 %f_slen, %f_len, 0f3F800000;",
        "    mul.f32 %f_slen, %f_slen, %f_inv_n;",
        "    sub.f32 %f_slen, 0f3F800000, %f_slen;",
        "    max.f32 %f_slen, %f_slen, 0f00000000;",
        "    min.f32 %f_slen, %f_slen, 0f3F800000;",
        "    add.u64 %rd_ptr, %rd_pchunk, %rd_off;",
        "    ld.global.f32 %f_p, [%rd_ptr];",
        "    sub.f32 %f_sprob, %f_p, 0f3F000000;",
        "    mul.f32 %f_sprob, %f_sprob, 0f40000000;",
        "    max.f32 %f_sprob, %f_sprob, 0f00000000;",
        "    min.f32 %f_sprob, %f_sprob, 0f3F800000;",
        "    mul.f32 %f_s, %f_slen, 0f3F400000;",
        "    fma.rn.f32 %f_s, %f_sprob, 0f3E800000, %f_s;",
        "    max.f32 %f_s, %f_s, 0f00000000;",
        "    min.f32 %f_s, %f_s, 0f3F800000;",
        "    add.f32 %f_sum, %f_sum, %f_s;",
        "    fma.rn.f32 %f_sq, %f_s, %f_s, %f_sq;",
        "    add.f32 %f_cnt, %f_cnt, 0f3F800000;",
        "NEXT_STATS:",
        "    add.u32 %r_s, %r_s, 256;",
        "    bra LOOP_STATS;",
        "END_STATS:",
        *emit_cta_reduce_sum_256("%f_sum", "sm_sum", label="ECV2_RED_SUM"),
        *emit_cta_reduce_sum_256("%f_sq", "sm_sq", label="ECV2_RED_SQ"),
        *emit_cta_reduce_sum_256("%f_cnt", "sm_cnt", label="ECV2_RED_CNT"),
        "",
        "    setp.gt.f32 %p_cpos, %f_cnt, 0f00000000;",
        "    @!%p_cpos bra ZERO_STATS;",
        "    div.rn.f32 %f_mu, %f_sum, %f_cnt;",
        "    div.rn.f32 %f_var, %f_sq, %f_cnt;",
        "    mul.f32 %f_ex, %f_mu, %f_mu;",
        "    sub.f32 %f_var, %f_var, %f_ex;",
        "    max.f32 %f_var, %f_var, 0f00000000;",
        f"    add.f32 %f_var, %f_var, {eps_var_hex};",
        "    sqrt.rn.f32 %f_inv_std, %f_var;",
        "    rcp.rn.f32 %f_inv_std, %f_inv_std;",
        "    bra PREP_PASS2;",
        "ZERO_STATS:",
        "    mov.f32 %f_mu, 0f00000000;",
        "    mov.f32 %f_inv_std, 0f00000000;",
        "PREP_PASS2:",
        "    // Absolute step-index scale anchored to max(1, R_train - 1)",
        "    sub.u32 %r_rtr_m1, %r_Rtr, 1;",
        "    max.u32 %r_rtr_m1, %r_rtr_m1, 1;",
        "    cvt.rn.f32.u32 %f_inv_rtr, %r_rtr_m1;",
        "    rcp.rn.f32 %f_inv_rtr, %f_inv_rtr;",
        "    cvt.rn.f32.u32 %f_unif, %r_R;",
        "    rcp.rn.f32 %f_unif, %f_unif;",
        "",
        "    // Pass 2: standardized sigmoid surprise + absolute-k Gaussian softmax",
        "    mov.u32 %r_s, %r_tid;",
        "LOOP_WRITE:",
        "    setp.ge.u32 %p_sdone, %r_s, %r_S;",
        "    @%p_sdone bra DONE;",
        "    cvt.u64.u32 %rd_idx, %r_s;",
        "    add.u64 %rd_idx, %rd_b0, %rd_idx;",
        "    shl.b64 %rd_off, %rd_idx, 2;",
        "    cvt.u64.u32 %rd_k, %r_R;",
        "    mul.lo.u64 %rd_out_row, %rd_idx, %rd_k;",
        "    shl.b64 %rd_out_row, %rd_out_row, 2;",
        "    add.u64 %rd_out_row, %rd_out, %rd_out_row;",
        "",
        "    add.u64 %rd_ptr, %rd_doc, %rd_off;",
        "    ld.global.s32 %r_doc, [%rd_ptr];",
        "    setp.lt.s32 %p_inv, %r_doc, 0;",
        "    @%p_inv bra WRITE_UNIF_ROW;",
        "",
        "    add.u64 %rd_ptr, %rd_starts, %rd_off;",
        "    ld.global.s32 %r_st, [%rd_ptr];",
        "    add.u64 %rd_ptr, %rd_ends, %rd_off;",
        "    ld.global.s32 %r_en, [%rd_ptr];",
        "    sub.s32 %r_len, %r_en, %r_st;",
        "    max.s32 %r_len, %r_len, 1;",
        "    cvt.rn.f32.s32 %f_len, %r_len;",
        "    sub.f32 %f_slen, %f_len, 0f3F800000;",
        "    mul.f32 %f_slen, %f_slen, %f_inv_n;",
        "    sub.f32 %f_slen, 0f3F800000, %f_slen;",
        "    max.f32 %f_slen, %f_slen, 0f00000000;",
        "    min.f32 %f_slen, %f_slen, 0f3F800000;",
        "    add.u64 %rd_ptr, %rd_pchunk, %rd_off;",
        "    ld.global.f32 %f_p, [%rd_ptr];",
        "    sub.f32 %f_sprob, %f_p, 0f3F000000;",
        "    mul.f32 %f_sprob, %f_sprob, 0f40000000;",
        "    max.f32 %f_sprob, %f_sprob, 0f00000000;",
        "    min.f32 %f_sprob, %f_sprob, 0f3F800000;",
        "    mul.f32 %f_s, %f_slen, 0f3F400000;",
        "    fma.rn.f32 %f_s, %f_sprob, 0f3E800000, %f_s;",
        "    max.f32 %f_s, %f_s, 0f00000000;",
        "    min.f32 %f_s, %f_s, 0f3F800000;",
        "",
        "    sub.f32 %f_z, %f_s, %f_mu;",
        "    mul.f32 %f_z, %f_z, %f_inv_std;",
        "    mul.f32 %f_arg, %f_z, %f_zsc;",
        "    neg.f32 %f_arg, %f_arg;",
        f"    max.f32 %f_arg, %f_arg, {neg40_hex};",
        f"    min.f32 %f_arg, %f_arg, {pos40_hex};",
        f"    mul.f32 %f_arg, %f_arg, {log2e_hex};",
        "    ex2.approx.f32 %f_ex, %f_arg;",
        "    add.f32 %f_ex, %f_ex, 0f3F800000;",
        "    rcp.rn.f32 %f_utgt, %f_ex;",
        "",
        "    mov.f32 %f_mx, 0fFF7FFFFF;",
        "    mov.u32 %r_k, 0;",
        "LOOP_MAX2:",
        "    setp.ge.u32 %p_done, %r_k, %r_R;",
        "    @%p_done bra END_MAX2;",
        "    cvt.rn.f32.u32 %f_u, %r_k;",
        "    mul.f32 %f_u, %f_u, %f_inv_rtr;",
        "    sub.f32 %f_diff, %f_u, %f_utgt;",
        "    mul.f32 %f_logit, %f_diff, %f_diff;",
        "    mul.f32 %f_logit, %f_logit, %f_inv_t;",
        "    neg.f32 %f_logit, %f_logit;",
        "    setp.gt.f32 %p_gt, %f_logit, %f_mx;",
        "    selp.f32 %f_mx, %f_logit, %f_mx, %p_gt;",
        "    add.u32 %r_k, %r_k, 1;",
        "    bra LOOP_MAX2;",
        "END_MAX2:",
        "",
        "    mov.f32 %f_esum, 0f00000000;",
        "    mov.u32 %r_k, 0;",
        "LOOP_SUM2:",
        "    setp.ge.u32 %p_done, %r_k, %r_R;",
        "    @%p_done bra END_SUM2;",
        "    cvt.rn.f32.u32 %f_u, %r_k;",
        "    mul.f32 %f_u, %f_u, %f_inv_rtr;",
        "    sub.f32 %f_diff, %f_u, %f_utgt;",
        "    mul.f32 %f_logit, %f_diff, %f_diff;",
        "    mul.f32 %f_logit, %f_logit, %f_inv_t;",
        "    neg.f32 %f_logit, %f_logit;",
        "    sub.f32 %f_logit, %f_logit, %f_mx;",
        f"    mul.f32 %f_logit, %f_logit, {log2e_hex};",
        "    ex2.approx.f32 %f_ex, %f_logit;",
        "    add.f32 %f_esum, %f_esum, %f_ex;",
        "    add.u32 %r_k, %r_k, 1;",
        "    bra LOOP_SUM2;",
        "END_SUM2:",
        "",
        "    mov.u32 %r_k, 0;",
        "LOOP_WR2:",
        "    setp.ge.u32 %p_done, %r_k, %r_R;",
        "    @%p_done bra NEXT_WRITE;",
        "    cvt.rn.f32.u32 %f_u, %r_k;",
        "    mul.f32 %f_u, %f_u, %f_inv_rtr;",
        "    sub.f32 %f_diff, %f_u, %f_utgt;",
        "    mul.f32 %f_logit, %f_diff, %f_diff;",
        "    mul.f32 %f_logit, %f_logit, %f_inv_t;",
        "    neg.f32 %f_logit, %f_logit;",
        "    sub.f32 %f_logit, %f_logit, %f_mx;",
        f"    mul.f32 %f_logit, %f_logit, {log2e_hex};",
        "    ex2.approx.f32 %f_ex, %f_logit;",
        "    div.rn.f32 %f_w, %f_ex, %f_esum;",
        "    cvt.u64.u32 %rd_k, %r_k;",
        "    shl.b64 %rd_k, %rd_k, 2;",
        "    add.u64 %rd_ptr, %rd_out_row, %rd_k;",
        "    st.global.f32 [%rd_ptr], %f_w;",
        "    add.u32 %r_k, %r_k, 1;",
        "    bra LOOP_WR2;",
        "",
        "WRITE_UNIF_ROW:",
        "    mov.u32 %r_k, 0;",
        "LOOP_UNIF2:",
        "    setp.ge.u32 %p_done, %r_k, %r_R;",
        "    @%p_done bra NEXT_WRITE;",
        "    cvt.u64.u32 %rd_k, %r_k;",
        "    shl.b64 %rd_k, %rd_k, 2;",
        "    add.u64 %rd_ptr, %rd_out_row, %rd_k;",
        "    st.global.f32 [%rd_ptr], %f_unif;",
        "    add.u32 %r_k, %r_k, 1;",
        "    bra LOOP_UNIF2;",
        "",
        "NEXT_WRITE:",
        "    add.u32 %r_s, %r_s, 256;",
        "    bra LOOP_WRITE;",
        "",
        "LOOP_R1:",
        "    mov.u32 %r_s, %r_tid;",
        "LOOP_R1_BODY:",
        "    setp.ge.u32 %p_sdone, %r_s, %r_S;",
        "    @%p_sdone bra DONE;",
        "    cvt.u64.u32 %rd_idx, %r_s;",
        "    add.u64 %rd_idx, %rd_b0, %rd_idx;",
        "    shl.b64 %rd_off, %rd_idx, 2;",
        "    add.u64 %rd_ptr, %rd_out, %rd_off;",
        "    st.global.f32 [%rd_ptr], 0f3F800000;",
        "    add.u32 %r_s, %r_s, 256;",
        "    bra LOOP_R1_BODY;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


# --- 6. Column Extract / Pack / Const Fill / Telemetry PTX Helpers ---


def _extract_col_f32_ptx(target: str) -> tuple[str, str]:
    tgt = str(target).strip()
    kname = "r104_extract_col_f32"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_src,",
        "    .param .u64 p_dst,",
        "    .param .u32 p_M,",
        "    .param .u32 p_R,",
        "    .param .u32 p_k",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_m, %r_M, %r_R, %r_k;",
        "    .reg .u64 %rd_base, %rd_off, %rd_k, %rd_ptr;",
        "    .reg .f32 %f_v;",
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_m, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_M, [p_M];",
        "    setp.ge.u32 %p_oob, %r_m, %r_M;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u32 %r_R, [p_R];",
        "    ld.param.u32 %r_k, [p_k];",
        "    mul.wide.u32 %rd_off, %r_m, %r_R;",
        "    cvt.u64.u32 %rd_k, %r_k;",
        "    add.u64 %rd_off, %rd_off, %rd_k;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_src];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_v, [%rd_ptr];",
        "",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_dst];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_v;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _write_col_k_f32_ptx(target: str) -> tuple[str, str]:
    tgt = str(target).strip()
    kname = "r104_write_col_k_f32"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_src,",
        "    .param .u64 p_dst,",
        "    .param .u32 p_M,",
        "    .param .u32 p_R,",
        "    .param .u32 p_k",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_m, %r_M, %r_R, %r_k;",
        "    .reg .u64 %rd_base, %rd_off, %rd_k, %rd_ptr;",
        "    .reg .f32 %f_v;",
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_m, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_M, [p_M];",
        "    setp.ge.u32 %p_oob, %r_m, %r_M;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_src];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_v, [%rd_ptr];",
        "",
        "    ld.param.u32 %r_R, [p_R];",
        "    ld.param.u32 %r_k, [p_k];",
        "    mul.wide.u32 %rd_off, %r_m, %r_R;",
        "    cvt.u64.u32 %rd_k, %r_k;",
        "    add.u64 %rd_off, %rd_off, %rd_k;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_dst];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_v;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _fill_col_const_f32_ptx(target: str) -> tuple[str, str]:
    tgt = str(target).strip()
    kname = "r104_fill_col_const_f32"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dst,",
        "    .param .u32 p_M,",
        "    .param .u32 p_R,",
        "    .param .u32 p_k,",
        "    .param .f32 p_val",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_m, %r_M, %r_R, %r_k;",
        "    .reg .u64 %rd_base, %rd_off, %rd_k, %rd_ptr;",
        "    .reg .f32 %f_v;",
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_m, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_M, [p_M];",
        "    setp.ge.u32 %p_oob, %r_m, %r_M;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u32 %r_R, [p_R];",
        "    ld.param.u32 %r_k, [p_k];",
        "    ld.param.f32 %f_v, [p_val];",
        "    mul.wide.u32 %rd_off, %r_m, %r_R;",
        "    cvt.u64.u32 %rd_k, %r_k;",
        "    add.u64 %rd_off, %rd_off, %rd_k;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_dst];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_v;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _raw_boundary_sum_ptx(target: str) -> tuple[str, str]:
    tgt = str(target).strip()
    kname = "r104_raw_boundary_sum"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_bmask,",
        "    .param .u64 p_out,",
        "    .param .u32 p_L",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_s[8];",
        "    .reg .pred %p_done, %p_l0, %p_t0;",
        "    .reg .u32 %r_b, %r_tid, %r_t, %r_L, %lane, %warp;",
        "    .reg .s32 %r_v;",
        "    .reg .u64 %rd_row, %rd_off, %rd_ptr, %rd_out, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_v, %f_acc, %sh;",
        "",
        "    mov.u32 %r_b, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_L, [p_L];",
        "    mul.wide.u32 %rd_off, %r_b, %r_L;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_row, [p_bmask];",
        "    add.u64 %rd_row, %rd_row, %rd_off;",
        "",
        "    mov.f32 %f_acc, 0f00000000;",
        "    mov.u32 %r_t, %r_tid;",
        "LOOP_T:",
        "    setp.ge.u32 %p_done, %r_t, %r_L;",
        "    @%p_done bra END_T;",
        "    cvt.u64.u32 %rd_off, %r_t;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_row, %rd_off;",
        "    ld.global.s32 %r_v, [%rd_ptr];",
        "    cvt.rn.f32.s32 %f_v, %r_v;",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    add.u32 %r_t, %r_t, 256;",
        "    bra LOOP_T;",
        "END_T:",
        *emit_cta_reduce_sum_256("%f_acc", "sm_s", label="AFTER_RBS"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    ld.param.u64 %rd_out, [p_out];",
        "    cvt.u64.u32 %rd_off, %r_b;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_out, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_acc;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _step_delta_l2_ptx(target: str, *, dt: str) -> tuple[str, str]:
    """Fast deterministic multi-CTA warp-per-row Stage 1 L2 trajectory delta reduction."""
    tgt = str(target).strip()
    sh = _elem_shift(dt)
    kname = f"r107_step_delta_l2_s1_{dt}"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_hcur,",
        "    .param .u64 p_hprev,",
        "    .param .u64 p_doc,",
        "    .param .u64 p_part,",
        "    .param .u32 p_M,",
        "    .param .u32 p_D",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_tot[8];",
        "    .shared .align 4 .f32 sm_cnt[8];",
        "    .reg .pred %p_mdone, %p_ddone, %p_l0, %p_t0, %p_hasdoc, %p_skip, %p_w;",
        "    .reg .u32 %r_bx, %r_nbx, %r_tid, %r_m, %r_stride, %r_M, %r_d, %r_D, %lane, %warp, %r_i;",
        "    .reg .s32 %r_doc;",
        "    .reg .u64 %rd_hc, %rd_hp, %rd_doc, %rd_part, %rd_row, %rd_off, %rd_d, %rd_ptr, %rd_sm;",
        "    .reg .f32 %f_a, %f_b, %f_df, %f_sq, %f_norm, %f_tot, %f_cnt, %f_ctot, %f_ccnt, %f_v, %sh;",
        *(["    .reg .b16 %h0;"] if dt == "bfloat16" else []),
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_nbx, %nctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u32 %r_D, [p_D];",
        "    ld.param.u64 %rd_hc, [p_hcur];",
        "    ld.param.u64 %rd_hp, [p_hprev];",
        "    ld.param.u64 %rd_doc, [p_doc];",
        "    setp.ne.u64 %p_hasdoc, %rd_doc, 0;",
        "",
        "    shl.b32 %r_stride, %r_nbx, 3;",
        "    mad.lo.u32 %r_m, %r_bx, 8, %warp;",
        "    mov.f32 %f_tot, 0f00000000;",
        "    mov.f32 %f_cnt, 0f00000000;",
        "LOOP_M:",
        "    setp.ge.u32 %p_mdone, %r_m, %r_M;",
        "    @%p_mdone bra END_M;",
        "    @!%p_hasdoc bra ROW_VALID;",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_doc, %rd_off;",
        "    ld.global.s32 %r_doc, [%rd_ptr];",
        "    setp.lt.s32 %p_skip, %r_doc, 0;",
        "    @%p_skip bra NEXT_M;",
        "ROW_VALID:",
        "    mul.wide.u32 %rd_row, %r_m, %r_D;",
        "    mov.f32 %f_sq, 0f00000000;",
        "    mov.u32 %r_d, %lane;",
        "LOOP_D:",
        "    setp.ge.u32 %p_ddone, %r_d, %r_D;",
        "    @%p_ddone bra END_D;",
        "    cvt.u64.u32 %rd_d, %r_d;",
        "    add.u64 %rd_off, %rd_row, %rd_d;",
        f"    shl.b64 %rd_off, %rd_off, {sh};",
        "    add.u64 %rd_ptr, %rd_hc, %rd_off;",
        *emit_ld_elem(dt, "%f_a", "%rd_ptr", "%h0"),
        "    add.u64 %rd_ptr, %rd_hp, %rd_off;",
        *emit_ld_elem(dt, "%f_b", "%rd_ptr", "%h0"),
        "    sub.f32 %f_df, %f_a, %f_b;",
        "    fma.rn.f32 %f_sq, %f_df, %f_df, %f_sq;",
        "    add.u32 %r_d, %r_d, 32;",
        "    bra LOOP_D;",
        "END_D:",
        *emit_warp_reduce_sum("%f_sq", "%sh"),
        "    sqrt.rn.f32 %f_norm, %f_sq;",
        "    add.f32 %f_tot, %f_tot, %f_norm;",
        "    add.f32 %f_cnt, %f_cnt, 0f3F800000;",
        "NEXT_M:",
        "    add.u32 %r_m, %r_m, %r_stride;",
        "    bra LOOP_M;",
        "END_M:",
        "    setp.eq.u32 %p_l0, %lane, 0;",
        "    @!%p_l0 bra AFTER_WARP_ST;",
        "    mul.wide.u32 %rd_off, %warp, 4;",
        "    mov.u64 %rd_sm, sm_tot;",
        "    add.u64 %rd_sm, %rd_sm, %rd_off;",
        "    st.shared.f32 [%rd_sm], %f_tot;",
        "    mov.u64 %rd_sm, sm_cnt;",
        "    add.u64 %rd_sm, %rd_sm, %rd_off;",
        "    st.shared.f32 [%rd_sm], %f_cnt;",
        "AFTER_WARP_ST:",
        "    bar.sync 0;",
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    mov.f32 %f_ctot, 0f00000000;",
        "    mov.f32 %f_ccnt, 0f00000000;",
        "    mov.u32 %r_i, 0;",
        "LOOP_W:",
        "    setp.ge.u32 %p_w, %r_i, 8;",
        "    @%p_w bra STORE_PART;",
        "    mul.wide.u32 %rd_off, %r_i, 4;",
        "    mov.u64 %rd_sm, sm_tot;",
        "    add.u64 %rd_sm, %rd_sm, %rd_off;",
        "    ld.shared.f32 %f_v, [%rd_sm];",
        "    add.f32 %f_ctot, %f_ctot, %f_v;",
        "    mov.u64 %rd_sm, sm_cnt;",
        "    add.u64 %rd_sm, %rd_sm, %rd_off;",
        "    ld.shared.f32 %f_v, [%rd_sm];",
        "    add.f32 %f_ccnt, %f_ccnt, %f_v;",
        "    add.u32 %r_i, %r_i, 1;",
        "    bra LOOP_W;",
        "STORE_PART:",
        "    ld.param.u64 %rd_part, [p_part];",
        "    mul.wide.u32 %rd_off, %r_bx, 8;",
        "    add.u64 %rd_ptr, %rd_part, %rd_off;",
        "    st.global.f32 [%rd_ptr+0], %f_ctot;",
        "    st.global.f32 [%rd_ptr+4], %f_ccnt;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _step_delta_l2_reduce_ptx(target: str) -> tuple[str, str]:
    """Deterministic Stage 2 reduction over CTA partial (tot, cnt) pairs."""
    tgt = str(target).strip()
    kname = "r107_step_delta_l2_s2"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_part,",
        "    .param .u64 p_out,",
        "    .param .u32 p_nctas",
        ")",
        ".maxntid 32, 1, 1",
        "{",
        "    .reg .pred %p_t0, %p_done, %p_vpos;",
        "    .reg .u32 %r_tid, %r_i, %r_n;",
        "    .reg .u64 %rd_part, %rd_out, %rd_off, %rd_ptr;",
        "    .reg .f32 %f_tot, %f_cnt, %f_v, %f_res;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    ld.param.u64 %rd_part, [p_part];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u32 %r_n, [p_nctas];",
        "    mov.f32 %f_tot, 0f00000000;",
        "    mov.f32 %f_cnt, 0f00000000;",
        "    mov.u32 %r_i, 0;",
        "LOOP_C:",
        "    setp.ge.u32 %p_done, %r_i, %r_n;",
        "    @%p_done bra END_C;",
        "    mul.wide.u32 %rd_off, %r_i, 8;",
        "    add.u64 %rd_ptr, %rd_part, %rd_off;",
        "    ld.global.f32 %f_v, [%rd_ptr+0];",
        "    add.f32 %f_tot, %f_tot, %f_v;",
        "    ld.global.f32 %f_v, [%rd_ptr+4];",
        "    add.f32 %f_cnt, %f_cnt, %f_v;",
        "    add.u32 %r_i, %r_i, 1;",
        "    bra LOOP_C;",
        "END_C:",
        "    setp.gt.f32 %p_vpos, %f_cnt, 0f00000000;",
        "    @!%p_vpos bra ZERO_RES;",
        "    div.rn.f32 %f_res, %f_tot, %f_cnt;",
        "    bra STORE_RES;",
        "ZERO_RES:",
        "    mov.f32 %f_res, 0f00000000;",
        "STORE_RES:",
        "    st.global.f32 [%rd_out], %f_res;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


# --- 7. R109-v3 Strictly Causal Depth & Expected-NLL Pure-PTX Helpers ---

_BLACKWELL_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f", "sm_107f")


def _scale_by_vec_idx_ptx(target: str, *, in_dt: str, out_dt: str) -> tuple[str, str]:
    """Zero-spill elementwise ``dst[i] = src[i] * vec[k]`` (used for both fwd and bwd)."""
    tgt = str(target).strip()
    ish, osh = _elem_shift(in_dt), _elem_shift(out_dt)
    need_h16 = "bfloat16" in (in_dt, out_dt)
    kname = f"r109_scale_vec_idx_{in_dt}_{out_dt}"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_src,",
        "    .param .u64 p_vec,",
        "    .param .u64 p_dst,",
        "    .param .u32 p_N,",
        "    .param .u32 p_k",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_i, %r_N, %r_k;",
        "    .reg .u64 %rd_base, %rd_off, %rd_ptr;",
        "    .reg .f32 %f_w, %f_v;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_N, [p_N];",
        "    setp.ge.u32 %p_oob, %r_i, %r_N;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u32 %r_k, [p_k];",
        "    cvt.u64.u32 %rd_off, %r_k;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_vec];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_w, [%rd_ptr];",
        "",
        "    cvt.u64.u32 %rd_off, %r_i;",
        f"    shl.b64 %rd_off, %rd_off, {ish};",
        "    ld.param.u64 %rd_base, [p_src];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_ld_elem(in_dt, "%f_v", "%rd_ptr", "%h0"),
        "    mul.f32 %f_v, %f_v, %f_w;",
        "    cvt.u64.u32 %rd_off, %r_i;",
        f"    shl.b64 %rd_off, %rd_off, {osh};",
        "    ld.param.u64 %rd_base, [p_dst];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_st_elem(out_dt, "%f_v", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _bcast_1d_to_3d_f32_ptx(target: str) -> tuple[str, str]:
    """Zero-spill broadcast ``f32[R] -> f32[B, S, R]``."""
    tgt = str(target).strip()
    kname = "r109_bcast_1d_to_3d_f32"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_vec,",
        "    .param .u64 p_dst,",
        "    .param .u32 p_N,",
        "    .param .u32 p_R",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_i, %r_N, %r_R, %r_k;",
        "    .reg .u64 %rd_base, %rd_off, %rd_ptr;",
        "    .reg .f32 %f_v;",
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_N, [p_N];",
        "    setp.ge.u32 %p_oob, %r_i, %r_N;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u32 %r_R, [p_R];",
        "    rem.u32 %r_k, %r_i, %r_R;",
        "    cvt.u64.u32 %rd_off, %r_k;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_vec];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_v, [%rd_ptr];",
        "",
        "    cvt.u64.u32 %rd_off, %r_i;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_dst];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_v;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _causal_router_feats_f32_ptx(target: str) -> tuple[str, str]:
    """Strictly causal Ouro gate features ``(p_chunk - 1/N, log1p(prev_chunk_len)/log1p(N))``."""
    tgt = str(target).strip()
    kname = "r109_causal_router_feats_f32"
    ln2_hex = _f32_hex(math.log(2.0))
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_starts,",
        "    .param .u64 p_doc,",
        "    .param .u64 p_pchunk,",
        "    .param .u64 p_pfeat,",
        "    .param .u64 p_lfeat,",
        "    .param .u32 p_M,",
        "    .param .u32 p_S,",
        "    .param .f32 p_ntgt,",
        "    .param .f32 p_inv_ntgt,",
        "    .param .f32 p_inv_log1p_n",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_inv, %p_jpos, %p_same;",
        "    .reg .u32 %r_bx, %r_tid, %r_m, %r_M, %r_S, %r_j;",
        "    .reg .s32 %s_doc, %s_pdoc, %s_st, %s_pst, %s_diff;",
        "    .reg .u64 %rd_base, %rd_off, %rd_ptr, %rd_pptr;",
        "    .reg .f32 %f_pc, %f_pf, %f_lf, %f_plen, %f_ntgt, %f_inv_n, %f_inv_ln;",
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_m, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_M, [p_M];",
        "    setp.ge.u32 %p_oob, %r_m, %r_M;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_doc];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.s32 %s_doc, [%rd_ptr];",
        "    setp.lt.s32 %p_inv, %s_doc, 0;",
        "    @%p_inv bra WRITE_ZERO;",
        "",
        "    ld.param.u32 %r_S, [p_S];",
        "    rem.u32 %r_j, %r_m, %r_S;",
        "    setp.gt.u32 %p_jpos, %r_j, 0;",
        "    mov.s32 %s_pdoc, -2;",
        "    sub.u64 %rd_pptr, %rd_ptr, 4;",
        "    @%p_jpos ld.global.s32 %s_pdoc, [%rd_pptr];",
        "    setp.eq.s32 %p_same, %s_doc, %s_pdoc;",
        "    and.pred %p_same, %p_same, %p_jpos;",
        "",
        "    ld.param.f32 %f_ntgt, [p_ntgt];",
        "    mov.f32 %f_plen, %f_ntgt;",
        "    @!%p_same bra COMPUTE;",
        "    ld.param.u64 %rd_base, [p_starts];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.s32 %s_st, [%rd_ptr];",
        "    sub.u64 %rd_pptr, %rd_ptr, 4;",
        "    ld.global.s32 %s_pst, [%rd_pptr];",
        "    sub.s32 %s_diff, %s_st, %s_pst;",
        "    max.s32 %s_diff, %s_diff, 1;",
        "    cvt.rn.f32.s32 %f_plen, %s_diff;",
        "",
        "COMPUTE:",
        "    ld.param.u64 %rd_base, [p_pchunk];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_pc, [%rd_ptr];",
        "    ld.param.f32 %f_inv_n, [p_inv_ntgt];",
        "    sub.f32 %f_pf, %f_pc, %f_inv_n;",
        "    add.f32 %f_lf, %f_plen, 0f3F800000;",
        "    lg2.approx.f32 %f_lf, %f_lf;",
        f"    mul.f32 %f_lf, %f_lf, {ln2_hex};",
        "    ld.param.f32 %f_inv_ln, [p_inv_log1p_n];",
        "    mul.f32 %f_lf, %f_lf, %f_inv_ln;",
        "    bra STORE;",
        "",
        "WRITE_ZERO:",
        "    mov.f32 %f_pf, 0f00000000;",
        "    mov.f32 %f_lf, 0f00000000;",
        "STORE:",
        "    ld.param.u64 %rd_base, [p_pfeat];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_pf;",
        "    ld.param.u64 %rd_base, [p_lfeat];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_lf;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _affine_2feats_fwd_ptx(target: str) -> tuple[str, str]:
    """Zero-spill ``out[m] = wp[0] * f0[m] + wl[0] * f1[m]``."""
    tgt = str(target).strip()
    kname = "r109_affine_2feats_fwd"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_f0,",
        "    .param .u64 p_f1,",
        "    .param .u64 p_w0,",
        "    .param .u64 p_w1,",
        "    .param .u64 p_out,",
        "    .param .u32 p_M",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_m, %r_M;",
        "    .reg .u64 %rd_base, %rd_off, %rd_ptr;",
        "    .reg .f32 %f_w0, %f_w1, %f_a, %f_b, %f_y;",
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_m, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_M, [p_M];",
        "    setp.ge.u32 %p_oob, %r_m, %r_M;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u64 %rd_base, [p_w0];",
        "    ld.global.f32 %f_w0, [%rd_base];",
        "    ld.param.u64 %rd_base, [p_w1];",
        "    ld.global.f32 %f_w1, [%rd_base];",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_f0];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_a, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_f1];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_b, [%rd_ptr];",
        "    mul.f32 %f_y, %f_w0, %f_a;",
        "    fma.rn.f32 %f_y, %f_w1, %f_b, %f_y;",
        "    ld.param.u64 %rd_base, [p_out];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_y;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _affine_2feats_bwd_ptx(target: str) -> tuple[str, str]:
    """Deterministic zero-atomic single-CTA backward for ``_affine_2feats``."""
    tgt = str(target).strip()
    kname = "r109_affine_2feats_bwd"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_f0,",
        "    .param .u64 p_f1,",
        "    .param .u64 p_dy,",
        "    .param .u64 p_dw0,",
        "    .param .u64 p_dw1,",
        "    .param .u32 p_M",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_0[8];",
        "    .shared .align 4 .f32 sm_1[8];",
        "    .reg .pred %p_done, %p_l0, %p_t0, %p_null;",
        "    .reg .u32 %r_tid, %r_m, %r_M, %lane, %warp;",
        "    .reg .u64 %rd_f0, %rd_f1, %rd_dy, %rd_off, %rd_ptr, %rd_out, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_a, %f_b, %f_dy, %f_s0, %f_s1, %sh;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u64 %rd_f0, [p_f0];",
        "    ld.param.u64 %rd_f1, [p_f1];",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "",
        "    mov.f32 %f_s0, 0f00000000;",
        "    mov.f32 %f_s1, 0f00000000;",
        "    mov.u32 %r_m, %r_tid;",
        "LOOP_M:",
        "    setp.ge.u32 %p_done, %r_m, %r_M;",
        "    @%p_done bra END_M;",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_dy, %rd_off;",
        "    ld.global.f32 %f_dy, [%rd_ptr];",
        "    add.u64 %rd_ptr, %rd_f0, %rd_off;",
        "    ld.global.f32 %f_a, [%rd_ptr];",
        "    add.u64 %rd_ptr, %rd_f1, %rd_off;",
        "    ld.global.f32 %f_b, [%rd_ptr];",
        "    fma.rn.f32 %f_s0, %f_dy, %f_a, %f_s0;",
        "    fma.rn.f32 %f_s1, %f_dy, %f_b, %f_s1;",
        "    add.u32 %r_m, %r_m, 256;",
        "    bra LOOP_M;",
        "END_M:",
        *emit_cta_reduce_sum_256("%f_s0", "sm_0", label="AFTER_AF2_0"),
        *emit_cta_reduce_sum_256("%f_s1", "sm_1", label="AFTER_AF2_1"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    ld.param.u64 %rd_out, [p_dw0];",
        "    setp.eq.u64 %p_null, %rd_out, 0;",
        "    @%p_null bra WR_1;",
        "    st.global.f32 [%rd_out], %f_s0;",
        "WR_1:",
        "    ld.param.u64 %rd_out, [p_dw1];",
        "    setp.eq.u64 %p_null, %rd_out, 0;",
        "    @%p_null bra DONE;",
        "    st.global.f32 [%rd_out], %f_s1;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _causal_pchunk_weights_ptx(target: str) -> tuple[str, str]:
    """Strictly causal zero-param spatial-depth weights (ONLY p_chunk + prev_chunk_len, NO chunk_ends!)."""
    tgt = str(target).strip()
    kname = "r109_causal_pchunk_weights"
    log2e_hex = _f32_hex(1.0 / math.log(2.0))
    ln2_hex = _f32_hex(math.log(2.0))
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_starts,",
        "    .param .u64 p_doc,",
        "    .param .u64 p_pchunk,",
        "    .param .u64 p_out,",
        "    .param .u32 p_M,",
        "    .param .u32 p_S,",
        "    .param .u32 p_R,",
        "    .param .u32 p_Rtr,",
        "    .param .f32 p_ntgt,",
        "    .param .f32 p_log1p_n,",
        "    .param .f32 p_inv_denom,",
        "    .param .f32 p_wp,",
        "    .param .f32 p_wl,",
        "    .param .f32 p_inv_temp",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_r1, %p_inv, %p_jpos, %p_same, %p_done, %p_gt;",
        "    .reg .u32 %r_bx, %r_tid, %r_m, %r_M, %r_S, %r_R, %r_Rtr, %r_j, %r_k, %r_rtr_m1;",
        "    .reg .s32 %s_doc, %s_pdoc, %s_st, %s_pst, %s_diff;",
        "    .reg .u64 %rd_base, %rd_off, %rd_out, %rd_ptr, %rd_pptr, %rd_k;",
        "    .reg .f32 %f_plen, %f_ntgt, %f_logn, %f_invd, %f_wp, %f_wl, %f_invt;",
        "    .reg .f32 %f_lp, %f_slen, %f_pc, %f_sprob, %f_s, %f_inv_rtr;",
        "    .reg .f32 %f_u, %f_diff, %f_logit, %f_mx, %f_sum, %f_ex, %f_w, %f_unif;",
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_m, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_M, [p_M];",
        "    setp.ge.u32 %p_oob, %r_m, %r_M;",
        "    @%p_oob bra DONE;",
        "",
        "    ld.param.u32 %r_R, [p_R];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    mul.wide.u32 %rd_off, %r_m, %r_R;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_out, %rd_out, %rd_off;",
        "",
        "    setp.le.u32 %p_r1, %r_R, 1;",
        "    @%p_r1 bra WRITE_R1;",
        "",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_doc];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.s32 %s_doc, [%rd_ptr];",
        "    setp.lt.s32 %p_inv, %s_doc, 0;",
        "    @%p_inv bra WRITE_UNIF;",
        "",
        "    ld.param.u32 %r_S, [p_S];",
        "    rem.u32 %r_j, %r_m, %r_S;",
        "    setp.gt.u32 %p_jpos, %r_j, 0;",
        "    mov.s32 %s_pdoc, -2;",
        "    sub.u64 %rd_pptr, %rd_ptr, 4;",
        "    @%p_jpos ld.global.s32 %s_pdoc, [%rd_pptr];",
        "    setp.eq.s32 %p_same, %s_doc, %s_pdoc;",
        "    and.pred %p_same, %p_same, %p_jpos;",
        "",
        "    ld.param.f32 %f_ntgt, [p_ntgt];",
        "    mov.f32 %f_plen, %f_ntgt;",
        "    @!%p_same bra COMP_SURP;",
        "    ld.param.u64 %rd_base, [p_starts];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.s32 %s_st, [%rd_ptr];",
        "    sub.u64 %rd_pptr, %rd_ptr, 4;",
        "    ld.global.s32 %s_pst, [%rd_pptr];",
        "    sub.s32 %s_diff, %s_st, %s_pst;",
        "    max.s32 %s_diff, %s_diff, 1;",
        "    cvt.rn.f32.s32 %f_plen, %s_diff;",
        "",
        "COMP_SURP:",
        "    add.f32 %f_lp, %f_plen, 0f3F800000;",
        "    lg2.approx.f32 %f_lp, %f_lp;",
        f"    mul.f32 %f_lp, %f_lp, {ln2_hex};",
        "    ld.param.f32 %f_logn, [p_log1p_n];",
        "    ld.param.f32 %f_invd, [p_inv_denom];",
        "    sub.f32 %f_slen, %f_logn, %f_lp;",
        "    mul.f32 %f_slen, %f_slen, %f_invd;",
        "    fma.rn.f32 %f_slen, %f_slen, 0f3F000000, 0f3F000000;",
        "    max.f32 %f_slen, %f_slen, 0f00000000;",
        "    min.f32 %f_slen, %f_slen, 0f3F800000;",
        "",
        "    ld.param.u64 %rd_base, [p_pchunk];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_pc, [%rd_ptr];",
        "    sub.f32 %f_sprob, %f_pc, 0f3F000000;",
        "    mul.f32 %f_sprob, %f_sprob, 0f40000000;",
        "    max.f32 %f_sprob, %f_sprob, 0f00000000;",
        "    min.f32 %f_sprob, %f_sprob, 0f3F800000;",
        "",
        "    ld.param.f32 %f_wp, [p_wp];",
        "    ld.param.f32 %f_wl, [p_wl];",
        "    mul.f32 %f_s, %f_wp, %f_sprob;",
        "    fma.rn.f32 %f_s, %f_wl, %f_slen, %f_s;",
        "    max.f32 %f_s, %f_s, 0f00000000;",
        "    min.f32 %f_s, %f_s, 0f3F800000;",
        "",
        "    ld.param.u32 %r_Rtr, [p_Rtr];",
        "    sub.u32 %r_rtr_m1, %r_Rtr, 1;",
        "    max.u32 %r_rtr_m1, %r_rtr_m1, 1;",
        "    cvt.rn.f32.u32 %f_inv_rtr, %r_rtr_m1;",
        "    rcp.rn.f32 %f_inv_rtr, %f_inv_rtr;",
        "    ld.param.f32 %f_invt, [p_inv_temp];",
        "",
        "    mov.f32 %f_mx, 0fFF7FFFFF;",
        "    mov.u32 %r_k, 0;",
        "LOOP_MAX:",
        "    setp.ge.u32 %p_done, %r_k, %r_R;",
        "    @%p_done bra END_MAX;",
        "    cvt.rn.f32.u32 %f_u, %r_k;",
        "    mul.f32 %f_u, %f_u, %f_inv_rtr;",
        "    sub.f32 %f_diff, %f_u, %f_s;",
        "    mul.f32 %f_logit, %f_diff, %f_diff;",
        "    mul.f32 %f_logit, %f_logit, %f_invt;",
        "    neg.f32 %f_logit, %f_logit;",
        "    setp.gt.f32 %p_gt, %f_logit, %f_mx;",
        "    selp.f32 %f_mx, %f_logit, %f_mx, %p_gt;",
        "    add.u32 %r_k, %r_k, 1;",
        "    bra LOOP_MAX;",
        "END_MAX:",
        "",
        "    mov.f32 %f_sum, 0f00000000;",
        "    mov.u32 %r_k, 0;",
        "LOOP_SUM:",
        "    setp.ge.u32 %p_done, %r_k, %r_R;",
        "    @%p_done bra END_SUM;",
        "    cvt.rn.f32.u32 %f_u, %r_k;",
        "    mul.f32 %f_u, %f_u, %f_inv_rtr;",
        "    sub.f32 %f_diff, %f_u, %f_s;",
        "    mul.f32 %f_logit, %f_diff, %f_diff;",
        "    mul.f32 %f_logit, %f_logit, %f_invt;",
        "    neg.f32 %f_logit, %f_logit;",
        "    sub.f32 %f_logit, %f_logit, %f_mx;",
        f"    mul.f32 %f_logit, %f_logit, {log2e_hex};",
        "    ex2.approx.f32 %f_ex, %f_logit;",
        "    add.f32 %f_sum, %f_sum, %f_ex;",
        "    add.u32 %r_k, %r_k, 1;",
        "    bra LOOP_SUM;",
        "END_SUM:",
        "",
        "    mov.u32 %r_k, 0;",
        "LOOP_WR:",
        "    setp.ge.u32 %p_done, %r_k, %r_R;",
        "    @%p_done bra DONE;",
        "    cvt.rn.f32.u32 %f_u, %r_k;",
        "    mul.f32 %f_u, %f_u, %f_inv_rtr;",
        "    sub.f32 %f_diff, %f_u, %f_s;",
        "    mul.f32 %f_logit, %f_diff, %f_diff;",
        "    mul.f32 %f_logit, %f_logit, %f_invt;",
        "    neg.f32 %f_logit, %f_logit;",
        "    sub.f32 %f_logit, %f_logit, %f_mx;",
        f"    mul.f32 %f_logit, %f_logit, {log2e_hex};",
        "    ex2.approx.f32 %f_ex, %f_logit;",
        "    div.rn.f32 %f_w, %f_ex, %f_sum;",
        "    cvt.u64.u32 %rd_k, %r_k;",
        "    shl.b64 %rd_k, %rd_k, 2;",
        "    add.u64 %rd_ptr, %rd_out, %rd_k;",
        "    st.global.f32 [%rd_ptr], %f_w;",
        "    add.u32 %r_k, %r_k, 1;",
        "    bra LOOP_WR;",
        "",
        "WRITE_R1:",
        "    st.global.f32 [%rd_out], 0f3F800000;",
        "    bra DONE;",
        "",
        "WRITE_UNIF:",
        "    cvt.rn.f32.u32 %f_unif, %r_R;",
        "    rcp.rn.f32 %f_unif, %f_unif;",
        "    mov.u32 %r_k, 0;",
        "LOOP_UNIF:",
        "    setp.ge.u32 %p_done, %r_k, %r_R;",
        "    @%p_done bra DONE;",
        "    cvt.u64.u32 %rd_k, %r_k;",
        "    shl.b64 %rd_k, %rd_k, 2;",
        "    add.u64 %rd_ptr, %rd_out, %rd_k;",
        "    st.global.f32 [%rd_ptr], %f_unif;",
        "    add.u32 %r_k, %r_k, 1;",
        "    bra LOOP_UNIF;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _weighted_nll_1step_fwd_ptx(target: str) -> tuple[str, str]:
    """Deterministic zero-atomic per-step Ouro expected NLL term ``mean_valid(p_byte * (-logp))``."""
    tgt = str(target).strip()
    kname = "r109_wnll_1step_fwd"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_logp,",
        "    .param .u64 p_pb,",
        "    .param .u64 p_tgt,",
        "    .param .u64 p_loss,",
        "    .param .u64 p_nval,",
        "    .param .u32 p_M,",
        "    .param .s32 p_ign",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_num[8];",
        "    .shared .align 4 .f32 sm_nv[8];",
        "    .reg .pred %p_done, %p_ign, %p_l0, %p_t0, %p_vpos;",
        "    .reg .u32 %r_tid, %r_m, %r_M, %lane, %warp;",
        "    .reg .s32 %s_tgt, %s_ign;",
        "    .reg .u64 %rd_lp, %rd_pb, %rd_tg, %rd_off, %rd_ptr, %rd_out, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_lp, %f_pb, %f_num, %f_nv, %f_res, %sh;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.s32 %s_ign, [p_ign];",
        "    ld.param.u64 %rd_lp, [p_logp];",
        "    ld.param.u64 %rd_pb, [p_pb];",
        "    ld.param.u64 %rd_tg, [p_tgt];",
        "",
        "    mov.f32 %f_num, 0f00000000;",
        "    mov.f32 %f_nv, 0f00000000;",
        "    mov.u32 %r_m, %r_tid;",
        "LOOP_M:",
        "    setp.ge.u32 %p_done, %r_m, %r_M;",
        "    @%p_done bra END_M;",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_tg, %rd_off;",
        "    ld.global.s32 %s_tgt, [%rd_ptr];",
        "    setp.eq.s32 %p_ign, %s_tgt, %s_ign;",
        "    @%p_ign bra NEXT_M;",
        "    add.u64 %rd_ptr, %rd_lp, %rd_off;",
        "    ld.global.f32 %f_lp, [%rd_ptr];",
        "    add.u64 %rd_ptr, %rd_pb, %rd_off;",
        "    ld.global.f32 %f_pb, [%rd_ptr];",
        "    neg.f32 %f_lp, %f_lp;",
        "    fma.rn.f32 %f_num, %f_pb, %f_lp, %f_num;",
        "    add.f32 %f_nv, %f_nv, 0f3F800000;",
        "NEXT_M:",
        "    add.u32 %r_m, %r_m, 256;",
        "    bra LOOP_M;",
        "END_M:",
        *emit_cta_reduce_sum_256("%f_num", "sm_num", label="AFTER_WNLL_NUM"),
        *emit_cta_reduce_sum_256("%f_nv", "sm_nv", label="AFTER_WNLL_NV"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    setp.gt.f32 %p_vpos, %f_nv, 0f00000000;",
        "    @!%p_vpos bra ZERO_OUT;",
        "    div.rn.f32 %f_res, %f_num, %f_nv;",
        "    bra STORE_OUT;",
        "ZERO_OUT:",
        "    mov.f32 %f_res, 0f00000000;",
        "STORE_OUT:",
        "    ld.param.u64 %rd_out, [p_loss];",
        "    st.global.f32 [%rd_out], %f_res;",
        "    ld.param.u64 %rd_out, [p_nval];",
        "    st.global.f32 [%rd_out], %f_nv;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _weighted_nll_1step_bwd_ptx(target: str) -> tuple[str, str]:
    """Zero-spill elementwise backward for ``_weighted_nll_1step``."""
    tgt = str(target).strip()
    kname = "r109_wnll_1step_bwd"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_logp,",
        "    .param .u64 p_pb,",
        "    .param .u64 p_tgt,",
        "    .param .u64 p_nval,",
        "    .param .u64 p_dloss,",
        "    .param .u64 p_dlogp,",
        "    .param .u64 p_dpb,",
        "    .param .u32 p_M,",
        "    .param .s32 p_ign",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_vzero, %p_ign, %p_null;",
        "    .reg .u32 %r_bx, %r_tid, %r_m, %r_M;",
        "    .reg .s32 %s_tgt, %s_ign;",
        "    .reg .u64 %rd_base, %rd_off, %rd_ptr;",
        "    .reg .f32 %f_nv, %f_dl, %f_sc, %f_lp, %f_pb, %f_dlp, %f_dpb;",
        "",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_m, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_M, [p_M];",
        "    setp.ge.u32 %p_oob, %r_m, %r_M;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_off, %r_m;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_nval];",
        "    ld.global.f32 %f_nv, [%rd_base];",
        "    setp.le.f32 %p_vzero, %f_nv, 0f00000000;",
        "    @%p_vzero bra WRITE_ZERO;",
        "",
        "    ld.param.s32 %s_ign, [p_ign];",
        "    ld.param.u64 %rd_base, [p_tgt];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.s32 %s_tgt, [%rd_ptr];",
        "    setp.eq.s32 %p_ign, %s_tgt, %s_ign;",
        "    @%p_ign bra WRITE_ZERO;",
        "",
        "    ld.param.u64 %rd_base, [p_dloss];",
        "    ld.global.f32 %f_dl, [%rd_base];",
        "    div.rn.f32 %f_sc, %f_dl, %f_nv;",
        "    ld.param.u64 %rd_base, [p_logp];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_lp, [%rd_ptr];",
        "    ld.param.u64 %rd_base, [p_pb];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_pb, [%rd_ptr];",
        "    neg.f32 %f_dlp, %f_sc;",
        "    mul.f32 %f_dlp, %f_dlp, %f_pb;",
        "    neg.f32 %f_dpb, %f_lp;",
        "    mul.f32 %f_dpb, %f_dpb, %f_sc;",
        "    bra STORE;",
        "",
        "WRITE_ZERO:",
        "    mov.f32 %f_dlp, 0f00000000;",
        "    mov.f32 %f_dpb, 0f00000000;",
        "STORE:",
        "    ld.param.u64 %rd_base, [p_dlogp];",
        "    setp.eq.u64 %p_null, %rd_base, 0;",
        "    @%p_null bra WR_PB;",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_dlp;",
        "WR_PB:",
        "    ld.param.u64 %rd_base, [p_dpb];",
        "    setp.eq.u64 %p_null, %rd_base, 0;",
        "    @%p_null bra DONE;",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_dpb;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _add_step_embed_fwd_ptx(target: str, *, x_dt: str, e_dt: str, out_dt: str) -> tuple[str, str]:
    """Emit PDL zero-spill ``out[m, d] = x[m, d] + step_embed[k_eff, d]`` kernel (8 rows/CTA)."""
    tgt = str(target).strip()
    xsh, esh, osh = _elem_shift(x_dt), _elem_shift(e_dt), _elem_shift(out_dt)
    need_h16 = "bfloat16" in (x_dt, e_dt, out_dt)
    kname = f"r110_add_step_embed_fwd_{x_dt}_{e_dt}_{out_dt}"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_x,",
        "    .param .u64 p_e,",
        "    .param .u64 p_out,",
        "    .param .u32 p_M,",
        "    .param .u32 p_D,",
        "    .param .u32 p_k",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob, %p_lp;",
        "    .reg .u32 %r_bx, %r_tid, %r_warp, %r_lane, %r_row, %r_M, %r_D, %r_k, %r_d;",
        "    .reg .u64 %rd_x, %rd_e, %rd_out, %rd_xrow, %rd_erow, %rd_orow, %rd_d, %rd_off, %rd_ptr;",
        "    .reg .f32 %f_x, %f_e, %f_y;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    ld.param.u64 %rd_x, [p_x];",
        "    ld.param.u64 %rd_e, [p_e];",
        "    ld.param.u64 %rd_out, [p_out];",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u32 %r_D, [p_D];",
        "    ld.param.u32 %r_k, [p_k];",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    mad.lo.u32 %r_row, %r_bx, 8, %r_warp;",
        "    griddepcontrol.wait;",
        "    setp.ge.u32 %p_oob, %r_row, %r_M;",
        "    @%p_oob bra DONE;",
        "",
        "    mul.wide.u32 %rd_off, %r_row, %r_D;",
        f"    shl.b64 %rd_off, %rd_off, {xsh};",
        "    add.u64 %rd_xrow, %rd_x, %rd_off;",
        "    mul.wide.u32 %rd_off, %r_k, %r_D;",
        f"    shl.b64 %rd_off, %rd_off, {esh};",
        "    add.u64 %rd_erow, %rd_e, %rd_off;",
        "    mul.wide.u32 %rd_off, %r_row, %r_D;",
        f"    shl.b64 %rd_off, %rd_off, {osh};",
        "    add.u64 %rd_orow, %rd_out, %rd_off;",
        "",
        "    mov.u32 %r_d, %r_lane;",
        "LOOP_D:",
        "    setp.lt.u32 %p_lp, %r_d, %r_D;",
        "    @!%p_lp bra DONE;",
        "    cvt.u64.u32 %rd_d, %r_d;",
        f"    shl.b64 %rd_off, %rd_d, {xsh};",
        "    add.u64 %rd_ptr, %rd_xrow, %rd_off;",
        *emit_ld_elem(x_dt, "%f_x", "%rd_ptr", "%h0"),
        f"    shl.b64 %rd_off, %rd_d, {esh};",
        "    add.u64 %rd_ptr, %rd_erow, %rd_off;",
        *emit_ld_elem(e_dt, "%f_e", "%rd_ptr", "%h0"),
        "    add.f32 %f_y, %f_x, %f_e;",
        f"    shl.b64 %rd_off, %rd_d, {osh};",
        "    add.u64 %rd_ptr, %rd_orow, %rd_off;",
        *emit_st_elem(out_dt, "%f_y", "%rd_ptr", "%h0"),
        "    add.u32 %r_d, %r_d, 32;",
        "    bra LOOP_D;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _add_step_embed_bwd_dx_ptx(target: str, *, dy_dt: str, dx_dt: str) -> tuple[str, str]:
    """Emit PDL zero-spill copy ``dx = dy`` supporting BF16/FP32 activation grads."""
    tgt = str(target).strip()
    dysh, dxsh = _elem_shift(dy_dt), _elem_shift(dx_dt)
    need_h16 = "bfloat16" in (dy_dt, dx_dt)
    kname = f"r110_add_step_embed_bwd_dx_{dy_dt}_{dx_dt}"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dy,",
        "    .param .u64 p_dx,",
        "    .param .u32 p_N",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_bx, %r_tid, %r_i, %r_N;",
        "    .reg .u64 %rd_dy, %rd_dx, %rd_i, %rd_off, %rd_ptr;",
        "    .reg .f32 %f_v;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "    ld.param.u64 %rd_dx, [p_dx];",
        "    ld.param.u32 %r_N, [p_N];",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_i, %r_bx, 256, %r_tid;",
        "    griddepcontrol.wait;",
        "    setp.ge.u32 %p_oob, %r_i, %r_N;",
        "    @%p_oob bra DONE;",
        "    cvt.u64.u32 %rd_i, %r_i;",
        f"    shl.b64 %rd_off, %rd_i, {dysh};",
        "    add.u64 %rd_ptr, %rd_dy, %rd_off;",
        *emit_ld_elem(dy_dt, "%f_v", "%rd_ptr", "%h0"),
        f"    shl.b64 %rd_off, %rd_i, {dxsh};",
        "    add.u64 %rd_ptr, %rd_dx, %rd_off;",
        *emit_st_elem(dx_dt, "%f_v", "%rd_ptr", "%h0"),
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _add_step_embed_bwd_de_ptx(target: str, *, dy_dt: str, de_dt: str = "float32") -> tuple[str, str]:
    """Emit deterministic coalesced 32-col-tile PDL zero-spill ``de[j, d] = (j == k) ? sum_m dy[m, d] : 0``."""
    tgt = str(target).strip()
    dysh, desh = _elem_shift(dy_dt), _elem_shift(de_dt)
    need_h16 = "bfloat16" in (dy_dt, de_dt)
    kname = f"r110_add_step_embed_bwd_de_{dy_dt}_{de_dt}"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_dy,",
        "    .param .u64 p_de,",
        "    .param .u32 p_M,",
        "    .param .u32 p_D,",
        "    .param .u32 p_R,",
        "    .param .u32 p_k",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_col[256];",
        "    .reg .pred %p_col_ok, %p_lp, %p_w0, %p_match;",
        "    .reg .u32 %r_bx, %r_tid, %r_warp, %r_lane, %r_d, %r_r, %r_M, %r_D, %r_R, %r_k, %r_j;",
        "    .reg .u64 %rd_dy, %rd_de, %rd_d, %rd_off, %rd_ptr, %rd_sm, %rd_sm_base, %rd_stride;",
        "    .reg .f32 %f_acc, %f_v, %f_out;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    ld.param.u64 %rd_dy, [p_dy];",
        "    ld.param.u64 %rd_de, [p_de];",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u32 %r_D, [p_D];",
        "    ld.param.u32 %r_R, [p_R];",
        "    ld.param.u32 %r_k, [p_k];",
        "    mov.u32 %r_bx, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    mad.lo.u32 %r_d, %r_bx, 32, %r_lane;",
        "    setp.lt.u32 %p_col_ok, %r_d, %r_D;",
        "    mov.f32 %f_acc, 0f00000000;",
        "    griddepcontrol.wait;",
        "    @!%p_col_ok bra STORE_SMEM;",
        "",
        "    cvt.u64.u32 %rd_d, %r_d;",
        "    mul.wide.u32 %rd_off, %r_warp, %r_D;",
        "    add.u64 %rd_off, %rd_off, %rd_d;",
        f"    shl.b64 %rd_off, %rd_off, {dysh};",
        "    add.u64 %rd_ptr, %rd_dy, %rd_off;",
        "    mul.wide.u32 %rd_stride, %r_D, 8;",
        f"    shl.b64 %rd_stride, %rd_stride, {dysh};",
        "    mov.u32 %r_r, %r_warp;",
        "LOOP_M:",
        "    setp.lt.u32 %p_lp, %r_r, %r_M;",
        "    @!%p_lp bra STORE_SMEM;",
        *emit_ld_elem(dy_dt, "%f_v", "%rd_ptr", "%h0"),
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_stride;",
        "    add.u32 %r_r, %r_r, 8;",
        "    bra LOOP_M;",
        "",
        "STORE_SMEM:",
        "    mov.u64 %rd_sm_base, sm_col;",
        "    cvt.u64.u32 %rd_off, %r_tid;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_sm, %rd_sm_base, %rd_off;",
        "    st.shared.f32 [%rd_sm], %f_acc;",
        "    bar.sync 0;",
        "",
        "    setp.eq.u32 %p_w0, %r_warp, 0;",
        "    @!%p_w0 bra DONE;",
        "    @!%p_col_ok bra DONE;",
        "    cvt.u64.u32 %rd_off, %r_lane;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_sm, %rd_sm_base, %rd_off;",
        "    ld.shared.f32 %f_acc, [%rd_sm+0];",
        "    ld.shared.f32 %f_v, [%rd_sm+128];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    ld.shared.f32 %f_v, [%rd_sm+256];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    ld.shared.f32 %f_v, [%rd_sm+384];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    ld.shared.f32 %f_v, [%rd_sm+512];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    ld.shared.f32 %f_v, [%rd_sm+640];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    ld.shared.f32 %f_v, [%rd_sm+768];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "    ld.shared.f32 %f_v, [%rd_sm+896];",
        "    add.f32 %f_acc, %f_acc, %f_v;",
        "",
        "    mov.u32 %r_j, 0;",
        "LOOP_R:",
        "    setp.lt.u32 %p_lp, %r_j, %r_R;",
        "    @!%p_lp bra DONE;",
        "    setp.eq.u32 %p_match, %r_j, %r_k;",
        "    selp.f32 %f_out, %f_acc, 0f00000000, %p_match;",
        "    mul.wide.u32 %rd_off, %r_j, %r_D;",
        "    add.u64 %rd_off, %rd_off, %rd_d;",
        f"    shl.b64 %rd_off, %rd_off, {desh};",
        "    add.u64 %rd_ptr, %rd_de, %rd_off;",
        *emit_st_elem(de_dt, "%f_out", "%rd_ptr", "%h0"),
        "    add.u32 %r_j, %r_j, 1;",
        "    bra LOOP_R;",
        "DONE:",
        "    griddepcontrol.launch_dependents;",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def compile_all_model_v3_ptx(
    targets: Sequence[str] = _BLACKWELL_TARGETS,
) -> dict[str, dict[str, dict[str, int]]]:
    """Offline CPU audit compiling every new R109-v3 PTX kernel across Blackwell targets (0 B spills, lint=True)."""
    emitters: list[Callable[[str], tuple[str, str]]] = [
        lambda t: _scale_by_vec_idx_ptx(t, in_dt="bfloat16", out_dt="bfloat16"),
        lambda t: _scale_by_vec_idx_ptx(t, in_dt="float32", out_dt="float32"),
        lambda t: _scale_by_vec_idx_ptx(t, in_dt="float32", out_dt="bfloat16"),
        _bcast_1d_to_3d_f32_ptx,
        _causal_router_feats_f32_ptx,
        _affine_2feats_fwd_ptx,
        _affine_2feats_bwd_ptx,
        _causal_pchunk_weights_ptx,
        _weighted_nll_1step_fwd_ptx,
        _weighted_nll_1step_bwd_ptx,
    ]
    report: dict[str, dict[str, dict[str, int]]] = {}
    for fn in emitters:
        for tgt in targets:
            kname, ptx_src = fn(str(tgt))
            _, stats = compile_ptx_to_cubin(ptx_src, target=str(tgt), allow_spill=False, lint=True)
            report.setdefault(kname, {})[str(tgt)] = {
                "stack_bytes": int(stats.get("stack_bytes", 0)),
                "spill_stores": int(stats.get("spill_stores", 0)),
                "spill_loads": int(stats.get("spill_loads", 0)),
                "registers": int(stats.get("registers", 0)),
            }
    return report


def compile_all_model_r110_ptx(
    targets: Sequence[str] = _BLACKWELL_TARGETS,
) -> dict[str, dict[str, dict[str, int]]]:
    """Offline CPU audit compiling every R110 PTX kernel in ``model.py`` across Blackwell targets (0 B spills, lint=True)."""
    emitters: list[Callable[[str], tuple[str, str]]] = [
        lambda t: _add_step_embed_fwd_ptx(t, x_dt="bfloat16", e_dt="bfloat16", out_dt="bfloat16"),
        lambda t: _add_step_embed_fwd_ptx(t, x_dt="float32", e_dt="float32", out_dt="float32"),
        lambda t: _add_step_embed_bwd_dx_ptx(t, dy_dt="bfloat16", dx_dt="bfloat16"),
        lambda t: _add_step_embed_bwd_dx_ptx(t, dy_dt="float32", dx_dt="float32"),
        lambda t: _add_step_embed_bwd_de_ptx(t, dy_dt="bfloat16", de_dt="float32"),
        lambda t: _add_step_embed_bwd_de_ptx(t, dy_dt="float32", de_dt="float32"),
    ]
    report: dict[str, dict[str, dict[str, int]]] = {}
    for fn in emitters:
        for tgt in targets:
            kname, ptx_src = fn(str(tgt))
            _, stats = compile_ptx_to_cubin(ptx_src, target=str(tgt), allow_spill=False, lint=True)
            report.setdefault(kname, {})[str(tgt)] = {
                "stack_bytes": int(stats.get("stack_bytes", 0)),
                "spill_stores": int(stats.get("spill_stores", 0)),
                "spill_loads": int(stats.get("spill_loads", 0)),
                "regs": int(stats.get("regs", 0)),
            }
    return report


# ---------------------------------------------------------------------------
# Traced sleek.autograd Custom-VJP Operations (Exact CPU f64 + Pure-PTX GPU)
# ---------------------------------------------------------------------------


def gather_rope_by_pos(cos_full: ag.Var, sin_full: ag.Var, pos_ids: ag.Var) -> tuple[ag.Var, ag.Var]:
    """Gather per-chunk physical byte-offset RoPE ``(cos_full[pos], sin_full[pos]) -> [B*S, H]``."""
    if cos_full.ndim != 2 or sin_full.ndim != 2 or cos_full.shape != sin_full.shape:
        raise ValueError(f"gather_rope_by_pos expects 2-D matching cos/sin, got {cos_full.shape}, {sin_full.shape}")
    if pos_ids.ndim != 2:
        raise ValueError(f"gather_rope_by_pos expects 2-D [B, S] pos_ids, got {pos_ids.shape}")
    l_full, h_dim = int(cos_full.shape[0]), int(cos_full.shape[1])
    b_dim, s_dim = int(pos_ids.shape[0]), int(pos_ids.shape[1])
    m_rows = b_dim * s_dim

    c_sg = ag.stop_gradient(cos_full)
    s_sg = ag.stop_gradient(sin_full)
    p_sg = ag.stop_gradient(pos_ids)
    cn, sn, pn = c_sg.name, s_sg.name, p_sg.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        idx = np.clip(ctx[pn].astype(np.int64).reshape(m_rows), 0, l_full - 1)
        ctx[outs[0]][...] = ctx[cn][idx].astype(ctx[outs[0]].dtype, copy=False)
        ctx[outs[1]][...] = ctx[sn][idx].astype(ctx[outs[1]].dtype, copy=False)

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kname, ptx = _gather_rope_by_pos_ptx(tgt)
        nk = _load_r104_kernel(("gather_rope",), kname, ptx, tgt)
        nk.launch(
            grid=(m_rows, (h_dim + 255) // 256, 1),
            block=(256, 1, 1),
            args=[ctx[ins[0]], ctx[ins[1]], ctx[ins[2]], ctx[outs[0]], ctx[outs[1]], ("u32", l_full), ("u32", h_dim)],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    c_out, s_out = ag.custom_vjp(
        "r104_gather_rope_by_pos",
        inputs=(c_sg, s_sg, p_sg),
        out_specs=(("rope_cos_g", (m_rows, h_dim), "float32"), ("rope_sin_g", (m_rows, h_dim), "float32")),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return c_out, s_out


def compose_byte_offsets(s0_starts: ag.Var, s1_starts: ag.Var) -> ag.Var:
    """Map stage-1 chunk starts through stage-0 chunk starts to recover physical byte offsets."""
    if s0_starts.ndim != 2 or s1_starts.ndim != 2 or s0_starts.shape[0] != s1_starts.shape[0]:
        raise ValueError(f"compose_byte_offsets shape mismatch: {s0_starts.shape} vs {s1_starts.shape}")
    b_dim, m0 = int(s0_starts.shape[0]), int(s0_starts.shape[1])
    m1 = int(s1_starts.shape[1])
    a_sg = ag.stop_gradient(s0_starts)
    b_sg = ag.stop_gradient(s1_starts)
    an, bn = a_sg.name, b_sg.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        s0 = ctx[an].astype(np.int32)
        s1 = ctx[bn].astype(np.int32)
        out = np.full((b_dim, m1), -1, dtype=np.int32)
        for bi in range(b_dim):
            valid = s1[bi] >= 0
            if np.any(valid):
                idx = np.clip(s1[bi, valid], 0, m0 - 1)
                out[bi, valid] = s0[bi, idx]
        ctx[outs[0]][...] = out

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kname, ptx = _compose_byte_offsets_ptx(tgt)
        nk = _load_r104_kernel(("compose_off",), kname, ptx, tgt)
        nk.launch(
            grid=(b_dim, (m1 + 255) // 256, 1),
            block=(256, 1, 1),
            args=[ctx[ins[0]], ctx[ins[1]], ctx[outs[0]], ("u32", m0), ("u32", m1)],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    (out,) = ag.custom_vjp(
        "r104_compose_byte_offsets",
        inputs=(a_sg, b_sg),
        out_specs=(("byte_starts", (b_dim, m1), "int32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return out


def _loopformer_mix(
    h_cur: ag.Var,
    h_pre: ag.Var,
    step_alpha: ag.Var,
    step_beta: ag.Var,
    *,
    step_idx: int,
) -> ag.Var:
    """Time-conditioned scalar shortcut mix ``alpha[k] * h_cur + beta[k] * h_pre``."""
    if h_cur.shape != h_pre.shape or h_cur.ndim != 2:
        raise ValueError(f"loopformer_mix expects matching 2-D tensors, got {h_cur.shape}, {h_pre.shape}")
    r_param = int(step_alpha.shape[0])
    k_eff = min(int(step_idx), r_param - 1)
    n_elems = int(h_cur.shape[0]) * int(h_cur.shape[1])
    dt = h_cur.dtype
    hcn, hpn, an, bn = h_cur.name, h_pre.name, step_alpha.name, step_beta.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        a = float(ctx[an].reshape(-1)[k_eff])
        b = float(ctx[bn].reshape(-1)[k_eff])
        y = a * ctx[hcn].astype(np.float64) + b * ctx[hpn].astype(np.float64)
        ctx[outs[0]][...] = y.astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        dy = ctx[douts[0]].astype(np.float64)
        a = float(ctx[an].reshape(-1)[k_eff])
        b = float(ctx[bn].reshape(-1)[k_eff])
        if dins[0] is not None:
            ctx[dins[0]][...] = (dy * a).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = (dy * b).astype(ctx[dins[1]].dtype)
        if dins[2] is not None:
            ctx[dins[2]].fill(0.0)
            ctx[dins[2]][k_eff] = float(np.sum(dy * ctx[hcn].astype(np.float64)))
        if dins[3] is not None:
            ctx[dins[3]].fill(0.0)
            ctx[dins[3]][k_eff] = float(np.sum(dy * ctx[hpn].astype(np.float64)))

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        hdt = _check_dt(ctx[ins[0]], "h_cur")
        kname, ptx = _loopformer_mix_fwd_ptx(tgt, dt=hdt)
        nk = _load_r104_kernel(("lf_fwd", hdt), kname, ptx, tgt)
        nk.launch(
            grid=((n_elems + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[ctx[ins[0]], ctx[ins[1]], ctx[ins[2]], ctx[ins[3]], ctx[outs[0]], ("u32", n_elems), ("u32", k_eff)],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        tgt = str(resolve_target(None))
        st = resolve_stream(ref=ctx[douts[0]])
        null = ("u64", 0)
        dy_t = ctx[douts[0]]
        dy_dt = _check_dt(dy_t, "dy")
        if dins[0] is not None or dins[1] is not None:
            dh_ref = ctx[dins[0]] if dins[0] is not None else ctx[dins[1]]  # type: ignore[index]
            dh_dt = _check_dt(dh_ref, "dh")
            kn, ptx = _loopformer_mix_bwd_h_ptx(tgt, dy_dt=dy_dt, dh_dt=dh_dt)
            nk = _load_r104_kernel(("lf_bwdh", dy_dt, dh_dt), kn, ptx, tgt)
            nk.launch(
                grid=((n_elems + 255) // 256, 1, 1),
                block=(256, 1, 1),
                args=[
                    dy_t,
                    ctx[ins[2]],
                    ctx[ins[3]],
                    ctx[dins[0]] if dins[0] is not None else null,
                    ctx[dins[1]] if dins[1] is not None else null,
                    ("u32", n_elems),
                    ("u32", k_eff),
                ],
                stream=st,
            )
        if dins[2] is not None or dins[3] is not None:
            h_dt = _check_dt(ctx[ins[0]], "h_cur")
            kn, ptx = _loopformer_mix_bwd_s_ptx(tgt, h_dt=h_dt, dy_dt=dy_dt)
            nk = _load_r104_kernel(("lf_bwds", h_dt, dy_dt), kn, ptx, tgt)
            nk.launch(
                grid=(1, 1, 1),
                block=(256, 1, 1),
                args=[
                    ctx[ins[0]],
                    ctx[ins[1]],
                    dy_t,
                    ctx[dins[2]] if dins[2] is not None else null,
                    ctx[dins[3]] if dins[3] is not None else null,
                    ("u32", n_elems),
                    ("u32", r_param),
                    ("u32", k_eff),
                ],
                stream=st,
            )

    (out,) = ag.custom_vjp(
        f"r104_lf_mix_k{k_eff}",
        inputs=(h_cur, h_pre, step_alpha, step_beta),
        out_specs=(("lf_mix", h_cur.shape, dt),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(0, 1, 2, 3),
        deterministic=True,
    )
    return out


def _row_dot_bias(x: ag.Var, w: ag.Var, b: ag.Var) -> ag.Var:
    """Compute ``z[m, 0] = sum_d(x[m, d] * w[d]) + b[0]`` in FP32 (TMA-safe Ouro exit gate)."""
    if x.ndim != 2 or w.ndim != 1 or b.ndim != 1 or int(x.shape[1]) != int(w.shape[0]):
        raise ValueError(f"row_dot_bias shape mismatch: x={x.shape}, w={w.shape}, b={b.shape}")
    m_rows, d_dim = int(x.shape[0]), int(x.shape[1])
    xn, wn, bn = x.name, w.name, b.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        xv = ctx[xn].astype(np.float64)
        wv = ctx[wn].astype(np.float64)
        bv = float(ctx[bn].reshape(-1)[0])
        z = (xv @ wv + bv).reshape(m_rows, 1)
        ctx[outs[0]][...] = z.astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        dz = ctx[douts[0]].astype(np.float64).reshape(m_rows)
        if dins[0] is not None:
            wv = ctx[wn].astype(np.float64)
            ctx[dins[0]][...] = (dz[:, None] * wv[None, :]).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            xv = ctx[xn].astype(np.float64)
            ctx[dins[1]][...] = (dz @ xv).astype(ctx[dins[1]].dtype)
        if dins[2] is not None:
            ctx[dins[2]][0] = float(np.sum(dz))

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        xdt = _check_dt(ctx[ins[0]], "x")
        kn, ptx = _row_dot_bias_fwd_ptx(tgt, x_dt=xdt)
        nk = _load_r104_kernel(("rdb_fwd", xdt), kn, ptx, tgt)
        nk.launch(
            grid=(m_rows, 1, 1),
            block=(256, 1, 1),
            args=[ctx[ins[0]], ctx[ins[1]], ctx[ins[2]], ctx[outs[0]], ("u32", d_dim)],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        tgt = str(resolve_target(None))
        st = resolve_stream(ref=ctx[douts[0]])
        dz_t = ctx[douts[0]]
        if dins[0] is not None:
            dxdt = _check_dt(ctx[dins[0]], "dx")
            kn, ptx = _row_dot_bias_bwd_x_ptx(tgt, dx_dt=dxdt)
            nk = _load_r104_kernel(("rdb_bwdx", dxdt), kn, ptx, tgt)
            nk.launch(
                grid=(m_rows, (d_dim + 255) // 256, 1),
                block=(256, 1, 1),
                args=[dz_t, ctx[ins[1]], ctx[dins[0]], ("u32", d_dim)],
                stream=st,
            )
        if dins[1] is not None:
            xdt = _check_dt(ctx[ins[0]], "x")
            kn, ptx = _row_dot_bias_bwd_w_ptx(tgt, x_dt=xdt)
            nk = _load_r104_kernel(("rdb_bwdw", xdt), kn, ptx, tgt)
            nk.launch(
                grid=(d_dim, 1, 1),
                block=(256, 1, 1),
                args=[ctx[ins[0]], dz_t, ctx[dins[1]], ("u32", m_rows), ("u32", d_dim)],
                stream=st,
            )
        if dins[2] is not None:
            kn, ptx = _row_dot_bias_bwd_b_ptx(tgt)
            nk = _load_r104_kernel(("rdb_bwdb",), kn, ptx, tgt)
            nk.launch(
                grid=(1, 1, 1),
                block=(256, 1, 1),
                args=[dz_t, ctx[dins[2]], ("u32", m_rows)],
                stream=st,
            )

    (z,) = ag.custom_vjp(
        "r104_row_dot_bias",
        inputs=(x, w, b),
        out_specs=(("gate_z", (m_rows, 1), "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(0, 1),
        deterministic=True,
    )
    return z


def _row_scale_fwd_ptx(target: str, *, dt: str) -> tuple[str, str]:
    tgt = str(target).strip()
    sh = _elem_shift(dt)
    kname = f"r104_row_scale_fwd_{dt}"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_h,",
        "    .param .u64 p_p,",
        "    .param .u64 p_y,",
        "    .param .u32 p_D",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .reg .pred %p_oob;",
        "    .reg .u32 %r_row, %r_bx, %r_tid, %r_d, %r_D;",
        "    .reg .u64 %rd_d, %rd_off, %rd_poff, %rd_base, %rd_ptr;",
        "    .reg .f32 %f_h, %f_p, %f_y;",
        *(["    .reg .b16 %h0;"] if dt == "bfloat16" else []),
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_bx, %ctaid.y;",
        "    mov.u32 %r_tid, %tid.x;",
        "    mad.lo.u32 %r_d, %r_bx, 256, %r_tid;",
        "    ld.param.u32 %r_D, [p_D];",
        "    setp.ge.u32 %p_oob, %r_d, %r_D;",
        "    @%p_oob bra DONE;",
        "",
        "    cvt.u64.u32 %rd_poff, %r_row;",
        "    shl.b64 %rd_poff, %rd_poff, 2;",
        "    ld.param.u64 %rd_base, [p_p];",
        "    add.u64 %rd_ptr, %rd_base, %rd_poff;",
        "    ld.global.f32 %f_p, [%rd_ptr];",
        "",
        "    cvt.u64.u32 %rd_d, %r_d;",
        "    mul.wide.u32 %rd_off, %r_row, %r_D;",
        "    add.u64 %rd_off, %rd_off, %rd_d;",
        f"    shl.b64 %rd_off, %rd_off, {sh};",
        "    ld.param.u64 %rd_base, [p_h];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_ld_elem(dt, "%f_h", "%rd_ptr", "%h0"),
        "    mul.f32 %f_y, %f_h, %f_p;",
        "    ld.param.u64 %rd_base, [p_y];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        *emit_st_elem(dt, "%f_y", "%rd_ptr", "%h0"),
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _row_scale_bwd_ptx(target: str, *, h_dt: str, dy_dt: str, dh_dt: str) -> tuple[str, str]:
    tgt = str(target).strip()
    hsh, dysh, dhsh = _elem_shift(h_dt), _elem_shift(dy_dt), _elem_shift(dh_dt)
    need_h16 = "bfloat16" in (h_dt, dy_dt, dh_dt)
    kname = f"r104_row_scale_bwd_{h_dt}_{dy_dt}_{dh_dt}"
    lines = [
        f".version {_ptx_ver(tgt)}",
        f".target {tgt}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        "    .param .u64 p_h,",
        "    .param .u64 p_p,",
        "    .param .u64 p_dy,",
        "    .param .u64 p_dh,",
        "    .param .u64 p_dp,",
        "    .param .u32 p_D",
        ")",
        ".maxntid 256, 1, 1",
        "{",
        "    .shared .align 4 .f32 sm_rs[8];",
        "    .reg .pred %p_done, %p_l0, %p_t0, %p_dh_ok, %p_dp_null;",
        "    .reg .u32 %r_row, %r_tid, %r_D, %r_d, %lane, %warp;",
        "    .reg .u64 %rd_base, %rd_h_row, %rd_dy_row, %rd_dh_row, %rd_d, %rd_off, %rd_ptr, %tmp_rd0, %p_off;",
        "    .reg .f32 %f_p, %f_h, %f_dy, %f_dh, %f_acc, %sh;",
        *(["    .reg .b16 %h0;"] if need_h16 else []),
        "",
        "    mov.u32 %r_row, %ctaid.x;",
        "    mov.u32 %r_tid, %tid.x;",
        "    and.b32 %lane, %r_tid, 31;",
        "    shr.u32 %warp, %r_tid, 5;",
        "    ld.param.u32 %r_D, [p_D];",
        "",
        "    cvt.u64.u32 %rd_off, %r_row;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    ld.param.u64 %rd_base, [p_p];",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    ld.global.f32 %f_p, [%rd_ptr];",
        "",
        "    mul.wide.u32 %rd_base, %r_row, %r_D;",
        "    ld.param.u64 %rd_h_row, [p_h];",
        f"    shl.b64 %rd_off, %rd_base, {hsh};",
        "    add.u64 %rd_h_row, %rd_h_row, %rd_off;",
        "    ld.param.u64 %rd_dy_row, [p_dy];",
        f"    shl.b64 %rd_off, %rd_base, {dysh};",
        "    add.u64 %rd_dy_row, %rd_dy_row, %rd_off;",
        "    ld.param.u64 %rd_dh_row, [p_dh];",
        "    setp.ne.u64 %p_dh_ok, %rd_dh_row, 0;",
        f"    shl.b64 %rd_off, %rd_base, {dhsh};",
        "    add.u64 %rd_dh_row, %rd_dh_row, %rd_off;",
        "",
        "    mov.f32 %f_acc, 0f00000000;",
        "    mov.u32 %r_d, %r_tid;",
        "LOOP_D:",
        "    setp.ge.u32 %p_done, %r_d, %r_D;",
        "    @%p_done bra END_D;",
        "    cvt.u64.u32 %rd_d, %r_d;",
        f"    shl.b64 %rd_off, %rd_d, {dysh};",
        "    add.u64 %rd_ptr, %rd_dy_row, %rd_off;",
        *emit_ld_elem(dy_dt, "%f_dy", "%rd_ptr", "%h0"),
        f"    shl.b64 %rd_off, %rd_d, {hsh};",
        "    add.u64 %rd_ptr, %rd_h_row, %rd_off;",
        *emit_ld_elem(h_dt, "%f_h", "%rd_ptr", "%h0"),
        "    fma.rn.f32 %f_acc, %f_dy, %f_h, %f_acc;",
        "    @!%p_dh_ok bra NEXT_D;",
        "    mul.f32 %f_dh, %f_dy, %f_p;",
        f"    shl.b64 %rd_off, %rd_d, {dhsh};",
        "    add.u64 %rd_ptr, %rd_dh_row, %rd_off;",
        *emit_st_elem(dh_dt, "%f_dh", "%rd_ptr", "%h0"),
        "NEXT_D:",
        "    add.u32 %r_d, %r_d, 256;",
        "    bra LOOP_D;",
        "END_D:",
        *emit_cta_reduce_sum_256("%f_acc", "sm_rs", label="AFTER_RS_BWD"),
        "    setp.eq.u32 %p_t0, %r_tid, 0;",
        "    @!%p_t0 bra DONE;",
        "    ld.param.u64 %rd_base, [p_dp];",
        "    setp.eq.u64 %p_dp_null, %rd_base, 0;",
        "    @%p_dp_null bra DONE;",
        "    cvt.u64.u32 %rd_off, %r_row;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_ptr, %rd_base, %rd_off;",
        "    st.global.f32 [%rd_ptr], %f_acc;",
        "DONE:",
        "    ret;",
        "}",
        "",
    ]
    return kname, "\n".join(lines)


def _row_scale_2d(h: ag.Var, p: ag.Var, *, b_dim: int, s_dim: int) -> ag.Var:
    """Scale each row ``y[m, d] = h[m, d] * p[m, 0]`` with deterministic zero-atomic GPU PTX."""
    _ = (b_dim, s_dim)
    m_rows, d_dim = int(h.shape[0]), int(h.shape[1])
    hn, pn = h.name, p.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        hv = ctx[hn].astype(np.float64)
        pv = ctx[pn].astype(np.float64).reshape(m_rows, 1)
        ctx[outs[0]][...] = (hv * pv).astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        dy = ctx[douts[0]].astype(np.float64)
        if dins[0] is not None:
            pv = ctx[pn].astype(np.float64).reshape(m_rows, 1)
            ctx[dins[0]][...] = (dy * pv).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            hv = ctx[hn].astype(np.float64)
            ctx[dins[1]][...] = np.sum(dy * hv, axis=-1, keepdims=True).astype(ctx[dins[1]].dtype)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        hdt = _check_dt(ctx[ins[0]], "h")
        kn, ptx = _row_scale_fwd_ptx(tgt, dt=hdt)
        nk = _load_r104_kernel(("rscale_fwd", hdt), kn, ptx, tgt)
        nk.launch(
            grid=(m_rows, (d_dim + 255) // 256, 1),
            block=(256, 1, 1),
            args=[ctx[ins[0]], ctx[ins[1]], ctx[outs[0]], ("u32", d_dim)],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None and dins[1] is None:
            return
        tgt = str(resolve_target(None))
        hdt = _check_dt(ctx[ins[0]], "h")
        dydt = _check_dt(ctx[douts[0]], "dy")
        dhdt = _check_dt(ctx[dins[0]], "dh") if dins[0] is not None else dydt
        kn, ptx = _row_scale_bwd_ptx(tgt, h_dt=hdt, dy_dt=dydt, dh_dt=dhdt)
        nk = _load_r104_kernel(("rscale_bwd", hdt, dydt, dhdt), kn, ptx, tgt)
        null = ("u64", 0)
        nk.launch(
            grid=(m_rows, 1, 1),
            block=(256, 1, 1),
            args=[
                ctx[ins[0]],
                ctx[ins[1]],
                ctx[douts[0]],
                ctx[dins[0]] if dins[0] is not None else null,
                ctx[dins[1]] if dins[1] is not None else null,
                ("u32", d_dim),
            ],
            stream=resolve_stream(ref=ctx[douts[0]]),
        )

    (y,) = ag.custom_vjp(
        "r104_row_scale",
        inputs=(h, p),
        out_specs=(("row_scaled", h.shape, h.dtype),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(0, 1),
        deterministic=True,
    )
    return y


def _kl_term_1step(
    p_k: ag.Var,
    doc_id: ag.Var | None,
    *,
    prior_prob: float,
    weight: float,
) -> ag.Var:
    """Smooth valid-masked KL contribution ``weight * mean_valid(p_k * (log(p_k + 1e-6) - log(pi_k)))``."""
    m_rows = int(math.prod(p_k.shape))
    log_pi = math.log(max(float(prior_prob), 1e-12))
    w_val = float(weight)
    eps = 1e-6

    inputs: tuple[ag.Var, ...]
    if doc_id is not None:
        doc_sg = ag.stop_gradient(doc_id)
        inputs = (p_k, doc_sg)
        dn: str | None = doc_sg.name
        saved_in: tuple[int, ...] = (0, 1)
    else:
        inputs = (p_k,)
        dn = None
        saved_in = (0,)
    pn = p_k.name
    nval_box: list[str] = []

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        pv = ctx[pn].astype(np.float64).reshape(m_rows)
        if dn is not None:
            valid = (ctx[dn].reshape(m_rows) >= 0).astype(np.float64)
        else:
            valid = np.ones((m_rows,), dtype=np.float64)
        nv = float(np.sum(valid))
        ctx[outs[1]][0] = nv
        if nv <= 0.0:
            ctx[outs[0]][0] = 0.0
            return
        term = valid * pv * (np.log(pv + eps) - log_pi)
        ctx[outs[0]][0] = w_val * float(np.sum(term)) / nv

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None:
            return
        nv = float(ctx[nval_box[0]].reshape(-1)[0])
        if nv <= 0.0:
            ctx[dins[0]].fill(0.0)
            return
        dl = float(ctx[douts[0]].reshape(-1)[0])
        pv = ctx[pn].astype(np.float64).reshape(m_rows)
        if dn is not None:
            valid = (ctx[dn].reshape(m_rows) >= 0).astype(np.float64)
        else:
            valid = np.ones((m_rows,), dtype=np.float64)
        ps = pv + eps
        dp = (dl * w_val / nv) * valid * (np.log(ps) - log_pi + pv / ps)
        ctx[dins[0]][...] = dp.reshape(ctx[dins[0]].shape).astype(ctx[dins[0]].dtype)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _kl_term_fwd_ptx(tgt)
        nk = _load_r104_kernel(("kl_fwd",), kn, ptx, tgt)
        doc_arg = ctx[ins[1]] if len(ins) > 1 else ("u64", 0)
        nk.launch(
            grid=(1, 1, 1),
            block=(256, 1, 1),
            args=[
                ctx[ins[0]],
                doc_arg,
                ctx[outs[0]],
                ctx[outs[1]],
                ("u32", m_rows),
                ("f32", log_pi),
                ("f32", w_val),
            ],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None:
            return
        tgt = str(resolve_target(None))
        kn, ptx = _kl_term_bwd_ptx(tgt)
        nk = _load_r104_kernel(("kl_bwd",), kn, ptx, tgt)
        doc_arg = ctx[ins[1]] if len(ins) > 1 else ("u64", 0)
        nk.launch(
            grid=((m_rows + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[
                ctx[ins[0]],
                doc_arg,
                ctx[outs[1]],
                ctx[douts[0]],
                ctx[dins[0]],
                ("u32", m_rows),
                ("f32", log_pi),
                ("f32", w_val),
            ],
            stream=resolve_stream(ref=ctx[douts[0]]),
        )

    loss_v, nval_v = ag.custom_vjp(
        "r104_kl_term_1step",
        inputs=inputs,
        out_specs=(("kl_loss", (1,), "float32"), ("kl_nval", (1,), "float32")),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=saved_in,
        saved_output_indices=(1,),
        deterministic=True,
    )
    nval_box.append(nval_v.name)
    return loss_v


def entropy_coupled_depth_weights_numpy(
    chunk_starts: np.ndarray,
    chunk_ends: np.ndarray,
    chunk_doc_id: np.ndarray,
    p_chunk: np.ndarray,
    *,
    target_ratio: float,
    loop_depth: int,
    temp: float = 0.15,
) -> np.ndarray:
    """Exact ``float64`` oracle for zero-param Axis-1 -> Axis-2 spatial-surprise depth weights."""
    st = np.asarray(chunk_starts, dtype=np.int64)
    en = np.asarray(chunk_ends, dtype=np.int64)
    doc = np.asarray(chunk_doc_id, dtype=np.int64)
    pc = np.asarray(p_chunk, dtype=np.float64).reshape(st.shape)
    b_dim, s_dim = st.shape
    r = int(loop_depth)
    if r <= 1:
        return np.ones((b_dim, s_dim, 1), dtype=np.float64)

    lens = np.maximum(en - st, 1).astype(np.float64)
    s_len = np.clip(1.0 - (lens - 1.0) / max(1.0, float(target_ratio)), 0.0, 1.0)
    s_prob = np.clip(2.0 * (pc - 0.5), 0.0, 1.0)
    surprise = np.clip(0.75 * s_len + 0.25 * s_prob, 0.0, 1.0)

    u = np.linspace(0.0, 1.0, r, dtype=np.float64)[None, None, :]  # [1, 1, r]
    logits = -((u - surprise[:, :, None]) ** 2) / float(temp)
    logits -= np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(logits)
    w = ex / np.sum(ex, axis=-1, keepdims=True)
    unif = np.full((1, 1, r), 1.0 / float(r), dtype=np.float64)
    return np.where((doc >= 0)[:, :, None], w, unif)


def entropy_coupled_depth_weights(
    chunk_starts: ag.Var,
    chunk_ends: ag.Var,
    chunk_doc_id: ag.Var,
    p_chunk: ag.Var,
    *,
    target_ratio: float,
    loop_depth: int,
    temp: float = 0.15,
) -> ag.Var:
    """Zero-parameter Axis-1 -> Axis-2 Boltzmann depth weights ``f32[B, S, r]`` (detached inputs)."""
    b_dim, s_dim = int(chunk_starts.shape[0]), int(chunk_starts.shape[1])
    m_rows = b_dim * s_dim
    r = int(loop_depth)
    inv_ntgt = 1.0 / max(1.0, float(target_ratio))
    inv_temp = 1.0 / float(temp)

    st_sg = ag.stop_gradient(chunk_starts)
    en_sg = ag.stop_gradient(chunk_ends)
    doc_sg = ag.stop_gradient(chunk_doc_id)
    pc_sg = ag.stop_gradient(p_chunk)
    stn, enn, docn, pcn = st_sg.name, en_sg.name, doc_sg.name, pc_sg.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        w = entropy_coupled_depth_weights_numpy(
            ctx[stn], ctx[enn], ctx[docn], ctx[pcn], target_ratio=target_ratio, loop_depth=r, temp=temp
        )
        ctx[outs[0]][...] = w.astype(ctx[outs[0]].dtype)

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _entropy_coupled_weights_ptx(tgt)
        nk = _load_r104_kernel(("ent_coup",), kn, ptx, tgt)
        nk.launch(
            grid=((m_rows + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[
                ctx[ins[0]],
                ctx[ins[1]],
                ctx[ins[2]],
                ctx[ins[3]],
                ctx[outs[0]],
                ("u32", m_rows),
                ("u32", r),
                ("f32", inv_ntgt),
                ("f32", inv_temp),
            ],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    (weights,) = ag.custom_vjp(
        "r104_entropy_coupled_weights",
        inputs=(st_sg, en_sg, doc_sg, pc_sg),
        out_specs=(("ent_weights", (b_dim, s_dim, r), "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return weights


def entropy_coupled_v2_depth_weights_numpy(
    chunk_starts: np.ndarray,
    chunk_ends: np.ndarray,
    chunk_doc_id: np.ndarray,
    p_chunk: np.ndarray,
    *,
    target_ratio: float,
    loop_depth: int,
    train_loop_depth: int | None = None,
    temp: float = 0.15,
    z_scale: float = 1.0,
) -> np.ndarray:
    """Exact ``float64`` oracle for unconfounded zero-mean + absolute-k ``entropy_coupled_v2``."""
    st = np.asarray(chunk_starts, dtype=np.int64)
    en = np.asarray(chunk_ends, dtype=np.int64)
    doc = np.asarray(chunk_doc_id, dtype=np.int64)
    pc = np.asarray(p_chunk, dtype=np.float64).reshape(st.shape)
    b_dim, s_dim = st.shape
    r = int(loop_depth)
    if r <= 1:
        return np.ones((b_dim, s_dim, 1), dtype=np.float64)

    r_tr = int(r if train_loop_depth is None else train_loop_depth)
    lens = np.maximum(en - st, 1).astype(np.float64)
    s_len = np.clip(1.0 - (lens - 1.0) / max(1.0, float(target_ratio)), 0.0, 1.0)
    s_prob = np.clip(2.0 * (pc - 0.5), 0.0, 1.0)
    s_raw = np.clip(0.75 * s_len + 0.25 * s_prob, 0.0, 1.0)

    valid = doc >= 0
    cnt = np.sum(valid, axis=1, keepdims=True).astype(np.float64)
    safe_cnt = np.maximum(cnt, 1.0)
    mu = np.sum(np.where(valid, s_raw, 0.0), axis=1, keepdims=True) / safe_cnt
    sq = np.sum(np.where(valid, s_raw * s_raw, 0.0), axis=1, keepdims=True) / safe_cnt
    var = np.maximum(sq - mu * mu, 0.0)
    inv_std = np.where(cnt > 0.0, 1.0 / np.sqrt(var + 1e-4), 0.0)

    z = (s_raw - mu) * inv_std
    arg = np.clip(-float(z_scale) * z, -40.0, 40.0)
    u_target = 1.0 / (1.0 + np.exp(arg))

    r_tr_denom = float(max(1, r_tr - 1))
    u_k = (np.arange(r, dtype=np.float64) / r_tr_denom)[None, None, :]
    logits = -((u_k - u_target[:, :, None]) ** 2) / float(temp)
    logits -= np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(logits)
    w = ex / np.sum(ex, axis=-1, keepdims=True)
    unif = np.full((1, 1, r), 1.0 / float(r), dtype=np.float64)
    return np.where(valid[:, :, None], w, unif)


def entropy_coupled_v2_depth_weights(
    chunk_starts: ag.Var,
    chunk_ends: ag.Var,
    chunk_doc_id: ag.Var,
    p_chunk: ag.Var,
    *,
    target_ratio: float,
    loop_depth: int,
    train_loop_depth: int | None = None,
    temp: float = 0.15,
    z_scale: float = 1.0,
) -> ag.Var:
    """Unconfounded zero-mean standardized surprise + absolute-k depth weights ``f32[B, S, r]``."""
    b_dim, s_dim = int(chunk_starts.shape[0]), int(chunk_starts.shape[1])
    r = int(loop_depth)
    r_tr = int(r if train_loop_depth is None else train_loop_depth)
    inv_ntgt = 1.0 / max(1.0, float(target_ratio))
    inv_temp = 1.0 / float(temp)
    z_sc = float(z_scale)

    st_sg = ag.stop_gradient(chunk_starts)
    en_sg = ag.stop_gradient(chunk_ends)
    doc_sg = ag.stop_gradient(chunk_doc_id)
    pc_sg = ag.stop_gradient(p_chunk)
    stn, enn, docn, pcn = st_sg.name, en_sg.name, doc_sg.name, pc_sg.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        w = entropy_coupled_v2_depth_weights_numpy(
            ctx[stn],
            ctx[enn],
            ctx[docn],
            ctx[pcn],
            target_ratio=target_ratio,
            loop_depth=r,
            train_loop_depth=r_tr,
            temp=temp,
            z_scale=z_sc,
        )
        ctx[outs[0]][...] = w.astype(ctx[outs[0]].dtype)

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _entropy_coupled_v2_weights_ptx(tgt)
        nk = _load_r104_kernel(("ent_coup_v2",), kn, ptx, tgt)
        nk.launch(
            grid=(b_dim, 1, 1),
            block=(256, 1, 1),
            args=[
                ctx[ins[0]],
                ctx[ins[1]],
                ctx[ins[2]],
                ctx[ins[3]],
                ctx[outs[0]],
                ("u32", s_dim),
                ("u32", r),
                ("u32", r_tr),
                ("f32", inv_ntgt),
                ("f32", inv_temp),
                ("f32", z_sc),
            ],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    (weights,) = ag.custom_vjp(
        "r107_entropy_coupled_v2_weights",
        inputs=(st_sg, en_sg, doc_sg, pc_sg),
        out_specs=(("ent_weights_v2", (b_dim, s_dim, r), "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return weights


def _extract_col_f32(mat_3d: ag.Var, col_idx: int) -> ag.Var:
    b_dim, s_dim, r_dim = (int(v) for v in mat_3d.shape)
    m_rows = b_dim * s_dim
    k = int(col_idx)
    m_sg = ag.stop_gradient(mat_3d)
    mn = m_sg.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        ctx[outs[0]][...] = ctx[mn][:, :, k].reshape(m_rows, 1).astype(ctx[outs[0]].dtype, copy=False)

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _extract_col_f32_ptx(tgt)
        nk = _load_r104_kernel(("extract_col",), kn, ptx, tgt)
        nk.launch(
            grid=((m_rows + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[ctx[ins[0]], ctx[outs[0]], ("u32", m_rows), ("u32", r_dim), ("u32", k)],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    (col,) = ag.custom_vjp(
        f"r104_extract_col_{k}",
        inputs=(m_sg,),
        out_specs=((f"col_{k}", (m_rows, 1), "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return col


def _pack_cols_to_3d(cols: Sequence[ag.Var], *, b_dim: int, s_dim: int) -> ag.Var:
    """Pack ``r`` detached ``f32[B*S, 1]`` vectors into ``f32[B, S, r]`` aux tensor."""
    r_dim = len(cols)
    m_rows = b_dim * s_dim
    sg_cols = tuple(ag.stop_gradient(c) for c in cols)
    cnames = tuple(c.name for c in sg_cols)

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        arr = np.empty((m_rows, r_dim), dtype=np.float32)
        for k, nm in enumerate(cnames):
            arr[:, k] = ctx[nm].reshape(m_rows)
        ctx[outs[0]][...] = arr.reshape(b_dim, s_dim, r_dim)

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _write_col_k_f32_ptx(tgt)
        nk = _load_r104_kernel(("write_col_k",), kn, ptx, tgt)
        st = resolve_stream(ref=ctx[ins[0]])
        for k in range(r_dim):
            nk.launch(
                grid=((m_rows + 255) // 256, 1, 1),
                block=(256, 1, 1),
                args=[ctx[ins[k]], ctx[outs[0]], ("u32", m_rows), ("u32", r_dim), ("u32", k)],
                stream=st,
            )

    (packed,) = ag.custom_vjp(
        "r104_pack_exit_probs",
        inputs=sg_cols,
        out_specs=(("exit_probs", (b_dim, s_dim, r_dim), "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return packed


def _pack_scalars_to_1d(scalars: Sequence[ag.Var]) -> ag.Var:
    """Pack ``r`` detached ``f32[1]`` scalars into ``f32[r]`` aux vector."""
    r_dim = len(scalars)
    sg_s = tuple(ag.stop_gradient(v) for v in scalars)
    snames = tuple(v.name for v in sg_s)

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        for k, nm in enumerate(snames):
            ctx[outs[0]][k] = float(ctx[nm].reshape(-1)[0])

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _write_col_k_f32_ptx(tgt)
        nk = _load_r104_kernel(("write_col_k",), kn, ptx, tgt)
        st = resolve_stream(ref=ctx[ins[0]])
        for k in range(r_dim):
            nk.launch(
                grid=(1, 1, 1),
                block=(256, 1, 1),
                args=[ctx[ins[k]], ctx[outs[0]], ("u32", 1), ("u32", r_dim), ("u32", k)],
                stream=st,
            )

    (out,) = ag.custom_vjp(
        "r104_pack_step_deltas",
        inputs=sg_s,
        out_specs=(("step_deltas", (r_dim,), "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return out


def _const_exit_probs(ref: ag.Var, weights: Sequence[float], *, b_dim: int, s_dim: int) -> ag.Var:
    """Emit constant ``f32[B, S, r]`` exit probability distribution for ``fixed`` / ``fixed_prior``."""
    w_tuple = tuple(float(v) for v in weights)
    r_dim = len(w_tuple)
    m_rows = b_dim * s_dim
    ref_sg = ag.stop_gradient(ref)

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        arr = np.broadcast_to(np.asarray(w_tuple, dtype=np.float32)[None, None, :], (b_dim, s_dim, r_dim))
        ctx[outs[0]][...] = arr

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _fill_col_const_f32_ptx(tgt)
        nk = _load_r104_kernel(("fill_col_const",), kn, ptx, tgt)
        st = resolve_stream(ref=ctx[ins[0]])
        for k, wv in enumerate(w_tuple):
            nk.launch(
                grid=((m_rows + 255) // 256, 1, 1),
                block=(256, 1, 1),
                args=[ctx[outs[0]], ("u32", m_rows), ("u32", r_dim), ("u32", k), ("f32", wv)],
                stream=st,
            )

    (out,) = ag.custom_vjp(
        "r104_const_exit_probs",
        inputs=(ref_sg,),
        out_specs=(("exit_probs", (b_dim, s_dim, r_dim), "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return out


def _zero_scalar(ref: ag.Var, *, name: str = "zero_scalar") -> ag.Var:
    """Emit a detached ``f32[1]`` zero scalar aux tensor (zero host sync, static-slab safe)."""
    ref_sg = ag.stop_gradient(ref)

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        ctx[outs[0]][0] = 0.0

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _fill_col_const_f32_ptx(tgt)
        nk = _load_r104_kernel(("fill_col_const",), kn, ptx, tgt)
        nk.launch(
            grid=(1, 1, 1),
            block=(256, 1, 1),
            args=[ctx[outs[0]], ("u32", 1), ("u32", 1), ("u32", 0), ("f32", 0.0)],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    (out,) = ag.custom_vjp(
        f"r104_{name}",
        inputs=(ref_sg,),
        out_specs=((name, (1,), "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return out


def _raw_boundary_sum(b_mask_i32: ag.Var) -> ag.Var:
    """Per-batch raw pre-cap boundary count ``f32[B]`` for exact ``M_cap`` overflow monitoring."""
    b_dim, l_dim = int(b_mask_i32.shape[0]), int(b_mask_i32.shape[1])
    b_sg = ag.stop_gradient(b_mask_i32)
    bn = b_sg.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        ctx[outs[0]][...] = np.sum(ctx[bn], axis=1, dtype=np.float64).astype(np.float32)

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _raw_boundary_sum_ptx(tgt)
        nk = _load_r104_kernel(("raw_bsum",), kn, ptx, tgt)
        nk.launch(
            grid=(b_dim, 1, 1),
            block=(256, 1, 1),
            args=[ctx[ins[0]], ctx[outs[0]], ("u32", l_dim)],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    (out,) = ag.custom_vjp(
        "r104_raw_boundary_sum",
        inputs=(b_sg,),
        out_specs=(("raw_b_sum", (b_dim,), "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return out


def _step_delta_l2(h_cur: ag.Var, h_prev: ag.Var, doc_id: ag.Var | None) -> ag.Var:
    """Detached valid-masked mean L2 trajectory delta ``mean_m ||h_cur[m] - h_prev[m]||_2``."""
    m_rows, d_dim = int(h_cur.shape[0]), int(h_cur.shape[1])
    hc_sg = ag.stop_gradient(h_cur)
    hp_sg = ag.stop_gradient(h_prev)
    if doc_id is not None:
        doc_sg = ag.stop_gradient(doc_id)
        inputs: tuple[ag.Var, ...] = (hc_sg, hp_sg, doc_sg)
        dn: str | None = doc_sg.name
    else:
        inputs = (hc_sg, hp_sg)
        dn = None
    hcn, hpn = hc_sg.name, hp_sg.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        diff = ctx[hcn].astype(np.float64) - ctx[hpn].astype(np.float64)
        norms = np.sqrt(np.sum(diff * diff, axis=-1))
        if dn is not None:
            valid = ctx[dn].reshape(m_rows) >= 0
            ctx[outs[0]][0] = float(np.mean(norms[valid])) if np.any(valid) else 0.0
        else:
            ctx[outs[0]][0] = float(np.mean(norms)) if m_rows > 0 else 0.0
        ctx[outs[1]][...] = 0.0

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        dt = _check_dt(ctx[ins[0]], "h_cur")
        kn1, ptx1 = _step_delta_l2_ptx(tgt, dt=dt)
        nk1 = _load_r104_kernel(("step_dl2_s1", dt), kn1, ptx1, tgt)
        kn2, ptx2 = _step_delta_l2_reduce_ptx(tgt)
        nk2 = _load_r104_kernel(("step_dl2_s2",), kn2, ptx2, tgt)
        doc_arg = ctx[ins[2]] if len(ins) > 2 else ("u64", 0)
        n_ctas = min(64, max(1, (m_rows + 7) // 8))
        st = resolve_stream(ref=ctx[ins[0]])
        nk1.launch(
            grid=(n_ctas, 1, 1),
            block=(256, 1, 1),
            args=[ctx[ins[0]], ctx[ins[1]], doc_arg, ctx[outs[1]], ("u32", m_rows), ("u32", d_dim)],
            stream=st,
        )
        nk2.launch(
            grid=(1, 1, 1),
            block=(32, 1, 1),
            args=[ctx[outs[1]], ctx[outs[0]], ("u32", n_ctas)],
            stream=st,
        )

    out, _part = ag.custom_vjp(
        "r107_step_delta_l2",
        inputs=inputs,
        out_specs=(("step_delta", (1,), "float32"), ("_dl2_part", (128,), "float32")),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return out


def _scale_by_vec_idx(h: ag.Var, vec: ag.Var, idx: int) -> ag.Var:
    """Multiply tensor ``h`` by runtime scalar ``vec[idx]`` (exact 0 grad when ``vec[idx] == 0``)."""
    n_elems = int(math.prod(h.shape))
    k = int(idx)
    v_sg = ag.stop_gradient(vec)
    hn, vn = h.name, v_sg.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        w = float(ctx[vn].reshape(-1)[k])
        ctx[outs[0]][...] = (ctx[hn].astype(np.float64) * w).astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is not None:
            w = float(ctx[vn].reshape(-1)[k])
            ctx[dins[0]][...] = (ctx[douts[0]].astype(np.float64) * w).astype(ctx[dins[0]].dtype)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        idt = _check_dt(ctx[ins[0]], "h")
        odt = _check_dt(ctx[outs[0]], "out")
        kn, ptx = _scale_by_vec_idx_ptx(tgt, in_dt=idt, out_dt=odt)
        nk = _load_r104_kernel(("r109_svec", idt, odt), kn, ptx, tgt)
        nk.launch(
            grid=((n_elems + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[ctx[ins[0]], ctx[ins[1]], ctx[outs[0]], ("u32", n_elems), ("u32", k)],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None:
            return
        tgt = str(resolve_target(None))
        dydt = _check_dt(ctx[douts[0]], "dy")
        dhdt = _check_dt(ctx[dins[0]], "dh")
        kn, ptx = _scale_by_vec_idx_ptx(tgt, in_dt=dydt, out_dt=dhdt)
        nk = _load_r104_kernel(("r109_svec", dydt, dhdt), kn, ptx, tgt)
        nk.launch(
            grid=((n_elems + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[ctx[douts[0]], ctx[ins[1]], ctx[dins[0]], ("u32", n_elems), ("u32", k)],
            stream=resolve_stream(ref=ctx[douts[0]]),
        )

    (out,) = ag.custom_vjp(
        f"r109_scale_vec_idx_{k}",
        inputs=(h, v_sg),
        out_specs=((f"svec_{k}", h.shape, h.dtype),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(1,),
        deterministic=True,
    )
    return out


def _bcast_1d_to_3d(vec_r: ag.Var, *, b_dim: int, s_dim: int) -> ag.Var:
    """Broadcast detached ``f32[r]`` selector to ``f32[B, S, r]`` telemetry."""
    r_dim = int(vec_r.shape[0])
    n_elems = int(b_dim) * int(s_dim) * r_dim
    v_sg = ag.stop_gradient(vec_r)
    vn = v_sg.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        arr = np.broadcast_to(ctx[vn].astype(np.float32)[None, None, :], (b_dim, s_dim, r_dim))
        ctx[outs[0]][...] = arr

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _bcast_1d_to_3d_f32_ptx(tgt)
        nk = _load_r104_kernel(("r109_bcast1d3d",), kn, ptx, tgt)
        nk.launch(
            grid=((n_elems + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[ctx[ins[0]], ctx[outs[0]], ("u32", n_elems), ("u32", r_dim)],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    (out,) = ag.custom_vjp(
        "r109_bcast_1d_to_3d",
        inputs=(v_sg,),
        out_specs=(("exit_probs", (b_dim, s_dim, r_dim), "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return out


def _causal_router_feats_numpy(
    chunk_starts: np.ndarray,
    chunk_doc_id: np.ndarray,
    p_chunk: np.ndarray,
    *,
    target_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact ``float64`` strictly causal Ouro router features (ZERO ``chunk_ends``!)."""
    st = np.asarray(chunk_starts, dtype=np.int64)
    doc = np.asarray(chunk_doc_id, dtype=np.int64)
    pc = np.asarray(p_chunk, dtype=np.float64).reshape(st.shape)
    b_dim, s_dim = st.shape
    nt = float(target_ratio)
    inv_nt = 1.0 / max(nt, 1e-6)
    inv_logn = 1.0 / max(math.log1p(nt), 1e-6)

    prev_len = np.full((b_dim, s_dim), nt, dtype=np.float64)
    if s_dim > 1:
        same_doc = (doc[:, 1:] >= 0) & (doc[:, 1:] == doc[:, :-1])
        diff = np.maximum(st[:, 1:] - st[:, :-1], 1).astype(np.float64)
        prev_len[:, 1:] = np.where(same_doc, diff, nt)

    valid = doc >= 0
    p_feat = np.where(valid, pc - inv_nt, 0.0)
    l_feat = np.where(valid, np.log1p(prev_len) * inv_logn, 0.0)
    return p_feat.reshape(b_dim * s_dim), l_feat.reshape(b_dim * s_dim)


def _causal_router_feats(
    chunk_starts: ag.Var,
    chunk_doc_id: ag.Var,
    p_chunk: ag.Var,
    *,
    target_ratio: float,
) -> tuple[ag.Var, ag.Var]:
    """Compute detached strictly causal ``(p_feat, len_feat)`` each ``f32[B*S]``."""
    b_dim, s_dim = int(chunk_starts.shape[0]), int(chunk_starts.shape[1])
    m_rows = b_dim * s_dim
    nt = float(target_ratio)
    inv_nt = 1.0 / max(nt, 1e-6)
    inv_logn = 1.0 / max(math.log1p(nt), 1e-6)

    st_sg = ag.stop_gradient(chunk_starts)
    doc_sg = ag.stop_gradient(chunk_doc_id)
    pc_sg = ag.stop_gradient(p_chunk)
    stn, docn, pcn = st_sg.name, doc_sg.name, pc_sg.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        pf, lf = _causal_router_feats_numpy(ctx[stn], ctx[docn], ctx[pcn], target_ratio=nt)
        ctx[outs[0]][...] = pf.astype(ctx[outs[0]].dtype)
        ctx[outs[1]][...] = lf.astype(ctx[outs[1]].dtype)

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _causal_router_feats_f32_ptx(tgt)
        nk = _load_r104_kernel(("r109_crfeats",), kn, ptx, tgt)
        nk.launch(
            grid=((m_rows + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[
                ctx[ins[0]],
                ctx[ins[1]],
                ctx[ins[2]],
                ctx[outs[0]],
                ctx[outs[1]],
                ("u32", m_rows),
                ("u32", s_dim),
                ("f32", nt),
                ("f32", inv_nt),
                ("f32", inv_logn),
            ],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    pf_v, lf_v = ag.custom_vjp(
        "r109_causal_router_feats",
        inputs=(st_sg, doc_sg, pc_sg),
        out_specs=(("p_feat", (m_rows,), "float32"), ("l_feat", (m_rows,), "float32")),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return pf_v, lf_v


def _affine_2feats(f0: ag.Var, f1: ag.Var, w0: ag.Var, w1: ag.Var) -> ag.Var:
    """Compute ``z[m, 0] = w0[0] * f0[m] + w1[0] * f1[m]`` with deterministic zero-atomic backward."""
    m_rows = int(math.prod(f0.shape))
    f0_sg = ag.stop_gradient(f0)
    f1_sg = ag.stop_gradient(f1)
    f0n, f1n, w0n, w1n = f0_sg.name, f1_sg.name, w0.name, w1.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        a = float(ctx[w0n].reshape(-1)[0])
        b = float(ctx[w1n].reshape(-1)[0])
        y = (a * ctx[f0n].astype(np.float64).reshape(m_rows) + b * ctx[f1n].astype(np.float64).reshape(m_rows)).reshape(
            m_rows, 1
        )
        ctx[outs[0]][...] = y.astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        dy = ctx[douts[0]].astype(np.float64).reshape(m_rows)
        if dins[2] is not None:
            ctx[dins[2]][0] = float(np.sum(dy * ctx[f0n].astype(np.float64).reshape(m_rows)))
        if dins[3] is not None:
            ctx[dins[3]][0] = float(np.sum(dy * ctx[f1n].astype(np.float64).reshape(m_rows)))

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _affine_2feats_fwd_ptx(tgt)
        nk = _load_r104_kernel(("r109_af2_fwd",), kn, ptx, tgt)
        nk.launch(
            grid=((m_rows + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[ctx[ins[0]], ctx[ins[1]], ctx[ins[2]], ctx[ins[3]], ctx[outs[0]], ("u32", m_rows)],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[2] is None and dins[3] is None:
            return
        tgt = str(resolve_target(None))
        kn, ptx = _affine_2feats_bwd_ptx(tgt)
        nk = _load_r104_kernel(("r109_af2_bwd",), kn, ptx, tgt)
        null = ("u64", 0)
        nk.launch(
            grid=(1, 1, 1),
            block=(256, 1, 1),
            args=[
                ctx[ins[0]],
                ctx[ins[1]],
                ctx[douts[0]],
                ctx[dins[2]] if dins[2] is not None else null,
                ctx[dins[3]] if dins[3] is not None else null,
                ("u32", m_rows),
            ],
            stream=resolve_stream(ref=ctx[douts[0]]),
        )

    (out,) = ag.custom_vjp(
        "r109_affine_2feats",
        inputs=(f0_sg, f1_sg, w0, w1),
        out_specs=(("gate_rf", (m_rows, 1), "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(0, 1),
        deterministic=True,
    )
    return out


def causal_pchunk_depth_weights_numpy(
    chunk_starts: np.ndarray,
    chunk_doc_id: np.ndarray,
    p_chunk: np.ndarray,
    *,
    target_ratio: float,
    loop_depth: int,
    train_loop_depth: int | None = None,
    temp: float = 0.15,
    p_weight: float = 0.65,
    len_weight: float = 0.35,
) -> np.ndarray:
    """Exact ``float64`` oracle for zero-param strictly causal spatial-depth coupling.

    Uses ONLY strictly causal ``p_chunk[j]`` and ``prev_chunk_len[j] = chunk_starts[j] - chunk_starts[j-1]``
    within the same document (resetting to ``target_ratio`` at document start), analytically centered
    at ``target_ratio`` — ZERO ``chunk_ends``, ZERO future tokens, ZERO whole-sequence statistics!
    """
    st = np.asarray(chunk_starts, dtype=np.int64)
    doc = np.asarray(chunk_doc_id, dtype=np.int64)
    pc = np.asarray(p_chunk, dtype=np.float64).reshape(st.shape)
    b_dim, s_dim = st.shape
    r = int(loop_depth)
    if r <= 1:
        return np.ones((b_dim, s_dim, 1), dtype=np.float64)

    r_tr = int(r if train_loop_depth is None else train_loop_depth)
    nt = float(target_ratio)
    log1p_n = math.log1p(nt)
    denom = max(log1p_n - math.log(2.0), 1e-6)

    prev_len = np.full((b_dim, s_dim), nt, dtype=np.float64)
    if s_dim > 1:
        same_doc = (doc[:, 1:] >= 0) & (doc[:, 1:] == doc[:, :-1])
        diff = np.maximum(st[:, 1:] - st[:, :-1], 1).astype(np.float64)
        prev_len[:, 1:] = np.where(same_doc, diff, nt)

    s_len = np.clip(0.5 + 0.5 * (log1p_n - np.log1p(prev_len)) / denom, 0.0, 1.0)
    s_prob = np.clip(2.0 * (pc - 0.5), 0.0, 1.0)
    w_tot = max(float(p_weight) + float(len_weight), 1e-12)
    wp = float(p_weight) / w_tot
    wl = float(len_weight) / w_tot
    surprise = np.clip(wp * s_prob + wl * s_len, 0.0, 1.0)

    r_tr_denom = float(max(1, r_tr - 1))
    u_k = (np.arange(r, dtype=np.float64) / r_tr_denom)[None, None, :]
    logits = -((u_k - surprise[:, :, None]) ** 2) / float(temp)
    logits -= np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(logits)
    w = ex / np.sum(ex, axis=-1, keepdims=True)
    unif = np.full((1, 1, r), 1.0 / float(r), dtype=np.float64)
    return np.where((doc >= 0)[:, :, None], w, unif)


def causal_pchunk_depth_weights(
    chunk_starts: ag.Var,
    chunk_doc_id: ag.Var,
    p_chunk: ag.Var,
    *,
    target_ratio: float,
    loop_depth: int,
    train_loop_depth: int | None = None,
    temp: float = 0.15,
    p_weight: float = 0.65,
    len_weight: float = 0.35,
) -> ag.Var:
    """Strictly causal zero-param spatial-depth weights ``f32[B, S, r]`` (ZERO ``chunk_ends``)."""
    b_dim, s_dim = int(chunk_starts.shape[0]), int(chunk_starts.shape[1])
    m_rows = b_dim * s_dim
    r = int(loop_depth)
    r_tr = int(r if train_loop_depth is None else train_loop_depth)
    nt = float(target_ratio)
    log1p_n = math.log1p(nt)
    inv_denom = 1.0 / max(log1p_n - math.log(2.0), 1e-6)
    w_tot = max(float(p_weight) + float(len_weight), 1e-12)
    wp = float(p_weight) / w_tot
    wl = float(len_weight) / w_tot
    inv_temp = 1.0 / float(temp)

    st_sg = ag.stop_gradient(chunk_starts)
    doc_sg = ag.stop_gradient(chunk_doc_id)
    pc_sg = ag.stop_gradient(p_chunk)
    stn, docn, pcn = st_sg.name, doc_sg.name, pc_sg.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        w = causal_pchunk_depth_weights_numpy(
            ctx[stn],
            ctx[docn],
            ctx[pcn],
            target_ratio=nt,
            loop_depth=r,
            train_loop_depth=r_tr,
            temp=temp,
            p_weight=p_weight,
            len_weight=len_weight,
        )
        ctx[outs[0]][...] = w.astype(ctx[outs[0]].dtype)

    def _bwd_noop(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        _ = (ctx, douts, dins)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _causal_pchunk_weights_ptx(tgt)
        nk = _load_r104_kernel(("r109_causal_pchunk",), kn, ptx, tgt)
        nk.launch(
            grid=((m_rows + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[
                ctx[ins[0]],
                ctx[ins[1]],
                ctx[ins[2]],
                ctx[outs[0]],
                ("u32", m_rows),
                ("u32", s_dim),
                ("u32", r),
                ("u32", r_tr),
                ("f32", nt),
                ("f32", log1p_n),
                ("f32", inv_denom),
                ("f32", wp),
                ("f32", wl),
                ("f32", inv_temp),
            ],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    (weights,) = ag.custom_vjp(
        "r109_causal_pchunk_weights",
        inputs=(st_sg, doc_sg, pc_sg),
        out_specs=(("causal_weights", (b_dim, s_dim, r), "float32"),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_noop,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=None,
        saved_input_indices=(),
        deterministic=True,
    )
    return weights


def _weighted_nll_1step(
    logp: ag.Var,
    p_byte: ag.Var,
    target_ids: ag.Var,
    *,
    ignore_index: int = -100,
) -> ag.Var:
    """Compute ``mean_{tgt != ign}(p_byte * (-logp))`` with exact analytic backward on ``(logp, p_byte)``."""
    m_rows = int(math.prod(logp.shape))
    ign = int(ignore_index)
    tgt_sg = ag.stop_gradient(target_ids)
    lpn, pbn, tgn = logp.name, p_byte.name, tgt_sg.name
    nval_box: list[str] = []

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        lp = ctx[lpn].astype(np.float64).reshape(m_rows)
        pb = ctx[pbn].astype(np.float64).reshape(m_rows)
        valid = (ctx[tgn].reshape(m_rows) != ign).astype(np.float64)
        nv = float(np.sum(valid))
        ctx[outs[1]][0] = nv
        if nv <= 0.0:
            ctx[outs[0]][0] = 0.0
            return
        ctx[outs[0]][0] = float(np.sum(valid * pb * (-lp))) / nv

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        nv = float(ctx[nval_box[0]].reshape(-1)[0])
        if nv <= 0.0:
            if dins[0] is not None:
                ctx[dins[0]].fill(0.0)
            if dins[1] is not None:
                ctx[dins[1]].fill(0.0)
            return
        dl = float(ctx[douts[0]].reshape(-1)[0])
        sc = dl / nv
        valid = (ctx[tgn].reshape(m_rows) != ign).astype(np.float64)
        if dins[0] is not None:
            pb = ctx[pbn].astype(np.float64).reshape(m_rows)
            ctx[dins[0]][...] = ((-sc) * valid * pb).reshape(ctx[dins[0]].shape).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            lp = ctx[lpn].astype(np.float64).reshape(m_rows)
            ctx[dins[1]][...] = (sc * valid * (-lp)).reshape(ctx[dins[1]].shape).astype(ctx[dins[1]].dtype)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        tgt = str(resolve_target(None))
        kn, ptx = _weighted_nll_1step_fwd_ptx(tgt)
        nk = _load_r104_kernel(("r109_wnll_fwd",), kn, ptx, tgt)
        nk.launch(
            grid=(1, 1, 1),
            block=(256, 1, 1),
            args=[
                ctx[ins[0]],
                ctx[ins[1]],
                ctx[ins[2]],
                ctx[outs[0]],
                ctx[outs[1]],
                ("u32", m_rows),
                ("i32", ign),
            ],
            stream=resolve_stream(ref=ctx[ins[0]]),
        )

    def _bwd_gpu(
        ctx: dict[str, Any],
        ins: tuple[str, ...],
        outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        if dins[0] is None and dins[1] is None:
            return
        tgt = str(resolve_target(None))
        kn, ptx = _weighted_nll_1step_bwd_ptx(tgt)
        nk = _load_r104_kernel(("r109_wnll_bwd",), kn, ptx, tgt)
        null = ("u64", 0)
        nk.launch(
            grid=((m_rows + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[
                ctx[ins[0]],
                ctx[ins[1]],
                ctx[ins[2]],
                ctx[outs[1]],
                ctx[douts[0]],
                ctx[dins[0]] if dins[0] is not None else null,
                ctx[dins[1]] if dins[1] is not None else null,
                ("u32", m_rows),
                ("i32", ign),
            ],
            stream=resolve_stream(ref=ctx[douts[0]]),
        )

    loss_v, nval_v = ag.custom_vjp(
        "r109_wnll_1step",
        inputs=(logp, p_byte, tgt_sg),
        out_specs=(("wnll_loss", (1,), "float32"), ("wnll_nval", (1,), "float32")),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(0, 1, 2),
        saved_output_indices=(1,),
        deterministic=True,
    )
    nval_box.append(nval_v.name)
    return loss_v


# ---------------------------------------------------------------------------
# Internal Transformer Block, Init & Float64 Reference Helpers
# ---------------------------------------------------------------------------


def _add_step_embed(x: ag.Var, step_embed: ag.Var, *, step_idx: int) -> ag.Var:
    """Add learned loop-step embedding ``step_embed[min(step_idx, R-1)]`` to ``x: [M, D]``."""
    if x.ndim != 2 or step_embed.ndim != 2 or int(x.shape[1]) != int(step_embed.shape[1]):
        raise ValueError(f"_add_step_embed shape mismatch: x={x.shape}, step_embed={step_embed.shape}")
    m_rows, d_dim = int(x.shape[0]), int(x.shape[1])
    r_train = int(step_embed.shape[0])
    k_eff = min(int(step_idx), r_train - 1)
    xn, en = x.name, step_embed.name

    def _fwd_np(ctx: dict[str, np.ndarray], outs: tuple[str, ...]) -> None:
        xv = ctx[xn].astype(np.float64)
        ev = ctx[en].astype(np.float64)[k_eff]
        ctx[outs[0]][...] = (xv + ev[None, :]).astype(ctx[outs[0]].dtype)

    def _bwd_np(
        ctx: dict[str, np.ndarray],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        dy = ctx[douts[0]].astype(np.float64)
        if dins[0] is not None:
            ctx[dins[0]][...] = dy.astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            de = np.zeros((r_train, d_dim), dtype=np.float64)
            de[k_eff] = np.sum(dy, axis=0)
            ctx[dins[1]][...] = de.astype(ctx[dins[1]].dtype)

    def _fwd_gpu(ctx: dict[str, Any], ins: tuple[str, ...], outs: tuple[str, ...]) -> None:
        xt, et, ot = ctx[ins[0]], ctx[ins[1]], ctx[outs[0]]
        tgt = str(resolve_target(None))
        xdt, edt, odt = _check_dt(xt, "x"), _check_dt(et, "step_embed"), _check_dt(ot, "out")
        kname, ptx = _add_step_embed_fwd_ptx(tgt, x_dt=xdt, e_dt=edt, out_dt=odt)
        nk = _load_r104_kernel(("add_step_embed_fwd", xdt, edt, odt), kname, ptx, tgt)
        nk.launch(
            grid=((m_rows + 7) // 8, 1, 1),
            block=(256, 1, 1),
            args=[xt, et, ot, ("u32", m_rows), ("u32", d_dim), ("u32", k_eff)],
            stream=resolve_stream(ref=xt),
            pdl=True,
        )

    def _bwd_gpu(
        ctx: dict[str, Any],
        _ins: tuple[str, ...],
        _outs: tuple[str, ...],
        douts: tuple[str, ...],
        dins: tuple[str | None, ...],
    ) -> None:
        dy_t = ctx[douts[0]]
        tgt = str(resolve_target(None))
        dydt = _check_dt(dy_t, "dy")
        st = resolve_stream(ref=dy_t)
        if dins[0] is not None:
            dx_t = ctx[dins[0]]
            dxdt = _check_dt(dx_t, "dx")
            kname, ptx = _add_step_embed_bwd_dx_ptx(tgt, dy_dt=dydt, dx_dt=dxdt)
            nk = _load_r104_kernel(("add_step_embed_bwd_dx", dydt, dxdt), kname, ptx, tgt)
            n_tot = m_rows * d_dim
            nk.launch(
                grid=((n_tot + 255) // 256, 1, 1),
                block=(256, 1, 1),
                args=[dy_t, dx_t, ("u32", n_tot)],
                stream=st,
                pdl=True,
            )
        if dins[1] is not None:
            de_t = ctx[dins[1]]
            dedt = _check_dt(de_t, "de")
            kname, ptx = _add_step_embed_bwd_de_ptx(tgt, dy_dt=dydt, de_dt=dedt)
            nk = _load_r104_kernel(("add_step_embed_bwd_de", dydt, dedt), kname, ptx, tgt)
            nk.launch(
                grid=((d_dim + 31) // 32, 1, 1),
                block=(256, 1, 1),
                args=[dy_t, de_t, ("u32", m_rows), ("u32", d_dim), ("u32", r_train), ("u32", k_eff)],
                stream=st,
                pdl=True,
            )

    (out_v,) = ag.custom_vjp(
        f"r110_add_step_embed_k{k_eff}",
        inputs=(x, step_embed),
        out_specs=((f"step_emb_k{k_eff}", (m_rows, d_dim), x.dtype),),
        fwd_numpy=_fwd_np,
        bwd_numpy=_bwd_np,
        fwd_gpu=_fwd_gpu,
        bwd_gpu=_bwd_gpu,
        saved_input_indices=(),
        deterministic=True,
        supports_bf16_act_grads=True,
    )
    return out_v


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


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(np.clip(-x, -88.0, 88.0)))


def _rope_f64(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Exact float64 interleaved-pair RoPE supporting both ``[T, H]`` and ``[B*T, H]`` tables."""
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


def _to_hnet_stage_cfg(st: StageSpec) -> Any:
    m2 = HNetMamba2Config(
        d_model=int(st.d_model),
        d_state=int(st.d_state),
        d_conv=int(st.d_conv),
        expand=int(st.expand),
        headdim=int(st.headdim),
        ngroups=int(st.ngroups),
        chunk_size=int(st.chunk_size),
        rms_norm_eps=float(st.rms_norm_eps),
        init_std=float(st.init_std),
        use_rmsnorm_gated=bool(st.use_rmsnorm_gated),
    )
    return HNetStageConfig(
        stage_idx=int(st.stage_idx),
        d_model=int(st.d_model),
        d_next=int(st.d_next),
        num_encoder_layers=int(st.num_encoder_layers),
        num_decoder_layers=int(st.num_decoder_layers),
        target_ratio=float(st.target_ratio),
        max_chunks=int(st.max_chunks),
        lr_multiplier=float(st.lr_multiplier),
        mamba2=m2,
        ratio_loss_weight=float(st.ratio_loss_weight),
        residual_proj_init=str(st.residual_proj_init),
        rms_norm_eps=float(st.rms_norm_eps),
        init_std=float(st.init_std),
        use_dechunk_norm=bool(st.use_dechunk_norm),
        add_encoder_final_norm=bool(st.add_encoder_final_norm),
        use_pad_dimension=bool(st.use_pad_dimension),
        residual_proj_dtype=str(st.residual_proj_dtype),
    )


def _layer_param_specs(cfg: LoopedHNetConfig, *, layer_prefix: str, dtype: str) -> dict[str, tuple[tuple[int, ...], str]]:
    d = int(cfg.hidden_size)
    hq_d = int(cfg.num_attention_heads) * int(cfg.head_dim)
    hkv_d = int(cfg.num_key_value_heads) * int(cfg.head_dim)
    inter = int(cfg.intermediate_size)
    specs: dict[str, tuple[tuple[int, ...], str]] = {
        f"{layer_prefix}norm1": ((d,), dtype),
        f"{layer_prefix}wq": ((hq_d, d), dtype),
        f"{layer_prefix}wk": ((hkv_d, d), dtype),
        f"{layer_prefix}wv": ((hkv_d, d), dtype),
        f"{layer_prefix}wo": ((d, hq_d), dtype),
    }
    if cfg.use_sandwich_norm:
        specs[f"{layer_prefix}norm1_post"] = ((d,), dtype)
    if cfg.qk_norm:
        specs[f"{layer_prefix}q_norm"] = ((int(cfg.head_dim),), dtype)
        specs[f"{layer_prefix}k_norm"] = ((int(cfg.head_dim),), dtype)
    specs[f"{layer_prefix}norm2"] = ((d,), dtype)
    specs[f"{layer_prefix}wgate"] = ((inter, d), dtype)
    specs[f"{layer_prefix}wup"] = ((inter, d), dtype)
    specs[f"{layer_prefix}wdown"] = ((d, inter), dtype)
    if cfg.use_sandwich_norm:
        specs[f"{layer_prefix}norm2_post"] = ((d,), dtype)
    return specs


def _layer_wd_scales(cfg: LoopedHNetConfig, *, layer_prefix: str) -> dict[str, float]:
    scales: dict[str, float] = {
        f"{layer_prefix}norm1": 0.0,
        f"{layer_prefix}wq": 1.0,
        f"{layer_prefix}wk": 1.0,
        f"{layer_prefix}wv": 1.0,
        f"{layer_prefix}wo": 1.0,
        f"{layer_prefix}norm2": 0.0,
        f"{layer_prefix}wgate": 1.0,
        f"{layer_prefix}wup": 1.0,
        f"{layer_prefix}wdown": 1.0,
    }
    if cfg.use_sandwich_norm:
        scales[f"{layer_prefix}norm1_post"] = 0.0
        scales[f"{layer_prefix}norm2_post"] = 0.0
    if cfg.qk_norm:
        scales[f"{layer_prefix}q_norm"] = 0.0
        scales[f"{layer_prefix}k_norm"] = 0.0
    return scales


def _smol_block_2d(
    x: ag.Var,
    *,
    cfg: LoopedHNetConfig,
    b_dim: int,
    s_dim: int,
    use_rope: bool,
    params: dict[str, ag.Var],
    layer_prefix: str,
    rope_cos: ag.Var | None,
    rope_sin: ag.Var | None,
    doc_id: ag.Var | None,
    use_mxfp8: bool = False,
) -> ag.Var:
    m_rows = b_dim * s_dim
    hq = int(cfg.num_attention_heads)
    hkv = int(cfg.num_key_value_heads)
    dh = int(cfg.head_dim)
    lin = ag.mxfp8_linear if use_mxfp8 else ag.linear

    h = ag.rms_norm(x, params[f"{layer_prefix}norm1"], eps=cfg.rms_norm_eps)
    q = lin(h, params[f"{layer_prefix}wq"])
    k = lin(h, params[f"{layer_prefix}wk"])
    v = lin(h, params[f"{layer_prefix}wv"])

    if cfg.qk_norm:
        q = ag.reshape(
            ag.rms_norm(ag.reshape(q, (m_rows * hq, dh)), params[f"{layer_prefix}q_norm"], eps=cfg.rms_norm_eps),
            (m_rows, hq * dh),
        )
        k = ag.reshape(
            ag.rms_norm(ag.reshape(k, (m_rows * hkv, dh)), params[f"{layer_prefix}k_norm"], eps=cfg.rms_norm_eps),
            (m_rows, hkv * dh),
        )

    if use_rope:
        if rope_cos is None or rope_sin is None:
            raise ValueError(f"layer {layer_prefix!r} requires RoPE but rope_cos/rope_sin were None")
        q = ag.rope(q, rope_cos, rope_sin)
        k = ag.rope(k, rope_cos, rope_sin)

    q4 = ag.transpose(ag.reshape(q, (b_dim, s_dim, hq, dh)), 1, 2)
    k4 = ag.transpose(ag.reshape(k, (b_dim, s_dim, hkv, dh)), 1, 2)
    v4 = ag.transpose(ag.reshape(v, (b_dim, s_dim, hkv, dh)), 1, 2)

    if cfg.use_dynamic_doc_mask and doc_id is not None:
        attn_4d = dynamic_doc_attention(q4, k4, v4, doc_id, causal=True)
    else:
        attn_4d = ag.attention(q4, k4, v4, causal=True)

    attn_2d = ag.reshape(ag.transpose(attn_4d, 1, 2), (m_rows, hq * dh))
    attn_out = lin(attn_2d, params[f"{layer_prefix}wo"])
    if cfg.use_sandwich_norm:
        attn_out = ag.rms_norm(attn_out, params[f"{layer_prefix}norm1_post"], eps=cfg.rms_norm_eps)
    x = ag.add(x, attn_out)

    h2 = ag.rms_norm(x, params[f"{layer_prefix}norm2"], eps=cfg.rms_norm_eps)
    gate = lin(h2, params[f"{layer_prefix}wgate"])
    up = lin(h2, params[f"{layer_prefix}wup"])
    mlp = lin(ag.swiglu(gate, up), params[f"{layer_prefix}wdown"])
    if cfg.use_sandwich_norm:
        mlp = ag.rms_norm(mlp, params[f"{layer_prefix}norm2_post"], eps=cfg.rms_norm_eps)
    return ag.add(x, mlp)


def _linear_f64(x_mat: np.ndarray, w_mat: np.ndarray, *, use_mxfp8: bool) -> np.ndarray:
    """Float64 linear oracle mirroring ``ag.mxfp8_linear`` exact OCP MXFP8 QDQ when eligible."""
    if (
        use_mxfp8
        and x_mat.ndim == 2
        and w_mat.ndim == 2
        and (int(x_mat.shape[0]) % 32) == 0
        and (int(x_mat.shape[1]) % 32) == 0
        and (int(w_mat.shape[0]) % 32) == 0
    ):
        xq = mxfp8_quantize_dequantize_numpy(x_mat, axis=1).astype(np.float64)
        wq = mxfp8_quantize_dequantize_numpy(w_mat, axis=1).astype(np.float64)
        return xq @ wq.T
    return x_mat @ w_mat.T


def _smol_block_f64(
    x: np.ndarray,
    *,
    cfg: LoopedHNetConfig,
    b_dim: int,
    s_dim: int,
    use_rope: bool,
    params: Mapping[str, np.ndarray],
    layer_prefix: str,
    rope_cos: np.ndarray | None,
    rope_sin: np.ndarray | None,
    doc_id: np.ndarray | None,
    use_mxfp8: bool = False,
) -> np.ndarray:
    m_rows = b_dim * s_dim
    hq = int(cfg.num_attention_heads)
    hkv = int(cfg.num_key_value_heads)
    dh = int(cfg.head_dim)
    eps = float(cfg.rms_norm_eps)
    eff_mx8 = bool(use_mxfp8 and cfg.dtype == "bfloat16")

    h = _rms_norm_f64(x, np.asarray(params[f"{layer_prefix}norm1"], dtype=np.float64), eps)
    q = _linear_f64(h, np.asarray(params[f"{layer_prefix}wq"], dtype=np.float64), use_mxfp8=eff_mx8)
    k = _linear_f64(h, np.asarray(params[f"{layer_prefix}wk"], dtype=np.float64), use_mxfp8=eff_mx8)
    v = _linear_f64(h, np.asarray(params[f"{layer_prefix}wv"], dtype=np.float64), use_mxfp8=eff_mx8)

    if cfg.qk_norm:
        q = _rms_norm_f64(
            q.reshape(m_rows * hq, dh), np.asarray(params[f"{layer_prefix}q_norm"], dtype=np.float64), eps
        ).reshape(m_rows, hq * dh)
        k = _rms_norm_f64(
            k.reshape(m_rows * hkv, dh), np.asarray(params[f"{layer_prefix}k_norm"], dtype=np.float64), eps
        ).reshape(m_rows, hkv * dh)

    if use_rope:
        assert rope_cos is not None and rope_sin is not None
        q = _rope_f64(q, rope_cos, rope_sin)
        k = _rope_f64(k, rope_cos, rope_sin)

    q4 = q.reshape(b_dim, s_dim, hq, dh).transpose(0, 2, 1, 3)
    k4 = k.reshape(b_dim, s_dim, hkv, dh).transpose(0, 2, 1, 3)
    v4 = v.reshape(b_dim, s_dim, hkv, dh).transpose(0, 2, 1, 3)
    doc_eff = (
        np.asarray(doc_id, dtype=np.int32)
        if (cfg.use_dynamic_doc_mask and doc_id is not None)
        else np.zeros((b_dim, s_dim), dtype=np.int32)
    )
    attn_4d, _ = dynamic_doc_attention_f64(q4, k4, v4, doc_eff, causal=True)
    attn_2d = attn_4d.transpose(0, 2, 1, 3).reshape(m_rows, hq * dh)
    attn_out = _linear_f64(attn_2d, np.asarray(params[f"{layer_prefix}wo"], dtype=np.float64), use_mxfp8=eff_mx8)
    if cfg.use_sandwich_norm:
        attn_out = _rms_norm_f64(attn_out, np.asarray(params[f"{layer_prefix}norm1_post"], dtype=np.float64), eps)
    x = x + attn_out

    h2 = _rms_norm_f64(x, np.asarray(params[f"{layer_prefix}norm2"], dtype=np.float64), eps)
    gate = _linear_f64(h2, np.asarray(params[f"{layer_prefix}wgate"], dtype=np.float64), use_mxfp8=eff_mx8)
    up = _linear_f64(h2, np.asarray(params[f"{layer_prefix}wup"], dtype=np.float64), use_mxfp8=eff_mx8)
    mlp = _linear_f64(_silu_f64(gate) * up, np.asarray(params[f"{layer_prefix}wdown"], dtype=np.float64), use_mxfp8=eff_mx8)
    if cfg.use_sandwich_norm:
        mlp = _rms_norm_f64(mlp, np.asarray(params[f"{layer_prefix}norm2_post"], dtype=np.float64), eps)
    return x + mlp


# ---------------------------------------------------------------------------
# Unified Zero-PyTorch Looped H-Net Smol Model
# ---------------------------------------------------------------------------


def params_to_cuda(
    params: Mapping[str, np.ndarray],
    param_specs: Mapping[str, tuple[tuple[int, ...], str]] | None = None,
    *,
    dtype: str = "bfloat16",
) -> dict[str, Any]:
    """Upload CPU FP32 NumPy parameters to CUDA ``sleek.Tensor`` respecting per-parameter dtypes."""
    import sleek
    from sleek.quant import f32_to_bf16_u16

    out: dict[str, Any] = {}
    for k, arr in params.items():
        k_dt = param_specs[k][1] if (param_specs is not None and k in param_specs) else str(dtype)
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        if k_dt == "bfloat16":
            u16 = f32_to_bf16_u16(arr_f32)
            out[k] = sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).reshape(arr_f32.shape)
        elif k_dt == "float32":
            out[k] = sleek.from_numpy(arr_f32).to("cuda")
        else:
            raise ValueError(f"unsupported CUDA parameter dtype {k_dt!r} for {k!r}")
    return out


def batch_to_cuda(batch: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Upload a prepared NumPy batch dict (``int32`` + ``float32``) to CUDA ``sleek.Tensor``s."""
    import sleek

    return {k: sleek.from_numpy(np.ascontiguousarray(v)).to("cuda") for k, v in batch.items()}


class LoopedHNetSmolModel:
    """Unified Round 104 zero-PyTorch model covering all 6 variants, 4 RQ2 regimes & 6 RQ3 ablations."""

    def __init__(self, cfg: LoopedHNetConfig) -> None:
        self.cfg = cfg
        self._stage_cfgs: tuple[Any, ...] = tuple(_to_hnet_stage_cfg(st) for st in cfg.stages)
        self._rope_cache: tuple[np.ndarray, np.ndarray] | None = None
        if cfg.any_uses_rope():
            t_total = self._rope_table_len() + int(cfg.rope_pos_jitter)
            self._rope_cache = ag.rope_cos_sin(t_total, int(cfg.head_dim), theta=float(cfg.rope_theta))

    # ------------------------------------------------------------------
    # Parameter Specs, Initialization, Per-Component LR & WD Scales
    # ------------------------------------------------------------------

    def param_specs(self, *, dtype: str | None = None) -> dict[str, tuple[tuple[int, ...], str]]:
        c = self.cfg
        dt = c.dtype if dtype is None else str(dtype)
        specs: dict[str, tuple[tuple[int, ...], str]] = {}

        if c.is_hierarchical:
            d0 = int(c.stages[0].d_model)
            specs["byte_embed"] = ((int(c.vocab_size), d0), dt)
            for st_cfg in self._stage_cfgs:
                si = st_cfg.stage_idx
                for li in range(st_cfg.num_encoder_layers):
                    specs.update(
                        mamba2_param_specs(
                            st_cfg.mamba2,
                            prefix=f"s{si}_enc{li}_",
                            dtype=dt,
                            split_dt_proj=bool(c.split_dt_proj),
                        )
                    )
                if st_cfg.add_encoder_final_norm:
                    specs[f"s{si}_enc_final_norm"] = ((int(st_cfg.d_model),), dt)
                specs.update(RoutingModule.param_specs(st_cfg, prefix=f"s{si}_router_", dtype=dt))
                specs.update(ChunkLayer.param_specs(st_cfg, prefix=f"s{si}_chunk_", dtype=dt))
                specs.update(DeChunkLayer.param_specs(st_cfg, prefix=f"s{si}_dechunk_", dtype=dt))
                for li in range(st_cfg.num_decoder_layers):
                    specs.update(
                        mamba2_param_specs(
                            st_cfg.mamba2,
                            prefix=f"s{si}_dec{li}_",
                            dtype=dt,
                            split_dt_proj=bool(c.split_dt_proj),
                        )
                    )
        else:
            specs["embed_weight"] = ((int(c.vocab_size), int(c.hidden_size)), dt)

        # Prelude -> Core -> Coda
        for i in range(int(c.num_prelude_layers)):
            specs.update(_layer_param_specs(c, layer_prefix=f"pre_l{i}_", dtype=dt))
        for i in range(int(c.num_core_layers)):
            specs.update(_layer_param_specs(c, layer_prefix=f"core_l{i}_", dtype=dt))
        if c.has_input_injection:
            specs["core_adapt_norm"] = ((int(c.hidden_size),), dt)
        if c.has_loopformer_scalars:
            r_p = c.effective_train_loop_depth
            specs["core_step_alpha"] = ((r_p,), "float32")
            specs["core_step_beta"] = ((r_p,), "float32")
        if c.use_step_embed:
            specs["core_step_embed"] = ((c.effective_train_loop_depth, int(c.hidden_size)), dt)
        if c.has_ouro_gate:
            specs["core_exit_gate_w"] = ((int(c.hidden_size),), "float32")
            specs["core_exit_gate_b"] = ((1,), "float32")
            if c.has_ouro_causal_router_feats:
                specs["core_exit_gate_wp"] = ((1,), "float32")
                specs["core_exit_gate_wl"] = ((1,), "float32")
        for i in range(int(c.num_coda_layers)):
            specs.update(_layer_param_specs(c, layer_prefix=f"coda_l{i}_", dtype=dt))
        if c.is_hierarchical and c.add_main_final_norm:
            d_cfn = int(c.stages[-1].d_model) if c.core_norm_after_slice else int(c.hidden_size)
            specs["core_final_norm"] = ((d_cfn,), dt)

        d_out = int(c.stages[0].d_model) if c.is_hierarchical else int(c.hidden_size)
        specs["final_norm"] = ((d_out,), dt)
        if not c.tie_word_embeddings:
            lm_key = "lm_head" if c.is_hierarchical else "lm_head_weight"
            specs[lm_key] = ((int(c.vocab_size), d_out), dt)
        return specs

    def init_params(self, *, seed: int = 0) -> dict[str, np.ndarray]:
        c = self.cfg
        base_seed = int(seed)
        rng = np.random.default_rng(base_seed)
        std = float(c.init_std)
        res_mult = float(c.residual_init_multiplier)
        params: dict[str, np.ndarray] = {}

        if c.is_hierarchical:
            d0 = int(c.stages[0].d_model)
            params["byte_embed"] = _truncated_normal(rng, (int(c.vocab_size), d0), std)
            for st_cfg in self._stage_cfgs:
                si = st_cfg.stage_idx
                for li in range(st_cfg.num_encoder_layers):
                    params.update(
                        mamba2_init_params(
                            st_cfg.mamba2,
                            prefix=f"s{si}_enc{li}_",
                            seed=base_seed + 100 * (si + 1) + li,
                            split_dt_proj=bool(c.split_dt_proj),
                            out_proj_init_scale=res_mult,
                        )
                    )
                if st_cfg.add_encoder_final_norm:
                    params[f"s{si}_enc_final_norm"] = np.ones((int(st_cfg.d_model),), dtype=np.float32)
                params.update(RoutingModule.init_params(st_cfg, prefix=f"s{si}_router_"))
                params.update(ChunkLayer.init_params(st_cfg, prefix=f"s{si}_chunk_"))
                params.update(
                    DeChunkLayer.init_params(st_cfg, prefix=f"s{si}_dechunk_", seed=base_seed + 100 * (si + 1) + 50)
                )
                for li in range(st_cfg.num_decoder_layers):
                    params.update(
                        mamba2_init_params(
                            st_cfg.mamba2,
                            prefix=f"s{si}_dec{li}_",
                            seed=base_seed + 100 * (si + 1) + 70 + li,
                            split_dt_proj=bool(c.split_dt_proj),
                            out_proj_init_scale=res_mult,
                        )
                    )
        else:
            params["embed_weight"] = _truncated_normal(rng, (int(c.vocab_size), int(c.hidden_size)), std)

        rng_tr = np.random.default_rng(base_seed + 907)
        for sec, count in (("pre_l", c.num_prelude_layers), ("core_l", c.num_core_layers), ("coda_l", c.num_coda_layers)):
            for i in range(int(count)):
                lspecs = _layer_param_specs(c, layer_prefix=f"{sec}{i}_", dtype="float32")
                for nm, (sh, _dt) in lspecs.items():
                    if "norm" in nm:
                        if c.residual_init_scale and nm.endswith(("_norm1_post", "_norm2_post")):
                            params[nm] = np.full(sh, res_mult, dtype=np.float32)
                        else:
                            params[nm] = np.ones(sh, dtype=np.float32)
                    else:
                        w_std = (std * res_mult) if (c.residual_init_scale and nm.endswith(("_wo", "_wdown"))) else std
                        params[nm] = _truncated_normal(rng_tr, sh, w_std)

        if c.has_input_injection:
            params["core_adapt_norm"] = np.ones((int(c.hidden_size),), dtype=np.float32)
        if c.has_loopformer_scalars:
            r_p = c.effective_train_loop_depth
            params["core_step_alpha"] = np.ones((r_p,), dtype=np.float32)
            beta_init = np.full((r_p,), 0.5, dtype=np.float32)
            beta_init[0] = 1.0
            params["core_step_beta"] = beta_init
        if c.use_step_embed:
            params["core_step_embed"] = np.zeros(
                (c.effective_train_loop_depth, int(c.hidden_size)), dtype=np.float32
            )
        if c.has_ouro_gate:
            params["core_exit_gate_w"] = _truncated_normal(
                rng_tr, (int(c.hidden_size),), 1.0 / math.sqrt(float(c.hidden_size))
            )
            params["core_exit_gate_b"] = np.full((1,), float(c.ouro_gate_bias_init), dtype=np.float32)
            if c.has_ouro_causal_router_feats:
                params["core_exit_gate_wp"] = np.zeros((1,), dtype=np.float32)
                params["core_exit_gate_wl"] = np.zeros((1,), dtype=np.float32)
        if c.is_hierarchical and c.add_main_final_norm:
            d_cfn = int(c.stages[-1].d_model) if c.core_norm_after_slice else int(c.hidden_size)
            params["core_final_norm"] = np.ones((d_cfn,), dtype=np.float32)

        d_out = int(c.stages[0].d_model) if c.is_hierarchical else int(c.hidden_size)
        params["final_norm"] = np.ones((d_out,), dtype=np.float32)
        if not c.tie_word_embeddings:
            lm_key = "lm_head" if c.is_hierarchical else "lm_head_weight"
            params[lm_key] = _truncated_normal(rng, (int(c.vocab_size), d_out), std)
        return params

    def param_lr_scales(self) -> dict[str, float]:
        """Exact per-stage H-Net LR multipliers + RQ3d ``core_lr_scale``."""
        c = self.cfg
        specs = self.param_specs(dtype="float32")
        main_m = float(c.main_lr_multiplier)
        core_m = main_m * float(c.core_lr_scale)
        s0_m = float(c.stages[0].lr_multiplier) if c.is_hierarchical else main_m
        scales: dict[str, float] = {}
        for name in specs:
            if name in ("byte_embed", "final_norm", "lm_head") and c.is_hierarchical:
                scales[name] = s0_m
            elif name in ("embed_weight", "final_norm", "lm_head_weight"):
                scales[name] = main_m
            elif name.startswith("s0_"):
                scales[name] = float(c.stages[0].lr_multiplier)
            elif name.startswith("s1_"):
                scales[name] = float(c.stages[1].lr_multiplier)
            elif name == "core_final_norm":
                scales[name] = core_m if c.fix_core_final_norm_lr else main_m
            elif name.startswith(("pre_", "coda_")):
                scales[name] = main_m
            elif name.startswith("core_"):
                scales[name] = core_m
            else:
                scales[name] = main_m
            if name.endswith("_dechunk_residual_proj") and float(c.residual_proj_lr_scale) != 1.0:
                scales[name] *= float(c.residual_proj_lr_scale)
        return scales

    def param_wd_scales(self) -> dict[str, float]:
        """Zero WD on embeddings, norms, biases, SSM scalars, and LoopFormer step scalars."""
        c = self.cfg
        emb_wd = 0.0 if c.no_weight_decay_on_embeddings else 1.0
        scales: dict[str, float] = {}
        if c.is_hierarchical:
            scales["byte_embed"] = emb_wd
            for st_cfg in self._stage_cfgs:
                si = st_cfg.stage_idx
                for li in range(st_cfg.num_encoder_layers):
                    scales.update(
                        mamba2_param_wd_scales(
                            st_cfg.mamba2, prefix=f"s{si}_enc{li}_", split_dt_proj=bool(c.split_dt_proj)
                        )
                    )
                if st_cfg.add_encoder_final_norm:
                    scales[f"s{si}_enc_final_norm"] = 0.0
                scales.update(RoutingModule.param_wd_scales(st_cfg, prefix=f"s{si}_router_"))
                scales.update(ChunkLayer.param_wd_scales(st_cfg, prefix=f"s{si}_chunk_"))
                scales.update(DeChunkLayer.param_wd_scales(st_cfg, prefix=f"s{si}_dechunk_"))
                for li in range(st_cfg.num_decoder_layers):
                    scales.update(
                        mamba2_param_wd_scales(
                            st_cfg.mamba2, prefix=f"s{si}_dec{li}_", split_dt_proj=bool(c.split_dt_proj)
                        )
                    )
        else:
            scales["embed_weight"] = emb_wd

        for i in range(int(c.num_prelude_layers)):
            scales.update(_layer_wd_scales(c, layer_prefix=f"pre_l{i}_"))
        for i in range(int(c.num_core_layers)):
            scales.update(_layer_wd_scales(c, layer_prefix=f"core_l{i}_"))
        if c.has_input_injection:
            scales["core_adapt_norm"] = 0.0
        if c.has_loopformer_scalars:
            scales["core_step_alpha"] = 0.0
            scales["core_step_beta"] = 0.0
        if c.use_step_embed:
            scales["core_step_embed"] = 0.0
        if c.has_ouro_gate:
            scales["core_exit_gate_w"] = 1.0
            scales["core_exit_gate_b"] = 0.0
            if c.has_ouro_causal_router_feats:
                scales["core_exit_gate_wp"] = 0.0
                scales["core_exit_gate_wl"] = 0.0
        for i in range(int(c.num_coda_layers)):
            scales.update(_layer_wd_scales(c, layer_prefix=f"coda_l{i}_"))
        if c.is_hierarchical and c.add_main_final_norm:
            scales["core_final_norm"] = 0.0
        scales["final_norm"] = 0.0
        if not c.tie_word_embeddings:
            lm_key = "lm_head" if c.is_hierarchical else "lm_head_weight"
            scales[lm_key] = emb_wd
        return scales

    # ------------------------------------------------------------------
    # Batch Specs & Preparation (PackedBatch OR Raw Windows)
    # ------------------------------------------------------------------

    def _rope_table_len(self) -> int:
        c = self.cfg
        if c.pos_mode == "byte_offset_3_1":
            return int(c.seq_len)
        return int(c.main_seq_len)

    def batch_specs(
        self,
        *,
        batch_size: int | None = None,
        use_embedding_segments: bool = False,
    ) -> dict[str, tuple[tuple[int, ...], str]]:
        c = self.cfg
        b = int(c.batch_size if batch_size is None else batch_size)
        l_dim = int(c.seq_len)
        m = b * l_dim
        specs: dict[str, tuple[tuple[int, ...], str]] = {
            "input_ids": ((m,), "int32"),
            "target_ids": ((m,), "int32"),
        }
        if c.is_hierarchical or c.use_dynamic_doc_mask:
            specs["doc_id"] = ((b, l_dim), "int32")
        if c.any_uses_rope():
            t_rope = self._rope_table_len()
            specs["rope_cos"] = ((t_rope, c.head_dim // 2), "float32")
            specs["rope_sin"] = ((t_rope, c.head_dim // 2), "float32")
            if (not c.is_hierarchical) and c.pos_mode == "byte_offset_3_1":
                specs["pos_ids"] = ((b, l_dim), "int32")
        if use_embedding_segments:
            specs["embed_offsets"] = ((int(c.vocab_size) + 1,), "int32")
            specs["embed_pos"] = ((m,), "int32")
        if c.depth_mode == "random_depth" and int(c.loop_depth) >= 2:
            specs["depth_select"] = ((int(c.loop_depth),), "float32")
        if c.depth_mode == "ouro_deep_sup" and c.ouro_deep_sup_mode == "two_step" and int(c.loop_depth) >= 2:
            specs["aux_depth_select"] = ((int(c.loop_depth),), "float32")
        if c.is_hierarchical and float(c.byte_skip_dropout_prob) > 0.0:
            specs["byte_skip_mask"] = ((m, 1), "float32")
        return specs

    def prepare_batch_numpy(
        self,
        source: Any,
        *,
        doc_id: np.ndarray | None = None,
        pos_ids: np.ndarray | None = None,
        use_embedding_segments: bool = False,
        jitter_rng: np.random.Generator | None = None,
        depth_rng: np.random.Generator | None = None,
        step_depth_k: int | None = None,
        aux_step_depth_k: int | None = None,
        byte_skip_rng: np.random.Generator | None = None,
        training: bool = True,
    ) -> dict[str, np.ndarray]:
        """Convert a ``data_pipeline.PackedBatch`` OR ``int[B, seq_len + 1]`` array to a model batch dict."""
        c = self.cfg
        l_dim = int(c.seq_len)

        if hasattr(source, "input_ids") and hasattr(source, "targets") and hasattr(source, "doc_id"):
            inp_2d = np.ascontiguousarray(source.input_ids, dtype=np.int32)
            tgt_2d = np.ascontiguousarray(source.targets, dtype=np.int32)
            doc_2d = np.ascontiguousarray(source.doc_id, dtype=np.int32)
            pos_2d = (
                np.ascontiguousarray(source.pos_ids, dtype=np.int32)
                if getattr(source, "pos_ids", None) is not None
                else None
            )
            if inp_2d.ndim != 2 or inp_2d.shape[1] != l_dim:
                raise ValueError(f"PackedBatch seq_len {inp_2d.shape} != cfg.seq_len {l_dim}")
            b = int(inp_2d.shape[0])
            inp = inp_2d.reshape(b * l_dim)
            tgt = tgt_2d.reshape(b * l_dim)
        else:
            arr = np.asarray(source, dtype=np.int32)
            if arr.ndim == 1:
                arr = arr[None, :]
            b, l_plus_1 = arr.shape
            if l_plus_1 != l_dim + 1:
                raise ValueError(f"seqs must have length seq_len + 1 = {l_dim + 1}, got {l_plus_1}")
            inp = np.ascontiguousarray(arr[:, :-1].reshape(b * l_dim), dtype=np.int32)
            tgt = np.ascontiguousarray(arr[:, 1:].reshape(b * l_dim), dtype=np.int32)
            doc_2d = (
                np.zeros((b, l_dim), dtype=np.int32)
                if doc_id is None
                else np.ascontiguousarray(doc_id, dtype=np.int32).reshape(b, l_dim)
            )
            pos_2d = (
                None
                if pos_ids is None
                else np.ascontiguousarray(pos_ids, dtype=np.int32).reshape(b, l_dim)
            )

        batch: dict[str, np.ndarray] = {
            "input_ids": inp,
            "target_ids": tgt,
        }
        if c.is_hierarchical or c.use_dynamic_doc_mask:
            batch["doc_id"] = doc_2d
        if c.any_uses_rope():
            assert self._rope_cache is not None
            cos_full, sin_full = self._rope_cache
            t_rope = self._rope_table_len()
            if jitter_rng is not None and int(c.rope_pos_jitter) > 0:
                off = int(jitter_rng.integers(0, int(c.rope_pos_jitter) + 1))
                cos = cos_full[off : off + t_rope]
                sin = sin_full[off : off + t_rope]
            else:
                cos = cos_full[:t_rope]
                sin = sin_full[:t_rope]
            batch["rope_cos"] = cos
            batch["rope_sin"] = sin
            if (not c.is_hierarchical) and c.pos_mode == "byte_offset_3_1":
                if pos_2d is None:
                    pos_2d = np.broadcast_to(np.arange(l_dim, dtype=np.int32)[None, :], (b, l_dim)).copy()
                batch["pos_ids"] = pos_2d
        if use_embedding_segments:
            off, pos = ag.prepare_embedding_segments(inp, int(c.vocab_size))
            batch["embed_offsets"] = off
            batch["embed_pos"] = pos
        if c.depth_mode == "random_depth" and int(c.loop_depth) >= 2:
            r = int(c.loop_depth)
            ds = np.zeros((r,), dtype=np.float32)
            if step_depth_k is not None:
                kk = int(step_depth_k)
                if not (1 <= kk <= r):
                    raise ValueError(f"step_depth_k ({kk}) must be in [1, {r}]")
                ds[kk - 1] = 1.0
            elif depth_rng is not None and training:
                kk = int(depth_rng.integers(c.effective_random_depth_min, c.effective_random_depth_max + 1))
                ds[kk - 1] = 1.0
            else:
                ds[r - 1] = 1.0
            batch["depth_select"] = ds
        if c.depth_mode == "ouro_deep_sup" and c.ouro_deep_sup_mode == "two_step" and int(c.loop_depth) >= 2:
            r = int(c.loop_depth)
            ads = np.zeros((r,), dtype=np.float32)
            if aux_step_depth_k is not None:
                kk = int(aux_step_depth_k)
                if not (1 <= kk <= r):
                    raise ValueError(f"aux_step_depth_k ({kk}) must be in [1, {r}]")
                ads[kk - 1] = 1.0
            elif depth_rng is not None and training:
                kk = int(depth_rng.integers(1, r))  # sample intermediate step in {1..r-1}
                ads[kk - 1] = 1.0
            else:
                ads[max(0, (r // 2) - 1)] = 1.0
            batch["aux_depth_select"] = ads
        if c.is_hierarchical and float(c.byte_skip_dropout_prob) > 0.0:
            p_drop = float(c.byte_skip_dropout_prob)
            if training:
                rng_bs = (
                    byte_skip_rng
                    if byte_skip_rng is not None
                    else np.random.default_rng(int(c.byte_skip_dropout_seed))
                )
                keep = (rng_bs.random((b * l_dim, 1)) >= p_drop).astype(np.float32)
                batch["byte_skip_mask"] = keep * np.float32(1.0 / (1.0 - p_drop))
            else:
                batch["byte_skip_mask"] = np.ones((b * l_dim, 1), dtype=np.float32)
        return batch

    # ------------------------------------------------------------------
    # Traced Core (Prelude -> Recurrent Core x r -> Coda) + Depth Routing
    # ------------------------------------------------------------------

    def _run_main_core_var(
        self,
        x_3d: ag.Var,
        *,
        params: dict[str, ag.Var],
        doc_id: ag.Var | None,
        rope_cos: ag.Var | None,
        rope_sin: ag.Var | None,
        chunk_starts: ag.Var | None,
        chunk_ends: ag.Var | None,
        p_chunk: ag.Var | None,
        target_ratio: float,
        aux: dict[str, ag.Var],
        depth_select: ag.Var | None = None,
        aux_depth_select: ag.Var | None = None,
        return_ouro_branches: bool = False,
        return_2d: bool = False,
    ) -> Any:
        c = self.cfg
        if x_3d.ndim == 2:
            if doc_id is not None:
                b_dim, s_dim = int(doc_id.shape[0]), int(doc_id.shape[1])
            else:
                s_dim = int(c.main_seq_len)
                b_dim = int(x_3d.shape[0]) // s_dim
            d_dim = int(x_3d.shape[1])
            m_rows = b_dim * s_dim
            x_2d = x_3d
        else:
            b_dim, s_dim, d_dim = (int(v) for v in x_3d.shape)
            m_rows = b_dim * s_dim
            x_2d = ag.reshape(x_3d, (m_rows, d_dim))

        # 1. Optional Prelude layers (RQ3a)
        n_pre = int(c.num_prelude_layers)
        n_core = int(c.num_core_layers)
        n_coda = int(c.num_coda_layers)
        r = int(c.loop_depth)
        eff_depth = n_pre + r * n_core + n_coda
        pre_sched = c.prelude_rope_schedule()
        for i in range(n_pre):
            use_mx = c.core_block_uses_mxfp8(i, eff_depth)
            if c.checkpoint_core:
                with ag.region(f"pre_l{i}", recompute=True):
                    x_2d = _smol_block_2d(
                        x_2d,
                        cfg=c,
                        b_dim=b_dim,
                        s_dim=s_dim,
                        use_rope=pre_sched[i],
                        params=params,
                        layer_prefix=f"pre_l{i}_",
                        rope_cos=rope_cos,
                        rope_sin=rope_sin,
                        doc_id=doc_id,
                        use_mxfp8=use_mx,
                    )
            else:
                x_2d = _smol_block_2d(
                    x_2d,
                    cfg=c,
                    b_dim=b_dim,
                    s_dim=s_dim,
                    use_rope=pre_sched[i],
                    params=params,
                    layer_prefix=f"pre_l{i}_",
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    doc_id=doc_id,
                    use_mxfp8=use_mx,
                )

        # 2. Recurrent Core (r >= 1) with RQ2 / R109-v3 depth modes, RQ3b TBPTT & RQ3c injection
        bptt_k = c.effective_bptt_steps
        detach_after = r - bptt_k
        core_sched = c.core_rope_schedule()

        def _core_pass(h_in: ag.Var, *, loop_step_idx: int) -> ag.Var:
            cur = h_in
            base_eff = n_pre + int(loop_step_idx) * n_core
            for li in range(n_core):
                cur = _smol_block_2d(
                    cur,
                    cfg=c,
                    b_dim=b_dim,
                    s_dim=s_dim,
                    use_rope=core_sched[li],
                    params=params,
                    layer_prefix=f"core_l{li}_",
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    doc_id=doc_id,
                    use_mxfp8=c.core_block_uses_mxfp8(base_eff + li, eff_depth),
                )
            return cur

        # Precompute spatial-surprise depth weights (strictly causal OR quarantined legacy)
        ent_weights_3d: ag.Var | None = None
        if c.depth_mode == "causal_pchunk_depth" and r >= 2:
            if chunk_starts is not None and doc_id is not None and p_chunk is not None:
                ent_weights_3d = causal_pchunk_depth_weights(
                    chunk_starts,
                    doc_id,
                    p_chunk,
                    target_ratio=target_ratio,
                    loop_depth=r,
                    train_loop_depth=c.effective_train_loop_depth,
                    temp=c.entropy_temp,
                    p_weight=c.causal_depth_p_weight,
                    len_weight=c.causal_depth_len_weight,
                )
            else:
                r_tr_denom = float(max(1, int(c.effective_train_loop_depth) - 1))
                u = np.arange(r, dtype=np.float64) / r_tr_denom
                lg = -((u - 0.5) ** 2) / float(c.entropy_temp)
                lg -= np.max(lg)
                ex = np.exp(lg)
                w_fb = (ex / np.sum(ex)).tolist()
                ent_weights_3d = _const_exit_probs(x_2d, w_fb, b_dim=b_dim, s_dim=s_dim)
        elif c.depth_mode in ("entropy_coupled", "entropy_coupled_v2") and r >= 2:
            if chunk_starts is not None and chunk_ends is not None and doc_id is not None and p_chunk is not None:
                if c.depth_mode == "entropy_coupled_v2":
                    ent_weights_3d = entropy_coupled_v2_depth_weights(
                        chunk_starts,
                        chunk_ends,
                        doc_id,
                        p_chunk,
                        target_ratio=target_ratio,
                        loop_depth=r,
                        train_loop_depth=c.effective_train_loop_depth,
                        temp=c.entropy_temp,
                        z_scale=c.entropy_z_scale,
                    )
                else:
                    ent_weights_3d = entropy_coupled_depth_weights(
                        chunk_starts,
                        chunk_ends,
                        doc_id,
                        p_chunk,
                        target_ratio=target_ratio,
                        loop_depth=r,
                        temp=c.entropy_temp,
                    )
            else:
                if c.depth_mode == "entropy_coupled_v2":
                    r_tr_denom = float(max(1, int(c.effective_train_loop_depth) - 1))
                    u = np.arange(r, dtype=np.float64) / r_tr_denom
                    u_center = 0.5
                else:
                    u = np.linspace(0.0, 1.0, r, dtype=np.float64)
                    u_center = 0.75
                lg = -((u - u_center) ** 2) / float(c.entropy_temp)
                lg -= np.max(lg)
                ex = np.exp(lg)
                w_fb = (ex / np.sum(ex)).tolist()
                ent_weights_3d = _const_exit_probs(x_2d, w_fb, b_dim=b_dim, s_dim=s_dim)

        # Precompute strictly causal Ouro router features ONCE when enabled
        p_feat: ag.Var | None = None
        len_feat: ag.Var | None = None
        if (
            r >= 2
            and c.has_ouro_causal_router_feats
            and chunk_starts is not None
            and doc_id is not None
            and p_chunk is not None
        ):
            p_feat, len_feat = _causal_router_feats(
                chunk_starts,
                doc_id,
                p_chunk,
                target_ratio=target_ratio,
            )

        fixed_prior_w = c.fixed_prior_weights(r) if (c.depth_mode == "fixed_prior" and r >= 2) else ()
        ouro_prior_w = c.ouro_prior_weights(r) if (c.depth_mode in ("ouro", "ouro_deep_sup") and r >= 2) else ()

        h_pre = x_2d
        h_pre_active = h_pre
        h_cur = x_2d
        accum_h: ag.Var | None = None
        accum_aux_h: ag.Var | None = None
        survival: ag.Var | None = None
        ouro_probs: list[ag.Var] = []
        ouro_h_steps: list[ag.Var] = []
        step_deltas_list: list[ag.Var] = []
        mor_loss_terms: list[ag.Var] = []

        emit_loop_telemetry = c.is_looped

        for step_idx in range(r):
            h_prev = h_cur
            # Input injection (RQ3c)
            if c.has_input_injection:
                if c.injection_mode == "loopformer":
                    mixed = _loopformer_mix(
                        h_cur,
                        h_pre_active,
                        params["core_step_alpha"],
                        params["core_step_beta"],
                        step_idx=step_idx,
                    )
                    step_in = ag.rms_norm(mixed, params["core_adapt_norm"], eps=c.rms_norm_eps)
                else:
                    ha = h_cur if c.inject_alpha == 1.0 else ag.scale(h_cur, float(c.inject_alpha))
                    hb = h_pre_active if c.inject_beta == 1.0 else ag.scale(h_pre_active, float(c.inject_beta))
                    step_in = ag.rms_norm(ag.add(ha, hb), params["core_adapt_norm"], eps=c.rms_norm_eps)
            else:
                step_in = h_cur

            if c.use_step_embed:
                step_in = _add_step_embed(step_in, params["core_step_embed"], step_idx=step_idx)

            if c.checkpoint_core:
                with ag.region(f"core_loop_{step_idx}", recompute=True):
                    h_cur = _core_pass(step_in, loop_step_idx=step_idx)
            else:
                h_cur = _core_pass(step_in, loop_step_idx=step_idx)

            if emit_loop_telemetry:
                step_deltas_list.append(_step_delta_l2(h_cur, h_prev, doc_id))

            # RQ2 / R109-v3 Depth Aggregation
            if r >= 2 and c.depth_mode in ("ouro", "ouro_deep_sup"):
                w_gate = params["core_exit_gate_w"]
                b_gate = params["core_exit_gate_b"]
                if step_idx < r - 1:
                    z_k = _row_dot_bias(h_cur, w_gate, b_gate)
                    if p_feat is not None and len_feat is not None:
                        z_rf = _affine_2feats(
                            p_feat,
                            len_feat,
                            params["core_exit_gate_wp"],
                            params["core_exit_gate_wl"],
                        )
                        z_k = ag.add(z_k, z_rf)
                    q_k = ag.sigmoid(z_k)
                    one_minus_q_k = ag.sigmoid(ag.neg(z_k))
                    if survival is None:
                        p_k = q_k
                        survival = one_minus_q_k
                    else:
                        p_k = ag.mul(survival, q_k)
                        survival = ag.mul(survival, one_minus_q_k)
                else:
                    assert survival is not None
                    p_k = survival
                ouro_probs.append(p_k)
                ouro_h_steps.append(h_cur)
                if c.depth_mode == "ouro" or c.ouro_deep_sup_mode == "two_step" or (not return_ouro_branches):
                    contrib = _row_scale_2d(h_cur, p_k, b_dim=b_dim, s_dim=s_dim)
                    accum_h = contrib if accum_h is None else ag.add(accum_h, contrib)
                if c.depth_mode == "ouro_deep_sup" and c.ouro_deep_sup_mode == "two_step" and aux_depth_select is not None:
                    aux_c = _scale_by_vec_idx(h_cur, aux_depth_select, step_idx)
                    accum_aux_h = aux_c if accum_aux_h is None else ag.add(accum_aux_h, aux_c)
                if c.mor_loss_weight > 0.0:
                    mor_loss_terms.append(
                        _kl_term_1step(p_k, doc_id, prior_prob=ouro_prior_w[step_idx], weight=c.mor_loss_weight)
                    )
            elif r >= 2 and c.depth_mode == "random_depth":
                if depth_select is not None:
                    contrib = _scale_by_vec_idx(h_cur, depth_select, step_idx)
                    accum_h = contrib if accum_h is None else ag.add(accum_h, contrib)
            elif r >= 2 and c.depth_mode == "fixed_prior":
                contrib = ag.scale(h_cur, float(fixed_prior_w[step_idx]))
                accum_h = contrib if accum_h is None else ag.add(accum_h, contrib)
            elif r >= 2 and c.depth_mode in ("causal_pchunk_depth", "entropy_coupled", "entropy_coupled_v2"):
                assert ent_weights_3d is not None
                w_k = _extract_col_f32(ent_weights_3d, step_idx)
                contrib = _row_scale_2d(h_cur, w_k, b_dim=b_dim, s_dim=s_dim)
                accum_h = contrib if accum_h is None else ag.add(accum_h, contrib)

            # RQ3b Truncated BPTT via ag.stop_gradient after step (r - bptt_k - 1)
            if detach_after > 0 and (step_idx + 1) == detach_after:
                h_cur = ag.stop_gradient(h_cur)
                if c.detach_prelude:
                    h_pre_active = ag.stop_gradient(h_pre)
                if accum_h is not None:
                    accum_h = ag.stop_gradient(accum_h)
                if accum_aux_h is not None:
                    accum_aux_h = ag.stop_gradient(accum_aux_h)
                if survival is not None:
                    survival = ag.stop_gradient(survival)

        out_2d = accum_h if (accum_h is not None and r >= 2) else h_cur

        # Assemble mor_loss and exit_probs / step_deltas telemetry
        if mor_loss_terms:
            mor_loss = mor_loss_terms[0]
            for term in mor_loss_terms[1:]:
                mor_loss = ag.add(mor_loss, term)
        else:
            mor_loss = _zero_scalar(out_2d, name="mor_loss")

        if emit_loop_telemetry:
            if r == 1:
                aux["exit_probs"] = _const_exit_probs(out_2d, (1.0,), b_dim=b_dim, s_dim=s_dim)
            elif c.depth_mode in ("ouro", "ouro_deep_sup"):
                aux["exit_probs"] = _pack_cols_to_3d(ouro_probs, b_dim=b_dim, s_dim=s_dim)
            elif c.depth_mode == "random_depth":
                if depth_select is not None:
                    aux["exit_probs"] = _bcast_1d_to_3d(depth_select, b_dim=b_dim, s_dim=s_dim)
                else:
                    one_hot = [0.0] * (r - 1) + [1.0]
                    aux["exit_probs"] = _const_exit_probs(out_2d, one_hot, b_dim=b_dim, s_dim=s_dim)
            elif c.depth_mode == "fixed_prior":
                aux["exit_probs"] = _const_exit_probs(out_2d, fixed_prior_w, b_dim=b_dim, s_dim=s_dim)
            elif c.depth_mode in ("causal_pchunk_depth", "entropy_coupled", "entropy_coupled_v2"):
                assert ent_weights_3d is not None
                aux["exit_probs"] = ent_weights_3d
            else:
                one_hot = [0.0] * (r - 1) + [1.0]
                aux["exit_probs"] = _const_exit_probs(out_2d, one_hot, b_dim=b_dim, s_dim=s_dim)
            aux["step_deltas"] = _pack_scalars_to_1d(step_deltas_list)

        # 3. Optional Coda layers (RQ3a) + core_final_norm
        coda_sched = c.coda_rope_schedule()

        def _apply_coda_and_norm(h_in_2d: ag.Var) -> ag.Var:
            cur = h_in_2d
            coda_base = n_pre + r * n_core
            for i in range(n_coda):
                use_mx = c.core_block_uses_mxfp8(coda_base + i, eff_depth)
                if c.checkpoint_core:
                    with ag.region(f"coda_l{i}", recompute=True):
                        cur = _smol_block_2d(
                            cur,
                            cfg=c,
                            b_dim=b_dim,
                            s_dim=s_dim,
                            use_rope=coda_sched[i],
                            params=params,
                            layer_prefix=f"coda_l{i}_",
                            rope_cos=rope_cos,
                            rope_sin=rope_sin,
                            doc_id=doc_id,
                            use_mxfp8=use_mx,
                        )
                else:
                    cur = _smol_block_2d(
                        cur,
                        cfg=c,
                        b_dim=b_dim,
                        s_dim=s_dim,
                        use_rope=coda_sched[i],
                        params=params,
                        layer_prefix=f"coda_l{i}_",
                        rope_cos=rope_cos,
                        rope_sin=rope_sin,
                        doc_id=doc_id,
                        use_mxfp8=use_mx,
                    )
            if c.is_hierarchical and c.add_main_final_norm:
                if c.core_norm_after_slice:
                    d_cfn = int(c.stages[-1].d_model)
                    if int(cur.shape[-1]) > d_cfn:
                        cur = ag.slice_channels(cur, d_cfn)
                cur = ag.rms_norm(cur, params["core_final_norm"], eps=c.rms_norm_eps)
            return cur

        def _format_out(h_in_2d: ag.Var) -> ag.Var:
            res = _apply_coda_and_norm(h_in_2d)
            return res if return_2d else ag.reshape(res, (b_dim, s_dim, int(res.shape[-1])))

        if return_ouro_branches and c.depth_mode == "ouro_deep_sup" and r >= 2:
            if c.ouro_deep_sup_mode == "full":
                br_h = [_format_out(hk) for hk in ouro_h_steps]
                br_p = [ag.reshape(pk, (b_dim, s_dim, 1)) for pk in ouro_probs]
                return br_h, br_p, mor_loss
            # two_step mode: [blended, aux_step]
            h_aux_2d = accum_aux_h if accum_aux_h is not None else ouro_h_steps[max(0, (r // 2) - 1)]
            br_h = [_format_out(out_2d), _format_out(h_aux_2d)]
            return br_h, [], mor_loss

        final_out = _format_out(out_2d)
        return final_out, mor_loss

    # ------------------------------------------------------------------
    # Traced Recursive H-Net Stages + Loss Function
    # ------------------------------------------------------------------

    def _forward_stage_var(
        self,
        stage_idx: int,
        x: ag.Var,
        doc_id: ag.Var,
        params: dict[str, ag.Var],
        rope_cos_in: ag.Var | None,
        rope_sin_in: ag.Var | None,
        ratio_losses: list[ag.Var],
        aux: dict[str, ag.Var],
        mor_box: list[ag.Var],
        prev_byte_starts: ag.Var | None = None,
        *,
        depth_select: ag.Var | None = None,
        aux_depth_select: ag.Var | None = None,
        byte_skip_mask: ag.Var | None = None,
        return_ouro_branches: bool = False,
    ) -> Any:
        c = self.cfg
        st_cfg = self._stage_cfgs[stage_idx]
        si = st_cfg.stage_idx
        b_dim, l_dim = int(doc_id.shape[0]), int(doc_id.shape[1])
        d_dim = int(st_cfg.d_model)
        keep_2d = bool(c.keep_residual_2d)

        h = x
        if keep_2d and h.ndim == 3:
            h = ag.reshape(h, (b_dim * l_dim, d_dim))
        elif (not keep_2d) and h.ndim == 2:
            h = ag.reshape(h, (b_dim, l_dim, d_dim))

        for li in range(st_cfg.num_encoder_layers):
            h = mamba2_block_forward(
                h,
                params,
                st_cfg.mamba2,
                prefix=f"s{si}_enc{li}_",
                doc_id=doc_id,
                split_dt_proj=bool(c.split_dt_proj),
                reset_ssd_on_doc=bool(c.reset_ssd_on_doc),
                keep_residual_2d=keep_2d,
                use_mxfp8_byte_proj=c.stage_encoder_layer_uses_mxfp8(stage_idx, li),
            )
        if st_cfg.add_encoder_final_norm:
            h_enc_2d = h if h.ndim == 2 else ag.reshape(h, (b_dim * l_dim, d_dim))
            h = ag.rms_norm(h_enc_2d, params[f"s{si}_enc_final_norm"], eps=st_cfg.rms_norm_eps)
            if not keep_2d:
                h = ag.reshape(h, (b_dim, l_dim, d_dim))

        h_3d = ag.reshape(h, (b_dim, l_dim, d_dim)) if h.ndim == 2 else h
        routing = RoutingModule.route_forward(h_3d, doc_id, params, st_cfg, prefix=f"s{si}_router_")
        ratio_losses.append(routing.ratio_loss)

        aux[f"s{si}_b_mask"] = routing.b_mask_i32
        aux[f"s{si}_p_eff"] = ag.stop_gradient(routing.p_eff)
        aux[f"s{si}_chunk_counts"] = routing.chunk_counts
        aux[f"s{si}_chunk_starts"] = routing.chunk_starts
        aux[f"s{si}_chunk_ends"] = routing.chunk_ends
        aux[f"s{si}_chunk_doc_id"] = routing.chunk_doc_id
        aux[f"s{si}_raw_b_sum"] = _raw_boundary_sum(routing.b_mask_i32)

        byte_starts = (
            routing.chunk_starts
            if prev_byte_starts is None
            else compose_byte_offsets(prev_byte_starts, routing.chunk_starts)
        )

        x_next, p_chunk, chunk_doc_id = ChunkLayer.forward(
            h_3d, routing, st_cfg, params=params, prefix=f"s{si}_chunk_"
        )

        # Outer byte-skip dropout regularization (stage 0 only; 100% causal per-position mask)
        h_skip_3d = h_3d
        if stage_idx == 0 and byte_skip_mask is not None:
            h_2d_for_skip = h if h.ndim == 2 else ag.reshape(h_3d, (b_dim * l_dim, d_dim))
            h_skip_3d = ag.reshape(_row_scale_2d(h_2d_for_skip, byte_skip_mask, b_dim=b_dim, s_dim=l_dim), (b_dim, l_dim, d_dim))

        res_scale = c.effective_residual_bypass_scale

        def _decode_one_branch(z_m: ag.Var) -> ag.Var:
            hd = DeChunkLayer.forward(
                z_m,
                h_skip_3d,
                p_chunk,
                routing,
                params,
                st_cfg,
                prefix=f"s{si}_dechunk_",
                ste_mode=c.ste_mode,
                residual_scale=res_scale,
            )
            if keep_2d and hd.ndim == 3:
                hd = ag.reshape(hd, (b_dim * l_dim, d_dim))
            for li in range(st_cfg.num_decoder_layers):
                hd = mamba2_block_forward(
                    hd,
                    params,
                    st_cfg.mamba2,
                    prefix=f"s{si}_dec{li}_",
                    doc_id=doc_id,
                    split_dt_proj=bool(c.split_dt_proj),
                    reset_ssd_on_doc=bool(c.reset_ssd_on_doc),
                    keep_residual_2d=keep_2d,
                    use_mxfp8_byte_proj=c.stage_decoder_layer_uses_mxfp8(stage_idx, li),
                )
            # Keep stage-0 output 2-D so dec_last->final_norm triggers fuse_add_rms_norm!
            # Inner stages (> 0) return 3-D [B, L_stage, D_stage] to outer DeChunkLayer.
            if stage_idx > 0 and hd.ndim == 2:
                hd = ag.reshape(hd, (b_dim, l_dim, d_dim))
            return hd

        is_ouro_multi = bool(return_ouro_branches and c.depth_mode == "ouro_deep_sup" and int(c.loop_depth) >= 2)

        if stage_idx + 1 < len(self._stage_cfgs):
            inner_out = self._forward_stage_var(
                stage_idx + 1,
                x_next,
                chunk_doc_id,
                params,
                rope_cos_in,
                rope_sin_in,
                ratio_losses,
                aux,
                mor_box,
                prev_byte_starts=byte_starts,
                depth_select=depth_select,
                aux_depth_select=aux_depth_select,
                byte_skip_mask=None,
                return_ouro_branches=is_ouro_multi,
            )
            if is_ouro_multi:
                z_list, p_list = inner_out
                h_dec_list = [_decode_one_branch(zm) for zm in z_list]
                p_up_list = [
                    ag.segment_broadcast(
                        pk,
                        routing.chunk_idx,
                        routing.chunk_starts,
                        routing.chunk_ends,
                        chunk_counts=routing.chunk_counts,
                    )
                    for pk in p_list
                ]
                return h_dec_list, p_up_list
            z_main = inner_out
        else:
            if c.any_uses_rope():
                if c.pos_mode == "byte_offset_3_1":
                    assert rope_cos_in is not None and rope_sin_in is not None
                    cos_c, sin_c = gather_rope_by_pos(rope_cos_in, rope_sin_in, byte_starts)
                else:
                    cos_c, sin_c = rope_cos_in, rope_sin_in
            else:
                cos_c, sin_c = None, None

            core_res = self._run_main_core_var(
                x_next,
                params=params,
                doc_id=chunk_doc_id,
                rope_cos=cos_c,
                rope_sin=sin_c,
                chunk_starts=routing.chunk_starts,
                chunk_ends=routing.chunk_ends,
                p_chunk=p_chunk,
                target_ratio=float(st_cfg.target_ratio),
                aux=aux,
                depth_select=depth_select,
                aux_depth_select=aux_depth_select,
                return_ouro_branches=is_ouro_multi,
            )
            if is_ouro_multi:
                z_list, p_list, mor_loss = core_res
                mor_box.append(mor_loss)
                h_dec_list = [_decode_one_branch(zm) for zm in z_list]
                p_up_list = [
                    ag.segment_broadcast(
                        pk,
                        routing.chunk_idx,
                        routing.chunk_starts,
                        routing.chunk_ends,
                        chunk_counts=routing.chunk_counts,
                    )
                    for pk in p_list
                ]
                return h_dec_list, p_up_list
            z_main, mor_loss = core_res
            mor_box.append(mor_loss)

        return _decode_one_branch(z_main)

    def make_loss_fn(
        self,
        *,
        batch_size: int | None = None,
        dtype: str | None = None,
        ignore_index: int = -100,
        use_embedding_segments: bool = False,
        return_aux: bool = True,
    ) -> Callable[..., ag.Var | tuple[ag.Var, dict[str, ag.Var]]]:
        """Build a native Phase 0 ``ag.Trainer`` / ``ag.value_and_grad`` loss function."""
        c = self.cfg
        b_dim = int(c.batch_size if batch_size is None else batch_size)
        l_dim = int(c.seq_len)
        ign = int(ignore_index)
        param_keys = tuple(self.param_specs(dtype=dtype).keys())
        has_rope = c.any_uses_rope()
        is_ouro_ds = bool(c.depth_mode == "ouro_deep_sup" and int(c.loop_depth) >= 2)
        keep_2d = bool(c.keep_residual_2d)

        def _compute_ouro_ds_lm_loss(
            h_list: list[ag.Var],
            p_byte_list: list[ag.Var],
            *,
            d_out: int,
            final_norm_w: ag.Var,
            lm_w: ag.Var,
            target_ids: ag.Var,
            aux_dict: dict[str, ag.Var],
        ) -> ag.Var:
            if c.ouro_deep_sup_mode == "full":
                terms: list[ag.Var] = []
                for hk, pk_b in zip(h_list, p_byte_list, strict=True):
                    hk_2d = hk if hk.ndim == 2 else ag.reshape(hk, (b_dim * l_dim, d_out))
                    hf_k = ag.rms_norm(hk_2d, final_norm_w, eps=c.rms_norm_eps)
                    logp_k = ag.linear_logprobs(hf_k, lm_w, target_ids, ignore_index=ign)
                    pb_flat = ag.reshape(pk_b, (b_dim * l_dim,))
                    terms.append(_weighted_nll_1step(logp_k, pb_flat, target_ids, ignore_index=ign))
                lm_l = terms[0]
                for t_v in terms[1:]:
                    lm_l = ag.add(lm_l, t_v)
                return lm_l
            # two_step mode: h_list = [h_blended, h_aux]
            h0 = h_list[0] if h_list[0].ndim == 2 else ag.reshape(h_list[0], (b_dim * l_dim, d_out))
            h1 = h_list[1] if h_list[1].ndim == 2 else ag.reshape(h_list[1], (b_dim * l_dim, d_out))
            hf0 = ag.rms_norm(h0, final_norm_w, eps=c.rms_norm_eps)
            hf1 = ag.rms_norm(h1, final_norm_w, eps=c.rms_norm_eps)
            loss_main = ag.linear_cross_entropy(hf0, lm_w, target_ids, ignore_index=ign, z_loss=float(c.z_loss_coeff))
            loss_aux = ag.linear_cross_entropy(hf1, lm_w, target_ids, ignore_index=ign, z_loss=0.0)
            aux_dict["lm_loss_main"] = ag.stop_gradient(loss_main)
            aux_dict["lm_loss_aux"] = ag.stop_gradient(loss_aux)
            w_aux = float(c.ouro_deep_sup_aux_weight)
            if w_aux > 0.0:
                return ag.add(loss_main, ag.scale(loss_aux, w_aux))
            return loss_main

        def loss_fn(**kwargs: ag.Var) -> ag.Var | tuple[ag.Var, dict[str, ag.Var]]:
            params = {k: kwargs[k] for k in param_keys}
            aux: dict[str, ag.Var] = {}
            rope_cos = kwargs["rope_cos"] if has_rope else None
            rope_sin = kwargs["rope_sin"] if has_rope else None
            emb_off = kwargs["embed_offsets"] if use_embedding_segments else None
            emb_pos = kwargs["embed_pos"] if use_embedding_segments else None
            depth_sel = kwargs.get("depth_select")
            aux_depth_sel = kwargs.get("aux_depth_select")
            bs_mask = kwargs.get("byte_skip_mask")

            if c.is_hierarchical:
                d0 = int(c.stages[0].d_model)
                emb = ag.embedding(params["byte_embed"], kwargs["input_ids"], offsets=emb_off, pos=emb_pos)
                x0 = emb if keep_2d else ag.reshape(emb, (b_dim, l_dim, d0))
                ratio_losses: list[ag.Var] = []
                mor_box: list[ag.Var] = []
                stage_out = self._forward_stage_var(
                    0,
                    x0,
                    kwargs["doc_id"],
                    params,
                    rope_cos,
                    rope_sin,
                    ratio_losses,
                    aux,
                    mor_box,
                    depth_select=depth_sel,
                    aux_depth_select=aux_depth_sel,
                    byte_skip_mask=bs_mask,
                    return_ouro_branches=is_ouro_ds,
                )
                lm_w = params["byte_embed"] if c.tie_word_embeddings else params["lm_head"]
                if is_ouro_ds:
                    h_list, p_byte_list = stage_out
                    lm_loss = _compute_ouro_ds_lm_loss(
                        h_list,
                        p_byte_list,
                        d_out=d0,
                        final_norm_w=params["final_norm"],
                        lm_w=lm_w,
                        target_ids=kwargs["target_ids"],
                        aux_dict=aux,
                    )
                else:
                    h_out = stage_out
                    h_out_2d = h_out if h_out.ndim == 2 else ag.reshape(h_out, (b_dim * l_dim, d0))
                    h_final = ag.rms_norm(h_out_2d, params["final_norm"], eps=c.rms_norm_eps)
                    lm_loss = ag.linear_cross_entropy(
                        h_final, lm_w, kwargs["target_ids"], ignore_index=ign, z_loss=float(c.z_loss_coeff)
                    )
                ratio_loss = ratio_losses[0]
                for rl in ratio_losses[1:]:
                    ratio_loss = ag.add(ratio_loss, rl)
                mor_loss = mor_box[0]
                total_loss = ag.add(lm_loss, ratio_loss)
                if c.has_ouro_gate and c.loop_depth >= 2 and c.mor_loss_weight > 0.0:
                    total_loss = ag.add(total_loss, mor_loss)
            else:
                d = int(c.hidden_size)
                emb = ag.embedding(params["embed_weight"], kwargs["input_ids"], offsets=emb_off, pos=emb_pos)
                x0 = emb if keep_2d else ag.reshape(emb, (b_dim, l_dim, d))
                if has_rope and c.pos_mode == "byte_offset_3_1":
                    assert rope_cos is not None and rope_sin is not None
                    cos_c, sin_c = gather_rope_by_pos(rope_cos, rope_sin, kwargs["pos_ids"])
                else:
                    cos_c, sin_c = rope_cos, rope_sin
                core_res = self._run_main_core_var(
                    x0,
                    params=params,
                    doc_id=kwargs.get("doc_id"),
                    rope_cos=cos_c,
                    rope_sin=sin_c,
                    chunk_starts=None,
                    chunk_ends=None,
                    p_chunk=None,
                    target_ratio=1.0,
                    aux=aux,
                    depth_select=depth_sel,
                    aux_depth_select=aux_depth_sel,
                    return_ouro_branches=is_ouro_ds,
                    return_2d=keep_2d,
                )
                lm_w = params["embed_weight"] if c.tie_word_embeddings else params["lm_head_weight"]
                if is_ouro_ds:
                    h_list, p_list, mor_loss = core_res
                    lm_loss = _compute_ouro_ds_lm_loss(
                        h_list,
                        p_list,
                        d_out=d,
                        final_norm_w=params["final_norm"],
                        lm_w=lm_w,
                        target_ids=kwargs["target_ids"],
                        aux_dict=aux,
                    )
                else:
                    h_core, mor_loss = core_res
                    h_core_2d = h_core if h_core.ndim == 2 else ag.reshape(h_core, (b_dim * l_dim, d))
                    h_final = ag.rms_norm(h_core_2d, params["final_norm"], eps=c.rms_norm_eps)
                    lm_loss = ag.linear_cross_entropy(
                        h_final, lm_w, kwargs["target_ids"], ignore_index=ign, z_loss=float(c.z_loss_coeff)
                    )
                ratio_loss = _zero_scalar(lm_loss, name="ratio_loss")
                total_loss = (
                    ag.add(lm_loss, mor_loss)
                    if (c.has_ouro_gate and c.loop_depth >= 2 and c.mor_loss_weight > 0.0)
                    else lm_loss
                )

            if not return_aux:
                return total_loss

            # Canonical top-level telemetry ordering
            ordered_aux: dict[str, ag.Var] = {
                "lm_loss": ag.stop_gradient(lm_loss),
                "ratio_loss": ag.stop_gradient(ratio_loss),
                "mor_loss": ag.stop_gradient(mor_loss),
            }
            ordered_aux.update(aux)
            return total_loss, ordered_aux

        return loss_fn

    def build_step(
        self,
        *,
        batch_size: int | None = None,
        dtype: str | None = None,
        ignore_index: int = -100,
        use_embedding_segments: bool = False,
        return_aux: bool = True,
        optimize: bool = True,
    ) -> ag.AutogradStep:
        """Trace and pack a static ``ag.AutogradStep`` (``StepGraph`` + ``SlabPlan``)."""
        b_dim = int(self.cfg.batch_size if batch_size is None else batch_size)
        p_specs = self.param_specs(dtype=dtype)
        b_specs = self.batch_specs(batch_size=b_dim, use_embedding_segments=use_embedding_segments)
        all_specs = {**b_specs, **p_specs}
        arg_names = list(all_specs.keys())
        p_set = set(p_specs.keys())
        argnums = tuple(idx for idx, nm in enumerate(arg_names) if nm in p_set)
        loss_fn = self.make_loss_fn(
            batch_size=b_dim,
            dtype=dtype,
            ignore_index=ignore_index,
            use_embedding_segments=use_embedding_segments,
            return_aux=return_aux,
        )

        def _pos_fn(*args: ag.Var) -> ag.Var | tuple[ag.Var, dict[str, ag.Var]]:
            return loss_fn(**dict(zip(arg_names, args, strict=True)))

        return ag.value_and_grad(
            _pos_fn,
            specs=all_specs,
            argnums=argnums,
            name=f"lhns_{self.cfg.name}",
            optimize=optimize,
        )

    def make_lr_schedule(self) -> Callable[[int], float]:
        """Construct the configured Phase 0 ``ag.wsd_lr`` or ``ag.cosine_lr`` schedule."""
        c = self.cfg
        if c.lr_schedule == "wsd":
            return lambda step: float(
                ag.wsd_lr(
                    step,
                    warmup_steps=int(c.warmup_steps),
                    total_steps=int(c.total_steps),
                    max_lr=float(c.peak_lr),
                    min_lr=float(c.min_lr),
                    decay_fraction=float(c.wsd_decay_fraction),
                    decay_style=str(c.wsd_decay_style),
                )
            )
        return lambda step: float(
            ag.cosine_lr(
                step,
                warmup_steps=int(c.warmup_steps),
                total_steps=int(c.total_steps),
                max_lr=float(c.peak_lr),
                min_lr=float(c.min_lr),
            )
        )

    def make_trainer(
        self,
        *,
        params: dict[str, Any] | None = None,
        batch_size: int | None = None,
        device: str = "cpu",
        dtype: str | None = None,
        ignore_index: int = -100,
        use_embedding_segments: bool | None = None,
        return_aux: bool = True,
        micro_steps: int | None = None,
        optimizer: str | Any | None = None,
        optimizer_kwargs: dict[str, Any] | None = None,
        master_weights: bool | None = None,
        stochastic_rounding: bool | None = None,
        allow_unused_params: bool | None = None,
        seed: int = 0,
        name: str | None = None,
    ) -> ag.Trainer:
        """Build a native Phase 0 ``ag.Trainer`` with ``ag.wsd_lr``, per-stage LR/WD & aux outputs."""
        c = self.cfg
        b_dim = int(c.batch_size if batch_size is None else batch_size)
        eff_dt = c.dtype if dtype is None else str(dtype)
        eff_opt = c.optimizer_mode if optimizer is None else optimizer
        eff_micro = int(c.micro_steps if micro_steps is None else micro_steps)
        eff_emb_seg = (device == "cuda") if use_embedding_segments is None else bool(use_embedding_segments)
        is_str_opt = isinstance(eff_opt, str)
        use_sr = (eff_opt == "adamw_sr") if (is_str_opt and stochastic_rounding is None) else bool(stochastic_rounding or False)
        use_mw = (not use_sr) if master_weights is None else bool(master_weights)
        trainer_opt: Any = "adamw" if is_str_opt else eff_opt

        # Allow unused params when TBPTT detaches prelude/early scalars or eval overrides r_test != r_train
        auto_unused = bool(c.is_truncated_bptt or (c.train_loop_depth is not None and c.loop_depth != c.train_loop_depth))
        eff_allow_unused = auto_unused if allow_unused_params is None else bool(allow_unused_params)

        if params is None:
            init_np = self.init_params(seed=int(seed))
            if device == "cuda":
                p_specs = self.param_specs(dtype=eff_dt)
                p_dict: dict[str, Any] = params_to_cuda(init_np, p_specs)
            else:
                p_dict = init_np
        else:
            p_dict = params

        loss_fn = self.make_loss_fn(
            batch_size=b_dim,
            dtype=eff_dt,
            ignore_index=ignore_index,
            use_embedding_segments=eff_emb_seg,
            return_aux=return_aux,
        )
        b_specs = self.batch_specs(batch_size=b_dim, use_embedding_segments=eff_emb_seg)
        return ag.Trainer(
            loss_fn,
            params=p_dict,
            batch_specs=b_specs,
            lr=float(c.peak_lr),
            betas=(float(c.adam_beta1), float(c.adam_beta2)),
            eps=float(c.adam_eps),
            weight_decay=float(c.weight_decay),
            param_lr_scales=(self.param_lr_scales() if is_str_opt else None),
            param_wd_scales=(self.param_wd_scales() if is_str_opt else None),
            max_grad_norm=float(c.max_grad_norm),
            master_weights=use_mw,
            stochastic_rounding=use_sr,
            optimizer=trainer_opt,
            optimizer_kwargs=optimizer_kwargs,
            lr_schedule=self.make_lr_schedule(),
            micro_steps=eff_micro,
            device=device,
            allow_unused_params=eff_allow_unused,
            name=(f"trainer_{c.name}" if name is None else name),
        )

    def build_eval_model_with_depth(
        self,
        r_test: int,
        *,
        include_z_loss: bool = False,
    ) -> LoopedHNetSmolModel:
        """Instantiate an eval model at arbitrary ``r_test`` sharing 100% identical trained params."""
        return LoopedHNetSmolModel(self.cfg.with_eval_loop_depth(int(r_test), include_z_loss=include_z_loss))

    # ------------------------------------------------------------------
    # Independent Pure-NumPy Exact Float64 Oracle
    # ------------------------------------------------------------------

    def _run_main_core_f64(
        self,
        x_3d: np.ndarray,
        *,
        params: Mapping[str, np.ndarray],
        doc_id: np.ndarray | None,
        rope_cos: np.ndarray | None,
        rope_sin: np.ndarray | None,
        chunk_starts: np.ndarray | None,
        chunk_ends: np.ndarray | None,
        p_chunk: np.ndarray | None,
        target_ratio: float,
        depth_select: np.ndarray | None = None,
        aux_depth_select: np.ndarray | None = None,
        return_ouro_branches: bool = False,
        layer_rms_out: list[float] | None = None,
    ) -> Any:
        c = self.cfg
        b_dim, s_dim, d_dim = x_3d.shape
        m_rows = b_dim * s_dim
        eps = float(c.rms_norm_eps)
        x_2d = x_3d.reshape(m_rows, d_dim).copy()

        n_pre = int(c.num_prelude_layers)
        n_core = int(c.num_core_layers)
        n_coda = int(c.num_coda_layers)
        r = int(c.loop_depth)
        eff_depth = n_pre + r * n_core + n_coda
        valid_flat_rms = (
            (np.asarray(doc_id, dtype=np.int32).reshape(m_rows) >= 0)
            if doc_id is not None
            else np.ones((m_rows,), dtype=bool)
        )

        def _rec_rms(h_mat: np.ndarray) -> None:
            if layer_rms_out is None:
                return
            if np.any(valid_flat_rms):
                layer_rms_out.append(float(np.sqrt(np.mean(h_mat[valid_flat_rms] ** 2))))
            else:
                layer_rms_out.append(0.0)

        pre_sched = c.prelude_rope_schedule()
        for i in range(n_pre):
            x_2d = _smol_block_f64(
                x_2d,
                cfg=c,
                b_dim=b_dim,
                s_dim=s_dim,
                use_rope=pre_sched[i],
                params=params,
                layer_prefix=f"pre_l{i}_",
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                doc_id=doc_id,
                use_mxfp8=c.core_block_uses_mxfp8(i, eff_depth),
            )
            _rec_rms(x_2d)

        core_sched = c.core_rope_schedule()
        h_pre = x_2d.copy()
        h_cur = x_2d.copy()
        accum_h = np.zeros_like(h_cur)
        accum_aux_h = np.zeros_like(h_cur)
        survival = np.ones((m_rows, 1), dtype=np.float64)

        ds_vec: np.ndarray | None = None
        if c.depth_mode == "random_depth" and r >= 2:
            if depth_select is not None:
                ds_vec = np.asarray(depth_select, dtype=np.float64).reshape(r)
            else:
                ds_vec = np.zeros((r,), dtype=np.float64)
                ds_vec[r - 1] = 1.0

        ads_vec: np.ndarray | None = None
        if c.depth_mode == "ouro_deep_sup" and c.ouro_deep_sup_mode == "two_step" and r >= 2:
            if aux_depth_select is not None:
                ads_vec = np.asarray(aux_depth_select, dtype=np.float64).reshape(r)
            else:
                ads_vec = np.zeros((r,), dtype=np.float64)
                ads_vec[max(0, (r // 2) - 1)] = 1.0

        ent_w: np.ndarray | None = None
        if c.depth_mode == "causal_pchunk_depth" and r >= 2:
            if chunk_starts is not None and doc_id is not None and p_chunk is not None:
                ent_w = causal_pchunk_depth_weights_numpy(
                    chunk_starts,
                    doc_id,
                    p_chunk,
                    target_ratio=target_ratio,
                    loop_depth=r,
                    train_loop_depth=c.effective_train_loop_depth,
                    temp=c.entropy_temp,
                    p_weight=c.causal_depth_p_weight,
                    len_weight=c.causal_depth_len_weight,
                )
            else:
                r_tr_denom = float(max(1, int(c.effective_train_loop_depth) - 1))
                u = np.arange(r, dtype=np.float64) / r_tr_denom
                lg = -((u - 0.5) ** 2) / float(c.entropy_temp)
                lg -= np.max(lg)
                ex = np.exp(lg)
                ent_w = np.broadcast_to((ex / np.sum(ex))[None, None, :], (b_dim, s_dim, r)).copy()
        elif c.depth_mode in ("entropy_coupled", "entropy_coupled_v2") and r >= 2:
            if chunk_starts is not None and chunk_ends is not None and doc_id is not None and p_chunk is not None:
                if c.depth_mode == "entropy_coupled_v2":
                    ent_w = entropy_coupled_v2_depth_weights_numpy(
                        chunk_starts,
                        chunk_ends,
                        doc_id,
                        p_chunk,
                        target_ratio=target_ratio,
                        loop_depth=r,
                        train_loop_depth=c.effective_train_loop_depth,
                        temp=c.entropy_temp,
                        z_scale=c.entropy_z_scale,
                    )
                else:
                    ent_w = entropy_coupled_depth_weights_numpy(
                        chunk_starts,
                        chunk_ends,
                        doc_id,
                        p_chunk,
                        target_ratio=target_ratio,
                        loop_depth=r,
                        temp=c.entropy_temp,
                    )
            else:
                if c.depth_mode == "entropy_coupled_v2":
                    r_tr_denom = float(max(1, int(c.effective_train_loop_depth) - 1))
                    u = np.arange(r, dtype=np.float64) / r_tr_denom
                    u_center = 0.5
                else:
                    u = np.linspace(0.0, 1.0, r, dtype=np.float64)
                    u_center = 0.75
                lg = -((u - u_center) ** 2) / float(c.entropy_temp)
                lg -= np.max(lg)
                ex = np.exp(lg)
                ent_w = np.broadcast_to((ex / np.sum(ex))[None, None, :], (b_dim, s_dim, r)).copy()

        pf_np: np.ndarray | None = None
        lf_np: np.ndarray | None = None
        if (
            r >= 2
            and c.has_ouro_causal_router_feats
            and chunk_starts is not None
            and doc_id is not None
            and p_chunk is not None
        ):
            pf_np, lf_np = _causal_router_feats_numpy(chunk_starts, doc_id, p_chunk, target_ratio=target_ratio)

        fp_w = c.fixed_prior_weights(r) if (c.depth_mode == "fixed_prior" and r >= 2) else ()
        ouro_pi = c.ouro_prior_weights(r) if (c.depth_mode in ("ouro", "ouro_deep_sup") and r >= 2) else ()
        ouro_probs: list[np.ndarray] = []
        ouro_h_steps: list[np.ndarray] = []
        step_deltas: list[float] = []
        mor_loss = 0.0
        valid_flat = (
            (np.asarray(doc_id, dtype=np.int32).reshape(m_rows) >= 0)
            if doc_id is not None
            else np.ones((m_rows,), dtype=bool)
        )
        n_valid = float(np.sum(valid_flat))

        for step_idx in range(r):
            h_prev = h_cur
            if c.has_input_injection:
                if c.injection_mode == "loopformer":
                    sa = np.asarray(params["core_step_alpha"], dtype=np.float64)
                    sb = np.asarray(params["core_step_beta"], dtype=np.float64)
                    k_eff = min(step_idx, sa.size - 1)
                    mixed = sa[k_eff] * h_cur + sb[k_eff] * h_pre
                else:
                    mixed = float(c.inject_alpha) * h_cur + float(c.inject_beta) * h_pre
                step_in = _rms_norm_f64(mixed, np.asarray(params["core_adapt_norm"], dtype=np.float64), eps)
            else:
                step_in = h_cur

            if c.use_step_embed:
                se = np.asarray(params["core_step_embed"], dtype=np.float64)
                k_eff = min(step_idx, se.shape[0] - 1)
                step_in = step_in + se[k_eff][None, :]

            cur = step_in
            base_eff = n_pre + step_idx * n_core
            for li in range(n_core):
                cur = _smol_block_f64(
                    cur,
                    cfg=c,
                    b_dim=b_dim,
                    s_dim=s_dim,
                    use_rope=core_sched[li],
                    params=params,
                    layer_prefix=f"core_l{li}_",
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    doc_id=doc_id,
                    use_mxfp8=c.core_block_uses_mxfp8(base_eff + li, eff_depth),
                )
                _rec_rms(cur)
            h_cur = cur

            if c.is_looped:
                norms = np.sqrt(np.sum((h_cur - h_prev) ** 2, axis=-1))
                step_deltas.append(float(np.mean(norms[valid_flat])) if np.any(valid_flat) else 0.0)

            if r >= 2 and c.depth_mode in ("ouro", "ouro_deep_sup"):
                if step_idx < r - 1:
                    wg = np.asarray(params["core_exit_gate_w"], dtype=np.float64)
                    bg = float(np.asarray(params["core_exit_gate_b"], dtype=np.float64).reshape(-1)[0])
                    z_k = (h_cur @ wg + bg).reshape(m_rows, 1)
                    if pf_np is not None and lf_np is not None:
                        wp = float(np.asarray(params["core_exit_gate_wp"], dtype=np.float64).reshape(-1)[0])
                        wl = float(np.asarray(params["core_exit_gate_wl"], dtype=np.float64).reshape(-1)[0])
                        z_k = z_k + (wp * pf_np + wl * lf_np).reshape(m_rows, 1)
                    q_k = _sigmoid_f64(z_k)
                    p_k = survival * q_k
                    survival = survival * _sigmoid_f64(-z_k)
                else:
                    p_k = survival.copy()
                ouro_probs.append(p_k)
                ouro_h_steps.append(h_cur.copy())
                accum_h = accum_h + h_cur * p_k
                if ads_vec is not None:
                    accum_aux_h = accum_aux_h + h_cur * float(ads_vec[step_idx])
                if c.mor_loss_weight > 0.0 and n_valid > 0.0:
                    pf = p_k.reshape(m_rows)
                    log_pi = math.log(max(ouro_pi[step_idx], 1e-12))
                    mor_loss += float(c.mor_loss_weight) * float(
                        np.sum(np.where(valid_flat, pf * (np.log(pf + 1e-6) - log_pi), 0.0)) / n_valid
                    )
            elif r >= 2 and c.depth_mode == "random_depth":
                assert ds_vec is not None
                accum_h = accum_h + h_cur * float(ds_vec[step_idx])
            elif r >= 2 and c.depth_mode == "fixed_prior":
                accum_h = accum_h + h_cur * float(fp_w[step_idx])
            elif r >= 2 and c.depth_mode in ("causal_pchunk_depth", "entropy_coupled", "entropy_coupled_v2"):
                assert ent_w is not None
                accum_h = accum_h + h_cur * ent_w[:, :, step_idx].reshape(m_rows, 1)

        out_2d = (
            accum_h
            if (
                r >= 2
                and c.depth_mode
                in ("ouro", "ouro_deep_sup", "random_depth", "fixed_prior", "causal_pchunk_depth", "entropy_coupled", "entropy_coupled_v2")
            )
            else h_cur
        )

        exit_probs_np: np.ndarray | None = None
        deltas_np: np.ndarray | None = None
        if c.is_looped:
            if r == 1:
                exit_probs_np = np.ones((b_dim, s_dim, 1), dtype=np.float64)
            elif c.depth_mode in ("ouro", "ouro_deep_sup"):
                exit_probs_np = np.concatenate(ouro_probs, axis=-1).reshape(b_dim, s_dim, r)
            elif c.depth_mode == "random_depth":
                assert ds_vec is not None
                exit_probs_np = np.broadcast_to(ds_vec[None, None, :], (b_dim, s_dim, r)).copy()
            elif c.depth_mode == "fixed_prior":
                exit_probs_np = np.broadcast_to(np.asarray(fp_w, dtype=np.float64)[None, None, :], (b_dim, s_dim, r)).copy()
            elif c.depth_mode in ("causal_pchunk_depth", "entropy_coupled", "entropy_coupled_v2"):
                assert ent_w is not None
                exit_probs_np = ent_w.copy()
            else:
                oh = np.zeros((b_dim, s_dim, r), dtype=np.float64)
                oh[:, :, -1] = 1.0
                exit_probs_np = oh
            deltas_np = np.asarray(step_deltas, dtype=np.float64)

        coda_sched = c.coda_rope_schedule()

        def _apply_coda_norm_f64(h_in: np.ndarray, *, record_coda_rms: bool = True) -> np.ndarray:
            cur_o = h_in.copy()
            coda_base = n_pre + r * n_core
            for i in range(n_coda):
                cur_o = _smol_block_f64(
                    cur_o,
                    cfg=c,
                    b_dim=b_dim,
                    s_dim=s_dim,
                    use_rope=coda_sched[i],
                    params=params,
                    layer_prefix=f"coda_l{i}_",
                    rope_cos=rope_cos,
                    rope_sin=rope_sin,
                    doc_id=doc_id,
                    use_mxfp8=c.core_block_uses_mxfp8(coda_base + i, eff_depth),
                )
                if record_coda_rms:
                    _rec_rms(cur_o)
            if c.is_hierarchical and c.add_main_final_norm:
                if c.core_norm_after_slice:
                    d_cfn = int(c.stages[-1].d_model)
                    cur_o = cur_o[:, :d_cfn]
                cur_o = _rms_norm_f64(cur_o, np.asarray(params["core_final_norm"], dtype=np.float64), eps)
            return cur_o.reshape(b_dim, s_dim, cur_o.shape[-1])

        if return_ouro_branches and c.depth_mode == "ouro_deep_sup" and r >= 2:
            if c.ouro_deep_sup_mode == "full":
                br_h = [_apply_coda_norm_f64(hk, record_coda_rms=(k == len(ouro_h_steps) - 1)) for k, hk in enumerate(ouro_h_steps)]
                br_p = [pk.reshape(b_dim, s_dim, 1) for pk in ouro_probs]
                return br_h, br_p, mor_loss, exit_probs_np, deltas_np
            br_h = [_apply_coda_norm_f64(out_2d, record_coda_rms=True), _apply_coda_norm_f64(accum_aux_h, record_coda_rms=False)]
            return br_h, [], mor_loss, exit_probs_np, deltas_np

        return _apply_coda_norm_f64(out_2d), mor_loss, exit_probs_np, deltas_np

    def _forward_stage_f64(
        self,
        stage_idx: int,
        x: np.ndarray,
        doc_id: np.ndarray,
        params: Mapping[str, np.ndarray],
        rope_cos_in: np.ndarray | None,
        rope_sin_in: np.ndarray | None,
        stage_diags: list[dict[str, Any]],
        core_info: dict[str, Any],
        prev_byte_starts: np.ndarray | None = None,
        *,
        depth_select: np.ndarray | None = None,
        aux_depth_select: np.ndarray | None = None,
        byte_skip_mask: np.ndarray | None = None,
        return_ouro_branches: bool = False,
        layer_rms_out: list[float] | None = None,
    ) -> Any:
        c = self.cfg
        st_cfg = self._stage_cfgs[stage_idx]
        si = st_cfg.stage_idx
        h = np.asarray(x, dtype=np.float64)
        for li in range(st_cfg.num_encoder_layers):
            h = mamba2_block_prefill_numpy(
                h,
                params,
                st_cfg.mamba2,
                prefix=f"s{si}_enc{li}_",
                doc_id=doc_id,
                split_dt_proj=bool(c.split_dt_proj),
                reset_ssd_on_doc=bool(c.reset_ssd_on_doc),
                use_mxfp8_byte_proj=(
                    bool(c.use_mxfp8_byte_proj)
                    or (c.dtype == "bfloat16" and c.stage_encoder_layer_uses_mxfp8(stage_idx, li))
                ),
            )
            assert isinstance(h, np.ndarray)
        if st_cfg.add_encoder_final_norm:
            b_enc, l_enc, d_enc = h.shape
            h = _rms_norm_f64(
                h.reshape(b_enc * l_enc, d_enc),
                np.asarray(params[f"s{si}_enc_final_norm"], dtype=np.float64),
                float(st_cfg.rms_norm_eps),
            ).reshape(b_enc, l_enc, d_enc)

        r_np = RoutingModule.route_forward_numpy(h, doc_id, params, st_cfg, prefix=f"s{si}_router_")
        x_next, p_chunk, chunk_doc_id = ChunkLayer.forward_numpy(
            h, r_np, st_cfg, params=params, prefix=f"s{si}_chunk_"
        )

        b_dim = doc_id.shape[0]
        if prev_byte_starts is None:
            byte_starts = r_np["chunk_starts"]
        else:
            m0 = prev_byte_starts.shape[1]
            s1 = r_np["chunk_starts"]
            byte_starts = np.full_like(s1, -1)
            for bi in range(b_dim):
                v = s1[bi] >= 0
                if np.any(v):
                    byte_starts[bi, v] = prev_byte_starts[bi, np.clip(s1[bi, v], 0, m0 - 1)]

        stage_diags.append(
            {
                "stage_idx": si,
                "b_mask": r_np["b_mask_i32"],
                "p_eff": r_np["p_eff"],
                "chunk_counts": r_np["chunk_counts"],
                "chunk_starts": r_np["chunk_starts"],
                "chunk_ends": r_np["chunk_ends"],
                "chunk_doc_id": chunk_doc_id,
                "raw_b_sum": np.sum(r_np["b_mask_i32"], axis=1, dtype=np.float64),
                "ratio_loss": float(r_np["ratio_loss_info"]["loss"]),
            }
        )

        h_skip = h
        if stage_idx == 0 and byte_skip_mask is not None:
            h_skip = h * np.asarray(byte_skip_mask, dtype=np.float64).reshape(h.shape[0], h.shape[1], 1)

        res_scale = c.effective_residual_bypass_scale

        def _decode_branch_f64(z_m: np.ndarray) -> np.ndarray:
            hd = DeChunkLayer.forward_numpy(
                z_m,
                h_skip,
                p_chunk,
                r_np,
                params,
                st_cfg,
                prefix=f"s{si}_dechunk_",
                ste_mode=c.ste_mode,
                residual_scale=res_scale,
            )
            for li in range(st_cfg.num_decoder_layers):
                hd = mamba2_block_prefill_numpy(
                    hd,
                    params,
                    st_cfg.mamba2,
                    prefix=f"s{si}_dec{li}_",
                    doc_id=doc_id,
                    split_dt_proj=bool(c.split_dt_proj),
                    reset_ssd_on_doc=bool(c.reset_ssd_on_doc),
                    use_mxfp8_byte_proj=(
                        bool(c.use_mxfp8_byte_proj)
                        or (c.dtype == "bfloat16" and c.stage_decoder_layer_uses_mxfp8(stage_idx, li))
                    ),
                )
                assert isinstance(hd, np.ndarray)
            return hd

        is_ouro_multi = bool(return_ouro_branches and c.depth_mode == "ouro_deep_sup" and int(c.loop_depth) >= 2)

        if stage_idx + 1 < len(self._stage_cfgs):
            inner_res = self._forward_stage_f64(
                stage_idx + 1,
                x_next,
                chunk_doc_id,
                params,
                rope_cos_in,
                rope_sin_in,
                stage_diags,
                core_info,
                prev_byte_starts=byte_starts,
                depth_select=depth_select,
                aux_depth_select=aux_depth_select,
                byte_skip_mask=None,
                return_ouro_branches=is_ouro_multi,
                layer_rms_out=layer_rms_out,
            )
            if is_ouro_multi:
                z_list, p_list = inner_res
                h_dec_list = [_decode_branch_f64(zm) for zm in z_list]
                p_up_list = [segment_broadcast_numpy(pk, r_np["chunk_idx"]) for pk in p_list]
                return h_dec_list, p_up_list
            z_main = inner_res
        else:
            if c.any_uses_rope():
                assert rope_cos_in is not None and rope_sin_in is not None
                if c.pos_mode == "byte_offset_3_1":
                    idx = np.clip(byte_starts.reshape(-1), 0, rope_cos_in.shape[0] - 1)
                    cos_c = rope_cos_in[idx]
                    sin_c = rope_sin_in[idx]
                else:
                    cos_c, sin_c = rope_cos_in, rope_sin_in
            else:
                cos_c, sin_c = None, None
            core_res = self._run_main_core_f64(
                x_next,
                params=params,
                doc_id=chunk_doc_id,
                rope_cos=cos_c,
                rope_sin=sin_c,
                chunk_starts=r_np["chunk_starts"],
                chunk_ends=r_np["chunk_ends"],
                p_chunk=p_chunk,
                target_ratio=float(st_cfg.target_ratio),
                depth_select=depth_select,
                aux_depth_select=aux_depth_select,
                return_ouro_branches=is_ouro_multi,
                layer_rms_out=layer_rms_out,
            )
            if is_ouro_multi:
                z_list, p_list, mor_l, ep_np, dl_np = core_res
                core_info["mor_loss"] = mor_l
                core_info["exit_probs"] = ep_np
                core_info["step_deltas"] = dl_np
                h_dec_list = [_decode_branch_f64(zm) for zm in z_list]
                p_up_list = [segment_broadcast_numpy(pk, r_np["chunk_idx"]) for pk in p_list]
                return h_dec_list, p_up_list
            z_main, mor_l, ep_np, dl_np = core_res
            core_info["mor_loss"] = mor_l
            core_info["exit_probs"] = ep_np
            core_info["step_deltas"] = dl_np

        return _decode_branch_f64(z_main)

    def forward_ref_f64(
        self,
        params: Mapping[str, np.ndarray],
        input_ids: np.ndarray,
        *,
        doc_id: np.ndarray | None = None,
        pos_ids: np.ndarray | None = None,
        rope_cos: np.ndarray | None = None,
        rope_sin: np.ndarray | None = None,
        target_ids: np.ndarray | None = None,
        ignore_index: int = -100,
        depth_select: np.ndarray | None = None,
        aux_depth_select: np.ndarray | None = None,
        byte_skip_mask: np.ndarray | None = None,
        layer_rms_out: list[float] | None = None,
    ) -> dict[str, Any]:
        """Exact pure-NumPy ``float64`` oracle matching all 6 variants, RQ2/RQ3 & R109-v3 modes."""
        c = self.cfg
        inp = np.asarray(input_ids, dtype=np.int64)
        l_dim = int(c.seq_len)
        if inp.ndim == 1:
            b_dim = inp.size // l_dim
            inp_2d = inp.reshape(b_dim, l_dim)
        else:
            b_dim, l_dim = inp.shape
            inp_2d = inp

        doc = (
            np.zeros((b_dim, l_dim), dtype=np.int32)
            if doc_id is None
            else np.asarray(doc_id, dtype=np.int32).reshape(b_dim, l_dim)
        )
        if c.any_uses_rope():
            if rope_cos is None or rope_sin is None:
                rc, rs = ag.rope_cos_sin(self._rope_table_len(), int(c.head_dim), theta=float(c.rope_theta))
                cos64 = rc.astype(np.float64)
                sin64 = rs.astype(np.float64)
            else:
                cos64 = np.asarray(rope_cos, dtype=np.float64)
                sin64 = np.asarray(rope_sin, dtype=np.float64)
        else:
            cos64, sin64 = None, None

        stage_diags: list[dict[str, Any]] = []
        core_info: dict[str, Any] = {"mor_loss": 0.0, "exit_probs": None, "step_deltas": None}
        is_ouro_ds = bool(c.depth_mode == "ouro_deep_sup" and int(c.loop_depth) >= 2)
        fn_w = np.asarray(params["final_norm"], dtype=np.float64)

        if c.is_hierarchical:
            d_out = int(c.stages[0].d_model)
            emb_w = np.asarray(params["byte_embed"], dtype=np.float64)
            x0 = emb_w[inp_2d.reshape(b_dim * l_dim)].reshape(b_dim, l_dim, d_out)
            stage_res = self._forward_stage_f64(
                0,
                x0,
                doc,
                params,
                cos64,
                sin64,
                stage_diags,
                core_info,
                depth_select=depth_select,
                aux_depth_select=aux_depth_select,
                byte_skip_mask=byte_skip_mask,
                return_ouro_branches=is_ouro_ds,
                layer_rms_out=layer_rms_out,
            )
            lm_w = emb_w if c.tie_word_embeddings else np.asarray(params["lm_head"], dtype=np.float64)
            ratio_loss = sum(float(sd["ratio_loss"]) for sd in stage_diags)
        else:
            d_out = int(c.hidden_size)
            emb_w = np.asarray(params["embed_weight"], dtype=np.float64)
            x0 = emb_w[inp_2d.reshape(b_dim * l_dim)].reshape(b_dim, l_dim, d_out)
            if c.any_uses_rope() and c.pos_mode == "byte_offset_3_1":
                assert cos64 is not None and sin64 is not None
                p2 = (
                    np.broadcast_to(np.arange(l_dim, dtype=np.int32)[None, :], (b_dim, l_dim))
                    if pos_ids is None
                    else np.asarray(pos_ids, dtype=np.int32).reshape(b_dim, l_dim)
                )
                idx = np.clip(p2.reshape(-1), 0, cos64.shape[0] - 1)
                cos_eff, sin_eff = cos64[idx], sin64[idx]
            else:
                cos_eff, sin_eff = cos64, sin64
            core_res = self._run_main_core_f64(
                x0,
                params=params,
                doc_id=(doc if c.use_dynamic_doc_mask else None),
                rope_cos=cos_eff,
                rope_sin=sin_eff,
                chunk_starts=None,
                chunk_ends=None,
                p_chunk=None,
                target_ratio=1.0,
                depth_select=depth_select,
                aux_depth_select=aux_depth_select,
                return_ouro_branches=is_ouro_ds,
                layer_rms_out=layer_rms_out,
            )
            if is_ouro_ds:
                h_list_c, p_list_c, mor_l, ep_np, dl_np = core_res
                stage_res = (h_list_c, p_list_c)
            else:
                h_core, mor_l, ep_np, dl_np = core_res
                stage_res = h_core
            core_info["mor_loss"] = mor_l
            core_info["exit_probs"] = ep_np
            core_info["step_deltas"] = dl_np
            lm_w = emb_w if c.tie_word_embeddings else np.asarray(params["lm_head_weight"], dtype=np.float64)
            ratio_loss = 0.0

        mor_loss = float(core_info["mor_loss"])

        if is_ouro_ds:
            h_list, p_byte_list = stage_res
            step_logits = [
                (_rms_norm_f64(hk.reshape(b_dim * l_dim, d_out), fn_w, float(c.rms_norm_eps)) @ lm_w.T).reshape(
                    b_dim, l_dim, int(c.vocab_size)
                )
                for hk in h_list
            ]
            if c.ouro_deep_sup_mode == "full":
                p_bytes_2d = [pk.reshape(b_dim, l_dim) for pk in p_byte_list]
                logits = np.zeros_like(step_logits[0])
                for lg_k, pb_k in zip(step_logits, p_bytes_2d, strict=True):
                    logits = logits + pb_k[:, :, None] * lg_k
                out: dict[str, Any] = {
                    "logits": logits,
                    "step_logits": step_logits,
                    "p_k_byte": p_bytes_2d,
                    "stages": stage_diags,
                    "ratio_loss": ratio_loss,
                    "mor_loss": mor_loss,
                    "exit_probs": core_info["exit_probs"],
                    "step_deltas": core_info["step_deltas"],
                }
                if target_ids is not None:
                    tgt = np.asarray(target_ids, dtype=np.int64).reshape(b_dim * l_dim)
                    valid = tgt != int(ignore_index)
                    step_ces: list[float] = []
                    ce_total = 0.0
                    if np.any(valid):
                        tg_v = tgt[valid]
                        ar = np.arange(tg_v.size)
                        for lg_k, pb_k in zip(step_logits, p_bytes_2d, strict=True):
                            lg_v = lg_k.reshape(b_dim * l_dim, int(c.vocab_size))[valid]
                            mx = np.max(lg_v, axis=-1, keepdims=True)
                            lse = mx[:, 0] + np.log(np.sum(np.exp(lg_v - mx), axis=-1))
                            nll_k = lse - lg_v[ar, tg_v]
                            step_ces.append(float(np.mean(nll_k)))
                            pb_v = pb_k.reshape(b_dim * l_dim)[valid]
                            ce_total += float(np.mean(pb_v * nll_k))
                    else:
                        step_ces = [0.0] * len(step_logits)
                    out["step_ce"] = step_ces
                    out["ce_loss"] = ce_total
                    out["z_loss"] = 0.0
                    out["lm_loss"] = ce_total
                    out["loss"] = ce_total + ratio_loss + (mor_loss if c.mor_loss_weight > 0.0 else 0.0)
                    if c.is_byte_level:
                        out["bpb"] = ce_total / math.log(2.0)
                return out

            # two_step mode
            logits = step_logits[0]
            out = {
                "logits": logits,
                "aux_logits": step_logits[1],
                "stages": stage_diags,
                "ratio_loss": ratio_loss,
                "mor_loss": mor_loss,
                "exit_probs": core_info["exit_probs"],
                "step_deltas": core_info["step_deltas"],
            }
            if target_ids is not None:
                tgt = np.asarray(target_ids, dtype=np.int64).reshape(b_dim * l_dim)
                valid = tgt != int(ignore_index)
                if np.any(valid):
                    tg_v = tgt[valid]
                    ar = np.arange(tg_v.size)
                    lg0 = step_logits[0].reshape(b_dim * l_dim, int(c.vocab_size))[valid]
                    mx0 = np.max(lg0, axis=-1, keepdims=True)
                    lse0 = mx0[:, 0] + np.log(np.sum(np.exp(lg0 - mx0), axis=-1))
                    ce0 = float(np.mean(lse0 - lg0[ar, tg_v]))
                    zl0 = float(c.z_loss_coeff) * float(np.mean(lse0 * lse0))
                    lg1 = step_logits[1].reshape(b_dim * l_dim, int(c.vocab_size))[valid]
                    mx1 = np.max(lg1, axis=-1, keepdims=True)
                    lse1 = mx1[:, 0] + np.log(np.sum(np.exp(lg1 - mx1), axis=-1))
                    ce1 = float(np.mean(lse1 - lg1[ar, tg_v]))
                else:
                    ce0, zl0, ce1 = 0.0, 0.0, 0.0
                lm_main = ce0 + zl0
                lm_loss = lm_main + float(c.ouro_deep_sup_aux_weight) * ce1
                out["ce_loss"] = ce0
                out["z_loss"] = zl0
                out["lm_loss_main"] = lm_main
                out["lm_loss_aux"] = ce1
                out["lm_loss"] = lm_loss
                out["loss"] = lm_loss + ratio_loss + (mor_loss if c.mor_loss_weight > 0.0 else 0.0)
                if c.is_byte_level:
                    out["bpb"] = ce0 / math.log(2.0)
            return out

        h_out_single = stage_res
        h_final = _rms_norm_f64(
            h_out_single.reshape(b_dim * l_dim, d_out),
            fn_w,
            float(c.rms_norm_eps),
        )
        logits_2d = h_final @ lm_w.T
        logits = logits_2d.reshape(b_dim, l_dim, int(c.vocab_size))

        out = {
            "logits": logits,
            "stages": stage_diags,
            "ratio_loss": ratio_loss,
            "mor_loss": mor_loss,
            "exit_probs": core_info["exit_probs"],
            "step_deltas": core_info["step_deltas"],
        }
        if target_ids is not None:
            tgt = np.asarray(target_ids, dtype=np.int64).reshape(b_dim * l_dim)
            valid = tgt != int(ignore_index)
            if np.any(valid):
                lg_v = logits_2d[valid]
                tg_v = tgt[valid]
                mx = np.max(lg_v, axis=-1, keepdims=True)
                lse = mx[:, 0] + np.log(np.sum(np.exp(lg_v - mx), axis=-1))
                ce = float(np.mean(lse - lg_v[np.arange(tg_v.size), tg_v]))
                zl = float(c.z_loss_coeff) * float(np.mean(lse * lse))
            else:
                ce, zl = 0.0, 0.0
            lm_loss = ce + zl
            total_loss = lm_loss + ratio_loss + (mor_loss if (c.has_ouro_gate and c.loop_depth >= 2 and c.mor_loss_weight > 0.0) else 0.0)
            out["ce_loss"] = ce
            out["z_loss"] = zl
            out["lm_loss"] = lm_loss
            out["loss"] = total_loss
            if c.is_byte_level:
                out["bpb"] = ce / math.log(2.0)
        return out

    # ------------------------------------------------------------------
    # $0.00 CPU Static-Slab VRAM Planner
    # ------------------------------------------------------------------

    def plan_vram(
        self,
        *,
        batch_size: int = 1,
        device: str = "b200",
        dtype: str | None = None,
        optimizer: str = "adamw",
        max_grad_norm: float | None = 1.0,
        micro_steps: int = 1,
        world_size: int = 1,
    ) -> dict[str, Any]:
        """Run ``$0.00`` CPU static-slab VRAM planning via ``ag.Trainer.plan_memory``."""
        eff_dt = self.cfg.dtype if dtype is None else str(dtype)
        use_sr = optimizer == "adamw_sr"
        use_mw = not use_sr
        p_specs = self.param_specs(dtype=eff_dt)
        b_specs = self.batch_specs(batch_size=batch_size, use_embedding_segments=True)
        loss_fn = self.make_loss_fn(batch_size=batch_size, dtype=eff_dt, use_embedding_segments=True, return_aux=False)
        return ag.Trainer.plan_memory(
            loss_fn,
            param_specs=p_specs,
            batch_specs=b_specs,
            device=device,
            optimizer="adamw",
            master_weights=use_mw,
            stochastic_rounding=use_sr,
            param_lr_scales=self.param_lr_scales(),
            param_wd_scales=self.param_wd_scales(),
            max_grad_norm=max_grad_norm,
            micro_steps=micro_steps,
            world_size=world_size,
            name=f"plan_{self.cfg.name}_{optimizer}",
        )


def plan_vram_3b_matrix(
    *,
    variants: Sequence[str] = VARIANTS,
    optimizers: Sequence[str] = ("adamw", "adamw_sr"),
    device: str = "b200",
    batch_size: int = 1,
) -> list[dict[str, Any]]:
    """Run ``$0.00`` CPU ``ag.Trainer.plan_memory`` across the 36L-equiv ``smollm3_3b_plan`` matrix."""
    rows: list[dict[str, Any]] = []
    for variant in variants:
        cfg = get_preset(variant, "smollm3_3b_plan")
        model = LoopedHNetSmolModel(cfg)
        pb = cfg.param_count_breakdown()
        fb = cfg.flops_per_byte()
        for opt in optimizers:
            plan = model.plan_vram(batch_size=batch_size, device=device, dtype="bfloat16", optimizer=opt)
            rows.append(
                {
                    "label": f"{cfg.name}_{opt}",
                    "variant": variant,
                    "optimizer": opt,
                    "device": device,
                    "seq_len": cfg.seq_len,
                    "main_seq_len": cfg.main_seq_len,
                    "loop_depth": cfg.loop_depth,
                    "effective_transformer_depth": cfg.effective_transformer_depth,
                    "unique_params": pb["total"],
                    "embedding_params": pb["embedding"],
                    "stage_params": pb["byte_stages"],
                    "mflops_per_byte": round(fb["mflops_per_byte"], 2),
                    "params_gb": round(int(plan["params_bytes"]) / 1e9, 3),
                    "grads_gb": round(int(plan["grads_bytes"]) / 1e9, 3),
                    "optimizer_gb": round(int(plan["optimizer_state_bytes"]) / 1e9, 3),
                    "slab_peak_gb": round(int(plan["slab_peak_bytes"]) / 1e9, 3),
                    "slab_savings_pct": round(float(plan["slab_savings_pct"]), 2),
                    "total_vram_gb": round(int(plan["total_accounted_bytes"]) / 1e9, 3),
                    "fits": bool(plan.get("fits", True)),
                }
            )
    return rows
