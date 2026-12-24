# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GPU parity, determinism, CUDAGraph+PDL, and Blackwell PTX audit tests for optimized Mamba-2 v3 kernels."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sleek
import sleek.autograd as ag
import sleek.cuda as sc
import sleek_ptx
from sleek.ptx import compile_ptx_to_cubin

HNET_DIR = Path(__file__).resolve().parent.parent
if str(HNET_DIR) not in sys.path:
    sys.path.insert(0, str(HNET_DIR))

import dc  # noqa: E402
import mamba2_block as mb  # noqa: E402
import ptx_helpers as ph  # noqa: E402
from config import HNetMamba2Config  # noqa: E402

AUDIT_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f", "sm_103a", "sm_107f")


def _has_cuda() -> bool:
    try:
        return bool(sc.is_available())
    except Exception:
        return False


def _to_gpu(arr: np.ndarray, *, dtype: Any | None = None) -> Any:
    t = sleek.from_numpy(arr)
    if dtype is not None:
        return t.to(dtype=dtype, device="cuda")
    return t.to(device="cuda")


def _to_f32_np(t: Any) -> np.ndarray:
    cpu = t.to(device="cpu")
    if str(cpu.dtype.name) == "bfloat16":
        cpu = cpu.to(dtype=sleek.float32)
    return np.asarray(cpu.numpy(), dtype=np.float32)


def _bf16_roundtrip_f64(arr: np.ndarray) -> np.ndarray:
    """Round FP32 NumPy array through exact IEEE BF16 RNE and widen to FP64."""
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf_bits = rounded & np.uint32(0xFFFF0000)
    # Preserve NaNs
    is_nan = np.isnan(arr)
    bf_bits = np.where(is_nan, u32 | np.uint32(0x00400000), bf_bits)
    return bf_bits.view(np.float32).astype(np.float64)


def _doc_reset_ref_f64(
    x: np.ndarray,
    dt: np.ndarray,
    a_neg: np.ndarray,
    dt_bias: np.ndarray,
    doc_id: np.ndarray,
    dxm: np.ndarray,
    ddtm: np.ndarray,
    *,
    r_val: float = 50.0,
) -> dict[str, np.ndarray]:
    b_dim, t_dim = doc_id.shape
    is_pad = doc_id < 0
    is_bnd = np.zeros((b_dim, t_dim), dtype=bool)
    if t_dim > 1:
        is_bnd[:, 1:] = doc_id[:, 1:] != doc_id[:, :-1]
    is_rst = is_pad | is_bnd

    u = dt + dt_bias[None, None, :]
    dt_orig = mb._softplus_f64(u)
    sig_u, _ = mb._sigmoid_f64(u)
    gt_min = (-a_neg) > 1e-4
    neg_a = np.maximum(-a_neg, 1e-4)
    dt_rst = r_val / neg_a

    dt_mod = np.where(is_rst[:, :, None], dt_rst[None, None, :], dt_orig)
    scale = np.where(is_pad[:, :, None], 0.0, np.where(is_rst[:, :, None], dt_orig / dt_rst[None, None, :], 1.0))
    x_mod = x * scale[:, :, :, None]

    dx = dxm * scale[:, :, :, None]
    dot = np.sum(dxm * x, axis=-1)
    d_dt_orig = np.where(
        is_pad[:, :, None],
        0.0,
        np.where(is_rst[:, :, None], dot * (neg_a[None, None, :] / r_val), ddtm),
    )
    ddt = d_dt_orig * sig_u
    da_pad = ddtm * (r_val / (neg_a * neg_a))[None, None, :]
    da_bnd = da_pad - dot * (dt_orig / r_val)
    da_all = np.where(is_rst[:, :, None], np.where(is_pad[:, :, None], da_pad, da_bnd), 0.0)
    da = np.where(gt_min, np.sum(da_all, axis=(0, 1)), 0.0)
    db = np.sum(ddt, axis=(0, 1))
    return {"x_mod": x_mod, "dt_mod": dt_mod, "dx": dx, "ddt": ddt, "da": da, "db": db}


def _skip_silu_ref_f64(
    yraw: np.ndarray,
    x: np.ndarray,
    d_skip: np.ndarray,
    z: np.ndarray,
    dy: np.ndarray,
) -> dict[str, np.ndarray]:
    y_pre = yraw + x * d_skip[None, None, :, None]
    sig_z, oms_z = mb._sigmoid_f64(z)
    with np.errstate(invalid="ignore"):
        silu_z = np.where(np.isneginf(z), 0.0, z * sig_z)
    out = y_pre * silu_z
    zc = np.clip(z, -100.0, 100.0)
    dsilu_z = sig_z * (1.0 + zc * oms_z)
    dy_pre = dy * silu_z
    return {
        "out": out,
        "dy_raw": dy_pre,
        "dx": dy_pre * d_skip[None, None, :, None],
        "dD": np.sum(dy_pre * x, axis=(0, 1, 3)),
        "dz": dy * y_pre * dsilu_z,
    }


# ---------------------------------------------------------------------------
# 1. Offline $0.00 CPU PTX Audit (Regs <= 48, 0 B Spills, PDL & Fence PASS)
# ---------------------------------------------------------------------------


def test_all_optimized_m2v3_and_split_ptx_audit_5_blackwell_targets() -> None:
    """Audit every optimized PTX kernel across sm_120a, sm_100f, sm_103f, sm_103a, sm_107f."""
    for tgt in AUDIT_TARGETS:
        emitters: list[tuple[str, str]] = [
            mb.split_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16"),
            mb.split_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=4),
            mb.split_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=1),
            mb.split_channels_2_ptx(tgt, in_dtype="float32", out_dtype="float32"),
            mb.split_channels_2_ptx(tgt, in_dtype="float32", out_dtype="float32", vec=1),
            mb.concat_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16"),
            mb.concat_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=4),
            mb.concat_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=1),
            mb.concat_channels_2_ptx(tgt, in_dtype="float32", out_dtype="float32"),
            mb.concat_channels_2_ptx(tgt, in_dtype="float32", out_dtype="float32", vec=1),
            mb.concat_channels_2_ptx(tgt, in_dtype="float32", out_dtype="bfloat16"),
            mb.concat_channels_2_ptx(tgt, in_dtype="bfloat16", out_dtype="float32"),
            mb._ssd_doc_reset_prep_fwd_ptx(tgt, x_dtype="bfloat16", dt_dtype="bfloat16", vec2=True),
            mb._ssd_doc_reset_prep_fwd_ptx(tgt, x_dtype="bfloat16", dt_dtype="bfloat16", vec2=False),
            mb._ssd_doc_reset_prep_fwd_ptx(tgt, x_dtype="float32", dt_dtype="float32", vec2=True),
            mb._ssd_doc_reset_prep_bwd_elem_ptx(
                tgt, x_dtype="bfloat16", dx_dtype="bfloat16", dt_dtype="bfloat16", ddt_dtype="bfloat16", vec2=True
            ),
            mb._ssd_doc_reset_prep_bwd_elem_ptx(
                tgt, x_dtype="bfloat16", dx_dtype="bfloat16", dt_dtype="bfloat16", ddt_dtype="bfloat16", vec2=False
            ),
            mb._ssd_doc_reset_prep_bwd_elem_ptx(
                tgt, x_dtype="bfloat16", dx_dtype="float32", dt_dtype="bfloat16", ddt_dtype="float32", vec2=True
            ),
            mb._ssd_doc_reset_prep_bwd_elem_ptx(
                tgt, x_dtype="float32", dx_dtype="float32", dt_dtype="float32", ddt_dtype="float32", vec2=True
            ),
            mb._ssd_head_reduce_f32_ptx(tgt),
            mb._ssd_head_reduce2_f32_ptx(tgt),
            mb._ssd_skip_silu_fwd_ptx(tgt, dt="bfloat16", vec2=True),
            mb._ssd_skip_silu_fwd_ptx(tgt, dt="bfloat16", vec2=False),
            mb._ssd_skip_silu_fwd_ptx(tgt, dt="float32", vec2=True),
            mb._ssd_skip_silu_bwd_elem_ptx(tgt, in_dt="bfloat16", g_dt="bfloat16", vec2=True),
            mb._ssd_skip_silu_bwd_elem_ptx(tgt, in_dt="bfloat16", g_dt="bfloat16", vec2=False),
            mb._ssd_skip_silu_bwd_elem_ptx(tgt, in_dt="bfloat16", g_dt="float32", vec2=True),
            mb._ssd_skip_silu_bwd_elem_ptx(tgt, in_dt="float32", g_dt="float32", vec2=True),
            ph.split_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16"),
            ph.split_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=4),
            ph.split_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=1),
            ph.split_channels_3_ptx(tgt, in_dtype="float32", out_dtype="float32"),
            ph.split_channels_3_ptx(tgt, in_dtype="float32", out_dtype="float32", vec=1),
            ph.concat_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16"),
            ph.concat_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=4),
            ph.concat_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="bfloat16", vec=1),
            ph.concat_channels_3_ptx(tgt, in_dtype="float32", out_dtype="float32"),
            ph.concat_channels_3_ptx(tgt, in_dtype="float32", out_dtype="float32", vec=1),
            ph.concat_channels_3_ptx(tgt, in_dtype="float32", out_dtype="bfloat16"),
            ph.concat_channels_3_ptx(tgt, in_dtype="bfloat16", out_dtype="float32"),
        ]
        for kname, ptx in emitters:
            cubin, stats = compile_ptx_to_cubin(ptx, target=tgt, allow_spill=False, lint=True)
            assert len(cubin) > 0
            assert int(stats["stack_bytes"]) == 0, f"{kname} on {tgt} spilled {stats['stack_bytes']} B"
            assert int(stats["spill_stores"]) == 0 and int(stats["spill_loads"]) == 0
            assert int(stats["regs"]) <= 48, f"{kname} on {tgt} used {stats['regs']} regs (>48)"
            pdl = sleek_ptx.pdl_lint_text(ptx)
            assert pdl["verdict"] == "pass", f"{kname} on {tgt} pdl_lint failed: {pdl}"
            fl_errs = [d for d in sleek_ptx.lint_text(ptx) if getattr(d, "severity", "") == "error"]
            assert not fl_errs, f"{kname} on {tgt} fence_lint failed: {fl_errs}"


# ---------------------------------------------------------------------------
# 2. GPU Exact Parity & Determinism Tests vs Float64 Reference
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU not available")
@pytest.mark.parametrize(
    "shape,in_dt,g_dt",
    [
        ((4, 128, 8, 64), "bfloat16", "bfloat16"),
        ((4, 128, 8, 64), "bfloat16", "float32"),
        ((4, 128, 8, 64), "float32", "float32"),
        ((3, 37, 11, 96), "bfloat16", "bfloat16"),
        ((2, 19, 3, 13), "bfloat16", "bfloat16"),  # odd P -> scalar fallback
        ((2, 19, 3, 13), "float32", "float32"),
        ((3, 1, 5, 8), "bfloat16", "bfloat16"),  # T == 1 edge case
    ],
)
def test_doc_rst_fwd_bwd_gpu_parity_and_determinism(
    shape: tuple[int, int, int, int],
    in_dt: str,
    g_dt: str,
) -> None:
    B, T, H, P = shape
    rng = np.random.default_rng(101 + B * 17 + P)
    x_f32 = rng.normal(scale=0.7, size=(B, T, H, P)).astype(np.float32)
    dt_f32 = rng.normal(scale=1.5, size=(B, T, H)).astype(np.float32)
    a_f32 = (-np.exp(rng.uniform(-2.0, 0.5, size=(H,)))).astype(np.float32)
    if H >= 2:
        a_f32[0] = -1e-5  # Test clamp |A| <= 1e-4 (p_gtmin == False)
    bias_f32 = rng.normal(scale=0.5, size=(H,)).astype(np.float32)
    dxm_f32 = rng.normal(scale=0.5, size=(B, T, H, P)).astype(np.float32)
    ddtm_f32 = rng.normal(scale=0.5, size=(B, T, H)).astype(np.float32)

    doc = np.zeros((B, T), dtype=np.int32)
    for b in range(B):
        if T >= 4:
            doc[b, T // 3 :] = 1
            doc[b, (2 * T) // 3 :] = 2
            doc[b, -2:] = -1
        elif b == 0:
            doc[b, 0] = -1

    in_sdt = sleek.bfloat16 if in_dt == "bfloat16" else sleek.float32
    g_sdt = sleek.bfloat16 if g_dt == "bfloat16" else sleek.float32

    x_ref = _bf16_roundtrip_f64(x_f32) if in_dt == "bfloat16" else x_f32.astype(np.float64)
    dt_ref = _bf16_roundtrip_f64(dt_f32) if in_dt == "bfloat16" else dt_f32.astype(np.float64)
    dxm_ref = _bf16_roundtrip_f64(dxm_f32) if g_dt == "bfloat16" else dxm_f32.astype(np.float64)
    ref = _doc_reset_ref_f64(
        x_ref, dt_ref, a_f32.astype(np.float64), bias_f32.astype(np.float64), doc, dxm_ref, ddtm_f32.astype(np.float64)
    )

    x_g = _to_gpu(x_f32, dtype=in_sdt)
    dt_g = _to_gpu(dt_f32, dtype=in_sdt)
    a_g = _to_gpu(a_f32)
    bias_g = _to_gpu(bias_f32)
    doc_g = _to_gpu(doc)
    dxm_g = _to_gpu(dxm_f32, dtype=g_sdt)
    ddtm_g = _to_gpu(ddtm_f32)

    xmod_g = sleek.zeros(B, T, H, P, dtype=in_sdt, device="cuda")
    dtmod_g = sleek.zeros(B, T, H, dtype=sleek.float32, device="cuda")
    dx_g = sleek.zeros(B, T, H, P, dtype=g_sdt, device="cuda")
    ddt_g = sleek.zeros(B, T, H, dtype=g_sdt, device="cuda")
    da_g = sleek.zeros(H, dtype=sleek.float32, device="cuda")
    db_g = sleek.zeros(H, dtype=sleek.float32, device="cuda")
    da_g2 = sleek.zeros(H, dtype=sleek.float32, device="cuda")
    db_g2 = sleek.zeros(H, dtype=sleek.float32, device="cuda")
    num_ctas = max(1, min(B * T, mb._BWD_PART_MAX_CTAS))
    pa = sleek.zeros(H, num_ctas, dtype=sleek.float32, device="cuda")
    pb = sleek.zeros(H, num_ctas, dtype=sleek.float32, device="cuda")

    mb._ssd_doc_reset_prep_fwd_gpu(
        x_g, dt_g, a_g, bias_g, doc_g, xmod_g, dtmod_g, t_dim=T, h_dim=H, p_dim=P, reset_decay=50.0
    )
    mb._ssd_doc_reset_prep_bwd_gpu(
        x_g, dt_g, a_g, bias_g, doc_g, dxm_g, ddtm_g, dx_g, ddt_g, da_g, db_g, pa, pb,
        b_dim=B, t_dim=T, h_dim=H, p_dim=P, reset_decay=50.0,
    )
    # Second run for bit-exact determinism check (without clearing partials!)
    mb._ssd_doc_reset_prep_bwd_gpu(
        x_g, dt_g, a_g, bias_g, doc_g, dxm_g, ddtm_g, dx_g, ddt_g, da_g2, db_g2, pa, pb,
        b_dim=B, t_dim=T, h_dim=H, p_dim=P, reset_decay=50.0,
    )
    sc.synchronize()

    in_rtol, in_atol = (1.5e-2, 1.5e-2) if in_dt == "bfloat16" else (1e-5, 1e-5)
    g_rtol, g_atol = (1.5e-2, 1.5e-2) if g_dt == "bfloat16" else (1e-5, 1e-5)
    np.testing.assert_allclose(_to_f32_np(xmod_g), ref["x_mod"], rtol=in_rtol, atol=in_atol)
    np.testing.assert_allclose(_to_f32_np(dtmod_g), ref["dt_mod"], rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(_to_f32_np(dx_g), ref["dx"], rtol=g_rtol, atol=g_atol)
    np.testing.assert_allclose(_to_f32_np(ddt_g), ref["ddt"], rtol=g_rtol, atol=g_atol)
    np.testing.assert_allclose(_to_f32_np(da_g), ref["da"], rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(_to_f32_np(db_g), ref["db"], rtol=2e-4, atol=2e-4)
    # Bit-exact determinism across replays
    assert np.array_equal(_to_f32_np(da_g), _to_f32_np(da_g2))
    assert np.array_equal(_to_f32_np(db_g), _to_f32_np(db_g2))

    # Null optional outputs test
    mb._ssd_doc_reset_prep_bwd_gpu(
        x_g, dt_g, a_g, bias_g, doc_g, dxm_g, ddtm_g, None, None, da_g2, None, pa, pb,
        b_dim=B, t_dim=T, h_dim=H, p_dim=P, reset_decay=50.0,
    )
    sc.synchronize()
    assert np.array_equal(_to_f32_np(da_g), _to_f32_np(da_g2))


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU not available")
@pytest.mark.parametrize(
    "shape,in_dt,g_dt",
    [
        ((4, 128, 8, 64), "bfloat16", "bfloat16"),
        ((4, 128, 8, 64), "bfloat16", "float32"),
        ((4, 128, 8, 64), "float32", "float32"),
        ((3, 37, 11, 96), "bfloat16", "bfloat16"),
        ((2, 19, 3, 13), "bfloat16", "bfloat16"),  # odd P -> scalar fallback
        ((2, 19, 3, 13), "float32", "float32"),
    ],
)
def test_skip_silu_fwd_bwd_gpu_parity_and_determinism(
    shape: tuple[int, int, int, int],
    in_dt: str,
    g_dt: str,
) -> None:
    B, T, H, P = shape
    rng = np.random.default_rng(203 + B * 13 + P)
    yr_f32 = rng.normal(scale=0.6, size=(B, T, H, P)).astype(np.float32)
    x_f32 = rng.normal(scale=0.6, size=(B, T, H, P)).astype(np.float32)
    z_f32 = rng.normal(scale=2.0, size=(B, T, H, P)).astype(np.float32)
    z_f32[0, 0, 0, 0] = -120.0
    z_f32[0, 0, 0, min(1, P - 1)] = 120.0
    if P >= 3:
        z_f32[0, 0, 0, 2] = -np.inf
    d_f32 = rng.normal(scale=0.8, size=(H,)).astype(np.float32)
    dy_f32 = rng.normal(scale=0.5, size=(B, T, H, P)).astype(np.float32)

    in_sdt = sleek.bfloat16 if in_dt == "bfloat16" else sleek.float32
    g_sdt = sleek.bfloat16 if g_dt == "bfloat16" else sleek.float32

    yr_ref = _bf16_roundtrip_f64(yr_f32) if in_dt == "bfloat16" else yr_f32.astype(np.float64)
    x_ref = _bf16_roundtrip_f64(x_f32) if in_dt == "bfloat16" else x_f32.astype(np.float64)
    z_ref = _bf16_roundtrip_f64(z_f32) if in_dt == "bfloat16" else z_f32.astype(np.float64)
    dy_ref = _bf16_roundtrip_f64(dy_f32) if g_dt == "bfloat16" else dy_f32.astype(np.float64)
    ref = _skip_silu_ref_f64(yr_ref, x_ref, d_f32.astype(np.float64), z_ref, dy_ref)

    yr_g = _to_gpu(yr_f32, dtype=in_sdt)
    x_g = _to_gpu(x_f32, dtype=in_sdt)
    z_g = _to_gpu(z_f32, dtype=in_sdt)
    d_g = _to_gpu(d_f32)
    dy_g = _to_gpu(dy_f32, dtype=g_sdt)

    out_g = sleek.zeros(B, T, H, P, dtype=in_sdt, device="cuda")
    dyr_g = sleek.zeros(B, T, H, P, dtype=g_sdt, device="cuda")
    dx_g = sleek.zeros(B, T, H, P, dtype=g_sdt, device="cuda")
    dz_g = sleek.zeros(B, T, H, P, dtype=g_sdt, device="cuda")
    dD_g = sleek.zeros(H, dtype=sleek.float32, device="cuda")
    dD_g2 = sleek.zeros(H, dtype=sleek.float32, device="cuda")
    num_ctas = max(1, min(B * T, mb._BWD_PART_MAX_CTAS))
    pd = sleek.zeros(H, num_ctas, dtype=sleek.float32, device="cuda")

    mb._ssd_skip_silu_fwd_gpu(yr_g, x_g, d_g, z_g, out_g, h_dim=H, p_dim=P)
    mb._ssd_skip_silu_bwd_gpu(
        yr_g, x_g, d_g, z_g, dy_g, dyr_g, dx_g, dz_g, dD_g, pd, b_dim=B, t_dim=T, h_dim=H, p_dim=P
    )
    mb._ssd_skip_silu_bwd_gpu(
        yr_g, x_g, d_g, z_g, dy_g, dyr_g, dx_g, dz_g, dD_g2, pd, b_dim=B, t_dim=T, h_dim=H, p_dim=P
    )
    sc.synchronize()

    in_rtol, in_atol = (1.5e-2, 1.5e-2) if in_dt == "bfloat16" else (1e-5, 1e-5)
    g_rtol, g_atol = (1.5e-2, 1.5e-2) if g_dt == "bfloat16" else (1e-5, 1e-5)
    np.testing.assert_allclose(_to_f32_np(out_g), ref["out"], rtol=in_rtol, atol=in_atol)
    np.testing.assert_allclose(_to_f32_np(dyr_g), ref["dy_raw"], rtol=g_rtol, atol=g_atol)
    np.testing.assert_allclose(_to_f32_np(dx_g), ref["dx"], rtol=g_rtol, atol=g_atol)
    np.testing.assert_allclose(_to_f32_np(dz_g), ref["dz"], rtol=g_rtol, atol=g_atol)
    np.testing.assert_allclose(_to_f32_np(dD_g), ref["dD"], rtol=2e-4, atol=2e-4)
    assert np.array_equal(_to_f32_np(dD_g), _to_f32_np(dD_g2))


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU not available")
@pytest.mark.parametrize(
    "M,dims,idt,odt",
    [
        (257, (512, 544), "bfloat16", "bfloat16"),  # vec=8
        (19, (12, 20), "bfloat16", "bfloat16"),  # vec=4
        (19, (7, 13), "bfloat16", "bfloat16"),  # vec=1 odd dims
        (64, (512, 544), "float32", "float32"),  # vec=4
        (17, (7, 13), "float32", "float32"),  # vec=1 odd dims
        (33, (64, 32), "float32", "bfloat16"),  # mixed vec=4
        (17, (7, 11), "float32", "bfloat16"),  # mixed vec=1
        (1, (512, 544), "bfloat16", "bfloat16"),  # M=1 decode
    ],
)
def test_split2_concat2_gpu_parity(M: int, dims: tuple[int, int], idt: str, odt: str) -> None:
    d0, d1 = dims
    rng = np.random.default_rng(307 + M + d0)
    src_np = rng.normal(size=(M, d0 + d1)).astype(np.float32)
    isdt = sleek.bfloat16 if idt == "bfloat16" else sleek.float32
    osdt = sleek.bfloat16 if odt == "bfloat16" else sleek.float32

    src_g = _to_gpu(src_np, dtype=isdt)
    o0_g = sleek.zeros(M, d0, dtype=osdt, device="cuda")
    o1_g = sleek.zeros(M, d1, dtype=osdt, device="cuda")
    mb.split_channels_2_gpu(src_g, o0_g, o1_g, d0, d1)

    cat_g = sleek.zeros(M, d0 + d1, dtype=isdt, device="cuda")
    mb.concat_channels_2_gpu(o0_g, o1_g, cat_g, d0, d1)

    cat_null_g = sleek.zeros(M, d0 + d1, dtype=osdt, device="cuda")
    mb.concat_channels_2_gpu(None, o1_g, cat_null_g, d0, d1)
    sc.synchronize()

    src_ref = _bf16_roundtrip_f64(src_np) if idt == "bfloat16" else src_np.astype(np.float64)
    tol = 1e-2 if "bfloat16" in (idt, odt) else 0.0
    np.testing.assert_allclose(_to_f32_np(o0_g), src_ref[:, :d0], rtol=tol, atol=tol)
    np.testing.assert_allclose(_to_f32_np(o1_g), src_ref[:, d0:], rtol=tol, atol=tol)
    np.testing.assert_allclose(_to_f32_np(cat_g), src_ref, rtol=tol, atol=tol)
    cat_null_np = _to_f32_np(cat_null_g)
    assert np.all(cat_null_np[:, :d0] == 0.0)
    np.testing.assert_allclose(cat_null_np[:, d0:], _to_f32_np(o1_g), rtol=0.0, atol=0.0)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU not available")
@pytest.mark.parametrize(
    "M,dims,idt,odt",
    [
        (257, (512, 16, 16), "bfloat16", "bfloat16"),  # vec=8
        (257, (512, 544, 8), "bfloat16", "bfloat16"),  # vec=8
        (19, (12, 20, 4), "bfloat16", "bfloat16"),  # vec=4
        (19, (7, 11, 5), "bfloat16", "bfloat16"),  # vec=1 odd dims
        (64, (512, 16, 16), "float32", "float32"),  # vec=4
        (17, (7, 11, 5), "float32", "float32"),  # vec=1 odd dims
        (33, (64, 16, 16), "float32", "bfloat16"),  # mixed vec=4
        (17, (7, 11, 5), "bfloat16", "float32"),  # mixed vec=1
        (1, (512, 16, 16), "bfloat16", "bfloat16"),  # M=1 decode
    ],
)
def test_split3_concat3_gpu_parity(M: int, dims: tuple[int, int, int], idt: str, odt: str) -> None:
    d0, d1, d2 = dims
    rng = np.random.default_rng(409 + M + d0)
    src_np = rng.normal(size=(M, d0 + d1 + d2)).astype(np.float32)
    isdt = sleek.bfloat16 if idt == "bfloat16" else sleek.float32
    osdt = sleek.bfloat16 if odt == "bfloat16" else sleek.float32

    src_g = _to_gpu(src_np, dtype=isdt)
    o0_g = sleek.zeros(M, d0, dtype=osdt, device="cuda")
    o1_g = sleek.zeros(M, d1, dtype=osdt, device="cuda")
    o2_g = sleek.zeros(M, d2, dtype=osdt, device="cuda")
    ph.split_channels_3_gpu(src_g, o0_g, o1_g, o2_g, d0, d1, d2)

    cat_g = sleek.zeros(M, d0 + d1 + d2, dtype=isdt, device="cuda")
    ph.concat_channels_3_gpu(o0_g, o1_g, o2_g, cat_g, d0, d1, d2)

    cat_null_g = sleek.zeros(M, d0 + d1 + d2, dtype=osdt, device="cuda")
    ph.concat_channels_3_gpu(o0_g, None, o2_g, cat_null_g, d0, d1, d2)
    sc.synchronize()

    src_ref = _bf16_roundtrip_f64(src_np) if idt == "bfloat16" else src_np.astype(np.float64)
    tol = 1e-2 if "bfloat16" in (idt, odt) else 0.0
    np.testing.assert_allclose(_to_f32_np(o0_g), src_ref[:, :d0], rtol=tol, atol=tol)
    np.testing.assert_allclose(_to_f32_np(o1_g), src_ref[:, d0 : d0 + d1], rtol=tol, atol=tol)
    np.testing.assert_allclose(_to_f32_np(o2_g), src_ref[:, d0 + d1 :], rtol=tol, atol=tol)
    np.testing.assert_allclose(_to_f32_np(cat_g), src_ref, rtol=tol, atol=tol)
    cat_null_np = _to_f32_np(cat_null_g)
    assert np.all(cat_null_np[:, d0 : d0 + d1] == 0.0)
    np.testing.assert_allclose(cat_null_np[:, :d0], _to_f32_np(o0_g), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(cat_null_np[:, d0 + d1 :], _to_f32_np(o2_g), rtol=0.0, atol=0.0)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU not available")
def test_cudagraph_and_upgrade_pdl_edges_parity() -> None:
    """Capture full split2/split3/doc_rst/skip_silu pipeline in CUDAGraph with upgrade_pdl_edges()."""
    B, T, H, P = 2, 64, 8, 64
    M = B * T
    d_inner = H * P
    gn = 16
    d_conv_ch = d_inner + 2 * gn
    rng = np.random.default_rng(701)

    s2_in = _to_gpu(rng.normal(size=(M, d_inner + d_conv_ch)).astype(np.float32), dtype=sleek.bfloat16)
    z_buf = sleek.zeros(M, d_inner, dtype=sleek.bfloat16, device="cuda")
    xbc_buf = sleek.zeros(M, d_conv_ch, dtype=sleek.bfloat16, device="cuda")
    x_buf = sleek.zeros(M, d_inner, dtype=sleek.bfloat16, device="cuda")
    b_buf = sleek.zeros(M, gn, dtype=sleek.bfloat16, device="cuda")
    c_buf = sleek.zeros(M, gn, dtype=sleek.bfloat16, device="cuda")

    dt_g = _to_gpu(rng.normal(size=(B, T, H)).astype(np.float32), dtype=sleek.bfloat16)
    a_g = _to_gpu((-np.exp(rng.uniform(-1.0, 0.5, size=(H,)))).astype(np.float32))
    bias_g = _to_gpu(rng.normal(size=(H,)).astype(np.float32))
    d_g = _to_gpu(rng.normal(size=(H,)).astype(np.float32))
    doc = np.zeros((B, T), dtype=np.int32)
    doc[:, 32:] = 1
    doc[:, -4:] = -1
    doc_g = _to_gpu(doc)

    xmod_g = sleek.zeros(B, T, H, P, dtype=sleek.bfloat16, device="cuda")
    dtmod_g = sleek.zeros(B, T, H, dtype=sleek.float32, device="cuda")
    yout_g = sleek.zeros(B, T, H, P, dtype=sleek.bfloat16, device="cuda")

    dy_g = _to_gpu(rng.normal(size=(B, T, H, P)).astype(np.float32), dtype=sleek.bfloat16)
    ddtm_g = _to_gpu(rng.normal(size=(B, T, H)).astype(np.float32))
    dyr_g = sleek.zeros(B, T, H, P, dtype=sleek.bfloat16, device="cuda")
    dx_ss_g = sleek.zeros(B, T, H, P, dtype=sleek.bfloat16, device="cuda")
    dz_g = sleek.zeros(B, T, H, P, dtype=sleek.bfloat16, device="cuda")
    dx_dr_g = sleek.zeros(B, T, H, P, dtype=sleek.bfloat16, device="cuda")
    ddt_g = sleek.zeros(B, T, H, dtype=sleek.bfloat16, device="cuda")
    da_g = sleek.zeros(H, dtype=sleek.float32, device="cuda")
    db_g = sleek.zeros(H, dtype=sleek.float32, device="cuda")
    dD_g = sleek.zeros(H, dtype=sleek.float32, device="cuda")
    dxbc_g = sleek.zeros(M, d_conv_ch, dtype=sleek.bfloat16, device="cuda")
    ds2_g = sleek.zeros(M, d_inner + d_conv_ch, dtype=sleek.bfloat16, device="cuda")

    num_ctas = min(M, mb._BWD_PART_MAX_CTAS)
    pa = sleek.zeros(H, num_ctas, dtype=sleek.float32, device="cuda")
    pb = sleek.zeros(H, num_ctas, dtype=sleek.float32, device="cuda")
    pd = sleek.zeros(H, num_ctas, dtype=sleek.float32, device="cuda")

    def _run_pipeline() -> None:
        st = sc.current_stream()
        mb.split_channels_2_gpu(s2_in, z_buf, xbc_buf, d_inner, d_conv_ch, stream=st)
        ph.split_channels_3_gpu(xbc_buf, x_buf, b_buf, c_buf, d_inner, gn, gn, stream=st)
        x4 = x_buf.view(B, T, H, P)
        z4 = z_buf.view(B, T, H, P)
        mb._ssd_doc_reset_prep_fwd_gpu(
            x4, dt_g, a_g, bias_g, doc_g, xmod_g, dtmod_g, t_dim=T, h_dim=H, p_dim=P, reset_decay=50.0, stream=st
        )
        mb._ssd_skip_silu_fwd_gpu(xmod_g, x4, d_g, z4, yout_g, h_dim=H, p_dim=P, stream=st)
        mb._ssd_skip_silu_bwd_gpu(
            xmod_g, x4, d_g, z4, dy_g, dyr_g, dx_ss_g, dz_g, dD_g, pd, b_dim=B, t_dim=T, h_dim=H, p_dim=P, stream=st
        )
        mb._ssd_doc_reset_prep_bwd_gpu(
            x4, dt_g, a_g, bias_g, doc_g, dyr_g, ddtm_g, dx_dr_g, ddt_g, da_g, db_g, pa, pb,
            b_dim=B, t_dim=T, h_dim=H, p_dim=P, reset_decay=50.0, stream=st,
        )
        ph.concat_channels_3_gpu(dx_dr_g.view(M, d_inner), b_buf, c_buf, dxbc_g, d_inner, gn, gn, stream=st)
        mb.concat_channels_2_gpu(dz_g.view(M, d_inner), dxbc_g, ds2_g, d_inner, d_conv_ch, stream=st)

    # Eager warmup + reference snapshot
    _run_pipeline()
    sc.synchronize()
    eager_yout = _to_f32_np(yout_g).copy()
    eager_ds2 = _to_f32_np(ds2_g).copy()
    eager_da = _to_f32_np(da_g).copy()
    eager_db = _to_f32_np(db_g).copy()
    eager_dD = _to_f32_np(dD_g).copy()

    # Zero outputs and capture inside CUDAGraph + upgrade_pdl_edges()
    yout_g.fill_(0.0)
    ds2_g.fill_(0.0)
    da_g.fill_(0.0)
    db_g.fill_(0.0)
    dD_g.fill_(0.0)

    g = sc.CUDAGraph()
    with sc.graph(g):
        _run_pipeline()
    upgraded = int(g.upgrade_pdl_edges())
    edges = g.edges()
    pdl_edges = sum(1 for e in edges if bool(e["pdl"]))
    assert len(edges) >= 9, f"Expected >= 9 captured edges, got {len(edges)}"
    assert pdl_edges == len(edges), f"Expected all {len(edges)} edges PDL, got {pdl_edges} (upgraded={upgraded})"
    g.replay()
    g.replay()
    sc.synchronize()

    assert np.array_equal(_to_f32_np(yout_g), eager_yout)
    assert np.array_equal(_to_f32_np(ds2_g), eager_ds2)
    assert np.array_equal(_to_f32_np(da_g), eager_da)
    assert np.array_equal(_to_f32_np(db_g), eager_db)
    assert np.array_equal(_to_f32_np(dD_g), eager_dD)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU not available")
def test_mamba2_block_reset_ssd_autograd_gpu_vs_cpu_parity() -> None:
    """Verify full Mamba-2 block (split_dt_proj=True, reset_ssd_on_doc=True) GPU autograd parity."""
    cfg = HNetMamba2Config(d_model=256, d_state=16, d_conv=4, expand=2, headdim=64, ngroups=1, chunk_size=32)
    p_specs = mb.mamba2_param_specs(cfg, dtype="bfloat16", split_dt_proj=True)
    params = mb.mamba2_init_params(cfg, seed=19, split_dt_proj=True)
    B, T = 2, 64
    all_specs = {"u": ((B, T, 256), "bfloat16"), "doc_id": ((B, T), "int32"), **p_specs}
    arg_names = list(all_specs.keys())
    p_keys = set(p_specs.keys())
    argnums = tuple(i for i, k in enumerate(arg_names) if (k == "u" or k in p_keys))

    def _loss(*args: ag.Var) -> ag.Var:
        kw = dict(zip(arg_names, args, strict=True))
        p_vars = {k: kw[k] for k in p_specs}
        y = mb.mamba2_block_forward(
            kw["u"],
            p_vars,
            cfg,
            doc_id=kw["doc_id"],
            split_dt_proj=True,
            reset_ssd_on_doc=True,
        )
        return ag.mean_all(ag.mul(y, y))

    step = ag.value_and_grad(
        _loss,
        specs=all_specs,
        argnums=argnums,
        name="m2v3_gpu_parity",
        optimize=True,
        act_grad_dtype="bfloat16",
    )
    rng = np.random.default_rng(42)
    u_np = rng.normal(scale=0.3, size=(B, T, 256)).astype(np.float32)
    doc_np = np.zeros((B, T), dtype=np.int32)
    doc_np[0, 32:] = 1
    doc_np[1, 48:] = -1
    feed_cpu = {"u": u_np, "doc_id": doc_np, **params}

    loss_cpu, grads_cpu = step.run_numpy(feed_cpu)
    feed_gpu = {
        k: _to_gpu(v, dtype=sleek.bfloat16 if all_specs[k][1] == "bfloat16" else None)
        for k, v in feed_cpu.items()
    }
    runner = step.compile_gpu(feed_gpu)
    runner.run_eager()
    sc.synchronize()

    loss_gpu_val = float(runner.loss())
    grads_gpu = runner.grads()
    assert abs(loss_gpu_val - float(loss_cpu)) / max(abs(float(loss_cpu)), 1e-6) < 2e-2
    for k in ("u", "A_log", "D", "dt_bias", "out_proj"):
        g_g = _to_f32_np(grads_gpu[k])
        g_c = np.asarray(grads_cpu[k], dtype=np.float32)
        assert np.all(np.isfinite(g_g)), f"Non-finite GPU grad for {k}"
        rel = float(np.linalg.norm(g_g - g_c)) / max(float(np.linalg.norm(g_c)), 1e-5)
        assert rel < 5e-2, f"Grad mismatch for {k}: rel_l2={rel:.4f}"
    runner.close()


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU not available")
def test_dc_dyn_doc_attn_and_ste_gpu_bf16_act_grads_parity() -> None:
    """Verify ``hnet_dyn_doc_attn`` and ``hnet_ste_straight_through`` GPU vs CPU parity with BF16 act grads."""
    B, H, T, D = 2, 4, 256, 64
    rng = np.random.default_rng(811)
    q_np = rng.normal(scale=0.4, size=(B, H, T, D)).astype(np.float32)
    k_np = rng.normal(scale=0.4, size=(B, H, T, D)).astype(np.float32)
    v_np = rng.normal(scale=0.4, size=(B, H, T, D)).astype(np.float32)
    c_np = rng.uniform(0.2, 0.9, size=(B, T)).astype(np.float32)
    doc_np = np.zeros((B, T), dtype=np.int32)
    doc_np[0, 64:160] = 1
    doc_np[0, 160:] = 2
    doc_np[1, 128:] = -1  # full 128-token padded tile skipped by CSR BlockMask

    specs = {
        "q": ((B, H, T, D), "bfloat16"),
        "k": ((B, H, T, D), "bfloat16"),
        "v": ((B, H, T, D), "bfloat16"),
        "c": ((B, T), "float32"),
        "doc": ((B, T), "int32"),
    }

    def _loss(q: ag.Var, k: ag.Var, v: ag.Var, c: ag.Var, doc: ag.Var) -> ag.Var:
        o = dc.dynamic_doc_attention(q, k, v, doc, causal=True)
        o_flat = ag.reshape(o, (B, T, H * D))
        z_mod = dc.ste_modulate(o_flat, c, mode="straight_through")
        return ag.mean_all(ag.mul(z_mod, z_mod))

    step = ag.value_and_grad(
        _loss, specs=specs, argnums=(0, 1, 2, 3), name="dc_bf16_act_grad_test", optimize=True, act_grad_dtype="bfloat16"
    )
    feed_cpu = {"q": q_np, "k": k_np, "v": v_np, "c": c_np, "doc": doc_np}
    loss_cpu, grads_cpu = step.run_numpy(feed_cpu)

    feed_gpu = {
        k: _to_gpu(v, dtype=sleek.bfloat16 if specs[k][1] == "bfloat16" else None)
        for k, v in feed_cpu.items()
    }
    runner = step.compile_gpu(feed_gpu)
    runner.run_eager()
    sc.synchronize()

    # Verify supports_bf16_act_grads=True kept internal activation grad d_doc_attn_o in bfloat16
    if "supports_bf16_act_grads" in __import__("inspect").signature(ag.custom_vjp).parameters:
        d_attn_o = [v for k, v in runner.ctx.items() if k.startswith("d_") and "doc_attn_o" in k]
        assert d_attn_o and str(d_attn_o[0].dtype.name) == "bfloat16", [
            (k, v.dtype.name) for k, v in runner.ctx.items() if "doc_attn_o" in k
        ]

    loss_gpu_val = float(runner.loss())
    grads_gpu = runner.grads()
    assert abs(loss_gpu_val - float(loss_cpu)) / max(abs(float(loss_cpu)), 1e-6) < 2e-2
    for name in ("q", "k", "v", "c"):
        g_g = _to_f32_np(grads_gpu[name])
        g_c = np.asarray(grads_cpu[name], dtype=np.float32)
        assert np.all(np.isfinite(g_g)), f"Non-finite GPU grad for {name}"
        rel = float(np.linalg.norm(g_g - g_c)) / max(float(np.linalg.norm(g_c)), 1e-5)
        assert rel < 5e-2, f"Grad mismatch for {name}: rel_l2={rel:.4f}"
    runner.close()


# ---------------------------------------------------------------------------
# 3. Standalone RTX 5070 Ti / Blackwell Microbenchmark Harness
# ---------------------------------------------------------------------------


def benchmark_mamba2_v3_kernels(*, flush_l2_mb: int = 64) -> dict[str, dict[str, dict[str, float]]]:
    """Benchmark all optimized kernels at rtx_20m (B=8,T=1024,H=8,P=64) and b200_60m (B=16,T=2048,H=8,P=64)."""
    results: dict[str, dict[str, dict[str, float]]] = {}
    for scale_name, B, T, H, P, d_state in (
        ("rtx_20m", 8, 1024, 8, 64, 16),
        ("b200_60m", 16, 2048, 8, 64, 32),
    ):
        M = B * T
        d_inner = H * P
        gn = d_state
        d_conv_ch = d_inner + 2 * gn
        rng = np.random.default_rng(0)

        x_bf16 = _to_gpu(rng.normal(size=(B, T, H, P)).astype(np.float32), dtype=sleek.bfloat16)
        dt_bf16 = _to_gpu(rng.normal(size=(B, T, H)).astype(np.float32), dtype=sleek.bfloat16)
        a_f32 = _to_gpu((-np.exp(rng.uniform(-1.0, 1.0, size=(H,)))).astype(np.float32))
        bias_f32 = _to_gpu(rng.normal(size=(H,)).astype(np.float32))
        d_f32 = _to_gpu(rng.normal(size=(H,)).astype(np.float32))
        doc = np.zeros((B, T), dtype=np.int32)
        for b in range(B):
            for seg in range(1, 4):
                doc[b, seg * (T // 4) :] = seg
            doc[b, T - 16 :] = -1
        doc_g = _to_gpu(doc)

        xmod = sleek.zeros(B, T, H, P, dtype=sleek.bfloat16, device="cuda")
        dtmod = sleek.zeros(B, T, H, dtype=sleek.float32, device="cuda")
        yraw = _to_gpu(rng.normal(size=(B, T, H, P)).astype(np.float32), dtype=sleek.bfloat16)
        z_g = _to_gpu(rng.normal(size=(B, T, H, P)).astype(np.float32), dtype=sleek.bfloat16)
        yout = sleek.zeros(B, T, H, P, dtype=sleek.bfloat16, device="cuda")

        dxm_np = rng.normal(size=(B, T, H, P)).astype(np.float32)
        dxm_f32 = _to_gpu(dxm_np)
        dxm_bf16 = _to_gpu(dxm_np, dtype=sleek.bfloat16)
        ddtm = _to_gpu(rng.normal(size=(B, T, H)).astype(np.float32))
        dx_f32 = sleek.zeros(B, T, H, P, dtype=sleek.float32, device="cuda")
        dx_bf16 = sleek.zeros(B, T, H, P, dtype=sleek.bfloat16, device="cuda")
        ddt_f32 = sleek.zeros(B, T, H, dtype=sleek.float32, device="cuda")
        ddt_bf16 = sleek.zeros(B, T, H, dtype=sleek.bfloat16, device="cuda")
        da_out = sleek.zeros(H, dtype=sleek.float32, device="cuda")
        db_out = sleek.zeros(H, dtype=sleek.float32, device="cuda")

        dy_np = rng.normal(size=(B, T, H, P)).astype(np.float32)
        dy_f32 = _to_gpu(dy_np)
        dy_bf16 = _to_gpu(dy_np, dtype=sleek.bfloat16)
        dyr_f32 = sleek.zeros(B, T, H, P, dtype=sleek.float32, device="cuda")
        dyr_bf16 = sleek.zeros(B, T, H, P, dtype=sleek.bfloat16, device="cuda")
        dz_f32 = sleek.zeros(B, T, H, P, dtype=sleek.float32, device="cuda")
        dz_bf16 = sleek.zeros(B, T, H, P, dtype=sleek.bfloat16, device="cuda")
        dD_out = sleek.zeros(H, dtype=sleek.float32, device="cuda")

        num_ctas = min(M, mb._BWD_PART_MAX_CTAS)
        pa = sleek.zeros(H, num_ctas, dtype=sleek.float32, device="cuda")
        pb = sleek.zeros(H, num_ctas, dtype=sleek.float32, device="cuda")
        pd = sleek.zeros(H, num_ctas, dtype=sleek.float32, device="cuda")

        s2_src = sleek.zeros(M, d_inner + d_conv_ch, dtype=sleek.bfloat16, device="cuda")
        s2_o0 = sleek.zeros(M, d_inner, dtype=sleek.bfloat16, device="cuda")
        s2_o1 = sleek.zeros(M, d_conv_ch, dtype=sleek.bfloat16, device="cuda")
        c2_i0_f32 = sleek.zeros(M, d_inner, dtype=sleek.float32, device="cuda")
        c2_i1_f32 = sleek.zeros(M, d_conv_ch, dtype=sleek.float32, device="cuda")
        c2_dst_f32 = sleek.zeros(M, d_inner + d_conv_ch, dtype=sleek.float32, device="cuda")

        s3_src = sleek.zeros(M, d_conv_ch, dtype=sleek.bfloat16, device="cuda")
        s3_o0 = sleek.zeros(M, d_inner, dtype=sleek.bfloat16, device="cuda")
        s3_o1 = sleek.zeros(M, gn, dtype=sleek.bfloat16, device="cuda")
        s3_o2 = sleek.zeros(M, gn, dtype=sleek.bfloat16, device="cuda")
        c3_i0_f32 = sleek.zeros(M, d_inner, dtype=sleek.float32, device="cuda")
        c3_i1_f32 = sleek.zeros(M, gn, dtype=sleek.float32, device="cuda")
        c3_i2_f32 = sleek.zeros(M, gn, dtype=sleek.float32, device="cuda")
        c3_dst_f32 = sleek.zeros(M, d_conv_ch, dtype=sleek.float32, device="cuda")

        cases = [
            (
                "doc_rst_fwd_bf16",
                lambda: mb._ssd_doc_reset_prep_fwd_gpu(
                    x_bf16, dt_bf16, a_f32, bias_f32, doc_g, xmod, dtmod,
                    t_dim=T, h_dim=H, p_dim=P, reset_decay=50.0, stream=sc.current_stream(),
                ),
            ),
            (
                "doc_rst_bwd_f32",
                lambda: mb._ssd_doc_reset_prep_bwd_gpu(
                    x_bf16, dt_bf16, a_f32, bias_f32, doc_g, dxm_f32, ddtm, dx_f32, ddt_f32, da_out, db_out, pa, pb,
                    b_dim=B, t_dim=T, h_dim=H, p_dim=P, reset_decay=50.0, stream=sc.current_stream(),
                ),
            ),
            (
                "doc_rst_bwd_bf16",
                lambda: mb._ssd_doc_reset_prep_bwd_gpu(
                    x_bf16, dt_bf16, a_f32, bias_f32, doc_g, dxm_bf16, ddtm, dx_bf16, ddt_bf16, da_out, db_out, pa, pb,
                    b_dim=B, t_dim=T, h_dim=H, p_dim=P, reset_decay=50.0, stream=sc.current_stream(),
                ),
            ),
            (
                "skip_silu_fwd_bf16",
                lambda: mb._ssd_skip_silu_fwd_gpu(
                    yraw, x_bf16, d_f32, z_g, yout, h_dim=H, p_dim=P, stream=sc.current_stream(),
                ),
            ),
            (
                "skip_silu_bwd_f32",
                lambda: mb._ssd_skip_silu_bwd_gpu(
                    yraw, x_bf16, d_f32, z_g, dy_f32, dyr_f32, dx_f32, dz_f32, dD_out, pd,
                    b_dim=B, t_dim=T, h_dim=H, p_dim=P, stream=sc.current_stream(),
                ),
            ),
            (
                "skip_silu_bwd_bf16",
                lambda: mb._ssd_skip_silu_bwd_gpu(
                    yraw, x_bf16, d_f32, z_g, dy_bf16, dyr_bf16, dx_bf16, dz_bf16, dD_out, pd,
                    b_dim=B, t_dim=T, h_dim=H, p_dim=P, stream=sc.current_stream(),
                ),
            ),
            ("split2_bf16", lambda: mb.split_channels_2_gpu(s2_src, s2_o0, s2_o1, d_inner, d_conv_ch, stream=sc.current_stream())),
            ("concat2_f32", lambda: mb.concat_channels_2_gpu(c2_i0_f32, c2_i1_f32, c2_dst_f32, d_inner, d_conv_ch, stream=sc.current_stream())),
            ("concat2_bf16", lambda: mb.concat_channels_2_gpu(s2_o0, s2_o1, s2_src, d_inner, d_conv_ch, stream=sc.current_stream())),
            ("split3_bf16", lambda: ph.split_channels_3_gpu(s3_src, s3_o0, s3_o1, s3_o2, d_inner, gn, gn, stream=sc.current_stream())),
            ("concat3_f32", lambda: ph.concat_channels_3_gpu(c3_i0_f32, c3_i1_f32, c3_i2_f32, c3_dst_f32, d_inner, gn, gn, stream=sc.current_stream())),
            ("concat3_bf16", lambda: ph.concat_channels_3_gpu(s3_o0, s3_o1, s3_o2, s3_src, d_inner, gn, gn, stream=sc.current_stream())),
        ]
        scale_res: dict[str, dict[str, float]] = {}
        for name, fn in cases:
            cold = float(sc.time_graph(fn, warmup=10, reps=40, flush_l2_mb=flush_l2_mb, label=f"{scale_name}/{name}/cold").median_us)
            warm = float(sc.time_graph(fn, warmup=10, reps=40, flush_l2_mb=0, label=f"{scale_name}/{name}/warm").median_us)
            scale_res[name] = {"cold_us": round(cold, 2), "warm_us": round(warm, 2)}
        results[scale_name] = scale_res
    return results


if __name__ == "__main__":
    if "--bench" in sys.argv:
        rep = benchmark_mamba2_v3_kernels()
        print(json.dumps(rep, indent=2))
