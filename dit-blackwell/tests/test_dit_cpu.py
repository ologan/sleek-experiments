# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-CPU verification suite for ``dit-blackwell`` (zero PyTorch, zero GPU execution).

Verifies:
  1. Strict zero-PyTorch (``SLEEK_DSL_BLOCK=torch``) and zero ``sleek._*`` private imports across
     every Python source file in ``dit-blackwell/``.
  2. Pure-PTX 8.8 / 9.5 ``0 B`` local-memory stack spills, ``0`` spill ops, and clean
     ``sleek_ptx`` ``fence_lint`` across ``sm_120a``, ``sm_100f``, and ``sm_103f`` for all 14
     ``ptx_dit`` kernels + ``sleek.quant`` NVFP4 W4A16 kernels + ``AttentionVariant`` explain.
  3. Radial Attention (``arXiv:2506.19852``) symmetry, bit-exact CSR parity with
     ``sleek.create_block_mask``, 100% ``FULL`` interior tiles, and 16–81 frame Wan2.2 sparsity.
  4. VSA ``VSABlockScoreSelector`` determinism, tie-breaking, NaN safety, and CSR encoding.
  5. Independent NumPy ``float64`` oracle verification for AdaLN-Zero, QK-Norm + 3D
     Interleaved-MRoPE, SVDQuant low-rank NVFP4 residual, and full DiTBlock forward pass.
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import sleek_ptx
from sleek.dsl.attention import AttentionVariant
from sleek.ptx import compile_ptx_to_cubin
from sleek.quant import dequantize_w4_groupwise, pack_w4_groupwise, w4a16_linear_ptx

import sleek

PKG_DIR = Path(__file__).resolve().parent.parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from dit_block import DiTBlock, DiTBlockConfig, preflight_all_targets
from oracle import (
    adaln_zero_norm_f64,
    dit_block_reference_f64,
    gated_residual_add_f64,
    gelu_tanh_f64,
    qk_norm_mrope_3d_f64,
    radial_attention_f64,
    svdquant_linear_f64,
    svdquant_lowrank_residual_f64,
    vsa_select_topk_f64,
)
from ptx_dit import (
    build_3d_video_positions,
    build_interleaved_mrope_axis_map,
    build_mrope_cos_sin_tables,
    compile_dit_ptx_kernels,
    svdquant_decompose,
)
from radial_mask import (
    FULL_BLOCK_BIT_U32,
    VideoGridSpec,
    VSABlockScoreSelector,
    build_radial_block_mask,
    radial_sparsity_sweep,
    radial_tile_for_target,
)

# ---------------------------------------------------------------------------
# 1. Hard Guardrail Audit: Zero PyTorch & Zero Private sleek._* Imports
# ---------------------------------------------------------------------------


def test_zero_pytorch_and_public_sleek_apis_only() -> None:
    """Enforce zero PyTorch runtime import and AST-level ban on ``torch`` and ``sleek._*``."""
    assert "torch" not in sys.modules
    if os.environ.get("SLEEK_DSL_BLOCK") == "torch":
        with pytest.raises(ImportError):
            import torch  # noqa: F401

    py_files = sorted(p for p in PKG_DIR.rglob("*.py") if "__pycache__" not in p.parts)
    assert len(py_files) >= 5
    for path in py_files:
        if path.name == "test_dit_cpu.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "torch" and not alias.name.startswith("torch."), f"{path}: {alias.name}"
                    assert not alias.name.startswith("sleek._"), f"{path}: private import {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "torch" and not mod.startswith("torch."), f"{path}: from {mod}"
                assert not mod.startswith("sleek._"), f"{path}: private import from {mod}"
                if mod == "sleek":
                    for alias in node.names:
                        assert not alias.name.startswith("_"), f"{path}: private sleek.{alias.name}"


# ---------------------------------------------------------------------------
# 2. Pure-PTX 8.8 / 9.5 Zero-Spill & fence_lint Preflight Across Blackwell ISAs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["sm_120a", "sm_100f", "sm_103f"])
def test_ptx_kernels_zero_spill_and_fence_lint_across_blackwell(target: str) -> None:
    """All 14 ptx_dit kernels + NVFP4 W4A16 compile with 0 B stack spills and clean fence_lint."""
    recs = compile_dit_ptx_kernels(target)
    assert len(recs) == 14
    ptx_versions = {r["name"]: r["ptx_version"] for r in recs}
    assert ptx_versions["qk_norm_mrope3d_table_bhnd_bf16"] == "8.8"
    assert ptx_versions["qk_norm_mrope3d_ptx95_2pi_bhnd_bf16"] == "9.5"
    assert ptx_versions["svdquant_residual_r16_bf16"] == "8.8"
    assert ptx_versions["svdquant_residual_r32_bf16"] == "8.8"

    for rec in recs:
        assert rec["stack_bytes"] == 0, rec
        assert rec["spill_stores"] == 0, rec
        assert rec["spill_loads"] == 0, rec
        assert rec["regs"] > 0, rec
        assert rec["cubin_bytes"] > 0, rec
        assert rec["fence_lint_verdict"] in ("pass", "vacuous"), rec
        assert rec["fence_lint_diagnostics"] == 0, rec

    # Verify public sleek.quant NVFP4 W4A16 linear kernel also passes 0 B spill + fence_lint
    for b_tile in (1, 4):
        w4_ptx = w4a16_linear_ptx(target, group_size=32, fmt="nvfp4", scale_dtype="bfloat16", b_tile=b_tile)
        rep = sleek_ptx.lint_text(w4_ptx)
        assert sleek_ptx.verdict(rep) in ("pass", "vacuous")
        _, st = compile_ptx_to_cubin(w4_ptx, target=target, allow_spill=False, lint=True)
        assert st["stack_bytes"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0

    # Verify Tier-1 Sleek AttentionVariant explain with Radial CSR BlockMask
    tile_sz = radial_tile_for_target(target)
    bm = build_radial_block_mask(VideoGridSpec.mini(num_frames=8, height=32, width=32), block_size=tile_sz)
    variant = AttentionVariant(head_dim=128, causal=False, batched=True, block_mask=True)
    desc = sleek.explain(variant, target=target, block_mask=bm)
    assert "100.0% FULL branchless fast-path" in desc
    assert "0.0% skipped" not in desc


def test_preflight_all_targets_cpu() -> None:
    """End-to-end preflight_all_targets() verifies all 3 Blackwell targets and reports sparsity."""
    rep = preflight_all_targets(("sm_120a", "sm_100f", "sm_103f"))
    for tgt in ("sm_120a", "sm_100f", "sm_103f"):
        tr = rep["targets"][tgt]
        assert tr["num_kernels"] == 16
        assert tr["max_stack_bytes"] == 0
        assert tr["max_spill_ops"] == 0
        assert tr["total_fence_lint_diagnostics"] == 0
    assert len(rep["radial_wan22_480p"]) == 5
    assert len(rep["radial_wan22_720p"]) == 5


# ---------------------------------------------------------------------------
# 3. Radial Attention (arXiv:2506.19852) Sparsity, Symmetry & CSR Parity
# ---------------------------------------------------------------------------


def test_radial_attention_mask_symmetry_csr_and_wan22_sweeps() -> None:
    """Verify exact symmetry, bit-exact create_block_mask parity, and 16-81 frame Wan2.2 sweeps."""
    # Exact bit-for-bit parity between sleek.create_block_mask (fast=False) and vectorized CSR (fast=True)
    for grid, bs in (
        (VideoGridSpec.mini(num_frames=4, height=16, width=16), 128),  # divisible: 1024 % 128 == 0
        (VideoGridSpec.mini(num_frames=5, height=12, width=14), 128),  # ragged: 840 % 128 != 0
        (VideoGridSpec.mini(num_frames=4, height=16, width=16), 64),
    ):
        bm_sleek = build_radial_block_mask(grid, block_size=bs, fast=False)
        bm_fast = build_radial_block_mask(grid, block_size=bs, fast=True)
        assert np.array_equal(bm_sleek.block_state, bm_fast.block_state)
        assert np.array_equal(bm_sleek.kv_num_blocks, bm_fast.kv_num_blocks)
        assert np.array_equal(bm_sleek.kv_indices, bm_fast.kv_indices)
        assert np.array_equal(bm_sleek.q_num_blocks, bm_fast.q_num_blocks)
        assert np.array_equal(bm_sleek.q_indices, bm_fast.q_indices)
        assert np.array_equal(bm_sleek.q_sem_ranks, bm_fast.q_sem_ranks)

        # Strict symmetry on both block_state and dense token mask
        st2 = bm_sleek.block_state[0, 0]
        assert np.array_equal(st2, st2.T)
        dense = bm_sleek.materialize_dense_mask()[0, 0]
        assert np.array_equal(dense, dense.T)
        # Every token attends to itself (non-empty rows guaranteed)
        assert np.all(np.diag(dense))
        # When N % bs == 0, 100% of active blocks are FULL (branchless fast-path)
        if grid.num_tokens % bs == 0:
            assert bm_sleek.full_fraction == 1.0

    # Single-frame video (F=1): 100% dense intra-frame attention
    bm_1f = build_radial_block_mask(VideoGridSpec.mini(num_frames=1, height=16, width=16), block_size=128)
    assert bm_1f.sparsity == 0.0
    assert bm_1f.full_fraction == 1.0

    # dense_first_frame=True preserves exact symmetry and makes frame 0 attend globally
    grid_sink = VideoGridSpec.mini(num_frames=8, height=16, width=16)  # 256 tokens/frame = 2 blocks/frame
    bm_sink = build_radial_block_mask(grid_sink, block_size=128, dense_first_frame=True)
    st_sink = bm_sink.block_state[0, 0]
    assert np.array_equal(st_sink, st_sink.T)
    assert np.all(st_sink[:2, :] == 2)
    assert np.all(st_sink[:, :2] == 2)

    # Wan2.2-480p and Wan2.2-720p sweeps across 16..81 frames
    sw_480 = radial_sparsity_sweep(30, 52, frame_counts=(16, 21, 33, 49, 81), block_size=128)
    sw_720 = radial_sparsity_sweep(45, 80, frame_counts=(16, 21, 33, 49, 81), block_size=128)
    for sw, min_sp_16, min_sp_81 in ((sw_480, 75.0, 88.0), (sw_720, 75.0, 91.0)):
        sparsities = [r["sparsity_pct"] for r in sw]
        assert sparsities == sorted(sparsities) and len(set(sparsities)) == len(sparsities)
        assert sparsities[0] >= min_sp_16
        assert sparsities[-1] >= min_sp_81
        for r in sw:
            assert r["symmetric"] is True
            assert r["full_of_active_pct"] >= 99.0
            assert 0.5 < r["nlogn_ratio"] < 1.5


# ---------------------------------------------------------------------------
# 4. VSA Block-Score Sparse Selector Tests
# ---------------------------------------------------------------------------


def test_vsa_block_score_selector_cpu_invariants() -> None:
    """Verify VSA coarse pooling, Top-K determinism, lower-index tie-breaking, NaN safety & CSR."""
    rng = np.random.default_rng(17)
    selector = VSABlockScoreSelector(block_size=64, top_k=4, force_diagonal=True, mark_full=True)
    q = rng.normal(0.0, 1.0, size=(2, 2, 512, 32)).astype(np.float32)
    k = rng.normal(0.0, 1.0, size=(2, 2, 512, 32)).astype(np.float32)
    scores = selector.score_blocks_np(q, k)
    assert scores.shape == (2, 2, 8, 8)
    assert np.all(np.isfinite(scores))

    bm = selector.select_cpu(scores, q_len=512, kv_len=512)
    assert bm.block_state.shape == (2, 2, 8, 8)
    assert np.all(bm.kv_num_blocks == 4)
    assert abs(bm.sparsity - 0.5) < 1e-12
    assert bm.full_fraction == 1.0
    # Diagonal self-blocks must always be active
    for b in range(2):
        for h in range(2):
            assert np.all(np.diag(bm.block_state[b, h]) == 2)

    # Exact parity with vsa_select_topk_f64 + tie-breaking & NaN safety
    sc_tie = np.full((1, 1, 4, 8), np.float32(2.0))
    sc_tie[0, 0, 2, :] = np.nan
    kn, ki = vsa_select_topk_f64(sc_tie, top_k=3, force_diagonal=False, mark_full=True)
    assert np.all(kn == 3)
    raw_idx = (ki.astype(np.uint32) & np.uint32(0x7FFFFFFF)).astype(np.int32)
    full_bits = (ki.astype(np.uint32) & FULL_BLOCK_BIT_U32) != 0
    assert np.all(full_bits)
    # Identical ties AND all-NaN rows deterministically pick lowest indices [0, 1, 2]
    for qi in range(4):
        assert raw_idx[0, 0, qi].tolist() == [0, 1, 2]

    # Symmetrized VSA mask is strictly symmetric
    bm_sym = selector.select_cpu(scores, q_len=512, kv_len=512, symmetrize=True)
    for b in range(2):
        for h in range(2):
            assert np.array_equal(bm_sym.block_state[b, h], bm_sym.block_state[b, h].T)


# ---------------------------------------------------------------------------
# 5. Float64 Oracle Unit Tests: AdaLN-Zero, 3D Interleaved-MRoPE, SVDQuant
# ---------------------------------------------------------------------------


def test_oracle_adaln_zero_and_gated_residual() -> None:
    """Verify AdaLN-Zero LayerNorm/RMSNorm invariants and gated residual identity."""
    rng = np.random.default_rng(23)
    B, N, D = 2, 16, 64
    x = rng.normal(1.5, 2.0, size=(B, N, D))
    shift = rng.normal(0.0, 0.3, size=(B, D))
    scale = rng.normal(0.0, 0.2, size=(B, D))
    w = rng.normal(1.0, 0.1, size=(D,))

    # 2-D [M, D] and 3-D [B, N, D] outputs match identically
    for mode in ("layer", "rms"):
        y3 = adaln_zero_norm_f64(x, shift, scale, weight=w, mode=mode)
        y2 = adaln_zero_norm_f64(x.reshape(B * N, D), shift, scale, weight=w, mode=mode)
        np.testing.assert_allclose(y3.reshape(B * N, D), y2, rtol=1e-13, atol=1e-13)

    # LayerNorm shift invariance: adding a per-row constant leaves output unchanged
    y_ln = adaln_zero_norm_f64(x, shift, scale, weight=None, mode="layer")
    y_ln_shifted = adaln_zero_norm_f64(x + 42.0, shift, scale, weight=None, mode="layer")
    np.testing.assert_allclose(y_ln, y_ln_shifted, rtol=1e-11, atol=1e-11)

    # Zero modulation recovers zero-mean / unit-variance LayerNorm
    zeros = np.zeros((B, D), dtype=np.float64)
    y_unit = adaln_zero_norm_f64(x, zeros, zeros, weight=None, mode="layer", eps=1e-12)
    np.testing.assert_allclose(y_unit.mean(axis=-1), 0.0, atol=1e-11)
    np.testing.assert_allclose(y_unit.var(axis=-1), 1.0, atol=1e-9)

    # RMSNorm positive scale equivariance (eps=0 limit)
    y_rms_1 = adaln_zero_norm_f64(x, zeros, zeros, weight=w, mode="rms", eps=1e-15)
    y_rms_5 = adaln_zero_norm_f64(5.0 * x, zeros, zeros, weight=w, mode="rms", eps=1e-15)
    np.testing.assert_allclose(y_rms_1, y_rms_5, rtol=1e-12, atol=1e-12)

    # Gated residual: gate=0 is exact identity
    sub = rng.normal(0.0, 3.0, size=(B, N, D))
    np.testing.assert_array_equal(gated_residual_add_f64(x, zeros, sub), x)
    gate = rng.normal(0.0, 0.5, size=(B, D))
    np.testing.assert_allclose(
        gated_residual_add_f64(x, gate, sub), x + gate[:, None, :] * sub, rtol=1e-14, atol=1e-14
    )


def test_oracle_qk_norm_and_3d_interleaved_mrope() -> None:
    """Verify 3D Interleaved-MRoPE axis distribution, norm preservation, and 3D relative-position invariance."""
    ax128 = build_interleaved_mrope_axis_map(128)
    assert ax128.shape == (64,)
    assert int((ax128 == 0).sum()) == 24
    assert int((ax128 == 1).sum()) == 20
    assert int((ax128 == 2).sum()) == 20
    # First 60 pairs strictly interleave [0, 1, 2, 0, 1, 2, ...] (Qwen3-VL Interleaved-MRoPE)
    assert ax128[:9].tolist() == [0, 1, 2, 0, 1, 2, 0, 1, 2]

    rng = np.random.default_rng(31)
    grid = VideoGridSpec.mini(num_frames=4, height=6, width=6)
    pos = build_3d_video_positions(grid.num_frames, grid.height, grid.width)
    assert pos.shape == (3, grid.num_tokens)

    B, H, N, D = 2, 4, grid.num_tokens, 64
    ax64 = build_interleaved_mrope_axis_map(D)
    cos_t, sin_t, _ = build_mrope_cos_sin_tables(32, D, theta=10000.0)
    q = rng.normal(0.0, 1.0, size=(B, H, N, D))
    w_ones = np.ones((D,), dtype=np.float64)

    # 1. Exact rotation norm preservation: ||RoPE(RMSNorm(q))||_2 == sqrt(D) (up to eps)
    q_rot = qk_norm_mrope_3d_f64(q, w_ones, pos, ax64, eps=0.0, layout="bhnd")
    norms = np.linalg.norm(q_rot, axis=-1)
    np.testing.assert_allclose(norms, np.sqrt(float(D)), rtol=1e-12, atol=1e-12)

    # 2. Exact parity between analytic trig and float32 table lookup
    q_rot_tbl = qk_norm_mrope_3d_f64(q, w_ones, pos, ax64, cos_table=cos_t, sin_table=sin_t, eps=1e-6)
    q_rot_ana = qk_norm_mrope_3d_f64(q, w_ones, pos, ax64, eps=1e-6)
    np.testing.assert_allclose(q_rot_tbl, q_rot_ana, rtol=1e-6, atol=1e-6)

    # 3. Layout equivalence: bhnd == bnhd_to_bhnd
    q_bnhd = np.transpose(q, (0, 2, 1, 3))
    q_rot_tr = qk_norm_mrope_3d_f64(q_bnhd, w_ones, pos, ax64, eps=1e-6, layout="bnhd_to_bhnd")
    np.testing.assert_allclose(q_rot_tr, q_rot_ana, rtol=1e-13, atol=1e-13)

    # 4. 3D Relative-Position Inner Product Invariance across ALL 3 axes (dt, dh, dw):
    # Shifting BOTH query and key by (+dt, +dh, +dw) preserves <RoPE(q, p_q), RoPE(k, p_k)> identically!
    v_q = rng.normal(0.0, 1.0, size=(1, 1, 2, D))
    v_k = rng.normal(0.0, 1.0, size=(1, 1, 2, D))
    pos_a = np.array([[1, 3], [2, 5], [0, 4]], dtype=np.int32)        # delta = (2, 3, 4)
    pos_b = pos_a + np.array([[7, 7], [11, 11], [5, 5]], dtype=np.int32)  # shifted by (7, 11, 5)
    qa = qk_norm_mrope_3d_f64(v_q, w_ones, pos_a, ax64, eps=1e-6)
    ka = qk_norm_mrope_3d_f64(v_k, w_ones, pos_a, ax64, eps=1e-6)
    qb = qk_norm_mrope_3d_f64(v_q, w_ones, pos_b, ax64, eps=1e-6)
    kb = qk_norm_mrope_3d_f64(v_k, w_ones, pos_b, ax64, eps=1e-6)
    dot_a = float(np.dot(qa[0, 0, 0], ka[0, 0, 1]))
    dot_b = float(np.dot(qb[0, 0, 0], kb[0, 0, 1]))
    np.testing.assert_allclose(dot_a, dot_b, rtol=1e-12, atol=1e-12)


def test_svdquant_decomposition_and_residual_oracle() -> None:
    """Verify SVDQuant low-rank residual slashes NVFP4 outlier error and matches algebraic oracle."""
    rng = np.random.default_rng(77)
    N_out, K_in = 256, 256
    # Construct outlier-heavy DiT weight (rank-8 high-energy subspace + Gaussian bulk)
    w_bulk = rng.normal(0.0, 0.05, size=(N_out, K_in))
    w_out = rng.normal(0.0, 1.0, size=(N_out, 8)) @ rng.normal(0.0, 1.0, size=(8, K_in))
    w = (w_bulk + 1.5 * w_out).astype(np.float32)

    # Bare NVFP4 quantization error (no SVD low-rank branch)
    p_bare, s_bare = pack_w4_groupwise(w, group_size=32, fmt="nvfp4", scale_dtype="bfloat16")
    w_bare = dequantize_w4_groupwise(p_bare, s_bare, group_size=32, fmt="nvfp4")
    err_bare = float(np.linalg.norm(w - w_bare) / np.linalg.norm(w))

    # SVDQuant rank=16 and rank=32
    dec16 = svdquant_decompose(w, rank=16, group_size=32)
    w_r16 = dequantize_w4_groupwise(
        dec16["w_packed_u8"], dec16["w_scales_bf16_u16"], group_size=32, fmt="nvfp4"
    ) + (dec16["u_f32"].astype(np.float64) @ dec16["v_f32"].astype(np.float64)).T
    err_r16 = float(np.linalg.norm(w - w_r16) / np.linalg.norm(w))

    dec32 = svdquant_decompose(w, rank=32, group_size=32)
    w_r32 = dequantize_w4_groupwise(
        dec32["w_packed_u8"], dec32["w_scales_bf16_u16"], group_size=32, fmt="nvfp4"
    ) + (dec32["u_f32"].astype(np.float64) @ dec32["v_f32"].astype(np.float64)).T
    err_r32 = float(np.linalg.norm(w - w_r32) / np.linalg.norm(w))

    assert err_r16 < 0.25 * err_bare, f"Expected >4x error drop from SVDQuant, got {err_r16} vs {err_bare}"
    assert err_r32 <= err_r16

    # Algebraic identity: svdquant_linear_f64 == X @ (W_nvfp4 + (U @ V).T).T
    x = rng.normal(0.0, 1.0, size=(3, 16, K_in))
    y_got = svdquant_linear_f64(
        x, dec16["w_packed_u8"], dec16["w_scales_bf16_u16"], dec16["u_f32"], dec16["v_f32"], group_size=32
    )
    y_ref = x @ w_r16.T
    np.testing.assert_allclose(y_got, y_ref, rtol=1e-12, atol=1e-12)

    # Direct low-rank residual helper identity
    yq = rng.normal(0.0, 1.0, size=(12, N_out))
    xr = rng.normal(0.0, 1.0, size=(12, K_in))
    yr = svdquant_lowrank_residual_f64(xr, dec16["u_f32"], dec16["v_f32"], yq, alpha=0.5)
    np.testing.assert_allclose(
        yr, yq + 0.5 * ((xr @ dec16["u_f32"].astype(np.float64)) @ dec16["v_f32"].astype(np.float64)), rtol=1e-13
    )

    # Compression ratio & HBM savings sanity on Wan2.2 / FLUX.2 presets
    assert DiTBlockConfig.wan22_layer().weight_memory_stats()["compression_ratio"] > 3.1
    assert DiTBlockConfig.flux2_layer().weight_memory_stats()["compression_ratio"] > 3.3
    assert DiTBlockConfig.wan22_14b_layer().weight_memory_stats()["compression_ratio"] > 3.4
    assert DiTBlockConfig.wan22_layer().hbm_pass_savings(1, 75600)["total_hbm_mib_saved"] > 8000.0


# ---------------------------------------------------------------------------
# 6. Full End-to-End DiTBlock Float64 Oracle Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("norm_mode", ["layer", "rms"])
def test_full_dit_block_oracle_cpu(norm_mode: str) -> None:
    """Verify full DiTBlock float64 oracle: determinism, AdaLN-Zero identity, F=1 dense parity, Radial sparse."""
    cfg = DiTBlockConfig.mini(norm_mode=norm_mode)
    blk = DiTBlock.from_random(cfg, seed=101, device="cpu")
    weights = blk.export_weights_f64()

    rng = np.random.default_rng(55)
    B, D = 2, cfg.hidden_size

    # Case A: Single-frame F=1 -> Radial BlockMask is 100% dense -> exact parity with dense attention
    g1 = VideoGridSpec.mini(num_frames=1, height=8, width=8)  # 64 tokens
    bm1 = build_radial_block_mask(g1, block_size=64)
    pos1 = build_3d_video_positions(g1.num_frames, g1.height, g1.width)
    x1 = rng.normal(0.0, 0.7, size=(B, g1.num_tokens, D))
    mods = [rng.normal(0.0, 0.2, size=(B, D)) for _ in range(6)]

    res_rad = dit_block_reference_f64(
        x=x1,
        shift_msa=mods[0],
        scale_msa=mods[1],
        gate_msa=mods[2],
        shift_mlp=mods[3],
        scale_mlp=mods[4],
        gate_mlp=mods[5],
        positions=pos1,
        axis_map=blk.axis_map_np,
        weights=weights,
        num_heads=cfg.num_heads,
        head_dim=cfg.head_dim,
        block_mask=bm1,
        norm_mode=cfg.norm_mode,
        norm_eps=cfg.norm_eps,
        group_size=cfg.group_size,
    )
    res_dense = dit_block_reference_f64(
        x=x1,
        shift_msa=mods[0],
        scale_msa=mods[1],
        gate_msa=mods[2],
        shift_mlp=mods[3],
        scale_mlp=mods[4],
        gate_mlp=mods[5],
        positions=pos1,
        axis_map=blk.axis_map_np,
        weights=weights,
        num_heads=cfg.num_heads,
        head_dim=cfg.head_dim,
        block_mask=None,
        norm_mode=cfg.norm_mode,
        norm_eps=cfg.norm_eps,
        group_size=cfg.group_size,
    )
    assert np.all(np.isfinite(res_rad["out"]))
    np.testing.assert_allclose(res_rad["out"], res_dense["out"], rtol=1e-13, atol=1e-13)

    # Case B: AdaLN-Zero Identity Initialization Invariant (gate_msa = gate_mlp = 0 => out == x)
    zeros = np.zeros((B, D), dtype=np.float64)
    res_id = dit_block_reference_f64(
        x=x1,
        shift_msa=mods[0],
        scale_msa=mods[1],
        gate_msa=zeros,
        shift_mlp=mods[3],
        scale_mlp=mods[4],
        gate_mlp=zeros,
        positions=pos1,
        axis_map=blk.axis_map_np,
        weights=weights,
        num_heads=cfg.num_heads,
        head_dim=cfg.head_dim,
        block_mask=bm1,
        norm_mode=cfg.norm_mode,
        norm_eps=cfg.norm_eps,
        group_size=cfg.group_size,
    )
    np.testing.assert_array_equal(res_id["out"], x1)

    # Case C: Multi-frame sparse Radial DiT block forward (F=4, H=8, W=16 -> 512 tokens, block_size=32)
    g4 = VideoGridSpec.mini(num_frames=4, height=8, width=16)
    bm4 = build_radial_block_mask(g4, block_size=32)
    assert bm4.sparsity > 0.25
    pos4 = build_3d_video_positions(g4.num_frames, g4.height, g4.width)
    x4 = rng.normal(0.0, 0.7, size=(B, g4.num_tokens, D))
    r4_a = dit_block_reference_f64(
        x=x4,
        shift_msa=mods[0],
        scale_msa=mods[1],
        gate_msa=mods[2],
        shift_mlp=mods[3],
        scale_mlp=mods[4],
        gate_mlp=mods[5],
        positions=pos4,
        axis_map=blk.axis_map_np,
        weights=weights,
        num_heads=cfg.num_heads,
        head_dim=cfg.head_dim,
        block_mask=bm4,
        norm_mode=cfg.norm_mode,
        norm_eps=cfg.norm_eps,
        group_size=cfg.group_size,
    )
    r4_b = dit_block_reference_f64(
        x=x4,
        shift_msa=mods[0],
        scale_msa=mods[1],
        gate_msa=mods[2],
        shift_mlp=mods[3],
        scale_mlp=mods[4],
        gate_mlp=mods[5],
        positions=pos4,
        axis_map=blk.axis_map_np,
        weights=weights,
        num_heads=cfg.num_heads,
        head_dim=cfg.head_dim,
        dense_mask=bm4.materialize_dense_mask(),
        norm_mode=cfg.norm_mode,
        norm_eps=cfg.norm_eps,
        group_size=cfg.group_size,
    )
    assert np.all(np.isfinite(r4_a["out"]))
    np.testing.assert_array_equal(r4_a["out"], r4_b["out"])

    # Empty-row safety invariant on radial_attention_f64: all-False row outputs finite 0.0 (no NaN)
    empty_m = np.zeros((1, 2, 4, 4), dtype=bool)
    empty_m[:, :, 1:, :] = True
    q_e = rng.normal(0.0, 1.0, size=(1, 2, 4, 8))
    k_e = rng.normal(0.0, 1.0, size=(1, 2, 4, 8))
    v_e = rng.normal(0.0, 1.0, size=(1, 2, 4, 8))
    out_e = radial_attention_f64(q_e, k_e, v_e, dense_mask=empty_m)
    assert np.all(np.isfinite(out_e))
    np.testing.assert_array_equal(out_e[:, :, 0, :], 0.0)
    # GELU sanity at 0 and large values
    np.testing.assert_allclose(gelu_tanh_f64(np.array([0.0, 10.0, -10.0])), np.array([0.0, 10.0, 0.0]), atol=1e-6)
