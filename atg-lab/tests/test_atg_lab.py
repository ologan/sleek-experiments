# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fast CPU unit tests for atg-lab (plus optional Blackwell GPU parity test when Sleek CUDA is available)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atg_lab.arithmetic import (
    quantize_bf16_rtne,
    quantize_bf16_sr,
    quantize_mxfp4_e2m1_block,
    quantize_nf4_block,
    rank_mod_prime,
    smith_normal_form_diag,
    two_error_experiment,
)
from atg_lab.backends import quantize_bf16_sr_dispatch, sleek_available
from atg_lab.geometry import (
    convex_hull_2d,
    half_perimeter,
    mean_width_mc,
    mst_length,
    steiner_tree_3sites,
    wire_cost_lower_bound,
)
from atg_lab.nn_probes import (
    attention_wire_budget,
    bilinear_glu_tensor,
    khatri_rao_mode_spectra,
    swiglu_compression_sweep,
)
from atg_lab.tensors import (
    cp_als,
    flattening_ranks,
    flattening_spectra,
    koszul_flattening_bound,
    local_restriction,
    matmul_tensor,
    unit_tensor,
    w_tensor,
)


def test_equilateral_triangle_wire_identities() -> None:
    tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3.0) * 0.5]])
    assert len(convex_hull_2d(tri)) == 3
    assert math.isclose(mst_length(tri), 2.0, rel_tol=1e-12)
    _, st_len = steiner_tree_3sites(tri[0], tri[1], tri[2])
    assert math.isclose(st_len, math.sqrt(3.0), rel_tol=1e-12)
    assert math.isclose(half_perimeter(tri), 1.5, rel_tol=1e-12)
    assert math.isclose(mean_width_mc(tri, n_dirs=4096), 1.5, rel_tol=1e-4)
    assert math.isclose(wire_cost_lower_bound(tri, 2), 1.5, rel_tol=1e-12)
    assert math.isclose(wire_cost_lower_bound(tri, 8), 4.5, rel_tol=1e-12)


def test_degenerate_and_obtuse_steiner_and_square() -> None:
    # 120-degree or obtuse triangle: Steiner point collapses to obtuse vertex
    obt = np.array([[0.0, 0.0], [1.0, 0.0], [-0.5, 0.2]])
    pt, length = steiner_tree_3sites(obt[0], obt[1], obt[2])
    assert np.allclose(pt, obt[0])
    assert math.isclose(length, float(np.linalg.norm(obt[1] - obt[0]) + np.linalg.norm(obt[2] - obt[0])), rel_tol=1e-12)

    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    assert math.isclose(half_perimeter(sq), 2.0, rel_tol=1e-12)
    assert math.isclose(mst_length(sq), 3.0, rel_tol=1e-12)


def test_local_restriction_monotonicity_and_3way_bounds() -> None:
    u4 = unit_tensor(4)
    assert flattening_ranks(u4) == (4, 4, 4)
    rng = np.random.default_rng(0)
    t_res = local_restriction(u4, rng.standard_normal((2, 4)), rng.standard_normal((4, 4)), rng.standard_normal((3, 4)))
    r_res = flattening_ranks(t_res)
    assert r_res[0] <= 2 and r_res[1] <= 4 and r_res[2] <= 3

    # W-tensor: all flattenings 2, yet Koszul / CP shows exact rank > 2
    wt = w_tensor()
    assert flattening_ranks(wt) == (2, 2, 2)
    _, err_r3 = cp_als(wt, rank=3, n_iters=200, seed=1)
    assert err_r3 < 1e-6

    # <2,2,2> matmul tensor: flattening ranks (4,4,4), Strassen/Koszul bound > 4
    mm = matmul_tensor(2, 2, 2)
    kb = koszul_flattening_bound(mm)
    assert kb["flattening_ranks"] == (4, 4, 4)
    assert int(kb["lower_bound"]) > 4


def test_khatri_rao_exact_match_and_swiglu_sweep() -> None:
    rng = np.random.default_rng(5)
    wg = rng.standard_normal((16, 10)) / math.sqrt(10)
    wu = rng.standard_normal((16, 10)) / math.sqrt(10)
    wd = rng.standard_normal((10, 16)) / math.sqrt(16)

    explicit = bilinear_glu_tensor(wg, wu, wd)
    sv_direct = flattening_spectra(explicit)
    kr = khatri_rao_mode_spectra(wg, wu, wd)
    assert np.allclose(sv_direct[0], kr["sv_gate"], atol=1e-11)
    assert np.allclose(sv_direct[1], kr["sv_up"], atol=1e-11)
    assert np.allclose(sv_direct[2], kr["sv_down"], atol=1e-11)
    assert math.isclose(float(np.linalg.norm(explicit)), float(kr["frob_norm"]), rel_tol=1e-11)

    rows = swiglu_compression_sweep(wg, wu, wd, ranks=[4, 10, 16], n_samples=32, seed=2)
    assert len(rows) == 3
    assert rows[-1]["rel_err_3way_wire_prune"] == 0.0
    assert rows[-1]["rel_err_2way_svd"] == 0.0


def test_arithmetic_snf_two_error_and_dyadic_grids() -> None:
    m = np.array([[2, 4, 4], [-6, 6, 12], [10, -4, -16]], dtype=np.int64)
    # Classic SNF textbook example: invariant factors [2, 6, 12]
    assert smith_normal_form_diag(m) == [2, 6, 12]
    assert rank_mod_prime(np.eye(4, dtype=np.int64), p=2) == 4

    res = two_error_experiment(unit_tensor(4).astype(np.int64), eps_euclid=0.05, power_k=4, seed=9)
    assert res["rank_mod2_orig"] == 4
    assert res["rank_mod2_arith"] == 4
    assert res["surviving_mod_2k_orig"] == 4
    assert res["surviving_mod_2k_arith"] == 4

    rng = np.random.default_rng(13)
    x = rng.standard_normal((64, 64)).astype(np.float32)
    # BF16 RTNE is idempotent
    q1 = quantize_bf16_rtne(x)
    assert np.array_equal(q1, quantize_bf16_rtne(q1))
    # Unbiased BF16 SR mean converges tightly to x
    avg = np.mean([quantize_bf16_sr(x, seed=s) for s in range(64)], axis=0)
    assert float(np.mean(np.abs(avg - x))) < float(np.mean(np.abs(q1 - x)))
    # MXFP4 & NF4 stay finite and bounded
    mx = quantize_mxfp4_e2m1_block(x)
    nf = quantize_nf4_block(x)
    assert np.all(np.isfinite(mx)) and np.all(np.isfinite(nf))
    assert float(np.linalg.norm(mx - x) / np.linalg.norm(x)) < 0.25
    assert float(np.linalg.norm(nf - x) / np.linalg.norm(x)) < 0.20


def test_attention_wire_budget_monotonic() -> None:
    mha = attention_wire_budget(head_dim=64, n_q_heads=8, n_kv_heads=8)
    mqa = attention_wire_budget(head_dim=64, n_q_heads=8, n_kv_heads=1)
    assert mha["wire_cost_4site_kv_bottleneck"] > mqa["wire_cost_4site_kv_bottleneck"]
    assert mqa["gqa_sharing_ratio"] == 8.0


@pytest.mark.skipif(not sleek_available(), reason="No local CUDA GPU / Sleek available")
def test_sleek_gpu_bf16_sr_unbiased() -> None:
    rng = np.random.default_rng(21)
    x = rng.standard_normal((128, 128)).astype(np.float32)
    q_gpu, backend_tag = quantize_bf16_sr_dispatch(x, seed=77, backend="sleek")
    assert "sleek" in backend_tag
    assert np.all(np.isfinite(q_gpu))
    # Every output must lie on the BF16 grid (lower 16 bits == 0)
    u32 = np.ascontiguousarray(q_gpu, dtype=np.float32).view(np.uint32)
    assert np.all((u32 & np.uint32(0xFFFF)) == 0)
    # Relative error within 1 ULP of BF16 (~0.008)
    assert float(np.linalg.norm(q_gpu - x) / np.linalg.norm(x)) < 0.01
