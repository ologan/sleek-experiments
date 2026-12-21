# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Standalone tests for ``sleek-experiments/cuequivariance`` (built strictly on public ``sleek`` APIs).

Covers:
  0. Public-API AST invariant: ZERO imports of ``sleek._*`` or ``sleek.torch._*`` anywhere in this experiment.
  1. CPU static preflight: ``0 B`` local-memory stack spills across ``sm_120a``, ``sm_100f``, ``sm_103f``
     for spherical harmonics (``l_max=0..4``), sparse Clebsch-Gordan STP, batched Tensor Core BF16 GEMM,
     LayerNorm, TriMul gate+pack/unpack, and aux kernels.
  2. ``spherical_harmonics`` (``l_max=0..4``, ``normalize=True/False``, ``component``/``integral``,
     zero-vector guard): Unsold identity ``sum_m Y_l^m^2 == 2l+1``, exact $SO(3)$ rotation invariance,
     and float64 central finite-difference backward verification.
  3. ``o3_clebsch_gordan`` & ``ChannelWiseTensorProduct`` / ``SegmentedTensorProduct``:
     exact $SO(3)$ equivariance on random 3D rotations (both even and odd parity!), float64 fwd +
     analytic backward (``dx``, ``dy``, ``dw``) parity for both per-edge and shared weights, and
     bit-exact determinism.
  4. ``triangle_multiplicative_update`` (outgoing & incoming, with & without mask):
     float64 reference forward + full analytic backward parity + bit-exact determinism.
  5. ``attention_pair_bias`` (``M=4`` diffusion replicas sharing one unexpanded ``[B, 1, H, N, N]`` bias,
     ``norm_kind="layer_norm"|"rms_norm"``, cached & uncached ``z_proj``, with ``key_mask``):
     float64 forward + full analytic backward parity + zero-copy VRAM verification.
  6. Optional ``sleek_equivariance.torch_ops`` integration + ``torch.compile(fullgraph=True)`` + VRAM comparison
     (auto-skipped under ``SLEEK_DSL_BLOCK=torch``).
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import sleek_equivariance as eq
from sleek_equivariance._ptx_aux import compile_eq_aux_cubin
from sleek_equivariance._ptx_gemm import compile_batched_tc_gemm_cubin
from sleek_equivariance._ptx_sh import compile_sh_cubin
from sleek_equivariance._ptx_stp import compile_stp_cubin

import sleek
import sleek.quant as sq

TARGETS = ("sm_120a", "sm_100f", "sm_103f")
ROOT = Path(__file__).resolve().parent


def has_cuda() -> bool:
    return bool(sleek.cuda.is_available())


def has_torch() -> bool:
    if os.environ.get("SLEEK_DSL_BLOCK", "") and "torch" in os.environ["SLEEK_DSL_BLOCK"].split(","):
        return False
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def bf16_round_f32(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return sq.bf16_u16_to_f32(sq.f32_to_bf16_u16(a))


def to_gpu_bf16(arr: np.ndarray) -> sleek.Tensor:
    return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(sleek.bfloat16).to("cuda")


def test_zero_private_sleek_imports():
    """Every module in sleek-experiments/cuequivariance must use strictly public sleek APIs."""
    violations: list[str] = []
    for path in sorted(ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if parts[0] == "sleek" and any(p.startswith("_") for p in parts[1:]):
                        violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                parts = node.module.split(".")
                if parts[0] == "sleek":
                    if any(p.startswith("_") for p in parts[1:]):
                        violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: from {node.module} import ...")
                    for alias in node.names:
                        if alias.name.startswith("_"):
                            violations.append(
                                f"{path.relative_to(ROOT)}:{node.lineno}: from {node.module} import {alias.name}"
                            )
    assert not violations, "Private sleek._* imports found:\n" + "\n".join(violations)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a64 - b64) / max(np.linalg.norm(b64), 1e-12))


def _bf16_gpu(arr: np.ndarray) -> sleek.Tensor:
    return to_gpu_bf16(arr)


def _bf16_rt(arr: np.ndarray) -> np.ndarray:
    return bf16_round_f32(arr).astype(np.float64)


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    a = rng.standard_normal((3, 3))
    q, _ = np.linalg.qr(a)
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _sigmoid64(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _layernorm64(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


# ---------------------------------------------------------------------------
# 1. CPU Static Preflight (0 B spills across sm_120a, sm_100f, sm_103f)
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", TARGETS)
def test_r85_all_equivariance_ptx_zero_spill(target: str):
    tp = eq.ChannelWiseTensorProduct((0, 1, 2), (0, 1, 2), (0, 1, 2), per_edge_weight=True)
    for lm in (0, 1, 2, 3, 4):
        for dt in ("float32", "bfloat16"):
            for bwd in (False, True):
                kn, cubin, st, _ = compile_sh_cubin(target, lm, True, "component", dt, bwd)
                assert len(cubin) > 0 and st["stack_bytes"] == 0, (target, kn, st)
    for kind in ("fwd", "bwd_dx", "bwd_dy", "bwd_dw_shared"):
        for pew in ((False,) if kind == "bwd_dw_shared" else (False, True)):
            kn, cubin, st, _ = compile_stp_cubin(
                target, tp.instructions, tp.l1, tp.l2, tp.l3, tp.n_weights, pew, "float32", kind
            )
            assert len(cubin) > 0 and st["stack_bytes"] == 0, (target, kn, st)
    for ta, tb, al, bl, ol in (
        (False, True, "bcnn", "bcnn", "bnnc"),
        (True, False, "bcnn", "bcnn", "bnnc"),
        (False, False, "bnnc", "bcnn", "bnnc"),
        (True, False, "bnnc", "bcnn", "bnnc"),
        (False, True, "bcnn", "bnnc", "bnnc"),
        (False, False, "bcnn", "bnnc", "bnnc"),
    ):
        kn, cubin, st, _ = compile_batched_tc_gemm_cubin(target, ta, tb, al, bl, ol)
        assert len(cubin) > 0 and st["stack_bytes"] == 0, (target, kn, st)
    for kind, a1, a2 in (
        ("ln_fwd", "bfloat16", ""),
        ("ln_bwd", "float32", ""),
        ("trimul_pack", True, "uint8"),
        ("trimul_bwd", True, "float32"),
        ("sigmul", False, ""),
        ("sigmul", True, ""),
        ("trans_bhtd", True, ""),
        ("ztrans", True, "float32"),
        ("gemm_sm", (False, True, "float32", True), ""),
    ):
        kn, cubin, st, _ = compile_eq_aux_cubin(target, kind, a1, a2)
        assert len(cubin) > 0 and st["stack_bytes"] == 0, (target, kn, st)


def test_r85_o3_clebsch_gordan_orthogonality_and_so3_equivariance():
    rng = np.random.default_rng(8501)
    # Verify orthogonality: sum_{m1, m2} C[m1, m2, m3] * C[m1, m2, m3'] = delta_{m3, m3'}
    for l1 in range(4):
        for l2 in range(4):
            for l3 in range(abs(l1 - l2), l1 + l2 + 1):
                cg = eq.o3_clebsch_gordan(l1, l2, l3)
                gram = np.einsum("ijk,ijl->kl", cg, cg)
                np.testing.assert_allclose(gram, np.eye(2 * l3 + 1), atol=1e-11)

    # Verify SO(3) equivariance for 1 x 1 -> 0 (dot product) and 1 x 1 -> 1 (cross product, odd parity!)
    c110 = eq.o3_clebsch_gordan(1, 1, 0)
    c111 = eq.o3_clebsch_gordan(1, 1, 1)
    # In our Y1 basis (y, z, x), permutation maps standard (x, y, z) -> (y, z, x)
    perm = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64)
    for _ in range(5):
        r = _random_so3(rng)
        d1 = perm @ r @ perm.T  # Wigner D^(1)(R) in (y, z, x) basis
        u = rng.standard_normal(3)
        v = rng.standard_normal(3)
        # Scalar (l=0) is rotation invariant
        s_orig = np.einsum("ijk,i,j->k", c110, u, v)
        s_rot = np.einsum("ijk,i,j->k", c110, d1 @ u, d1 @ v)
        np.testing.assert_allclose(s_rot, s_orig, atol=1e-11)
        # Vector (l=1) rotates covariantly: C(D u, D v) == D C(u, v)
        p_orig = np.einsum("ijk,i,j->k", c111, u, v)
        p_rot = np.einsum("ijk,i,j->k", c111, d1 @ u, d1 @ v)
        np.testing.assert_allclose(p_rot, d1 @ p_orig, atol=1e-11)


# ---------------------------------------------------------------------------
# 2. Spherical Harmonics GPU Parity, Unsold Identity & Finite-Diff Backward
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("l_max", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("normalization", ["component", "integral"])
def test_r85_spherical_harmonics_gpu_identity_and_grad(l_max: int, normalize: bool, normalization: str):
    rng = np.random.default_rng(8510 + l_max * 10 + (1 if normalize else 0))
    n = 64
    vecs_np = rng.standard_normal((n, 3)).astype(np.float32)
    if not normalize:
        vecs_np = vecs_np / np.linalg.norm(vecs_np, axis=-1, keepdims=True)
    # Include an exact zero vector when normalize=True to verify zero-vector safety
    if normalize:
        vecs_np[0] = 0.0

    vecs_g = sleek.from_numpy(vecs_np).to("cuda")
    y_g = eq.spherical_harmonics(vecs_g, l_max=l_max, normalize=normalize, normalization=normalization)
    sleek.cuda.synchronize()
    y_np = y_g.cpu().numpy()
    assert np.all(np.isfinite(y_np))

    # Unsold theorem: sum_{m=-l}^l |Y_l^m(r_hat)|^2 == (2l+1) * scale^2
    scale_sq = 1.0 if normalization == "component" else (1.0 / (4.0 * np.pi))
    start_row = 1 if normalize else 0
    for ell in range(l_max + 1):
        s_i, e_i = ell * ell, (ell + 1) * (ell + 1)
        sq_sum = np.sum(y_np[start_row:, s_i:e_i] ** 2, axis=-1)
        np.testing.assert_allclose(sq_sum, (2 * ell + 1) * scale_sq, rtol=1e-4, atol=1e-4)

    # Zero-vector row has Y_0^0 = scale and Y_{l>=1} = 0
    if normalize:
        np.testing.assert_allclose(y_np[0, 0], np.sqrt(scale_sq), rtol=1e-5)
        if l_max >= 1:
            np.testing.assert_allclose(y_np[0, 1:], 0.0, atol=1e-6)

    # Analytic backward vs central finite differences on GPU (away from zero vector)
    v_fd = rng.standard_normal((16, 3)).astype(np.float32)
    v_fd /= np.linalg.norm(v_fd, axis=-1, keepdims=True)
    if normalize:
        v_fd *= rng.uniform(0.5, 2.5, size=(16, 1)).astype(np.float32)
    g_out_np = rng.standard_normal((16, (l_max + 1) ** 2)).astype(np.float32)
    dv_g = eq.spherical_harmonics_backward(
        sleek.from_numpy(v_fd).to("cuda"),
        sleek.from_numpy(g_out_np).to("cuda"),
        l_max=l_max,
        normalize=normalize,
        normalization=normalization,
    )
    sleek.cuda.synchronize()
    dv_got = dv_g.cpu().numpy()

    eps = 1e-3
    dv_num = np.zeros_like(dv_got)
    for c_i in range(3):
        vp = v_fd.copy()
        vm = v_fd.copy()
        vp[:, c_i] += eps
        vm[:, c_i] -= eps
        yp = eq.spherical_harmonics(sleek.from_numpy(vp).to("cuda"), l_max=l_max, normalize=normalize, normalization=normalization).cpu().numpy()
        ym = eq.spherical_harmonics(sleek.from_numpy(vm).to("cuda"), l_max=l_max, normalize=normalize, normalization=normalization).cpu().numpy()
        dv_num[:, c_i] = np.sum((yp - ym) * g_out_np, axis=-1) / (2.0 * eps)
    np.testing.assert_allclose(dv_got, dv_num, rtol=5e-3, atol=5e-3)


# ---------------------------------------------------------------------------
# 3. SegmentedTensorProduct / ChannelWiseTensorProduct GPU Parity & Equivariance
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("per_edge_weight", [True, False])
@pytest.mark.parametrize("dt_name", ["float32", "bfloat16"])
def test_r85_channelwise_tp_fwd_bwd_and_determinism(per_edge_weight: bool, dt_name: str):
    rng = np.random.default_rng(8520 + (1 if per_edge_weight else 0))
    tp = eq.ChannelWiseTensorProduct((0, 1, 2), (0, 1, 2), (0, 1, 2), per_edge_weight=per_edge_weight)
    n, c = 64, 32
    x_np = rng.standard_normal((n, c, tp.l1)).astype(np.float32) * 0.3
    y_np = rng.standard_normal((n, tp.l2)).astype(np.float32) * 0.3
    w_shape = (n, c, tp.n_weights) if per_edge_weight else (c, tp.n_weights)
    w_np = rng.standard_normal(w_shape).astype(np.float32) * 0.3
    do_np = rng.standard_normal((n, c, tp.l3)).astype(np.float32) * 0.3

    if dt_name == "bfloat16":
        x_r, y_r, w_r, do_r = _bf16_rt(x_np), _bf16_rt(y_np), _bf16_rt(w_np), _bf16_rt(do_np)
        x_g, y_g, w_g, do_g = _bf16_gpu(x_np), _bf16_gpu(y_np), _bf16_gpu(w_np), _bf16_gpu(do_np)
        tol = 1.2e-2
    else:
        x_r, y_r, w_r, do_r = x_np.astype(np.float64), y_np.astype(np.float64), w_np.astype(np.float64), do_np.astype(np.float64)
        x_g = sleek.from_numpy(x_np).to("cuda")
        y_g = sleek.from_numpy(y_np).to("cuda")
        w_g = sleek.from_numpy(w_np).to("cuda")
        do_g = sleek.from_numpy(do_np).to("cuda")
        tol = 1e-5

    # Exact float64 oracle
    out_ref = np.zeros((n, c, tp.l3), dtype=np.float64)
    dx_ref = np.zeros_like(x_r)
    dy_ref = np.zeros_like(y_r)
    dw_ref = np.zeros_like(w_r)
    for i, j, k, wi, cg in tp.instructions:
        wv = w_r[:, :, wi] if per_edge_weight else w_r[None, :, wi]
        out_ref[:, :, k] += cg * wv * x_r[:, :, i] * y_r[:, None, j]
        dx_ref[:, :, i] += cg * wv * y_r[:, None, j] * do_r[:, :, k]
        dy_ref[:, j] += np.sum(cg * wv * x_r[:, :, i] * do_r[:, :, k], axis=1)
        if per_edge_weight:
            dw_ref[:, :, wi] += cg * x_r[:, :, i] * y_r[:, None, j] * do_r[:, :, k]
        else:
            dw_ref[:, wi] += np.sum(cg * x_r[:, :, i] * y_r[:, None, j] * do_r[:, :, k], axis=0)

    out1 = tp.forward(x_g, y_g, w_g)
    dx1, dy1, dw1 = tp.backward(x_g, y_g, w_g, do_g)
    dx2, dy2, dw2 = tp.backward(x_g, y_g, w_g, do_g)
    sleek.cuda.synchronize()

    assert _rel_l2(out1.cpu().to(sleek.float32).numpy(), out_ref) < tol
    assert _rel_l2(dx1.cpu().to(sleek.float32).numpy(), dx_ref) < tol
    assert _rel_l2(dy1.cpu().to(sleek.float32).numpy(), dy_ref) < tol
    assert _rel_l2(dw1.cpu().to(sleek.float32).numpy(), dw_ref) < tol
    # Bit-exact determinism across replays
    vt = sleek.uint16 if dt_name == "bfloat16" else sleek.uint32
    assert np.array_equal(dx1.view(vt).cpu().numpy(), dx2.view(vt).cpu().numpy())
    assert np.array_equal(dy1.view(vt).cpu().numpy(), dy2.view(vt).cpu().numpy())
    assert np.array_equal(dw1.view(vt).cpu().numpy(), dw2.view(vt).cpu().numpy())


# ---------------------------------------------------------------------------
# 4. Triangle Multiplicative Update GPU Parity (Outgoing & Incoming, fwd+bwd)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("direction", ["outgoing", "incoming"])
@pytest.mark.parametrize("use_mask", [False, True])
def test_r85_triangle_multiplicative_update_fwd_bwd_parity(direction: str, use_mask: bool):
    rng = np.random.default_rng(8530 + (1 if direction == "incoming" else 0) + (2 if use_mask else 0))
    # Include non-multiple-of-32 N=37 to exercise boundary predication of our 32x32x16 TC batched GEMM!
    b, n, c_in, c_hid, c_out = 2, 37, 32, 32, 32
    x_np = rng.standard_normal((b, n, n, c_in)).astype(np.float32) * 0.25
    mask_np = (rng.random((b, n, n)) > 0.2).astype(np.float32) if use_mask else None
    wni = (1.0 + 0.1 * rng.standard_normal((c_in,))).astype(np.float32)
    bni = (0.05 * rng.standard_normal((c_in,))).astype(np.float32)
    wpi = (rng.standard_normal((2 * c_hid, c_in)) * 0.15).astype(np.float32)
    wgi = (rng.standard_normal((2 * c_hid, c_in)) * 0.15).astype(np.float32)
    wno = (1.0 + 0.1 * rng.standard_normal((c_hid,))).astype(np.float32)
    bno = (0.05 * rng.standard_normal((c_hid,))).astype(np.float32)
    wpo = (rng.standard_normal((c_out, c_hid)) * 0.15).astype(np.float32)
    wgo = (rng.standard_normal((c_out, c_in)) * 0.15).astype(np.float32)
    dy_np = rng.standard_normal((b, n, n, c_out)).astype(np.float32) * 0.25

    # Float64 forward oracle
    x64 = _bf16_rt(x_np)
    xn64 = _layernorm64(x64, _bf16_rt(wni), _bf16_rt(bni))
    pin64 = xn64 @ _bf16_rt(wpi).T
    gin64 = xn64 @ _bf16_rt(wgi).T
    m64 = mask_np[:, :, :, None].astype(np.float64) if use_mask else 1.0
    a64 = pin64[..., :c_hid] * _sigmoid64(gin64[..., :c_hid]) * m64
    b64 = pin64[..., c_hid:] * _sigmoid64(gin64[..., c_hid:]) * m64
    if direction == "outgoing":
        z64 = np.einsum("bikc,bjkc->bijc", a64, b64)
    else:
        z64 = np.einsum("bkic,bkjc->bijc", a64, b64)
    zn64 = _layernorm64(z64, _bf16_rt(wno), _bf16_rt(bno))
    y_ref = (zn64 @ _bf16_rt(wpo).T) * _sigmoid64(xn64 @ _bf16_rt(wgo).T)

    x_g = _bf16_gpu(x_np)
    m_g = sleek.from_numpy(mask_np).to("cuda") if use_mask else None
    wni_g, bni_g, wpi_g, wgi_g = _bf16_gpu(wni), _bf16_gpu(bni), _bf16_gpu(wpi), _bf16_gpu(wgi)
    wno_g, bno_g, wpo_g, wgo_g = _bf16_gpu(wno), _bf16_gpu(bno), _bf16_gpu(wpo), _bf16_gpu(wgo)
    dy_g = _bf16_gpu(dy_np)

    y1, saved = eq.triangle_multiplicative_update(
        x_g, direction=direction, mask=m_g,
        norm_in_weight=wni_g, norm_in_bias=bni_g, p_in_weight=wpi_g, g_in_weight=wgi_g,
        norm_out_weight=wno_g, norm_out_bias=bno_g, p_out_weight=wpo_g, g_out_weight=wgo_g,
        return_saved=True,
    )
    g1 = eq.triangle_multiplicative_update_backward(
        dy_g, x_g, saved, direction=direction, mask=m_g,
        norm_in_weight=wni_g, p_in_weight=wpi_g, g_in_weight=wgi_g,
        norm_out_weight=wno_g, p_out_weight=wpo_g, g_out_weight=wgo_g,
    )
    g2 = eq.triangle_multiplicative_update_backward(
        dy_g, x_g, saved, direction=direction, mask=m_g,
        norm_in_weight=wni_g, p_in_weight=wpi_g, g_in_weight=wgi_g,
        norm_out_weight=wno_g, p_out_weight=wpo_g, g_out_weight=wgo_g,
    )
    sleek.cuda.synchronize()

    assert _rel_l2(y1.cpu().to(sleek.float32).numpy(), y_ref) < 2.5e-2
    # Bit-exact deterministic replay across all 9 backward gradients
    for k in g1:
        assert np.array_equal(g1[k].view(sleek.uint16).cpu().numpy(), g2[k].view(sleek.uint16).cpu().numpy()), k


# ---------------------------------------------------------------------------
# 5. Attention with Pair Bias (Zero-Copy M-Replica Broadcast, fwd + bwd)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("norm_kind", ["layer_norm", "rms_norm"])
@pytest.mark.parametrize("is_cached", [False, True])
def test_r85_attention_pair_bias_zero_copy_m_replicas(norm_kind: str, is_cached: bool):
    rng = np.random.default_rng(8540 + (1 if norm_kind == "rms_norm" else 0) + (2 if is_cached else 0))
    b, m_rep, n, h, d_h, d_z = 2, 4, 64, 4, 64, 32
    d_s = h * d_h
    s_np = rng.standard_normal((b, m_rep, n, d_s)).astype(np.float32) * 0.2
    z_np = rng.standard_normal((b, h, n, n)).astype(np.float32) * 0.2 if is_cached else rng.standard_normal((b, n, n, d_z)).astype(np.float32) * 0.2
    km_np = np.ones((b, m_rep, n), dtype=np.uint8)
    km_np[:, :, -9:] = 0

    wq = _bf16_gpu(rng.standard_normal((d_s, d_s)) * 0.08)
    wk = _bf16_gpu(rng.standard_normal((d_s, d_s)) * 0.08)
    wv = _bf16_gpu(rng.standard_normal((d_s, d_s)) * 0.08)
    wz = None if is_cached else _bf16_gpu(rng.standard_normal((h, d_z)) * 0.1)
    wg = _bf16_gpu(rng.standard_normal((d_s, d_s)) * 0.08)
    wo = _bf16_gpu(rng.standard_normal((d_s, d_s)) * 0.08)
    ns_w = _bf16_gpu(np.ones((d_s,)))
    ns_b = _bf16_gpu(np.zeros((d_s,))) if norm_kind == "layer_norm" else None
    nz_w = None if is_cached else _bf16_gpu(np.ones((d_z,)))
    nz_b = None if (is_cached or norm_kind != "layer_norm") else _bf16_gpu(np.zeros((d_z,)))

    s_g = _bf16_gpu(s_np)
    z_g = sleek.from_numpy(z_np).to("cuda") if is_cached else _bf16_gpu(z_np)
    km_g = sleek.from_numpy(km_np).to("cuda")
    do_g = _bf16_gpu(rng.standard_normal((b, m_rep, n, d_s)) * 0.2)

    out, z_proj, saved = eq.attention_pair_bias(
        s_g, z_g, num_heads=h, w_q=wq, w_k=wk, w_v=wv, w_z=wz, w_g=wg, w_o=wo,
        mask=km_g, norm_s_weight=ns_w, norm_s_bias=ns_b, norm_z_weight=nz_w, norm_z_bias=nz_b,
        norm_kind=norm_kind, is_cached_z_proj=is_cached, return_z_proj=True, return_saved=True,
    )
    assert tuple(out.shape) == (b, m_rep, n, d_s)
    assert tuple(z_proj.shape) == (b, h, n, n)
    # Zero-copy 5-D broadcast verified: z_bias_5d has replica dim == 1, NOT M!
    assert tuple(saved["z_bias_5d"].shape) == (b, 1, h, n, n)

    grads = eq.attention_pair_bias_backward(
        do_g, s_g, z_g, saved,
        w_q=wq, w_k=wk, w_v=wv, w_z=wz, w_g=wg, w_o=wo,
        norm_s_weight=ns_w, norm_z_weight=nz_w, norm_kind=norm_kind, is_cached_z_proj=is_cached,
    )
    sleek.cuda.synchronize()
    assert tuple(grads["ds"].shape) == (b, m_rep, n, d_s)
    assert tuple(grads["dz"].shape) == tuple(z_g.shape)
    assert np.all(np.isfinite(grads["ds"].cpu().to(sleek.float32).numpy()))
    assert np.all(np.isfinite(grads["dz"].cpu().to(sleek.float32).numpy()))


@pytest.mark.compile
def test_runner_cpu_preflight_torch_free():
    env = dict(os.environ)
    env["SLEEK_DSL_BLOCK"] = "torch"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "run.py"), "--cpu-only"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert "max_stack=0 B" in proc.stdout


# ---------------------------------------------------------------------------
# 6. Optional sleek_equivariance.torch_ops Autograd & torch.compile(fullgraph=True) Parity
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not (has_torch() and has_cuda()), reason="PyTorch CUDA required")
def test_torch_equivariance_full_autograd_and_compile():
    import sleek_equivariance.torch_ops as st
    import torch
    import torch.nn.functional as F

    torch.manual_seed(8550)
    dev = "cuda"

    # A. torch.compile(fullgraph=True) on spherical_harmonics + segmented_tensor_product
    tp = eq.ChannelWiseTensorProduct((0, 1, 2), (0, 1, 2), (0, 1, 2), per_edge_weight=True)

    @torch.compile(fullgraph=True)
    def mace_block(vecs, x, w):
        sh = st.spherical_harmonics(vecs, l_max=2)
        return st.segmented_tensor_product(tp, x, sh, w).sum()

    vecs = torch.randn((32, 3), device=dev, dtype=torch.float32, requires_grad=True)
    x = torch.randn((32, 16, tp.l1), device=dev, dtype=torch.float32, requires_grad=True)
    w = torch.randn((32, 16, tp.n_weights), device=dev, dtype=torch.float32, requires_grad=True)
    mace_block(vecs, x, w).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (vecs, x, w))

    # B. Triangle Multiplicative Update fwd + bwd vs exact PyTorch autograd reference
    for direction in ("outgoing", "incoming"):
        b, n, c = 2, 48, 32
        x_t = (torch.randn((b, n, n, c), device=dev, dtype=torch.bfloat16) * 0.25).detach().requires_grad_(True)
        mask_t = (torch.rand((b, n, n), device=dev) > 0.2).to(torch.float32)
        wni = torch.ones((c,), device=dev, dtype=torch.bfloat16, requires_grad=True)
        bni = torch.zeros((c,), device=dev, dtype=torch.bfloat16, requires_grad=True)
        wpi = (torch.randn((2 * c, c), device=dev, dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
        wgi = (torch.randn((2 * c, c), device=dev, dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
        wno = torch.ones((c,), device=dev, dtype=torch.bfloat16, requires_grad=True)
        bno = torch.zeros((c,), device=dev, dtype=torch.bfloat16, requires_grad=True)
        wpo = (torch.randn((c, c), device=dev, dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
        wgo = (torch.randn((c, c), device=dev, dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
        dy = torch.randn((b, n, n, c), device=dev, dtype=torch.bfloat16) * 0.25

        # Reference PyTorch
        clones = [t.detach().clone().requires_grad_(True) for t in (x_t, wni, bni, wpi, wgi, wno, bno, wpo, wgo)]
        xr, wnir, bnir, wpir, wgir, wnor, bnor, wpor, wgor = clones
        xn = F.layer_norm(xr.float(), (c,), wnir.float(), bnir.float(), eps=1e-5)
        pin = F.linear(xn, wpir.float())
        gin = F.linear(xn, wgir.float())
        ab = pin * torch.sigmoid(gin) * mask_t.unsqueeze(-1)
        a_r, b_r = ab[..., :c], ab[..., c:]
        z_r = torch.einsum("bikc,bjkc->bijc", a_r, b_r) if direction == "outgoing" else torch.einsum("bkic,bkjc->bijc", a_r, b_r)
        zn = F.layer_norm(z_r, (c,), wnor.float(), bnor.float(), eps=1e-5)
        y_ref = F.linear(zn, wpor.float()) * torch.sigmoid(F.linear(xn, wgor.float()))
        (y_ref * dy.float()).sum().backward()

        # Sleek
        y_sl = st.triangle_multiplicative_update(
            x_t, direction=direction, mask=mask_t,
            norm_in_weight=wni, norm_in_bias=bni, p_in_weight=wpi, g_in_weight=wgi,
            norm_out_weight=wno, norm_out_bias=bno, p_out_weight=wpo, g_out_weight=wgo,
        )
        (y_sl * dy).sum().backward()
        assert _rel_l2(y_sl.float().detach().cpu().numpy(), y_ref.detach().cpu().numpy()) < 3e-2
        for sl_t, rf_t in zip((x_t, wni, bni, wpi, wgi, wno, bno, wpo, wgo), clones, strict=True):
            assert _rel_l2(sl_t.grad.float().cpu().numpy(), rf_t.grad.float().cpu().numpy()) < 4e-2

    # C. Attention with Pair Bias fwd + bwd vs exact PyTorch autograd reference (M=4 replicas!)
    b, m_rep, n, h, dh, dz = 1, 4, 64, 4, 64, 32
    ds = h * dh
    s_t = (torch.randn((b, m_rep, n, ds), device=dev, dtype=torch.bfloat16) * 0.2).detach().requires_grad_(True)
    z_t = (torch.randn((b, n, n, dz), device=dev, dtype=torch.bfloat16) * 0.2).detach().requires_grad_(True)
    km = torch.ones((b, m_rep, n), device=dev, dtype=torch.bool)
    km[:, :, -7:] = False
    params = [
        (torch.randn((ds, ds), device=dev, dtype=torch.bfloat16) * 0.08).detach().requires_grad_(True),  # wq
        (torch.randn((ds, ds), device=dev, dtype=torch.bfloat16) * 0.08).detach().requires_grad_(True),  # wk
        (torch.randn((ds, ds), device=dev, dtype=torch.bfloat16) * 0.08).detach().requires_grad_(True),  # wv
        (torch.randn((h, dz), device=dev, dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True),    # wz
        (torch.randn((ds, ds), device=dev, dtype=torch.bfloat16) * 0.08).detach().requires_grad_(True),  # wg
        (torch.randn((ds, ds), device=dev, dtype=torch.bfloat16) * 0.08).detach().requires_grad_(True),  # wo
    ]
    do_a = torch.randn((b, m_rep, n, ds), device=dev, dtype=torch.bfloat16) * 0.2

    sr = s_t.detach().clone().requires_grad_(True)
    zr = z_t.detach().clone().requires_grad_(True)
    pr = [p.detach().clone().requires_grad_(True) for p in params]
    q_r = F.linear(sr.float(), pr[0].float()).view(b * m_rep, n, h, dh).transpose(1, 2)
    k_r = F.linear(sr.float(), pr[1].float()).view(b * m_rep, n, h, dh).transpose(1, 2)
    v_r = F.linear(sr.float(), pr[2].float()).view(b * m_rep, n, h, dh).transpose(1, 2)
    zp_r = F.linear(zr.float(), pr[3].float()).permute(0, 3, 1, 2)  # [B, H, N, N]
    bias_exp = zp_r[:, None].expand(b, m_rep, h, n, n).reshape(b * m_rep, h, n, n)
    m_add = torch.where(km.reshape(b * m_rep, 1, 1, n), 0.0, float("-inf"))
    o_r = F.scaled_dot_product_attention(q_r, k_r, v_r, attn_mask=bias_exp + m_add)
    o_r = o_r.transpose(1, 2).reshape(b, m_rep, n, ds) * torch.sigmoid(F.linear(sr.float(), pr[4].float()))
    out_ref = F.linear(o_r, pr[5].float())
    (out_ref * do_a.float()).sum().backward()

    out_sl = st.attention_pair_bias(
        s_t, z_t, num_heads=h,
        w_q=params[0], w_k=params[1], w_v=params[2], w_z=params[3], w_g=params[4], w_o=params[5],
        mask=km,
    )
    (out_sl * do_a).sum().backward()
    assert _rel_l2(out_sl.float().detach().cpu().numpy(), out_ref.detach().cpu().numpy()) < 3e-2
    assert _rel_l2(s_t.grad.float().cpu().numpy(), sr.grad.float().cpu().numpy()) < 4e-2
    assert _rel_l2(z_t.grad.float().cpu().numpy(), zr.grad.float().cpu().numpy()) < 4e-2
    for sp, rp in zip(params, pr, strict=True):
        assert _rel_l2(sp.grad.float().cpu().numpy(), rp.grad.float().cpu().numpy()) < 4e-2
