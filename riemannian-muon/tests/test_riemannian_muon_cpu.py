# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-CPU zero-PyTorch verification suite for the 6-Way Blackwell Riemannian Muon Shootout.

Run with:
    SLEEK_DSL_BLOCK=torch pytest -q tests/test_riemannian_muon_cpu.py
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import bench  # noqa: E402
import optimizers  # noqa: E402
import oracle  # noqa: E402
import ptx_spectral  # noqa: E402
import run_modal  # noqa: E402
import sleek.autograd as ag  # noqa: E402
import sleek_ptx  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Zero-PyTorch & Zero Private Import Guardrails
# ---------------------------------------------------------------------------


def test_zero_pytorch_and_zero_private_sleek_imports() -> None:
    """Verify no module in riemannian-muon imports torch or any private sleek._* symbol."""
    assert "torch" not in sys.modules, "PyTorch must never be imported in core CPU tests"
    py_files = sorted(EXP_DIR.glob("*.py")) + sorted((EXP_DIR / "tests").glob("*.py"))
    assert len(py_files) >= 6
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"{path}: forbidden torch import {alias.name}"
                    assert not alias.name.startswith("sleek._"), f"{path}: forbidden private import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("torch"), f"{path}: forbidden torch import {node.module}"
                assert not node.module.startswith("sleek._"), f"{path}: forbidden private import {node.module}"


# ---------------------------------------------------------------------------
# 2. Pure-PTX 8.8 0 B-Spill & sleek_ptx fence_lint Preflight Across Blackwell
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", ptx_spectral.BLACKWELL_TARGETS)
def test_ptx_zero_spill_and_fence_lint_all_blackwell_targets(target: str) -> None:
    """Every pure-PTX 8.8 spectral/manifold kernel compiles with 0 B spills and passes sleek_ptx fence_lint."""
    records = ptx_spectral.compile_all_spectral_kernels(
        targets=(target,),
        dtypes=("bfloat16", "float32"),
        allow_spill=False,
        include_bytes=True,
    )
    assert len(records) == 31, f"Expected 31 kernels per target, got {len(records)}"
    for rec in records:
        assert rec["target"] == target
        assert rec["stack_bytes"] == 0, f"{rec['name']} spilled stack: {rec}"
        assert rec["spill_stores"] == 0 and rec["spill_loads"] == 0, f"{rec['name']} spilled: {rec}"
        assert rec["regs"] > 0 and rec["cubin_bytes"] > 0
        assert rec["fence_lint_diagnostics"] == 0
        assert rec["fence_lint_verdict"] != "fail"
        # Explicit sleek_ptx.fence_lint / lint_text re-check on raw PTX text
        reports = sleek_ptx.lint_text(rec["ptx"])
        assert sleek_ptx.diagnostics(reports) == []
        assert sleek_ptx.verdict(reports) != "fail"
        assert ".version 8.8" in rec["ptx"]
        assert f".target {target}" in rec["ptx"]


def test_upper_triangle_symmetry_cta_and_flop_reduction() -> None:
    """Verify upper-triangle tile launches cut symmetric Gram CTAs by ~50% and Gram-NS cuts FFN FLOPs."""
    for dim in (64, 256, 1024):
        t = (dim + ptx_spectral.TILE_MN - 1) // ptx_spectral.TILE_MN
        tri = ptx_spectral.upper_tri_tile_count(dim, ptx_spectral.TILE_MN)
        assert tri == t * (t + 1) // 2
        assert tri < t * t

    # For M=1024 (T=32): 528 vs 1024 -> 48.44% fewer CTAs
    assert ptx_spectral.upper_tri_tile_count(1024, 32) == 528

    # For 1024x4096 Transformer FFN with K=5 and restart=(2,):
    f_gen = oracle.compute_standard_ns_flops(1024, 4096, 5, exploit_symmetry=False)
    f_sym = oracle.compute_standard_ns_flops(1024, 4096, 5, exploit_symmetry=True)
    f_gns = oracle.compute_gram_ns_flops(1024, 4096, 5, restart_steps=(2,), exploit_symmetry=True)
    assert f_sym < 0.75 * f_gen
    assert f_gns < 0.80 * f_sym
    assert f_gns < 0.60 * f_gen


# ---------------------------------------------------------------------------
# 3. Quantitative Polar Express vs Vanilla NS & Gram-NS Restart Proofs
# ---------------------------------------------------------------------------


def test_polar_express_remez_matches_published_arxiv_2505_16932_table() -> None:
    """Exact Remez solver reproduces published arXiv:2505.16932 coefficients to < 1e-12."""
    sched = oracle.polar_express_schedule(6, lower_bound=1e-3, safety_factor=1.0)
    for idx in range(6):
        for j in range(3):
            assert abs(sched[idx][j] - oracle.POLAR_EXPRESS_PAPER_COEFFS[idx][j]) < 1e-12


@pytest.mark.parametrize("emulate_bf16", [False, True])
@pytest.mark.parametrize("kappa", [10.0, 100.0, 10000.0])
@pytest.mark.parametrize("num_iters", [4, 5])
def test_polar_express_beats_vanilla_ns_on_ill_conditioned_spectra(
    emulate_bf16: bool,
    kappa: float,
    num_iters: int,
) -> None:
    """Polar Express strictly beats Vanilla Muon NS in 4-5 steps across kappa in {10, 1e2, 1e4}."""
    mat, uv_true = oracle.make_ill_conditioned_matrix(64, 128, kappa, seed=42)
    van_sched = [oracle.VANILLA_MUON_COEFFS] * num_iters
    pe_sched = oracle.polar_express_schedule(num_iters, safety_factor=1.01)

    u_van = oracle.newton_schulz_polar(mat, van_sched, safety_factor=1.0, emulate_bf16=emulate_bf16)
    u_pe = oracle.newton_schulz_polar(mat, pe_sched, safety_factor=1.01, emulate_bf16=emulate_bf16)

    orth_van = oracle.orthogonality_error(u_van)
    orth_pe = oracle.orthogonality_error(u_pe)
    dist_van = oracle.polar_distance(u_van, uv_true)
    dist_pe = oracle.polar_distance(u_pe, uv_true)

    assert orth_pe < orth_van, f"PE orth ({orth_pe}) did not beat Vanilla ({orth_van})"
    assert dist_pe < dist_van, f"PE dist ({dist_pe}) did not beat Vanilla ({dist_van})"
    if num_iters == 5 and kappa <= 100.0:
        # At K=5 on kappa <= 100, Polar Express achieves >10x lower orthogonality error even in BF16!
        assert orth_pe < 0.05 * orth_van


def test_gram_ns_periodic_restart_cures_bf16_divergence() -> None:
    """Periodic Gram restarting stabilizes BF16 Gram-NS where unrestarted BF16 Gram-NS explodes."""
    pe_sched = oracle.polar_express_schedule(5, safety_factor=1.01)
    for kappa in (100.0, 10000.0):
        mat, uv_true = oracle.make_ill_conditioned_matrix(64, 128, kappa, seed=77)
        u_restarted = oracle.gram_newton_schulz_polar(
            mat, pe_sched, restart_steps=(2,), safety_factor=1.01, emulate_bf16=True
        )
        u_no_restart = oracle.gram_newton_schulz_polar(
            mat, pe_sched, restart_steps=(), safety_factor=1.01, emulate_bf16=True
        )
        err_ok = oracle.orthogonality_error(u_restarted)
        err_bad = oracle.orthogonality_error(u_no_restart)
        assert err_bad > 10.0, f"Expected unrestarted BF16 Gram-NS blow-up at kappa={kappa}, got {err_bad}"
        assert err_ok < 0.65, f"Restarted BF16 Gram-NS failed to stabilize at kappa={kappa}: {err_ok}"
        assert oracle.polar_distance(u_restarted, uv_true) < oracle.polar_distance(u_no_restart, uv_true)


def test_gram_ns_matches_standard_ns_in_float64() -> None:
    """In exact float64 arithmetic, Gram-NS is algebraically identical to standard Polar Express NS."""
    mat, _ = oracle.make_ill_conditioned_matrix(48, 96, 100.0, seed=19)
    pe_sched = oracle.polar_express_schedule(5, safety_factor=1.01)
    u_std = oracle.newton_schulz_polar(mat, pe_sched, safety_factor=1.01, emulate_bf16=False)
    u_gns = oracle.gram_newton_schulz_polar(mat, pe_sched, restart_steps=(2,), safety_factor=1.01, emulate_bf16=False)
    np.testing.assert_allclose(u_gns, u_std, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 4. Riemannian Stiefel (iMuon & Skewon) & Oblique (Mano) Invariance Proofs
# ---------------------------------------------------------------------------


def test_stiefel_and_oblique_tangent_geometry_identities() -> None:
    """Verify exact tangent-space orthogonality & Skewon closed-form Cayley vs Wen-Yin SMW identity."""
    rng = np.random.default_rng(1234)
    w_tall = oracle.make_stiefel_init(48, 32, seed=1)
    g_tall = rng.standard_normal((48, 32))

    # Standard Stiefel tangent projection
    t_proj = oracle.stiefel_tangent_project_f64(w_tall, g_tall)
    assert oracle.stiefel_tangency_error(w_tall, t_proj) < 1e-13

    # iMuon intrinsic tangent direction
    xi_imuon = oracle.imuon_tangent_exact_f64(w_tall, g_tall)
    assert oracle.stiefel_tangency_error(w_tall, xi_imuon) < 1e-13
    # Must be a descent direction (<G, xi*> < 0)
    assert float(np.sum(g_tall * xi_imuon)) < 0.0

    # Skewon closed-form tangent direction
    y_skew, t_skew = oracle.skewon_tangent_exact_f64(w_tall, g_tall)
    assert np.linalg.norm(y_skew + y_skew.T, "fro") < 1e-13
    assert oracle.stiefel_tangency_error(w_tall, t_skew) < 1e-13
    assert float(np.sum(g_tall * t_skew)) < 0.0

    # On square St(32, 32), closed-form Skewon Cayley (0 inversions) == exact Wen-Yin SMW Cayley!
    w_sq = oracle.make_stiefel_init(32, 32, seed=5)
    g_sq = rng.standard_normal((32, 32))
    y_sq, t_sq = oracle.skewon_tangent_exact_f64(w_sq, g_sq)
    w_closed = oracle.skewon_closed_cayley_retract_f64(w_sq, y_sq, 0.25)
    w_wy = oracle.stiefel_cayley_retract_f64(w_sq, t_sq, 0.25)
    np.testing.assert_allclose(w_closed, w_wy, rtol=1e-13, atol=1e-13)
    assert oracle.stiefel_error(w_closed) < 1e-13

    # Oblique manifold Mano tangent orthogonality & unit-column preservation
    w_ob = oracle.make_oblique_init(48, 32, seed=9)
    m0 = np.zeros_like(w_ob)
    w_new, _m_new, t_ob = oracle.mano_oblique_step_f64(w_ob, g_tall, m0, lr=0.1, beta=0.9)
    assert oracle.oblique_tangency_error(w_ob, t_ob) < 1e-13
    assert oracle.oblique_error(w_new)["max_col_norm_err"] < 1e-14


@pytest.mark.parametrize("retraction", ["polar", "cayley"])
def test_imuon_50step_stiefel_manifold_preservation(retraction: str) -> None:
    """iMuon preserves St(48, 32) to < 1e-12 over 50 optimization steps while minimizing Procrustes loss."""
    w_star = oracle.make_stiefel_init(48, 32, seed=101)
    w = oracle.make_stiefel_init(48, 32, seed=102)
    opt = optimizers.IMuon({"w": w}, lr=0.05, momentum=0.8, retraction=retraction)
    loss0 = 0.5 * float(np.sum((w - w_star) ** 2))
    max_err = 0.0
    for _ in range(50):
        opt.step({"w": w - w_star})
        max_err = max(max_err, oracle.stiefel_error(w))
    loss50 = 0.5 * float(np.sum((w - w_star) ** 2))
    assert max_err < 1e-12, f"IMuon({retraction}) drifted off Stiefel manifold: {max_err}"
    assert loss50 < 0.05 * loss0, f"IMuon({retraction}) failed to converge: {loss0} -> {loss50}"


@pytest.mark.parametrize("retraction", ["cayley", "geodesic"])
def test_skewon_50step_stiefel_manifold_preservation(retraction: str) -> None:
    """Skewon preserves St(48, 32) to < 1e-12 over 50 steps using closed-form Cayley/geodesic retraction."""
    w_star = oracle.make_stiefel_init(48, 32, seed=103)
    w = oracle.make_stiefel_init(48, 32, seed=104)
    opt = optimizers.Skewon({"w": w}, lr=0.05, momentum=0.8, retraction=retraction, polish_steps=2)
    loss0 = 0.5 * float(np.sum((w - w_star) ** 2))
    max_err = 0.0
    for _ in range(50):
        opt.step({"w": w - w_star})
        max_err = max(max_err, oracle.stiefel_error(w))
    loss50 = 0.5 * float(np.sum((w - w_star) ** 2))
    assert max_err < 1e-12, f"Skewon({retraction}) drifted off Stiefel manifold: {max_err}"
    assert loss50 < 0.05 * loss0, f"Skewon({retraction}) failed to converge: {loss0} -> {loss50}"


def test_mano_50step_oblique_manifold_preservation() -> None:
    """Mano preserves OB(48, 32) unit column norms to < 1e-14 over 50 optimization steps."""
    w_star = oracle.make_oblique_init(48, 32, seed=201)
    w = oracle.make_oblique_init(48, 32, seed=202)
    opt = optimizers.Mano({"w": w}, lr=0.08, momentum=0.8)
    loss0 = 0.5 * float(np.sum((w - w_star) ** 2))
    max_err = 0.0
    for _ in range(50):
        opt.step({"w": w - w_star})
        max_err = max(max_err, oracle.oblique_error(w)["max_col_norm_err"])
    loss50 = 0.5 * float(np.sum((w - w_star) ** 2))
    assert max_err < 1e-14, f"Mano drifted off Oblique manifold: {max_err}"
    assert loss50 < 0.05 * loss0, f"Mano failed to converge: {loss0} -> {loss50}"


# ---------------------------------------------------------------------------
# 5. StaticArenaOptimizer, Trainer, Checkpoint & Offline Bundle Contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("opt_name", list(optimizers.ALL_OPTIMIZER_CLASSES))
def test_static_arena_optimizer_contract_and_trainer_integration(opt_name: str) -> None:
    """Every optimizer obeys StaticArenaOptimizer, checkpointing, clipping, plan_memory, and ag.Trainer."""
    cls = optimizers.ALL_OPTIMIZER_CLASSES[opt_name]
    assert issubclass(cls, ag.StaticArenaOptimizer)

    rng = np.random.default_rng(55)
    x_np = rng.standard_normal((16, 32)).astype(np.float32)
    y_np = rng.standard_normal((16, 32)).astype(np.float32)

    def loss_fn(w: Any, b: Any, x: Any, y: Any) -> Any:
        return ag.mse_loss(ag.add(ag.linear(x, w), b), y)

    p0 = {
        "w": oracle.make_stiefel_init(32, 32, seed=88).astype(np.float32),
        "b": np.zeros((32,), dtype=np.float32),
    }
    tr = ag.Trainer(
        loss_fn,
        params=p0,
        batch_specs={"x": ((16, 32), "float32"), "y": ((16, 32), "float32")},
        optimizer=lambda p, _c=cls: _c(p, lr=0.03, max_grad_norm=1.0),
    )
    l0 = float(tr.step({"x": x_np, "y": y_np}))
    l1 = float(tr.step({"x": x_np, "y": y_np}))
    assert l1 < l0
    assert tr.optimizer.grad_norm() > 0.0
    assert tr.optimizer.step_count == 2
    assert tr.optimizer.state_bytes > 0
    assert cls.__name__ in tr.optimizer.explain()

    # Zero-pickle state_dict / load_state_dict exact round-trip
    sd = tr.optimizer.state_dict()
    assert all(isinstance(v, np.ndarray) for v in sd.values())
    tr.optimizer.set_lr(0.015)
    assert abs(tr.optimizer.lr - 0.015) < 1e-9
    tr.optimizer.load_state_dict(sd)
    assert tr.optimizer.step_count == 2
    assert abs(tr.optimizer.lr - 0.03) < 1e-6

    # Pure-CPU Trainer.plan_memory integration
    plan = ag.Trainer.plan_memory(
        loss_fn,
        param_specs={"w": ((256, 256), "bfloat16"), "b": ((256,), "bfloat16")},
        batch_specs={"x": ((16, 256), "bfloat16"), "y": ((16, 256), "bfloat16")},
        device="b200",
        optimizer=cls,
    )
    assert plan["fits"] is True
    assert plan["optimizer_state_bytes"] == cls.estimate_state_bytes(
        {"w": ((256, 256), "bfloat16"), "b": ((256,), "bfloat16")}
    )


@pytest.mark.compile
def test_modal_build_only_bundle_and_bench_compile_only(tmp_path: Path) -> None:
    """Air-gapped sm_100f bundle builds cleanly on CPU ($0.00) with 0 B spills, and bench --compile-only passes."""
    bundle_dir = tmp_path / "modal_bundle_sm100f"
    meta = run_modal.build_bundle(bundle_dir, target="sm_100f")
    assert meta["target"] == "sm_100f"
    assert meta["cubin_files"] >= 31
    assert all(rec["stack_bytes"] == 0 for rec in meta["compiled"])
    assert (bundle_dir / "bundle_meta.json").is_file()
    assert (bundle_dir / "pkg" / "sleek" / "__init__.py").is_file()

    # Verify bench.py CPU preflight summary & JSON serialization
    out_json = tmp_path / "cpu_report.json"
    rc = bench.main(["--compile-only", "--out", str(out_json)])
    assert rc == 0
    assert out_json.is_file()
