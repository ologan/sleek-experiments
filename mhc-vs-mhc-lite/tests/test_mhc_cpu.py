# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only verification suite for Pure-PTX DeepSeek mHC vs. mHC-lite (``SLEEK_DSL_BLOCK=torch`` clean)."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import oracle
import ptx_mhc
import run_modal


def test_zero_pytorch_and_public_sleek_apis_only() -> None:
    """Enforce strict zero-PyTorch and zero private ``sleek._*`` imports across every file in the experiment."""
    assert "torch" not in sys.modules

    py_files = sorted(EXP_DIR.rglob("*.py"))
    assert len(py_files) >= 5
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "torch" and not alias.name.startswith("torch."), (
                        f"Forbidden torch import in {path}: {alias.name}"
                    )
                    assert not alias.name.startswith("sleek._"), (
                        f"Forbidden private sleek._* import in {path}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "torch" and not mod.startswith("torch."), (
                    f"Forbidden torch import in {path}: from {mod}"
                )
                assert not mod.startswith("sleek._"), (
                    f"Forbidden private sleek._* import in {path}: from {mod}"
                )
                if mod == "sleek" or mod.startswith("sleek."):
                    for alias in node.names:
                        assert not alias.name.startswith("_"), (
                            f"Forbidden private sleek symbol in {path}: from {mod} import {alias.name}"
                        )
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "sleek"
                and node.attr not in ("__version__", "__file__", "__all__")
            ):
                assert not node.attr.startswith("_"), (
                    f"Forbidden private sleek attribute in {path}: sleek.{node.attr}"
                )


@pytest.mark.compile
@pytest.mark.parametrize("target", ptx_mhc.ALL_PREFLIGHT_TARGETS)
def test_ptx_zero_spill_and_fence_lint_all_targets(target: str) -> None:
    """All 20 mHC & mHC-lite pure-PTX kernels compile with 0 B spills and fence_lint PASS across 4 targets."""
    recs = ptx_mhc.compile_all_kernels(target)
    assert len(recs) == 20

    want_ver = "9.5" if target == "sm_107f" else "8.8"
    by_name = {r["name"]: r for r in recs}
    for r in recs:
        assert r["ptx_version"] == want_ver
        assert r["stack_bytes"] == 0, f"{target} {r['name']}: non-zero stack {r}"
        assert r["spill_stores"] == 0 and r["spill_loads"] == 0, f"{target} {r['name']}: spills {r}"
        assert r["fence_lint_diagnostics"] == 0, f"{target} {r['name']}: fence_lint diagnostics"
        assert r["fence_lint_verdict"] in ("pass", "vacuous")
        assert r["cubin_bytes"] > 0

    # Structural SMEM guarantees: 0 B SMEM for pure register projections; mHC-lite bwd < 1/3 SMEM of mHC bwd
    assert by_name["mhc_sinkhorn_proj_fwd"]["smem_bytes"] == 0
    assert by_name["mhc_lite_bvn_proj_fwd"]["smem_bytes"] == 0
    assert by_name["mhc_post_res_fwd/bfloat16_v2"]["smem_bytes"] == 80
    assert by_name["mhc_lite_post_res_fwd/bfloat16_v2"]["smem_bytes"] == 80
    assert by_name["mhc_lite_post_res_bwd/bfloat16_v2"]["smem_bytes"] * 3 < (
        by_name["mhc_post_res_bwd/bfloat16_v2"]["smem_bytes"]
    )


def test_ptx_s4_bit_packed_gather_tables_exact() -> None:
    """Bit-packed 30-bit forward and 4x8-bit backward S_4 tables match exact permutation matrices."""
    rng = np.random.default_rng(123)
    alpha = rng.dirichlet(np.ones(oracle.NUM_PERMS))
    h_ref = np.einsum("k,kij->ij", alpha, oracle.PERM_MATRICES_F64)

    h_sim = np.zeros((4, 4), dtype=np.float64)
    for lane in range(16):
        pack = ptx_mhc._PACKED_ENTRY_PERMS[lane]
        vals = [alpha[(pack >> (5 * s)) & 31] for s in range(6)]
        h_sim[lane // 4, lane % 4] = ((vals[0] + vals[1]) + (vals[2] + vals[3])) + (vals[4] + vals[5])
    np.testing.assert_allclose(h_sim, h_ref, rtol=1e-15, atol=1e-15)

    dh = rng.standard_normal((4, 4))
    dh_flat = dh.reshape(16)
    g_ref = np.einsum("ij,kij->k", dh, oracle.PERM_MATRICES_F64)
    g_sim = np.zeros(24, dtype=np.float64)
    for lane in range(24):
        word = ptx_mhc._PACKED_PERM_WORDS[lane >> 2]
        pbits = (word >> ((lane & 3) << 3)) & 0xFF
        b0 = dh_flat[0 + (pbits & 3)]
        b1 = dh_flat[4 + ((pbits >> 2) & 3)]
        b2 = dh_flat[8 + ((pbits >> 4) & 3)]
        b3 = dh_flat[12 + ((pbits >> 6) & 3)]
        g_sim[lane] = (b0 + b1) + (b2 + b3)
    np.testing.assert_allclose(g_sim, g_ref, rtol=1e-15, atol=1e-15)


def test_oracle_birkhoff_conservation_and_spectral_bound() -> None:
    """Verify exact doubly-stochasticity & unit spectral norm for mHC-lite and convergence/drift for mHC."""
    rng = np.random.default_rng(99)

    # 1. mHC-lite exact Birkhoff polytope conservation across extreme logit scales [0.1 .. 20.0]
    for scale in (0.1, 1.0, 5.0, 20.0):
        a = rng.normal(0.0, scale, size=(32, oracle.NUM_PERMS))
        h, alpha = oracle.bvn_mix_f64(a)
        np.testing.assert_allclose(np.sum(alpha, axis=-1), 1.0, rtol=1e-14, atol=1e-14)
        ds = oracle.doubly_stochastic_error(h)
        sb = oracle.spectral_norm_gain_bound(h, tol=1e-13)
        assert ds["is_nonnegative"] is True
        assert float(ds["max_ds_err"]) < 1e-14, f"scale={scale}: {ds}"
        assert sb["satisfies_unit_bound"] is True
        assert abs(float(sb["max_singular_value"]) - 1.0) < 1e-14

        # Closure of Birkhoff polytope under matrix multiplication
        prod = np.matmul(h[:16], h[16:])
        ds_prod = oracle.doubly_stochastic_error(prod)
        assert float(ds_prod["max_ds_err"]) < 1e-14

    # 2. DeepSeek mHC Sinkhorn-Knopp shift-invariance & monotonic convergence across t_max
    z = rng.normal(0.0, 1.0, size=(32, 4, 4))
    h_20 = oracle.sinkhorn_knopp_f64(z, num_iters=20)
    h_20_shift = oracle.sinkhorn_knopp_f64(z + 42.5, num_iters=20)
    assert isinstance(h_20, np.ndarray) and isinstance(h_20_shift, np.ndarray)
    np.testing.assert_allclose(h_20, h_20_shift, rtol=1e-13, atol=1e-13)

    errs_by_t = []
    for t in (1, 5, 10, 20, 100):
        ht = oracle.sinkhorn_knopp_f64(z, num_iters=t)
        assert isinstance(ht, np.ndarray)
        errs_by_t.append(float(oracle.doubly_stochastic_error(ht)["max_ds_err"]))
    assert errs_by_t[0] > errs_by_t[1] > errs_by_t[2] > errs_by_t[3] > errs_by_t[4]
    assert errs_by_t[3] < 1e-3  # finite t=20 leaves O(1e-4) worst-case gap across 32 random 4x4 matrices
    assert errs_by_t[4] < 1e-11  # asymptotic convergence at t=100
    sb_sk = oracle.spectral_norm_gain_bound(h_20, tol=1e-3)
    assert sb_sk["satisfies_unit_bound"] is True

    # 3. Sharp/ill-conditioned logits expose finite-iteration Sinkhorn gap vs. exact mHC-lite
    z_sharp = rng.normal(0.0, 4.0, size=(32, 4, 4))
    z_sharp[:, 0, 1] += 6.0
    z_sharp[:, 1, 0] -= 6.0
    h_sk_sharp = oracle.sinkhorn_knopp_f64(z_sharp, num_iters=20)
    assert isinstance(h_sk_sharp, np.ndarray)
    assert float(oracle.doubly_stochastic_error(h_sk_sharp)["max_ds_err"]) > 1e-4


def test_oracle_finite_difference_gradcheck_all_paths() -> None:
    """Central finite-difference gradcheck passes to ~1e-9 across Sinkhorn, BvN, pre, post_res, and full layers."""
    rng = np.random.default_rng(2026)
    m, d = 3, 5
    x = rng.normal(0.0, 0.8, size=(m, 4, d))
    y = rng.normal(0.0, 0.8, size=(m, d))
    z = rng.normal(0.0, 1.5, size=(m, 4, 4))
    a = rng.normal(0.0, 1.5, size=(m, 24))
    h_pre = rng.normal(0.0, 1.0, size=(m, 4))
    h_post = rng.normal(0.0, 1.0, size=(m, 4))
    w_out = rng.normal(0.0, 0.7, size=(m, 4, d))
    w_mat = rng.normal(0.0, 0.7, size=(m, 4, 4))

    # 1. Pure Sinkhorn-Knopp adjoint for t_max in {1, 5, 20} (including large positive shift!)
    for t in (1, 5, 20):
        z_test = z + (25.0 if t == 20 else 0.0)
        dz = oracle.sinkhorn_knopp_bwd_f64(w_mat, z_test, num_iters=t)
        gc = oracle.finite_difference_gradcheck(
            lambda inp, _t=t: float(np.sum(oracle.sinkhorn_knopp_f64(inp["z"], num_iters=_t) * w_mat)),
            {"z": dz},
            {"z": z_test},
        )
        assert gc["passed"], f"Sinkhorn t={t} gradcheck failed: {gc}"

    # 2. Pure 24-perm BvN adjoint
    da = oracle.bvn_mix_bwd_f64(w_mat, a)
    gc_bvn = oracle.finite_difference_gradcheck(
        lambda inp: float(np.sum(oracle.bvn_mix_f64(inp["a"])[0] * w_mat)),
        {"a": da},
        {"a": a},
    )
    assert gc_bvn["passed"], gc_bvn

    # 3. Post+Res mHC (t_max=20)
    dx, dy, dz_pr, dhp_pr = oracle.mhc_post_res_bwd_f64(w_out, x, y, z, h_post, num_iters=20)
    gc_pr = oracle.finite_difference_gradcheck(
        lambda inp: float(
            np.sum(
                oracle.mhc_post_res_fwd_f64(inp["x"], inp["y"], inp["z"], inp["h_post"], num_iters=20)[0] * w_out
            )
        ),
        {"x": dx, "y": dy, "z": dz_pr, "h_post": dhp_pr},
        {"x": x, "y": y, "z": z, "h_post": h_post},
    )
    assert gc_pr["passed"], gc_pr

    # 4. Post+Res mHC-lite (24-perm BvN)
    dx_l, dy_l, da_l, dhp_l = oracle.mhc_lite_post_res_bwd_f64(w_out, x, y, a, h_post)
    gc_prl = oracle.finite_difference_gradcheck(
        lambda inp: float(
            np.sum(oracle.mhc_lite_post_res_fwd_f64(inp["x"], inp["y"], inp["a"], inp["h_post"])[0] * w_out)
        ),
        {"x": dx_l, "y": dy_l, "a": da_l, "h_post": dhp_l},
        {"x": x, "y": y, "a": a, "h_post": h_post},
    )
    assert gc_prl["passed"], gc_prl

    # 5. Full layers: x_out = H_res @ x + H_post^T @ tanh(H_pre @ x)
    bwd_mhc = oracle.mhc_full_layer_bwd_f64(w_out, x, z, h_pre, h_post, num_iters=20)
    gc_full_mhc = oracle.finite_difference_gradcheck(
        lambda inp: float(
            np.sum(
                oracle.mhc_full_layer_fwd_f64(
                    inp["x"], inp["z"], inp["h_pre"], inp["h_post"], num_iters=20
                )["x_out"]
                * w_out
            )
        ),
        {
            "x": bwd_mhc["dx"],
            "z": bwd_mhc["dh_res_logits"],
            "h_pre": bwd_mhc["dh_pre_logits"],
            "h_post": bwd_mhc["dh_post_logits"],
        },
        {"x": x, "z": z, "h_pre": h_pre, "h_post": h_post},
    )
    assert gc_full_mhc["passed"], gc_full_mhc

    bwd_lite = oracle.mhc_lite_full_layer_bwd_f64(w_out, x, a, h_pre, h_post)
    gc_full_lite = oracle.finite_difference_gradcheck(
        lambda inp: float(
            np.sum(
                oracle.mhc_lite_full_layer_fwd_f64(inp["x"], inp["a"], inp["h_pre"], inp["h_post"])["x_out"]
                * w_out
            )
        ),
        {
            "x": bwd_lite["dx"],
            "a": bwd_lite["da_logits"],
            "h_pre": bwd_lite["dh_pre_logits"],
            "h_post": bwd_lite["dh_post_logits"],
        },
        {"x": x, "a": a, "h_pre": h_pre, "h_post": h_post},
    )
    assert gc_full_lite["passed"], gc_full_lite

    # Non-vacuity guard: mismatched keys must raise ValueError
    with pytest.raises(ValueError, match="not found in inputs"):
        oracle.finite_difference_gradcheck(lambda inp: 0.0, {"wrong_key": np.zeros(1)}, {"x": np.zeros(1)})


def test_64layer_residual_signal_amplification_stability() -> None:
    """Unconstrained HC explodes over 64 layers; mHC stabilizes normal logits; mHC-lite is exact at ALL scales."""
    st = oracle.stability_64layer_study(num_layers=64, sinkhorn_iters=20, logit_scales=(1.0, 4.0), seed=2026)

    hc = st["unconstrained_hc"]
    assert hc["final_amax_fwd_gain"] > 50.0, f"Expected unconstrained HC explosion, got {hc}"
    assert hc["final_spectral_norm"] > 50.0

    s1_mhc = st["by_logit_scale"]["sigma_1"]["mhc_sinkhorn"]
    s1_lite = st["by_logit_scale"]["sigma_1"]["mhc_lite_bvn"]
    assert s1_mhc["final_amax_fwd_gain"] < 1.001
    assert s1_mhc["final_spectral_norm"] < 1.001
    assert s1_lite["final_composite_ds_err"] < 1e-13
    assert abs(s1_lite["final_amax_fwd_gain"] - 1.0) < 1e-13
    assert abs(s1_lite["final_amax_bwd_gain"] - 1.0) < 1e-13
    assert abs(s1_lite["final_spectral_norm"] - 1.0) < 1e-13

    # Under sharp/adversarial sigma=4.0 logits, 20-step Sinkhorn accumulates measurable Birkhoff drift,
    # whereas mHC-lite stays exact to machine epsilon across all 64 layers.
    s4_mhc = st["by_logit_scale"]["sigma_4"]["mhc_sinkhorn"]
    s4_lite = st["by_logit_scale"]["sigma_4"]["mhc_lite_bvn"]
    assert s4_mhc["final_composite_ds_err"] > 1e-4
    assert s4_lite["final_composite_ds_err"] < 1e-13
    assert abs(s4_lite["final_amax_fwd_gain"] - 1.0) < 1e-13
    assert abs(s4_lite["final_spectral_norm"] - 1.0) < 1e-13


@pytest.mark.compile
def test_modal_cpu_bundle_build_and_offline_cache_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Air-gapped Modal sm_100f bundle builds on CPU ($0.00) and achieves 100% cache hit under SLEEK_PTX_OFFLINE=1."""
    bundle_dir = tmp_path / "mhc_bundle"
    meta = run_modal.build_bundle(bundle_dir, target="sm_100f")
    assert meta["target"] == "sm_100f"
    assert meta["cubin_files"] == 20
    assert (bundle_dir / "bundle_meta.json").is_file()
    assert (bundle_dir / "pkg" / "sleek" / "__init__.py").is_file()
    assert (bundle_dir / "pkg" / "sleek_ptx" / "__init__.py").is_file()

    # Prove 100% offline cache hit with ptxas forbidden!
    monkeypatch.setenv("SLEEK_PTX_CUBIN_CACHE", str(bundle_dir / "cubins"))
    monkeypatch.setenv("SLEEK_PTX_OFFLINE", "1")
    recs = ptx_mhc.compile_all_kernels("sm_100f")
    assert len(recs) == 20
    assert all(r["stack_bytes"] == 0 for r in recs)
