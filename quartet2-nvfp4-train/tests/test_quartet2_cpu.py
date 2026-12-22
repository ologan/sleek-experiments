# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-CPU verification suite ($0.00, zero GPU, zero PyTorch) for Quartet II NVFP4 Training."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import oracle  # noqa: E402
import ptx_nvfp4_glue as glue  # noqa: E402
import run_modal  # noqa: E402
import train_step as ts  # noqa: E402


def test_zero_pytorch_and_no_private_sleek_imports() -> None:
    """Enforce strict zero-PyTorch (`SLEEK_DSL_BLOCK=torch`) and zero `sleek._*` private imports."""
    assert "torch" not in sys.modules

    py_files = sorted(ROOT.rglob("*.py"))
    assert len(py_files) >= 5
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"Forbidden torch import in {path}: {alias.name}"
                    assert not any(
                        part.startswith("_") for part in alias.name.split(".")[1:] if alias.name.startswith("sleek.")
                    ), f"Forbidden private sleek import in {path}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("torch"), f"Forbidden torch import in {path}: {node.module}"
                if node.module == "sleek" or node.module.startswith("sleek."):
                    parts = node.module.split(".")[1:]
                    assert not any(p.startswith("_") for p in parts), f"Private sleek import in {path}: {node.module}"
                    for alias in node.names:
                        assert not alias.name.startswith("_"), (
                            f"Private sleek symbol import in {path}: from {node.module} import {alias.name}"
                        )


def test_h16_orthogonality_and_rht_invertibility() -> None:
    """Verify `H16^T H16 == I_16`, `H16 == H16^T`, and exact GEMM invariance `(A R)(B R)^T == A B^T`."""
    h16 = oracle.hadamard_16()
    assert h16.shape == (16, 16)
    np.testing.assert_allclose(h16, h16.T, atol=1e-15)
    np.testing.assert_allclose(h16.T @ h16, np.eye(16), atol=1e-14)

    rng = np.random.default_rng(2026)
    a = rng.standard_normal((32, 64))
    b = rng.standard_normal((48, 64))
    mask = 0xB4D3
    ar = oracle.apply_rht_16(a, mask, inverse=False)
    br = oracle.apply_rht_16(b, mask, inverse=False)
    a_back = oracle.apply_rht_16(ar, mask, inverse=True)
    np.testing.assert_allclose(a_back, a, atol=1e-13)
    np.testing.assert_allclose(ar @ br.T, a @ b.T, atol=1e-12)


@pytest.mark.parametrize(
    ("rows", "groups", "expect_zero_pad"),
    [
        (128, 4, True),
        (256, 16, True),
        (512, 64, True),
        (16, 4, False),
        (17, 3, False),
        (129, 5, False),
        (300, 11, False),
    ],
)
def test_128x4_tcgen05_swizzle_bijection_and_round_trip(rows: int, groups: int, expect_zero_pad: bool) -> None:
    """Verify exact Blackwell `128x4` `tcgen05` `SfAtom` swizzle bijection & round-trip."""
    rep = oracle.verify_swizzle_bijection(rows, groups)
    assert rep["injective"] is True
    assert rep["coords_inverse_exact"] is True
    assert rep["round_trip_exact"] is True
    assert rep["zero_padding_bijection"] is expect_zero_pad


def test_2d_16x16_weight_bit_exact_transpose_parity() -> None:
    """2D `16x16` block-scaled weight quantization yields bit-identical `W` and `W^T`."""
    rng = np.random.default_rng(99)
    w = rng.standard_normal((64, 128)) * 0.4
    w2d = oracle.quantize_nvfp4_weight_2d_16x16(w)
    w_row = oracle.dequantize_nvfp4_weight_2d(w2d, transposed=False)
    w_col = oracle.dequantize_nvfp4_weight_2d(w2d, transposed=True)
    assert w_row.shape == (64, 128)
    assert w_col.shape == (128, 64)
    np.testing.assert_array_equal(w_row, w_col.T)
    rel_err = float(np.linalg.norm(w_row - w) / np.linalg.norm(w))
    assert rel_err < 0.12


def test_dual_layout_and_format_aware_epilogue_fusion() -> None:
    """Verify single-pass Dual-Layout, `4/6` MSE improvement, and bit-exact SwiGLU/RMSNorm fusion."""
    rng = np.random.default_rng(77)
    x = rng.standard_normal((32, 64)) * 0.7
    gate = rng.standard_normal((32, 64)) * 0.8
    up = rng.standard_normal((32, 64)) * 0.8
    gamma = rng.uniform(0.7, 1.3, size=(64,))

    # 1. Dual-Layout matches independent row/col quantizers bit-for-bit without double-quantization
    q_r, q_c = oracle.quantize_dual_layout_nvfp4(x, mode="ms_eden", apply_rht=True, sign_mask_row=0x1234, sign_mask_col=0x5678, seed=5, step=2, param_id=3)
    ref_r = oracle.quantize_nvfp4_1x16(x, mode="ms_eden", apply_rht=True, sign_mask=0x1234, seed=5, step=2, param_id=6)
    ref_c = oracle.quantize_nvfp4_1x16(x.T, mode="ms_eden", apply_rht=True, sign_mask=0x5678, seed=5, step=2, param_id=7)
    np.testing.assert_array_equal(q_r.packed, ref_r.packed)
    np.testing.assert_array_equal(q_r.swizzled_scales, ref_r.swizzled_scales)
    np.testing.assert_array_equal(q_c.packed, ref_c.packed)
    np.testing.assert_array_equal(q_c.swizzled_scales, ref_c.swizzled_scales)

    # 2. Quartet II Four-over-Six achieves strictly lower or equal MSE than standard RTN
    q_rtn = oracle.quantize_nvfp4_1x16(x, mode="rtn", apply_rht=True, sign_mask=0xABCD)
    q_46 = oracle.quantize_nvfp4_1x16(x, mode="four_over_six", apply_rht=True, sign_mask=0xABCD)
    mse_rtn = float(np.mean((oracle.dequantize_nvfp4_1x16(q_rtn) - x) ** 2))
    mse_46 = float(np.mean((oracle.dequantize_nvfp4_1x16(q_46) - x) ** 2))
    assert mse_46 <= mse_rtn + 1e-12

    # 3. Format-Aware Epilogue Fusion (SwiGLU -> H16 -> NVFP4 & RMSNorm -> H16 -> NVFP4)
    act, q_swiglu = oracle.fused_swiglu_rht_nvfp4_ref(gate, up, mode="four_over_six", apply_rht=True, sign_mask=0x33AA)
    q_swiglu_ref = oracle.quantize_nvfp4_1x16(act, mode="four_over_six", apply_rht=True, sign_mask=0x33AA)
    np.testing.assert_array_equal(q_swiglu.packed, q_swiglu_ref.packed)
    np.testing.assert_array_equal(q_swiglu.swizzled_scales, q_swiglu_ref.swizzled_scales)

    y_rms, inv_rms, q_rms = oracle.fused_rmsnorm_rht_nvfp4_ref(x, gamma, eps=1e-6, mode="rtn", apply_rht=True, sign_mask=0x55CC)
    q_rms_ref = oracle.quantize_nvfp4_1x16(y_rms, mode="rtn", apply_rht=True, sign_mask=0x55CC)
    assert inv_rms.shape == (32,)
    np.testing.assert_array_equal(q_rms.packed, q_rms_ref.packed)
    np.testing.assert_array_equal(q_rms.swizzled_scales, q_rms_ref.swizzled_scales)


def test_ms_eden_unbiasedness_and_over_50pct_lower_variance() -> None:
    """Prove Quartet II MS-EDEN is unbiased (`E[g_hat] == g`) with `>50%` lower variance than E2M1 SR."""
    proof = oracle.prove_ms_eden_unbiasedness_and_variance(n_trials=16384, seed=2026)
    for case_name, rec in proof.items():
        m_eden = rec["ms_eden"]
        assert m_eden["rel_bias"] < 0.015, f"{case_name} MS-EDEN bias too high: {m_eden}"
        assert abs(m_eden["directional_ratio"] - 1.0) < 0.002, f"{case_name} directional bias: {m_eden}"
        assert rec["variance_reduction_vs_naive_sr"] > 0.50, (
            f"{case_name}: expected >50% variance reduction vs naive E2M1 SR, got {rec['variance_reduction_vs_naive_sr']:.3f}"
        )
        assert rec["variance_reduction_vs_h16_sr"] > 0.50, (
            f"{case_name}: expected >50% variance reduction vs H16 E2M1 SR, got {rec['variance_reduction_vs_h16_sr']:.3f}"
        )


def test_ufp4_shrinkage_bias_ablation() -> None:
    """Demonstrate E2M1 RTN negative Shrinkage Bias vs UFP4 uniform grid vs MS-EDEN exact unbiasedness."""
    abl = oracle.ablate_ufp4_shrinkage_bias(n_blocks=8192, depth=32, seed=2026)
    assert abl["e2m1_rtn"]["shrinkage_bias"] < -0.002, f"Expected negative E2M1 shrinkage bias: {abl['e2m1_rtn']}"
    assert abl["e2m1_rtn"]["depth_compounded_gain"] < 0.94
    # Both UFP4 uniform grid and MS-EDEN on native E2M1 cure the systemic shrinkage bias
    assert abs(abl["ufp4_rtn"]["shrinkage_bias"]) < 0.0015, abl["ufp4_rtn"]
    assert abs(abl["ms_eden_e2m1"]["shrinkage_bias"]) < 0.0015, abl["ms_eden_e2m1"]
    assert abs(abl["ms_eden_e2m1"]["depth_compounded_gain"] - 1.0) < 0.03


@pytest.mark.compile
def test_ptx_zero_spill_and_fence_lint_all_blackwell_targets() -> None:
    """All 5 glue kernels compile with `0 B` spills & strict `fence_lint` across sm_120a/sm_100f/sm_103f/sm_100a/sm_103a."""
    recs_bf16 = glue.preflight_all_glue_kernels(glue.ALL_BLACKWELL_TARGETS, in_dtype="bfloat16")
    recs_f32 = glue.preflight_all_glue_kernels(glue.PORTABLE_BLACKWELL_TARGETS, in_dtype="float32")
    assert len(recs_bf16) == 60
    assert len(recs_f32) == 36

    for rec in recs_bf16 + recs_f32:
        assert rec["stack_bytes"] == 0, rec
        assert rec["fence_lint"] in ("pass", "vacuous"), rec
        # Zero SMEM invariant for warp-register H16 RHT & fused SwiGLU
        if rec["label"].startswith(("rht16_", "fused_swiglu_", "weight_2d_16x16_rowonly")):
            assert rec["smem_bytes"] == 0, rec
        elif rec["label"].startswith("fused_rmsnorm_"):
            assert rec["smem_bytes"] == 16, rec
        elif rec["label"].startswith(("dual_layout_", "weight_2d_16x16_wt")):
            assert rec["smem_bytes"] == 1088, rec

        # Native cvt.rs.satfinite.e2m1x4.f32 emitted strictly on sm_100a/sm_103a for nvfp4_sr
        expect_hw = rec["target"] in ("sm_100a", "sm_103a") and "nvfp4_sr" in rec["label"]
        assert rec["uses_hw_cvt_rs_e2m1x4"] is expect_hw, rec


@pytest.mark.compile
def test_nvfp4_gemm_explain_and_modal_bundle_build(tmp_path: Path) -> None:
    """Verify public `sleek.dsl.NVFP4` GEMM compatibility and `$0.00` CPU Modal bundle builder."""
    exp = ts.explain_nvfp4_gemm("sm_100f")
    assert "cutlass_128x4" in exp
    assert "float4_e2m1fn" in exp
    assert "tcgen05" in exp

    bundle_dir = tmp_path / "modal_bundle_cpu_test"
    meta = run_modal.build_bundle(bundle_dir, targets=("sm_100f", "sm_103f"), stage_packages=False)
    assert meta["cubin_files"] == 24
    assert meta["total_cubin_bytes"] > 0
    assert (bundle_dir / "bundle_meta.json").is_file()


def test_mlp_finite_diff_and_10step_loss_decrease() -> None:
    """Verify exact float64 MLP gradients via finite differences and end-to-end 10-step loss decrease."""
    rng = np.random.default_rng(1234)
    x = rng.standard_normal((16, 16)) * 0.5
    target = rng.standard_normal((16, 16)) * 0.5
    params = {
        "gamma": rng.uniform(0.8, 1.2, size=(16,)),
        "w_gate": rng.standard_normal((16, 16)) * 0.2,
        "w_up": rng.standard_normal((16, 16)) * 0.2,
        "w_down": rng.standard_normal((16, 16)) * 0.2,
    }
    _, grads, _ = oracle.mlp_2layer_fwd_bwd_oracle(x, target, params, recipe="fp64")

    # Central finite-difference check on sampled coordinates of every parameter + input x
    eps_fd = 1e-6
    for name in ("gamma", "w_gate", "w_up", "w_down"):
        arr = params[name]
        flat_idx = [0, arr.size // 2, arr.size - 1]
        for idx in flat_idx:
            p_plus = {k: v.copy() for k, v in params.items()}
            p_minus = {k: v.copy() for k, v in params.items()}
            p_plus[name].reshape(-1)[idx] += eps_fd
            p_minus[name].reshape(-1)[idx] -= eps_fd
            l_plus, _, _ = oracle.mlp_2layer_fwd_bwd_oracle(x, target, p_plus, recipe="fp64")
            l_minus, _, _ = oracle.mlp_2layer_fwd_bwd_oracle(x, target, p_minus, recipe="fp64")
            fd = (l_plus - l_minus) / (2.0 * eps_fd)
            ana = float(grads[name].reshape(-1)[idx])
            assert abs(fd - ana) <= 1e-6 + 1e-5 * abs(ana), f"FD mismatch on {name}[{idx}]: fd={fd}, ana={ana}"

    # End-to-end 10-step synthetic pretraining loss-decrease proof across recipes + ZipSR-AdamW!
    res_q2 = ts.run_synthetic_pretraining_proof(steps=10, recipe="quartet2_ms_eden", optimizer="zipsr_adamw")
    res_sr = ts.run_synthetic_pretraining_proof(steps=10, recipe="nvfp4_sr", optimizer="zipsr_adamw")
    res_uf = ts.run_synthetic_pretraining_proof(steps=10, recipe="ufp4", optimizer="zipsr_adamw")
    res_fp = ts.run_synthetic_pretraining_proof(steps=10, recipe="fp64", optimizer="adamw_fp32")

    for res in (res_q2, res_sr, res_uf, res_fp):
        assert res["final_loss"] < 0.25 * res["initial_loss"], f"Insufficient loss drop: {res}"
        assert res["losses"][-1] < res["losses"][0]
        assert all(np.isfinite(loss) for loss in res["losses"])

    # Verify analytical VRAM & HBM glue traffic savings at Llama-8B FFN scale (4096x4096x11008)
    rep = ts.memory_and_traffic_report(4096, 4096, 11008)
    assert rep["optimizer_vram"]["optimizer_compression_x"] > 11.0
    assert rep["optimizer_vram"]["total_param_plus_opt_savings_x"] > 4.5
    assert rep["glue_hbm_traffic"]["reduction_pct"] > 55.0
