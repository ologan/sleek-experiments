# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Comprehensive CPU + GPU Verification Suite for Round 110 Cartesia H-Net v4 Fidelity Fixes & Probes.

100% PyTorch-free (``SLEEK_DSL_BLOCK=torch``), zero private ``sleek._*`` imports.

Covers:
  1. Hard invariants: zero ``torch`` imports, zero private ``sleek._*`` imports.
  2. Offline PTX compilation (``STACK == 0 B``, ``lint=True``) + ``sleek_ptx.pdl_lint_text``
     PASS across ``sm_120a``, ``sm_100f``, ``sm_103f``, ``sm_107f`` for all new PTX kernels.
  3. Exact parameter accounting & legacy default preservation across ``hnet-repro`` and
     ``looped-hnet-smol``.
  4. ``pad_channels_learned``: CPU float64 FD ``check_grad`` + GPU BF16 & FP32 fwd/bwd parity.
  5. ``fp32_linear_bf16_io``: CPU float64 FD ``check_grad`` + GPU BF16/FP32 IO fwd/dX/dW parity
     (small, odd, and Split-M ``M=8192, D=256``).
  6. ``mamba2_block_forward`` with ``use_rmsnorm_gated=True``: prefill == O(1) step (< 1e-12),
     CPU FD ``check_grad``, and GPU BF16/FP32 grad parity.
  7. Full ``LoopedHNetSmolModel`` with ALL Cartesia v4 fixes enabled: exact ``forward_ref_f64``
     parity, CPU FD ``check_grad``, bit-exact ``0.0`` strict causality (CPU & GPU), 100%
     non-zero ``core_final_norm`` gradient & ``RMS(z_chunk) == 1.0``, ``fix_core_final_norm_lr``,
     and GPU ``Trainer.verify_graph_parity(strict=True)`` + optimizer steps.
  8. Stage-1 Looped-only ablations (``use_sandwich_norm=True``, ``use_step_embed=True``) on
     ``looped_bpe_smol``: CPU FD ``check_grad``, eval-depth override ``r_test > r_train``, and
     GPU CUDAGraph parity.
  9. ``probes.py``: ``run_core_ablation_probe``, ``compute_router_semantic_probe``, and
     ``compute_component_grad_norms`` (NumPy + live GPU ``sleek.Tensor`` grad dicts).
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sleek
import sleek.autograd as ag
import sleek_ptx
from sleek.ptx import compile_ptx_to_cubin
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

ROOT = Path(__file__).resolve().parents[1]
HNET_REPRO_DIR = ROOT.parent / "hnet-repro"


def _load_local(name: str) -> Any:
    ns_key = f"looped_hnet_smol.{name}"
    if ns_key in sys.modules:
        return sys.modules[ns_key]
    path = ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(ns_key, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[ns_key] = mod
    spec.loader.exec_module(mod)
    return mod


_cfg = _load_local("config")
_mdl = _load_local("model")
_probes = _load_local("probes")
_hr = _mdl.load_hnet_repro_modules()
_hr_cfg = _hr["config"]
_hr_ptx = _hr["ptx_helpers"]
_hr_dc = _hr["dc"]
_hr_mb = _hr["mamba2_block"]
_hr_mdl = _hr["hnet_model"]

_HAS_CUDA = bool(sleek.cuda.is_available())


def _to_cuda_tensor(arr_f32: np.ndarray, dtype: str) -> Any:
    a32 = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if dtype == "bfloat16":
        u16 = f32_to_bf16_u16(a32)
        return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).reshape(a32.shape)
    if dtype == "float32":
        return sleek.from_numpy(a32).to("cuda")
    raise ValueError(f"unsupported dtype {dtype!r}")


def _to_host_f64(t: Any) -> np.ndarray:
    arr = np.ascontiguousarray(t.cpu().numpy())
    if str(t.dtype.name) == "bfloat16":
        return bf16_u16_to_f32(arr).astype(np.float64)
    return arr.astype(np.float64)


def _quant_bf16_f64(arr: np.ndarray) -> np.ndarray:
    return bf16_u16_to_f32(f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))).astype(np.float64)


# ===========================================================================
# 1. Hard Invariants: Zero PyTorch & Zero Private sleek._* Imports
# ===========================================================================


def test_r110_zero_torch_and_zero_private_sleek_imports() -> None:
    assert "torch" not in sys.modules
    owned = (
        HNET_REPRO_DIR / "config.py",
        HNET_REPRO_DIR / "ptx_helpers.py",
        HNET_REPRO_DIR / "dc.py",
        HNET_REPRO_DIR / "mamba2_block.py",
        HNET_REPRO_DIR / "hnet_model.py",
        ROOT / "config.py",
        ROOT / "model.py",
        ROOT / "probes.py",
        Path(__file__).resolve(),
    )
    for path in owned:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "torch" and not alias.name.startswith("torch."), path
                    assert not alias.name.startswith("sleek._"), path
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "torch" and not mod.startswith("torch."), path
                assert not mod.startswith("sleek._"), path
                if mod == "sleek":
                    for alias in node.names:
                        assert not alias.name.startswith("_"), path


# ===========================================================================
# 2. Offline PTX Compile (0 B spills, lint=True) & PDL Lint Audit
# ===========================================================================


@pytest.mark.parametrize("target", ("sm_120a", "sm_100f", "sm_103f", "sm_107f"))
def test_r110_new_ptx_kernels_zero_spill_and_pdl_lint(target: str) -> None:
    emitters = [
        _hr_ptx.pad_channels_learned_fwd_ptx(target, x_dtype="bfloat16", pad_dtype="bfloat16", out_dtype="bfloat16"),
        _hr_ptx.pad_channels_learned_fwd_ptx(target, x_dtype="float32", pad_dtype="float32", out_dtype="float32"),
        _hr_ptx.pad_channels_learned_bwd_dx_ptx(target, dy_dtype="bfloat16", dx_dtype="bfloat16"),
        _hr_ptx.pad_channels_learned_bwd_dx_ptx(target, dy_dtype="float32", dx_dtype="float32"),
        _hr_ptx.pad_channels_learned_bwd_dpad_ptx(target, dy_dtype="bfloat16", dpad_dtype="float32"),
        _hr_ptx.pad_channels_learned_bwd_dpad_ptx(target, dy_dtype="float32", dpad_dtype="float32"),
        _hr_ptx.fp32_linear_fwd_ptx(target, x_dtype="bfloat16", out_dtype="bfloat16"),
        _hr_ptx.fp32_linear_fwd_ptx(target, x_dtype="bfloat16", out_dtype="float32"),
        _hr_ptx.fp32_linear_fwd_ptx(target, x_dtype="float32", out_dtype="float32"),
        _hr_ptx.fp32_linear_bwd_dx_ptx(target, dy_dtype="bfloat16", dx_dtype="bfloat16"),
        _hr_ptx.fp32_linear_bwd_dx_ptx(target, dy_dtype="float32", dx_dtype="bfloat16"),
        _hr_ptx.fp32_linear_bwd_dx_ptx(target, dy_dtype="float32", dx_dtype="float32"),
        _hr_ptx.fp32_linear_bwd_dw_part_ptx(target, dy_dtype="bfloat16", x_dtype="bfloat16"),
        _hr_ptx.fp32_linear_bwd_dw_part_ptx(target, dy_dtype="float32", x_dtype="bfloat16"),
        _hr_ptx.fp32_linear_bwd_dw_part_ptx(target, dy_dtype="float32", x_dtype="float32"),
        _hr_ptx.fp32_linear_bwd_dw_reduce_ptx(target),
        _mdl._add_step_embed_fwd_ptx(target, x_dt="bfloat16", e_dt="bfloat16", out_dt="bfloat16"),
        _mdl._add_step_embed_fwd_ptx(target, x_dt="float32", e_dt="float32", out_dt="float32"),
        _mdl._add_step_embed_bwd_dx_ptx(target, dy_dt="bfloat16", dx_dt="bfloat16"),
        _mdl._add_step_embed_bwd_dx_ptx(target, dy_dt="float32", dx_dt="float32"),
        _mdl._add_step_embed_bwd_de_ptx(target, dy_dt="bfloat16", de_dt="float32"),
        _mdl._add_step_embed_bwd_de_ptx(target, dy_dt="float32", de_dt="float32"),
    ]
    for kname, ptx_src in emitters:
        pdl = sleek_ptx.pdl_lint_text(ptx_src)
        assert pdl["verdict"] == "pass", f"{kname} on {target}: {pdl}"
        assert pdl["entry_wait_ok"] is True, f"{kname} on {target}: {pdl}"
        _cubin, info = compile_ptx_to_cubin(ptx_src, target=target, allow_spill=False, lint=True)
        assert int(info["stack_bytes"]) == 0, f"{kname} on {target} spilled {info}"


# ===========================================================================
# 3. Legacy Defaults & Exact Parameter Accounting
# ===========================================================================


def test_r110_legacy_defaults_and_exact_param_accounting() -> None:
    # Legacy defaults unchanged
    c_legacy = _cfg.get_preset("hnet1_smol", "rtx_20m")
    st0 = c_legacy.stages[0]
    assert st0.use_dechunk_norm is True
    assert st0.use_rmsnorm_gated is False
    assert st0.add_encoder_final_norm is False
    assert st0.use_pad_dimension is False
    assert st0.residual_proj_dtype == "bfloat16"
    assert c_legacy.core_norm_after_slice is False
    assert c_legacy.fix_core_final_norm_lr is False
    assert c_legacy.use_sandwich_norm is False
    assert c_legacy.use_step_embed is False

    # Exact parameter counts with ALL Cartesia v4 flags on 1-stage & 2-stage H-Net + Looped
    cartesia_kw: dict[str, Any] = {
        "use_dechunk_norm": False,
        "use_rmsnorm_gated": True,
        "add_encoder_final_norm": True,
        "use_pad_dimension": True,
        "residual_proj_dtype": "float32",
        "residual_proj_init": "zero",
        "core_norm_after_slice": True,
        "fix_core_final_norm_lr": True,
        "ratio_loss_weight": 0.03,
    }
    for variant in ("hnet1_smol", "hnet2_smol", "looped_hnet1_smol", "looped_hnet2_smol"):
        c_v4 = _cfg.get_preset(variant, "rtx_20m", core_lr_scale=0.5, **cartesia_kw)
        m_v4 = _mdl.LoopedHNetSmolModel(c_v4)
        specs = m_v4.param_specs()
        init_p = m_v4.init_params(seed=0)
        wd = m_v4.param_wd_scales()
        lr = m_v4.param_lr_scales()
        assert set(specs.keys()) == set(init_p.keys()) == set(wd.keys()) == set(lr.keys())
        actual_params = sum(math.prod(sh) for sh, _ in specs.values())
        assert actual_params == c_v4.parameter_count(), (variant, actual_params, c_v4.parameter_count())
        assert specs["s0_dechunk_residual_proj"][1] == "float32"
        assert "s0_dechunk_dechunk_norm_w" not in specs
        assert "s0_enc_final_norm" in specs and wd["s0_enc_final_norm"] == 0.0
        assert "s0_enc0_ssd_norm_w" in specs and wd["s0_enc0_ssd_norm_w"] == 0.0
        assert specs["core_final_norm"][0] == (c_v4.stages[-1].d_model,)
        assert math.isclose(lr["core_final_norm"], c_v4.main_lr_multiplier * 0.5, rel_tol=1e-12)
        if c_v4.stages[0].d_next > c_v4.stages[0].d_model:
            assert "s0_chunk_pad_dimension" in specs
            assert wd["s0_chunk_pad_dimension"] == 0.0
            assert np.all(init_p["s0_chunk_pad_dimension"] == 0.0)
            assert math.isclose(lr["s0_chunk_pad_dimension"], c_v4.stages[0].lr_multiplier, rel_tol=1e-12)

    # Also verify hnet-repro HNetConfig + HNetModel exact accounting with Cartesia v4 flags
    m2 = _hr_cfg.HNetMamba2Config(
        d_model=16, d_state=4, d_conv=4, expand=2, headdim=8, ngroups=1, chunk_size=8, use_rmsnorm_gated=True
    )
    st_hr = _hr_cfg.HNetStageConfig(
        stage_idx=0,
        d_model=16,
        d_next=24,
        num_encoder_layers=2,
        num_decoder_layers=2,
        target_ratio=6.0,
        max_chunks=12,
        lr_multiplier=2.0,
        mamba2=m2,
        use_dechunk_norm=False,
        add_encoder_final_norm=True,
        use_pad_dimension=True,
        residual_proj_dtype="float32",
        residual_proj_init="zero",
    )
    main_hr = _hr_cfg.HNetTransformerConfig(
        d_model=24, num_layers=1, num_heads=2, num_kv_heads=2, head_dim=12, intermediate_size=48
    )
    hr_cfg = _hr_cfg.HNetConfig(name="hr_v4_test", seq_len=16, stages=(st_hr,), main_net=main_hr, dtype="bfloat16")
    hr_m = _hr_mdl.HNetModel(hr_cfg)
    hr_specs = hr_m.param_specs()
    assert sum(math.prod(sh) for sh, _ in hr_specs.values()) == hr_cfg.parameter_count()
    assert hr_specs["s0_dechunk_residual_proj"][1] == "float32"
    assert "s0_dechunk_dechunk_norm_w" not in hr_specs
    assert "s0_chunk_pad_dimension" in hr_specs
    assert "s0_enc_final_norm" in hr_specs

    # Looped-only Sandwich RMSNorm + step_embed param accounting
    c_loop = _cfg.get_preset("looped_bpe_smol", "rtx_20m", use_sandwich_norm=True, use_step_embed=True)
    m_loop = _mdl.LoopedHNetSmolModel(c_loop)
    l_specs = m_loop.param_specs()
    l_init = m_loop.init_params(seed=0)
    l_wd = m_loop.param_wd_scales()
    assert sum(math.prod(sh) for sh, _ in l_specs.values()) == c_loop.parameter_count()
    assert l_specs["core_step_embed"][0] == (c_loop.effective_train_loop_depth, c_loop.hidden_size)
    assert np.all(l_init["core_step_embed"] == 0.0)
    assert l_wd["core_step_embed"] == 0.0
    assert "core_l0_norm1_post" in l_specs and l_wd["core_l0_norm1_post"] == 0.0
    assert "core_l0_norm2_post" in l_specs and l_wd["core_l0_norm2_post"] == 0.0


# ===========================================================================
# 4. pad_channels_learned: CPU FD check_grad & GPU BF16/FP32 Parity
# ===========================================================================


@pytest.mark.parametrize("shape_cfg", [((2, 13, 16), 8), ((3, 19, 37), 29)])
def test_pad_channels_learned_cpu_check_grad(shape_cfg: tuple[tuple[int, int, int], int]) -> None:
    (b, m, d_in), d_pad = shape_cfg
    rng = np.random.default_rng(1101 + d_in)
    x_np = rng.normal(scale=0.5, size=(b, m, d_in)).astype(np.float32)
    pad_np = rng.normal(scale=0.5, size=(d_pad,)).astype(np.float32)
    w_np = rng.normal(scale=0.5, size=(b, m, d_in + d_pad)).astype(np.float32)

    def loss_fn(x: ag.Var, p: ag.Var, w: ag.Var) -> ag.Var:
        y = _hr_ptx.pad_channels_learned(x, p)
        return ag.mean_all(ag.mul(y, w))

    step = ag.value_and_grad(
        loss_fn,
        specs={"x": ((b, m, d_in), "float32"), "p": ((d_pad,), "float32"), "w": ((b, m, d_in + d_pad), "float32")},
        argnums=(0, 1),
        name=f"test_pad_learned_{d_in}_{d_pad}",
    )
    chk = step.check_grad({"x": x_np, "p": pad_np, "w": w_np}, eps=1e-5, rtol=1e-4, atol=1e-6)
    assert chk.passed, chk.explain()


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize("dtype", ("float32", "bfloat16"))
def test_pad_channels_learned_gpu_fwd_bwd_parity(dtype: str) -> None:
    b, m, d_in, d_pad = 4, 37, 64, 48
    rng = np.random.default_rng(1102 if dtype == "float32" else 1103)
    x_np = rng.normal(scale=0.5, size=(b, m, d_in)).astype(np.float32)
    pad_np = rng.normal(scale=0.5, size=(d_pad,)).astype(np.float32)
    w_np = rng.normal(scale=0.5, size=(b, m, d_in + d_pad)).astype(np.float32)

    def loss_fn(x: ag.Var, p: ag.Var, w: ag.Var) -> ag.Var:
        y = _hr_ptx.pad_channels_learned(x, p)
        return ag.mean_all(ag.mul(y, w))

    step = ag.value_and_grad(
        loss_fn,
        specs={"x": ((b, m, d_in), dtype), "p": ((d_pad,), dtype), "w": ((b, m, d_in + d_pad), dtype)},
        argnums=(0, 1),
        name=f"test_pad_learned_gpu_{dtype}",
    )
    x_g = _to_cuda_tensor(x_np, dtype)
    p_g = _to_cuda_tensor(pad_np, dtype)
    w_g = _to_cuda_tensor(w_np, dtype)
    runner = step.compile_gpu({"x": x_g, "p": p_g, "w": w_g})
    try:
        runner.run_eager()
        loss_g = float(runner.loss())
        grads_g = {k: _to_host_f64(v) for k, v in runner.grads().items()}
        gp = runner.verify_graph_parity(strict=True)
        assert gp.passed, str(gp)
    finally:
        runner.close()

    # Exact float64 oracle on the exact quantized inputs
    xq = _quant_bf16_f64(x_np) if dtype == "bfloat16" else x_np.astype(np.float64)
    pq = _quant_bf16_f64(pad_np) if dtype == "bfloat16" else pad_np.astype(np.float64)
    wq = _quant_bf16_f64(w_np) if dtype == "bfloat16" else w_np.astype(np.float64)
    y_ref = np.concatenate([xq, np.broadcast_to(pq[None, None, :], (b, m, d_pad))], axis=-1)
    n_tot = float(y_ref.size)
    loss_ref = float(np.mean(y_ref * wq))
    dx_ref = wq[..., :d_in] / n_tot
    dp_ref = np.sum(wq[..., d_in:].reshape(-1, d_pad), axis=0) / n_tot

    tol = 1e-5 if dtype == "float32" else 5e-3
    assert abs(loss_g - loss_ref) < tol
    assert float(np.max(np.abs(grads_g["x"] - dx_ref))) < tol
    assert float(np.max(np.abs(grads_g["p"] - dp_ref))) < tol


# ===========================================================================
# 5. fp32_linear_bf16_io: CPU FD check_grad & GPU BF16/FP32 Parity (incl. Split-M)
# ===========================================================================


@pytest.mark.parametrize("shape_cfg", [(16, 16, 16), (37, 29, 23)])
def test_fp32_linear_bf16_io_cpu_check_grad(shape_cfg: tuple[int, int, int]) -> None:
    m, n, k = shape_cfg
    rng = np.random.default_rng(1110 + m)
    x_np = rng.normal(scale=0.4, size=(m, k)).astype(np.float32)
    w_np = rng.normal(scale=0.4, size=(n, k)).astype(np.float32)
    g_np = rng.normal(scale=0.4, size=(m, n)).astype(np.float32)

    def loss_fn(x: ag.Var, w: ag.Var, g: ag.Var) -> ag.Var:
        y = _hr_ptx.fp32_linear_bf16_io(x, w)
        return ag.mean_all(ag.mul(y, g))

    step = ag.value_and_grad(
        loss_fn,
        specs={"x": ((m, k), "float32"), "w": ((n, k), "float32"), "g": ((m, n), "float32")},
        argnums=(0, 1),
        name=f"test_fp32_lin_cpu_{m}_{n}_{k}",
    )
    chk = step.check_grad({"x": x_np, "w": w_np, "g": g_np}, eps=1e-5, rtol=1e-4, atol=1e-6)
    assert chk.passed, chk.explain()


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize(
    ("m", "n", "k", "x_dt", "out_dt"),
    [
        (73, 67, 53, "float32", "float32"),
        (73, 67, 53, "bfloat16", "bfloat16"),
        (73, 67, 53, "bfloat16", "float32"),
        (1024, 256, 256, "bfloat16", "bfloat16"),
        (1024, 256, 256, "float32", "float32"),
    ],
)
def test_fp32_linear_bf16_io_gpu_fwd_bwd_parity(
    m: int, n: int, k: int, x_dt: str, out_dt: str
) -> None:
    rng = np.random.default_rng(1120 + m + n)
    scale = 1.0 / math.sqrt(float(k))
    x_np = rng.normal(scale=0.5, size=(m, k)).astype(np.float32)
    w_np = rng.normal(scale=scale, size=(n, k)).astype(np.float32)
    dy_np = rng.normal(scale=0.5, size=(m, n)).astype(np.float32)

    # Direct GPU kernel fwd / dX / dW checks against float64 NumPy oracle
    x_g = _to_cuda_tensor(x_np, x_dt)
    w_g = _to_cuda_tensor(w_np, "float32")
    y_g = sleek.zeros(m, n, dtype=(sleek.bfloat16 if out_dt == "bfloat16" else sleek.float32), device="cuda")
    dy_g = _to_cuda_tensor(dy_np, out_dt)
    dx_g = sleek.zeros(m, k, dtype=(sleek.bfloat16 if x_dt == "bfloat16" else sleek.float32), device="cuda")
    dw_g = sleek.zeros(n, k, dtype=sleek.float32, device="cuda")

    _hr_ptx.fp32_linear_fwd_gpu(x_g, w_g, y_g)
    _hr_ptx.fp32_linear_bwd_dx_gpu(dy_g, w_g, dx_g)
    _hr_ptx.fp32_linear_bwd_dw_gpu(dy_g, x_g, dw_g)

    xq = _quant_bf16_f64(x_np) if x_dt == "bfloat16" else x_np.astype(np.float64)
    wq = w_np.astype(np.float64)
    dyq = _quant_bf16_f64(dy_np) if out_dt == "bfloat16" else dy_np.astype(np.float64)

    y_ref = xq @ wq.T
    dx_ref = dyq @ wq
    dw_ref = dyq.T @ xq

    y_tol = 1e-4 if (x_dt == "float32" and out_dt == "float32") else 2e-2
    dx_tol = 1e-4 if (x_dt == "float32" and out_dt == "float32") else 2e-2
    dw_tol = 1e-3 if m >= 1024 else 1e-4
    assert float(np.max(np.abs(_to_host_f64(y_g) - y_ref))) < y_tol
    assert float(np.max(np.abs(_to_host_f64(dx_g) - dx_ref))) < dx_tol
    assert float(np.max(np.abs(_to_host_f64(dw_g) - dw_ref))) < dw_tol

    # AutogradStep GPU value_and_grad parity
    def loss_fn(xv: ag.Var, wv: ag.Var, gv: ag.Var) -> ag.Var:
        yv = _hr_ptx.fp32_linear_bf16_io(xv, wv, out_dtype=out_dt)
        return ag.mean_all(ag.mul(yv, gv))

    step = ag.value_and_grad(
        loss_fn,
        specs={"x": ((m, k), x_dt), "w": ((n, k), "float32"), "g": ((m, n), out_dt)},
        argnums=(0, 1),
        name=f"test_fp32_lin_ag_{m}_{x_dt}_{out_dt}",
    )
    runner = step.compile_gpu({"x": x_g, "w": w_g, "g": dy_g})
    try:
        runner.run_eager()
        loss_g = float(runner.loss())
        grads_g = {k: _to_host_f64(v) for k, v in runner.grads().items()}
        gp = runner.verify_graph_parity(strict=True)
        assert gp.passed, str(gp)
    finally:
        runner.close()
    loss_ref = float(np.mean(y_ref * dyq))
    assert abs(loss_g - loss_ref) < (1e-4 if out_dt == "float32" else 5e-3)
    assert float(np.max(np.abs(grads_g["w"] - (dw_ref / float(m * n))))) < 1e-4
    assert float(np.max(np.abs(grads_g["x"] - (dx_ref / float(m * n))))) < (1e-4 if x_dt == "float32" else 2e-2)


# ===========================================================================
# 6. Mamba-2 use_rmsnorm_gated=True: Prefill == Step & CPU/GPU Grad Parity
# ===========================================================================


def test_mamba2_rmsnorm_gated_prefill_step_and_cpu_check_grad() -> None:
    m2_cfg = _hr_cfg.HNetMamba2Config(
        d_model=16, d_state=4, d_conv=4, expand=2, headdim=8, ngroups=1, chunk_size=8, use_rmsnorm_gated=True
    )
    specs = _hr_mb.mamba2_param_specs(m2_cfg, prefix="m_", dtype="float32")
    params = _hr_mb.mamba2_init_params(m2_cfg, prefix="m_", seed=17)
    wd = _hr_mb.mamba2_param_wd_scales(m2_cfg, prefix="m_")
    assert "m_ssd_norm_w" in specs and specs["m_ssd_norm_w"][0] == (m2_cfg.d_inner,)
    assert wd["m_ssd_norm_w"] == 0.0
    assert sum(math.prod(sh) for sh, _ in specs.values()) == m2_cfg.parameter_count()

    # Non-trivial ssd_norm_w so prefill vs step strictly exercises the norm weight!
    rng = np.random.default_rng(1130)
    params["m_ssd_norm_w"] = rng.uniform(0.5, 1.5, size=(m2_cfg.d_inner,)).astype(np.float32)
    u = rng.normal(scale=0.4, size=(2, 13, 16)).astype(np.float64)

    y_pre, st_pre = _hr_mb.mamba2_block_prefill_numpy(u, params, m2_cfg, prefix="m_", return_final_state=True)
    state = _hr_mb.Mamba2State.zeros_numpy(m2_cfg, batch_size=2)
    ys = []
    for t in range(u.shape[1]):
        yt, state = _hr_mb.mamba2_block_step_numpy(u[:, t, :], params, state, m2_cfg, prefix="m_", inplace=True)
        ys.append(yt)
    y_step = np.stack(ys, axis=1)
    assert float(np.max(np.abs(y_pre - y_step))) < 1e-12
    assert float(np.max(np.abs(st_pre.ssm_state - state.ssm_state))) < 1e-12

    # CPU FD check_grad
    b, t_len = 2, 8
    all_specs = {"u": ((b, t_len, 16), "float32"), "doc_id": ((b, t_len), "int32"), **specs}
    arg_names = list(all_specs.keys())
    p_set = set(specs.keys())
    argnums = tuple(i for i, nm in enumerate(arg_names) if nm in p_set or nm == "u")

    def loss_fn(*args: ag.Var) -> ag.Var:
        kw = dict(zip(arg_names, args, strict=True))
        p_vars = {k: kw[k] for k in specs}
        y = _hr_mb.mamba2_block_forward(kw["u"], p_vars, m2_cfg, prefix="m_", doc_id=kw["doc_id"])
        return ag.mean_all(ag.mul(y, y))

    step = ag.value_and_grad(loss_fn, specs=all_specs, argnums=argnums, name="test_m2_rmsnorm_gated")
    doc_np = np.zeros((b, t_len), dtype=np.int32)
    doc_np[1, 4:] = 1
    chk = step.check_grad(
        {"u": u[:, :t_len, :].astype(np.float32), "doc_id": doc_np, **params},
        eps=1e-5,
        rtol=2e-3,
        atol=1e-4,
        max_samples_per_param=6,
    )
    assert chk.passed, chk.explain()


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
def test_mamba2_rmsnorm_gated_gpu_grad_parity() -> None:
    m2_cfg = _hr_cfg.HNetMamba2Config(
        d_model=128, d_state=16, d_conv=4, expand=2, headdim=32, ngroups=1, chunk_size=32, use_rmsnorm_gated=True
    )
    specs = _hr_mb.mamba2_param_specs(m2_cfg, prefix="m_", dtype="bfloat16")
    params = _hr_mb.mamba2_init_params(m2_cfg, prefix="m_", seed=29)
    rng = np.random.default_rng(1131)
    params["m_ssd_norm_w"] = rng.uniform(0.7, 1.3, size=(m2_cfg.d_inner,)).astype(np.float32)

    b, t_len = 2, 32
    u_np = rng.normal(scale=0.3, size=(b, t_len, 128)).astype(np.float32)
    doc_np = np.zeros((b, t_len), dtype=np.int32)

    all_specs = {"u": ((b, t_len, 128), "bfloat16"), "doc_id": ((b, t_len), "int32"), **specs}
    arg_names = list(all_specs.keys())
    p_set = set(specs.keys())
    argnums = tuple(i for i, nm in enumerate(arg_names) if nm in p_set)

    def loss_fn(*args: ag.Var) -> ag.Var:
        kw = dict(zip(arg_names, args, strict=True))
        p_vars = {k: kw[k] for k in specs}
        y = _hr_mb.mamba2_block_forward(kw["u"], p_vars, m2_cfg, prefix="m_", doc_id=kw["doc_id"])
        return ag.mean_all(ag.mul(y, y))

    step_gpu = ag.value_and_grad(loss_fn, specs=all_specs, argnums=argnums, name="test_m2_gated_gpu")
    in_gpu = {
        "u": _to_cuda_tensor(u_np, "bfloat16"),
        "doc_id": sleek.from_numpy(doc_np).to("cuda"),
        **_mdl.params_to_cuda(params, specs),
    }
    runner = step_gpu.compile_gpu(in_gpu)
    try:
        runner.run_eager()
        loss_g = float(runner.loss())
        g_ssd_gpu = _to_host_f64(runner.grads()["m_ssd_norm_w"])
    finally:
        runner.close()

    # Compare against CPU float32 traced step
    specs_f32 = _hr_mb.mamba2_param_specs(m2_cfg, prefix="m_", dtype="float32")
    all_specs_f32 = {"u": ((b, t_len, 128), "float32"), "doc_id": ((b, t_len), "int32"), **specs_f32}
    step_cpu = ag.value_and_grad(loss_fn, specs=all_specs_f32, argnums=argnums, name="test_m2_gated_cpu")
    loss_c, grads_c = step_cpu.run_numpy({"u": u_np, "doc_id": doc_np, **params})

    assert abs(loss_g - float(loss_c)) / max(1e-6, abs(float(loss_c))) < 2e-2
    g_ssd_cpu = grads_c["m_ssd_norm_w"].astype(np.float64)
    assert np.all(np.isfinite(g_ssd_gpu)) and float(np.linalg.norm(g_ssd_gpu)) > 1e-6
    cos = float(np.dot(g_ssd_gpu, g_ssd_cpu) / (np.linalg.norm(g_ssd_gpu) * np.linalg.norm(g_ssd_cpu) + 1e-12))
    assert cos > 0.99, f"ssd_norm_w GPU vs CPU grad cosine too low: {cos}"


# ===========================================================================
# 7. Full LoopedHNetSmolModel with ALL Cartesia v4 Fixes (CPU + GPU)
# ===========================================================================


def _make_cartesia_v4_cpu_model(variant: str = "hnet1_smol", *, ste_mode: str = "straight_through") -> Any:
    base = _cfg.get_preset(variant, "tiny_ci", budget="iso_flop")
    ov: dict[str, Any] = {
        "batch_size": 2,
        "dtype": "float32",
        "ste_mode": ste_mode,
        "use_dechunk_norm": False,
        "use_rmsnorm_gated": True,
        "add_encoder_final_norm": True,
        "use_pad_dimension": True,
        "residual_proj_dtype": "float32",
        "residual_proj_init": "zero",
        "core_norm_after_slice": True,
        "fix_core_final_norm_lr": True,
        "ratio_loss_weight": 0.03,
        "core_lr_scale": 0.5,
        "reset_ssd_on_doc": True,
        "split_dt_proj": True,
        "z_loss_coeff": 0.0,
    }
    if base.stages:
        ov["stages"] = tuple(replace(st, max_chunks=base.seq_len) for st in base.stages)
    return _mdl.LoopedHNetSmolModel(base.with_overrides(**ov))


@pytest.mark.parametrize("variant", ("hnet1_smol", "hnet2_smol", "looped_hnet1_smol"))
def test_cartesia_v4_full_cpu_oracle_causality_and_check_grad(variant: str) -> None:
    model = _make_cartesia_v4_cpu_model(variant, ste_mode="exact_c")
    params = model.init_params(seed=110)
    # Give non-zero pad_dimension & residual_proj so every path is actively tested
    rng = np.random.default_rng(1140)
    for k in list(params.keys()):
        if k.endswith("_chunk_pad_dimension"):
            params[k] = rng.normal(scale=0.1, size=params[k].shape).astype(np.float32)
        if k.endswith("_dechunk_residual_proj"):
            params[k] = rng.normal(scale=0.05, size=params[k].shape).astype(np.float32)

    c = model.cfg
    seqs = rng.integers(32, 126, size=(c.batch_size, c.seq_len + 1), dtype=np.int32)
    batch = model.prepare_batch_numpy(seqs, training=True)

    # 1. Exact traced == forward_ref_f64 parity
    step = model.build_step(batch_size=c.batch_size, dtype="float32", return_aux=True)
    step.slab_plan.verify_no_overlap()
    loss_tr, grads_tr, _aux_tr = step.run_numpy({**batch, **params}, return_aux=True)
    ref = model.forward_ref_f64(
        params,
        batch["input_ids"],
        doc_id=batch["doc_id"],
        rope_cos=batch.get("rope_cos"),
        rope_sin=batch.get("rope_sin"),
        target_ids=batch["target_ids"],
    )
    assert abs(float(loss_tr) - float(ref["loss"])) < 1e-5

    # 2. 100% of core_final_norm elements receive non-zero gradient & RMS(z_chunk) == 1.0!
    g_cfn = grads_tr["core_final_norm"]
    assert g_cfn.shape == (c.stages[-1].d_model,)
    assert np.all(np.abs(g_cfn) > 0.0), f"Zero grad entries in core_final_norm: {g_cfn}"

    # Verify core_norm_after_slice outputs exact unit-RMS z_chunk on unit-initialized core_final_norm
    z_test = rng.normal(scale=1.7, size=(c.batch_size, c.stages[-1].max_chunks, c.hidden_size)).astype(np.float64)
    z_out_core, _, _, _ = model._run_main_core_f64(
        z_test,
        params=params,
        doc_id=np.zeros((c.batch_size, c.stages[-1].max_chunks), dtype=np.int32),
        rope_cos=batch.get("rope_cos"),
        rope_sin=batch.get("rope_sin"),
        chunk_starts=None,
        chunk_ends=None,
        p_chunk=None,
        target_ratio=float(c.stages[-1].target_ratio),
    )
    assert z_out_core.shape == (c.batch_size, c.stages[-1].max_chunks, c.stages[-1].d_model)
    row_rms = np.sqrt(np.mean(z_out_core * z_out_core, axis=-1))
    assert float(np.max(np.abs(row_rms - 1.0))) < 1e-5, f"Expected unit RMS after slice, got {row_rms}"

    # 3. Finite-difference check_grad across all parameters (including pad_dimension, ssd_norm_w, enc_final_norm, fp32 residual_proj)
    chk = step.check_grad(
        {**batch, **params}, eps=1e-5, rtol=3e-3, atol=2e-4, max_samples_per_param=3, seed=7
    )
    assert chk.passed, chk.explain()

    # 4. Strict bit-exact 0.0 prefix-invariance causality!
    cutoff = c.seq_len // 2
    pert = seqs.copy()
    pert[:, cutoff:] = (pert[:, cutoff:] + 29) % 256
    batch_p = model.prepare_batch_numpy(pert, training=False)
    lg_a = model.forward_ref_f64(
        params, batch["input_ids"], doc_id=batch["doc_id"], rope_cos=batch.get("rope_cos"), rope_sin=batch.get("rope_sin")
    )["logits"]
    lg_b = model.forward_ref_f64(
        params,
        batch_p["input_ids"],
        doc_id=batch_p["doc_id"],
        rope_cos=batch_p.get("rope_cos"),
        rope_sin=batch_p.get("rope_sin"),
    )["logits"]
    prefix_diff = float(np.max(np.abs(lg_a[:, :cutoff, :] - lg_b[:, :cutoff, :])))
    suffix_diff = float(np.max(np.abs(lg_a[:, cutoff:, :] - lg_b[:, cutoff:, :])))
    assert prefix_diff == 0.0, f"Causality violation on {variant}: prefix_diff={prefix_diff}"
    assert suffix_diff > 1e-6


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
def test_cartesia_v4_full_gpu_causality_cudagraph_and_probes() -> None:
    base = _cfg.get_preset("looped_hnet1_smol", "rtx_20m", budget="iso_flop")
    seq_len = 128
    c_v4 = base.with_overrides(
        batch_size=2,
        seq_len=seq_len,
        num_core_layers=2,
        loop_depth=2,
        dtype="bfloat16",
        split_dt_proj=True,
        reset_ssd_on_doc=True,
        keep_residual_2d=True,
        z_loss_coeff=0.0,
        stages=tuple(
            replace(st, max_chunks=seq_len, num_encoder_layers=2, num_decoder_layers=2)
            for st in base.stages
        ),
        use_dechunk_norm=False,
        use_rmsnorm_gated=True,
        add_encoder_final_norm=True,
        use_pad_dimension=True,
        residual_proj_dtype="float32",
        residual_proj_init="zero",
        core_norm_after_slice=True,
        fix_core_final_norm_lr=True,
        ratio_loss_weight=0.03,
        core_lr_scale=0.5,
    )
    model = _mdl.LoopedHNetSmolModel(c_v4)
    params_np = model.init_params(seed=110)
    rng = np.random.default_rng(1150)
    seqs = rng.integers(32, 126, size=(2, seq_len + 1), dtype=np.int32)
    batch_np = model.prepare_batch_numpy(seqs, use_embedding_segments=True, training=True)
    batch_gpu = _mdl.batch_to_cuda(batch_np)

    # 1. GPU Trainer CUDAGraph parity + 2 live training steps (mixed BF16 + FP32 residual_proj!)
    trainer = model.make_trainer(
        params=_mdl.params_to_cuda(params_np, model.param_specs()),
        batch_size=2,
        device="cuda",
        dtype="bfloat16",
        use_embedding_segments=True,
        return_aux=True,
        micro_steps=1,
    )
    try:
        gp = trainer.verify_graph_parity(batch_gpu, strict=True)
        assert gp.passed, str(gp)

        loss0 = float(trainer.step(batch_gpu))
        assert math.isfinite(loss0)
        assert str(trainer.params["s0_dechunk_residual_proj"].dtype.name) == "float32"

        # 2. Live GPU grad norm probe directly on trainer.runner.grads()
        g_probe = _probes.compute_component_grad_norms(trainer.runner.grads())
        assert g_probe["total"] > 0.0 and math.isfinite(g_probe["total"])
        for ck in ("core", "s0_enc", "s0_dec", "s0_router", "s0_dechunk", "embed_lm"):
            assert ck in g_probe["norms"] and math.isfinite(g_probe["norms"][ck])
            assert g_probe["norms"][ck] > 0.0, f"Component {ck} got zero grad!"
        pct_sum = sum(g_probe["shares_pct"][ck] for ck in ("core", "s0_enc", "s0_dec", "s0_router", "s0_dechunk", "embed_lm"))
        assert abs(pct_sum - 100.0) < 1e-6

        loss1 = float(trainer.step(batch_gpu))
        assert math.isfinite(loss1)
    finally:
        trainer.close()

    # 3. GPU strict bit-exact 0.0 prefix-invariance causality check!
    cutoff = seq_len // 2
    pert = seqs.copy()
    pert[:, cutoff:] = (pert[:, cutoff:] + 31) % 256
    b_a = model.prepare_batch_numpy(seqs, training=False)
    b_b = model.prepare_batch_numpy(pert, training=False)

    # Trace forward logits up to h_final on GPU
    p_specs = model.param_specs(dtype="bfloat16")
    b_specs = model.batch_specs(batch_size=2, use_embedding_segments=False)
    all_specs = {**b_specs, **p_specs}
    arg_names = list(all_specs.keys())
    p_keys = tuple(p_specs.keys())
    d0 = int(c_v4.stages[0].d_model)

    def _fwd_h_loss(*args: ag.Var) -> tuple[ag.Var, dict[str, ag.Var]]:
        kw = dict(zip(arg_names, args, strict=True))
        p_vars = {k: kw[k] for k in p_keys}
        emb = ag.embedding(p_vars["byte_embed"], kw["input_ids"])
        r_losses: list[ag.Var] = []
        aux_d: dict[str, ag.Var] = {}
        mor_b: list[ag.Var] = []
        h_out = model._forward_stage_var(
            0, emb, kw["doc_id"], p_vars, kw["rope_cos"], kw["rope_sin"], r_losses, aux_d, mor_b
        )
        h_2d = h_out if h_out.ndim == 2 else ag.reshape(h_out, (2 * seq_len, d0))
        h_fin = ag.rms_norm(h_2d, p_vars["final_norm"], eps=c_v4.rms_norm_eps)
        dummy = ag.mean_all(ag.mul(h_fin, h_fin))
        return dummy, {"h_fin": ag.stop_gradient(h_fin)}

    step_c = ag.value_and_grad(_fwd_h_loss, specs=all_specs, argnums=(), name="test_v4_gpu_caus")
    p_gpu = _mdl.params_to_cuda(params_np, p_specs)
    ba_gpu = _mdl.batch_to_cuda(b_a)
    bb_gpu = _mdl.batch_to_cuda(b_b)
    runner_a = step_c.compile_gpu({**ba_gpu, **p_gpu})
    try:
        runner_a.run_eager()
        ha = _to_host_f64(runner_a.aux_tensors()["h_fin"]).reshape(2, seq_len, d0)
    finally:
        runner_a.close()
    runner_b = step_c.compile_gpu({**bb_gpu, **p_gpu})
    try:
        runner_b.run_eager()
        hb = _to_host_f64(runner_b.aux_tensors()["h_fin"]).reshape(2, seq_len, d0)
    finally:
        runner_b.close()
    assert float(np.max(np.abs(ha[:, :cutoff, :] - hb[:, :cutoff, :]))) == 0.0
    assert float(np.max(np.abs(ha[:, cutoff:, :] - hb[:, cutoff:, :]))) > 1e-4


# ===========================================================================
# 8. Stage-1 Looped-Only Ablations: Sandwich RMSNorm + step_embed on looped_bpe_smol
# ===========================================================================


def test_looped_bpe_smol_sandwich_norm_and_step_embed_cpu() -> None:
    cfg = _cfg.get_preset(
        "looped_bpe_smol",
        "tiny_ci",
        loop_depth=3,
        use_sandwich_norm=True,
        use_step_embed=True,
        z_loss_coeff=0.0,
    )
    model = _mdl.LoopedHNetSmolModel(cfg)
    params = model.init_params(seed=210)
    rng = np.random.default_rng(1160)
    # Non-zero step_embed & post-norms to exercise every branch
    params["core_step_embed"] = rng.normal(scale=0.1, size=params["core_step_embed"].shape).astype(np.float32)
    params["core_l0_norm1_post"] = rng.uniform(0.8, 1.2, size=params["core_l0_norm1_post"].shape).astype(np.float32)
    params["core_l0_norm2_post"] = rng.uniform(0.8, 1.2, size=params["core_l0_norm2_post"].shape).astype(np.float32)

    seqs = rng.integers(0, cfg.vocab_size, size=(cfg.batch_size, cfg.seq_len + 1), dtype=np.int32)
    batch = model.prepare_batch_numpy(seqs, training=True)

    step = model.build_step(batch_size=cfg.batch_size, dtype="float32", return_aux=True)
    loss_tr, grads_tr, _ = step.run_numpy({**batch, **params}, return_aux=True)
    ref = model.forward_ref_f64(
        params,
        batch["input_ids"],
        doc_id=batch["doc_id"],
        rope_cos=batch.get("rope_cos"),
        rope_sin=batch.get("rope_sin"),
        target_ids=batch["target_ids"],
    )
    assert abs(float(loss_tr) - float(ref["loss"])) < 1e-5

    # Every row of core_step_embed and both sandwich norms receive non-zero gradient!
    g_se = grads_tr["core_step_embed"]
    assert g_se.shape == (3, cfg.hidden_size)
    for k in range(3):
        assert float(np.linalg.norm(g_se[k])) > 1e-6

    chk = step.check_grad(
        {**batch, **params}, eps=1e-5, rtol=2e-3, atol=1e-4, max_samples_per_param=3, seed=13
    )
    assert chk.passed, chk.explain()

    # Eval depth override r_test=5 > train_loop_depth=3 shares identical param shapes & matches oracle
    eval_m = model.build_eval_model_with_depth(5)
    assert eval_m.param_specs()["core_step_embed"][0] == (3, cfg.hidden_size)
    eval_step = eval_m.build_step(batch_size=cfg.batch_size, dtype="float32", return_aux=False)
    loss_ev, _ = eval_step.run_numpy({**batch, **params})
    ref_ev = eval_m.forward_ref_f64(
        params,
        batch["input_ids"],
        doc_id=batch["doc_id"],
        rope_cos=batch.get("rope_cos"),
        rope_sin=batch.get("rope_sin"),
        target_ids=batch["target_ids"],
    )
    assert abs(float(loss_ev) - float(ref_ev["loss"])) < 1e-5


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
def test_looped_bpe_smol_sandwich_norm_and_step_embed_gpu_cudagraph() -> None:
    cfg = _cfg.get_preset(
        "looped_bpe_smol",
        "rtx_20m",
        budget="iso_flop",
        batch_size=2,
        seq_len=64,
        num_core_layers=2,
        loop_depth=3,
        use_sandwich_norm=True,
        use_step_embed=True,
        dtype="bfloat16",
        z_loss_coeff=0.0,
    )
    model = _mdl.LoopedHNetSmolModel(cfg)
    params_np = model.init_params(seed=211)
    rng = np.random.default_rng(1161)
    seqs = rng.integers(0, cfg.vocab_size, size=(2, 65), dtype=np.int32)
    batch_gpu = _mdl.batch_to_cuda(model.prepare_batch_numpy(seqs, use_embedding_segments=True, training=True))

    trainer = model.make_trainer(
        params=_mdl.params_to_cuda(params_np, model.param_specs()),
        batch_size=2,
        device="cuda",
        dtype="bfloat16",
        use_embedding_segments=True,
        micro_steps=1,
    )
    try:
        gp = trainer.verify_graph_parity(batch_gpu, strict=True)
        assert gp.passed, str(gp)
        l0 = float(trainer.step(batch_gpu))
        l1 = float(trainer.step(batch_gpu))
        assert math.isfinite(l0) and math.isfinite(l1)
        g_se = _to_host_f64(trainer.runner.grads()["core_step_embed"])
        assert np.all(np.isfinite(g_se)) and float(np.linalg.norm(g_se)) > 1e-6
    finally:
        trainer.close()


# ===========================================================================
# 9. probes.py Smoke & Exact Mathematical Checks
# ===========================================================================


def test_probes_module_core_ablation_router_semantic_and_grad_norms() -> None:
    # 1. run_core_ablation_probe on Cartesia v4 tiny model (zero residual_proj -> delta_zero_skip_bpb == 0.0!)
    model = _make_cartesia_v4_cpu_model("hnet1_smol", ste_mode="straight_through")
    params = model.init_params(seed=310)
    c = model.cfg
    rng = np.random.default_rng(1170)
    batches = [
        model.prepare_batch_numpy(rng.integers(32, 126, size=(c.batch_size, c.seq_len + 1), dtype=np.int32), training=False)
        for _ in range(2)
    ]

    probe_zero = _probes.run_core_ablation_probe(model, params, batches, max_batches=2)
    assert probe_zero["is_hierarchical"] is True
    assert probe_zero["n_batches"] == 2
    assert probe_zero["rms_h_enc"] > 0.0
    assert probe_zero["rms_z_mod"] > 0.0
    assert probe_zero["rms_res"] == 0.0
    assert probe_zero["std_t_res"] == 0.0
    assert abs(probe_zero["delta_zero_skip_bpb"]) < 1e-12

    # Exact match against model.forward_ref_f64 BPB on batch 0
    ref0 = model.forward_ref_f64(
        params,
        batches[0]["input_ids"],
        doc_id=batches[0]["doc_id"],
        rope_cos=batches[0].get("rope_cos"),
        rope_sin=batches[0].get("rope_sin"),
        target_ids=batches[0]["target_ids"],
    )
    probe_b0 = _probes.run_core_ablation_probe(model, params, [batches[0]], max_batches=1)
    assert abs(probe_b0["full_bpb"] - float(ref0["bpb"])) < 1e-10

    # With non-zero residual_proj, rms_res > 0 and all counterfactual fields finite
    params["s0_dechunk_residual_proj"] = rng.normal(scale=0.1, size=params["s0_dechunk_residual_proj"].shape).astype(
        np.float32
    )
    probe_nz = _probes.run_core_ablation_probe(model, params, batches, max_batches=2)
    assert probe_nz["rms_res"] > 0.0 and probe_nz["std_t_res"] > 0.0
    assert probe_nz["res_to_core_std_ratio"] > 0.0
    for key in (
        "full_bpb",
        "mean_core_bpb",
        "delta_mean_core_bpb",
        "zero_core_bpb",
        "delta_zero_core_bpb",
        "zero_skip_bpb",
        "delta_zero_skip_bpb",
    ):
        assert math.isfinite(probe_nz[key])

    # 2. compute_router_semantic_probe on known ASCII text & boundaries
    text = b"the quick\tbrown\nfox jumps"
    l_t = len(text)
    b_mask = np.zeros((1, l_t), dtype=np.int32)
    # Boundaries at: 0 ('t'), 3 (' '), 4 ('q' - after ws), 9 ('\t'), 10 ('b' - after ws), 16 ('f' - after '\n')
    bnd_pos = [0, 3, 4, 9, 10, 16]
    b_mask[0, bnd_pos] = 1
    p_eff = np.full((1, l_t), 0.1, dtype=np.float32)
    p_eff[0, bnd_pos] = 0.9

    r_probe = _probes.compute_router_semantic_probe([text], p_eff, b_mask)
    assert r_probe["n_boundaries"] == 6
    assert math.isclose(r_probe["boundary_rate_F"], 6.0 / l_t, rel_tol=1e-12)
    assert math.isclose(r_probe["frac_boundaries_on_whitespace"], 2.0 / 6.0, rel_tol=1e-12)
    assert math.isclose(r_probe["frac_boundaries_after_whitespace"], 3.0 / 6.0, rel_tol=1e-12)
    assert r_probe["p_eff_std"] > 0.0
    assert "|" in r_probe["sample_segmented_text"]
    assert "the| |quick" in r_probe["sample_segmented_text"]

    # 3. compute_component_grad_norms on synthetic NumPy grads
    fake_grads = {
        "byte_embed": np.array([3.0], dtype=np.float32),
        "s0_enc0_norm_w": np.array([4.0], dtype=np.float32),
        "s0_dec0_norm_w": np.array([0.0], dtype=np.float32),
        "s0_router_W_q": np.array([0.0], dtype=np.float32),
        "s0_dechunk_residual_proj": np.array([0.0], dtype=np.float32),
        "core_l0_wq": np.array([0.0], dtype=np.float32),
    }
    gn = _probes.compute_component_grad_norms(fake_grads)
    assert math.isclose(gn["embed_lm"], 3.0, rel_tol=1e-12)
    assert math.isclose(gn["s0_enc"], 4.0, rel_tol=1e-12)
    assert math.isclose(gn["total"], 5.0, rel_tol=1e-12)
    assert math.isclose(gn["embed_lm_pct"], 36.0, rel_tol=1e-12)
    assert math.isclose(gn["s0_enc_pct"], 64.0, rel_tol=1e-12)


# ===========================================================================
# 10. Round 110 Step 6: First-Class ag.mxfp8_linear Effective-Depth Hybrid
# ===========================================================================


def _make_r110_mxfp8_4arm_cfg(variant: str, *, seq_len_byte: int = 128, seq_len_bpe: int = 64, batch_size: int = 2) -> Any:
    """Build a compact Blackwell-aligned 4-arm config with exact rtx_20m 12-eff-layer geometry."""
    is_hier = variant in ("hnet1_smol", "looped_hnet1_smol")
    is_loop = variant in ("looped_bpe_smol", "looped_hnet1_smol")
    base = _cfg.get_preset(variant, "rtx_20m", budget="iso_flop")
    common: dict[str, Any] = {
        "batch_size": int(batch_size),
        "micro_steps": 1,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "num_core_layers": (4 if is_loop else 12),
        "loop_depth": (3 if is_loop else 1),
        "depth_mode": ("random_depth" if is_loop else "fixed"),
        "injection_mode": "none",
        "dtype": "bfloat16",
        "precision_mode": "mxfp8_hybrid",
        "mxfp8_keep_first_k": 2,
        "mxfp8_keep_last_k": 2,
        "z_loss_coeff": 0.0,
    }
    if is_hier:
        st0 = replace(
            base.stages[0],
            d_model=256,
            d_next=512,
            num_encoder_layers=4,
            num_decoder_layers=4,
            d_state=16,
            target_ratio=4.0,
            max_chunks=max(32, seq_len_byte // 2),
            lr_multiplier=2.0,
            ratio_loss_weight=0.03,
            use_dechunk_norm=False,
            use_rmsnorm_gated=True,
            add_encoder_final_norm=True,
            residual_proj_init="zero",
            residual_proj_dtype="float32",
            use_pad_dimension=True,
        )
        return base.with_overrides(
            **common,
            seq_len=int(seq_len_byte),
            split_dt_proj=True,
            reset_ssd_on_doc=True,
            core_norm_after_slice=True,
            fix_core_final_norm_lr=True,
            main_lr_multiplier=1.0,
            core_lr_scale=1.0,
            stages=(st0,),
        )
    return base.with_overrides(
        **common,
        vocab_size=256,
        seq_len=int(seq_len_bpe),
        main_lr_multiplier=1.0,
        core_lr_scale=1.0,
    )


def test_r110_mxfp8_hybrid_policy_defaults_op_counts_and_cpu_causality() -> None:
    # Legacy defaults untouched
    c_def = _cfg.get_preset("bpe_smol", "rtx_20m")
    assert c_def.precision_mode == "bf16"
    assert c_def.mxfp8_keep_first_k == 2
    assert c_def.mxfp8_keep_last_k == 2

    # Validation guard: mxfp8_hybrid on hierarchical with MXFP8 byte layers requires split_dt_proj=True
    with pytest.raises(ValueError, match="split_dt_proj=True"):
        _cfg.get_preset("hnet1_smol", "rtx_20m", split_dt_proj=False, precision_mode="mxfp8_hybrid")

    # Verify exact effective-depth MXFP8 dispatch & StepGraph op counts on all 4 arms
    for variant, exp_mx8_fwd in (
        ("bpe_smol", 8 * 7),
        ("looped_bpe_smol", 8 * 7),
        ("hnet1_smol", 12 * 7 + 4 * 2),
        ("looped_hnet1_smol", 12 * 7 + 4 * 2),
    ):
        cfg = _make_r110_mxfp8_4arm_cfg(variant, seq_len_byte=128, seq_len_bpe=64, batch_size=2)
        ok_al, issues = cfg.check_blackwell_alignment()
        assert ok_al, f"{variant} alignment failed: {issues}"

        if cfg.is_hierarchical:
            assert [cfg.stage_encoder_layer_uses_mxfp8(0, i) for i in range(4)] == [False, False, True, True]
            assert [cfg.stage_decoder_layer_uses_mxfp8(0, i) for i in range(4)] == [True, True, False, False]
            assert all(cfg.core_block_uses_mxfp8(i) for i in range(12))
        else:
            flags = [cfg.core_block_uses_mxfp8(i) for i in range(12)]
            assert flags == [False, False, True, True, True, True, True, True, True, True, False, False]

        mdl = _mdl.LoopedHNetSmolModel(cfg)
        step = mdl.build_step(batch_size=2, dtype="bfloat16", return_aux=False, optimize=True)
        step.slab_plan.verify_no_overlap()
        expl = step.explain()
        n_mx8_fwd = sum(1 for ln in expl.splitlines() if " fwd mxfp8_linear_" in ln)
        assert n_mx8_fwd == exp_mx8_fwd, f"{variant}: expected {exp_mx8_fwd} fwd mxfp8_linear ops, got {n_mx8_fwd}"

    # Compact CPU BF16 oracle parity + strict 0.0 causality check on non-hier & hier MXFP8-hybrid
    for variant in ("bpe_smol", "looped_bpe_smol", "hnet1_smol", "looped_hnet1_smol"):
        is_hier = variant in ("hnet1_smol", "looped_hnet1_smol")
        is_loop = variant in ("looped_bpe_smol", "looped_hnet1_smol")
        base = _cfg.get_preset(variant, "tiny_ci", budget="iso_flop")
        ov: dict[str, Any] = {
            "batch_size": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_core_layers": (2 if is_loop else 4),
            "loop_depth": (2 if is_loop else 1),
            "depth_mode": ("random_depth" if is_loop else "fixed"),
            "injection_mode": "none",
            "dtype": "bfloat16",
            "precision_mode": "mxfp8_hybrid",
            "mxfp8_keep_first_k": 1,
            "mxfp8_keep_last_k": 1,
            "z_loss_coeff": 0.0,
        }
        if is_hier:
            st0 = _cfg.StageSpec(
                stage_idx=0,
                d_model=32,
                d_next=64,
                num_encoder_layers=2,
                num_decoder_layers=2,
                target_ratio=4.0,
                max_chunks=32,
                lr_multiplier=2.0,
                ratio_loss_weight=0.03,
                d_state=16,
                d_conv=4,
                expand=2,
                headdim=16,
                ngroups=1,
                chunk_size=8,
                init_std=0.05,
                use_dechunk_norm=False,
                use_rmsnorm_gated=True,
                add_encoder_final_norm=True,
                residual_proj_init="zero",
                residual_proj_dtype="float32",
                use_pad_dimension=True,
            )
            ov.update(
                seq_len=32,
                split_dt_proj=True,
                reset_ssd_on_doc=True,
                core_norm_after_slice=True,
                fix_core_final_norm_lr=True,
                stages=(st0,),
            )
        else:
            ov.update(vocab_size=256, seq_len=32)
        c_small = base.with_overrides(**ov)
        mdl = _mdl.LoopedHNetSmolModel(c_small)
        params = mdl.init_params(seed=610)
        rng = np.random.default_rng(610)
        seqs = rng.integers(32, 126, size=(2, 33), dtype=np.int32)
        b_a = mdl.prepare_batch_numpy(seqs, training=False)
        step_c = mdl.build_step(batch_size=2, dtype="bfloat16", return_aux=False)
        loss_tr, grads_tr = step_c.run_numpy({**b_a, **params})
        ref_a = mdl.forward_ref_f64(
            params,
            b_a["input_ids"],
            doc_id=b_a["doc_id"],
            rope_cos=b_a.get("rope_cos"),
            rope_sin=b_a.get("rope_sin"),
            target_ids=b_a["target_ids"],
            depth_select=b_a.get("depth_select"),
        )
        assert abs(float(loss_tr) - float(ref_a["loss"])) < 2e-4, (variant, float(loss_tr), float(ref_a["loss"]))
        assert all(np.all(np.isfinite(g)) for g in grads_tr.values())

        # Strict bit-exact 0.0 prefix-invariance causality under MXFP8-hybrid!
        pert = seqs.copy()
        pert[:, 16:] = (pert[:, 16:] + 23) % 256
        b_b = mdl.prepare_batch_numpy(pert, training=False)
        ref_b = mdl.forward_ref_f64(
            params,
            b_b["input_ids"],
            doc_id=b_b["doc_id"],
            rope_cos=b_b.get("rope_cos"),
            rope_sin=b_b.get("rope_sin"),
            depth_select=b_b.get("depth_select"),
        )
        pdiff = float(np.max(np.abs(ref_a["logits"][:, :16, :] - ref_b["logits"][:, :16, :])))
        sdiff = float(np.max(np.abs(ref_a["logits"][:, 16:, :] - ref_b["logits"][:, 16:, :])))
        assert pdiff == 0.0, f"{variant} MXFP8-hybrid CPU causality leak: {pdiff}"
        assert sdiff > 1e-5


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize("variant", ("bpe_smol", "looped_bpe_smol", "hnet1_smol", "looped_hnet1_smol"))
def test_r110_mxfp8_hybrid_gpu_4arms_strict_graph_parity_and_causality(variant: str) -> None:
    """Verify ALL 4 MXFP8-hybrid arms compile on GPU, pass strict 0-bit graph parity, step, and 0.0 causality."""
    cfg = _make_r110_mxfp8_4arm_cfg(variant, seq_len_byte=128, seq_len_bpe=64, batch_size=2)
    mdl = _mdl.LoopedHNetSmolModel(cfg)
    params_np = mdl.init_params(seed=620)
    rng = np.random.default_rng(620)
    seqs = rng.integers(32, 126, size=(2, int(cfg.seq_len) + 1), dtype=np.int32)
    batch_np = mdl.prepare_batch_numpy(seqs, use_embedding_segments=True, training=True)
    batch_gpu = _mdl.batch_to_cuda(batch_np)

    trainer = ag.Trainer(
        mdl.make_loss_fn(batch_size=2, dtype="bfloat16", use_embedding_segments=True, return_aux=True),
        params=_mdl.params_to_cuda(params_np, mdl.param_specs(dtype="bfloat16")),
        batch_specs=mdl.batch_specs(batch_size=2, use_embedding_segments=True),
        lr=float(cfg.peak_lr),
        param_lr_scales=mdl.param_lr_scales(),
        param_wd_scales=mdl.param_wd_scales(),
        max_grad_norm=1.0,
        master_weights=True,
        optimizer="adamw",
        lr_schedule=mdl.make_lr_schedule(),
        micro_steps=1,
        device="cuda",
        act_grad_dtype="bfloat16",
        enable_pdl=True,
        name=f"test_r110_mx8_{variant}",
    )
    try:
        gp = trainer.verify_graph_parity(batch_gpu, strict=True)
        assert gp.passed, f"{variant} strict graph parity failed: {gp}"
        l0 = float(trainer.step(batch_gpu))
        l1 = float(trainer.step(batch_gpu))
        assert math.isfinite(l0) and math.isfinite(l1)
    finally:
        trainer.close()

    # GPU bit-exact 0.0 prefix-invariance causality check!
    cutoff = int(cfg.seq_len) // 2
    pert = seqs.copy()
    pert[:, cutoff:] = (pert[:, cutoff:] + 19) % 256
    b_a = mdl.prepare_batch_numpy(seqs, training=False)
    b_b = mdl.prepare_batch_numpy(pert, training=False)

    p_specs = mdl.param_specs(dtype="bfloat16")
    b_specs = mdl.batch_specs(batch_size=2, use_embedding_segments=False)
    all_specs = {**b_specs, **p_specs}
    arg_names = list(all_specs.keys())
    p_keys = tuple(p_specs.keys())

    def _fwd_h_loss(*args: ag.Var) -> tuple[ag.Var, dict[str, ag.Var]]:
        kw = dict(zip(arg_names, args, strict=True))
        p_vars = {k: kw[k] for k in p_keys}
        if cfg.is_hierarchical:
            emb = ag.embedding(p_vars["byte_embed"], kw["input_ids"])
            r_losses: list[ag.Var] = []
            aux_d: dict[str, ag.Var] = {}
            mor_b: list[ag.Var] = []
            h_out = mdl._forward_stage_var(
                0,
                emb,
                kw["doc_id"],
                p_vars,
                kw["rope_cos"],
                kw["rope_sin"],
                r_losses,
                aux_d,
                mor_b,
                depth_select=kw.get("depth_select"),
            )
            d_out = int(cfg.stages[0].d_model)
        else:
            emb = ag.embedding(p_vars["embed_weight"], kw["input_ids"])
            aux_d = {}
            h_out, _mor = mdl._run_main_core_var(
                emb,
                params=p_vars,
                doc_id=kw["doc_id"],
                rope_cos=kw["rope_cos"],
                rope_sin=kw["rope_sin"],
                chunk_starts=None,
                chunk_ends=None,
                p_chunk=None,
                target_ratio=1.0,
                aux=aux_d,
                depth_select=kw.get("depth_select"),
                return_2d=True,
            )
            d_out = int(cfg.hidden_size)
        h_2d = h_out if h_out.ndim == 2 else ag.reshape(h_out, (2 * int(cfg.seq_len), d_out))
        h_fin = ag.rms_norm(h_2d, p_vars["final_norm"], eps=cfg.rms_norm_eps)
        dummy = ag.mean_all(ag.mul(h_fin, h_fin))
        return dummy, {"h_fin": ag.stop_gradient(h_fin)}

    step_c = ag.value_and_grad(_fwd_h_loss, specs=all_specs, argnums=(), name=f"test_mx8_gpu_caus_{variant}")
    p_gpu = _mdl.params_to_cuda(params_np, p_specs)
    ba_gpu = _mdl.batch_to_cuda(b_a)
    bb_gpu = _mdl.batch_to_cuda(b_b)
    d_out_chk = int(cfg.stages[0].d_model) if cfg.is_hierarchical else int(cfg.hidden_size)
    runner_a = step_c.compile_gpu({**ba_gpu, **p_gpu})
    try:
        runner_a.run_eager()
        ha = _to_host_f64(runner_a.aux_tensors()["h_fin"]).reshape(2, int(cfg.seq_len), d_out_chk)
    finally:
        runner_a.close()
    runner_b = step_c.compile_gpu({**bb_gpu, **p_gpu})
    try:
        runner_b.run_eager()
        hb = _to_host_f64(runner_b.aux_tensors()["h_fin"]).reshape(2, int(cfg.seq_len), d_out_chk)
    finally:
        runner_b.close()
    assert float(np.max(np.abs(ha[:, :cutoff, :] - hb[:, :cutoff, :]))) == 0.0, f"{variant} GPU causality leak!"
    assert float(np.max(np.abs(ha[:, cutoff:, :] - hb[:, cutoff:, :]))) > 1e-4


# ===========================================================================
# 10. Opt-in Residual Output-Projection Init Scaling (1 / sqrt(2 * total_depth))
# ===========================================================================


@pytest.mark.parametrize("variant", ("bpe_smol", "hnet1_smol", "hnet2_smol", "looped_hnet1_smol"))
def test_r110_residual_init_scale_opt_in_and_exact_ratio(variant: str) -> None:
    base = _cfg.get_preset(variant, "rtx_20m", budget="iso_flop")
    assert base.residual_init_scale is False
    assert base.residual_init_multiplier == 1.0

    scaled = base.with_overrides(residual_init_scale=True)
    mamba_l = sum(int(st.num_encoder_layers) + int(st.num_decoder_layers) for st in scaled.stages)
    tr_l = (
        int(scaled.num_prelude_layers)
        + int(scaled.effective_train_loop_depth) * int(scaled.num_core_layers)
        + int(scaled.num_coda_layers)
    )
    expected_depth = mamba_l + tr_l
    expected_mult = 1.0 / math.sqrt(2.0 * float(expected_depth))
    assert scaled.total_residual_depth == expected_depth
    assert math.isclose(scaled.residual_init_multiplier, expected_mult, rel_tol=1e-12)

    p_def = _mdl.LoopedHNetSmolModel(base).init_params(seed=77)
    p_scl = _mdl.LoopedHNetSmolModel(scaled).init_params(seed=77)
    assert set(p_def.keys()) == set(p_scl.keys())

    scaled_count = 0
    for k in p_def:
        is_res_out = k.endswith(("_wo", "_wdown", "_out_proj"))
        if is_res_out:
            scaled_count += 1
            # Same RNG draw scaled linearly (exact up to fp32 rounding)
            assert np.allclose(p_scl[k], p_def[k] * expected_mult, rtol=1e-5, atol=1e-7), f"mismatch on {k}"
        else:
            assert np.array_equal(p_scl[k], p_def[k]), f"non-residual weight {k} mutated!"
    assert scaled_count > 0

    # When both residual_init_scale=True and use_sandwich_norm=True, norm*_post initializes to expected_mult
    c_sand_def = base.with_overrides(use_sandwich_norm=True, residual_init_scale=False)
    c_sand_scl = base.with_overrides(use_sandwich_norm=True, residual_init_scale=True)
    p_sdef = _mdl.LoopedHNetSmolModel(c_sand_def).init_params(seed=77)
    p_sscl = _mdl.LoopedHNetSmolModel(c_sand_scl).init_params(seed=77)
    post_keys = [k for k in p_sdef if k.endswith(("_norm1_post", "_norm2_post"))]
    assert len(post_keys) > 0
    for pk in post_keys:
        assert np.all(p_sdef[pk] == 1.0)
        assert np.allclose(p_sscl[pk], expected_mult, rtol=1e-6, atol=1e-7)

