# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-Only Verification Suite for Round 109 v3 Architecture & Strictly Causal Depth Recipes.

100% PyTorch-free (``SLEEK_DSL_BLOCK=torch``), zero private ``sleek._*`` imports, zero GPU required.

Covers:
  1. Legacy non-causal mode quarantine (``entropy_coupled`` / ``entropy_coupled_v2`` require
     explicit ``allow_noncausal_legacy=True``).
  2. Mamba-2 v3 upgrades: ``split_dt_proj=True`` (multiple-of-32 ``in_proj_zxbc``), ``reset_ssd_on_doc=True``
     (exact ``Doc 0 -> Doc 1`` isolation + finite-diff gradcheck), ``keep_residual_2d=True``
     (``fuse_add_rms_norm`` across all Mamba-2 layers + ``final_norm``), and opt-in ``use_mxfp8_byte_proj=True``
     (bit-exact OCP MXFP8 oracle vs ``sleek.dsl.interpret`` + all 6 MX8 plans).
  3. ``actual_gpu_flops_per_byte()`` static ``M_cap`` padding accounting & multi-stage
     ``stage_ratio_loss_weight`` overrides.
  4. All 4 strictly causal v3 depth modes (``fixed``, ``random_depth``, ``ouro_deep_sup`` in both
     ``full`` and ``two_step`` modes, and ``causal_pchunk_depth``): exact ``forward_ref_f64 == traced``
     parity, exact finite-difference ``check_grad``, bit-exact ``0.0`` causality, ``Doc 0 -> Doc 1``
     isolation, and 100% ``decode_2d.py`` parity.
  5. Outer byte-skip regularization (``byte_skip_scale``, ``byte_skip_dropout_prob``/``seed``,
     ``residual_proj_lr_scale``) & training ``l2_persist_window`` core weight arena planner.
  6. Offline Blackwell PTX compile audit (``0 B`` stack spills, ``lint=True`` across
     ``sm_120a, sm_100f, sm_103f, sm_107f``) for all new Mamba-2, ``model.py``, and ``decode_2d.py`` kernels.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sleek.autograd as ag
from sleek import dsl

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
_d2 = _load_local("decode_2d")
_hr = _mdl.load_hnet_repro_modules()
_hr_cfg = _hr["config"]
_hr_mb = _hr["mamba2_block"]


# ===========================================================================
# 1. Hard Invariants: Zero PyTorch & Zero Private sleek._* Imports
# ===========================================================================


def test_zero_torch_and_zero_private_sleek_imports_v3_owned_files() -> None:
    assert "torch" not in sys.modules
    owned = (
        HNET_REPRO_DIR / "mamba2_block.py",
        ROOT / "config.py",
        ROOT / "model.py",
        ROOT / "decode_2d.py",
        ROOT / "tests" / "test_causality_guard.py",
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
# 2. Quarantine Non-Causal Legacy Depth Modes
# ===========================================================================


@pytest.mark.parametrize("legacy_mode", ("entropy_coupled", "entropy_coupled_v2"))
def test_quarantine_noncausal_legacy_modes_raise_value_error(legacy_mode: str) -> None:
    with pytest.raises(ValueError, match="quarantined"):
        _cfg.get_preset("looped_hnet1_smol", "tiny_ci", depth_mode=legacy_mode)

    with pytest.raises(ValueError, match="quarantined"):
        _cfg.get_preset("looped_hnet2_smol", "rtx_20m", depth_mode=legacy_mode)

    # Explicit opt-in for audit regression tests succeeds
    opt_in = _cfg.get_preset(
        "looped_hnet1_smol", "tiny_ci", depth_mode=legacy_mode, allow_noncausal_legacy=True
    )
    assert opt_in.depth_mode == legacy_mode
    assert opt_in.allow_noncausal_legacy is True


# ===========================================================================
# 3. Mamba-2 v3: split_dt_proj, reset_ssd_on_doc, keep_residual_2d & MXFP8
# ===========================================================================


def test_split_dt_proj_alignment_parity_and_step_equivalence() -> None:
    # rtx_20m (1056) and b200_60m (1088) in_proj_zxbc are exact multiples of 32
    c_rtx = _cfg.get_preset("looped_hnet1_smol", "rtx_20m", split_dt_proj=True, use_mxfp8_byte_proj=True)
    assert c_rtx.stages[0].d_in_proj_zxbc == 1056
    assert (c_rtx.stages[0].d_in_proj_zxbc % 32) == 0
    assert c_rtx.check_blackwell_alignment()[0]

    c_b200 = _cfg.get_preset("looped_hnet1_smol", "b200_60m", split_dt_proj=True, use_mxfp8_byte_proj=True)
    assert c_b200.stages[0].d_in_proj_zxbc == 1088
    assert (c_b200.stages[0].d_in_proj_zxbc % 32) == 0
    assert c_b200.check_blackwell_alignment()[0]

    # Exact initial output parity vs fused in_proj + exact step==prefill parity
    m2_cfg = _hr_cfg.HNetMamba2Config(
        d_model=32, expand=2, headdim=16, d_state=8, d_conv=4, ngroups=1, chunk_size=4
    )
    p_fused = _hr_mb.mamba2_init_params(m2_cfg, prefix="m_", seed=7, split_dt_proj=False)
    p_split = _hr_mb.mamba2_init_params(m2_cfg, prefix="m_", seed=7, split_dt_proj=True)
    assert p_split["m_in_proj_zxbc"].shape == (m2_cfg.d_inner + m2_cfg.d_conv_ch, m2_cfg.d_model)
    assert p_split["m_dt_proj"].shape == (m2_cfg.nheads, m2_cfg.d_model)
    assert sum(v.size for v in p_split.values()) == sum(v.size for v in p_fused.values())

    rng = np.random.default_rng(11)
    u = rng.normal(scale=0.3, size=(2, 8, m2_cfg.d_model)).astype(np.float64)
    doc_id = np.array([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 2, 2, -1]], dtype=np.int32)
    y_fused = _hr_mb.mamba2_block_prefill_numpy(u, p_fused, m2_cfg, prefix="m_", doc_id=doc_id, split_dt_proj=False)
    y_split = _hr_mb.mamba2_block_prefill_numpy(u, p_split, m2_cfg, prefix="m_", doc_id=doc_id, split_dt_proj=True)
    assert float(np.max(np.abs(y_fused - y_split))) == 0.0

    # Autoregressive step parity with split_dt_proj=True
    u1 = u[:1]
    y_pref = _hr_mb.mamba2_block_prefill_numpy(u1, p_split, m2_cfg, prefix="m_", doc_id=None, split_dt_proj=True)
    state = _hr_mb.Mamba2State(
        conv_state=np.zeros((1, m2_cfg.d_conv - 1, m2_cfg.d_conv_ch), dtype=np.float64),
        ssm_state=np.zeros((1, m2_cfg.nheads, m2_cfg.headdim, m2_cfg.d_state), dtype=np.float64),
    )
    ys = []
    for t in range(u1.shape[1]):
        yt, state = _hr_mb.mamba2_block_step_numpy(u1[:, t, :], p_split, state, m2_cfg, prefix="m_", split_dt_proj=True)
        ys.append(yt)
    assert float(np.max(np.abs(y_pref - np.stack(ys, axis=1)))) < 1e-12


def test_reset_ssd_on_doc_isolation_and_gradcheck() -> None:
    m2_cfg = _hr_cfg.HNetMamba2Config(
        d_model=32, expand=2, headdim=16, d_state=8, d_conv=4, ngroups=1, chunk_size=4
    )
    p_split = _hr_mb.mamba2_init_params(m2_cfg, prefix="m_", seed=7, split_dt_proj=True)
    rng = np.random.default_rng(19)
    u = rng.normal(scale=0.3, size=(2, 8, m2_cfg.d_model)).astype(np.float64)
    doc_id = np.array([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 2, 2, -1]], dtype=np.int32)
    u_pert = u.copy()
    u_pert[0, :4, :] += 1.75

    # Without reset, Doc 0 leaks into Doc 1; with reset_ssd_on_doc=True, Doc 0 -> Doc 1 == 0.0!
    y_no_a = _hr_mb.mamba2_block_prefill_numpy(u, p_split, m2_cfg, prefix="m_", doc_id=doc_id, split_dt_proj=True, reset_ssd_on_doc=False)
    y_no_b = _hr_mb.mamba2_block_prefill_numpy(u_pert, p_split, m2_cfg, prefix="m_", doc_id=doc_id, split_dt_proj=True, reset_ssd_on_doc=False)
    assert float(np.max(np.abs(y_no_a[0, 4:, :] - y_no_b[0, 4:, :]))) > 1e-9

    y_rst_a = _hr_mb.mamba2_block_prefill_numpy(u, p_split, m2_cfg, prefix="m_", doc_id=doc_id, split_dt_proj=True, reset_ssd_on_doc=True)
    y_rst_b = _hr_mb.mamba2_block_prefill_numpy(u_pert, p_split, m2_cfg, prefix="m_", doc_id=doc_id, split_dt_proj=True, reset_ssd_on_doc=True)
    assert float(np.max(np.abs(y_rst_a[0, 4:, :] - y_rst_b[0, 4:, :]))) == 0.0

    # Exact finite-difference check_grad on traced StepGraph (split_dt_proj + reset_ssd_on_doc + keep_residual_2d)
    target = rng.normal(scale=0.3, size=(2 * 8, m2_cfg.d_model)).astype(np.float32)
    p_specs = _hr_mb.mamba2_param_specs(m2_cfg, prefix="m_", dtype="float32", split_dt_proj=True)
    all_specs = {
        "u": ((2 * 8, m2_cfg.d_model), "float32"),
        "doc_id": ((2, 8), "int32"),
        "target": ((2 * 8, m2_cfg.d_model), "float32"),
        **p_specs,
    }
    arg_names = list(all_specs.keys())
    p_set = set(p_specs.keys())
    argnums = tuple(i for i, nm in enumerate(arg_names) if nm in p_set)

    def _loss(*args: ag.Var) -> ag.Var:
        kw = dict(zip(arg_names, args, strict=True))
        p = {k: kw[k] for k in p_specs}
        y = _hr_mb.mamba2_block_forward(
            kw["u"],
            p,
            m2_cfg,
            prefix="m_",
            doc_id=kw["doc_id"],
            split_dt_proj=True,
            reset_ssd_on_doc=True,
            keep_residual_2d=True,
        )
        y2 = ag.rms_norm(y, p["m_norm_w"], eps=m2_cfg.rms_norm_eps)
        return ag.mse_loss(y2, kw["target"])

    step = ag.value_and_grad(_loss, specs=all_specs, argnums=argnums, name="test_m2v3_rst", optimize=True)
    assert any(r.rule == "fuse_add_rms_norm" for r in step.optimizations)
    inputs = {
        "u": u.reshape(2 * 8, m2_cfg.d_model).astype(np.float32),
        "doc_id": doc_id,
        "target": target,
        **{k: v.astype(np.float32) for k, v in p_split.items()},
    }
    chk = step.check_grad(inputs, rtol=3e-3, atol=3e-3)
    assert chk.passed, str(chk)


def test_keep_residual_2d_triggers_fuse_add_rms_norm_all_mamba2_layers() -> None:
    cfg_2d = _cfg.get_preset(
        "looped_hnet1_smol", "rtx_20m", split_dt_proj=True, reset_ssd_on_doc=True, keep_residual_2d=True
    )
    mdl = _mdl.LoopedHNetSmolModel(cfg_2d)
    step = mdl.build_step(batch_size=1, dtype="bfloat16", optimize=True)
    m2_fused = [
        r
        for r in step.optimizations
        if r.rule == "fuse_add_rms_norm"
        and any(tag in r.detail for tag in ("s0_enc", "s0_dec", "dechunk", "final_norm"))
    ]
    # enc0->1, enc1->2, enc2->3 (3) + dechunk (1) + dec0->1, dec1->2, dec2->3 (3) + dec3->final_norm (1) = 8
    assert len(m2_fused) >= 8, f"Expected >= 8 fused add_rms_norm ops across Mamba-2 + final_norm, got {len(m2_fused)}"


def test_mxfp8_byte_proj_oracle_dsl_parity_and_requires_split_dt() -> None:
    with pytest.raises(ValueError, match="split_dt_proj=True"):
        _cfg.get_preset("looped_hnet1_smol", "rtx_20m", split_dt_proj=False, use_mxfp8_byte_proj=True)

    rng = np.random.default_rng(42)
    x_mx = rng.normal(scale=0.5, size=(32, 64)).astype(np.float32)
    w_mx = rng.normal(scale=0.5, size=(64, 64)).astype(np.float32)
    progs = _hr_mb.mxfp8_linear_programs()
    assert set(progs.keys()) == {"qrows", "qcols", "dual_q", "fwd_bf16", "dx_bf16", "dw_f32"}
    for fn in progs.values():
        assert dsl.make_plan(fn) is not None

    # Bit-exact 0.0 GEMM parity between clean-room NumPy OCP MXFP8 oracle and sleek.dsl.interpret!
    qx = dsl.interpret(progs["qrows"], {"x": x_mx}, mode="exact")["q"]
    qw = dsl.interpret(progs["qrows"], {"x": w_mx}, mode="exact")["q"]
    y_dsl = np.asarray(dsl.interpret(progs["fwd_bf16"], {"a": qx, "b": qw}, mode="bound")["c"]["value"], dtype=np.float64)
    y_np = (
        _hr_mb.mxfp8_quantize_dequantize_numpy(x_mx).astype(np.float64)
        @ _hr_mb.mxfp8_quantize_dequantize_numpy(w_mx).astype(np.float64).T
    )
    assert float(np.max(np.abs(y_dsl - y_np))) == 0.0

    # Traced Mamba-2 block with use_mxfp8_byte_proj=True matches prefill oracle
    m2_cfg = _hr_cfg.HNetMamba2Config(
        d_model=32, expand=2, headdim=16, d_state=16, d_conv=4, ngroups=1, chunk_size=4
    )
    p_mx = _hr_mb.mamba2_init_params(m2_cfg, prefix="m_", seed=9, split_dt_proj=True)
    u_mx = rng.normal(scale=0.3, size=(2, 16, 32)).astype(np.float64)
    doc_mx = np.zeros((2, 16), dtype=np.int32)
    doc_mx[0, 8:] = 1
    y_ref = _hr_mb.mamba2_block_prefill_numpy(
        u_mx, p_mx, m2_cfg, prefix="m_", doc_id=doc_mx, split_dt_proj=True, reset_ssd_on_doc=True, use_mxfp8_byte_proj=True
    )
    p_specs = _hr_mb.mamba2_param_specs(m2_cfg, prefix="m_", dtype="float32", split_dt_proj=True)
    all_specs = {
        "u": ((2 * 16, 32), "float32"),
        "doc_id": ((2, 16), "int32"),
        "target": ((2 * 16, 32), "float32"),
        **p_specs,
    }
    an = list(all_specs.keys())
    p_set = set(p_specs.keys())
    ag_nums = tuple(i for i, nm in enumerate(an) if nm in p_set)

    def _mx_loss(*args: ag.Var) -> ag.Var:
        kw = dict(zip(an, args, strict=True))
        p = {k: kw[k] for k in p_specs}
        y = _hr_mb.mamba2_block_forward(
            kw["u"],
            p,
            m2_cfg,
            prefix="m_",
            doc_id=kw["doc_id"],
            split_dt_proj=True,
            reset_ssd_on_doc=True,
            keep_residual_2d=True,
            use_mxfp8_byte_proj=True,
        )
        return ag.mse_loss(y, kw["target"])

    step_mx = ag.value_and_grad(_mx_loss, specs=all_specs, argnums=ag_nums, name="test_m2_mx8", optimize=True)
    loss_mx, grads_mx = step_mx.run_numpy(
        {
            "u": u_mx.reshape(2 * 16, 32).astype(np.float32),
            "doc_id": doc_mx,
            "target": np.zeros((2 * 16, 32), dtype=np.float32),
            **{k: v.astype(np.float32) for k, v in p_mx.items()},
        }
    )
    assert abs(float(loss_mx) - float(np.mean(y_ref**2))) < 1e-5
    assert all(np.all(np.isfinite(g)) for g in grads_mx.values())


# ===========================================================================
# 4. Actual GPU FLOPs Accounting & Multi-Stage stage_ratio_loss_weight
# ===========================================================================


def test_actual_gpu_flops_per_byte_and_multistage_ratio_loss_weight() -> None:
    for scale in ("rtx_20m", "b200_60m"):
        for budget in ("iso_param", "iso_flop"):
            rows = _cfg.build_iso_budget_table(scale, budget=budget)
            assert len(rows) == 6
            for row in rows:
                assert "actual_mflops_per_byte" in row
                assert "actual_flops_delta_pct" in row
                assert "padding_overhead_ratio" in row
                if "hnet" in row["variant"]:
                    assert row["actual_mflops_per_byte"] > row["mflops_per_byte"]
                    assert row["padding_overhead_ratio"] > 1.1
                else:
                    assert row["actual_mflops_per_byte"] == row["mflops_per_byte"]
                    assert row["padding_overhead_ratio"] == 1.0

    # ouro_deep_sup accounts for extra decode branches
    c_fix = _cfg.get_preset("looped_hnet1_smol", "rtx_20m", depth_mode="fixed")
    c_ods_full = _cfg.get_preset("looped_hnet1_smol", "rtx_20m", depth_mode="ouro_deep_sup", ouro_deep_sup_mode="full")
    c_ods_2s = _cfg.get_preset("looped_hnet1_smol", "rtx_20m", depth_mode="ouro_deep_sup", ouro_deep_sup_mode="two_step")
    assert c_ods_full.actual_gpu_flops_per_byte()["total"] > c_ods_2s.actual_gpu_flops_per_byte()["total"]
    assert c_ods_2s.actual_gpu_flops_per_byte()["total"] > c_fix.actual_gpu_flops_per_byte()["total"]

    # Multi-stage stage_ratio_loss_weight override applies to ALL stages
    c2_scalar = _cfg.get_preset("looped_hnet2_smol", "rtx_20m", stage_ratio_loss_weight=0.07)
    assert c2_scalar.stage_ratio_loss_weights == (0.07, 0.07)
    c2_tuple = _cfg.get_preset("looped_hnet2_smol", "rtx_20m", stage_ratio_loss_weight=(0.04, 0.09))
    assert c2_tuple.stage_ratio_loss_weights == (0.04, 0.09)
    with pytest.raises(ValueError, match="sequence length"):
        _cfg.get_preset("looped_hnet2_smol", "rtx_20m", stage_ratio_loss_weight=(0.05,))


# ===========================================================================
# 5. Strictly Causal v3 Depth Modes: ouro_deep_sup, causal_pchunk_depth, random_depth
# ===========================================================================


@pytest.mark.parametrize("variant", ("looped_hnet1_smol", "looped_hnet2_smol", "looped_bpe_smol"))
@pytest.mark.parametrize("ods_mode", ("full", "two_step"))
def test_ouro_deep_sup_parity_causality_and_gradcheck(variant: str, ods_mode: str) -> None:
    cfg = _cfg.get_preset(
        variant,
        "tiny_ci",
        depth_mode="ouro_deep_sup",
        ouro_deep_sup_mode=ods_mode,
        mor_loss_weight=0.02,
        split_dt_proj=True,
        reset_ssd_on_doc=True,
        keep_residual_2d=True,
    )
    mdl = _mdl.LoopedHNetSmolModel(cfg)
    specs = mdl.param_specs()
    assert sum(math.prod(sh) for sh, _ in specs.values()) == cfg.parameter_count()
    if cfg.is_hierarchical:
        assert "core_exit_gate_wp" in specs and "core_exit_gate_wl" in specs
    else:
        assert "core_exit_gate_w" in specs and "core_exit_gate_b" in specs

    params = mdl.init_params(seed=31)
    rng = np.random.default_rng(31)
    seqs = rng.integers(0, cfg.vocab_size, size=(cfg.batch_size, cfg.seq_len + 1), dtype=np.int32)
    doc_id = np.zeros((cfg.batch_size, cfg.seq_len), dtype=np.int32)
    doc_id[0, cfg.seq_len // 2 :] = 1
    batch = mdl.prepare_batch_numpy(seqs, doc_id=doc_id)

    step = mdl.build_step(batch_size=cfg.batch_size, return_aux=False, optimize=True)
    loss_tr, grads_tr = step.run_numpy({**batch, **params})
    ref = mdl.forward_ref_f64(
        params,
        batch["input_ids"],
        doc_id=batch.get("doc_id"),
        target_ids=batch["target_ids"],
        aux_depth_select=batch.get("aux_depth_select"),
    )
    assert abs(float(loss_tr) - float(ref["loss"])) < 1e-4
    assert all(np.all(np.isfinite(g)) for g in grads_tr.values())

    # Exact finite-difference check_grad (verifying exit gate w, b, wp, wl + core + stages!)
    n_samples = 2 if variant == "looped_hnet2_smol" else 4
    chk = step.check_grad({**batch, **params}, max_samples_per_param=n_samples, rtol=5e-3, atol=5e-3)
    assert chk.passed, str(chk)


def test_causal_pchunk_depth_analytical_centering_monotonicity_and_zero_extra_params() -> None:
    cfg = _cfg.get_preset("looped_hnet1_smol", "tiny_ci", depth_mode="causal_pchunk_depth")
    assert cfg.param_count_breakdown()["exit_gate"] == 0

    # Analytical centering: prev_chunk_len == target_ratio=6, p_chunk == 0.75 -> surprise == 0.5 -> symmetric weights!
    st = np.array([[0, 6, 12, 18]], dtype=np.int32)
    doc = np.array([[0, 0, 0, 0]], dtype=np.int32)
    pc = np.array([[0.75, 0.75, 0.75, 0.75]], dtype=np.float32)
    w = _mdl.causal_pchunk_depth_weights_numpy(st, doc, pc, target_ratio=6.0, loop_depth=3, temp=0.15)
    assert np.allclose(w[0, 1, 0], w[0, 1, 2], atol=1e-12)
    assert w[0, 1, 1] > w[0, 1, 0]

    # Higher p_chunk & shorter prev_chunk_len monotonically increases expected depth E[r]
    st_m = np.array([[0, 12, 14, 15]], dtype=np.int32)  # prev_lens: [target=6, 12 (long), 2 (short), 1 (shortest)]
    pc_m = np.array([[0.75, 0.52, 0.85, 0.99]], dtype=np.float32)
    w_m = _mdl.causal_pchunk_depth_weights_numpy(st_m, doc, pc_m, target_ratio=6.0, loop_depth=4, temp=0.15)
    er = w_m[0] @ np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    assert er[1] < er[2] < er[3], f"Expected monotonically rising E[r], got {er}"

    # Document boundary resets prev_chunk_len to target_ratio (Doc 0 -> Doc 1 == 0.0!)
    doc2 = np.array([[0, 0, 1, 1]], dtype=np.int32)
    st_a = np.array([[0, 2, 16, 19]], dtype=np.int32)
    st_b = np.array([[0, 11, 16, 19]], dtype=np.int32)
    w_a = _mdl.causal_pchunk_depth_weights_numpy(st_a, doc2, pc, target_ratio=6.0, loop_depth=4)
    w_b = _mdl.causal_pchunk_depth_weights_numpy(st_b, doc2, pc, target_ratio=6.0, loop_depth=4)
    assert float(np.max(np.abs(w_a[0, 2:] - w_b[0, 2:]))) == 0.0


def test_random_depth_single_static_graph_dynamic_selector_and_gradcheck() -> None:
    cfg = _cfg.get_preset(
        "looped_hnet1_smol",
        "tiny_ci",
        depth_mode="random_depth",
        random_depth_min=1,
        random_depth_max=3,
        split_dt_proj=True,
        reset_ssd_on_doc=True,
    )
    mdl = _mdl.LoopedHNetSmolModel(cfg)
    params = mdl.init_params(seed=41)
    rng = np.random.default_rng(41)
    seqs = rng.integers(0, cfg.vocab_size, size=(cfg.batch_size, cfg.seq_len + 1), dtype=np.int32)
    doc_id = np.zeros((cfg.batch_size, cfg.seq_len), dtype=np.int32)

    # ONE static AutogradStep handles k=1, 2, 3 dynamically with ZERO graph recapture!
    step = mdl.build_step(batch_size=cfg.batch_size, return_aux=False, optimize=True)
    losses: list[float] = []
    for k in (1, 2, 3):
        batch = mdl.prepare_batch_numpy(seqs, doc_id=doc_id, step_depth_k=k)
        loss_tr, grads_tr = step.run_numpy({**batch, **params})
        ref = mdl.forward_ref_f64(
            params, batch["input_ids"], doc_id=doc_id, target_ids=batch["target_ids"], depth_select=batch["depth_select"]
        )
        assert abs(float(loss_tr) - float(ref["loss"])) < 1e-4
        assert all(np.all(np.isfinite(g)) for g in grads_tr.values())
        losses.append(float(loss_tr))

        # Exact equivalence against fixed eval model at r_test = k!
        eval_m = _mdl.LoopedHNetSmolModel(cfg.with_overrides(depth_mode="fixed").with_eval_loop_depth(k))
        ref_k = eval_m.forward_ref_f64(params, batch["input_ids"], doc_id=doc_id, target_ids=batch["target_ids"])
        assert float(np.max(np.abs(ref["logits"] - ref_k["logits"]))) < 1e-12

    assert len({round(v, 5) for v in losses}) == 3  # distinct depths produce distinct losses

    # Finite-diff gradcheck at k=2
    batch_k2 = mdl.prepare_batch_numpy(seqs, doc_id=doc_id, step_depth_k=2)
    chk = step.check_grad({**batch_k2, **params}, max_samples_per_param=4, rtol=5e-3, atol=5e-3)
    assert chk.passed, str(chk)


def test_outer_byte_skip_regularization_and_lr_scale() -> None:
    cfg = _cfg.get_preset(
        "looped_hnet1_smol",
        "tiny_ci",
        byte_skip_scale=0.5,
        byte_skip_dropout_prob=0.25,
        byte_skip_dropout_seed=77,
        residual_proj_lr_scale=0.1,
        split_dt_proj=True,
        reset_ssd_on_doc=True,
    )
    assert cfg.effective_residual_bypass_scale == 0.5
    mdl = _mdl.LoopedHNetSmolModel(cfg)
    lr_scales = mdl.param_lr_scales()
    assert math.isclose(lr_scales["s0_dechunk_residual_proj"], cfg.stages[0].lr_multiplier * 0.1, rel_tol=1e-12)

    params = mdl.init_params(seed=55)
    rng = np.random.default_rng(55)
    seqs = rng.integers(0, cfg.vocab_size, size=(cfg.batch_size, cfg.seq_len + 1), dtype=np.int32)
    doc_id = np.zeros((cfg.batch_size, cfg.seq_len), dtype=np.int32)

    b_tr1 = mdl.prepare_batch_numpy(seqs, doc_id=doc_id, training=True)
    b_tr2 = mdl.prepare_batch_numpy(seqs, doc_id=doc_id, training=True)
    b_ev = mdl.prepare_batch_numpy(seqs, doc_id=doc_id, training=False)
    assert np.array_equal(b_tr1["byte_skip_mask"], b_tr2["byte_skip_mask"])  # deterministic seed!
    assert np.all(b_ev["byte_skip_mask"] == 1.0)
    assert np.any(b_tr1["byte_skip_mask"] == 0.0)

    step = mdl.build_step(batch_size=cfg.batch_size, return_aux=False, optimize=True)
    loss_tr, _ = step.run_numpy({**b_tr1, **params})
    ref = mdl.forward_ref_f64(
        params,
        b_tr1["input_ids"],
        doc_id=doc_id,
        target_ids=b_tr1["target_ids"],
        byte_skip_mask=b_tr1["byte_skip_mask"],
    )
    assert abs(float(loss_tr) - float(ref["loss"])) < 1e-4

    # Strict causality preserved under outer byte-skip dropout
    t_cut = cfg.seq_len // 2
    inp_p = b_tr1["input_ids"].reshape(cfg.batch_size, cfg.seq_len).copy()
    inp_p[:, t_cut:] = (inp_p[:, t_cut:] + 11) % cfg.vocab_size
    ref_p = mdl.forward_ref_f64(
        params, inp_p.reshape(-1), doc_id=doc_id, byte_skip_mask=b_tr1["byte_skip_mask"]
    )
    assert float(np.max(np.abs(ref["logits"][:, :t_cut] - ref_p["logits"][:, :t_cut]))) == 0.0


# ===========================================================================
# 6. decode_2d.py v3 Strictly Causal Depth Parity & Training L2 Helper
# ===========================================================================


@pytest.mark.parametrize("num_stages", (1, 2))
@pytest.mark.parametrize("halt_mode", ("none", "ouro_deep_sup", "causal_pchunk_depth", "random_depth"))
def test_decode_2d_all_v3_modes_causality_and_split_dt_parity(num_stages: int, halt_mode: str) -> None:
    make_fn = _d2.decode2d_1stage_gpu if num_stages == 1 else _d2.decode2d_2stage_gpu
    r_act = 2 if halt_mode == "random_depth" else None
    cfg_f = make_fn(r_max=4, max_seq_len=32, halt_mode=halt_mode, split_dt_proj=False, random_depth_active=r_act)
    cfg_s = make_fn(r_max=4, max_seq_len=32, halt_mode=halt_mode, split_dt_proj=True, random_depth_active=r_act)

    p_f = _d2.init_decode_2d_params_np(cfg_f, seed=101)
    p_s = _d2.init_decode_2d_params_np(cfg_s, seed=101)
    if halt_mode == "ouro_deep_sup":
        for p in (p_f, p_s):
            p["core_exit_gate_wp"] = np.array([0.8], dtype=np.float32)
            p["core_exit_gate_wl"] = np.array([-0.5], dtype=np.float32)

    rng = np.random.default_rng(77)
    byte_ids = rng.integers(32, 127, size=(20,), dtype=np.int32)
    lg_f, _, _ = _d2.decode_2d_sequence_ref_f64(cfg_f, p_f, byte_ids)
    lg_s, _, st_s = _d2.decode_2d_sequence_ref_f64(cfg_s, p_s, byte_ids)
    assert float(np.max(np.abs(lg_f - lg_s))) == 0.0

    caus = _d2.verify_decode_2d_causality_f64(cfg_s, p_s, byte_ids)
    assert caus["strictly_causal"], caus
    if halt_mode == "random_depth":
        assert all(d == 2 for d in st_s.chunk_depths)


def test_training_l2_persist_window_core_arena_planner() -> None:
    c_rtx = _cfg.get_preset("looped_hnet1_smol", "rtx_20m")
    p_rtx = _d2.plan_training_core_l2_residency(c_rtx, dtype="bfloat16")
    assert p_rtx["num_tensors"] > 0
    assert p_rtx["arena_bytes"] > 0
    assert p_rtx["per_device"]["rtx5070ti"]["fits_entire_core_in_l2"] is True
    assert p_rtx["per_device"]["b200"]["fits_entire_core_in_l2"] is True

    c_b200 = _cfg.get_preset("looped_hnet1_smol", "b200_60m")
    p_b200 = _d2.plan_training_core_l2_residency(c_b200, dtype="bfloat16")
    assert p_b200["per_device"]["b200"]["fits_entire_core_in_l2"] is True


# ===========================================================================
# 7. Offline Blackwell PTX Audit (0 B Stack/Spills, 0 Lint Errors)
# ===========================================================================


def test_all_v3_ptx_kernels_zero_spill_clean_lint_all_4_blackwell_targets() -> None:
    m2_rep = _hr_mb.compile_all_mamba2_v3_ptx()
    assert len(m2_rep) == 16
    for kname, per_tgt in m2_rep.items():
        for tgt, st in per_tgt.items():
            assert st["stack_bytes"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0, (kname, tgt, st)

    mdl_rep = _mdl.compile_all_model_v3_ptx()
    assert len(mdl_rep) == 10
    for kname, per_tgt in mdl_rep.items():
        for tgt, st in per_tgt.items():
            assert st["stack_bytes"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0, (kname, tgt, st)

    d2_rep = _d2.compile_all_decode_2d_v3_ptx()
    assert len(d2_rep) == 18
    for kname, per_tgt in d2_rep.items():
        for tgt, st in per_tgt.items():
            assert st["stack_bytes"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0, (kname, tgt, st)
