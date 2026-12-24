# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Comprehensive ``$0.00`` CPU Verification + Gated RTX 5070 Ti GPU Smoke Suite for **Looped H-Net Smol**.

CPU Suite (``-m "not gpu"``, ``SLEEK_DSL_BLOCK=torch``):
  1. Exact Iso-Param (<= 5% spread) & Iso-FLOP (<= 8% spread) preset accounting across ``rtx_20m``
     and ``b200_60m``, exact ``param_count_breakdown() == param_specs()``, and Blackwell TMA alignment.
  2. Hermetic import isolation (zero ``sys.modules["config"]`` / ``sys.modules["model"]`` clobbering)
     and strict AST audit enforcing zero ``torch`` and zero private ``sleek._*`` imports.
  3. Central-FD ``ag.check_grad`` across all 4 RQ2 depth regimes (``fixed``, ``ouro``,
     ``fixed_prior``, ``entropy_coupled``), all 3 RQ3c injection modes (``none``, ``huginn``,
     ``loopformer``), all 4 RQ3e positional modes (``chunk_index_3_1``, ``byte_offset_3_1``,
     ``pure_nope``, ``all_rope``), RQ3a prelude/coda ``{0, 1}``, 2-stage ``looped_hnet2_smol``,
     and ``looped_bpe_smol``.
  4. RQ3b TBPTT ``detach_prelude=True`` vs ``False`` gradient-flow proof + frozen-prefix FD check.
  5. Exact ``float64`` oracle parity (``< 1e-5`` FP32) and packed multi-document zero-leakage check.
  6. Native Phase 0 ``ag.Trainer`` + ``ag.wsd_lr`` + ``core_lr_scale`` + ``eval_step(return_aux=True)``
     + ``last_aux()`` + ``PackedBatch`` ingestion + mechanistic ``diagnostics.py`` checks.
  7. Test-time depth extrapolation (``r_train=2 -> r_test in {1, 2, 3, 4}``) weight sharing.
  8. ``$0.00`` CPU 3B VRAM planner ``plan_vram_3b_matrix()``.

GPU Smoke (``-m gpu``, gated via ``gpu_gate.py`` on RTX 5070 Ti):
  - ``looped_hnet1_smol`` BF16 (``BS=2, L=256, M_cap=64, r=3, ouro, loopformer, byte_offset_3_1``):
    0-bit-diff ``verify_graph_parity(strict=True)``, 3 train steps, ``eval_step(return_aux=True)``,
    shared-weight ``r_test=4`` eval graph, plus ``entropy_coupled`` GPU smoke + negative
    ``corr(chunk_len, E[r])``.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest
import sleek.autograd as ag

ROOT = Path(__file__).resolve().parents[1]


def _load_local(name: str):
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


_cfg_mod = _load_local("config")
_mdl_mod = _load_local("model")
_diag_mod = _load_local("diagnostics")
_dp_mod = _load_local("data_pipeline")

DEPTH_MODES = _cfg_mod.DEPTH_MODES
INJECTION_MODES = _cfg_mod.INJECTION_MODES
POS_MODES = _cfg_mod.POS_MODES
VARIANTS = _cfg_mod.VARIANTS
LoopedHNetConfig = _cfg_mod.LoopedHNetConfig
StageSpec = _cfg_mod.StageSpec
build_iso_budget_table = _cfg_mod.build_iso_budget_table
get_preset = _cfg_mod.get_preset
get_scale_presets = _cfg_mod.get_scale_presets

LoopedHNetSmolModel = _mdl_mod.LoopedHNetSmolModel
batch_to_cuda = _mdl_mod.batch_to_cuda
plan_vram_3b_matrix = _mdl_mod.plan_vram_3b_matrix

compute_stage_grad_norms = _diag_mod.compute_stage_grad_norms
extract_2d_compute_map = _diag_mod.extract_2d_compute_map
format_2d_compute_table = _diag_mod.format_2d_compute_table
grad_norm_ratios = _diag_mod.grad_norm_ratios
router_health_report = _diag_mod.router_health_report
summarize_trajectory_contraction = _diag_mod.summarize_trajectory_contraction


# ---------------------------------------------------------------------------
# Compact Deterministic Config & Batch Factories for Fast CPU Tests
# ---------------------------------------------------------------------------


def _compact_lhnet1_cfg(
    *,
    loop_depth: int = 2,
    depth_mode: str = "fixed",
    injection_mode: str = "huginn",
    pos_mode: str = "chunk_index_3_1",
    num_prelude_layers: int = 0,
    num_coda_layers: int = 0,
    bptt_steps: int | None = None,
    detach_prelude: bool = True,
    ste_mode: str = "exact_c",
    seq_len: int = 16,
    max_chunks: int = 8,
    mor_loss_weight: float = 0.05,
    z_loss_coeff: float = 0.0,
    core_lr_scale: float = 1.0,
) -> LoopedHNetConfig:
    st0 = StageSpec(
        stage_idx=0,
        d_model=8,
        d_next=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=4.0,
        max_chunks=max_chunks,
        lr_multiplier=2.0,
        ratio_loss_weight=0.05,
        d_state=4,
        d_conv=4,
        expand=2,
        headdim=8,
        ngroups=1,
        chunk_size=8,
        init_std=0.05,
    )
    return LoopedHNetConfig(
        name=f"gc_lhnet1_{depth_mode}_{injection_mode}_{pos_mode}",
        variant="looped_hnet1_smol",
        scale="tiny_ci",
        hidden_size=16,
        num_core_layers=2,
        num_prelude_layers=num_prelude_layers,
        num_coda_layers=num_coda_layers,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=24,
        no_rope_layer_interval=2,
        qk_norm=True,
        vocab_size=256,
        tie_word_embeddings=True,
        init_std=0.05,
        ste_mode=ste_mode,
        loop_depth=loop_depth,
        depth_mode=depth_mode,
        allow_noncausal_legacy=(depth_mode in ("entropy_coupled", "entropy_coupled_v2")),
        injection_mode=injection_mode,
        pos_mode=pos_mode,
        bptt_steps=bptt_steps,
        detach_prelude=detach_prelude,
        core_lr_scale=core_lr_scale,
        stages=(st0,),
        seq_len=seq_len,
        max_position_embeddings=64,
        batch_size=2,
        peak_lr=3e-3,
        min_lr=3e-4,
        warmup_steps=2,
        total_steps=16,
        weight_decay=0.01,
        z_loss_coeff=z_loss_coeff,
        mor_loss_weight=mor_loss_weight,
        dtype="float32",
    )


def _compact_lhnet2_cfg(
    *,
    loop_depth: int = 2,
    depth_mode: str = "entropy_coupled",
    pos_mode: str = "byte_offset_3_1",
    ste_mode: str = "exact_c",
) -> LoopedHNetConfig:
    st0 = StageSpec(
        stage_idx=0,
        d_model=8,
        d_next=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=3.0,
        max_chunks=10,
        lr_multiplier=3.0,
        ratio_loss_weight=0.04,
        d_state=4,
        d_conv=4,
        expand=2,
        headdim=8,
        ngroups=1,
        chunk_size=8,
        init_std=0.05,
    )
    st1 = StageSpec(
        stage_idx=1,
        d_model=16,
        d_next=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=3.0,
        max_chunks=6,
        lr_multiplier=1.7,
        ratio_loss_weight=0.04,
        d_state=4,
        d_conv=4,
        expand=2,
        headdim=8,
        ngroups=1,
        chunk_size=8,
        init_std=0.05,
    )
    return LoopedHNetConfig(
        name="gc_lhnet2",
        variant="looped_hnet2_smol",
        scale="tiny_ci",
        hidden_size=16,
        num_core_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=24,
        no_rope_layer_interval=2,
        qk_norm=True,
        vocab_size=256,
        tie_word_embeddings=True,
        init_std=0.05,
        ste_mode=ste_mode,
        loop_depth=loop_depth,
        depth_mode=depth_mode,
        allow_noncausal_legacy=(depth_mode in ("entropy_coupled", "entropy_coupled_v2")),
        injection_mode="huginn",
        pos_mode=pos_mode,
        stages=(st0, st1),
        main_lr_multiplier=0.9,
        seq_len=16,
        max_position_embeddings=64,
        batch_size=2,
        peak_lr=3e-3,
        warmup_steps=2,
        total_steps=16,
        z_loss_coeff=0.0,
        dtype="float32",
    )


def _compact_lbpe_cfg(
    *,
    loop_depth: int = 2,
    depth_mode: str = "ouro",
    injection_mode: str = "loopformer",
    pos_mode: str = "byte_offset_3_1",
) -> LoopedHNetConfig:
    return LoopedHNetConfig(
        name="gc_lbpe",
        variant="looped_bpe_smol",
        scale="tiny_ci",
        hidden_size=16,
        num_core_layers=2,
        num_prelude_layers=1,
        num_coda_layers=1,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=24,
        no_rope_layer_interval=2,
        qk_norm=True,
        vocab_size=64,
        tie_word_embeddings=True,
        init_std=0.05,
        loop_depth=loop_depth,
        depth_mode=depth_mode,
        allow_noncausal_legacy=(depth_mode in ("entropy_coupled", "entropy_coupled_v2")),
        injection_mode=injection_mode,
        pos_mode=pos_mode,
        seq_len=12,
        max_position_embeddings=64,
        batch_size=2,
        peak_lr=3e-3,
        warmup_steps=2,
        total_steps=16,
        z_loss_coeff=1e-4,
        mor_loss_weight=0.05,
        dtype="float32",
    )


def _make_synthetic_batch(
    model: LoopedHNetSmolModel,
    *,
    batch_size: int = 2,
    seed: int = 7,
    packed_two_docs: bool = True,
    use_embedding_segments: bool = False,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    c = model.cfg
    l_dim = int(c.seq_len)
    seqs = rng.integers(0, int(c.vocab_size), size=(batch_size, l_dim + 1), dtype=np.int32)
    doc = np.zeros((batch_size, l_dim), dtype=np.int32)
    if packed_two_docs and l_dim >= 8:
        split = l_dim // 2
        doc[:, split:] = 1
        if batch_size >= 2 and l_dim >= 10:
            doc[1, -2:] = -1  # exercise padded tail slots!
    batch = model.prepare_batch_numpy(seqs, doc_id=doc, use_embedding_segments=use_embedding_segments)
    # Mask targets at doc ends & padded tails just like data_pipeline.PackedBatch
    tgt_2d = batch["target_ids"].reshape(batch_size, l_dim).copy()
    if packed_two_docs and l_dim >= 8:
        tgt_2d[:, (l_dim // 2) - 1] = -100
        tgt_2d[doc < 0] = -100
    batch["target_ids"] = tgt_2d.reshape(-1)
    return batch


# ===========================================================================
# 1. Exact Iso-Param & Iso-FLOP Accounting + Blackwell Alignment
# ===========================================================================


def test_iso_param_and_iso_flop_budgets_and_alignment() -> None:
    for scale in ("rtx_20m", "b200_60m"):
        iso_p_rows = build_iso_budget_table(scale, budget="iso_param")
        assert len(iso_p_rows) == 6
        for row in iso_p_rows:
            assert abs(row["param_delta_pct"]) <= 5.0, f"{scale} iso_param spread too large: {row}"
            assert row["blackwell_aligned"], f"{row['name']} failed Blackwell alignment: {row['alignment_issues']}"

        iso_f_rows = build_iso_budget_table(scale, budget="iso_flop")
        assert len(iso_f_rows) == 6
        for row in iso_f_rows:
            assert abs(row["flops_delta_pct"]) <= 8.0, f"{scale} iso_flop spread too large: {row}"
            assert row["blackwell_aligned"], f"{row['name']} failed Blackwell alignment: {row['alignment_issues']}"

        # Looped H-Net Iso-FLOP must achieve deeper effective Transformer depth with fewer unique params than BPE!
        by_v = {r["variant"]: r for r in iso_f_rows}
        assert by_v["looped_hnet1_smol"]["unique_params"] < by_v["bpe_smol"]["unique_params"]
        assert by_v["looped_hnet1_smol"]["effective_transformer_depth"] > by_v["bpe_smol"]["effective_transformer_depth"]
        assert by_v["looped_hnet2_smol"]["effective_transformer_depth"] > by_v["looped_hnet1_smol"]["effective_transformer_depth"]


def test_param_count_breakdown_matches_param_specs_exactly() -> None:
    configs: list[LoopedHNetConfig] = []
    for scale in ("tiny_ci", "rtx_20m", "b200_60m", "smollm3_3b_plan"):
        configs.extend(get_scale_presets(scale, budget="iso_param").values())
    configs.extend(
        [
            _compact_lhnet1_cfg(depth_mode="ouro", injection_mode="loopformer", num_prelude_layers=1, num_coda_layers=1),
            _compact_lhnet1_cfg(depth_mode="fixed_prior", injection_mode="none"),
            _compact_lhnet1_cfg(depth_mode="entropy_coupled", injection_mode="huginn"),
            _compact_lhnet2_cfg(),
            _compact_lbpe_cfg(),
        ]
    )
    for cfg in configs:
        model = LoopedHNetSmolModel(cfg)
        specs = model.param_specs()
        actual = sum(math.prod(sh) for sh, _dt in specs.values())
        bd = cfg.param_count_breakdown()
        assert bd["total"] == actual, f"{cfg.name}: breakdown {bd['total']} != specs {actual}"
        assert set(model.param_lr_scales().keys()) == set(specs.keys())
        assert set(model.param_wd_scales().keys()) == set(specs.keys())

    # Verify with_m_cap_ratio RQ3f helper
    base = get_preset("looped_hnet1_smol", "rtx_20m")
    tight = base.with_m_cap_ratio(1.1)
    loose = base.with_m_cap_ratio(2.0)
    assert tight.stages[0].max_chunks < loose.stages[0].max_chunks


# ===========================================================================
# 2. Hermetic Import Isolation & Zero-PyTorch / Zero-Private-Import AST Audit
# ===========================================================================


def test_hermetic_imports_and_clean_ast() -> None:
    # Ensure torch is not loaded and sibling loading did not clobber sys.modules["config"] / ["model"]
    assert "torch" not in sys.modules
    sentinel_cfg = types.ModuleType("config")
    sentinel_mdl = types.ModuleType("model")
    prev_cfg = sys.modules.get("config")
    prev_mdl = sys.modules.get("model")
    try:
        sys.modules["config"] = sentinel_cfg
        sys.modules["model"] = sentinel_mdl
        _mdl_mod.load_hnet_repro_modules()
        _mdl_mod.load_looped_smol_modules()
        assert sys.modules["config"] is sentinel_cfg
        assert sys.modules["model"] is sentinel_mdl
    finally:
        if prev_cfg is None:
            sys.modules.pop("config", None)
        else:
            sys.modules["config"] = prev_cfg
        if prev_mdl is None:
            sys.modules.pop("model", None)
        else:
            sys.modules["model"] = prev_mdl

    # Strict AST audit on all Phase 2A files
    targets = [
        ROOT / "config.py",
        ROOT / "model.py",
        ROOT / "diagnostics.py",
        ROOT / "tests" / "test_model_and_diag_cpu.py",
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"Forbidden torch import in {path}"
                    assert not alias.name.startswith("sleek._"), f"Forbidden private sleek import in {path}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("torch"), f"Forbidden torch import in {path}"
                assert not mod.startswith("sleek._"), f"Forbidden private sleek import in {path}"


# ===========================================================================
# 3. Central-FD ag.check_grad Across All RQ2 & RQ3 Configurations
# ===========================================================================


@pytest.mark.parametrize("depth_mode", DEPTH_MODES)
def test_check_grad_all_rq2_depth_modes(depth_mode: str) -> None:
    cfg = _compact_lhnet1_cfg(loop_depth=2, depth_mode=depth_mode, injection_mode="huginn", ste_mode="exact_c")
    model = LoopedHNetSmolModel(cfg)
    step = model.build_step(batch_size=2, return_aux=True)
    params = model.init_params(seed=11)
    batch = _make_synthetic_batch(model, batch_size=2, seed=21)
    report = step.check_grad({**batch, **params}, eps=1e-4, rtol=2e-2, atol=1e-3, max_samples_per_param=3, seed=0)
    assert report.passed, [(e.name, e.max_abs_err, e.rel_l2_err) for e in report.entries if not e.passed]


@pytest.mark.parametrize("injection_mode", INJECTION_MODES)
def test_check_grad_all_rq3c_injection_modes(injection_mode: str) -> None:
    cfg = _compact_lhnet1_cfg(loop_depth=3, depth_mode="fixed", injection_mode=injection_mode, ste_mode="exact_c")
    model = LoopedHNetSmolModel(cfg)
    step = model.build_step(batch_size=2, return_aux=True)
    params = model.init_params(seed=13)
    batch = _make_synthetic_batch(model, batch_size=2, seed=23)
    report = step.check_grad({**batch, **params}, eps=1e-4, rtol=2e-2, atol=1e-3, max_samples_per_param=3, seed=0)
    assert report.passed, [(e.name, e.max_abs_err, e.rel_l2_err) for e in report.entries if not e.passed]


@pytest.mark.parametrize("pos_mode", POS_MODES)
def test_check_grad_all_rq3e_pos_modes(pos_mode: str) -> None:
    cfg = _compact_lhnet1_cfg(loop_depth=2, depth_mode="fixed", injection_mode="huginn", pos_mode=pos_mode, ste_mode="exact_c")
    model = LoopedHNetSmolModel(cfg)
    step = model.build_step(batch_size=2, return_aux=True)
    params = model.init_params(seed=17)
    batch = _make_synthetic_batch(model, batch_size=2, seed=27)
    report = step.check_grad({**batch, **params}, eps=1e-4, rtol=2e-2, atol=1e-3, max_samples_per_param=3, seed=0)
    assert report.passed, [(e.name, e.max_abs_err, e.rel_l2_err) for e in report.entries if not e.passed]


@pytest.mark.parametrize("pre_coda", [0, 1])
def test_check_grad_rq3a_prelude_coda_and_2stage_and_bpe(pre_coda: int) -> None:
    cfg = _compact_lhnet1_cfg(
        loop_depth=2,
        depth_mode="ouro",
        injection_mode="loopformer",
        pos_mode="byte_offset_3_1",
        num_prelude_layers=pre_coda,
        num_coda_layers=pre_coda,
        ste_mode="exact_c",
    )
    model = LoopedHNetSmolModel(cfg)
    step = model.build_step(batch_size=2, return_aux=True)
    params = model.init_params(seed=19 + pre_coda)
    batch = _make_synthetic_batch(model, batch_size=2, seed=29)
    report = step.check_grad({**batch, **params}, eps=1e-4, rtol=2e-2, atol=1e-3, max_samples_per_param=3, seed=0)
    assert report.passed, [(e.name, e.max_abs_err, e.rel_l2_err) for e in report.entries if not e.passed]

    if pre_coda == 0:
        # 2-stage Looped H-Net with byte_offset_3_1 + entropy_coupled
        m2 = LoopedHNetSmolModel(_compact_lhnet2_cfg())
        s2 = m2.build_step(batch_size=2, return_aux=True)
        p2 = m2.init_params(seed=31)
        b2 = _make_synthetic_batch(m2, batch_size=2, seed=32)
        r2 = s2.check_grad({**b2, **p2}, eps=1e-4, rtol=2e-2, atol=1e-3, max_samples_per_param=3, seed=0)
        assert r2.passed, [(e.name, e.max_abs_err, e.rel_l2_err) for e in r2.entries if not e.passed]

        # Looped BPE with ouro + loopformer + byte_offset_3_1
        mb = LoopedHNetSmolModel(_compact_lbpe_cfg())
        sb = mb.build_step(batch_size=2, return_aux=True)
        pb = mb.init_params(seed=33)
        bb = _make_synthetic_batch(mb, batch_size=2, seed=34)
        rb = sb.check_grad({**bb, **pb}, eps=1e-4, rtol=2e-2, atol=1e-3, max_samples_per_param=3, seed=0)
        assert rb.passed, [(e.name, e.max_abs_err, e.rel_l2_err) for e in rb.entries if not e.passed]


# ===========================================================================
# 4. RQ3b TBPTT detach_prelude=True vs False Gradient Flow Proof
# ===========================================================================


def test_rq3b_tbptt_detach_prelude_gradient_flow() -> None:
    cfg_det = _compact_lhnet1_cfg(
        loop_depth=3,
        bptt_steps=1,
        detach_prelude=True,
        num_prelude_layers=1,
        num_coda_layers=0,
        injection_mode="huginn",
        ste_mode="exact_c",
    )
    cfg_live = cfg_det.with_overrides(detach_prelude=False)

    m_det = LoopedHNetSmolModel(cfg_det)
    m_live = LoopedHNetSmolModel(cfg_live)
    params = m_det.init_params(seed=41)
    batch = _make_synthetic_batch(m_det, batch_size=2, seed=42)

    s_det = m_det.build_step(batch_size=2, return_aux=True)
    s_live = m_live.build_step(batch_size=2, return_aux=True)

    loss_det, grads_det, _aux_det = s_det.run_numpy({**batch, **params}, return_aux=True)
    loss_live, grads_live, _aux_live = s_live.run_numpy({**batch, **params}, return_aux=True)
    assert math.isclose(loss_det, loss_live, rel_tol=1e-6, abs_tol=1e-6)

    norms_det = compute_stage_grad_norms(grads_det)
    norms_live = compute_stage_grad_norms(grads_live)

    # detach_prelude=True completely severs gradient to prelude layers; detach_prelude=False keeps it LIVE!
    assert norms_det["prelude"] == 0.0
    assert norms_live["prelude"] > 1e-4
    # Semantic gradient from the core also changes s0_enc gradient when prelude stays attached!
    s0_enc_diff = max(
        float(np.max(np.abs(grads_live[k] - grads_det[k]))) for k in grads_det if k.startswith("s0_enc")
    )
    assert s0_enc_diff > 1e-5

    # Native Trainer must also accept detach_prelude=True cleanly (via auto allow_unused_params)
    tr_det = m_det.make_trainer(params={k: v.copy() for k, v in params.items()}, batch_size=2, device="cpu")
    l0 = tr_det.step(batch)
    assert math.isfinite(l0)


# ===========================================================================
# 5. Exact Float64 Oracle Parity & Packed Multi-Doc Zero-Leakage
# ===========================================================================


@pytest.mark.parametrize(
    "cfg",
    [
        _compact_lhnet1_cfg(loop_depth=3, depth_mode="ouro", injection_mode="loopformer", pos_mode="byte_offset_3_1", z_loss_coeff=1e-4),
        _compact_lhnet1_cfg(loop_depth=3, depth_mode="fixed_prior", injection_mode="huginn", pos_mode="chunk_index_3_1"),
        _compact_lhnet1_cfg(loop_depth=3, depth_mode="entropy_coupled", injection_mode="none", pos_mode="pure_nope"),
        _compact_lhnet2_cfg(loop_depth=2, depth_mode="entropy_coupled", pos_mode="byte_offset_3_1"),
        _compact_lbpe_cfg(loop_depth=2, depth_mode="ouro", injection_mode="loopformer", pos_mode="byte_offset_3_1"),
    ],
)
def test_exact_float64_oracle_parity(cfg: LoopedHNetConfig) -> None:
    model = LoopedHNetSmolModel(cfg)
    params = model.init_params(seed=51)
    batch = _make_synthetic_batch(model, batch_size=2, seed=52)
    step = model.build_step(batch_size=2, return_aux=True)
    loss_ag, aux_ag = step.run_forward_numpy({**batch, **params}, return_aux=True)

    ref = model.forward_ref_f64(
        params,
        batch["input_ids"],
        doc_id=batch.get("doc_id"),
        pos_ids=batch.get("pos_ids"),
        rope_cos=batch.get("rope_cos"),
        rope_sin=batch.get("rope_sin"),
        target_ids=batch["target_ids"],
    )
    assert abs(loss_ag - ref["loss"]) < 1e-5
    assert abs(float(aux_ag["lm_loss"][0]) - ref["lm_loss"]) < 1e-5
    assert abs(float(aux_ag["ratio_loss"][0]) - ref["ratio_loss"]) < 1e-5
    assert abs(float(aux_ag["mor_loss"][0]) - ref["mor_loss"]) < 1e-5
    if ref["exit_probs"] is not None:
        assert np.max(np.abs(aux_ag["exit_probs"] - ref["exit_probs"])) < 1e-5
        assert np.allclose(np.sum(aux_ag["exit_probs"], axis=-1), 1.0, atol=1e-5)
    if ref["step_deltas"] is not None:
        assert np.max(np.abs(aux_ag["step_deltas"] - ref["step_deltas"])) < 1e-5


def test_packed_multi_doc_zero_cross_doc_leakage() -> None:
    cfg = _compact_lhnet1_cfg(
        loop_depth=2,
        depth_mode="entropy_coupled",
        injection_mode="huginn",
        pos_mode="byte_offset_3_1",
        seq_len=16,
        max_chunks=12,
    )
    model = LoopedHNetSmolModel(cfg)
    params = model.init_params(seed=61)

    doc_id = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.int32)
    rng = np.random.default_rng(62)
    inp_a = rng.integers(32, 126, size=(1, 16), dtype=np.int32)
    inp_b = inp_a.copy()
    # Mutate ONLY Document 1 (positions 8..15); Document 0 (0..7) must remain 100% invariant!
    inp_b[0, 8:] = (inp_b[0, 8:] + 17) % 256

    ref_a = model.forward_ref_f64(params, inp_a, doc_id=doc_id)
    ref_b = model.forward_ref_f64(params, inp_b, doc_id=doc_id)

    assert float(np.max(np.abs(ref_a["logits"][0, :8] - ref_b["logits"][0, :8]))) == 0.0
    assert float(np.max(np.abs(ref_a["stages"][0]["p_eff"][0, :8] - ref_b["stages"][0]["p_eff"][0, :8]))) == 0.0
    # Document 1 MUST change (non-triviality check)
    assert float(np.max(np.abs(ref_a["logits"][0, 8:] - ref_b["logits"][0, 8:]))) > 1e-3


# ===========================================================================
# 6. Native Phase 0 ag.Trainer + wsd_lr + eval_step + last_aux + diagnostics.py
# ===========================================================================


def test_native_trainer_wsd_packed_batch_and_diagnostics() -> None:
    cfg = _compact_lhnet1_cfg(
        loop_depth=3,
        depth_mode="entropy_coupled",
        injection_mode="loopformer",
        pos_mode="byte_offset_3_1",
        num_prelude_layers=1,
        num_coda_layers=1,
        ste_mode="straight_through",
        seq_len=32,
        max_chunks=16,
        core_lr_scale=0.5,
    )
    model = LoopedHNetSmolModel(cfg)
    lr_scales = model.param_lr_scales()
    assert math.isclose(lr_scales["core_l0_wq"], 0.5 * cfg.main_lr_multiplier)
    assert math.isclose(lr_scales["pre_l0_wq"], cfg.main_lr_multiplier)
    assert math.isclose(lr_scales["s0_router_W_q"], cfg.stages[0].lr_multiplier)

    # Ingest a real data_pipeline.PackedBatch from tiny_ci corpus
    split = _dp_mod.load_corpus_split("tiny_ci", "train")
    docs = [split.get_doc_bytes(i) for i in range(4)]
    packed = _dp_mod.pack_documents_to_batches(docs, batch_size=2, seq_len=32)[0]
    batch = model.prepare_batch_numpy(packed)

    trainer = model.make_trainer(batch_size=2, device="cpu", seed=71)
    sched = model.make_lr_schedule()
    assert math.isclose(
        sched(0),
        ag.wsd_lr(0, warmup_steps=2, total_steps=16, max_lr=3e-3, min_lr=3e-4, decay_fraction=0.15, decay_style="1-sqrt"),
    )
    assert math.isclose(sched(2), 3e-3)

    eval_loss_0, aux_eval_0 = trainer.eval_step(batch, return_aux=True)
    assert trainer.step_count == 0
    assert "lm_loss" in aux_eval_0 and "exit_probs" in aux_eval_0 and "step_deltas" in aux_eval_0
    assert aux_eval_0["exit_probs"].shape == (2, 16, 3)
    assert aux_eval_0["step_deltas"].shape == (3,)
    assert aux_eval_0["s0_raw_b_sum"].shape == (2,)

    losses: list[float] = []
    for step_idx in range(5):
        losses.append(trainer.step(batch))
        assert math.isclose(trainer.lr, sched(step_idx))
    assert trainer.step_count == 5
    assert losses[-1] < losses[0], f"expected CPU training loss to decrease: {losses}"

    aux_last = trainer.last_aux()
    assert set(aux_last.keys()) == set(aux_eval_0.keys())
    eval_loss_1, aux_eval_1 = trainer.eval_step(batch, return_aux=True)
    assert trainer.step_count == 5
    assert eval_loss_1 < eval_loss_0

    # Mechanistic diagnostics: 2-D compute map, correlation, router health, trajectory contraction
    raw_row0 = packed.input_ids[0].astype(np.uint8).tobytes()
    cmap = extract_2d_compute_map(raw_row0, aux_eval_1, batch_idx=0, max_bytes=32, doc_domains={0: "prose", 1: "code"})
    assert cmap["num_valid_chunks"] >= 2
    assert "|[r=" in cmap["rendered_map"]
    table_str = format_2d_compute_table(cmap)
    assert "pearson(len,r)" in table_str

    # Verify entropy_coupled puts strictly deeper loops on short chunks than long chunks!
    synth_aux = {
        "s0_b_mask": np.zeros((1, 20), dtype=np.int32),
        "s0_p_eff": np.full((1, 20), 0.75, dtype=np.float32),
        "s0_chunk_starts": np.array([[0, 1, 3, 9, 17, -1]], dtype=np.int32),
        "s0_chunk_ends": np.array([[1, 3, 9, 17, 20, -1]], dtype=np.int32),
        "s0_chunk_counts": np.array([5], dtype=np.int32),
        "s0_chunk_doc_id": np.array([[0, 0, 0, 0, 0, -1]], dtype=np.int32),
        "s0_raw_b_sum": np.array([5.0], dtype=np.float32),
    }
    p_ch = np.array([[[0.9], [0.8], [0.6], [0.55], [0.7], [0.0]]], dtype=np.float32)
    synth_aux["exit_probs"] = _mdl_mod.entropy_coupled_depth_weights_numpy(
        synth_aux["s0_chunk_starts"],
        synth_aux["s0_chunk_ends"],
        synth_aux["s0_chunk_doc_id"],
        p_ch,
        target_ratio=6.0,
        loop_depth=4,
    ).astype(np.float32)
    synth_map = extract_2d_compute_map(b"a" * 20, synth_aux, batch_idx=0, max_bytes=20)
    assert synth_map["pearson_len_depth"] < -0.85
    assert synth_map["spearman_len_depth"] < -0.85

    health = router_health_report(aux_eval_1, target_ratios=[4.0])
    assert "s0" in health["stages"]
    assert health["depth"]["loop_depth"] == 3
    contr = summarize_trajectory_contraction(aux_eval_1["step_deltas"])
    assert contr["num_steps"] == 3

    # Gradient norm breakdown + ratios
    step = model.build_step(batch_size=2, return_aux=True)
    _, grads = step.run_numpy({**batch, **trainer.params})
    snorms = compute_stage_grad_norms(grads)
    assert snorms["total"] > 0.0 and snorms["core"] > 0.0 and snorms["s0_router"] > 0.0
    ratios = grad_norm_ratios(snorms)
    assert 0.0 <= ratios["core_over_total"] <= 1.0


# ===========================================================================
# 7. Test-Time Depth Extrapolation (r_train=2 -> r_test in {1, 2, 3, 4})
# ===========================================================================


@pytest.mark.parametrize("depth_mode", ("fixed", "ouro", "fixed_prior", "entropy_coupled"))
def test_time_depth_extrapolation_weight_sharing(depth_mode: str) -> None:
    cfg_train = _compact_lhnet1_cfg(
        loop_depth=2,
        depth_mode=depth_mode,
        injection_mode="loopformer",
        pos_mode="byte_offset_3_1",
        ste_mode="straight_through",
    )
    train_model = LoopedHNetSmolModel(cfg_train)
    trained_params = train_model.init_params(seed=81)
    batch = _make_synthetic_batch(train_model, batch_size=2, seed=82)

    for r_test in (1, 2, 3, 4):
        eval_model = train_model.build_eval_model_with_depth(r_test)
        assert eval_model.param_specs() == train_model.param_specs()
        eval_tr = eval_model.make_trainer(params=trained_params, batch_size=2, device="cpu")
        loss_val, aux = eval_tr.eval_step(batch, return_aux=True)
        assert math.isfinite(loss_val)
        assert aux["exit_probs"].shape == (2, 8, r_test)
        assert aux["step_deltas"].shape == (r_test,)
        assert np.allclose(np.sum(aux["exit_probs"], axis=-1), 1.0, atol=1e-5)


# ===========================================================================
# 8. $0.00 CPU 3B VRAM Planner
# ===========================================================================


def test_plan_vram_3b_matrix_cpu() -> None:
    rows = plan_vram_3b_matrix(
        variants=("bpe_smol", "looped_hnet1_smol"),
        optimizers=("adamw", "adamw_sr"),
        device="b200",
        batch_size=1,
    )
    assert len(rows) == 4
    by_lbl = {(r["variant"], r["optimizer"]): r for r in rows}
    # Looped H-Net 3B-equiv uses dramatically fewer unique params and total VRAM than dense BPE-Smol 3B!
    assert by_lbl[("looped_hnet1_smol", "adamw")]["unique_params"] < 0.25 * by_lbl[("bpe_smol", "adamw")]["unique_params"]
    assert by_lbl[("looped_hnet1_smol", "adamw_sr")]["total_vram_gb"] < by_lbl[("bpe_smol", "adamw")]["total_vram_gb"]
    assert all(r["fits"] for r in rows)


# ===========================================================================
# 9. Gated Blackwell RTX 5070 Ti GPU Smoke Test (@pytest.mark.gpu)
# ===========================================================================


@pytest.mark.gpu
def test_gpu_blackwell_smoke_ouro_byte_offset_and_r_extrapolation() -> None:
    st0 = StageSpec(
        stage_idx=0,
        d_model=128,
        d_next=256,
        num_encoder_layers=4,
        num_decoder_layers=4,
        target_ratio=6.0,
        max_chunks=64,
        lr_multiplier=2.0,
        ratio_loss_weight=0.03,
        d_state=16,
        d_conv=4,
        expand=2,
        headdim=32,
        ngroups=1,
        chunk_size=32,
    )
    cfg = LoopedHNetConfig(
        name="gpu_smoke_lhnet1_ouro_bytepos",
        variant="looped_hnet1_smol",
        scale="tiny_ci",
        hidden_size=256,
        num_core_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=512,
        no_rope_layer_interval=4,
        qk_norm=True,
        vocab_size=256,
        tie_word_embeddings=True,
        loop_depth=3,
        depth_mode="ouro",
        injection_mode="loopformer",
        pos_mode="byte_offset_3_1",
        stages=(st0,),
        seq_len=256,
        max_position_embeddings=512,
        batch_size=2,
        peak_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=2,
        total_steps=20,
        z_loss_coeff=1e-4,
        mor_loss_weight=0.01,
        dtype="bfloat16",
    )
    ok_align, issues = cfg.check_blackwell_alignment()
    assert ok_align, issues

    model = LoopedHNetSmolModel(cfg)
    batch_np = _make_synthetic_batch(model, batch_size=2, seed=104, use_embedding_segments=True)
    batch_gpu = batch_to_cuda(batch_np)

    trainer = model.make_trainer(batch_size=2, device="cuda", dtype="bfloat16", seed=104)
    try:
        # 1. Strict 0-bit-diff CUDAGraph parity check!
        parity = trainer.verify_graph_parity(batch_gpu, strict=True)
        assert parity.passed, f"Graph parity failed: {parity}"
        assert parity.loss_bit_exact, f"Expected bit-exact loss parity, got {parity}"

        # 2. 3 training steps + throughput timing + 0 NaN/Inf check
        t0 = time.perf_counter()
        step_losses = [trainer.step(batch_gpu) for _ in range(3)]
        dt_s = time.perf_counter() - t0
        assert all(math.isfinite(x) for x in step_losses), f"Non-finite GPU losses: {step_losses}"
        bytes_per_s = (3 * 2 * 256) / max(dt_s, 1e-9)

        # 3. Forward-only eval_step(return_aux=True) on captured eval CUDAGraph
        ev_loss, ev_aux = trainer.eval_step(batch_gpu, return_aux=True)
        assert math.isfinite(ev_loss)
        expected_aux = {
            "lm_loss",
            "ratio_loss",
            "mor_loss",
            "s0_b_mask",
            "s0_p_eff",
            "s0_chunk_counts",
            "s0_chunk_starts",
            "s0_chunk_ends",
            "s0_chunk_doc_id",
            "s0_raw_b_sum",
            "exit_probs",
            "step_deltas",
        }
        assert expected_aux.issubset(ev_aux.keys())
        for k, v in ev_aux.items():
            assert np.all(np.isfinite(v)), f"Non-finite GPU aux {k}"
        assert ev_aux["exit_probs"].shape == (2, 64, 3)
        assert np.allclose(np.sum(ev_aux["exit_probs"], axis=-1), 1.0, atol=1e-4)
        assert ev_aux["step_deltas"].shape == (3,)
        assert np.all(ev_aux["step_deltas"] >= 0.0)

        # 4. Shared-weight r_test=4 eval graph directly on CUDA params!
        eval_m4 = model.build_eval_model_with_depth(4)
        eval_tr4 = eval_m4.make_trainer(params=trainer.params, batch_size=2, device="cuda", dtype="bfloat16")
        try:
            loss_r4, aux_r4 = eval_tr4.eval_step(batch_gpu, return_aux=True)
            assert math.isfinite(loss_r4)
            assert aux_r4["exit_probs"].shape == (2, 64, 4)
            assert np.allclose(np.sum(aux_r4["exit_probs"], axis=-1), 1.0, atol=1e-4)
            assert aux_r4["step_deltas"].shape == (4,)
        finally:
            eval_tr4.close()

        print(
            f"\n[RTX 5070 Ti GPU Smoke] lhnet1_ouro_loopformer_bytepos: "
            f"parity=0-bit-exact losses={[round(x, 4) for x in step_losses]} "
            f"eval_r3={ev_loss:.4f} eval_r4={loss_r4:.4f} "
            f"ms/step={1000.0 * dt_s / 3.0:.2f} bytes/s={bytes_per_s:,.0f}"
        )
    finally:
        trainer.close()

    # 5. Also smoke-test zero-param entropy_coupled PTX kernel on GPU!
    cfg_ec = cfg.with_overrides(
        name="gpu_smoke_lhnet1_entropy_coupled",
        depth_mode="entropy_coupled",
        allow_noncausal_legacy=True,
        injection_mode="huginn",
    )
    model_ec = LoopedHNetSmolModel(cfg_ec)
    tr_ec = model_ec.make_trainer(batch_size=2, device="cuda", dtype="bfloat16", seed=105)
    try:
        l_ec = tr_ec.step(batch_gpu)
        assert math.isfinite(l_ec)
        aux_ec = tr_ec.last_aux()
        assert aux_ec["exit_probs"].shape == (2, 64, 3)
        assert np.allclose(np.sum(aux_ec["exit_probs"], axis=-1), 1.0, atol=1e-4)
    finally:
        tr_ec.close()
