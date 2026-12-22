# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Comprehensive ``$0.00`` CPU Preflight & Round 104 Interop Test Suite for **H-Net Smol** (Track 4).

Verifies (with ``SLEEK_DSL_BLOCK=torch``, zero GPU, zero PyTorch, zero private ``sleek._*``):
  1. All 20 controlled presets (4 variants x 5 scales), exact parameter counts, 3:1 RoPE:NoPE
     schedules, and SmolLM3-3B 262.7M BPE embedding reallocation accounting.
  2. Hermetic sibling imports with ZERO ``sys.modules["config"]`` / ``sys.modules["model"]`` shadowing.
  3. All 4 variants (``bpe_smol``, ``byte_smol``, ``hnet1_smol``, ``hnet2_smol``) build via
     ``CoreBlockProtocol``, pass ``slab_plan.verify_no_overlap()``, apply native Track 1
     ``ag.AdamW(..., param_lr_scales=..., param_wd_scales=...)``, and decrease BPB on CPU.
  4. Exact ``float64`` oracle parity & central-FD ``check_grad`` on 1-stage & 2-stage H-Net Smol
     wrapping SmolLM3's ``3:1 RoPE:NoPE`` 4:1 GQA core, plus packed multi-doc chunk isolation.
  5. **Round 104 Smoke Interop Proof**: directly plugging Track 2's ``LoopedSmolCore(loop_depth=2)``
     into ``HNetSmolModel`` via frozen ``CoreBlockProtocol`` passes ``verify_no_overlap()``,
     ``float64`` oracle parity, central-FD ``check_grad``, and multi-step BPB reduction!
  6. ``$0.00`` CPU ``plan_vram_matrix`` at ``proxy_135m``, ``proxy_360m``, and ``SmolLM3-3B``
     (``adamw`` vs ``adamw_sr`` on B200 & B300 + 16,384-byte span-matched comparison).
  7. Pure-Python ``ByteLevelBPE`` lossless roundtrip, exact Cartesia BPB normalization, 4-way
     CPU benchmark, and Cartesia Part 2 5-regime perturbation & BPE fragmentation suite.
  8. AST audit enforcing zero ``torch`` imports and zero private ``sleek._*`` imports.
"""
from __future__ import annotations

import ast
import importlib.util
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sleek.autograd as ag

ROOT = Path(__file__).resolve().parents[1]


def _load_hnet_smol_module(name: str):
    ns_key = f"hnet_smol.{name}"
    if ns_key in sys.modules:
        return sys.modules[ns_key]
    path = ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(ns_key, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[ns_key] = mod
    spec.loader.exec_module(mod)
    return mod


_cfg_mod = _load_hnet_smol_module("config")
_mdl_mod = _load_hnet_smol_module("model")
_bench_mod = _load_hnet_smol_module("benchmark_suite")
_pert_mod = _load_hnet_smol_module("eval_perturbations")

PRESETS = _cfg_mod.PRESETS
SCALES = _cfg_mod.SCALES
VARIANTS = _cfg_mod.VARIANTS
HNetSmolConfig = _cfg_mod.HNetSmolConfig
Mamba2StageSpec = _cfg_mod.Mamba2StageSpec
get_preset = _cfg_mod.get_preset
get_scale_presets = _cfg_mod.get_scale_presets

CoreBlockProtocol = _mdl_mod.CoreBlockProtocol
DenseSmolCore = _mdl_mod.DenseSmolCore
HNetSmolModel = _mdl_mod.HNetSmolModel
LoopedSmolCore = _mdl_mod.LoopedSmolCore
SmolCoreHNetAdapter = _mdl_mod.SmolCoreHNetAdapter
SmolDynamicDocCore = _mdl_mod.SmolDynamicDocCore
build_looped_smol_core = _mdl_mod.build_looped_smol_core
plan_vram_matrix = _mdl_mod.plan_vram_matrix
to_looped_smol_config = _mdl_mod.to_looped_smol_config

ByteLevelBPE = _bench_mod.ByteLevelBPE
MULTI_DOMAIN_CORPUS = _bench_mod.MULTI_DOMAIN_CORPUS
compute_bpb = _bench_mod.compute_bpb
evaluate_model_bpb_f64 = _bench_mod.evaluate_model_bpb_f64
run_4way_benchmark = _bench_mod.run_4way_benchmark

PERTURBATION_REGIMES = _pert_mod.PERTURBATION_REGIMES
build_perturbation_suite = _pert_mod.build_perturbation_suite
measure_bpe_fragmentation = _pert_mod.measure_bpe_fragmentation
run_perturbation_eval = _pert_mod.run_perturbation_eval


# ---------------------------------------------------------------------------
# Helpers for Compact Exact-FD Check-Grad Configs
# ---------------------------------------------------------------------------


def _compact_hnet1_smol_gradcheck_cfg(
    *,
    seq_len: int = 16,
    max_chunks: int = 8,
    ste_mode: str = "exact_c",
) -> HNetSmolConfig:
    """Compact 1-stage H-Net Smol preserving exact 4-layer ``[R,R,R,N]`` 4:1 GQA Smol core."""
    st0 = Mamba2StageSpec(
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
    return HNetSmolConfig(
        name="hnet1_smol_gradcheck",
        variant="hnet1_smol",
        scale="tiny_ci",
        hidden_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=24,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=32,
        no_rope_layer_interval=4,
        tie_word_embeddings=False,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        init_std=0.05,
        stages=(st0,),
        main_lr_multiplier=1.0,
        ste_mode=ste_mode,
        dtype="float32",
    )


def _compact_hnet2_smol_gradcheck_cfg(
    *,
    seq_len: int = 16,
    max_chunks_0: int = 8,
    max_chunks_1: int = 4,
    ste_mode: str = "exact_c",
) -> HNetSmolConfig:
    """Compact 2-stage H-Net Smol preserving exact 4-layer ``[R,R,R,N]`` 4:1 GQA Smol core."""
    st0 = Mamba2StageSpec(
        stage_idx=0,
        d_model=8,
        d_next=8,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=3.0,
        max_chunks=max_chunks_0,
        lr_multiplier=3.0,
        ratio_loss_weight=0.05,
        d_state=4,
        d_conv=4,
        expand=2,
        headdim=8,
        ngroups=1,
        chunk_size=8,
        init_std=0.05,
    )
    st1 = Mamba2StageSpec(
        stage_idx=1,
        d_model=8,
        d_next=16,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_ratio=3.0,
        max_chunks=max_chunks_1,
        lr_multiplier=1.7,
        ratio_loss_weight=0.05,
        d_state=4,
        d_conv=4,
        expand=2,
        headdim=8,
        ngroups=1,
        chunk_size=8,
        init_std=0.05,
    )
    return HNetSmolConfig(
        name="hnet2_smol_gradcheck",
        variant="hnet2_smol",
        scale="tiny_ci",
        hidden_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=24,
        vocab_size=256,
        seq_len=seq_len,
        max_position_embeddings=32,
        no_rope_layer_interval=4,
        tie_word_embeddings=False,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        init_std=0.05,
        stages=(st0, st1),
        main_lr_multiplier=0.9,
        ste_mode=ste_mode,
        dtype="float32",
    )


def _check_all_params_grad(
    model: HNetSmolModel,
    params: dict[str, np.ndarray],
    batch: dict[str, np.ndarray],
    *,
    eps: float = 1e-5,
    rtol: float = 1e-3,
    atol: float = 1e-5,
    max_samples_per_param: int = 4,
) -> Any:
    """Run ``AutogradStep.check_grad`` in ``float64`` across every parameter tensor of ``model``."""
    step = model.build_step(batch_size=1, dtype="float32")
    step.slab_plan.verify_no_overlap()
    rep = step.check_grad(
        {**batch, **params},
        eps=eps,
        rtol=rtol,
        atol=atol,
        max_samples_per_param=max_samples_per_param,
        seed=0,
    )
    assert rep.passed, rep.explain()
    assert len(rep.entries) == len(model.param_specs())
    assert max(e.max_abs_err for e in rep.entries) < 1e-6
    return rep


# ---------------------------------------------------------------------------
# 1. Presets, Exact Parameter Accounting & 3B Embedding Reallocation
# ---------------------------------------------------------------------------


def test_presets_exact_param_counts_and_rope_schedule() -> None:
    """All 20 presets match exact ``param_specs()`` counts and SmolLM3's ``3:1 RoPE:NoPE`` rhythm."""
    assert len(PRESETS) == len(VARIANTS) * len(SCALES) == 20
    for scale in SCALES:
        group = get_scale_presets(scale)
        assert tuple(group.keys()) == VARIANTS
        for variant, cfg in group.items():
            model = HNetSmolModel(cfg)
            assert isinstance(model.core, CoreBlockProtocol)
            actual = sum(math.prod(sh) for sh, _dt in model.param_specs().values())
            assert actual == cfg.parameter_count(), (
                f"{cfg.name}: param_specs sum {actual} != cfg.parameter_count() {cfg.parameter_count()}"
            )
            sched = cfg.rope_schedule()
            assert len(sched) == cfg.num_hidden_layers
            assert (len(sched) % 4) == 0
            assert sched == (True, True, True, False) * (len(sched) // 4)
            assert model.core.spec.rope_schedule() == sched
            if variant == "bpe_smol":
                assert cfg.num_stages == 0 and not cfg.is_byte_level
            elif variant == "byte_smol":
                assert cfg.num_stages == 0 and cfg.is_byte_level and cfg.vocab_size == 256
            elif variant == "hnet1_smol":
                assert cfg.num_stages == 1 and cfg.target_ratios == (6.0,)
                assert cfg.lr_multipliers == (2.0, 1.0)
            else:
                assert cfg.num_stages == 2 and cfg.target_ratios == (3.0, 3.0)
                assert math.isclose(cfg.total_target_compression, 9.0)
                assert cfg.lr_multipliers == (3.0, 1.7, 0.9)

    # Parameter-budget matching at benchmark scales (tiny_ci & gpu_smoke)
    for scale, max_spread in (("tiny_ci", 0.03), ("gpu_smoke", 0.03)):
        counts = [cfg.parameter_count() for cfg in get_scale_presets(scale).values()]
        spread = (max(counts) - min(counts)) / float(min(counts))
        assert spread <= max_spread, f"{scale} param spread {spread:.3f} > {max_spread}"

    # SmolLM3-3B exact 262.7M BPE embedding reallocation accounting
    bpe_3b = get_preset("bpe_smol", "smollm3_3b")
    h1_3b = get_preset("hnet1_smol", "smollm3_3b")
    h2_3b = get_preset("hnet2_smol", "smollm3_3b")
    assert bpe_3b.embedding_parameter_count() == 128256 * 2048 == 262_668_288
    rep1 = h1_3b.embedding_reallocation_report(bpe_3b)
    rep2 = h2_3b.embedding_reallocation_report(bpe_3b)
    assert rep1["freed_embedding_params"] == 262_668_288 - 2 * 256 * 1024
    assert rep1["hnet_stage_params"] < 60_000_000
    assert rep1["remaining_freed_budget_after_stages"] > 200_000_000
    assert rep2["hnet_stage_params"] < 95_000_000
    assert rep2["remaining_freed_budget_after_stages"] > 170_000_000


# ---------------------------------------------------------------------------
# 2. Hermetic Sibling Imports (ZERO sys.modules["config"] / ["model"] Shadowing)
# ---------------------------------------------------------------------------


def test_hermetic_imports_zero_sys_modules_shadowing() -> None:
    """Loading ``hnet-smol`` and sibling bridges never clobbers ``sys.modules['config']`` or ``['model']``."""
    sentinel_cfg = types.ModuleType("config")
    sentinel_mdl = types.ModuleType("model")
    prev_cfg = sys.modules.get("config")
    prev_mdl = sys.modules.get("model")
    try:
        sys.modules["config"] = sentinel_cfg
        sys.modules["model"] = sentinel_mdl
        # Re-invoke sibling loaders explicitly
        ls = _mdl_mod.load_looped_smol_modules()
        hr = _mdl_mod.load_hnet_repro_modules()
        assert ls["config"] is not sentinel_cfg
        assert hr["config"] is not sentinel_cfg
        assert ls["config"] is not hr["config"]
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


# ---------------------------------------------------------------------------
# 3. All 4 Variants: Static-Slab Packing, Native LR/WD Scales & BPB Drop
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_all_four_variants_pack_and_decrease_bpb(variant: str) -> None:
    """All 4 variants pass ``verify_no_overlap()``, native LR/WD scales, and decrease BPB on CPU."""
    corpus_bytes = "".join(MULTI_DOMAIN_CORPUS.values()).encode("utf-8")
    bpe = ByteLevelBPE.train(list(MULTI_DOMAIN_CORPUS.values()), vocab_size=384, min_freq=2)

    cfg = (
        _cfg_mod.bpe_smol_tiny_ci(vocab_size=bpe.vocab_size)
        if variant == "bpe_smol"
        else get_preset(variant, "tiny_ci")
    )
    model = HNetSmolModel(cfg)
    assert isinstance(model.core, CoreBlockProtocol)
    if variant in ("bpe_smol", "byte_smol", "hnet1_smol", "hnet2_smol"):
        assert isinstance(model.core, DenseSmolCore)

    params = model.init_params(seed=0)
    step = model.build_step(batch_size=1, dtype="float32")
    step.slab_plan.verify_no_overlap()

    # Check native Track 1 ag.AdamW LR and WD scales
    lr_scales = model.param_lr_scales()
    wd_scales = model.param_wd_scales()
    assert set(lr_scales.keys()) == set(params.keys())
    assert set(wd_scales.keys()) == set(params.keys())
    for k, wds in wd_scales.items():
        if (
            "norm" in k
            or k in ("embed_weight", "byte_embed", "lm_head", "lm_head_weight")
            or k.endswith(("_A_log", "_D", "_dt_bias", "_conv_b"))
        ):
            assert wds == 0.0, f"expected 0 WD on {k}, got {wds}"
    if variant == "hnet1_smol":
        assert lr_scales["s0_router_W_q"] == 2.0
        assert lr_scales["core_l0_wq"] == 1.0
    elif variant == "hnet2_smol":
        assert lr_scales["s0_router_W_q"] == 3.0
        assert lr_scales["s1_router_W_q"] == 1.7
        assert lr_scales["core_l0_wq"] == 0.9

    opt = model.make_optimizer(params, lr=5e-3, weight_decay=0.01, seed=0)

    if variant == "bpe_smol":
        seq = np.asarray(bpe.encode(corpus_bytes)[: cfg.seq_len + 1], dtype=np.int32)
    else:
        seq = np.frombuffer(corpus_bytes[: cfg.seq_len + 1], dtype=np.uint8).astype(np.int32)
    batch = model.prepare_batch_numpy(seq)

    init_eval = evaluate_model_bpb_f64(model, params, corpus_bytes[:128], bpe=bpe, max_windows=2)
    losses: list[float] = []
    for _ in range(10):
        loss_val, grads = step.run_numpy({**batch, **params})
        assert np.isfinite(float(loss_val))
        for g_name, g_arr in grads.items():
            assert np.all(np.isfinite(g_arr)), f"{variant}: non-finite grad in {g_name}"
        opt.step(grads)
        losses.append(float(loss_val))

    final_eval = evaluate_model_bpb_f64(model, params, corpus_bytes[:128], bpe=bpe, max_windows=2)
    assert losses[-1] < losses[0], f"{variant}: loss did not decrease ({losses[0]:.4f} -> {losses[-1]:.4f})"
    assert final_eval["bpb"] < init_eval["bpb"], (
        f"{variant}: BPB did not decrease ({init_eval['bpb']:.4f} -> {final_eval['bpb']:.4f})"
    )


# ---------------------------------------------------------------------------
# 4. Exact Float64 Oracle Parity, Central-FD Check-Grad & Multi-Doc Isolation
# ---------------------------------------------------------------------------


def test_hnet1_smol_f64_oracle_and_check_grad() -> None:
    """1-Stage H-Net Smol wrapping 4-layer ``[R,R,R,N]`` 4:1 GQA Smol core passes central-FD ``check_grad``."""
    cfg = _compact_hnet1_smol_gradcheck_cfg(seq_len=16, max_chunks=8, ste_mode="exact_c")
    model = HNetSmolModel(cfg)
    params = model.init_params(seed=7)
    raw = np.frombuffer(b"def smol_hnet(x): return x", dtype=np.uint8)[:17].astype(np.int32)
    batch = model.prepare_batch_numpy(raw)

    # Verify float64 oracle parity
    step_f64 = model.build_step(batch_size=1, dtype="float64")
    p64 = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
    loss_ag, _ = step_f64.run_numpy({**batch, **p64})
    ref = model.forward_ref_f64(
        params,
        batch["input_ids"],
        doc_id=batch["doc_id"],
        rope_cos=batch["rope_cos"],
        rope_sin=batch["rope_sin"],
        target_ids=batch["target_ids"],
    )
    assert abs(float(loss_ag) - float(ref["loss"])) < 1e-6

    # Full central-FD check_grad across all parameters (Mamba-2, DC router/dechunk, 4L [R,R,R,N] Smol core)
    _check_all_params_grad(model, params, batch)


def test_hnet2_smol_f64_oracle_and_check_grad() -> None:
    """2-Stage H-Net Smol wrapping 4-layer ``[R,R,R,N]`` 4:1 GQA Smol core passes central-FD ``check_grad``."""
    cfg = _compact_hnet2_smol_gradcheck_cfg(seq_len=16, max_chunks_0=8, max_chunks_1=4, ste_mode="exact_c")
    model = HNetSmolModel(cfg)
    params = model.init_params(seed=11)
    raw = np.frombuffer(b"Hierarchical byte chunking!", dtype=np.uint8)[:17].astype(np.int32)
    batch = model.prepare_batch_numpy(raw)

    step_f64 = model.build_step(batch_size=1, dtype="float64")
    p64 = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
    loss_ag, _ = step_f64.run_numpy({**batch, **p64})
    ref = model.forward_ref_f64(
        params,
        batch["input_ids"],
        doc_id=batch["doc_id"],
        rope_cos=batch["rope_cos"],
        rope_sin=batch["rope_sin"],
        target_ids=batch["target_ids"],
    )
    assert abs(float(loss_ag) - float(ref["loss"])) < 1e-6

    _check_all_params_grad(model, params, batch)


def test_smol_dynamic_doc_core_multi_document_isolation() -> None:
    """Packed multi-document chunks & ``-1`` padded tails have ZERO cross-doc leakage in ``SmolDynamicDocCore``."""
    cfg = _compact_hnet1_smol_gradcheck_cfg(seq_len=16, max_chunks=10, ste_mode="straight_through")
    model = HNetSmolModel(cfg, use_dynamic_doc_mask=True)
    assert isinstance(model.core, SmolDynamicDocCore)
    assert isinstance(model.core, CoreBlockProtocol)
    assert model.adapter is not None
    params = model.adapter.init_params(seed=19)

    # Chunk layout: [doc0 x 4, doc1 x 4, padded_tail(-1) x 2]
    chunk_doc_id = np.array([[0, 0, 0, 0, 1, 1, 1, 1, -1, -1]], dtype=np.int32)
    rng = np.random.default_rng(19)
    x_a = rng.normal(0.0, 0.5, size=(1, 10, cfg.hidden_size)).astype(np.float64)
    x_b = x_a.copy()
    # Perturb BOTH doc 0 (slots 0..3) AND inactive tail (slots 8..9) heavily
    x_b[:, :4, :] = rng.normal(5.0, 2.0, size=(1, 4, cfg.hidden_size))
    x_b[:, 8:, :] = rng.normal(-7.0, 3.0, size=(1, 2, cfg.hidden_size))

    cos, sin = ag.rope_cos_sin(10, cfg.head_dim, theta=cfg.rope_theta)
    out_a = model.adapter.forward_numpy(x_a, doc_id=chunk_doc_id, params=params, rope_cos=cos, rope_sin=sin)
    out_b = model.adapter.forward_numpy(x_b, doc_id=chunk_doc_id, params=params, rope_cos=cos, rope_sin=sin)

    doc0_diff = float(np.max(np.abs(out_a[0, :4] - out_b[0, :4])))
    doc1_diff = float(np.max(np.abs(out_a[0, 4:8] - out_b[0, 4:8])))
    assert doc0_diff > 1e-2
    assert doc1_diff < 1e-14, f"Cross-document chunk leakage detected: max_abs_diff={doc1_diff}"

    # Also verify zero gradient leakage into doc 0 and -1 tail slots in traced AutogradStep
    p_specs = model.adapter.param_specs(dtype="float32")
    all_specs = {
        "x": ((1, 10, cfg.hidden_size), "float32"),
        "doc_id": ((1, 10), "int32"),
        "rope_cos": ((10, cfg.head_dim // 2), "float32"),
        "rope_sin": ((10, cfg.head_dim // 2), "float32"),
        "mask": ((1, 10, cfg.hidden_size), "float32"),
        "tgt": ((1, 10, cfg.hidden_size), "float32"),
        **p_specs,
    }
    arg_names = list(all_specs.keys())

    def _doc1_loss(*args: ag.Var) -> ag.Var:
        kw = dict(zip(arg_names, args, strict=True))
        p_vars = {k: kw[k] for k in p_specs}
        y = model.adapter(kw["x"], doc_id=kw["doc_id"], params=p_vars, rope_cos=kw["rope_cos"], rope_sin=kw["rope_sin"])
        return ag.mse_loss(ag.mul(y, kw["mask"]), kw["tgt"])

    step = ag.value_and_grad(_doc1_loss, specs=all_specs, argnums=(0,), name="test_doc_iso")
    step.slab_plan.verify_no_overlap()
    doc1_mask = np.zeros((1, 10, cfg.hidden_size), dtype=np.float32)
    doc1_mask[:, 4:8, :] = 1.0
    doc1_tgt = rng.normal(0.0, 1.0, size=(1, 10, cfg.hidden_size)).astype(np.float32) * doc1_mask
    _, grads = step.run_numpy(
        {
            "x": x_a.astype(np.float32),
            "doc_id": chunk_doc_id,
            "rope_cos": cos,
            "rope_sin": sin,
            "mask": doc1_mask,
            "tgt": doc1_tgt,
            **params,
        }
    )
    dx = grads["x"]
    assert float(np.max(np.abs(dx[:, :4, :]))) == 0.0
    assert float(np.max(np.abs(dx[:, 8:, :]))) == 0.0
    assert float(np.max(np.abs(dx[:, 4:8, :]))) > 1e-3


# ---------------------------------------------------------------------------
# 5. ROUND 104 SMOKE INTEROP PROOF: HNetSmol + LoopedSmolCore(loop_depth=2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_ouro", [False, True])
def test_round104_looped_hnet_smol_interop_1stage_and_gradcheck(use_ouro: bool) -> None:
    """Round 104 Proof: plugging ``looped-smol.LoopedSmolCore(loop_depth=2)`` directly into ``HNetSmol``
    via frozen ``CoreBlockProtocol`` traces, packs cleanly, matches ``float64`` oracle, passes
    central-FD ``check_grad``, and optimizes out of the box!
    """
    cfg = _compact_hnet1_smol_gradcheck_cfg(seq_len=16, max_chunks=8, ste_mode="exact_c")
    looped_core = build_looped_smol_core(
        cfg,
        loop_depth=2,
        use_input_injection=True,
        use_ouro_exit_gate=use_ouro,
    )
    assert isinstance(looped_core, LoopedSmolCore)
    assert isinstance(looped_core, CoreBlockProtocol)
    assert looped_core.spec.loop_depth == 2
    assert looped_core.spec.effective_depth == 8  # 4 unique [R,R,R,N] layers x r=2
    assert looped_core.spec.rope_schedule() == (True, True, True, False)

    model = HNetSmolModel(cfg, core=looped_core)
    params = model.init_params(seed=23)
    assert "core_adapt_norm" in params
    if use_ouro:
        assert "core_exit_gate_w" in params and "core_exit_gate_b" in params

    step = model.build_step(batch_size=1, dtype="float32")
    step.slab_plan.verify_no_overlap()

    raw = np.frombuffer(b"Looped H-Net Smol R104!", dtype=np.uint8)[:17].astype(np.int32)
    batch = model.prepare_batch_numpy(raw)

    # 1. Exact float64 oracle parity
    loss_f32, grads_f32 = step.run_numpy({**batch, **params})
    ref = model.forward_ref_f64(
        params,
        batch["input_ids"],
        doc_id=batch["doc_id"],
        rope_cos=batch["rope_cos"],
        rope_sin=batch["rope_sin"],
        target_ids=batch["target_ids"],
    )
    assert abs(float(loss_f32) - float(ref["loss"])) < 5e-5
    assert np.isfinite(float(loss_f32))
    assert float(np.linalg.norm(grads_f32["core_adapt_norm"])) > 0.0
    assert float(np.linalg.norm(grads_f32["s0_router_W_q"])) > 0.0
    if use_ouro:
        assert float(np.linalg.norm(grads_f32["core_exit_gate_w"])) > 0.0

    # 2. Central-FD check_grad across ALL byte-stage + looped-core parameters!
    _check_all_params_grad(model, params, batch)

    # 3. Verify multi-step AdamW training decreases loss cleanly
    opt = model.make_optimizer(params, lr=4e-3, weight_decay=0.01, seed=0)
    l0 = float(loss_f32)
    opt.step(grads_f32)
    for _ in range(5):
        l_cur, g_cur = step.run_numpy({**batch, **params})
        opt.step(g_cur)
    assert float(l_cur) < l0, f"Round 104 LoopedHNetSmol loss did not decrease: {l0:.4f} -> {float(l_cur):.4f}"


def test_round104_looped_hnet2_smol_interop() -> None:
    """Round 104 Proof (2-Stage): ``m2 - [m1 - LoopedSmolCore(r=2) - m1] - m2`` runs end-to-end cleanly."""
    cfg = _compact_hnet2_smol_gradcheck_cfg(seq_len=16, max_chunks_0=8, max_chunks_1=4, ste_mode="straight_through")
    looped_core = build_looped_smol_core(cfg, loop_depth=2, use_input_injection=True, use_ouro_exit_gate=False)
    model = HNetSmolModel(cfg, core=looped_core)

    step = model.build_step(batch_size=1, dtype="float32")
    step.slab_plan.verify_no_overlap()
    params = model.init_params(seed=29)
    raw = np.frombuffer(b"Two-stage Looped H-Net!", dtype=np.uint8)[:17].astype(np.int32)
    batch = model.prepare_batch_numpy(raw)

    loss_val, grads = step.run_numpy({**batch, **params})
    ref = model.forward_ref_f64(
        params,
        batch["input_ids"],
        doc_id=batch["doc_id"],
        rope_cos=batch["rope_cos"],
        rope_sin=batch["rope_sin"],
        target_ids=batch["target_ids"],
    )
    assert abs(float(loss_val) - float(ref["loss"])) < 5e-5
    assert all(np.all(np.isfinite(g)) for g in grads.values())
    assert float(np.linalg.norm(grads["s0_router_W_q"])) > 0.0
    assert float(np.linalg.norm(grads["s1_router_W_q"])) > 0.0
    assert float(np.linalg.norm(grads["core_adapt_norm"])) > 0.0


@pytest.mark.parametrize("use_ouro", [False, True])
def test_round104_looped_hnet_smol_dynamic_doc_mask_isolation(use_ouro: bool) -> None:
    """``HNetSmolModel(..., core=looped_core, use_dynamic_doc_mask=True)`` matches the ``float64``
    oracle (``< 1e-6``), passes central-FD ``check_grad``, and strictly isolates packed multi-doc
    coarse chunks & ``-1`` padded tails across all loop iterations.
    """
    cfg = _compact_hnet1_smol_gradcheck_cfg(seq_len=16, max_chunks=10, ste_mode="exact_c")
    looped_core = build_looped_smol_core(
        cfg,
        loop_depth=2,
        use_input_injection=True,
        use_ouro_exit_gate=use_ouro,
    )
    assert isinstance(looped_core, LoopedSmolCore)
    assert isinstance(looped_core, CoreBlockProtocol)
    assert SmolCoreHNetAdapter(looped_core)._use_dynamic_doc_mask is False

    model = HNetSmolModel(cfg, core=looped_core, use_dynamic_doc_mask=True)
    assert model.adapter is not None
    assert model.adapter._use_dynamic_doc_mask is True
    params = model.init_params(seed=31)

    # 1. Packed 2-document byte sequence (doc 0 = bytes 0..7, doc 1 = bytes 8..15)
    doc_id = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.int32)
    raw_a = np.frombuffer(b"aaabbbccdddeeeffg", dtype=np.uint8)[:17].astype(np.int32)
    batch_a = model.prepare_batch_numpy(raw_a, doc_id=doc_id)

    # Exact float64 oracle parity (< 1e-6)
    step_f64 = model.build_step(batch_size=1, dtype="float64")
    step_f64.slab_plan.verify_no_overlap()
    p64 = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
    loss_ag, _ = step_f64.run_numpy({**batch_a, **p64})
    ref_a = model.forward_ref_f64(
        params,
        batch_a["input_ids"],
        doc_id=batch_a["doc_id"],
        rope_cos=batch_a["rope_cos"],
        rope_sin=batch_a["rope_sin"],
        target_ids=batch_a["target_ids"],
    )
    chunk_docs = ref_a["stages"][0]["chunk_doc_id"][0]
    assert np.any(chunk_docs == 0) and np.any(chunk_docs == 1) and np.any(chunk_docs == -1)
    assert abs(float(loss_ag) - float(ref_a["loss"])) < 1e-6

    # Central-FD check_grad across all parameters with dynamic doc mask active
    _check_all_params_grad(model, params, batch_a)

    # 2. End-to-end packed 2-doc byte isolation: changing doc 1 bytes causes ZERO change in doc 0 output
    raw_b = np.frombuffer(b"aaabbbccZZZZZZZZ!", dtype=np.uint8)[:17].astype(np.int32)
    batch_b = model.prepare_batch_numpy(raw_b, doc_id=doc_id)
    ref_b = model.forward_ref_f64(
        params,
        batch_b["input_ids"],
        doc_id=batch_b["doc_id"],
        rope_cos=batch_b["rope_cos"],
        rope_sin=batch_b["rope_sin"],
        target_ids=batch_b["target_ids"],
    )
    assert float(np.max(np.abs(ref_a["logits"][0, :8] - ref_b["logits"][0, :8]))) == 0.0
    assert float(np.max(np.abs(ref_a["logits"][0, 8:] - ref_b["logits"][0, 8:]))) > 1e-3

    # Confirm dynamic doc mask actively blocks doc 0 -> doc 1 coarse attention vs unmasked adapter
    model_unmasked = HNetSmolModel(cfg, core=looped_core, use_dynamic_doc_mask=False)
    ref_unmasked = model_unmasked.forward_ref_f64(
        params,
        batch_a["input_ids"],
        doc_id=batch_a["doc_id"],
        rope_cos=batch_a["rope_cos"],
        rope_sin=batch_a["rope_sin"],
        target_ids=batch_a["target_ids"],
    )
    assert float(np.max(np.abs(ref_a["logits"][0, :8] - ref_unmasked["logits"][0, :8]))) == 0.0
    assert float(np.max(np.abs(ref_a["logits"][0, 8:] - ref_unmasked["logits"][0, 8:]))) > 1e-4

    # 3. Direct coarse-slot forward & backward isolation in LoopedSmolCore (doc 0 + -1 tail -> doc 1)
    adapter_params = model.adapter.init_params(seed=37)
    chunk_doc_id = np.array([[0, 0, 0, 0, 1, 1, 1, 1, -1, -1]], dtype=np.int32)
    rng = np.random.default_rng(37)
    x_a = rng.normal(0.0, 0.5, size=(1, 10, cfg.hidden_size)).astype(np.float64)
    x_b = x_a.copy()
    x_b[:, :4, :] = rng.normal(5.0, 2.0, size=(1, 4, cfg.hidden_size))
    x_b[:, 8:, :] = rng.normal(-7.0, 3.0, size=(1, 2, cfg.hidden_size))

    cos, sin = ag.rope_cos_sin(10, cfg.head_dim, theta=cfg.rope_theta)
    out_a = model.adapter.forward_numpy(x_a, doc_id=chunk_doc_id, params=adapter_params, rope_cos=cos, rope_sin=sin)
    out_b = model.adapter.forward_numpy(x_b, doc_id=chunk_doc_id, params=adapter_params, rope_cos=cos, rope_sin=sin)
    assert float(np.max(np.abs(out_a[0, :4] - out_b[0, :4]))) > 1e-2
    assert float(np.max(np.abs(out_a[0, 4:8] - out_b[0, 4:8]))) < 1e-14

    # Traced AutogradStep forward & backward zero leakage into doc 0 and -1 padded tail
    p_specs = model.adapter.param_specs(dtype="float32")
    all_specs = {
        "x": ((1, 10, cfg.hidden_size), "float32"),
        "doc_id": ((1, 10), "int32"),
        "rope_cos": ((10, cfg.head_dim // 2), "float32"),
        "rope_sin": ((10, cfg.head_dim // 2), "float32"),
        "mask": ((1, 10, cfg.hidden_size), "float32"),
        "tgt": ((1, 10, cfg.hidden_size), "float32"),
        **p_specs,
    }
    arg_names = list(all_specs.keys())

    def _doc1_loss(*args: ag.Var) -> ag.Var:
        kw = dict(zip(arg_names, args, strict=True))
        p_vars = {k: kw[k] for k in p_specs}
        y = model.adapter(
            kw["x"],
            doc_id=kw["doc_id"],
            params=p_vars,
            rope_cos=kw["rope_cos"],
            rope_sin=kw["rope_sin"],
        )
        return ag.mse_loss(ag.mul(y, kw["mask"]), kw["tgt"])

    step_iso = ag.value_and_grad(_doc1_loss, specs=all_specs, argnums=(0,), name=f"test_looped_doc_iso_{int(use_ouro)}")
    step_iso.slab_plan.verify_no_overlap()
    doc1_mask = np.zeros((1, 10, cfg.hidden_size), dtype=np.float32)
    doc1_mask[:, 4:8, :] = 1.0
    doc1_tgt = rng.normal(0.0, 1.0, size=(1, 10, cfg.hidden_size)).astype(np.float32) * doc1_mask
    _, grads_iso = step_iso.run_numpy(
        {
            "x": x_a.astype(np.float32),
            "doc_id": chunk_doc_id,
            "rope_cos": cos,
            "rope_sin": sin,
            "mask": doc1_mask,
            "tgt": doc1_tgt,
            **adapter_params,
        }
    )
    dx = grads_iso["x"]
    assert float(np.max(np.abs(dx[:, :4, :]))) == 0.0
    assert float(np.max(np.abs(dx[:, 8:, :]))) == 0.0
    assert float(np.max(np.abs(dx[:, 4:8, :]))) > 1e-3


# ---------------------------------------------------------------------------
# 6. $0.00 CPU Trainer.plan_memory Matrix at SmolLM3-3B & Proxies (B200 & B300)
# ---------------------------------------------------------------------------


def test_plan_vram_matrix_smollm3_3b_and_proxies() -> None:
    """Exact ``$0.00`` CPU ``Trainer.plan_memory`` at ``SmolLM3-3B`` & proxies (``adamw`` vs ``adamw_sr``)."""
    rows_b200 = plan_vram_matrix(
        scales=("proxy_135m", "proxy_360m", "smollm3_3b"),
        optimizers=("adamw", "adamw_sr"),
        device="b200",
        include_span_matched_3b=True,
    )
    by_label = {r["label"]: r for r in rows_b200}

    # Verify BPE vs H-Net1 vs H-Net2 at SmolLM3-3B scale
    bpe_aw = by_label["bpe_smol_3b_adamw"]
    bpe_sr = by_label["bpe_smol_3b_adamw_sr"]
    h1_aw = by_label["hnet1_smol_3b_adamw"]
    h1_sr = by_label["hnet1_smol_3b_adamw_sr"]
    h2_aw = by_label["hnet2_smol_3b_adamw"]
    h2_sr = by_label["hnet2_smol_3b_adamw_sr"]

    assert all(r["fits"] for r in rows_b200)
    # Exact 4 B/param FP32 master-weight savings for adamw_sr vs adamw
    for aw, sr in ((bpe_aw, bpe_sr), (h1_aw, h1_sr), (h2_aw, h2_sr)):
        expected_saved_gb = (4.0 * aw["total_params"]) / 1e9
        actual_saved_gb = aw["optimizer_gb"] - sr["optimizer_gb"]
        assert abs(actual_saved_gb - expected_saved_gb) < 0.02

    # H-Net 1-stage and 2-stage save > 3 GB total VRAM vs BPE SmolLM3-3B due to 262.7M embed reallocation!
    assert h1_aw["total_vram_gb"] < bpe_aw["total_vram_gb"] - 3.0
    assert h2_aw["total_vram_gb"] < bpe_aw["total_vram_gb"] - 3.0
    assert h1_sr["total_vram_gb"] < bpe_sr["total_vram_gb"] - 2.5

    # Span-matched 16,384-byte comparison: H-Net compresses 16kB -> 3072 / 2048 chunks with lower slab VRAM!
    byte_16k = by_label["byte_smol_3b_16kB_adamw"]
    h1_16k = by_label["hnet1_smol_3b_16kB_adamw"]
    h2_16k = by_label["hnet2_smol_3b_16kB_adamw"]
    assert byte_16k["main_seq_len"] == 16384
    assert h1_16k["main_seq_len"] == 3072
    assert h2_16k["main_seq_len"] == 2048
    assert h1_16k["slab_peak_gb"] < byte_16k["slab_peak_gb"]
    assert h2_16k["slab_peak_gb"] < byte_16k["slab_peak_gb"]
    assert h1_16k["total_vram_gb"] < bpe_aw["total_vram_gb"]

    # Also verify B300 (288 GB) target fits cleanly
    rows_b300 = plan_vram_matrix(
        scales=("smollm3_3b",),
        variants=("bpe_smol", "hnet1_smol", "hnet2_smol"),
        optimizers=("adamw",),
        device="b300",
        include_span_matched_3b=False,
    )
    assert len(rows_b300) == 3
    assert all(r["fits"] for r in rows_b300)


# ---------------------------------------------------------------------------
# 7. BPE Lossless Roundtrip, Exact BPB Normalization & 4-Way Benchmark
# ---------------------------------------------------------------------------


def test_bpe_roundtrip_and_exact_bpb_normalization() -> None:
    """``ByteLevelBPE`` is 100% lossless across all UTF-8 domains and ``compute_bpb`` matches exact math."""
    bpe = ByteLevelBPE.train(list(MULTI_DOMAIN_CORPUS.values()), vocab_size=384, min_freq=2)
    assert 256 < bpe.vocab_size <= 384
    for name, text in MULTI_DOMAIN_CORPUS.items():
        ids = bpe.encode(text)
        assert bpe.decode(ids).decode("utf-8") == text, f"BPE roundtrip failed on {name}"
        assert bpe.bytes_per_token(text) > 1.2
    # Also lossless on unseen arbitrary bytes & emoji
    unseen = "Unseen 🚀 UTF-8: café naïve résumé 漢字 Ω≈π".encode()
    assert bpe.decode(bpe.encode(unseen)) == unseen

    # Exact Cartesia BPB normalization identities
    loss_nats = 2.5
    assert math.isclose(
        compute_bpb(loss_nats, num_predicted_units=100, num_predicted_utf8_bytes=100),
        loss_nats / math.log(2.0),
        rel_tol=1e-12,
    )
    # 50 BPE tokens covering 200 UTF-8 bytes -> 4 bytes/tok -> BPB = (loss_nats / 4) / ln(2)
    assert math.isclose(
        compute_bpb(loss_nats, num_predicted_units=50, num_predicted_utf8_bytes=200),
        (loss_nats * 50.0) / (math.log(2.0) * 200.0),
        rel_tol=1e-12,
    )


def test_4way_benchmark_cpu_smoke() -> None:
    """``benchmark_suite.run_4way_benchmark`` trains all 4 models and logs BPB + boundaries."""
    rep = run_4way_benchmark(mode="cpu_demo", steps=8, seed=0, verbose=False)
    assert set(rep["variants"].keys()) == set(VARIANTS)
    for variant in VARIANTS:
        v = rep["variants"][variant]
        assert v["final_bpb"] < v["initial_bpb"], f"{variant} BPB did not drop"
        assert v["throughput_bytes_per_sec"] > 0.0
        assert 0.95 <= v["param_ratio_vs_bpe"] <= 1.05
    for h_var in ("hnet1_smol", "hnet2_smol"):
        bnds = rep["variants"][h_var]["domain_boundaries"]
        assert set(bnds.keys()) == {"english", "python", "multilingual", "dna"}
        assert all("|" in s for s in bnds.values())


# ---------------------------------------------------------------------------
# 8. Cartesia Part 2 Character-Level Perturbation & Robustness Suite
# ---------------------------------------------------------------------------


def test_cartesia_part2_perturbation_suite() -> None:
    """All 5 perturbation regimes run with exact BPB normalization and expose BPE token fragmentation."""
    suite = build_perturbation_suite(seed=103)
    assert tuple(suite.keys()) == PERTURBATION_REGIMES
    assert suite["typos_10pct"] != suite["clean"]
    assert suite["casing"] != suite["clean"]
    assert suite["whitespace_indent"] != suite["clean"]
    assert suite["multilingual_utf8"] != suite["clean"]

    bpe = ByteLevelBPE.train(list(MULTI_DOMAIN_CORPUS.values()), vocab_size=384, min_freq=2)
    for regime in ("typos_10pct", "casing", "whitespace_indent", "multilingual_utf8"):
        frag = measure_bpe_fragmentation(bpe, suite["clean"], suite[regime])
        assert frag["token_density_blowup"] > 1.05, f"expected BPE fragmentation on {regime}, got {frag}"

    rep = run_perturbation_eval(train_steps=8, seed=0, max_windows=4, verbose=False)
    assert tuple(rep["regimes"]) == PERTURBATION_REGIMES
    for variant in VARIANTS:
        for regime in PERTURBATION_REGIMES:
            entry = rep["models"][variant][regime]
            assert math.isfinite(entry["bpb"]) and entry["bpb"] > 0.0
            assert math.isfinite(entry["delta_bpb"])
            if regime == "clean":
                assert entry["delta_bpb"] == 0.0


# ---------------------------------------------------------------------------
# 9. Hard Safety Invariants: ZERO torch Imports & ZERO Private sleek._* Imports
# ---------------------------------------------------------------------------


def test_zero_torch_and_zero_private_sleek_imports() -> None:
    """AST audit across every ``.py`` file under ``hnet-smol/`` enforces zero ``torch`` and zero ``sleek._*``."""
    py_files = sorted(ROOT.rglob("*.py"))
    assert len(py_files) >= 5
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    nm = alias.name
                    assert nm != "torch" and not nm.startswith("torch."), f"forbidden torch import in {path}"
                    assert not nm.startswith("sleek._") and "._" not in nm.removeprefix("sleek"), (
                        f"forbidden private import {nm!r} in {path}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "torch" and not mod.startswith("torch."), f"forbidden torch import in {path}"
                assert not mod.startswith("sleek._"), f"forbidden private import {mod!r} in {path}"
                if mod == "sleek" or mod.startswith("sleek."):
                    for alias in node.names:
                        assert not alias.name.startswith("_"), (
                            f"forbidden private sleek import {mod}.{alias.name} in {path}"
                        )
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "sleek":
                assert not node.attr.startswith("_"), f"forbidden sleek.{node.attr} access in {path}"
