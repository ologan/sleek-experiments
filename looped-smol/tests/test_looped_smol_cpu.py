# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Comprehensive ``$0.00`` CPU Preflight Test Suite for Zero-PyTorch Blackwell Looped SmolLM3."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import sleek.autograd as ag

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bench_ablation
from config import (
    LoopedSmolConfig,
    get_preset,
    looped_smol_3b_equiv,
    looped_smol_proxy_135m,
    looped_smol_tiny_ci,
)
from decode_while import (
    PTX_TARGETS,
    build_decode_rope_table_f32,
    compare_cross_card_digests,
    compile_all_decode_ptx_helpers,
    decode_model_forward_ref_f64,
    kv_collapse_analytics,
    make_decode_weights_np,
    ouro_exit_gate_ref_f64,
    plan_smol_core_l2_residency,
    run_lyapunov_parity_cpu,
    simulate_pingpong_while_f64,
)
from model import (
    DenseSmolCore,
    LoopedSmolCore,
    LoopedSmolModel,
    build_looped_smol_step,
    init_looped_smol_params,
    looped_smol_forward_ref_f64,
)
from protocols import CoreBlockProtocol, CoreSpec, CoreStepState
from train_looped_smol import (
    compute_rope_tables_from_pos_ids,
    make_boundary_matched_batches,
    plan_3b_vram_matrix,
    run_depth_comparison,
    run_tbptt_comparison,
    run_wsd_depth_extension,
)


def _compact_gradcheck_cfg(
    *,
    loop_depth: int = 2,
    bptt_steps: int | None = None,
    detach_prelude: bool = False,
    use_input_injection: bool = True,
    inject_alpha: float = 1.0,
    inject_beta: float = 1.0,
    use_ouro_exit_gate: bool = False,
    num_prelude_layers: int = 1,
    num_core_layers: int = 4,
    num_coda_layers: int = 1,
    qk_norm: bool = False,
    z_loss_coeff: float = 0.0,
    tie_word_embeddings: bool = True,
) -> LoopedSmolConfig:
    """Compact config preserving the full 4-layer ``[R,R,R,N]`` core & 4:1 GQA for fast CPU FD gradchecks."""
    return LoopedSmolConfig(
        name="gradcheck_compact",
        hidden_size=16,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=32,
        vocab_size=24,
        num_prelude_layers=num_prelude_layers,
        num_core_layers=num_core_layers,
        num_coda_layers=num_coda_layers,
        loop_depth=loop_depth,
        bptt_steps=bptt_steps,
        detach_prelude=detach_prelude,
        max_position_embeddings=32,
        seq_len=8,
        no_rope_layer_interval=4,
        tie_word_embeddings=tie_word_embeddings,
        use_doc_masking=True,
        rms_norm_eps=1e-6,
        rope_theta=50_000.0,
        qk_norm=qk_norm,
        z_loss_coeff=z_loss_coeff,
        init_std=0.05,
        eos_token_id=2,
        use_input_injection=use_input_injection,
        inject_alpha=inject_alpha,
        inject_beta=inject_beta,
        use_ouro_exit_gate=use_ouro_exit_gate,
        dtype="float32",
    )


# ---------------------------------------------------------------------------
# 1. Frozen CoreBlockProtocol Conformance (Round 103/104 H-Net Reuse Contract)
# ---------------------------------------------------------------------------


def test_core_block_protocol_conformance() -> None:
    cfg = looped_smol_tiny_ci(loop_depth=2).with_overrides(use_ouro_exit_gate=True)
    looped_core = LoopedSmolCore(cfg)
    dense_core = DenseSmolCore(cfg)

    assert isinstance(looped_core, CoreBlockProtocol)
    assert isinstance(dense_core, CoreBlockProtocol)
    assert isinstance(looped_core.spec, CoreSpec)
    assert looped_core.spec.effective_depth == 8
    assert dense_core.spec.effective_depth == 4
    assert looped_core.spec.gqa_ratio == 4

    # Verify [B, S, D] -> [B, S, D] with custom H-Net prefix and (S, Dh//2) shared RoPE table
    prefix = "hnet_main_"
    p_specs = looped_core.param_specs(dtype="float32", prefix=prefix)
    wd_scales = looped_core.param_wd_scales(prefix=prefix)
    p_init = looped_core.init_params(seed=7, prefix=prefix)
    assert set(p_specs.keys()) == set(wd_scales.keys()) == set(p_init.keys())
    assert all(k.startswith(prefix) for k in p_specs)

    B, S, D = 2, 8, cfg.hidden_size
    pos = np.arange(S, dtype=np.int32)
    cos_s, sin_s = compute_rope_tables_from_pos_ids(pos, cfg.head_dim, theta=cfg.rope_theta)

    all_specs = {
        "h": ((B, S, D), "float32"),
        "rope_cos": ((S, cfg.head_dim // 2), "float32"),
        "rope_sin": ((S, cfg.head_dim // 2), "float32"),
        **p_specs,
    }
    arg_names = list(all_specs.keys())
    state_holder: list[CoreStepState] = []

    def _core_loss(*args: ag.Var) -> ag.Var:
        kw = dict(zip(arg_names, args, strict=True))
        p_vars = {k: kw[k] for k in p_specs}
        st = looped_core.forward_train_with_state(
            kw["h"], p_vars, rope_cos=kw["rope_cos"], rope_sin=kw["rope_sin"], prefix=prefix
        )
        state_holder.append(st)
        assert st.hidden.shape == (B, S, D)
        assert len(st.exit_probs) == cfg.loop_depth
        return ag.mean_all(st.hidden)

    step = ag.value_and_grad(_core_loss, specs=all_specs, argnums=(0,), name="core_protocol_test")
    step.slab_plan.verify_no_overlap()
    rng = np.random.default_rng(11)
    inp = {
        "h": rng.normal(0.0, 0.5, size=(B, S, D)).astype(np.float32),
        "rope_cos": cos_s,
        "rope_sin": sin_s,
        **p_init,
    }
    loss, grads = step.run_numpy(inp)
    assert np.isfinite(loss)
    assert grads["h"].shape == (B, S, D)
    assert np.linalg.norm(grads["h"]) > 0.0
    assert len(state_holder) >= 1 and isinstance(state_holder[0], CoreStepState)


# ---------------------------------------------------------------------------
# 2. Exact 3:1 RoPE:NoPE Preservation Across loop_depth in {1, 2, 4, 7}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset_name", ["looped_smol_tiny_ci", "looped_smol_gpu_smoke", "looped_smol_proxy_135m", "looped_smol_3b_equiv"])
@pytest.mark.parametrize("loop_depth", [1, 2, 4, 7])
def test_exact_3_to_1_rope_nope_preservation(preset_name: str, loop_depth: int) -> None:
    cfg = get_preset(preset_name).with_loop_depth(loop_depth)
    assert cfg.effective_depth == 4 + 4 * loop_depth + 4
    sched = cfg.effective_rope_schedule()
    assert len(sched) == cfg.effective_depth
    expected = tuple(((i + 1) % 4) != 0 for i in range(cfg.effective_depth))
    assert sched == expected
    n_rope = sum(sched)
    n_nope = len(sched) - n_rope
    assert n_rope == 3 * n_nope
    assert cfg.prelude_rope_schedule() == (True, True, True, False)
    assert cfg.core_rope_schedule() == (True, True, True, False)
    assert cfg.coda_rope_schedule() == (True, True, True, False)


# ---------------------------------------------------------------------------
# 3. Forward Parity vs Independent Float64 Oracle (All Variants)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant_kw",
    [
        {"loop_depth": 2, "use_input_injection": True, "use_ouro_exit_gate": False},
        {"loop_depth": 2, "use_input_injection": False, "qk_norm": True, "z_loss_coeff": 1e-4},
        {"loop_depth": 3, "use_input_injection": True, "use_ouro_exit_gate": True, "tie_word_embeddings": False},
    ],
)
def test_forward_oracle_parity(variant_kw: dict) -> None:
    cfg = _compact_gradcheck_cfg(**variant_kw)
    batches = make_boundary_matched_batches(cfg, batch_size=2, num_steps=1, seed=17, device="cpu")
    batch = batches[0]
    params = init_looped_smol_params(cfg, seed=19)

    step = build_looped_smol_step(cfg, batch_size=2, block_mask=batch.block_mask)
    step.slab_plan.verify_no_overlap()

    inputs = {**batch.as_autograd_inputs(), **params}
    loss_ag, grads = step.run_numpy(inputs)
    oracle = looped_smol_forward_ref_f64(
        cfg,
        params,
        batch.input_ids,
        target_ids=batch.target_ids,
        doc_ids=batch.doc_ids,
        rope_cos=batch.rope_cos,
        rope_sin=batch.rope_sin,
    )
    assert abs(float(loss_ag) - float(oracle["loss"])) < 1e-5
    assert all(np.all(np.isfinite(g)) for g in grads.values())
    if cfg.use_ouro_exit_gate:
        p_sum = sum(oracle["exit_probs"])
        assert np.allclose(p_sum, 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Float64 Central FD check_grad on Full LoopedSmolModel (Full BPTT + Variants)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,kw",
    [
        ("huginn_inject", {"loop_depth": 2, "use_input_injection": True, "use_ouro_exit_gate": False}),
        ("no_inject", {"loop_depth": 2, "use_input_injection": False, "use_ouro_exit_gate": False}),
        (
            "huginn_plus_ouro",
            {"loop_depth": 2, "use_input_injection": True, "inject_alpha": 0.8, "inject_beta": 0.6, "use_ouro_exit_gate": True},
        ),
    ],
)
def test_gradcheck_full_bptt_variants(label: str, kw: dict) -> None:
    cfg = _compact_gradcheck_cfg(**kw)
    batch = make_boundary_matched_batches(cfg, batch_size=2, num_steps=1, seed=23, device="cpu")[0]
    params = init_looped_smol_params(cfg, seed=29)
    step = build_looped_smol_step(cfg, batch_size=2, block_mask=batch.block_mask)
    step.slab_plan.verify_no_overlap()

    inputs = {**batch.as_autograd_inputs(), **params}
    rep = step.check_grad(inputs, eps=1e-4, rtol=1e-2, atol=1e-4, max_samples_per_param=2, seed=31)
    assert rep.passed, f"check_grad failed for {label}: {rep}"


# ---------------------------------------------------------------------------
# 5. Truncated BPTT (loop_depth=3, bptt=1) via ag.stop_gradient + Suffix FD Check
# ---------------------------------------------------------------------------


def test_gradcheck_truncated_bptt_detached_prelude() -> None:
    """Verify ``loop_depth=3, bptt_steps=1`` with ``detach_prelude=True`` zeroes prelude grads & passes suffix FD."""
    cfg = _compact_gradcheck_cfg(
        loop_depth=3,
        bptt_steps=1,
        detach_prelude=True,
        use_input_injection=True,
        num_prelude_layers=1,
        num_core_layers=4,
        num_coda_layers=1,
    )
    batch = make_boundary_matched_batches(cfg, batch_size=2, num_steps=1, seed=37, device="cpu")[0]
    params = init_looped_smol_params(cfg, seed=41)
    step_tbptt = build_looped_smol_step(cfg, batch_size=2, block_mask=batch.block_mask)
    step_tbptt.slab_plan.verify_no_overlap()

    inputs = {**batch.as_autograd_inputs(), **params}
    loss_tbptt, grads_tbptt = step_tbptt.run_numpy(inputs)

    # All Prelude parameter gradients MUST be identically 0 across ag.stop_gradient!
    pre_keys = [k for k in params if k.startswith("pre_")]
    assert len(pre_keys) > 0
    for k in pre_keys:
        assert float(np.max(np.abs(grads_tbptt[k]))) == 0.0, f"expected 0 grad on {k}"

    # Core and Coda MUST receive non-zero gradients from the final k=1 step
    assert float(np.linalg.norm(grads_tbptt["core_l0_wq"])) > 0.0
    assert float(np.linalg.norm(grads_tbptt["coda_l0_wq"])) > 0.0

    # Compute exact frozen prefix state after r - k = 2 iterations in float64
    cfg_prefix = cfg.with_loop_depth(2).with_overrides(num_coda_layers=0)
    # Run exact prelude + 2 core steps via oracle helper directly
    p64 = {k: v.astype(np.float64) for k, v in params.items()}
    from model import _block_ref_f64, _rms_norm_f64

    b, t = batch.input_ids.shape
    q_idx = np.arange(t)[:, None]
    k_idx = np.arange(t)[None, :]
    valid_mask = (k_idx <= q_idx)[None, :, :] & (batch.doc_ids[:, :, None] == batch.doc_ids[:, None, :])
    cos64 = batch.rope_cos.astype(np.float64)
    sin64 = batch.rope_sin.astype(np.float64)

    x = p64["embed_weight"][batch.input_ids.reshape(-1)]
    for i, use_r in enumerate(cfg.prelude_rope_schedule()):
        x = _block_ref_f64(
            x, p64=p64, layer_prefix=f"pre_l{i}_", cfg=cfg, batch_size=b, seq_len=t,
            use_rope=use_r, cos64=cos64, sin64=sin64, valid_mask=valid_mask,
        )
    h_pre_frozen = x.copy()
    for _ in range(2):
        x_in = _rms_norm_f64(x + h_pre_frozen, p64["core_adapt_norm"], cfg.rms_norm_eps)
        for li, use_r in enumerate(cfg.core_rope_schedule()):
            x_in = _block_ref_f64(
                x_in, p64=p64, layer_prefix=f"core_l{li}_", cfg=cfg, batch_size=b, seq_len=t,
                use_rope=use_r, cos64=cos64, sin64=sin64, valid_mask=valid_mask,
            )
        x = x_in
    h_det_frozen = x.astype(np.float32)

    # Build pure k=1 differentiable suffix (frozen h_det + frozen h_pre -> 1 core pass -> coda -> LCE)
    from model import _smol_transformer_block_2d

    suffix_param_keys = [k for k in params if not k.startswith("pre_")]
    suffix_specs = {
        "h_det": ((b * t, cfg.hidden_size), "float32"),
        "h_pre": ((b * t, cfg.hidden_size), "float32"),
        "target_ids": ((b * t,), "int32"),
        "rope_cos": ((b * t, cfg.head_dim // 2), "float32"),
        "rope_sin": ((b * t, cfg.head_dim // 2), "float32"),
        **{k: (params[k].shape, "float32") for k in suffix_param_keys},
    }
    arg_names = list(suffix_specs.keys())
    p_set = set(suffix_param_keys)
    argnums = tuple(i for i, nm in enumerate(arg_names) if nm in p_set)

    def _suffix_loss(*args: ag.Var) -> ag.Var:
        kw = dict(zip(arg_names, args, strict=True))
        cur = ag.rms_norm(ag.add(kw["h_det"], kw["h_pre"]), kw["core_adapt_norm"], eps=cfg.rms_norm_eps)
        for li, use_r in enumerate(cfg.core_rope_schedule()):
            cur = _smol_transformer_block_2d(
                cur, batch_size=b, seq_len=t, num_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads, head_dim=cfg.head_dim,
                rms_norm_eps=cfg.rms_norm_eps, qk_norm=cfg.qk_norm, use_rope=use_r,
                params=kw, layer_prefix=f"core_l{li}_",
                rope_cos=kw["rope_cos"], rope_sin=kw["rope_sin"], block_mask=batch.block_mask,
            )
        for ci, use_r in enumerate(cfg.coda_rope_schedule()):
            cur = _smol_transformer_block_2d(
                cur, batch_size=b, seq_len=t, num_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads, head_dim=cfg.head_dim,
                rms_norm_eps=cfg.rms_norm_eps, qk_norm=cfg.qk_norm, use_rope=use_r,
                params=kw, layer_prefix=f"coda_l{ci}_",
                rope_cos=kw["rope_cos"], rope_sin=kw["rope_sin"], block_mask=batch.block_mask,
            )
        h_fin = ag.rms_norm(cur, kw["final_norm"], eps=cfg.rms_norm_eps)
        return ag.linear_cross_entropy(h_fin, kw["embed_weight"], kw["target_ids"], ignore_index=-100)

    step_suffix = ag.value_and_grad(_suffix_loss, specs=suffix_specs, argnums=argnums, name="tbptt_k1_suffix")
    step_suffix.slab_plan.verify_no_overlap()
    suf_in = {
        "h_det": h_det_frozen,
        "h_pre": h_pre_frozen.astype(np.float32),
        "target_ids": batch.target_ids.reshape(-1),
        "rope_cos": batch.rope_cos,
        "rope_sin": batch.rope_sin,
        **{k: params[k] for k in suffix_param_keys},
    }
    loss_suf, grads_suf = step_suffix.run_numpy(suf_in)
    assert abs(float(loss_tbptt) - float(loss_suf)) < 1e-5

    # Every shared core/coda/lm-head gradient matches the frozen-prefix suffix!
    for k in suffix_param_keys:
        max_err = float(np.max(np.abs(grads_tbptt[k] - grads_suf[k])))
        assert max_err < 1e-4, f"TBPTT vs suffix grad mismatch on {k}: {max_err}"

    rep = step_suffix.check_grad(suf_in, eps=1e-4, rtol=1e-2, atol=1e-4, max_samples_per_param=2, seed=43)
    assert rep.passed, f"TBPTT suffix FD check_grad failed: {rep}"
    assert cfg_prefix.loop_depth == 2


def test_tbptt_huginn_injection_trains_prelude() -> None:
    """When ``use_input_injection=True, detach_prelude=False``, Prelude still trains under TBPTT ``k=1``!"""
    cfg_k1 = _compact_gradcheck_cfg(loop_depth=3, bptt_steps=1, detach_prelude=False, use_input_injection=True)
    cfg_k3 = _compact_gradcheck_cfg(loop_depth=3, bptt_steps=3, detach_prelude=False, use_input_injection=True)
    batch = make_boundary_matched_batches(cfg_k1, batch_size=2, num_steps=1, seed=51, device="cpu")[0]
    params = init_looped_smol_params(cfg_k1, seed=53)

    s1 = build_looped_smol_step(cfg_k1, batch_size=2, block_mask=batch.block_mask)
    s3 = build_looped_smol_step(cfg_k3, batch_size=2, block_mask=batch.block_mask)
    s1.slab_plan.verify_no_overlap()
    s3.slab_plan.verify_no_overlap()

    inp = {**batch.as_autograd_inputs(), **params}
    loss1, g1 = s1.run_numpy(inp)
    loss3, g3 = s3.run_numpy(inp)

    # Identical forward pass!
    assert abs(float(loss1) - float(loss3)) < 1e-6
    # Prelude receives non-zero gradient via Huginn injection even with k=1!
    assert float(np.linalg.norm(g1["pre_l0_wq"])) > 0.0
    # TBPTT core gradient is truncated (differs from full 3-step BPTT)
    assert float(np.max(np.abs(g1["core_l0_wq"] - g3["core_l0_wq"]))) > 1e-6


# ---------------------------------------------------------------------------
# 6. Native Track 1 ag.AdamW param_wd_scales & param_lr_scales (0 WD on Embed/Norms)
# ---------------------------------------------------------------------------


def test_native_adamw_param_wd_and_lr_scales() -> None:
    cfg = _compact_gradcheck_cfg(
        loop_depth=2, use_input_injection=True, use_ouro_exit_gate=True, qk_norm=True, tie_word_embeddings=False
    ).with_overrides(core_lr_scale=0.5)
    model = LoopedSmolModel(cfg)
    params = model.init_params(seed=61)
    wd_scales = model.param_wd_scales()
    lr_scales = model.param_lr_scales()

    assert set(params.keys()) == set(wd_scales.keys()) == set(lr_scales.keys())
    for name, arr in params.items():
        if "embed" in name or "lm_head" in name or "norm" in name or arr.ndim < 2:
            assert wd_scales[name] == 0.0, f"expected 0.0 WD scale for {name}"
        else:
            assert wd_scales[name] == 1.0, f"expected 1.0 WD scale for {name}"
        assert lr_scales[name] == (0.5 if name.startswith("core_") else 1.0)

    # Snapshot and run a zero-grad native ag.AdamW step to prove exact decoupled WD behavior
    before = {k: v.copy() for k, v in params.items()}
    opt = ag.AdamW(
        params,
        lr=0.1,
        weight_decay=0.5,
        param_lr_scales=lr_scales,
        param_wd_scales=wd_scales,
    )
    opt.step({k: np.zeros_like(v) for k, v in params.items()})

    for name, before_arr in before.items():
        after_arr = params[name]
        if wd_scales[name] == 0.0:
            assert np.array_equal(after_arr, before_arr), f"0-WD param {name} changed under zero grad!"
        else:
            expected_factor = 1.0 - (0.1 * lr_scales[name]) * 0.5
            assert np.allclose(after_arr, before_arr * expected_factor, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 7. $0.00 CPU Trainer.plan_memory: Looped 3B-equiv (1.20B, 36L) vs Dense 3.075B
# ---------------------------------------------------------------------------


def test_3b_equiv_vram_plan_vs_dense() -> None:
    cfg_3b = looped_smol_3b_equiv(loop_depth=7)
    cfg_dense = cfg_3b.as_dense_depth_matched()
    assert cfg_3b.effective_depth == 36
    assert cfg_3b.num_unique_layers == 12
    assert 1_195_000_000 < cfg_3b.parameter_count() < 1_205_000_000
    assert 3_070_000_000 < cfg_dense.parameter_count() < 3_080_000_000

    rows = {r["label"]: r for r in plan_3b_vram_matrix(batch_size=1, device="b200")}
    assert all(r["fits"] for r in rows.values())

    # Looped 3B-equiv uses dramatically less total VRAM than Dense 3.075B!
    assert rows["looped_3b_r7_full_bptt_k7"]["total_vram_gb"] < rows["dense_smollm3_3b_36L"]["total_vram_gb"] - 20.0
    assert rows["looped_3b_r7_tbptt_k1_sr"]["total_vram_gb"] < rows["dense_smollm3_3b_36L_sr"]["total_vram_gb"] - 20.0
    # Truncated BPTT k=1 cuts transient activation slab strictly below full BPTT k=7!
    assert rows["looped_3b_r7_tbptt_k1"]["slab_peak_gb"] < rows["looped_3b_r7_full_bptt_k7"]["slab_peak_gb"]


# ---------------------------------------------------------------------------
# 8. WSD Mid-Training Depth-Extension Annealing (r=2 -> r=4) & Ablations on CPU
# ---------------------------------------------------------------------------


def test_wsd_depth_extension_annealing_cpu() -> None:
    cfg = looped_smol_tiny_ci(loop_depth=2)
    res = run_wsd_depth_extension(
        cfg,
        stable_r=2,
        decay_rs=(2, 4),
        warmup_steps=2,
        stable_steps=6,
        decay_steps=6,
        batch_size=2,
        seed=42,
        device="cpu",
    )
    stable = res["stable_phase"]
    assert stable["final_loss"] < stable["initial_loss"]
    branches = {b["extended_to_r"]: b for b in res["decay_branches"]}
    assert set(branches.keys()) == {2, 4}
    for r_val, br in branches.items():
        assert br["param_transfer_exact"] is True
        assert br["effective_depth"] == 4 + 4 * r_val + 4
        assert np.isfinite(br["final_loss"])
        assert br["final_loss"] < stable["initial_loss"]


def test_depth_and_tbptt_runners_cpu() -> None:
    cfg = looped_smol_tiny_ci(loop_depth=2)
    d_res = run_depth_comparison(cfg, loop_depths=(1, 2), batch_size=2, steps=4, seed=7, device="cpu")
    assert len(d_res) == 4  # param-matched dense, r=1, r=2, depth-matched dense
    assert all(np.isfinite(r["final_loss"]) for r in d_res)

    t_res = run_tbptt_comparison(cfg, loop_depth=3, bptt_values=(1, 3), batch_size=2, steps=4, seed=7, device="cpu")
    assert len(t_res) == 2
    assert t_res[0]["vram_plan"]["slab_peak_bytes"] < t_res[1]["vram_plan"]["slab_peak_bytes"]


# ---------------------------------------------------------------------------
# 9. Decode CPU Oracle, PingPongWhile Simulator, KV Collapse, L2 Plan & 64-Step Lyapunov
# ---------------------------------------------------------------------------


def test_decode_oracle_3_to_1_rope_nope_and_kv_modes() -> None:
    for kv_mode in ("per_step", "shared_terminal", "looped_mla"):
        cfg = looped_smol_tiny_ci(loop_depth=3).with_overrides(
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=1,
            intermediate_size=128,
            num_prelude_layers=0,
            num_core_layers=4,
            num_coda_layers=0,
            kv_mode=kv_mode,
            kv_lora_rank=128,
            qk_rope_head_dim=32,
        )
        w = make_decode_weights_np(cfg, seed=101)
        assert [b.use_rope for b in w.core] == [True, True, True, False]

        B, num_blks, bs = 2, 8, cfg.kv_block_size
        pt = np.array([[0, 1], [2, 3]], dtype=np.int32)
        lens = np.array([5, 7], dtype=np.int32)
        n_core_pools = 3 * 4 if kv_mode == "per_step" else 4
        if kv_mode == "looped_mla":
            pair_shape = ((num_blks, bs, cfg.kv_lora_rank), (num_blks, bs, cfg.qk_rope_head_dim))
        else:
            pair_shape = ((num_blks, bs, cfg.num_key_value_heads, cfg.head_dim),) * 2
        caches = {
            "prelude": [],
            "core": [(np.zeros(pair_shape[0], dtype=np.float32), np.zeros(pair_shape[1], dtype=np.float32)) for _ in range(n_core_pools)],
            "coda": [],
        }
        cos_sin = build_decode_rope_table_f32(32, cfg.head_dim, theta=cfg.rope_theta)
        x = np.random.default_rng(5).normal(0.0, 0.5, size=(B, cfg.hidden_size)).astype(np.float32)

        res = decode_model_forward_ref_f64(
            x, w, kv_caches=caches, page_table=pt, kv_lens=lens, cos_sin=cos_sin, max_steps=3, halt_mode="fixed"
        )
        assert res["steps_executed"] == 3
        assert res["out"].shape == (B, cfg.hidden_size)
        assert np.all(np.isfinite(res["out"]))

        # Verify Ouro gate halting works cleanly in decode oracle
        max_ouro = 3 if kv_mode == "per_step" else 8
        res_ouro = decode_model_forward_ref_f64(
            x, w, kv_caches=caches, page_table=pt, kv_lens=lens, cos_sin=cos_sin,
            max_steps=max_ouro, halt_mode="ouro_gate", exit_threshold=0.5,
        )
        assert 1 <= res_ouro["steps_executed"] <= max_ouro


def test_pingpong_while_simulator_semantics() -> None:
    h0 = np.array([[1.0, -0.5, 0.25, 0.75]], dtype=np.float64)

    def _contract(h: np.ndarray, _step: int) -> np.ndarray:
        return 0.5 * h

    # 0-step exit when init_continue=0
    r0 = simulate_pingpong_while_f64(h0, _contract, max_steps=8, unroll_k=2, init_continue=0)
    assert r0.iters_executed == 0 and r0.while_dispatches == 0 and r0.final_buffer == "h0"

    # Odd step count (5) lands cleanly in h1 with ceil(5/2) = 3 WHILE dispatches & 0 mem_copies
    r5 = simulate_pingpong_while_f64(h0, _contract, max_steps=5, unroll_k=2, tol_sq=0.0)
    assert r5.iters_executed == 5 and r5.while_dispatches == 3 and r5.final_buffer == "h1" and r5.mem_copies == 0
    assert np.allclose(r5.final_state, h0 * (0.5**5))

    # Even step count (6) lands in h0 with 3 WHILE dispatches
    r6 = simulate_pingpong_while_f64(h0, _contract, max_steps=6, unroll_k=2, tol_sq=0.0)
    assert r6.iters_executed == 6 and r6.while_dispatches == 3 and r6.final_buffer == "h0"
    assert np.allclose(r6.final_state, h0 * (0.5**6))

    # Ouro cumulative halting early exit
    cum = np.zeros((1,), dtype=np.float64)
    w_gate = np.ones((4,), dtype=np.float64)

    def _ouro_halt(curr: np.ndarray, _prev: np.ndarray, _idx: int) -> tuple[int, float]:
        nonlocal cum
        cum, _act, cont = ouro_exit_gate_ref_f64(curr, w_gate, cum, b_gate=1.0, threshold=0.95)
        return cont, float(cum[0])

    ro = simulate_pingpong_while_f64(h0, _contract, max_steps=16, unroll_k=2, halt_fn=_ouro_halt)
    assert 1 <= ro.iters_executed < 16


def test_kv_collapse_l2_plan_and_64step_lyapunov_cpu() -> None:
    cfg_3b = looped_smol_3b_equiv(loop_depth=7)
    kv7 = kv_collapse_analytics(cfg_3b, batch_size=16, seq_len=4096, num_steps=7)
    assert kv7["core_shared_vs_per_step_ratio"] == pytest.approx(7.0, rel=1e-3)
    assert kv7["core_shared_vs_dense_mha_ratio"] == pytest.approx(28.0, rel=1e-3)  # 4:1 GQA x 7 loops!
    assert kv7["core_looped_mla_vs_dense_mha_ratio"] > 49.0  # 4096 / 576 * 7 = 49.78x!

    kv32 = kv_collapse_analytics(cfg_3b, batch_size=16, seq_len=4096, num_steps=32)
    assert kv32["core_shared_vs_per_step_ratio"] == pytest.approx(32.0, rel=1e-3)
    assert kv32["core_looped_mla_vs_dense_mha_ratio"] > 227.0

    # L2 residency plan: proxy_135m 4-layer core (~27 MiB) fits inside 5070 Ti 64 MiB L2!
    l2_135m = plan_smol_core_l2_residency(looped_smol_proxy_135m())
    assert l2_135m["per_device"]["rtx5070ti"]["fits_entire_core_in_l2"] is True
    assert l2_135m["per_device"]["b200"]["fits_entire_core_in_l2"] is True
    assert l2_135m["per_device"]["b300"]["fits_entire_core_in_l2"] is True

    # 64-step Lyapunov CPU oracle: 0-bit B=1 == B=16 parity in BOTH shared_terminal & looped_mla
    ly = run_lyapunov_parity_cpu(steps=64)
    assert ly["modes"]["shared_terminal"]["batch_invariant_0bit"] is True
    assert ly["modes"]["looped_mla"]["batch_invariant_0bit"] is True
    cmp_ok = compare_cross_card_digests({"card_a": ly, "card_b": ly})
    assert cmp_ok["all_match"] is True


# ---------------------------------------------------------------------------
# 10. Pure-PTX Helpers: 0 B Spills & Clean Lint Across sm_120a/100f/103f/107f
# ---------------------------------------------------------------------------


def test_decode_ptx_helpers_4target_zero_spill_clean_lint() -> None:
    report = compile_all_decode_ptx_helpers(targets=PTX_TARGETS)
    assert set(PTX_TARGETS) == {"sm_120a", "sm_100f", "sm_103f", "sm_107f"}
    assert len(report) == 6
    for kname, per_tgt in report.items():
        for tgt in PTX_TARGETS:
            st = per_tgt[tgt]
            assert st["cubin_bytes"] > 0, f"{kname} @ {tgt} produced empty cubin"
            assert st["stack_bytes"] == 0, f"{kname} @ {tgt} had stack spills: {st}"
            assert st["spill_stores"] == 0 and st["spill_loads"] == 0, f"{kname} @ {tgt} spilled: {st}"


# ---------------------------------------------------------------------------
# 11. Zero PyTorch & Zero Private sleek._* Imports Across All Files
# ---------------------------------------------------------------------------


def test_zero_torch_and_zero_private_sleek_imports() -> None:
    py_files = sorted(ROOT.rglob("*.py"))
    assert len(py_files) >= 7
    priv_re = re.compile(r"\bsleek\._[A-Za-z0-9_]*")

    for path in py_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "torch" and not alias.name.startswith("torch."), f"torch import in {path}"
                    assert not alias.name.startswith("sleek._"), f"private sleek import {alias.name} in {path}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "torch" and not mod.startswith("torch."), f"torch import in {path}"
                assert not mod.startswith("sleek._"), f"private sleek import {mod} in {path}"
        if path.name != Path(__file__).name:
            # Guard against dynamic getattr/string access to sleek._* in production modules
            for lineno, line in enumerate(src.splitlines(), start=1):
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    continue
                if '"""' in line or "'''" in line or "zero ``sleek._*" in line.lower() or "zero private ``sleek._*" in line.lower():
                    continue
                if re.search(r"(?:^|[^`\"'])sleek\._[A-Za-z0-9_]+", line):
                    raise AssertionError(f"private sleek reference at {path}:{lineno}: {line}")
            _ = priv_re


# ---------------------------------------------------------------------------
# 12. End-to-End bench_ablation.py --cpu-only Smoke Test
# ---------------------------------------------------------------------------


def test_bench_ablation_cli_cpu_only(tmp_path: Path) -> None:
    out_json = tmp_path / "looped_smol_cpu.json"
    rc = bench_ablation.main(
        [
            "--cpu-only",
            "--steps",
            "4",
            "--batch-size",
            "2",
            "--loop-depths",
            "1",
            "2",
            "--lyapunov-steps",
            "8",
            "--skip-3b-plan",
            "--json-out",
            str(out_json),
        ]
    )
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["schema"] == "looped-smol-bench-ablation-v1"
    assert data["device"] == "cpu"
    assert len(data["ptx_4target_audit"]) == 6
    assert data["lyapunov_64step"]["modes"]["shared_terminal"]["batch_invariant_0bit"] is True
