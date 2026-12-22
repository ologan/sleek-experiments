# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Comprehensive $0.00 CPU preflight test suite for zero-PyTorch Blackwell H-Net (Track 3)."""
from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import sleek.autograd as ag

HNET_DIR = Path(__file__).resolve().parent.parent
if str(HNET_DIR) not in sys.path:
    sys.path.insert(0, str(HNET_DIR))

from config import (
    PRESETS,
    HNetMamba2Config,
    HNetTransformerConfig,
    get_preset,
    hnet1_1b_plan,
    hnet1_gpu_smoke,
    hnet1_tiny_ci,
    hnet2_3b_plan,
    hnet2_gpu_smoke,
    hnet2_tiny_ci,
)
from dc import (
    ChunkLayer,
    DeChunkLayer,
    RoutingModule,
    build_chunk_block_mask_numpy,
    hnet_ratio_loss,
    hnet_ratio_loss_numpy,
)
from decode_async import (
    decode_sequence_ref_f64,
    plan_hnet_async_decode,
    verify_prefill_decode_causality_f64,
)
from hnet_model import (
    CoreBlockProtocol,
    HNetModel,
    TransformerMainCore,
    prepare_hnet_batch_numpy,
)
from mamba2_block import (
    Mamba2State,
    mamba2_block_forward,
    mamba2_block_prefill_numpy,
    mamba2_block_step_numpy,
    mamba2_init_params,
    mamba2_param_specs,
    mamba2_param_wd_scales,
)
from ptx_helpers import BLACKWELL_TARGETS, compile_all_hnet_ptx_helpers
from train_hnet import format_byte_boundaries, run_cpu_demo

# ---------------------------------------------------------------------------
# 1. Exact H-Net Ratio Loss Algebra & Differentiability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_ratio", [2.0, 3.0, 6.0, 8.0])
def test_ratio_loss_minimum_and_gradient_sign(target_ratio: float) -> None:
    """Verify unique minimum 1.0 at F = G = 1/N and exact gradient sign on both sides."""
    r_star = 1.0 / target_ratio

    # Exact minimum along diagonal F = G = r
    at_star = hnet_ratio_loss_numpy(
        np.full((1, 12), r_star), np.full((1, 12), r_star), target_ratio, weight=1.0
    )
    assert math.isclose(at_star["raw_loss"], 1.0, rel_tol=0.0, abs_tol=1e-13)
    assert math.isclose(at_star["dL_dG"], 0.0, rel_tol=0.0, abs_tol=1e-13)

    for r in (0.05, 0.1, 0.25, 0.5, 0.8):
        if abs(r - r_star) < 1e-6:
            continue
        val = hnet_ratio_loss_numpy(np.full((1, 12), r), np.full((1, 12), r), target_ratio, weight=1.0)
        assert val["raw_loss"] > 1.0

    # F > 1/N (too many boundaries) -> dL/dG > 0 (pushes p_t DOWN)
    f_high = min(0.95, r_star + 0.2)
    hi = hnet_ratio_loss_numpy(np.full((1, 10), 0.4), np.full((1, 10), f_high), target_ratio, weight=1.0)
    expected_hi = (target_ratio / (target_ratio - 1.0)) * (target_ratio * f_high - 1.0)
    assert hi["dL_dG"] > 0.0
    assert math.isclose(hi["dL_dG"], expected_hi, rel_tol=1e-12, abs_tol=1e-12)

    # F < 1/N (too few boundaries) -> dL/dG < 0 (pushes p_t UP)
    f_low = max(0.01, r_star * 0.5)
    lo = hnet_ratio_loss_numpy(np.full((1, 10), 0.4), np.full((1, 10), f_low), target_ratio, weight=1.0)
    expected_lo = (target_ratio / (target_ratio - 1.0)) * (target_ratio * f_low - 1.0)
    assert lo["dL_dG"] < 0.0
    assert math.isclose(lo["dL_dG"], expected_lo, rel_tol=1e-12, abs_tol=1e-12)


def test_ratio_loss_autograd_check_grad_with_padded_mask() -> None:
    """Verify traced ``hnet_ratio_loss`` analytical backward against float64 central FD."""
    rng = np.random.default_rng(11)
    p_np = rng.uniform(0.1, 0.9, size=(2, 12)).astype(np.float32)
    b_np = (p_np >= 0.5).astype(np.float32)
    valid_np = np.ones((2, 12), dtype=np.float32)
    valid_np[0, 9:] = 0.0
    valid_np[1, 7:] = 0.0

    def loss_fn(p_var: ag.Var, b_var: ag.Var, v_var: ag.Var) -> ag.Var:
        return hnet_ratio_loss(p_var, b_var, v_var, target_ratio=6.0, weight=0.03)

    step = ag.value_and_grad(
        loss_fn,
        specs={"p": ((2, 12), "float32"), "b": ((2, 12), "float32"), "v": ((2, 12), "float32")},
        argnums=(0,),
    )
    rep = step.check_grad({"p": p_np, "b": b_np, "v": valid_np}, eps=1e-5, rtol=1e-4, atol=1e-6)
    assert rep.passed, rep.explain()
    _, grads = step.run_numpy({"p": p_np, "b": b_np, "v": valid_np})
    # Zero gradient on padded slots
    assert np.all(grads["p"][0, 9:] == 0.0)
    assert np.all(grads["p"][1, 7:] == 0.0)


# ---------------------------------------------------------------------------
# 2. Mamba-2 Block: Prefill == O(1) Decode + check_grad + WD Scales
# ---------------------------------------------------------------------------


def test_mamba2_block_prefill_equals_recurrent_decode_f64() -> None:
    """Verify Mamba-2 prefill matches O(1) step-by-step recurrent decode to < 1e-12 in float64."""
    cfg = HNetMamba2Config(d_model=16, d_state=4, d_conv=4, expand=2, headdim=8, ngroups=1, chunk_size=8)
    params = mamba2_init_params(cfg, seed=3)
    rng = np.random.default_rng(19)
    u = rng.normal(size=(2, 17, 16)).astype(np.float64)

    y_pre, st_pre = mamba2_block_prefill_numpy(u, params, cfg, return_final_state=True)
    state = Mamba2State.zeros_numpy(cfg, batch_size=2)
    ys: list[np.ndarray] = []
    for t in range(u.shape[1]):
        y_t, state = mamba2_block_step_numpy(u[:, t, :], params, state, cfg, inplace=True)
        ys.append(y_t)
    y_dec = np.stack(ys, axis=1)

    max_err = float(np.max(np.abs(y_pre - y_dec)))
    ssm_err = float(np.max(np.abs(st_pre.ssm_state - state.ssm_state)))
    conv_err = float(np.max(np.abs(st_pre.conv_state - state.conv_state)))
    assert max_err < 1e-12, f"Mamba-2 prefill vs decode max_abs_err={max_err}"
    assert ssm_err < 1e-12, f"Mamba-2 final SSM state mismatch={ssm_err}"
    assert conv_err < 1e-12, f"Mamba-2 final conv state mismatch={conv_err}"


def test_mamba2_block_check_grad_and_wd_scales() -> None:
    """Verify Mamba-2 block full float64 central FD check_grad and 0-WD parameter hygiene."""
    cfg = HNetMamba2Config(d_model=12, d_state=4, d_conv=4, expand=2, headdim=6, ngroups=1, chunk_size=6)
    p_specs = mamba2_param_specs(cfg, dtype="float32")
    params = mamba2_init_params(cfg, seed=5)
    wd = mamba2_param_wd_scales(cfg)
    for no_wd_key in ("norm_w", "conv_b", "A_log", "D", "dt_bias"):
        assert wd[no_wd_key] == 0.0
    for wd_key in ("in_proj", "conv_w", "out_proj"):
        assert wd[wd_key] == 1.0

    b, t = 2, 10
    all_specs = {"u": ((b, t, 12), "float32"), "doc_id": ((b, t), "int32"), **p_specs}
    arg_names = list(all_specs.keys())
    p_keys = set(p_specs.keys())
    argnums = tuple(i for i, k in enumerate(arg_names) if (k == "u" or k in p_keys))

    def loss_fn(*args: ag.Var) -> ag.Var:
        kw = dict(zip(arg_names, args, strict=True))
        p_vars = {k: kw[k] for k in p_specs}
        y = mamba2_block_forward(kw["u"], p_vars, cfg, doc_id=kw["doc_id"])
        return ag.mean_all(ag.mul(y, y))

    step = ag.value_and_grad(loss_fn, specs=all_specs, argnums=argnums, name="mamba2_test")
    step.slab_plan.verify_no_overlap()

    rng = np.random.default_rng(23)
    u_np = rng.normal(scale=0.5, size=(b, t, 12)).astype(np.float32)
    doc_np = np.zeros((b, t), dtype=np.int32)
    doc_np[1, 5:] = 1
    rep = step.check_grad({"u": u_np, "doc_id": doc_np, **params}, eps=1e-5, rtol=1e-3, atol=1e-5, max_samples_per_param=8)
    assert rep.passed, rep.explain()


# ---------------------------------------------------------------------------
# 3. Dynamic Chunking Mechanics: Identity Init, Doc Isolation, EMA Singularity-Free, CSR Sparsity
# ---------------------------------------------------------------------------


def test_routing_identity_init_doc_isolation_ema_and_block_mask() -> None:
    """Verify W_q=W_k=I init, doc_id isolation, exact EMA at P=0 & P=1, and CSR -1 tail skip."""
    cfg = hnet1_tiny_ci(seq_len=16, max_chunks=10)
    st0 = cfg.stages[0]
    r_params = RoutingModule.init_params(st0)
    assert np.array_equal(r_params["W_q"], np.eye(st0.d_model, dtype=np.float32))
    assert np.array_equal(r_params["W_k"], np.eye(st0.d_model, dtype=np.float32))

    # Multi-document batch with padded -1 tail
    rng = np.random.default_rng(31)
    x_enc = rng.normal(size=(2, 16, st0.d_model)).astype(np.float64)
    doc_id = np.array(
        [
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1],
        ],
        dtype=np.int32,
    )
    r_np = RoutingModule.route_forward_numpy(x_enc, doc_id, r_params, st0)

    # Forced p_eff == 1.0 and b == 1 at t=0 and document boundary t=5 in batch 0
    assert r_np["p_eff"][0, 0] == 1.0 and r_np["b_mask_i32"][0, 0] == 1
    assert r_np["p_eff"][0, 5] == 1.0 and r_np["b_mask_i32"][0, 5] == 1
    assert r_np["p_eff"][1, 0] == 1.0 and r_np["b_mask_i32"][1, 0] == 1
    # Padded doc_id < 0 slots have p_eff == 0, b == 0, chunk_idx == -1
    assert np.all(r_np["p_eff"][0, 10:] == 0.0)
    assert np.all(r_np["b_mask_i32"][0, 10:] == 0)
    assert np.all(r_np["chunk_idx"][0, 10:] == -1)

    # ChunkLayer + DeChunkLayer finite with exact P=1.0 and P=0.0 (zero log(1-p) singularity!)
    x_next, p_chunk, _chunk_doc_id = ChunkLayer.forward_numpy(x_enc, r_np, st0)
    p_extreme = p_chunk.copy()
    p_extreme[:, 0, 0] = 1.0
    if st0.max_chunks > 1:
        p_extreme[:, 1, 0] = 0.0
    dc_params = DeChunkLayer.init_params(st0, seed=9)
    out = DeChunkLayer.forward_numpy(x_next, x_enc, p_extreme, r_np, dc_params, st0)
    assert np.all(np.isfinite(out))

    # Dynamic CSR BlockMask skips all-(-1) padded tail tiles completely
    pad_doc = np.full((1, 256), -1, dtype=np.int32)
    pad_doc[0, :64] = 0
    bm = build_chunk_block_mask_numpy(pad_doc, q_block_size=128, kv_block_size=128, causal=True)
    # 2x2 tile grid: only tile (0, 0) is active; tiles (0,1), (1,0), (1,1) are all EMPTY (0)!
    assert bm["active_tiles"] == 1
    assert bm["total_tiles"] == 4
    assert math.isclose(bm["sparsity"], 0.75, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 4 & 5. Full 1-Stage & 2-Stage H-Net float64 check_grad + STE Algebraic Identity
# ---------------------------------------------------------------------------


def test_hnet_1stage_full_check_grad_and_ste_identity() -> None:
    """Verify 1-stage H-Net check_grad (all 49 params), STE algebraic identity, and zero slab overlap."""
    cfg = hnet1_tiny_ci(seq_len=16, max_chunks=12, dtype="float32")
    rng = np.random.default_rng(42)
    seq = rng.integers(32, 126, size=(1, cfg.seq_len + 1), dtype=np.int32)
    batch = prepare_hnet_batch_numpy(cfg, seq)

    # 1. exact_c mode: full central-FD check_grad across every single parameter including W_q, W_k, c_t
    m_ec = HNetModel(cfg.with_overrides(ste_mode="exact_c"))
    params = m_ec.init_params(seed=7)
    step_ec = m_ec.build_step(batch_size=1, dtype="float32")
    step_ec.slab_plan.verify_no_overlap()
    rep_ec = step_ec.check_grad({**batch, **params}, eps=1e-5, rtol=1e-3, atol=1e-5, max_samples_per_param=6, seed=0)
    assert rep_ec.passed, rep_ec.explain()
    assert max(e.max_abs_err for e in rep_ec.entries) < 1e-6

    # 2. no_ste mode: full central-FD check_grad isolating EMA P_j + ratio_loss + Mamba2 + MainNet + residual
    m_ns = HNetModel(cfg.with_overrides(ste_mode="no_ste"))
    step_ns = m_ns.build_step(batch_size=1, dtype="float32")
    step_ns.slab_plan.verify_no_overlap()
    rep_ns = step_ns.check_grad({**batch, **params}, eps=1e-5, rtol=1e-3, atol=1e-5, max_samples_per_param=6, seed=1)
    assert rep_ns.passed, rep_ns.explain()

    # 3. Default straight_through mode: post-router params match FD directly & STE adds non-zero router grad!
    m_ste = HNetModel(cfg.with_overrides(ste_mode="straight_through"))
    step_ste = m_ste.build_step(batch_size=1, dtype="float32")
    step_ste.slab_plan.verify_no_overlap()
    loss_ste, grads_ste = step_ste.run_numpy({**batch, **params})
    loss_ns, grads_ns = step_ns.run_numpy({**batch, **params})
    # Forward loss is identical (ste_c == 1.0 in forward!)
    assert math.isclose(loss_ste, loss_ns, rel_tol=1e-6, abs_tol=1e-6)
    # Post-router gradients (MainNet, DeChunk, Dec, LMHead) match no_ste identically
    for k in ("main_l0_wq", "s0_dechunk_residual_proj", "s0_dec0_out_proj", "lm_head"):
        assert np.allclose(grads_ste[k], grads_ns[k], rtol=1e-6, atol=1e-6)
    # Router W_q / W_k strictly receive the additional STE confidence gradient!
    wq_ste_delta = float(np.linalg.norm(grads_ste["s0_router_W_q"] - grads_ns["s0_router_W_q"]))
    wk_ste_delta = float(np.linalg.norm(grads_ste["s0_router_W_k"] - grads_ns["s0_router_W_k"]))
    assert wq_ste_delta > 1e-6 and wk_ste_delta > 1e-6


def test_hnet_2stage_full_check_grad() -> None:
    """Verify 2-stage recursive H-Net (69 params) full float64 central-FD check_grad and zero slab overlap."""
    cfg = hnet2_tiny_ci(seq_len=16, max_chunks_0=12, max_chunks_1=8, dtype="float32")
    m_ec = HNetModel(cfg.with_overrides(ste_mode="exact_c"))
    params = m_ec.init_params(seed=13)
    rng = np.random.default_rng(99)
    seq = rng.integers(32, 126, size=(1, cfg.seq_len + 1), dtype=np.int32)
    batch = prepare_hnet_batch_numpy(cfg, seq)

    step = m_ec.build_step(batch_size=1, dtype="float32")
    step.slab_plan.verify_no_overlap()
    rep = step.check_grad({**batch, **params}, eps=1e-5, rtol=1e-3, atol=1e-5, max_samples_per_param=5, seed=0)
    assert rep.passed, rep.explain()
    assert len(rep.entries) == len(m_ec.param_specs())
    assert max(e.max_abs_err for e in rep.entries) < 1e-6


# ---------------------------------------------------------------------------
# 6. Prefill == Byte-by-Byte Autoregressive Decode Causality Proof (1-Stage & 2-Stage)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stages", [1, 2])
def test_prefill_equals_byte_decode_causality_and_future_invariance(stages: int) -> None:
    """Mathematically prove zero future-byte leakage in both 1-stage and 2-stage H-Net."""
    if stages == 1:
        cfg = hnet1_tiny_ci(seq_len=20, max_chunks=20, dtype="float32")
    else:
        cfg = hnet2_tiny_ci(seq_len=20, max_chunks_0=20, max_chunks_1=20, dtype="float32")

    model = HNetModel(cfg)
    params = model.init_params(seed=17 + stages)
    rng = np.random.default_rng(101 + stages)
    byte_ids = rng.integers(32, 126, size=(cfg.seq_len,), dtype=np.int32)
    cos, sin = ag.rope_cos_sin(cfg.main_seq_len, cfg.main_net.head_dim, theta=cfg.main_net.rope_theta)

    # 1. Exact prefill == byte-by-byte autoregressive decode (< 1e-10 in float64)
    caus = verify_prefill_decode_causality_f64(model, params, byte_ids, cos, sin)
    assert caus["max_abs_err"] < 1e-10, f"stages={stages} causality mismatch: {caus}"
    assert caus["boundaries_match"]

    # 2. Adversarial future-byte perturbation test: mutating bytes[k:] causes 0.0 change in logits[:k]!
    cutoff = 11
    perturbed = byte_ids.copy()
    perturbed[cutoff:] = (perturbed[cutoff:] + 37) % 256
    doc = np.zeros((1, cfg.seq_len), dtype=np.int32)
    lg_orig = model.forward_ref_f64(params, byte_ids, doc, cos, sin)["logits"][0]
    lg_pert = model.forward_ref_f64(params, perturbed, doc, cos, sin)["logits"][0]
    prefix_diff = float(np.max(np.abs(lg_orig[:cutoff] - lg_pert[:cutoff])))
    suffix_diff = float(np.max(np.abs(lg_orig[cutoff:] - lg_pert[cutoff:])))
    assert prefix_diff == 0.0, f"FUTURE LEAKAGE DETECTED (stages={stages}): prefix_diff={prefix_diff}"
    assert suffix_diff > 1e-6

    # Also verify decode_sequence_ref_f64 returns exact shape
    dec_lg, infos, _st = decode_sequence_ref_f64(model, params, byte_ids, cos, sin)
    assert dec_lg.shape == (cfg.seq_len, 256)
    assert len(infos) == cfg.seq_len


# ---------------------------------------------------------------------------
# 7. Pluggable Main Network (CoreBlockProtocol — e.g., SmolLM3 3:1 RoPE:NoPE)
# ---------------------------------------------------------------------------


def test_pluggable_core_block_protocol_3to1_rope_nope() -> None:
    """Verify HNetModel accepts a custom 3:1 RoPE:NoPE CoreBlockProtocol main core cleanly."""
    cfg = hnet1_tiny_ci(seq_len=16, max_chunks=10, dtype="float32")
    smol_like_cfg = HNetTransformerConfig(
        d_model=24,
        num_layers=4,
        num_heads=2,
        num_kv_heads=2,
        head_dim=12,
        intermediate_size=48,
        no_rope_layer_interval=4,  # SmolLM3 3:1 RoPE:NoPE!
    )
    assert [smol_like_cfg.layer_uses_rope(i) for i in range(4)] == [True, True, True, False]
    custom_core = TransformerMainCore(smol_like_cfg, prefix="smol_main_")
    assert isinstance(custom_core, CoreBlockProtocol)

    model = HNetModel(cfg.with_overrides(ste_mode="exact_c"), main_core=custom_core)
    params = model.init_params(seed=29)
    lr_scales = model.param_lr_scales()
    assert lr_scales["smol_main_l3_wq"] == cfg.main_lr_multiplier

    rng = np.random.default_rng(77)
    seq = rng.integers(32, 126, size=(1, cfg.seq_len + 1), dtype=np.int32)
    batch = prepare_hnet_batch_numpy(cfg, seq)
    step = model.build_step(batch_size=1, dtype="float32")
    step.slab_plan.verify_no_overlap()
    rep = step.check_grad({**batch, **params}, eps=1e-5, rtol=1e-3, atol=1e-5, max_samples_per_param=3, seed=0)
    assert rep.passed, rep.explain()


# ---------------------------------------------------------------------------
# 8. Multi-Stage AdamW Training Convergence (BPB Drop & Boundary Viz)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stages", [1, 2])
def test_multistage_adamw_reduces_bpb_on_cpu(stages: int) -> None:
    """Verify per-stage LR/WD AdamW reduces byte-level BPB loss on CPU for 1-stage & 2-stage."""
    res = run_cpu_demo(stages=stages, steps=10, seq_len=24, lr=4e-3, seed=stages, verbose=False)
    assert res["final_bpb"] < res["initial_bpb"] - 0.1, (
        f"stages={stages} BPB did not drop enough: {res['initial_bpb']:.3f} -> {res['final_bpb']:.3f}"
    )
    assert res["final_loss"] < res["initial_loss"]
    assert set(res["boundaries"].keys()) == {"english", "python", "dna_fasta"}
    viz = format_byte_boundaries(np.frombuffer(b"hello world", dtype=np.uint8), np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]))
    assert viz == "hello| world"


def test_per_stage_lr_and_wd_scales() -> None:
    """Verify exact paper LR multipliers ([2.0, 1.0] / [3.0, 1.7, 0.9]) and 0-WD masks."""
    m1 = HNetModel(hnet1_tiny_ci())
    lr1 = m1.param_lr_scales()
    wd1 = m1.param_wd_scales()
    assert lr1["byte_embed"] == 2.0 and lr1["s0_router_W_q"] == 2.0 and lr1["main_l0_wq"] == 1.0
    assert wd1["byte_embed"] == 0.0 and wd1["lm_head"] == 0.0 and wd1["final_norm"] == 0.0
    assert wd1["s0_enc0_A_log"] == 0.0 and wd1["s0_enc0_D"] == 0.0 and wd1["s0_enc0_dt_bias"] == 0.0
    assert wd1["s0_enc0_conv_b"] == 0.0 and wd1["s0_dechunk_dechunk_norm_w"] == 0.0
    assert wd1["s0_router_W_q"] == 1.0 and wd1["main_l0_wq"] == 1.0

    m2 = HNetModel(hnet2_tiny_ci())
    lr2 = m2.param_lr_scales()
    assert lr2["s0_enc0_in_proj"] == 3.0
    assert lr2["s1_enc0_in_proj"] == 1.7
    assert lr2["main_l0_wq"] == 0.9


# ---------------------------------------------------------------------------
# 9. Presets, Exact Parameter Counts & $0.00 Trainer.plan_memory VRAM Plans
# ---------------------------------------------------------------------------


def test_all_presets_param_count_matches_specs() -> None:
    """Every preset's analytical parameter_count() matches sum(prod(shape)) of param_specs()."""
    for name in PRESETS:
        cfg = get_preset(name)
        m = HNetModel(cfg)
        specs = m.param_specs()
        spec_total = sum(int(math.prod(sh)) for sh, _dt in specs.values())
        assert spec_total == cfg.parameter_count(), f"{name}: spec={spec_total} != formula={cfg.parameter_count()}"


def test_vram_plans_rtx5070ti_b200_b300() -> None:
    """Verify $0.00 CPU Trainer.plan_memory VRAM budgets for GPU smoke, 1B, and 3B presets."""
    p_s1 = HNetModel(hnet1_gpu_smoke()).plan_vram(batch_size=1, device="rtx5070ti", optimizer="adamw")
    assert p_s1["fits"] and p_s1["cuda_graph_private_pool_bytes"] == 0

    p_s2 = HNetModel(hnet2_gpu_smoke()).plan_vram(batch_size=1, device="rtx5070ti", optimizer="adamw")
    assert p_s2["fits"]

    p_1b_16g = HNetModel(hnet1_1b_plan()).plan_vram(batch_size=1, device="rtx5070ti", optimizer="adamw_sr")
    assert p_1b_16g["fits"] and p_1b_16g["slab_savings_pct"] > 90.0

    p_3b_b200 = HNetModel(hnet2_3b_plan()).plan_vram(batch_size=1, device="b200", optimizer="adamw")
    assert p_3b_b200["fits"] and p_3b_b200["slab_savings_pct"] > 90.0

    p_3b_b300 = HNetModel(hnet2_3b_plan()).plan_vram(batch_size=1, device="b300", optimizer="adamw")
    assert p_3b_b300["fits"]


# ---------------------------------------------------------------------------
# 10. Flat Sibling-IF Async Decode Plan (CUDA 13.5 Depth <= 1)
# ---------------------------------------------------------------------------


def test_staged_if_async_decode_plans() -> None:
    """Verify 1-stage (3 stages, 1 IF) and 2-stage (5 stages, 3 sibling IFs) plans have depth == 1."""
    p1 = plan_hnet_async_decode(hnet1_gpu_smoke())
    assert len(p1.stages) == 3
    assert p1.num_conditional_stages == 1
    assert p1.num_unconditional_stages == 2
    assert p1.max_conditional_depth == 1
    assert p1.stages[1].controller_kernel == "sleek_set_cond_i32"

    p2 = plan_hnet_async_decode(hnet2_gpu_smoke())
    assert len(p2.stages) == 5
    assert p2.num_conditional_stages == 3
    assert p2.num_unconditional_stages == 2
    assert p2.max_conditional_depth == 1
    assert p2.stages[1].controller_kernel == "sleek_set_cond_i32"
    assert p2.stages[2].controller_kernel == "sleek_set_cond_and_i32"
    assert p2.stages[3].controller_kernel == "sleek_set_cond_i32"


# ---------------------------------------------------------------------------
# 11. 4-Target Blackwell PTX Preflight (0 B Spills, 0 Fence-Lint Errors)
# ---------------------------------------------------------------------------


def test_all_ptx_helpers_compile_zero_spill_all_blackwell_targets() -> None:
    """Compile every pure-PTX helper across sm_120a, sm_100f, sm_103f, sm_107f with 0 B spills."""
    rep = compile_all_hnet_ptx_helpers(BLACKWELL_TARGETS)
    assert tuple(rep.keys()) == BLACKWELL_TARGETS
    for tgt, kernels in rep.items():
        assert len(kernels) >= 24
        for kname, info in kernels.items():
            assert int(info["stack_bytes"]) == 0, f"{kname} on {tgt} spilled {info['stack_bytes']} B"


# ---------------------------------------------------------------------------
# 12. Static AST Hygiene: Zero PyTorch & Zero Private sleek._* Imports
# ---------------------------------------------------------------------------


def test_zero_torch_and_zero_private_sleek_imports() -> None:
    """AST-audit every Python file in hnet-repro/ for zero torch and zero sleek._* imports."""
    py_files = sorted(HNET_DIR.rglob("*.py"))
    assert len(py_files) >= 7
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    nm = alias.name
                    if nm == "torch" or nm.startswith("torch."):
                        violations.append(f"{path.name}: import {nm}")
                    if nm.startswith("sleek._") or "._" in nm and nm.startswith("sleek."):
                        violations.append(f"{path.name}: private import {nm}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "torch" or mod.startswith("torch."):
                    violations.append(f"{path.name}: from {mod} import ...")
                if mod.startswith("sleek.") and any(part.startswith("_") for part in mod.split(".")):
                    violations.append(f"{path.name}: private import from {mod}")
                if mod.startswith("sleek"):
                    for alias in node.names:
                        if alias.name.startswith("_"):
                            violations.append(f"{path.name}: private symbol {mod}.{alias.name}")
    assert not violations, "Import hygiene violations:\n" + "\n".join(violations)
