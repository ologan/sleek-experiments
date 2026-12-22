# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Comprehensive zero-PyTorch CPU test suite for the Smol Training Playbook experiment.

Verifies:
  1. Local reference clone of HuggingFaceTB's Smol Training Playbook is intact and grounded.
  2. Strict zero-PyTorch & public-``sleek.*``-API-only static AST audit across all files.
  3. All pure-PTX 8.8 helper kernels compile with ``0 B`` spills across ``sm_120a``, ``sm_100f``,
     and ``sm_103f`` and pass strict ``sleek_ptx`` ``fence_lint`` (including ``anti_hack=True``).
  4. Grounded preset geometries & exact analytical parameter counts (``smollm3_3b``,
     ``smol_ablation_1b``, ``smol_proxy_360m``, ``smol_proxy_135m``, ``smol_gpu_smoke``,
     ``smol_tiny_ci``).
  5. Exact ``3:1 RoPE:NoPE`` layer schedule & numerical RoPE/NoPE invariance.
  6. Intra-document ``doc_id`` masking **exact 0.0** cross-document leakage in BOTH forward
     logits and backward gradients (plus positive control showing naive packing DOES leak).
  7. WSD (``1-sqrt``, ``cosine``, ``linear``) & Cosine LR schedule boundary continuity,
     monotonicity, and mid-training checkpoint ``branch_decay``.
  8. Z-loss standalone ``custom_vjp`` finite-difference ``gradcheck`` + full SmolLM3 model
     ``gradcheck`` (with ``z_loss``, ``qk_norm``, tied & untied embeddings) & ``float64`` oracle parity.
  9. **Looped SmolLM3** ``loop_depth=2`` weight-tied preview parity, ``gradcheck``, and
     truncated BPTT (``loop_bptt_steps=1`` via ``ag.stop_gradient``) exact frozen-prefix parity.
 10. Static-slab VRAM planning (``SlabPlan.verify_no_overlap``, ``Trainer.plan_memory`` comparing
     ``adamw`` vs masterless BF16-SR ``adamw_sr``), ``PlaybookAdamW`` no-WD-on-embeddings,
     deterministic ablation suite loss decrease + JSON ledger output, and Modal ``--dry-run``.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import sleek.autograd as ag
import sleek_ptx

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from ablation_runner import run_ablation, run_ablation_suite  # noqa: E402
from config import (  # noqa: E402
    smol_ablation_1b,
    smol_gpu_smoke,
    smol_proxy_135m,
    smol_proxy_360m,
    smol_tiny_ci,
    smollm3_3b,
)
from model import (  # noqa: E402
    PlaybookAdamW,
    build_smol_step,
    init_smol_params,
    plan_smol_vram,
    smol_forward_ref_f64,
    z_loss_from_logits,
)
from ptx_helpers import (  # noqa: E402
    BLACKWELL_TARGETS,
    compile_all_ptx_helpers,
    intra_doc_ids_ref,
    rope_tables_from_pos_ref_f64,
    z_loss_bwd_ref_f64,
    z_loss_fwd_ref_f64,
)
from run_modal import estimate_cost_usd  # noqa: E402
from schedules import (  # noqa: E402
    CosineSchedule,
    IntraDocPacker,
    ThroughputTracker,
    WSDSchedule,
    make_lr_schedule,
    make_synthetic_documents,
    pack_documents,
    wsd_lr,
)

PLAYBOOK_CLONE_DIR = Path("/data/agent/sleek/src/smol-training-playbook")


# ---------------------------------------------------------------------------
# 1. Reference Clone Presence & Zero-PyTorch / Public-API Static Audit
# ---------------------------------------------------------------------------


def test_cloned_playbook_present_and_grounded() -> None:
    article = PLAYBOOK_CLONE_DIR / "app" / "src" / "content" / "article.mdx"
    assert article.is_file(), f"Missing cloned playbook at {article}"
    text = article.read_text(encoding="utf-8")
    assert len(text) > 100_000
    for marker in (
        "SmolLM3",
        "NoPE",
        "intra-document masking",
        "tie_word_embeddings",
        "Z-loss",
        "QK-norm",
        "warmup–stable–decay",
    ):
        assert marker in text, f"Expected playbook section marker {marker!r} in cloned article.mdx"


def test_zero_pytorch_and_public_sleek_apis_only() -> None:
    py_files = sorted(EXP_DIR.rglob("*.py"))
    assert len(py_files) >= 6
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root != "torch", f"Forbidden torch import in {path}: {alias.name}"
                    assert not alias.name.startswith("sleek._"), (
                        f"Forbidden private sleek._* import in {path}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".")[0]
                assert root != "torch", f"Forbidden torch import in {path}: from {mod}"
                assert not mod.startswith("sleek._"), (
                    f"Forbidden private sleek._* import in {path}: from {mod}"
                )
                if mod == "sleek":
                    for alias in node.names:
                        assert not alias.name.startswith("_"), (
                            f"Forbidden private sleek symbol in {path}: {alias.name}"
                        )


# ---------------------------------------------------------------------------
# 2. Pure-PTX 8.8 0 B Spill & Strict fence_lint Across All Blackwell Targets
# ---------------------------------------------------------------------------


@pytest.mark.compile
def test_ptx_helpers_zero_spills_and_fence_lint_across_blackwell_targets() -> None:
    records = compile_all_ptx_helpers(targets=BLACKWELL_TARGETS)
    assert len(records) == 4 * len(BLACKWELL_TARGETS)
    seen_targets = {r["target"] for r in records}
    assert seen_targets == {"sm_120a", "sm_100f", "sm_103f"}
    for rec in records:
        assert rec["stack_bytes"] == 0, rec
        assert rec["spill_stores"] == 0, rec
        assert rec["spill_loads"] == 0, rec
        assert rec["cubin_bytes"] > 0, rec
        assert rec["fence_lint_verdict"] in ("pass", "vacuous"), rec

    # Double-check standalone sleek_ptx.lint_text diagnostics are empty even under strict + anti_hack
    from ptx_helpers import (
        intra_doc_ids_ptx,
        rope_tables_from_pos_ptx,
        z_loss_bwd_logits_ptx,
        z_loss_logit_monitor_ptx,
    )

    for emitter in (
        intra_doc_ids_ptx,
        rope_tables_from_pos_ptx,
        z_loss_logit_monitor_ptx,
        z_loss_bwd_logits_ptx,
    ):
        ptx = emitter("sm_100f")
        reps = sleek_ptx.lint_text(ptx)
        assert sleek_ptx.diagnostics(reps, strict=True, anti_hack=True) == []


# ---------------------------------------------------------------------------
# 3. Config Presets & Exact 3:1 RoPE:NoPE Layer Schedule
# ---------------------------------------------------------------------------


def test_presets_match_playbook_geometries_and_param_counts() -> None:
    c3b = smollm3_3b()
    assert (c3b.hidden_size, c3b.num_hidden_layers, c3b.num_attention_heads, c3b.num_key_value_heads) == (
        2048,
        36,
        16,
        4,
    )
    assert c3b.head_dim == 128
    assert c3b.gqa_ratio == 4
    assert c3b.intermediate_size == 11008
    assert c3b.vocab_size == 128256
    assert c3b.parameter_count() == 3_075_098_624
    assert c3b.tie_word_embeddings is True
    assert c3b.use_doc_masking is True
    assert c3b.no_weight_decay_on_embeddings is True

    c1b = smol_ablation_1b()
    assert c1b.parameter_count() == 1_235_814_400
    c1b_untied = c1b.with_overrides(tie_word_embeddings=False)
    assert c1b_untied.parameter_count() - c1b.parameter_count() == 128256 * 2048

    c360 = smol_proxy_360m()
    assert c360.parameter_count() == 361_821_120
    c135 = smol_proxy_135m()
    assert c135.parameter_count() == 134_515_008

    c_gpu = smol_gpu_smoke()
    assert c_gpu.head_dim == 64 and c_gpu.gqa_ratio == 4 and c_gpu.seq_len == 256

    c_tiny = smol_tiny_ci()
    params = init_smol_params(c_tiny, seed=0)
    assert sum(p.size for p in params.values()) == c_tiny.parameter_count()


def test_exact_3_to_1_rope_nope_schedule_and_numerical_effect() -> None:
    c3b = smollm3_3b()
    sched36 = c3b.rope_schedule()
    assert len(sched36) == 36
    assert sched36 == (True, True, True, False) * 9
    assert sum(sched36) == 27  # 27 RoPE layers
    nope_indices = [i for i, uses_rope in enumerate(sched36) if not uses_rope]
    assert nope_indices == [3, 7, 11, 15, 19, 23, 27, 31, 35]

    c_full = c3b.with_overrides(no_rope_layer_interval=0)
    assert all(c_full.rope_schedule())

    # Numerical proof: pure-NoPE layer is invariant to RoPE rotation; RoPE layer depends on it
    base = smol_tiny_ci().with_overrides(num_hidden_layers=1, seq_len=8)
    cfg_nope = base.with_overrides(no_rope_layer_interval=1)
    cfg_rope = base.with_overrides(no_rope_layer_interval=0)
    assert cfg_nope.rope_schedule() == (False,)
    assert cfg_rope.rope_schedule() == (True,)

    params = init_smol_params(cfg_rope, seed=11)
    inp = np.array([[3, 5, 7, 9, 11, 13, 15, 17]], dtype=np.int32)
    pos_a = np.arange(8, dtype=np.int32)[None, :]
    pos_b = np.array([[0, 5, 10, 15, 20, 25, 30, 35]], dtype=np.int32)
    cos_a, sin_a = rope_tables_from_pos_ref_f64(pos_a, cfg_rope.head_dim, theta=cfg_rope.rope_theta)
    cos_b, sin_b = rope_tables_from_pos_ref_f64(pos_b, cfg_rope.head_dim, theta=cfg_rope.rope_theta)

    out_nope_a = smol_forward_ref_f64(cfg_nope, params, inp, rope_cos=cos_a, rope_sin=sin_a)["logits"]
    out_nope_b = smol_forward_ref_f64(cfg_nope, params, inp, rope_cos=cos_b, rope_sin=sin_b)["logits"]
    assert np.array_equal(out_nope_a, out_nope_b), "NoPE layer must be bit-identically invariant to RoPE"

    out_rope_a = smol_forward_ref_f64(cfg_rope, params, inp, rope_cos=cos_a, rope_sin=sin_a)["logits"]
    out_rope_b = smol_forward_ref_f64(cfg_rope, params, inp, rope_cos=cos_b, rope_sin=sin_b)["logits"]
    assert float(np.max(np.abs(out_rope_a - out_rope_b))) > 1e-4, "RoPE layer must depend on positions"


# ---------------------------------------------------------------------------
# 4. Intra-Document Masking: Exact 0.0 Cross-Document Leakage (Logits & Grads)
# ---------------------------------------------------------------------------


def test_doc_id_zero_cross_document_leakage_forward_and_backward() -> None:
    cfg = smol_tiny_ci().with_overrides(seq_len=16, use_doc_masking=True)
    params = init_smol_params(cfg, seed=13)
    eos = cfg.eos_token_id

    # Construct two distinct documents packed into one T=16 sequence:
    # Doc A occupies positions [0..7] (7 content tokens + EOS at index 7)
    # Doc B occupies positions [8..15] (7 content tokens + EOS at index 15)
    doc_a_orig = [4, 6, 8, 10, 12, 14, 16]
    doc_b_orig = [20, 22, 24, 26, 28, 30, 32]
    doc_a_mut = [41, 43, 45, 47, 49, 51, 53]
    doc_b_mut = [55, 57, 59, 61, 63, 35, 37]

    def _pack(da: list[int], db: list[int], *, use_doc_masking: bool):
        return pack_documents(
            [da, db, [5]],
            batch_size=1,
            seq_len=16,
            eos_token_id=eos,
            head_dim=cfg.head_dim,
            num_heads=cfg.num_attention_heads,
            rope_theta=cfg.rope_theta,
            use_doc_masking=use_doc_masking,
            mask_cross_doc_targets=True,
        )

    b_orig = _pack(doc_a_orig, doc_b_orig, use_doc_masking=True)
    b_mut_b = _pack(doc_a_orig, doc_b_mut, use_doc_masking=True)
    b_mut_a = _pack(doc_a_mut, doc_b_orig, use_doc_masking=True)

    # Verify doc_ids and pos_ids reset exactness & match PTX reference oracle
    ref_doc, ref_pos = intra_doc_ids_ref(b_orig.input_ids, eos)
    assert np.array_equal(b_orig.doc_ids, ref_doc)
    assert np.array_equal(b_orig.pos_ids, ref_pos)
    assert b_orig.doc_ids[0].tolist() == [0] * 8 + [1] * 8
    assert b_orig.pos_ids[0].tolist() == list(range(8)) + list(range(8))
    assert b_orig.target_ids[0, 7] == -100  # cross-doc transition masked out

    # --- Direction 1: Mutate Doc B -> Doc A logits AND Doc-A-only loss & gradients MUST change by exact 0.0 ---
    o_orig = smol_forward_ref_f64(
        cfg, params, b_orig.input_ids, doc_ids=b_orig.doc_ids, rope_cos=b_orig.rope_cos, rope_sin=b_orig.rope_sin
    )["logits"]
    o_mut_b = smol_forward_ref_f64(
        cfg, params, b_mut_b.input_ids, doc_ids=b_mut_b.doc_ids, rope_cos=b_mut_b.rope_cos, rope_sin=b_mut_b.rope_sin
    )["logits"]
    assert float(np.max(np.abs(o_orig[:, :8, :] - o_mut_b[:, :8, :]))) == 0.0

    # Autograd backward check with targets masked strictly to Doc A (Doc B targets = -100)
    step = build_smol_step(cfg, batch_size=1, block_mask=b_orig.block_mask)
    tgt_doc_a_only = b_orig.target_ids.copy()
    tgt_doc_a_only[:, 8:] = -100

    in1 = {**params, **b_orig.as_autograd_inputs(), "target_ids": tgt_doc_a_only.reshape(-1)}
    in2 = {**params, **b_mut_b.as_autograd_inputs(), "target_ids": tgt_doc_a_only.reshape(-1)}
    loss1, g1 = step.run_numpy(in1)
    loss2, g2 = step.run_numpy(in2)
    assert loss1 == loss2, f"Doc B mutation leaked into Doc A loss: {loss1} vs {loss2}"
    for pname in params:
        assert float(np.max(np.abs(g1[pname] - g2[pname]))) == 0.0, f"Doc B leaked into grad[{pname}]"

    # --- Direction 2: Mutate Doc A -> Doc B logits AND Doc-B-only loss & gradients MUST change by exact 0.0 ---
    o_mut_a = smol_forward_ref_f64(
        cfg, params, b_mut_a.input_ids, doc_ids=b_mut_a.doc_ids, rope_cos=b_mut_a.rope_cos, rope_sin=b_mut_a.rope_sin
    )["logits"]
    assert float(np.max(np.abs(o_orig[:, 8:, :] - o_mut_a[:, 8:, :]))) == 0.0

    tgt_doc_b_only = b_orig.target_ids.copy()
    tgt_doc_b_only[:, :8] = -100
    in3 = {**params, **b_orig.as_autograd_inputs(), "target_ids": tgt_doc_b_only.reshape(-1)}
    in4 = {**params, **b_mut_a.as_autograd_inputs(), "target_ids": tgt_doc_b_only.reshape(-1)}
    loss3, g3 = step.run_numpy(in3)
    loss4, g4 = step.run_numpy(in4)
    assert loss3 == loss4, f"Doc A mutation leaked into Doc B loss: {loss3} vs {loss4}"
    for pname in params:
        assert float(np.max(np.abs(g3[pname] - g4[pname]))) == 0.0, f"Doc A leaked into grad[{pname}]"

    # --- Positive control: WITHOUT doc_id masking (naive packing), mutating Doc A DOES leak into Doc B! ---
    cfg_naive = cfg.with_overrides(use_doc_masking=False)
    bn_orig = _pack(doc_a_orig, doc_b_orig, use_doc_masking=False)
    bn_mut_a = _pack(doc_a_mut, doc_b_orig, use_doc_masking=False)
    on_orig = smol_forward_ref_f64(
        cfg_naive, params, bn_orig.input_ids, doc_ids=None, rope_cos=bn_orig.rope_cos, rope_sin=bn_orig.rope_sin
    )["logits"]
    on_mut_a = smol_forward_ref_f64(
        cfg_naive, params, bn_mut_a.input_ids, doc_ids=None, rope_cos=bn_mut_a.rope_cos, rope_sin=bn_mut_a.rope_sin
    )["logits"]
    assert float(np.max(np.abs(on_orig[:, 8:, :] - on_mut_a[:, 8:, :]))) > 1e-4


# ---------------------------------------------------------------------------
# 5. WSD & Cosine LR Schedule Boundary Continuity + Mid-Training Branching
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("decay_style", ("1-sqrt", "cosine", "linear"))
def test_wsd_schedule_boundary_continuity_and_branching(decay_style: str) -> None:
    sched = WSDSchedule(
        peak_lr=2e-4,
        min_lr=1e-5,
        warmup_steps=100,
        stable_steps=700,
        decay_steps=200,
        decay_style=decay_style,
    )
    assert sched.decay_start_step == 800
    assert sched.total_steps == 1000

    # Exact endpoints
    assert sched(0) == pytest.approx(0.0, abs=1e-15)
    assert sched(100) == pytest.approx(2e-4, rel=1e-12)
    assert sched(800) == pytest.approx(2e-4, rel=1e-12)
    assert sched(1000) == pytest.approx(1e-5, rel=1e-12)
    assert sched(1500) == pytest.approx(1e-5, rel=1e-12)

    # Left/right boundary continuity at warmup->stable, stable->decay, decay->post_decay
    eps = 1e-7
    assert abs(sched(100 - eps) - sched(100 + eps)) < 1e-9
    # 1-sqrt has vertical tangent at u=0 (sqrt(eps/200) ~ 2e-5), so test tighter eps_u = 1e-14
    eps_decay = 1e-12
    assert abs(sched(800 - eps_decay) - sched(800 + eps_decay)) < 1e-7
    assert abs(sched(1000 - eps) - sched(1000 + eps)) < 1e-9

    # Monotonic warmup, constant stable plateau, monotonic decay
    warm_vals = [sched(s) for s in range(0, 101)]
    assert all(warm_vals[i] < warm_vals[i + 1] for i in range(len(warm_vals) - 1))
    stable_vals = [sched(s) for s in range(100, 801, 50)]
    assert all(v == pytest.approx(2e-4, rel=1e-15) for v in stable_vals)
    decay_vals = [sched(s) for s in range(800, 1001, 5)]
    assert all(decay_vals[i] > decay_vals[i + 1] for i in range(len(decay_vals) - 1))

    # Mid-training checkpoint branching at step 500 with 100-step annealing cooldown
    branch = sched.branch_decay(branch_step=500, decay_steps=100, min_lr=0.0)
    assert branch(500) == pytest.approx(2e-4, rel=1e-12)
    assert branch(550) < 2e-4 and branch(550) > 0.0
    assert branch(600) == pytest.approx(0.0, abs=1e-15)

    # Direct wsd_lr helper matches WSDSchedule
    assert wsd_lr(
        900, peak_lr=2e-4, min_lr=1e-5, warmup_steps=100, stable_steps=700, decay_steps=200, decay_style=decay_style
    ) == pytest.approx(sched(900), rel=1e-15)


def test_cosine_schedule_and_factory() -> None:
    cs = CosineSchedule(peak_lr=5e-4, min_lr=5e-5, warmup_steps=50, total_steps=500)
    assert cs(0) == pytest.approx(0.0, abs=1e-15)
    assert cs(50) == pytest.approx(5e-4, rel=1e-12)
    assert cs(500) == pytest.approx(5e-5, rel=1e-12)
    assert cs.phase(10) == "warmup" and cs.phase(200) == "decay" and cs.phase(500) == "post_decay"

    s_wsd = make_lr_schedule(smollm3_3b())
    assert isinstance(s_wsd, WSDSchedule)
    s_cos = make_lr_schedule(smollm3_3b().with_overrides(lr_schedule="cosine"))
    assert isinstance(s_cos, CosineSchedule)


# ---------------------------------------------------------------------------
# 6. Z-Loss Finite-Difference gradcheck + Full SmolLM3 Oracle & gradcheck
# ---------------------------------------------------------------------------


def test_z_loss_custom_vjp_finite_difference_gradcheck() -> None:
    m, v = 6, 12
    z_coeff = 0.05

    def _loss(logits, targets):
        return z_loss_from_logits(logits, targets, z_loss_coeff=z_coeff, ignore_index=-100)

    step = ag.value_and_grad(
        _loss,
        specs={"logits": ((m, v), "float32"), "targets": ((m,), "int32")},
        argnums=(0,),
    )
    rng = np.random.default_rng(123)
    logits_np = (rng.normal(size=(m, v)) * 1.5).astype(np.float32)
    targets_np = np.array([1, 4, -100, 7, 2, -100], dtype=np.int32)

    loss_val, grads = step.run_numpy({"logits": logits_np, "targets": targets_np})
    ref_fwd = z_loss_fwd_ref_f64(logits_np, targets_np, z_loss_coeff=z_coeff, ignore_index=-100)
    ref_bwd = z_loss_bwd_ref_f64(logits_np, targets_np, 1.0, z_loss_coeff=z_coeff, ignore_index=-100)

    assert abs(loss_val - ref_fwd["mean_z_loss"]) < 1e-6
    np.testing.assert_allclose(grads["logits"], ref_bwd, rtol=1e-5, atol=1e-6)
    # Masked ignore_index rows must have exact zero gradient
    assert np.all(grads["logits"][2] == 0.0)
    assert np.all(grads["logits"][5] == 0.0)

    # Full finite-difference gradcheck over every coordinate
    report = step.check_grad(
        {"logits": logits_np, "targets": targets_np},
        eps=1e-4,
        rtol=1e-3,
        atol=1e-5,
        max_samples_per_param=m * v,
    )
    assert report.passed, report.explain()


@pytest.mark.parametrize(
    "overrides",
    (
        {"z_loss_coeff": 1e-3, "qk_norm": False, "tie_word_embeddings": True},
        {"z_loss_coeff": 5e-3, "qk_norm": True, "tie_word_embeddings": False},
    ),
)
def test_full_smollm3_oracle_parity_and_gradcheck(overrides: dict) -> None:
    cfg = smol_tiny_ci().with_overrides(seq_len=8, **overrides)
    params = init_smol_params(cfg, seed=21)
    docs = make_synthetic_documents(
        vocab_size=cfg.vocab_size, num_docs=8, min_len=3, max_len=5, eos_token_id=cfg.eos_token_id, seed=21
    )
    batch = pack_documents(
        docs,
        batch_size=2,
        seq_len=cfg.seq_len,
        eos_token_id=cfg.eos_token_id,
        head_dim=cfg.head_dim,
        num_heads=cfg.num_attention_heads,
        rope_theta=cfg.rope_theta,
        use_doc_masking=True,
    )
    step = build_smol_step(cfg, batch_size=2, block_mask=batch.block_mask)
    inputs = {**params, **batch.as_autograd_inputs()}
    loss_ag, _grads = step.run_numpy(inputs)
    oracle = smol_forward_ref_f64(
        cfg,
        params,
        batch.input_ids,
        target_ids=batch.target_ids,
        doc_ids=batch.doc_ids,
        rope_cos=batch.rope_cos,
        rope_sin=batch.rope_sin,
    )
    assert abs(loss_ag - oracle["loss"]) < 1e-5
    step.slab_plan.verify_no_overlap()

    rep = step.check_grad(inputs, eps=1e-4, rtol=2e-3, atol=1e-4, max_samples_per_param=6, seed=0)
    assert rep.passed, rep.explain()


# ---------------------------------------------------------------------------
# 7. Looped SmolLM3 Preview: loop_depth=2 Weight-Tied Parity & Truncated BPTT
# ---------------------------------------------------------------------------


def test_looped_smollm3_depth2_weight_tied_parity_and_tbptt() -> None:
    base_cfg = smol_tiny_ci().with_overrides(seq_len=8)
    loop_cfg = base_cfg.with_overrides(loop_depth=2, loop_core_layers=4)

    # Identical unique parameter count, 2x effective depth, exact 3:1 RoPE:NoPE preserved!
    assert loop_cfg.parameter_count() == base_cfg.parameter_count()
    assert loop_cfg.effective_depth == 8
    assert loop_cfg.execution_layer_indices() == (0, 1, 2, 3, 0, 1, 2, 3)
    assert loop_cfg.effective_rope_schedule() == (True, True, True, False, True, True, True, False)

    params = init_smol_params(loop_cfg, seed=31)
    docs = make_synthetic_documents(
        vocab_size=loop_cfg.vocab_size, num_docs=8, min_len=3, max_len=5, eos_token_id=loop_cfg.eos_token_id, seed=31
    )
    batch = pack_documents(
        docs,
        batch_size=2,
        seq_len=loop_cfg.seq_len,
        eos_token_id=loop_cfg.eos_token_id,
        head_dim=loop_cfg.head_dim,
        num_heads=loop_cfg.num_attention_heads,
        rope_theta=loop_cfg.rope_theta,
        use_doc_masking=True,
    )
    step = build_smol_step(loop_cfg, batch_size=2, block_mask=batch.block_mask)
    inputs = {**params, **batch.as_autograd_inputs()}
    loss_ag, grads_full = step.run_numpy(inputs)
    oracle = smol_forward_ref_f64(
        loop_cfg,
        params,
        batch.input_ids,
        target_ids=batch.target_ids,
        doc_ids=batch.doc_ids,
        rope_cos=batch.rope_cos,
        rope_sin=batch.rope_sin,
    )
    assert abs(loss_ag - oracle["loss"]) < 1e-5
    rep = step.check_grad(inputs, eps=1e-4, rtol=2e-3, atol=1e-4, max_samples_per_param=6, seed=1)
    assert rep.passed, rep.explain()

    # Truncated BPTT (loop_depth=2, loop_bptt_steps=1): forward loss matches exact full loop_depth=2,
    # while gradients stop after loop 0 (so embed_weight receives LM-head grad only, NOT input-embed grad!)
    tbptt_cfg = loop_cfg.with_overrides(loop_bptt_steps=1, tie_word_embeddings=False)
    params_u = init_smol_params(tbptt_cfg, seed=31)
    step_tbptt = build_smol_step(tbptt_cfg, batch_size=2, block_mask=batch.block_mask)
    inputs_u = {**params_u, **batch.as_autograd_inputs()}
    loss_tbptt, grads_tbptt = step_tbptt.run_numpy(inputs_u)
    oracle_u = smol_forward_ref_f64(
        tbptt_cfg,
        params_u,
        batch.input_ids,
        target_ids=batch.target_ids,
        doc_ids=batch.doc_ids,
        rope_cos=batch.rope_cos,
        rope_sin=batch.rope_sin,
    )
    assert abs(loss_tbptt - oracle_u["loss"]) < 1e-5
    # With untied embeddings and stop_gradient after loop 0, input embed_weight is detached -> exact 0 grad!
    assert float(np.max(np.abs(grads_tbptt["embed_weight"]))) == 0.0
    # While core layers and lm_head_weight receive live non-zero gradients from loop 1!
    assert float(np.max(np.abs(grads_tbptt["lm_head_weight"]))) > 1e-5
    assert float(np.max(np.abs(grads_tbptt["l0_wq"]))) > 1e-6
    assert grads_full["l0_wq"].shape == grads_tbptt["l0_wq"].shape


# ---------------------------------------------------------------------------
# 8. Static-Slab VRAM Planning, PlaybookAdamW, Ablation Suite & Modal Dry-Run
# ---------------------------------------------------------------------------


def test_vram_planning_and_playbook_adamw_no_wd_embeddings() -> None:
    p_fp32 = plan_smol_vram(smollm3_3b(), batch_size=1, device="b200", dtype="bfloat16", optimizer_mode="adamw")
    p_sr = plan_smol_vram(smollm3_3b(), batch_size=1, device="b200", dtype="bfloat16", optimizer_mode="adamw_sr")
    assert p_fp32["cuda_graph_private_pool_bytes"] == 0
    assert p_fp32["slab_savings_pct"] > 70.0
    assert p_sr["optimizer_state_bytes"] < p_fp32["optimizer_state_bytes"]
    # Masterless BF16-SR saves 4 bytes/param (~12.30 GB on 3.075B SmolLM3-3B!)
    saved_gb = (p_fp32["total_accounted_bytes"] - p_sr["total_accounted_bytes"]) / 1e9
    assert saved_gb > 12.0

    # Verify PlaybookAdamW separates embeddings & norms into zero-WD group
    cfg = smol_tiny_ci()
    params = init_smol_params(cfg, seed=0)
    opt = PlaybookAdamW(params, lr=1e-3, weight_decay=0.1, no_wd_embeddings=True)
    assert "embed_weight" in opt.no_decay_param_names
    assert "final_norm" in opt.no_decay_param_names
    assert "l0_wq" in opt.decay_param_names
    assert "embed_weight" not in opt.decay_param_names


def test_ablation_suite_loss_decrease_determinism_and_ledger(tmp_path: Path) -> None:
    ledger_file = tmp_path / "ablation_ledger.json"
    variants = (
        "baseline_smollm3",
        "full_rope",
        "naive_pack",
        "cosine_lr",
        "untied_embeddings",
        "z_loss_1e4",
        "looped_depth2",
    )
    ledger = run_ablation_suite(
        "smol_tiny_ci",
        variants=variants,
        batch_size=2,
        steps=14,
        seed=42,
        backend="cpu",
        ledger_path=ledger_file,
    )
    assert ledger_file.is_file()
    loaded = json.loads(ledger_file.read_text(encoding="utf-8"))
    assert loaded == ledger
    assert loaded["schema"] == "smol-training-playbook-ablation-v1"
    assert len(loaded["variants"]) == len(variants)

    by_name = {r["variant"]: r for r in loaded["variants"]}
    for name in variants:
        r = by_name[name]
        assert np.isfinite(r["initial_loss"]) and np.isfinite(r["final_loss"])
        assert r["final_loss"] < r["initial_loss"], (
            f"Ablation {name!r} failed to decrease loss: {r['initial_loss']:.4f} -> {r['final_loss']:.4f}"
        )
        assert r["vram_plan"]["slab_savings_pct"] > 50.0

    # Verify Playbook 1-variable-at-a-time diffs are accurately tracked
    assert by_name["baseline_smollm3"]["diff_from_baseline"] == {}
    assert set(by_name["full_rope"]["diff_from_baseline"].keys()) == {"no_rope_layer_interval"}
    assert set(by_name["naive_pack"]["diff_from_baseline"].keys()) == {"use_doc_masking"}
    assert set(by_name["cosine_lr"]["diff_from_baseline"].keys()) == {"lr_schedule"}
    assert set(by_name["untied_embeddings"]["diff_from_baseline"].keys()) == {"tie_word_embeddings"}
    assert set(by_name["z_loss_1e4"]["diff_from_baseline"].keys()) == {"z_loss_coeff"}
    assert set(by_name["looped_depth2"]["diff_from_baseline"].keys()) == {"loop_depth"}

    # Exact bit-reproducible determinism across identical seeds
    repeat = run_ablation("baseline_smollm3", smol_tiny_ci(), batch_size=2, steps=14, seed=42, backend="cpu")
    assert repeat["loss_history"] == by_name["baseline_smollm3"]["loss_history"]

    # Packer & ThroughputTracker & Modal cost estimate sanity
    docs = make_synthetic_documents(vocab_size=64, num_docs=16, min_len=4, max_len=8, eos_token_id=2, seed=9)
    packer = IntraDocPacker(docs, smol_tiny_ci(), batch_size=2, seed=9)
    b0 = packer.next_batch()
    assert b0.input_ids.shape == (2, 16) and b0.num_valid_targets > 0

    tracker = ThroughputTracker(smollm3_3b(), tokens_per_step=4096, gpu_name="B200")
    m = tracker.record_step(0.05)
    assert m["tokens_per_sec"] > 0 and m["mfu_pct"] > 0

    est = estimate_cost_usd(["B200", "B300"], steps=30)
    assert 0.0 < est["total_est_usd"] < 0.50
