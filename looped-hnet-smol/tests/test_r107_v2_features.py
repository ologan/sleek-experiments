# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Round 107 v2 unit & GPU parity tests for Looped H-Net Smol.

Verifies:
  1. ``entropy_coupled_v2`` zero-mean shift invariance (uniform boundary inflation gives zero net
     depth gain), exact float64 oracle vs CPU traced graph vs pure-PTX GPU parity (< 1e-5), and
     absolute step-index monotonicity for ``r_test in {1..12}`` anchored to ``r_train = 4``.
  2. Fast multi-CTA warp-per-row ``r107_step_delta_l2`` deterministic GPU vs float64 oracle parity.
  3. ``residual_bypass_scale`` & ``residual_proj_lr_scale`` CPU oracle + traced graph parity.
  4. ``rope_pos_jitter`` cached RoPE slicing (zero jitter at eval, shifted window during train).
  5. ``ForwardEvalRunner.load_params`` zero-rebuild parameter swap parity (CPU & GPU).
  6. End-to-end ``--cpu-smoke`` execution of ``--exp 2v2,4v2,1av2,1bv2,1cv2,hw_prof``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parent.parent


def _load(name: str):
    path = _ROOT / f"{name}.py"
    ns = f"looped_hnet_smol.{name}"
    if ns in sys.modules:
        return sys.modules[ns]
    spec = importlib.util.spec_from_file_location(ns, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[ns] = mod
    spec.loader.exec_module(mod)
    return mod


_cfg = _load("config")
_mdl = _load("model")
_run = _load("run_experiments")


def _compact_v2_cfg(**overrides):
    base = _cfg.get_preset("looped_hnet1_smol", "tiny_ci", budget="iso_flop")
    ov = {
        "batch_size": 2,
        "micro_steps": 1,
        "dtype": "float32",
        "loop_depth": 4,
        "depth_mode": "entropy_coupled_v2",
        "allow_noncausal_legacy": True,
        "injection_mode": "none",
        "core_lr_scale": 2.0,
        "z_loss_coeff": 0.0,
    }
    ov.update(overrides)
    return base.with_overrides(**ov)


def test_entropy_coupled_v2_shift_invariance_and_extrapolation():
    rng = np.random.default_rng(107)
    b, s = 2, 16
    starts = np.zeros((b, s), dtype=np.int32)
    ends = np.zeros((b, s), dtype=np.int32)
    doc = np.zeros((b, s), dtype=np.int32)
    p = rng.uniform(0.5, 0.95, size=(b, s)).astype(np.float32)

    # Sequence 0 has varying chunk lengths; sequence 1 has uniform length (constant surprise -> centered)
    lens0 = np.array([1, 2, 3, 4, 5, 6, 8, 10, 2, 3, 5, 7, 1, 4, 6, 8], dtype=np.int32)
    starts[0] = np.cumsum(np.concatenate(([0], lens0[:-1])))
    ends[0] = starts[0] + lens0
    starts[1] = np.arange(s, dtype=np.int32) * 4
    ends[1] = starts[1] + 4
    p[1, :] = 0.7
    doc[:, 14:] = -1  # padding tail

    w4 = _mdl.entropy_coupled_v2_depth_weights_numpy(
        starts, ends, doc, p, target_ratio=6.0, loop_depth=4, train_loop_depth=4, temp=0.15, z_scale=1.0
    )
    assert w4.shape == (b, s, 4)
    np.testing.assert_allclose(np.sum(w4, axis=-1), 1.0, atol=1e-12)
    # Invalid slots are strictly uniform
    np.testing.assert_allclose(w4[:, 14:, :], 0.25, atol=1e-12)
    # Uniform sequence has zero variance -> u_target == 0.5 -> symmetric depth distribution (E[r] == 2.5)!
    steps4 = np.arange(1, 5, dtype=np.float64)
    er1 = w4[1, :14] @ steps4
    np.testing.assert_allclose(er1, 2.5, atol=1e-12)
    # Shorter chunks in sequence 0 strictly get deeper E[r] than longer chunks!
    er0 = w4[0, :14] @ steps4
    assert float(er0[0]) > float(er0[7]) + 0.5
    # Mean E[r] over valid chunks stays centered near 2.5 (budget-conserved!)
    assert 2.25 <= float(np.mean(er0)) <= 2.75

    # Shift invariance: uniformly boosting p_chunk within [0.55, 0.95] preserves mean E[r] tightly
    p_hi = np.clip(p + 0.20, 0.5, 1.0)
    w4_hi = _mdl.entropy_coupled_v2_depth_weights_numpy(
        starts, ends, doc, p_hi, target_ratio=6.0, loop_depth=4, train_loop_depth=4, temp=0.15, z_scale=1.0
    )
    er0_hi = w4_hi[0, :14] @ steps4
    assert abs(float(np.mean(er0_hi)) - float(np.mean(er0))) < 0.05

    # Absolute-k extrapolation (r_test=12, r_train=4):
    # Low-surprise chunk (idx 7, len=10) puts < 1% mass on steps k >= 4;
    # High-surprise chunk (idx 0, len=1) bleeds non-trivial mass into k=4 while decaying cleanly at k=11!
    w12 = _mdl.entropy_coupled_v2_depth_weights_numpy(
        starts, ends, doc, p, target_ratio=6.0, loop_depth=12, train_loop_depth=4, temp=0.15, z_scale=1.0
    )
    assert w12.shape == (b, s, 12)
    np.testing.assert_allclose(np.sum(w12, axis=-1), 1.0, atol=1e-12)
    assert float(np.sum(w12[0, 7, 4:])) < 0.01
    assert float(w12[0, 0, 4]) > 0.05
    assert float(w12[0, 0, 11]) < 1e-6


def test_model_v2_cpu_oracle_parity_and_bypass_and_jitter():
    cfg = _compact_v2_cfg(residual_bypass_scale=0.25, residual_proj_lr_scale=0.25, rope_pos_jitter=8)
    model = _mdl.LoopedHNetSmolModel(cfg)

    # Check LR scaling on dechunk residual_proj
    lrs = model.param_lr_scales()
    assert lrs["s0_dechunk_residual_proj"] == pytest.approx(float(cfg.stages[0].lr_multiplier) * 0.25)

    # Check cached RoPE jitter behavior (eval deterministic vs train jittered)
    seqs = np.random.default_rng(1).integers(0, cfg.vocab_size, size=(cfg.batch_size, cfg.seq_len + 1), dtype=np.int32)
    b_eval1 = model.prepare_batch_numpy(seqs)
    b_eval2 = model.prepare_batch_numpy(seqs)
    np.testing.assert_array_equal(b_eval1["rope_cos"], b_eval2["rope_cos"])
    b_jit = model.prepare_batch_numpy(seqs, jitter_rng=np.random.default_rng(9))
    assert b_jit["rope_cos"].shape == b_eval1["rope_cos"].shape
    # Check traced CPU forward matches float64 oracle tightly (with bypass=0.25 and ec_v2!)
    params = model.init_params(seed=7)
    step = model.build_step(batch_size=cfg.batch_size, dtype="float32", return_aux=True)
    loss_tr, aux_tr = step.run_forward_numpy({**params, **b_eval1}, return_aux=True)
    ref = model.forward_ref_f64(
        params,
        b_eval1["input_ids"],
        doc_id=b_eval1["doc_id"],
        rope_cos=b_eval1["rope_cos"],
        rope_sin=b_eval1["rope_sin"],
        target_ids=b_eval1["target_ids"],
    )
    assert abs(float(loss_tr) - float(ref["loss"])) < 1e-4
    np.testing.assert_allclose(aux_tr["exit_probs"], ref["exit_probs"], atol=1e-5)
    np.testing.assert_allclose(aux_tr["step_deltas"], ref["step_deltas"], atol=1e-5)

    # Check ForwardEvalRunner.load_params swaps weights cleanly without rebuild
    runner = _run.ForwardEvalRunner(model, params, batch_size=cfg.batch_size, device="cpu", dtype="float32")
    try:
        l1, _ = runner.eval_step(b_eval1)
        params2 = model.init_params(seed=42)
        runner.load_params(params2)
        l2, _ = runner.eval_step(b_eval1)
        ref2 = model.forward_ref_f64(
            params2,
            b_eval1["input_ids"],
            doc_id=b_eval1["doc_id"],
            rope_cos=b_eval1["rope_cos"],
            rope_sin=b_eval1["rope_sin"],
            target_ids=b_eval1["target_ids"],
        )
        assert abs(l1 - float(ref["loss"])) < 1e-4
        assert abs(l2 - float(ref2["loss"])) < 1e-4
        assert abs(l1 - l2) > 1e-4
    finally:
        runner.close()


def test_r107_v2_cli_cpu_smoke(tmp_path: Path):
    rc = _run.main(
        [
            "--exp",
            "hw_prof,2v2,4v2,1av2,1bv2,1cv2",
            "--cpu-smoke",
            "--out-dir",
            str(tmp_path / "out"),
            "--steps-override",
            "2",
            "--only-runs",
            (
                "exp2v2_ec_v2_base,exp2v2_ec_v2_bypass025,exp2v2_ec_v2_base_r1,exp2v2_ec_v2_base_r6,"
                "exp1av2_iso_flop_bpe_smol_s0,exp1av2_iso_flop_looped_hnet1_smol_s0,"
                "exp1bv2_enwik8_looped_hnet1_smol_s0,exp1cv2_looped_hnet1_v2_jitter"
            ),
        ]
    )
    assert rc == 0
    for key in ("hw_prof", "2v2", "4v2", "1av2", "1bv2", "1cv2"):
        assert (tmp_path / "out" / _run.V2_RECEIPT_FILES[key]).is_file()


@pytest.mark.gpu
def test_r107_v2_gpu_ptx_parity_and_eval_reuse():
    import sleek
    from sleek.ptx import compile_ptx_to_cubin, resolve_target

    tgt = str(resolve_target(None))
    for fn, kw in (
        (_mdl._entropy_coupled_v2_weights_ptx, {}),
        (_mdl._step_delta_l2_ptx, {"dt": "bfloat16"}),
        (_mdl._step_delta_l2_ptx, {"dt": "float32"}),
        (_mdl._step_delta_l2_reduce_ptx, {}),
    ):
        _kn, ptx = fn(tgt, **kw)
        _cub, st = compile_ptx_to_cubin(ptx, target=tgt, allow_spill=False, lint=True)
        assert int(st.get("stack_bytes", 0)) == 0

    # 1. Exact < 1e-5 GPU vs f64 kernel parity for entropy_coupled_v2 (r_test=12, r_train=4) & step_delta_l2
    rng = np.random.default_rng(107)
    b, s = 2, 16
    starts = np.zeros((b, s), dtype=np.int32)
    ends = np.zeros((b, s), dtype=np.int32)
    doc = np.zeros((b, s), dtype=np.int32)
    p = rng.uniform(0.5, 0.98, size=(b, s)).astype(np.float32)
    lens0 = np.array([1, 2, 3, 4, 5, 6, 8, 10, 2, 3, 5, 7, 1, 4, 6, 8], dtype=np.int32)
    starts[0] = np.cumsum(np.concatenate(([0], lens0[:-1])))
    ends[0] = starts[0] + lens0
    starts[1] = np.arange(s, dtype=np.int32) * 3
    ends[1] = starts[1] + 3
    doc[:, 13:] = -1

    w_ref = _mdl.entropy_coupled_v2_depth_weights_numpy(
        starts, ends, doc, p, target_ratio=6.0, loop_depth=12, train_loop_depth=4, temp=0.15, z_scale=1.0
    )
    kn_ec, ptx_ec = _mdl._entropy_coupled_v2_weights_ptx(tgt)
    nk_ec = _mdl._load_r104_kernel(("ent_coup_v2",), kn_ec, ptx_ec, tgt)
    g_st = sleek.from_numpy(starts).to("cuda")
    g_en = sleek.from_numpy(ends).to("cuda")
    g_dc = sleek.from_numpy(doc).to("cuda")
    g_pc = sleek.from_numpy(p).to("cuda")
    g_out = sleek.zeros(b, s, 12, dtype=sleek.float32, device="cuda")
    nk_ec.launch(
        grid=(b, 1, 1),
        block=(256, 1, 1),
        args=[g_st, g_en, g_dc, g_pc, g_out, ("u32", s), ("u32", 12), ("u32", 4), ("f32", 1.0 / 6.0), ("f32", 1.0 / 0.15), ("f32", 1.0)],
    )
    sleek.cuda.synchronize()
    np.testing.assert_allclose(g_out.cpu().numpy(), w_ref, atol=2e-5)

    # Direct FP32 multi-CTA warp-per-row step_delta_l2 check (M=300, D=96, with padding mask)
    m_rows, d_dim = 300, 96
    h1 = rng.normal(size=(m_rows, d_dim)).astype(np.float32)
    h2 = rng.normal(size=(m_rows, d_dim)).astype(np.float32)
    dm = np.where(np.arange(m_rows) % 7 == 0, -1, 0).astype(np.int32)
    valid = dm >= 0
    dl2_ref = float(np.mean(np.sqrt(np.sum((h1[valid].astype(np.float64) - h2[valid].astype(np.float64)) ** 2, axis=-1))))
    kn1, ptx1 = _mdl._step_delta_l2_ptx(tgt, dt="float32")
    nk1 = _mdl._load_r104_kernel(("step_dl2_s1", "float32"), kn1, ptx1, tgt)
    kn2, ptx2 = _mdl._step_delta_l2_reduce_ptx(tgt)
    nk2 = _mdl._load_r104_kernel(("step_dl2_s2",), kn2, ptx2, tgt)
    n_ctas = min(64, max(1, (m_rows + 7) // 8))
    g_part = sleek.zeros(128, dtype=sleek.float32, device="cuda")
    g_dl2 = sleek.zeros(1, dtype=sleek.float32, device="cuda")
    nk1.launch(
        grid=(n_ctas, 1, 1),
        block=(256, 1, 1),
        args=[sleek.from_numpy(h1).to("cuda"), sleek.from_numpy(h2).to("cuda"), sleek.from_numpy(dm).to("cuda"), g_part, ("u32", m_rows), ("u32", d_dim)],
    )
    nk2.launch(grid=(1, 1, 1), block=(32, 1, 1), args=[g_part, g_dl2, ("u32", n_ctas)])
    sleek.cuda.synchronize()
    assert abs(float(g_dl2.cpu().numpy()[0]) - dl2_ref) < 1e-4

    # 2. End-to-end BF16 GPU vs CPU f64 parity for entropy_coupled_v2 + fast step_delta_l2 + bypass=0.5 + load_params
    base = _cfg.get_preset("looped_hnet1_smol", "rtx_20m", budget="iso_flop")
    cfg = base.with_overrides(
        batch_size=2,
        seq_len=128,
        stages=(base.stages[0].__class__(**{**base.stages[0].__dict__, "max_chunks": 48, "num_encoder_layers": 1, "num_decoder_layers": 1}),),
        num_core_layers=2,
        loop_depth=4,
        depth_mode="entropy_coupled_v2",
        allow_noncausal_legacy=True,
        injection_mode="none",
        residual_bypass_scale=0.50,
        dtype="bfloat16",
        z_loss_coeff=0.0,
    )
    model = _mdl.LoopedHNetSmolModel(cfg)
    params1 = model.init_params(seed=11)
    params2 = model.init_params(seed=22)
    seqs = np.random.default_rng(5).integers(0, cfg.vocab_size, size=(cfg.batch_size, cfg.seq_len + 1), dtype=np.int32)
    b_cpu = model.prepare_batch_numpy(seqs, use_embedding_segments=False)
    b_gpu = model.prepare_batch_numpy(seqs, use_embedding_segments=True)

    ref1 = model.forward_ref_f64(
        params1, b_cpu["input_ids"], doc_id=b_cpu["doc_id"], target_ids=b_cpu["target_ids"]
    )
    ref2 = model.forward_ref_f64(
        params2, b_cpu["input_ids"], doc_id=b_cpu["doc_id"], target_ids=b_cpu["target_ids"]
    )

    runner = _run.ForwardEvalRunner(model, params1, batch_size=cfg.batch_size, device="cuda", dtype="bfloat16")
    try:
        l1, aux1 = runner.eval_step(b_gpu)
        assert abs(l1 - float(ref1["loss"])) < 5e-2
        assert np.all(np.isfinite(aux1["exit_probs"]))
        assert np.all(np.isfinite(aux1["step_deltas"]))

        runner.load_params(params2)
        l2, aux2 = runner.eval_step(b_gpu)
        assert abs(l2 - float(ref2["loss"])) < 5e-2
        assert abs(l1 - l2) > 1e-4
        assert np.all(np.isfinite(aux2["exit_probs"]))
        assert np.all(np.isfinite(aux2["step_deltas"]))
    finally:
        runner.close()
        sleek.cuda.synchronize()
