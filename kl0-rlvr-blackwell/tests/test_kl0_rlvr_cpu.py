# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-CPU verification suite ($0.00, SLEEK_DSL_BLOCK=torch) for Native KL=0 RLVR on Blackwell.

Covers:
  1. Strict zero-PyTorch & public-API-only (zero ``sleek._*`` private imports) AST gate.
  2. Pure-PTX 8.8 ``0 B`` stack-spill & ``sleek_ptx.fence_lint`` static preflight across
     ``sm_120a``, ``sm_100f``, and ``sm_103f`` for all RL loss + KL0 engine + Split-K kernels.
  3. Exact ``float64`` central finite-difference ``gradcheck`` on GRPO / DAPO (Clip-Higher) /
     GSPO / CISPO + Schulman ``k3`` ref KL + TIS + per-token entropy + temperature + softcap
     + ``ignore_index`` masking + chunk-size invariance.
  4. ``sleek.autograd.value_and_grad`` integration & automatic ``sleek.autograd.linear_rl_loss`` delegation.
  5. Exact bitwise ``KL(pi_rollout || pi_train) == 0.000000`` across ``B = 1, 3, 7, 16``,
     zero-copy shared weight slab (``0 B`` / ``0 us`` refit), multi-step RLVR training parity,
     and CUDA 13.5 ``GreenContext`` SM partition planning.
  6. Controlled BF16/FP8 mismatch-injection ablation proving IS ratio spikes & reward variance blowup.
  7. Peak VRAM math verification across ``V = 128,256``, ``S = 4096..16384``.
  8. ``run_modal.py`` dry-run dispatch & hard ``--max-usd`` guard checks for ``1x`` & ``2x`` B200/B300.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import kl0_audit  # noqa: E402
import kl0_engine  # noqa: E402
import oracle  # noqa: E402
import rl_loss_ptx  # noqa: E402
import run_modal  # noqa: E402
import sleek.autograd as ag  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch & Zero Private sleek._* Imports Gate
# ---------------------------------------------------------------------------


def test_zero_pytorch_and_public_sleek_apis_only() -> None:
    assert "torch" not in sys.modules
    py_files = sorted(EXP_DIR.rglob("*.py"))
    assert len(py_files) >= 6
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (alias.name == "torch" or alias.name.startswith("torch.")), f"{path}: imports {alias.name}"
                    assert not alias.name.startswith("sleek._"), f"{path}: private import {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not (mod == "torch" or mod.startswith("torch.")), f"{path}: imports from {mod}"
                assert not mod.startswith("sleek._"), f"{path}: private import from {mod}"
                if mod == "sleek" or mod.startswith("sleek."):
                    for alias in node.names:
                        assert not alias.name.startswith("_"), f"{path}: private symbol {mod}.{alias.name}"


# ---------------------------------------------------------------------------
# 2. Pure-PTX 8.8 0 B Spill + fence_lint Across sm_120a, sm_100f, sm_103f
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", ["sm_120a", "sm_100f", "sm_103f"])
def test_ptx_zero_spill_and_fence_lint_all_blackwell_targets(target: str) -> None:
    records = kl0_engine.compile_kl0_engine_kernels(target)
    assert len(records) == 16
    names = {r["name"] for r in records}
    expected_sub = {
        "sleek_chunk_rl_logp_ent_fwd_int32",
        "sleek_chunk_rl_logp_ent_fwd_int64",
        "sleek_rl_seq_stats",
        "sleek_rl_count_valid",
        "sleek_rl_policy_grad",
        "sleek_rl_reduce_metrics",
        "sleek_chunk_rl_bwd_ip_int32",
        "sleek_chunk_rl_bwd_ip_int64",
        "sleek_kl0_embed_gather_bf16",
        "sleek_kl0_rms_norm_bf16",
        "sleek_kl0_rope_bf16",
        "sleek_kl0_causal_attn_bf16",
        "sleek_kl0_swiglu_bf16",
        "sleek_kl0_residual_add_bf16",
        "sleek_kl0_adamw_step_bf16",
        "sleek_splitk_bf16_m16_direct_bf16",
    }
    assert names == expected_sub
    for rec in records:
        assert rec["stack_bytes"] == 0, rec
        assert rec["spill_stores"] == 0, rec
        assert rec["spill_loads"] == 0, rec
        assert rec["cubin_bytes"] > 0, rec
        assert rec["fence_lint_verdict"] in ("pass", "vacuous"), rec


# ---------------------------------------------------------------------------
# 3. Exact Float64 Central Finite-Difference Gradcheck (GRPO/DAPO/GSPO/CISPO)
# ---------------------------------------------------------------------------


def _central_fd_gradcheck(
    cfg: oracle.RLConfig,
    *,
    m: int = 12,
    d: int = 5,
    v: int = 11,
    num_seqs: int = 3,
    seed: int = 123,
    with_mismatch_tis: bool = True,
) -> None:
    rng = np.random.default_rng(seed)
    hidden = rng.normal(0.0, 0.5, size=(m, d)).astype(np.float64)
    weight = rng.normal(0.0, 0.4, size=(v, d)).astype(np.float64)
    targets = rng.integers(0, v, size=(m,), dtype=np.int64)
    # Mask one prompt token per sequence with ignore_index
    seq_ids = np.repeat(np.arange(num_seqs, dtype=np.int32), m // num_seqs)
    for q in range(num_seqs):
        first_idx = int(np.nonzero(seq_ids == q)[0][0])
        targets[first_idx] = cfg.ignore_index

    # Compute base logp then construct old_logp spanning below, inside, and above clipping bounds
    # while staying safely away from exact clip kinks (so central FD eps=1e-6 doesn't straddle a kink!)
    base_lp, _, _, _ = oracle.extract_logprobs_and_entropy_f64(
        hidden,
        weight,
        targets,
        temperature=cfg.temperature,
        softcap=cfg.softcap,
        ignore_index=cfg.ignore_index,
        chunk_size=cfg.chunk_size,
    )
    # Offsets produce ratios ~ {0.65, 1.03, 1.55} clearly separated from clip bounds 0.8 and 1.2/1.28
    offsets = np.array([-0.43, 0.03, 0.44, -0.39, 0.05, 0.41] * ((m + 5) // 6), dtype=np.float64)[:m]
    old_logp = base_lp - offsets
    ref_logp = base_lp + rng.uniform(-0.3, 0.3, size=(m,))
    rollout_logp = (old_logp - rng.uniform(-0.5, 0.9, size=(m,))) if with_mismatch_tis else old_logp.copy()
    # Mix positive & negative advantages across tokens/sequences
    seq_adv = np.array([1.2, -0.9, 0.7][:num_seqs], dtype=np.float64)
    advantages = seq_adv[seq_ids]

    d_loss = 1.37
    dh_ana, dw_ana = oracle.linear_rl_loss_bwd_f64(
        hidden,
        weight,
        targets,
        old_logp,
        advantages,
        d_loss=d_loss,
        cfg=cfg,
        ref_logp=ref_logp,
        rollout_logp=rollout_logp,
        seq_ids=seq_ids,
    )
    assert dh_ana is not None and dw_ana is not None

    def _eval_loss(h_in: np.ndarray, w_in: np.ndarray) -> float:
        res = oracle.linear_rl_loss_fwd_f64(
            h_in,
            w_in,
            targets,
            old_logp,
            advantages,
            cfg=cfg,
            ref_logp=ref_logp,
            rollout_logp=rollout_logp,
            seq_ids=seq_ids,
        )
        return d_loss * res.loss

    eps = 1e-6
    dh_num = np.zeros_like(hidden)
    for i in range(m):
        for j in range(d):
            hp = hidden.copy()
            hm = hidden.copy()
            hp[i, j] += eps
            hm[i, j] -= eps
            dh_num[i, j] = (_eval_loss(hp, weight) - _eval_loss(hm, weight)) / (2.0 * eps)

    dw_num = np.zeros_like(weight)
    for i in range(v):
        for j in range(d):
            wp = weight.copy()
            wm = weight.copy()
            wp[i, j] += eps
            wm[i, j] -= eps
            dw_num[i, j] = (_eval_loss(hidden, wp) - _eval_loss(hidden, wm)) / (2.0 * eps)

    np.testing.assert_allclose(dh_ana, dh_num, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(dw_ana, dw_num, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "cfg",
    [
        oracle.RLConfig(algorithm="grpo", clip_low=0.2, clip_high=0.2, kl_coef=0.05, entropy_coef=0.02, tis_cap=2.0, loss_norm="token_mean", chunk_size=4),
        oracle.RLConfig(algorithm="grpo", clip_low=0.2, clip_high=0.2, kl_coef=0.05, entropy_coef=0.02, tis_cap=2.0, loss_norm="seq_mean", chunk_size=5),
        oracle.RLConfig(algorithm="dapo", clip_low=0.2, clip_high=0.28, kl_coef=0.04, entropy_coef=0.015, tis_cap=1.8, temperature=0.85, softcap=12.0, loss_norm="token_mean", chunk_size=3),
        oracle.RLConfig(algorithm="gspo", clip_low=0.2, clip_high=0.25, kl_coef=0.05, entropy_coef=0.01, tis_cap=2.5, loss_norm="seq_mean", chunk_size=4),
        oracle.RLConfig(algorithm="gspo", clip_low=0.2, clip_high=0.25, kl_coef=0.05, entropy_coef=0.01, tis_cap=2.5, loss_norm="token_mean", chunk_size=5),
        oracle.RLConfig(algorithm="cispo", clip_low=0.2, clip_high=0.28, kl_coef=0.05, entropy_coef=0.02, tis_cap=2.0, temperature=1.15, softcap=15.0, loss_norm="token_mean", chunk_size=4),
    ],
)
def test_rl_loss_exact_f64_finite_diff_gradcheck(cfg: oracle.RLConfig) -> None:
    _central_fd_gradcheck(cfg)


def test_chunk_size_invariance_and_schulman_k3_and_entropy_shift_invariance() -> None:
    rng = np.random.default_rng(99)
    m, d, v = 15, 8, 19
    h = rng.normal(0.0, 0.5, size=(m, d))
    w = rng.normal(0.0, 0.4, size=(v, d))
    tg = rng.integers(0, v, size=(m,), dtype=np.int64)
    tg[0] = -100
    old_lp = rng.uniform(-4.0, -1.0, size=(m,))
    ref_lp = rng.uniform(-4.0, -1.0, size=(m,))
    adv = rng.normal(0.0, 1.0, size=(m,))

    cfg_full = oracle.RLConfig(algorithm="dapo", kl_coef=0.04, entropy_coef=0.01, chunk_size=m)
    ref_fwd = oracle.linear_rl_loss_fwd_f64(h, w, tg, old_lp, adv, cfg=cfg_full, ref_logp=ref_lp)
    ref_dh, ref_dw = oracle.linear_rl_loss_bwd_f64(h, w, tg, old_lp, adv, cfg=cfg_full, ref_logp=ref_lp)
    assert ref_dh is not None and ref_dw is not None

    for bc in (1, 3, 7, 15):
        cfg_c = oracle.RLConfig(algorithm="dapo", kl_coef=0.04, entropy_coef=0.01, chunk_size=bc)
        f_c = oracle.linear_rl_loss_fwd_f64(h, w, tg, old_lp, adv, cfg=cfg_c, ref_logp=ref_lp)
        dh_c, dw_c = oracle.linear_rl_loss_bwd_f64(h, w, tg, old_lp, adv, cfg=cfg_c, ref_logp=ref_lp)
        assert abs(f_c.loss - ref_fwd.loss) < 1e-13
        np.testing.assert_allclose(dh_c, ref_dh, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(dw_c, ref_dw, rtol=1e-13, atol=1e-13)

    # Schulman k3 KL non-negativity & zero-at-equality
    x = np.linspace(-5.0, -0.1, 32)
    kl_same, dkl_same = oracle.schulman_k3_kl_f64(x, x)
    np.testing.assert_array_equal(kl_same, np.zeros_like(x))
    np.testing.assert_array_equal(dkl_same, np.zeros_like(x))
    kl_diff, _ = oracle.schulman_k3_kl_f64(x + 0.3, x)
    assert np.all(kl_diff > 0.0)

    # Shift-invariance of single-pass online entropy (+1000 constant logit shift)
    logits = h @ w.T
    _, _, ent1, _ = oracle.extract_logprobs_and_entropy_f64(h, w, tg)
    w_shifted = w.copy()
    h_aug = np.concatenate([h, np.ones((m, 1))], axis=1)
    w_aug = np.concatenate([w_shifted, np.full((v, 1), 1000.0)], axis=1)
    _, _, ent2, _ = oracle.extract_logprobs_and_entropy_f64(h_aug, w_aug, tg)
    assert logits.shape == (m, v)
    np.testing.assert_allclose(ent1, ent2, rtol=1e-11, atol=1e-11)


# ---------------------------------------------------------------------------
# 4. sleek.autograd.value_and_grad Integration & Core Delegation Check
# ---------------------------------------------------------------------------


def test_autograd_custom_vjp_and_core_delegation(monkeypatch: pytest.MonkeyPatch) -> None:
    m, d, v = 8, 4, 7
    rng = np.random.default_rng(314)
    h_np = rng.normal(0.0, 0.4, size=(m, d)).astype(np.float32)
    w_np = rng.normal(0.0, 0.3, size=(v, d)).astype(np.float32)
    tg_np = rng.integers(0, v, size=(m,), dtype=np.int32)
    old_lp, _, _, _ = oracle.extract_logprobs_and_entropy_f64(h_np, w_np, tg_np)
    old_lp_np = (old_lp - 0.05).astype(np.float32)
    adv_np = rng.normal(0.0, 1.0, size=(m,)).astype(np.float32)
    cfg = oracle.RLConfig(algorithm="dapo", kl_coef=0.04, entropy_coef=0.01, chunk_size=4)

    def loss_fn(h: ag.Var, w: ag.Var, tg: ag.Var, olp: ag.Var, adv: ag.Var) -> ag.Var:
        return rl_loss_ptx.linear_rl_loss(h, w, tg, olp, adv, cfg=cfg, prefer_core=False)

    step = ag.value_and_grad(
        loss_fn,
        specs={
            "h": ((m, d), "float32"),
            "w": ((v, d), "float32"),
            "tg": ((m,), "int32"),
            "olp": ((m,), "float32"),
            "adv": ((m,), "float32"),
        },
        argnums=(0, 1),
    )
    report = step.check_grad(
        {"h": h_np, "w": w_np, "tg": tg_np, "olp": old_lp_np, "adv": adv_np},
        eps=1e-4,
        rtol=2e-3,
        atol=1e-4,
    )
    assert report.passed, report.explain()

    # Verify automatic delegation when sleek.autograd.linear_rl_loss exists
    called: list[dict[str, object]] = []

    def _fake_core(*args: object, **kwargs: object) -> str:
        called.append({"n_args": len(args), "kwargs": kwargs})
        return "DELEGATED_TO_CORE"

    monkeypatch.setattr(ag, "linear_rl_loss", _fake_core, raising=False)
    assert rl_loss_ptx.has_core_linear_rl_loss()
    res = rl_loss_ptx.linear_rl_loss("h", "w", "t", "olp", "adv", cfg=cfg, prefer_core=True)  # type: ignore[arg-type]
    assert res == "DELEGATED_TO_CORE"
    assert len(called) == 1 and called[0]["kwargs"]["algorithm"] == "dapo"


# ---------------------------------------------------------------------------
# 5. Exact Bitwise KL == 0.0 Rollout-vs-Train Parity & Single-Engine Training
# ---------------------------------------------------------------------------


def test_exact_kl0_bitwise_parity_across_batches_and_multi_step_updates() -> None:
    eng = kl0_engine.KL0Engine(kl0_engine.KL0ModelConfig.mini(), device="cpu", seed=17)
    parity = kl0_audit.KL0ParityAudit.audit_bitwise_parity(eng, batch_sizes=(1, 3, 7, 16), seq_len=10)
    assert parity.passed, parity.explain()
    assert parity.max_kl == 0.0
    assert parity.slab_sharing["zero_copy_shared"] is True
    assert parity.slab_sharing["refit_bytes_copied"] == 0
    assert parity.slab_sharing["refit_time_us"] == 0.0
    for entry in parity.entries:
        assert entry.kl_rollout_train_k3 == 0.0
        assert entry.max_abs_logp_diff == 0.0
        assert entry.bitwise_rollout_vs_train is True
        assert entry.cross_batch_bitwise_vs_b1 is True
        assert entry.differing_bits_vs_b1 == 0

    # Run multi-step RLVR updates across all 4 objectives sharing ONE slab -> KL == 0.0 on EVERY step!
    prompts = np.array(
        [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]],
        dtype=np.int32,
    )
    w_before = eng.slab.policy_views["lm_head"].copy()
    for idx, alg in enumerate(("grpo", "dapo", "gspo", "cispo")):
        rec = eng.rollout_and_train_step(
            prompts,
            gen_len=4,
            rl_cfg=oracle.RLConfig(algorithm=alg, kl_coef=0.04, entropy_coef=0.01),
            lr=1e-2,
            step_idx=idx,
        )
        assert rec.bitwise_parity is True
        assert rec.kl_rollout_train == 0.0
        assert rec.max_abs_logp_diff == 0.0
        assert rec.refit_bytes_copied == 0
        assert rec.refit_time_us == 0.0
        assert np.isfinite(rec.loss)
    # Confirm in-place AdamW actually updated the shared policy slab
    assert not np.array_equal(w_before, eng.slab.policy_views["lm_head"])
    # Post-update parity still bit-exact KL=0!
    post_parity = kl0_audit.KL0ParityAudit.audit_bitwise_parity(eng, batch_sizes=(1, 3, 7), seq_len=8)
    assert post_parity.passed and post_parity.max_kl == 0.0


def test_green_context_plan_math() -> None:
    p_b200 = kl0_engine.GreenContextScheduler.plan_for_device(
        device_name="NVIDIA B200", total_sms=148, locality_domains=2, alignment=8, workqueue_balanced=True
    )
    assert p_b200.mode == "locality_domain_split"
    assert p_b200.rollout_sms == 72 and p_b200.train_ref_sms == 72
    assert p_b200.workqueue_balanced is True

    p_single = kl0_engine.GreenContextScheduler.plan_for_device(
        device_name="NVIDIA RTX 5090", total_sms=170, locality_domains=1, alignment=8, rollout_fraction=0.35
    )
    assert p_single.mode == "sm_split"
    assert p_single.rollout_sms % 8 == 0 and p_single.train_ref_sms % 8 == 0
    assert p_single.rollout_sms + p_single.train_ref_sms <= 170


# ---------------------------------------------------------------------------
# 6. Controlled Mismatch-Injection Ablation Verification
# ---------------------------------------------------------------------------


def test_mismatch_injection_ablation_shows_is_spikes_and_variance_blowup() -> None:
    eng = kl0_engine.KL0Engine(kl0_engine.KL0ModelConfig.mini(), device="cpu", seed=7)
    ab = kl0_audit.KL0ParityAudit.run_mismatch_ablation(eng)
    pts = {p.drift_sigma: p for p in ab.points}

    # Exact KL=0 baseline
    p0 = pts[0.0]
    assert p0.kl_rollout_train_k3 == 0.0
    assert p0.max_abs_logp_diff == 0.0
    assert p0.max_is_ratio == 1.0
    assert p0.min_is_ratio == 1.0
    assert p0.ess_fraction == 1.0

    # Tiny 1e-3 drift already introduces non-zero KL and ratio drift
    p1e3 = pts[1e-3]
    assert p1e3.kl_rollout_train_k3 > 0.0
    assert p1e3.max_is_ratio > 1.0

    # Severe drift causes massive IS ratio spike, ESS collapse, and >50x reward variance blowup vs KL=0
    p5e2 = pts[5e-2]
    assert p5e2.kl_rollout_train_k3 > p1e3.kl_rollout_train_k3 * 100.0
    assert p5e2.max_is_ratio > 10.0
    assert p5e2.ess_fraction < 0.5
    assert p5e2.unmitigated_reward_var > p0.unmitigated_reward_var * 50.0
    assert p5e2.tis_reward_var < p5e2.unmitigated_reward_var


# ---------------------------------------------------------------------------
# 7. Peak VRAM Budget Math Verification (V=128,256, S=4096..16384)
# ---------------------------------------------------------------------------


def test_vram_budget_math_v128k_long_cot() -> None:
    rep = kl0_audit.KL0ParityAudit.audit_vram_budget(
        vocab_size=128_256,
        seq_lens=(4096, 8192, 16384),
        batch_sizes=(1, 4, 8, 16),
    )
    by_bs = {(r["batch_size"], r["seq_len"]): r for r in rep.rows}

    r8 = by_bs[(8, 16384)]
    assert r8["naive_bf16_bytes"] == 2 * (8 * 16384) * 128_256 * 2
    assert r8["naive_fp32_bytes"] == 2 * (8 * 16384) * 128_256 * 4
    assert r8["naive_bf16_gib"] > 60.0
    assert r8["naive_fp32_gib"] > 120.0
    assert r8["sleek_chunked_mib"] < 32.0
    assert r8["reduction_factor_vs_bf16"] > 2000.0

    r16 = by_bs[(16, 16384)]
    assert r16["naive_bf16_fits_80g"] is False
    assert r16["sleek_fits_32g"] is True
    assert r16["reduction_factor_vs_bf16"] > 5000.0


# ---------------------------------------------------------------------------
# 8. Modal Single-Container 1x & 2x B200/B300 Dry-Run & Budget Guard Checks
# ---------------------------------------------------------------------------


def test_modal_dry_run_plan_and_budget_guard() -> None:
    plan_ok = run_modal.plan_modal_dispatch(["B200", "B200:2"], max_usd=0.50)
    assert plan_ok["within_budget"] is True
    assert [e["num_gpus"] for e in plan_ok["entries"]] == [1, 2]
    assert plan_ok["est_total_usd"] <= 0.50

    plan_b300 = run_modal.plan_modal_dispatch(["B300", "B300:2"], max_usd=0.60)
    assert plan_b300["within_budget"] is True
    assert [e["num_gpus"] for e in plan_b300["entries"]] == [1, 2]

    plan_over = run_modal.plan_modal_dispatch(["B300", "B300:2"], max_usd=0.05)
    assert plan_over["within_budget"] is False
