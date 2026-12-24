# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU smoke & GPU integration verification tests for Round 109 ``zipsr-looped-hnet`` (v2)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import sleek

import run_modal as rm
import run_study as rs


def _has_cuda() -> bool:
    try:
        return bool(sleek.cuda.is_available())
    except (OSError, RuntimeError, sleek.CudaError):
        return False


def test_v2_optimizer_specs_and_byte_embed_cautious_exemption() -> None:
    """Verify all v2 arms, 2x-LR control, per-element ULP Kahan, Cautious modes, and byte_embed exemption."""
    all_arms = set(rs.EXP0_V2_ARMS) | set(rs.EXP_A_V2_ARMS) | set(rs.EXP_B_V2_ARMS) | set(rm.B200_R109_ARMS)
    assert "adamw_fp32_2x_lr" in all_arms
    assert "zipsr_cautious_pt_router_exempt" in all_arms
    assert "zipsr_cautious_bc_router_exempt" in all_arms
    assert "zipsr_cautious_kahan_pt_router_exempt" in all_arms

    cfg = rs.build_model_config("looped_hnet1_smol_v3", total_steps=10, cpu_smoke=True)
    model = rs.LoopedHNetSmolModel(cfg)

    tr_1x = rs.make_trainer_for_arm(model, "adamw_fp32_master", device="cpu", seed=0)
    tr_2x = rs.make_trainer_for_arm(model, "adamw_fp32_2x_lr", device="cpu", seed=0)
    assert pytest.approx(tr_2x.base_lr, rel=1e-6) == 2.0 * tr_1x.base_lr
    assert tr_1x.lr_schedule is not None and tr_2x.lr_schedule is not None
    for st in (0, 1, 5, 9):
        assert pytest.approx(tr_2x.lr_schedule(st), rel=1e-6) == 2.0 * tr_1x.lr_schedule(st)

    # Verify ZipSR v2 Cautious modes & byte_embed / router exemptions
    tr_pt = rs.make_trainer_for_arm(model, "zipsr_cautious_pt_router_exempt", device="cpu", seed=0)
    tr_bc = rs.make_trainer_for_arm(model, "zipsr_cautious_bc_router_exempt", device="cpu", seed=0)
    tr_on = rs.make_trainer_for_arm(model, "zipsr_cautious_router_on", device="cpu", seed=0)
    tr_kh = rs.make_trainer_for_arm(model, "zipsr_bf16_int8_kahan", device="cpu", seed=0)
    tr_sr = rs.make_trainer_for_arm(model, "zipsr_bf16_sr_noeco", device="cpu", seed=0)
    tr_ck = rs.make_trainer_for_arm(model, "zipsr_cautious_kahan_pt_router_exempt", device="cpu", seed=0)

    assert tr_pt.optimizer.cautious_mode == "per_tensor"
    assert tr_bc.optimizer.cautious_mode == "blockwise_clamped"
    assert tr_ck.optimizer.cautious_mode == "per_tensor"
    assert tr_ck.optimizer.use_kahan is True

    # Audit MODERATE-2: byte_embed is ALWAYS cautious-exempt; router is exempt except on negative control
    for tr_c in (tr_pt, tr_bc, tr_ck, tr_on):
        assert tr_c.optimizer._use_cautious_for("byte_embed") is False
    for tr_ex in (tr_pt, tr_bc, tr_ck):
        assert tr_ex.optimizer._use_cautious_for("s0_router_W_q") is False
        assert tr_ex.optimizer._use_cautious_for("s0_router_W_k") is False
        assert tr_ex.optimizer._use_cautious_for("core_l0_wq") is True
    assert tr_on.optimizer._use_cautious_for("s0_router_W_q") is True
    assert tr_on.optimizer._use_cautious_for("s0_router_W_k") is True

    # Per-element ULP Kahan: +1.00 B/p on 4-bit params (ZERO s_c buffer!)
    p_specs = model.param_specs(dtype="bfloat16")
    sr_b = rs.ZipSRAdamW.estimate_state_bytes(
        p_specs,
        max_grad_norm=1.0,
        weight_mode="bf16_sr_noeco",
        fp32_param_tokens=rs.HNET_ROUTER_FP32_TOKENS,
        promote_native_fp32=True,
    )
    kh_b = rs.ZipSRAdamW.estimate_state_bytes(
        p_specs,
        max_grad_norm=1.0,
        weight_mode="bf16_int8_kahan",
        fp32_param_tokens=rs.HNET_ROUTER_FP32_TOKENS,
        promote_native_fp32=True,
    )
    assert kh_b > sr_b
    fp32_set = rs._zipsr._resolve_fp32_param_set(
        p_specs,
        fp32_param_tokens=rs.HNET_ROUTER_FP32_TOKENS,
        promote_native_fp32=True,
    )
    zipsr_p_specs = {nm: sp for nm, sp in p_specs.items() if nm not in fp32_set}
    assert len(zipsr_p_specs) > 0
    assert len(tr_sr.optimizer._zipsr_names) > 0
    expected_kq_elems = sum(
        max(1, (int(np.prod(sh)) + 127) // 128) * 128 for sh, _dt in zipsr_p_specs.values()
    )
    kahan_delta = kh_b - sr_b
    # Exact 1.00 B/elem (128-elem block padded, ZERO 4-byte/block s_c buffer!)
    assert kahan_delta == expected_kq_elems
    assert tr_kh.optimizer.use_kahan is True and tr_kh.optimizer.stochastic_rounding is False


def test_strictly_causal_v3_config_and_overrides() -> None:
    """Verify Audit SEVERE-1: strictly causal v3 defaults, --v3-overrides parsing, and legacy quarantine."""
    cfg = rs.build_model_config("looped_hnet1_smol_v3", total_steps=50, cpu_smoke=True)
    assert cfg.depth_mode == "causal_pchunk_depth"
    assert cfg.split_dt_proj is True
    assert cfg.reset_ssd_on_doc is True
    assert cfg.keep_residual_2d is True
    assert cfg.z_loss_coeff == 0.0

    # Non-causal legacy modes must be rejected both directly and via overrides
    for bad in ("entropy_coupled", "entropy_coupled_v2"):
        with pytest.raises(ValueError, match="Non-causal"):
            rs.build_model_config("looped_hnet1_smol_v3", depth_mode=bad, cpu_smoke=True)
        with pytest.raises(ValueError, match="Non-causal"):
            rs.build_model_config("looped_hnet1_smol_v3", v3_overrides={"depth_mode": bad}, cpu_smoke=True)

    # Verify JSON and k=v overrides (including stage-level ratio_loss_weight and ouro_deep_sup)
    ov_kv = rs.parse_v3_overrides("depth_mode=ouro_deep_sup,ouro_deep_sup_mode=two_step,ratio_loss_weight=0.35")
    cfg_ov = rs.build_model_config("looped_hnet1_smol_v3", v3_overrides=ov_kv, cpu_smoke=True)
    assert cfg_ov.depth_mode == "ouro_deep_sup"
    assert cfg_ov.ouro_deep_sup_mode == "two_step"
    assert pytest.approx(cfg_ov.stages[0].ratio_loss_weight) == 0.35

    ov_js = rs.parse_v3_overrides('{"depth_mode":"random_depth","residual_proj_lr_scale":0.5}')
    cfg_js = rs.build_model_config("looped_hnet1_smol_v3", v3_overrides=ov_js, cpu_smoke=True)
    assert cfg_js.depth_mode == "random_depth"
    assert pytest.approx(cfg_js.residual_proj_lr_scale) == 0.5


def test_static_vram_accounting_exact_sum_and_graph_nodes_helper() -> None:
    """Verify Audit SEVERE-2 (actual grads bytes, never 2*params) & MODERATE-4 (nodes vs num_nodes)."""
    # Audit MODERATE-4: CUDAGraph.to_dict() uses key "nodes"
    assert rs._graph_nodes_from_dict({"nodes": 417, "pdl_edges": 6}) == 417
    assert rs._graph_nodes_from_dict({"num_nodes": 19}) == 19
    assert rs._graph_nodes_from_dict({}) == 0
    assert rs._graph_nodes_from_dict(None) == 0

    # Audit SEVERE-2: verify with asymmetric BF16 params (2 B/p) vs FP32 grads (4 B/p)
    class _MockDtype:
        def __init__(self, itemsize: int) -> None:
            self.itemsize = itemsize

    class _MockTensor:
        def __init__(self, n: int, itemsize: int) -> None:
            self._n = n
            self.dtype = _MockDtype(itemsize)

        def numel(self) -> int:
            return self._n

    class _MockSlabPlan:
        planned_transient_bytes = 200 << 20

    class _MockRunner:
        slab_plan = _MockSlabPlan()

        def grads(self) -> dict[str, Any]:
            # FP32 grads = 4 B/p = 80 MiB (NOT equal to 40 MiB BF16 params!)
            return {"w": _MockTensor(20 << 20, 4)}

    class _MockOpt:
        state_bytes = 30 << 20
        bytes_per_param = 1.5

    class _MockTrainer:
        def __init__(self) -> None:
            self.is_gpu = True
            self.params = {"w": _MockTensor(20 << 20, 2)}  # BF16 params = 40 MiB
            self.runner = _MockRunner()
            self.optimizer = _MockOpt()

        def summary(self) -> dict[str, Any]:
            return {
                "params_bytes": 40 << 20,
                "grads_bytes": 80 << 20,
                "slab_peak_bytes": 200 << 20,
                "total_accounted_bytes": 352 << 20,
            }

    vram = rs._compute_static_vram_breakdown(_MockTrainer())  # type: ignore[arg-type]
    assert vram["params_mib"] == 40.0
    assert vram["grads_mib"] == 80.0
    assert vram["opt_mib"] == 30.0
    assert vram["slab_mib"] == 200.0
    # Must be 40 + 80 + 30 + 200 = 350.0 MiB (old buggy p_b*2 would have reported 310.0 MiB!)
    assert vram["total_static_vram_mib"] == 350.0
    assert vram["total_accounted_mib"] == 352.0


def test_trainer_reset_weights_updates_zipsr_seed() -> None:
    """Verify ZipSRAdamW.set_seed() is invoked by Trainer.reset_weights(..., seed=...) without rebuild."""
    cfg = rs.build_model_config("looped_hnet1_smol_v3", total_steps=6, cpu_smoke=True)
    model = rs.LoopedHNetSmolModel(cfg)
    tr = rs.make_trainer_for_arm(model, "zipsr_bf16_sr_noeco", device="cpu", seed=0)
    assert tr.optimizer.seed == 17

    p1 = model.init_params(seed=1)
    tr.reset_weights(p1, reset_optimizer=True, seed=101)
    assert tr.optimizer.seed == 101
    assert tr.step_count == 0
    assert tr.optimizer.step_count == 0

    p2 = model.init_params(seed=2)
    tr.reset_weights(p2, reset_optimizer=True, seed=202)
    assert tr.optimizer.seed == 202


def test_cpu_smoke_all_round109_v2_experiments(tmp_path: Path) -> None:
    """Full CPU smoke across exp0_v2, exp_a_v2, exp_b_v2, exp_c_v2 with zero PyTorch in core."""
    out_dir = tmp_path / "r109_out"
    rc = rs.main(["--exp", "all", "--cpu-smoke", "--out-dir", str(out_dir)])
    assert rc == 0
    assert "torch" not in sys.modules

    for key, fname in rs.RECEIPT_FILES.items():
        p = out_dir / fname
        assert p.is_file(), f"Missing receipt for {key}: {p}"
        doc = json.loads(p.read_text(encoding="utf-8"))
        assert doc["schema_version"] == 2

    # 1. exp0_v2
    exp0 = json.loads((out_dir / rs.RECEIPT_FILES["exp0_v2"]).read_text(encoding="utf-8"))
    assert set(exp0["arms"].keys()) == set(rs.EXP0_V2_ARMS)
    for rec in exp0["arms"].values():
        assert rec["depth_mode"] == "causal_pchunk_depth"
        assert rec["split_dt_proj"] is True
        assert rec["reset_ssd_on_doc"] is True
        assert rec["keep_residual_2d"] is True
        expected_vram = round(
            (rec["params_bytes"] + rec["grads_bytes"] + rec["opt_bytes"] + rec["slab_bytes"]) / (1 << 20),
            3,
        )
        assert rec["total_static_vram_mib"] == expected_vram
        for fld in ("params_mib", "grads_mib", "opt_mib", "slab_mib", "total_static_vram_mib"):
            assert fld in rec and rec[fld] > 0.0

    # 2. exp_a_v2 (multi-seed with Trainer.reset_weights reuse + all-batch masked RouterHealthAccumulator)
    exp_a = json.loads((out_dir / rs.RECEIPT_FILES["exp_a_v2"]).read_text(encoding="utf-8"))
    assert len(exp_a["runs"]) == 8  # 4 smoke arms x 2 seeds (0, 1)
    reused_flags = [rec["reused_trainer_graph"] for rec in exp_a["runs"].values()]
    assert any(reused_flags) and not all(reused_flags)
    for rec in exp_a["runs"].values():
        assert rec["nan_count"] == 0
        assert rec["depth_mode"] == "causal_pchunk_depth"
        assert rec["router_flip_summary"] is not None
        assert "final_overflow_frac_full_rows" in rec
        assert "peak_midrun_overflow_frac" in rec and rec["peak_midrun_overflow_frac"] is not None
        assert len(rec["f_trajectory"]) >= 2
        mv = rec["eval"]["mixed_val"]
        assert "router_health" in mv and "overflow_frac_full_rows" in mv
        expected_vram = round(
            (
                rec["vram"]["params_bytes"]
                + rec["vram"]["grads_bytes"]
                + rec["vram"]["opt_bytes"]
                + rec["vram"]["slab_bytes"]
            )
            / (1 << 20),
            3,
        )
        assert rec["total_static_vram_mib"] == expected_vram
    assert len(exp_a["seed_summary"]) == 4

    # 3. exp_b_v2 (multi-seed WSD late-stage floor)
    exp_b = json.loads((out_dir / rs.RECEIPT_FILES["exp_b_v2"]).read_text(encoding="utf-8"))
    assert len(exp_b["runs"]) == 6  # 3 smoke arms x 2 seeds (0, 1)
    for rec in exp_b["runs"].values():
        assert rec["nan_count"] == 0
    assert len(exp_b["seed_summary"]) == 3

    # 4. exp_c_v2 (dual-grad FP32 & BF16 columns + BF16 ArchProfile with emb_state_fp32=True)
    exp_c = json.loads((out_dir / rs.RECEIPT_FILES["exp_c_v2"]).read_text(encoding="utf-8"))
    assert len(exp_c["vram_3b_matrix"]) == 8  # 2 smoke variants x 4 optimizers
    required_cols = (
        "params_gb",
        "grads_fp32_gb",
        "grads_bf16_gb",
        "opt_gb",
        "slab_gb",
        "total_fp32_grads_gb",
        "total_bf16_grads_gb",
        "fits_5090_fp32_grads",
        "fits_5090_bf16_grads",
    )
    for row in exp_c["vram_3b_matrix"]:
        for col in required_cols:
            assert col in row, f"Missing {col} in exp_c_v2 row"
        assert row["total_fp32_grads_gb"] >= row["total_bf16_grads_gb"]

    arch = exp_c["official_archprofile_check"]
    if arch.get("available"):
        assert arch["weights_bfloat16"] is True
        assert arch["emb_state_fp32"] is True
        assert arch["router_fp32_protected"] is True
        assert arch["embed_fp32_and_cautious_exempt"] is True
        assert arch["core_4bit_cautious"] is True


def test_modal_v2_dry_run_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Modal Batch 3 CPU-only --dry-run preflight (6 arms, causal v3, 123 tensors, 300M corpora)."""
    fake_ledger = tmp_path / "LEDGER_SM100.md"
    fake_ledger.write_text(
        "# Synthetic Test Ledger\n\n"
        "Budget cap: **$25.1142**\n\n"
        "| Timestamp (UTC) | Job | GPU | Bundle ID | Wall (s) | Rate ($/s) | Cost ($) | Cumulative ($) | Status |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---|\n"
        "| 2026-12-23 00:00:00 | synthetic-base | B200 | `000000000000` | 1.00 | 0.0021 | $0.0021 | $20.1142 | ok |\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(rm, "LEDGER_PATH", fake_ledger)

    bundle_dir = tmp_path / "nonexistent_bundle"
    rc = rm.main(["--dry-run", "--bundle-dir", str(bundle_dir)])
    assert rc == 0

    rep = rm.run_dry_run_preflight(bundle_dir)
    assert rep["status"] == "OK"
    assert rep["torch_imported"] is False
    assert rep["depth_mode"] == "causal_pchunk_depth"
    assert rep["split_dt_proj"] is True
    assert rep["reset_ssd_on_doc"] is True
    assert rep["keep_residual_2d"] is True
    assert rep["enable_pdl"] is True
    assert rep["act_grad_dtype"] == "bfloat16"
    assert rep["unique_params"] == 32_293_824
    assert rep["num_param_tensors"] == 123
    assert rep["batch_size"] == 16
    assert rep["seq_len"] == 2048
    assert rep["full_steps"] == 3052
    assert rep["full_arm_bytes"] == 3052 * 16 * 2048
    assert set(rep["arms"].keys()) == set(rm.B200_R109_ARMS)
    assert rep["arms"]["zipsr_cautious_router_on"]["steps"] == 1500
    assert rep["arms"]["adamw_fp32_2x_lr"]["lr_mult"] == 2.0
    assert rep["arms"]["zipsr_cautious_kahan_pt_router_exempt"]["cautious_exempt_byte_embed"] is True
    assert rep["arms"]["zipsr_cautious_kahan_pt_router_exempt"]["cautious_exempt_router"] is True
    assert rep["arms"]["zipsr_cautious_router_on"]["cautious_exempt_byte_embed"] is True
    assert rep["arms"]["zipsr_cautious_router_on"]["cautious_exempt_router"] is False

    # Verify >= 1 MiB per-domain val slices and >= 100M train slice
    val_entries = [e for e in rep["corpora_plan"] if e["split"] == "val"]
    assert len(val_entries) == 4
    for ve in val_entries:
        assert int(ve["slice_bytes"]) >= 1_048_576
    train_entry = next(e for e in rep["corpora_plan"] if e["corpus"] == "mixed" and e["split"] == "train")
    assert int(train_entry["slice_bytes"]) >= rep["full_arm_bytes"]


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_zipsr_v2_inside_looped_hnet_v3_cudagraph() -> None:
    """Verify ZipSR v2 (SR, per-tensor & blockwise Cautious, ULP Kahan, fused clip, PDL) inside v3 CUDAGraph."""
    cfg = rs.build_model_config("looped_hnet1_smol_v3", scale="rtx_20m", total_steps=10, cpu_smoke=False)
    model = rs.LoopedHNetSmolModel(cfg)
    bundle = rs._load_corpora_and_eval(corpora_dir=rs.DEFAULT_CORPORA_DIR, cpu_smoke=False, scale="rtx_20m")
    sampler = rs._dp.PackedBatchSampler(
        bundle.get_split("mixed", "train"), batch_size=cfg.batch_size, seq_len=cfg.seq_len, bpe=None, seed=9
    )
    b_np = model.prepare_batch_numpy(sampler.next_batch(), use_embedding_segments=True, training=True)

    for arm in (
        "zipsr_bf16_sr_noeco",
        "zipsr_bf16_int8_kahan",
        "zipsr_cautious_pt_router_exempt",
        "zipsr_cautious_bc_router_exempt",
        "zipsr_cautious_kahan_pt_router_exempt",
    ):
        tr = rs.make_trainer_for_arm(model, arm, device="cuda", seed=0, enable_pdl=True, act_grad_dtype="bfloat16")
        l1 = float(tr.step(b_np))
        l2 = float(tr.step(b_np))
        assert np.isfinite(l1) and l1 > 0.0 and np.isfinite(l2) and l2 > 0.0
        assert isinstance(tr.optimizer, rs.ZipSRAdamW)
        assert bool(getattr(tr.optimizer, "_clip_uses_fused", False)) is True

        # Audit MODERATE-4: captured graph_nodes > 0
        g_train = tr.runner.train_graph
        assert g_train is not None
        assert rs._graph_nodes_from_dict(g_train.to_dict()) > 0

        # Audit SEVERE-2: actual grads_mib > params_mib (FP32 grads on BF16 weights!)
        vram = rs._compute_static_vram_breakdown(tr)
        assert vram["grads_bytes"] > vram["params_bytes"]
        expected = round(
            (vram["params_bytes"] + vram["grads_bytes"] + vram["opt_bytes"] + vram["slab_bytes"]) / (1 << 20),
            3,
        )
        assert vram["total_static_vram_mib"] == expected

        # Verify ZipSRAdamW.set_seed via Trainer.reset_weights preserves captured CUDAGraph
        tr.reset_weights(model.init_params(seed=1), reset_optimizer=True, seed=1234)
        assert tr.optimizer.seed == 1234
        l3 = float(tr.step(b_np))
        assert np.isfinite(l3) and l3 > 0.0
        rs._cleanup_gpu("cuda", tr)
