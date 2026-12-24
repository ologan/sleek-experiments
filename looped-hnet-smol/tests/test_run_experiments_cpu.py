# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""$0.00 CPU smoke & invariant test suite for ``run_experiments.py`` (Round 104)."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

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


_re = _load_local("run_experiments")
_rm = _load_local("run_modal")


def _ast_forbidden_imports(py_path: Path) -> list[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                nm = alias.name
                if nm == "torch" or nm.startswith(("torch.", "sleek._")):
                    bad.append(nm)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "torch" or mod.startswith(("torch.", "sleek._")):
                bad.append(mod)
            if mod == "sleek":
                for alias in node.names:
                    if alias.name.startswith("_"):
                        bad.append(f"sleek.{alias.name}")
    return bad


def test_zero_torch_and_zero_private_sleek_imports() -> None:
    for path in (ROOT / "run_experiments.py", ROOT / "run_modal.py", Path(__file__).resolve()):
        assert _ast_forbidden_imports(path) == [], f"Forbidden imports in {path}"
    assert "torch" not in sys.modules
    # Audit SEVERE-2 guard: zero single-batch last_aux router_health_report calls in run_modal.py
    rm_src = (ROOT / "run_modal.py").read_text(encoding="utf-8")
    assert "last_aux" not in rm_src, "run_modal.py must use RouterHealthAccumulator, never last_aux!"


def test_config_roundtrip_pure_nll_and_mcap_fractions(tmp_path: Path) -> None:
    # Verify pure NLL (z_loss_coeff=0.0) and RTX 20M M_cap/L fractions {0.50, 0.25, 0.16, 0.10}
    base_gpu = _re.make_experiment_config(
        "looped_hnet1_smol", scale="rtx_20m", budget="iso_flop", cpu_smoke=False, steps=1200
    )
    assert base_gpu.z_loss_coeff == 0.0
    assert base_gpu.micro_steps == 1
    assert base_gpu.batch_size == 8
    assert base_gpu.peak_lr == 1e-3
    assert base_gpu.min_lr == 1e-4

    caps = [
        _re._stage_m_cap_override(base_gpu, frac, cpu_smoke=False).stages[0].max_chunks
        for frac in (0.50, 0.25, 0.16, 0.10)
    ]
    assert caps == [512, 256, 160, 96], f"Unexpected M_cap progression: {caps}"

    # Config init serialization + zero-pickle checkpoint roundtrip + staged transfer
    cfg_tiny = _re.make_experiment_config(
        "looped_hnet1_smol", scale="tiny_ci", budget="iso_flop", cpu_smoke=True, steps=4, loop_depth=1
    )
    rebuilt = _re.config_from_init_dict(_re.config_to_init_dict(cfg_tiny))
    assert rebuilt == cfg_tiny

    m_src = _re.LoopedHNetSmolModel(cfg_tiny)
    p_src = m_src.init_params(seed=7)
    ckpt = tmp_path / "test_ckpt.npz"
    _re.save_params_npz(ckpt, p_src, meta={"config_init": _re.config_to_init_dict(cfg_tiny)})
    p_loaded, meta = _re.load_params_npz(ckpt)
    assert set(p_loaded.keys()) == set(p_src.keys())
    for k in p_src:
        assert np.array_equal(p_loaded[k], p_src[k])
    assert _re.config_from_init_dict(meta["config_init"]) == cfg_tiny

    # Staged transfer r=1 -> ouro r=4 transfers all shared weights and freshly inits exit gate & adapt norm
    cfg_dst = _re.make_experiment_config(
        "looped_hnet1_smol",
        scale="tiny_ci",
        budget="iso_flop",
        cpu_smoke=True,
        steps=4,
        loop_depth=4,
        depth_mode="ouro",
    )
    m_dst = _re.LoopedHNetSmolModel(cfg_dst)
    merged, transferred, fresh = _re.transfer_params(m_dst, p_loaded, seed=9)
    assert set(transferred) == set(p_loaded.keys())
    assert set(fresh) == {"core_adapt_norm", "core_exit_gate_w", "core_exit_gate_b"}
    assert set(merged.keys()) == set(m_dst.param_specs().keys())


def test_full_cpu_smoke_all_experiments_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_out"
    rc = _re.main(["--exp", "all", "--cpu-smoke", "--out-dir", str(out_dir)])
    assert rc == 0

    # All 8 per-experiment receipts + merged receipt exist and parse as strict JSON
    for exp_key, fname in _re.RECEIPT_FILES.items():
        p = out_dir / fname
        assert p.exists(), f"Missing receipt for {exp_key}: {p}"
    merged_path = out_dir / _re.MERGED_RECEIPT_FILE
    assert merged_path.exists()
    merged = json.loads(merged_path.read_text(encoding="utf-8"))
    assert merged["experiments_included"] == list(_re.ALL_EXPS)

    # Exp 1a: 6 iso_param + 5 iso_flop (bpe_smol referenced without duplicate compute)
    e1a = json.loads((out_dir / "exp1a_factorial.json").read_text(encoding="utf-8"))
    assert len(e1a["runs"]) == 11
    assert e1a["summary"]["iso_flop"]["bpe_smol"]["reused_from_iso_param"] is True
    for r in e1a["runs"].values():
        assert r["nan_count"] == 0
        assert math.isfinite(r["eval"]["mixed_val"]["bpb"])
        assert len(r["learning_curve"]) >= 2
        assert set(r["perturbations"].keys()) == set(_re.PERTURBATION_REGIMES)

    # Exp 1b: 5 enwik8 models + iso-wall-clock table
    e1b = json.loads((out_dir / "exp1b_enwik8.json").read_text(encoding="utf-8"))
    assert len(e1b["runs"]) == 5
    assert len(e1b["iso_wall_clock"]["matched_wall_s_grid"]) == 4
    for r in e1b["runs"].values():
        assert math.isfinite(r["eval"]["enwik8_val"]["bpb"])
        assert math.isfinite(r["eval"]["enwik8_test"]["bpb"])

    # Exp 1c: 5 algorithmic models with ID & OOD answer-span BPB + teacher-forced EM
    e1c = json.loads((out_dir / "exp1c_algorithmic.json").read_text(encoding="utf-8"))
    assert len(e1c["runs"]) == 5
    for r in e1c["runs"].values():
        for sp in ("id", "ood"):
            all_m = r["algorithmic_eval"]["splits"][sp]["all"]
            assert math.isfinite(all_m["answer_bpb"])
            assert 0.0 <= all_m["teacher_forced_token_acc"] <= 1.0
            assert 0.0 <= all_m["teacher_forced_exact_match"] <= 1.0
            assert set(r["algorithmic_eval"]["splits"][sp]["per_task"].keys()) == set(_re.ALGO_TASKS)

    # Exp 2: all 7 router-coupling arms including ouro_staged, fixed_prior & entropy_coupled
    e2 = json.loads((out_dir / "exp2_router_coupling.json").read_text(encoding="utf-8"))
    assert len(e2["runs"]) == 7
    assert "stage1_warmup" in e2["runs"]["exp2_ouro_staged"]
    for r in e2["runs"].values():
        mv = r["eval"]["mixed_val"]
        assert "depth" in mv and "coupling" in mv and "contraction" in mv
        assert len(mv["depth"]["mean_exit_probs"]) == 4

    # Exp 3: all 6 sub-ablations (2 + 4 + 4 + 4 + 3 + 4 = 21 runs)
    e3 = json.loads((out_dir / "exp3_ablations.json").read_text(encoding="utf-8"))
    assert len(e3["runs"]) == 21
    assert set(e3["by_sub_ablation"].keys()) == {"3a", "3b", "3c", "3d", "3e", "3f"}
    for rid in e3["by_sub_ablation"]["3b"] + e3["by_sub_ablation"]["3d"]:
        assert len(e3["runs"][rid]["grad_norm_snapshots"]) >= 1
        assert "final_stage_grad_norms" in e3["runs"][rid]["grad_norm_summary"]
    mcap_vals = [e3["runs"][rid]["m_cap_chunks"] for rid in e3["by_sub_ablation"]["3f"]]
    assert mcap_vals == sorted(mcap_vals, reverse=True) and mcap_vals[0] > mcap_vals[-1]

    # Exp 4: WSD elastic training + all 7 checkpoints swept across r_test values (zero missing!)
    e4 = json.loads((out_dir / "exp4_test_time_scaling.json").read_text(encoding="utf-8"))
    assert e4["missing_checkpoints"] == {}
    assert "phase2_r4" in e4["elastic_training"]
    assert len(e4["sweeps"]) == 7 * len(e4["r_test_values"])
    assert "exp3e_huginn" in e4["perturbation_repair"]
    assert "exp4_wsd_elastic_r2_to_r4" in e4["perturbation_repair"]
    assert e4["sweeps"]["exp1c_looped_hnet1_smol_r6"]["kind"] == "algo"

    # Exp 5: 5 checkpoints probed on all 6 unseen snippets + Exp 3b/3d gradient diagnosis
    e5 = json.loads((out_dir / "exp5_mechanistic.json").read_text(encoding="utf-8"))
    assert e5["missing_checkpoints"] == {}
    assert len(e5["models"]) == 5
    assert e5["gradient_flow_diagnosis"]["available"] is True
    assert len(e5["gradient_flow_diagnosis"]["exp3b_tbptt_gradient_flow"]) == 4
    assert len(e5["gradient_flow_diagnosis"]["exp3d_core_lr_variance"]) == 4
    for m_rec in e5["models"].values():
        assert set(m_rec["snippets"].keys()) == {
            "fineweb_prose",
            "nemotron_python",
            "nemotron_cpp",
            "enwik8_multilingual",
            "algo_carry_add",
            "algo_var_bind",
        }
        assert "|[r=" in m_rec["snippets"]["fineweb_prose"]["rendered_map"]

    # Exp 6: CPU flat depth-1 conditional plan + causality + 3B VRAM matrix
    e6 = json.loads((out_dir / "exp6_decode_2d.json").read_text(encoding="utf-8"))
    assert e6["decode_2d"]["stage1_plan"]["max_conditional_depth"] == 1
    assert e6["decode_2d"]["stage2_plan"]["max_conditional_depth"] == 1
    assert e6["decode_2d"]["causality_f64"]["strictly_causal"] is True
    assert e6["decode_2d"]["r1_nonlooped_equivalence_f64"]["exact_match"] is True
    assert len(e6["vram_3b_matrix"]) == 4

    # Resume idempotency: second run with --resume skips everything cleanly & fast!
    t0 = time.perf_counter()
    rc2 = _re.main(["--exp", "all", "--cpu-smoke", "--resume", "--out-dir", str(out_dir)])
    resume_s = time.perf_counter() - t0
    assert rc2 == 0
    assert resume_s < 10.0, f"Expected fast resume skip, took {resume_s:.2f}s"


def test_v3_causality_guard_and_sample_std() -> None:
    # _mean_std uses unbiased sample_std (ddof=1)
    st = _re._mean_std([1.0, 3.0])
    assert st["ddof"] == 1
    assert st["mean"] == pytest.approx(2.0)
    assert st["sample_std"] == pytest.approx(math.sqrt(2.0))
    assert st["std"] == pytest.approx(math.sqrt(2.0))

    # Fail-closed causality guard refuses non-causal legacy modes even when allow_noncausal_legacy=True
    for bad_dm in ("entropy_coupled", "entropy_coupled_v2"):
        cfg_bad = _re.make_experiment_config(
            "looped_hnet1_smol",
            scale="tiny_ci",
            budget="iso_flop",
            cpu_smoke=True,
            steps=2,
            depth_mode=bad_dm,
            allow_noncausal_legacy=True,
        )
        with pytest.raises(ValueError, match="causality guard refused"):
            _re.assert_strictly_causal_v3_config(cfg_bad)
        with pytest.raises(ValueError, match="refused"):
            _re._resolve_v3_winner(out_dir=ROOT / "results", winner_mode=bad_dm)
        with pytest.raises(ValueError, match="refused"):
            _rm._build_b200_v3_config("looped_hnet1_smol_v3", v3_depth_mode=bad_dm)


def test_r109_v3_cli_cpu_smoke_all_modes(tmp_path: Path) -> None:
    out_dir = tmp_path / "v3_smoke"

    # 1. hw_prof_v3 (all arms including bpe_smol v4k/v16k, pdl, bf16_actgrad, l2_persist, mcap125, mxfp8, hnet1)
    rc_hw = _re.main(["--exp", "hw_prof_v3", "--cpu-smoke", "--out-dir", str(out_dir)])
    assert rc_hw == 0
    hw_doc = json.loads((out_dir / _re.V3_RECEIPT_FILES["hw_prof_v3"]).read_text(encoding="utf-8"))
    for arm in (
        "bpe_smol_v4096_base",
        "bpe_smol_v16384_opt",
        "looped_hnet1_v3_base",
        "looped_hnet1_v3_pdl",
        "looped_hnet1_v3_bf16_actgrad",
        "looped_hnet1_v3_l2_persist",
        "looped_hnet1_v3_mcap125",
        "looped_hnet1_v3_mxfp8",
        "hnet1_smol_v3_opt",
    ):
        assert arm in hw_doc["profiles"], f"Missing hw_prof_v3 arm {arm}"
        p = hw_doc["profiles"][arm]
        assert p["theoretical_mflops_per_byte"] > 0.0
        assert p["actual_gpu_mflops_per_byte"] >= p["theoretical_mflops_per_byte"]
        assert p["causality_guard"]["strictly_causal"] is True
        assert p["causality_guard"]["max_prefix_diff"] == 0.0

    # Single-arm --nsys-target 3-step capture mode
    rc_nsys = _re.main(
        [
            "--exp",
            "hw_prof_v3",
            "--cpu-smoke",
            "--out-dir",
            str(out_dir),
            "--nsys-target",
            "looped_hnet1_v3_mcap125",
        ]
    )
    assert rc_nsys == 0
    assert (out_dir / "exp5_v3_nsys_looped_hnet1_v3_mcap125.json").is_file()

    # 2. 2v3 (all 8 strictly causal depth & outer-skip arms + r_test sweep!)
    rc_2v3 = _re.main(
        [
            "--exp",
            "2v3",
            "--cpu-smoke",
            "--steps-override",
            "2",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc_2v3 == 0
    e2v3 = json.loads((out_dir / _re.V3_RECEIPT_FILES["2v3"]).read_text(encoding="utf-8"))
    assert len(e2v3["runs"]) == 8
    assert e2v3["summary"]["recommended_winner"] is not None
    for r in e2v3["runs"].values():
        assert r["nan_count"] == 0
        assert r["enable_pdl"] is True
        assert r["act_grad_dtype"] == "bfloat16"
        assert r["causality_guard"]["strictly_causal"] is True
        assert "final_overflow_frac_full_rows" in r
        assert "peak_midrun_overflow_frac" in r
        assert len(r["f_trajectory"]) >= 2
        assert r["theoretical_mflops_per_byte"] > 0.0
        assert r["actual_gpu_mflops_per_byte"] >= r["theoretical_mflops_per_byte"]
        assert set(r["r_test_sweep"].keys()) == {"r1", "r2", "r4", "r6"}

    # 3. 1av3 (2 seeds in smoke -> exercises Trainer.reset_weights(..., seed=s), sample_std ddof=1, iso checkpoints)
    rc_1av3 = _re.main(
        [
            "--exp",
            "1av3",
            "--cpu-smoke",
            "--steps-override",
            "2",
            "--seeds",
            "0,1",
            "--v3-winner-mode",
            "causal_pchunk_depth",
            "--v3-winner-overrides",
            '{"residual_proj_lr_scale": 0.25}',
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc_1av3 == 0
    e1av3 = json.loads((out_dir / _re.V3_RECEIPT_FILES["1av3"]).read_text(encoding="utf-8"))
    assert len(e1av3["runs"]) == 10  # 5 arms x 2 seeds
    for arm in ("bpe_smol", "bpe_smol_lr2x", "looped_bpe_smol", "hnet1_smol", "looped_hnet1_smol_v3"):
        assert arm in e1av3["summary"]
        assert e1av3["summary"][arm]["domains"]["mixed_val"]["ddof"] == 1
        assert e1av3["summary"][arm]["domains"]["mixed_val"]["n"] == 2
        assert "sample_std" in e1av3["summary"][arm]["domains"]["mixed_val"]
    assert set(e1av3["iso_checkpoints"].keys()) == {"iso_byte", "iso_actual_gpu_flop", "iso_wall_clock"}

    # 4. 1bv3 (canonical enwik8 v3 + iso_byte / iso_actual_gpu_flop / iso_wall_clock)
    rc_1bv3 = _re.main(
        [
            "--exp",
            "1bv3",
            "--cpu-smoke",
            "--steps-override",
            "2",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc_1bv3 == 0
    e1bv3 = json.loads((out_dir / _re.V3_RECEIPT_FILES["1bv3"]).read_text(encoding="utf-8"))
    assert len(e1bv3["runs"]) == 5
    assert "iso_byte" in e1bv3 and "iso_actual_gpu_flop" in e1bv3 and "iso_wall_clock" in e1bv3
    for r in e1bv3["runs"].values():
        assert math.isfinite(r["eval"]["enwik8_val"]["bpb"])
        assert math.isfinite(r["eval"]["enwik8_test"]["bpb"])

    # 5. 1cv3 (byte-matched algorithmic OOD + rope_pos_jitter=128 + r_test sweep)
    rc_1cv3 = _re.main(
        [
            "--exp",
            "1cv3",
            "--cpu-smoke",
            "--steps-override",
            "2",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc_1cv3 == 0
    e1cv3 = json.loads((out_dir / _re.V3_RECEIPT_FILES["1cv3"]).read_text(encoding="utf-8"))
    assert len(e1cv3["runs"]) == 4
    for r in e1cv3["runs"].values():
        assert r["target_train_bytes"] > 0
        assert r["byte_match_ratio"] > 0.0
        for sp in ("id", "ood"):
            assert math.isfinite(r["algorithmic_eval"]["splits"][sp]["all"]["answer_bpb"])
    assert set(e1cv3["runs"]["exp1cv3_looped_hnet1_smol_v3"]["r_test_sweep"].keys()) == {"r1", "r4", "r6"}


def test_run_modal_dry_run_gate1_opt_and_crossover_v3(tmp_path: Path) -> None:
    out_g1 = tmp_path / "gate1_dry.json"
    rc_g1 = _rm.main(["--dry-run", "--mode", "gate1_opt", "--json-out", str(out_g1)])
    assert rc_g1 == 0
    g1 = json.loads(out_g1.read_text(encoding="utf-8"))
    assert g1["mode"] == "gate1_opt"
    assert g1["modal_spend_usd"] == 0.0
    assert g1["torch_imported"] is False
    assert g1["clc_and_mxfp8_plan"]["clc_tile_schedule"] == "clc"
    assert len(g1["clc_and_mxfp8_plan"]["mxfp8_programs_planned"]) == 6
    assert all(v["strictly_causal"] for v in g1["variants"])

    out_xv3 = tmp_path / "crossover_v3_dry.json"
    rc_xv3 = _rm.main(
        [
            "--dry-run",
            "--mode",
            "crossover_v3",
            "--target-bytes",
            "200000000",
            "--v3-depth-mode",
            "causal_pchunk_depth",
            "--json-out",
            str(out_xv3),
        ]
    )
    assert rc_xv3 == 0
    xv3 = json.loads(out_xv3.read_text(encoding="utf-8"))
    assert xv3["mode"] == "crossover_v3"
    assert xv3["modal_spend_usd"] == 0.0
    assert xv3["torch_imported"] is False
    assert xv3["batch_size"] == 16
    assert xv3["planned_byte_steps"] == 6104
    assert [v["variant"] for v in xv3["variants"]] == ["bpe_smol", "hnet1_smol", "looped_hnet1_smol_v3"]
    assert xv3["variants"][0]["peak_lr"] == pytest.approx(1e-3)
    assert xv3["variants"][1]["peak_lr"] == pytest.approx(5e-4)
    assert xv3["variants"][2]["peak_lr"] == pytest.approx(5e-4)
    assert xv3["bundle_manifest"]["tokenizer_file"] == "bpe_v16384.json"
    assert xv3["v3_config"]["r_test_values"] == [1, 2, 3, 4, 6, 8, 12]
