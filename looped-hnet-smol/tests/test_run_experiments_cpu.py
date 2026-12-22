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
    for path in (ROOT / "run_experiments.py", Path(__file__).resolve()):
        assert _ast_forbidden_imports(path) == [], f"Forbidden imports in {path}"
    assert "torch" not in sys.modules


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
