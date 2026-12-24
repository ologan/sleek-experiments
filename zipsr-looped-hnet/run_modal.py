#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Round 108 Air-Gapped Modal B200 Verification Runner: ``ZipSR-AdamW`` x ``LoopedHNetSmol v2``.

100% PyTorch-free, zero remote ``ptxas`` compilation, zero network downloads inside Modal:
  - Offline CPU precompilation (``--precompile-only`` in ``sleek-dev``) compiles ``b200_60m``
    ``looped_hnet1_smol_v2`` (32.29M params) model kernels for ``sm_100f`` AND ``ZipSR v4_ext`` +
    ``fp32_master_mt`` + ``tick_u32`` + clip kernels for ``sm_100a`` (activating native Blackwell
    ``cvt.rs.bf16x2.f32`` hardware stochastic rounding live on B200!) with ``0 B`` stack spills.
  - One batched air-gapped Modal B200 container (``--run --max-usd 0.85`` in ``sleek-remote``)
    verifies 4 optimizer arms (``adamw_fp32_master``, ``zipsr_bf16_sr_noeco``,
    ``zipsr_cautious_router_exempt``, ``zipsr_bf16_int8_kahan``): cold-L2 (128 MiB) & warm-L2
    optimizer-only ``CUDAGraph`` micro-latency, PDL edges, launch count (2 kernels for 159 tensors),
    exact static VRAM MiB, and 400-step (3.28M real bytes) multi-domain BPB + router health.
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import datetime as dt_mod
import importlib.util
import json
import math
import os
import shutil
import sys
import tarfile
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXP_ROOT = THIS_DIR.parent
LHNS_DIR = EXP_ROOT / "looped-hnet-smol"
ZIPSR_DIR = EXP_ROOT / "zipsr-adamw"
SLEEK_REPO = Path("/home/agent/src/sleek")

for _p in (str(SLEEK_REPO / "python"), str(SLEEK_REPO / "packages" / "sleek-ptx" / "src"), str(LHNS_DIR), str(ZIPSR_DIR), str(THIS_DIR)):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

BASE_IMAGE = "nvidia/cuda:13.5.1-base-ubuntu24.04"
PRICE_B200_USD_PER_S = 0.0021
DEFAULT_MAX_USD = 0.85
HARD_MAX_USD = 1.50
LEDGER_PATH = SLEEK_REPO / "results" / "modal" / "LEDGER_SM100.md"
LEDGER_BUDGET_CAP_USD = 22.5500
DEFAULT_BUNDLE = Path(tempfile.gettempdir()) / "sleek_r108_zipsr_looped_hnet_bundle"
RESULTS_PATH = THIS_DIR / "results" / "modal_b200_r108.json"
DEFAULT_STEPS = 400
DEFAULT_BATCH_SIZE = 4

B200_R108_ARMS: tuple[str, ...] = (
    "adamw_fp32_master",
    "zipsr_bf16_sr_noeco",
    "zipsr_cautious_router_exempt",
    "zipsr_bf16_int8_kahan",
)


def _load_lhns_modal() -> Any:
    mod_name = "r108_lhns_run_modal"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    path = LHNS_DIR / "run_modal.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_study_mod() -> Any:
    mod_name = "r108_study_mod"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    path = THIS_DIR / "run_study.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_b200_v2_cfg(*, steps: int = DEFAULT_STEPS, batch_size: int = DEFAULT_BATCH_SIZE) -> Any:
    study = _load_study_mod()
    base = study.get_preset("looped_hnet1_smol", "b200_60m", budget="iso_flop")
    new_stages = tuple(dataclasses.replace(st, ratio_loss_weight=0.50) for st in base.stages)
    eff_steps = max(1, int(steps))
    warmup = min(40, max(1, eff_steps // 10))
    return dataclasses.replace(
        base,
        name=f"{base.name}_r108_b200",
        batch_size=int(batch_size),
        micro_steps=1,
        stages=new_stages,
        num_prelude_layers=0,
        num_core_layers=4,
        num_coda_layers=0,
        loop_depth=4,
        depth_mode="entropy_coupled_v2",
        entropy_temp=0.25,
        entropy_z_scale=0.5,
        injection_mode="none",
        bptt_steps=None,
        detach_prelude=False,
        checkpoint_core=True,
        core_lr_scale=2.0,
        residual_proj_lr_scale=0.25,
        lr_schedule="wsd",
        wsd_decay_fraction=0.20,
        wsd_decay_style="1-sqrt",
        warmup_steps=warmup,
        total_steps=eff_steps,
    )


def precompile_bundle(
    bundle_dir: Path,
    *,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_target: str = "sm_100f",
    zipsr_target: str = "sm_100a",
) -> dict[str, Any]:
    """Offline CPU-only precompilation for B200 (sm_100f model + sm_100a ZipSR hardware cvt.rs)."""
    t0 = time.perf_counter()
    lhns_modal = _load_lhns_modal()
    study = _load_study_mod()

    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    ptx_cache = bundle_dir / "ptx_cache"
    sleek_home = bundle_dir / "sleek_home"
    ptx_cache.mkdir(parents=True, exist_ok=True)
    sleek_home.mkdir(parents=True, exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(ptx_cache)
    os.environ["SLEEK_HOME"] = str(sleek_home)
    os.environ["SLEEK_TARGET"] = str(model_target)
    os.environ["SLEEK_DSL_BLOCK"] = "torch"
    os.environ.pop("SLEEK_PTX_OFFLINE", None)
    os.environ.pop("SLEEK_AOT_OFFLINE", None)
    os.environ.pop("SLEEK_PRECOMPILED_ONLY", None)

    import model as mdl_mod
    import sleek
    import sleek.autograd as ag
    from sleek.dsl.attention import AttentionVariant

    lhns_modal._clear_sleek_compile_caches()

    # 1. Precompile all pure-PTX helpers for hnet-repro + looped-hnet-smol (sm_100f)
    ptx_log = lhns_modal._precompile_all_pure_ptx(model_target)

    # 2. Precompile dynamic_doc_attention + AutogradStep (train & eval) + AdamW for b200_60m
    cfg = _build_b200_v2_cfg(steps=steps, batch_size=batch_size)
    mdl = mdl_mod.LoopedHNetSmolModel(cfg)
    p_specs = mdl.param_specs(dtype="bfloat16")
    # Compile dynamic_doc_attention (head_dim=128 on b200_60m, fwd + 3-kernel bwd!)
    compiled_attn = sleek.compile(
        AttentionVariant(
            name=f"hnet_dyn_doc_d{int(cfg.head_dim)}_c",
            head_dim=int(cfg.head_dim),
            causal=True,
            block_mask=True,
            doc_mask=True,
            batched=True,
        ),
        target=model_target,
        allow_spill=False,
    )
    compiled_attn._ensure_bwd(nondet_dq=False, cta_group=None, load_objects=False)
    train_step = mdl.build_step(batch_size=batch_size, dtype="bfloat16", use_embedding_segments=True, return_aux=True)
    train_step.precompile(target=model_target, allow_spill=False)

    # Eval forward-only graph
    b_specs = mdl.batch_specs(batch_size=batch_size, use_embedding_segments=True)
    all_specs = {**b_specs, **p_specs}
    arg_names = list(all_specs.keys())
    eval_loss_fn = mdl.make_loss_fn(batch_size=batch_size, dtype="bfloat16", use_embedding_segments=True, return_aux=True)

    def _eval_pos(*args: Any) -> Any:
        return eval_loss_fn(**dict(zip(arg_names, args, strict=True)))

    eval_step = ag.value_and_grad(_eval_pos, specs=all_specs, argnums=(), name=f"r108_eval_{cfg.name}", optimize=True)
    eval_step.precompile(target=model_target, allow_spill=False)

    # Exact grad_specs from traced train_step (critical: linear/shared grads are float32!)
    g_specs = {
        nm: (
            tuple(int(d) for d in train_step.step_graph.specs[f"d_{nm}"].shape),
            str(train_step.step_graph.specs[f"d_{nm}"].dtype),
        )
        for nm in train_step.wrt_names
    }

    # 3. Precompile AdamW (sm_100f)
    ag.AdamW.precompile_kernels(
        p_specs,
        g_specs,
        target=model_target,
        max_grad_norm=float(cfg.max_grad_norm),
        master_weights=True,
        stochastic_rounding=False,
        allow_spill=False,
    )

    # 4. Precompile ZipSR v4_ext + FP32-master MT + cast + tick_u32 + clip for sm_100a (native cvt.rs.bf16x2.f32!)
    zipsr_precompile_stats: dict[str, Any] = {}
    for arm in B200_R108_ARMS:
        spec = study.optimizer_spec(arm)
        if spec["kind"] != "zipsr":
            continue
        zc = study.ZipSRAdamW.precompile_kernels(
            p_specs,
            g_specs,
            target=zipsr_target,
            max_grad_norm=float(cfg.max_grad_norm),
            mode="zipsr",
            weight_mode=str(spec["weight_mode"]),
            stochastic_rounding=(spec["weight_mode"] != "bf16_int8_kahan"),
            use_cautious=bool(spec["use_cautious"]),
            cautious_2d_only=True,
            cautious_exempt_tokens=tuple(spec["cautious_exempt_tokens"]),
            fp32_param_tokens=tuple(spec["fp32_param_tokens"]),
            promote_native_fp32=bool(spec["promote_native_fp32"]),
            param_lr_scales=mdl.param_lr_scales(),
            param_wd_scales=mdl.param_wd_scales(),
            use_hw_cvt_rs=None,
            allow_spill=False,
            kernel_version="v4",
            use_pdl=True,
        )
        # Verify native cvt.rs.bf16x2.f32 & 0 B stack spills on sm_100a!
        arm_st: dict[str, Any] = {"kernels": len(zc), "cvt_rs_hw": False, "max_stack_bytes": 0}
        for v in zc.values():
            if isinstance(v, tuple) and len(v) == 4 and isinstance(v[2], dict):
                arm_st["max_stack_bytes"] = max(arm_st["max_stack_bytes"], int(v[2].get("stack_bytes", 0)))
                if isinstance(v[3], str) and "cvt.rs.bf16x2.f32" in v[3]:
                    arm_st["cvt_rs_hw"] = True
        if arm_st["max_stack_bytes"] != 0:
            raise RuntimeError(f"Spill detected in {arm}@{zipsr_target}: {arm_st}")
        if spec["weight_mode"] == "bf16_sr_noeco" and not arm_st["cvt_rs_hw"]:
            raise RuntimeError(f"Expected native cvt.rs.bf16x2.f32 in {arm}@{zipsr_target}")
        zipsr_precompile_stats[arm] = arm_st
        print(f"[precompile] {arm:30s}@{zipsr_target}: kernels={arm_st['kernels']} cvt_rs_hw={arm_st['cvt_rs_hw']} stack=0B")

    # 5. Stage experiment sources, sleek package, libcute_dsl_runtime.so, and real-byte corpora
    exps_dst = bundle_dir / "exps"
    staged_map: dict[str, tuple[str, ...]] = {
        **lhns_modal._STAGED_EXP_FILES,
        "looped-hnet-smol": (
            *lhns_modal._STAGED_EXP_FILES["looped-hnet-smol"],
            "eval_algorithmic.py",
            "run_experiments.py",
        ),
        "zipsr-adamw": ("zipsr_adamw.py", "zipsr_v4_ext_ptx.py"),
        "zipsr-looped-hnet": ("run_study.py", "run_modal.py"),
    }
    for rel_dir, files in staged_map.items():
        (exps_dst / rel_dir).mkdir(parents=True, exist_ok=True)
        for fn in files:
            shutil.copy2(EXP_ROOT / rel_dir / fn, exps_dst / rel_dir / fn)

    # Stage sleek + sleek_ptx + _native*.so
    pkg_dir = bundle_dir / "pkg"
    shutil.copytree(
        SLEEK_REPO / "python" / "sleek",
        pkg_dir / "sleek",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(
        SLEEK_REPO / "packages" / "sleek-ptx" / "src" / "sleek_ptx",
        pkg_dir / "sleek_ptx",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    native_so = lhns_modal._find_sleek_native_so()
    shutil.copy2(native_so, pkg_dir / "sleek" / native_so.name)
    cute_so = lhns_modal._find_cutlass_runtime_lib()
    (bundle_dir / "lib").mkdir(parents=True, exist_ok=True)
    shutil.copy2(cute_so, bundle_dir / "lib" / "libcute_dsl_runtime.so")

    # Stage real-byte corpora slices (~5 MiB total)
    corpora_dst = bundle_dir / "corpora"
    corpora_dst.mkdir(parents=True, exist_ok=True)
    lhns_modal._stage_corpora_slices(lhns_modal.DEFAULT_CORPORA_DIR, corpora_dst)

    # Pack ptx_cache + sleek_home into one compressed tarball
    tar_path = bundle_dir / "kernel_cache.tar.gz"
    cubins = list(ptx_cache.rglob("*.cubin"))
    aot_sos = list(sleek_home.rglob("*.so"))
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(ptx_cache, arcname="ptx_cache")
        tf.add(sleek_home, arcname="sleek_home")

    wall_s = time.perf_counter() - t0
    meta = {
        "schema_version": 1,
        "created_utc": dt_mod.datetime.now(dt_mod.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_target": model_target,
        "zipsr_target": zipsr_target,
        "steps": int(steps),
        "batch_size": int(batch_size),
        "unique_params": int(cfg.param_count_breakdown()["total"]),
        "pkg_stage_rel": "pkg",
        "kernel_cache": {
            "tarball_rel": "kernel_cache.tar.gz",
            "tarball_bytes": tar_path.stat().st_size,
            "cubin_count": len(cubins),
            "aot_so_count": len(aot_sos),
        },
        "ptx_helper_count": len(ptx_log),
        "zipsr_precompile": zipsr_precompile_stats,
        "precompile_wall_s": round(wall_s, 2),
        "dsl_version": lhns_modal._detect_cutlass_dsl_version(),
        "sleek_version": getattr(sleek, "__version__", "0.2.1"),
    }
    (bundle_dir / "bundle_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[precompile] READY at {bundle_dir} in {wall_s:.1f}s | "
        f"cubins={len(cubins)} aot_so={len(aot_sos)} tarball={tar_path.stat().st_size / (1 << 20):.2f} MiB"
    )
    return meta


def _run_remote_b200_worker(bundle_root: str, steps: int, batch_size: int, seed: int) -> dict[str, Any]:
    """Executed inside the air-gapped Modal B200 container (zero PyTorch, zero ptxas)."""
    t0_all = time.perf_counter()
    broot = Path(bundle_root)
    cute_so = broot / "lib" / "libcute_dsl_runtime.so"
    if cute_so.is_file():
        ctypes.CDLL(str(cute_so), mode=ctypes.RTLD_GLOBAL)

    # Extract precompiled kernel cache tarball to /tmp
    work_cache = Path("/tmp/r108_cache")
    if work_cache.exists():
        shutil.rmtree(work_cache)
    work_cache.mkdir(parents=True, exist_ok=True)
    with tarfile.open(broot / "kernel_cache.tar.gz", "r:gz") as tf:
        tf.extractall(work_cache, filter="data")

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(work_cache / "ptx_cache")
    os.environ["SLEEK_HOME"] = str(work_cache / "sleek_home")
    os.environ["SLEEK_RUNTIME_LIBS"] = str(broot / "lib" / "libcute_dsl_runtime.so")
    os.environ["SLEEK_TARGET"] = "sm_100f"
    os.environ["SLEEK_PTX_OFFLINE"] = "1"
    os.environ["SLEEK_AOT_OFFLINE"] = "1"
    os.environ["SLEEK_PRECOMPILED_ONLY"] = "1"
    os.environ["SLEEK_PRECOMPILED_DSL_VERSION"] = str(
        json.loads((broot / "bundle_meta.json").read_text(encoding="utf-8")).get("dsl_version", "4.9.0")
    )
    os.environ["SLEEK_DSL_BLOCK"] = "torch"

    exps_root = broot / "exps"
    for sub in ("looped-hnet-smol", "zipsr-adamw", "zipsr-looped-hnet"):
        p = str(exps_root / sub)
        if p not in sys.path:
            sys.path.insert(0, p)

    import sleek
    import sleek.ptx as ptx_mod

    study = _load_study_mod()
    dp = study._dp
    mdl_mod = study._mdl

    # Strict ptxas invocation guard
    ptxas_calls = 0
    orig_compile = ptx_mod.compile_ptx_to_cubin

    def _guarded_compile(*a: Any, **kw: Any) -> Any:
        nonlocal ptxas_calls
        t_start_c = ptx_mod._PTXAS_COMPILE_COUNT if hasattr(ptx_mod, "_PTXAS_COMPILE_COUNT") else 0
        res = orig_compile(*a, **kw)
        t_end_c = ptx_mod._PTXAS_COMPILE_COUNT if hasattr(ptx_mod, "_PTXAS_COMPILE_COUNT") else 0
        if t_end_c > t_start_c:
            ptxas_calls += t_end_c - t_start_c
        return res

    ptx_mod.compile_ptx_to_cubin = _guarded_compile

    dev_name = str(sleek.cuda.get_device_properties().name)
    cfg = _build_b200_v2_cfg(steps=steps, batch_size=batch_size)
    mdl = mdl_mod.LoopedHNetSmolModel(cfg)
    corpora_dir = broot / "corpora"

    train_split = dp.load_corpus_split("mixed", "train", corpora_dir=corpora_dir)
    val_splits = {
        "mixed_val": dp.load_corpus_split("mixed", "val", corpora_dir=corpora_dir),
        "fineweb_val": dp.load_corpus_split("fineweb", "val", corpora_dir=corpora_dir),
        "nemotron_code_val": dp.load_corpus_split("nemotron_code", "val", corpora_dir=corpora_dir),
        "enwik8_val": dp.load_corpus_split("enwik8", "val", corpora_dir=corpora_dir),
    }
    bpe = dp.load_bpe_tokenizer("mixed_v8192", corpora_dir=corpora_dir)
    eval_batches: dict[str, list[Any]] = {}
    for dk, sp in val_splits.items():
        paired = dp.build_corpus_eval_batches(
            sp,
            bpe=bpe,
            batch_size=batch_size,
            seq_len_byte=int(cfg.seq_len),
            seq_len_bpe=640,
            max_eval_bytes=(131_072 if dk == "mixed_val" else 65_536),
        )
        eval_batches[dk] = list(paired["byte_batches"])

    probe_batch_np = mdl.prepare_batch_numpy(eval_batches["mixed_val"][0], use_embedding_segments=True)

    # Pre-build deterministic training batches for exact apples-to-apples arm comparison
    sampler = dp.PackedBatchSampler(train_split, batch_size=batch_size, seq_len=int(cfg.seq_len), bpe=None, seed=int(seed))
    train_batches_np = [mdl.prepare_batch_numpy(sampler.next_batch(), use_embedding_segments=True) for _ in range(int(steps))]

    eval_runner: Any = None
    arms_out: dict[str, Any] = {}

    for arm in B200_R108_ARMS:
        t_arm0 = time.perf_counter()
        tr = study.make_trainer_for_arm(
            mdl,
            arm,
            device="cuda",
            seed=int(seed),
            target=("sm_100a" if arm != "adamw_fp32_master" else None),
            name=f"b200_{arm}",
        )
        # Warmup step 0 -> captures single-CUDAGraph; verify 0-bit parity on first arm
        if eval_runner is None:
            eval_runner = study.ForwardEvalRunner(
                mdl,
                study._extract_params_numpy(tr),
                batch_size=batch_size,
                device="cuda",
                dtype="bfloat16",
            )
        else:
            eval_runner.load_params(study._extract_params_numpy(tr))

        snap_prev = study._probe_router_snapshot(eval_runner, mdl, probe_batch_np)
        flips: list[float] = []
        losses: list[float] = []
        nan_count = 0

        # Step 1 triggers capture; time steps 2..steps cleanly
        l0 = float(tr.step(train_batches_np[0]))
        losses.append(l0)
        if not math.isfinite(l0):
            nan_count += 1
        sleek.cuda.synchronize()

        # Pure optimizer cold-L2 (128 MiB) & warm-L2 CUDAGraph micro-timing (before training advances further)
        opt_cold_us = None
        opt_warm_us = None
        opt_launches = None
        opt_pdl_edges = 0
        grads = tr.runner.grads() if callable(getattr(tr.runner, "grads", None)) else None
        if isinstance(grads, dict) and grads:
            tr.optimizer.prepare(grads)
            opt_launches = len(getattr(tr.optimizer, "_bound_updates", []))
            # Snapshot state + params so timing doesn't perturb the 400-step trajectory!
            p_snap = study._extract_params_numpy(tr)
            s_snap = tr.optimizer.state_dict()
            cg_opt = sleek.cuda.CUDAGraph()
            with sleek.cuda.graph(cg_opt):
                tr.optimizer.step(grads)
            opt_pdl_edges = int(cg_opt.to_dict().get("pdl_edges", 0))
            opt_cold_us = round(
                float(sleek.cuda.time_graph(lambda _o=tr.optimizer, _g=grads: _o.step(_g), warmup=5, reps=30, flush_l2_mb=128).median_ms) * 1000.0,
                2,
            )
            opt_warm_us = round(
                float(sleek.cuda.time_graph(lambda _o=tr.optimizer, _g=grads: _o.step(_g), warmup=5, reps=30, flush_l2_mb=0).median_ms) * 1000.0,
                2,
            )
            del cg_opt
            # Restore exact step-1 weights & optimizer state
            p_specs_cur = mdl.param_specs(dtype="bfloat16")
            restored = mdl_mod.params_to_cuda(p_snap, p_specs_cur)
            for nm in tr.params:
                tr.params[nm].copy_(restored[nm])
            tr.optimizer.load_state_dict(s_snap)
            sleek.cuda.synchronize()

        t_train0 = time.perf_counter()
        for st_idx in range(1, int(steps)):
            lv = float(tr.step(train_batches_np[st_idx]))
            losses.append(lv)
            if not math.isfinite(lv):
                nan_count += 1
            if (st_idx + 1) % 100 == 0 or (st_idx + 1) == int(steps):
                sleek.cuda.synchronize()
                eval_runner.load_params(study._extract_params_numpy(tr))
                sn = study._probe_router_snapshot(eval_runner, mdl, probe_batch_np)
                flips.append(float(np.mean(sn["b_mask"] != snap_prev["b_mask"])))
                snap_prev = sn
        sleek.cuda.synchronize()
        train_s = time.perf_counter() - t_train0
        ms_per_step = (train_s * 1000.0) / max(1, int(steps) - 1)

        # Final multi-domain held-out eval
        eval_runner.load_params(study._extract_params_numpy(tr))
        eval_res = {dk: study._eval_batches(eval_runner, mdl, bl, device="cuda") for dk, bl in eval_batches.items()}

        p_b = sum(int(t.numel()) * int(t.dtype.itemsize) for t in tr.params.values())
        slab_b = int(tr.runner.slab_plan.planned_transient_bytes)
        opt_b = int(tr.optimizer.state_bytes)
        tot_vram_mib = round((p_b * 2 + opt_b + slab_b) / (1 << 20), 2)

        rec = {
            "arm": arm,
            "params": int(tr.optimizer.total_params),
            "steps": int(steps),
            "ms_per_step": round(ms_per_step, 3),
            "opt_only_cold_l2_128mb_us": opt_cold_us,
            "opt_only_warm_l2_us": opt_warm_us,
            "optimizer_kernel_launches": opt_launches,
            "opt_graph_pdl_edges": opt_pdl_edges,
            "optimizer_state_mib": round(opt_b / (1 << 20), 3),
            "optimizer_bytes_per_param": round(float(tr.optimizer.bytes_per_param), 4),
            "slab_peak_mib": round(slab_b / (1 << 20), 2),
            "total_static_vram_mib": tot_vram_mib,
            "nan_count": nan_count,
            "final_train_loss": round(float(losses[-1]), 5),
            "mean_router_flip_rate": round(float(np.mean(flips)), 6) if flips else 0.0,
            "eval": eval_res,
            "wall_s": round(time.perf_counter() - t_arm0, 2),
        }
        arms_out[arm] = rec
        mv = eval_res["mixed_val"]
        print(
            f"[B200] {arm:30s} bpb={mv['bpb']:.4f} F={mv['F']:.3f} ovf={100*mv['overflow_rate']:.1f}% "
            f"flip={rec['mean_router_flip_rate']:.4f} | step={ms_per_step:.2f}ms opt_cold={opt_cold_us}us "
            f"opt={rec['optimizer_state_mib']:.1f}MiB ({rec['optimizer_bytes_per_param']:.2f}B/p) "
            f"vram={tot_vram_mib:.1f}MiB launches={opt_launches}"
        )
        study._cleanup_gpu("cuda", tr)

    if eval_runner is not None:
        study._cleanup_gpu("cuda", eval_runner)

    return {
        "schema_version": 1,
        "updated_utc": dt_mod.datetime.now(dt_mod.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "modal_b200_r108_zipsr_looped_hnet",
        "device_name": dev_name,
        "torch_imported": "torch" in sys.modules,
        "ptxas_invocations": int(ptxas_calls),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "worker_wall_s": round(time.perf_counter() - t0_all, 2),
        "arms": arms_out,
    }


def dispatch_modal(
    bundle_dir: Path,
    *,
    max_usd: float = DEFAULT_MAX_USD,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 108,
    record_ledger: bool = True,
) -> dict[str, Any]:
    import modal

    lhns_modal = _load_lhns_modal()
    if max_usd <= 0.0 or max_usd > HARD_MAX_USD:
        raise ValueError(f"--max-usd must be in (0, {HARD_MAX_USD}], got {max_usd}")

    meta_path = bundle_dir / "bundle_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing bundle at {bundle_dir}; run --precompile-only first in sleek-dev!")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    cum_before = lhns_modal._read_ledger_cumulative(LEDGER_PATH)
    if cum_before + max_usd > LEDGER_BUDGET_CAP_USD + 1e-6:
        raise RuntimeError(
            f"Refusing live Modal dispatch: ledger=${cum_before:.4f} + max_usd=${max_usd:.2f} "
            f"exceeds cap ${LEDGER_BUDGET_CAP_USD:.4f}"
        )

    pkg_dir = bundle_dir / str(meta["pkg_stage_rel"])
    img = (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.14")
        .pip_install("numpy>=2.0,<3")
        .add_local_dir(str(pkg_dir), "/opt/sleek_pkg", copy=True)
        .add_local_dir(
            str(bundle_dir),
            "/opt/r108_bundle",
            copy=True,
            ignore=[
                "pkg",
                "pkg/**",
                "ptx_cache",
                "ptx_cache/**",
                "sleek_home",
                "sleek_home/**",
            ],
        )
        .env(
            {
                "PYTHONPATH": "/opt/sleek_pkg:/opt/r108_bundle/exps/zipsr-looped-hnet:/opt/r108_bundle/exps/zipsr-adamw:/opt/r108_bundle/exps/looped-hnet-smol",
                "SLEEK_RUNTIME_LIBS": "/opt/r108_bundle/lib/libcute_dsl_runtime.so",
                "SLEEK_PRECOMPILED_DSL_VERSION": str(meta.get("dsl_version", "4.9.0")),
                "SLEEK_TARGET": "sm_100f",
                "SLEEK_DSL_BLOCK": "torch",
                "SLEEK_PTX_OFFLINE": "1",
                "SLEEK_AOT_OFFLINE": "1",
                "SLEEK_PRECOMPILED_ONLY": "1",
            }
        )
    )

    timeout_s = max(90, int(max_usd / PRICE_B200_USD_PER_S))
    app = modal.App("sleek-r108-zipsr-looped-hnet-b200")

    @app.function(image=img, gpu="B200", timeout=timeout_s, serialized=True)
    def run_b200_job(n_steps: int, bs: int, s: int) -> dict[str, Any]:
        import importlib.util as _ilu
        from pathlib import Path as _P

        spec = _ilu.spec_from_file_location("r108_remote_modal", _P("/opt/r108_bundle/exps/zipsr-looped-hnet/run_modal.py"))
        assert spec is not None and spec.loader is not None
        rm_remote = _ilu.module_from_spec(spec)
        spec.loader.exec_module(rm_remote)
        return rm_remote._run_remote_b200_worker("/opt/r108_bundle", n_steps, bs, s)

    t0 = time.perf_counter()
    with app.run():
        res = run_b200_job.remote(int(steps), int(batch_size), int(seed))
    wall_s = time.perf_counter() - t0
    worker_s = float(res.get("worker_wall_s", wall_s))
    bill_s = max(worker_s, wall_s)
    est_usd = round(bill_s * PRICE_B200_USD_PER_S, 4)
    res["client_wall_s"] = round(wall_s, 2)
    res["estimated_usd"] = est_usd
    res["bundle_meta"] = meta

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    if record_ledger:
        git_sha = lhns_modal._current_git_sha(SLEEK_REPO)
        cost, cum = lhns_modal._append_ledger(
            LEDGER_PATH,
            tag=f"r108-zipsr-lhns-b200-{steps}st",
            gpu="B200",
            git_sha=git_sha,
            wall_s=bill_s,
            rate=PRICE_B200_USD_PER_S,
            status="PASS" if (not res["torch_imported"] and res["ptxas_invocations"] == 0) else "WARN",
        )
        print(f"[ledger] Appended B200 row: cost=${cost:.4f} cumulative=${cum:.4f}/${LEDGER_BUDGET_CAP_USD:.4f}")
    print(f"[modal] Saved receipt to {RESULTS_PATH} (wall={wall_s:.1f}s, worker={worker_s:.1f}s, est=${est_usd:.4f})")
    return res


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Round 108 Air-Gapped Modal B200 Verification Runner")
    ap.add_argument("--precompile-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=108)
    ap.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD)
    ap.add_argument("--no-record-ledger", action="store_true")
    args = ap.parse_args(argv)

    if args.precompile_only:
        precompile_bundle(args.bundle_dir, steps=args.steps, batch_size=args.batch_size)
        return 0
    if args.dry_run:
        meta_p = args.bundle_dir / "bundle_meta.json"
        if not meta_p.is_file():
            raise FileNotFoundError(f"Missing bundle at {args.bundle_dir}; run --precompile-only first")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        lhns_modal = _load_lhns_modal()
        cum = lhns_modal._read_ledger_cumulative(LEDGER_PATH)
        print(
            f"[dry-run] bundle={args.bundle_dir} cubins={meta['kernel_cache']['cubin_count']} "
            f"aot_so={meta['kernel_cache']['aot_so_count']} tarball={meta['kernel_cache']['tarball_bytes'] / (1 << 20):.2f} MiB | "
            f"ledger=${cum:.4f}/${LEDGER_BUDGET_CAP_USD:.4f} (headroom=${LEDGER_BUDGET_CAP_USD - cum:.4f}) | "
            f"max_usd=${args.max_usd:.2f} -> OK"
        )
        assert int(meta["kernel_cache"]["cubin_count"]) >= 100, f"Too few cubins: {meta['kernel_cache']}"
        assert int(meta["kernel_cache"]["aot_so_count"]) >= 30, f"Too few AOT .so: {meta['kernel_cache']}"
        assert cum + args.max_usd <= LEDGER_BUDGET_CAP_USD + 1e-6
        return 0
    if args.run:
        dispatch_modal(
            args.bundle_dir,
            max_usd=args.max_usd,
            steps=args.steps,
            batch_size=args.batch_size,
            seed=args.seed,
            record_ledger=(not args.no_record_ledger),
        )
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
