#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Round 109 Modal Batch 3 Air-Gapped B200 Runner: ``ZipSR-AdamW v2`` x Strictly Causal ``Looped H-Net Smol v3``.

100% PyTorch-free, zero remote ``ptxas`` compilation, zero network downloads inside Modal:
  - Offline CPU precompilation (``--precompile-only`` in ``sleek-dev``) compiles ``b200_60m``
    strictly causal ``looped_hnet1_smol_v3`` (32.29M params, 123 parameter tensors with
    ``split_dt_proj=True``) model + Mamba-2 v3 + causal depth kernels for ``sm_100f`` AND
    ``ZipSR v2`` (per-element ULP Kahan, exact 2-pass PDL ``per_tensor`` Cautious, fused
    2-launch PDL MT grad-clip, ``fp32_master_mt``, ``tick_u32``) for ``sm_100a`` (activating
    native Blackwell ``cvt.rs.bf16x2.f32`` hardware stochastic rounding live on B200!) with
    ``0 B`` stack spills.
  - Stages document-aligned slices from ``/data/agent/sleek/dl/r109_corpora_300m/``
    (``mixed_train.bin`` sized for zero-repeat 100M-byte training + ``>= 1 MiB`` per-domain
    held-out evals for ``mixed_val``, ``fineweb_val``, ``nemotron_code_val``, ``enwik8_val``).
  - One batched air-gapped Modal B200 container (``--run`` in ``sleek-remote``) executes:
      1. **Isolated Palindromic Interleaved Timing (Audit SEVERE-3 fix):** Measures
         ``opt_only_cold_l2_us``, ``opt_only_warm_l2_us``, ``clip_only_cold_l2_us``, and
         ``train_step_graph_ms`` strictly via isolated ``sleek.cuda.time_graph(..., flush_l2_mb=128)``
         in palindromic ``A..F / F..A`` order (100% separated from eval/D2H probes and warmup),
         plus exact ``graph_nodes``, ``opt_graph_nodes``, ``pdl_edges``, and actual static VRAM
         (``params_mib + grads_mib + opt_mib + slab_mib``).
      2. **100M-Byte Long-Horizon Study (``BS=16, L=2048``, default ``3,052`` steps = 100.01M B):**
         6 arms (``adamw_fp32_master``, ``adamw_fp32_2x_lr``, ``zipsr_bf16_sr_noeco``,
         ``zipsr_bf16_int8_kahan``, ``zipsr_cautious_kahan_pt_router_exempt`` for full steps;
         ``zipsr_cautious_router_on`` for ``1,500`` steps H1 negative control) with all-batch
         masked ``RouterHealthAccumulator`` telemetry and ``>= 1 MiB`` per-domain held-out eval.
  - Writes receipt to ``results/modal_b200_r109_zipsr_v2.json`` and enforces
    ``torch_imported == False`` and ``ptxas_invocations == 0``.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import dataclasses
import datetime as dt_mod
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import sys
import tarfile
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXP_ROOT = THIS_DIR.parent
LHNS_DIR = EXP_ROOT / "looped-hnet-smol"
ZIPSR_DIR = EXP_ROOT / "zipsr-adamw"
SLEEK_REPO = Path("/home/agent/src/sleek")

for _p in (
    str(SLEEK_REPO / "python"),
    str(SLEEK_REPO / "packages" / "sleek-ptx" / "src"),
    str(LHNS_DIR),
    str(ZIPSR_DIR),
    str(THIS_DIR),
):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

BASE_IMAGE = "nvidia/cuda:13.5.1-base-ubuntu24.04"
PRICE_B200_USD_PER_S = 0.0021
DEFAULT_MAX_USD = 2.50
HARD_MAX_USD = 4.50
LEDGER_PATH = SLEEK_REPO / "results" / "modal" / "LEDGER_SM100.md"
LEDGER_BUDGET_CAP_USD = 25.1142
DEFAULT_CORPORA_DIR = Path("/data/agent/sleek/dl/r109_corpora_300m")
DEFAULT_BUNDLE = Path(tempfile.gettempdir()) / "sleek_r109_zipsr_looped_hnet_v2_bundle"
RESULTS_PATH = THIS_DIR / "results" / "modal_b200_r109_zipsr_v2.json"

DEFAULT_STEPS = 3052  # 3052 * 16 * 2048 = 100,007,936 bytes (100M bytes/arm)
DEFAULT_NEG_CTRL_STEPS = 1500
DEFAULT_BATCH_SIZE = 16
DEFAULT_EVAL_MIN_BYTES = 1_048_576  # >= 1 MiB per domain (mixed, fineweb, nemotron_code, enwik8)
DEFAULT_DEPTH_MODE = "causal_pchunk_depth"
DEFAULT_ACT_GRAD_DTYPE = "bfloat16"

B200_R109_ARMS: tuple[str, ...] = (
    "adamw_fp32_master",
    "adamw_fp32_2x_lr",
    "zipsr_bf16_sr_noeco",
    "zipsr_bf16_int8_kahan",
    "zipsr_cautious_kahan_pt_router_exempt",
    "zipsr_cautious_router_on",
)
# Backwards-compatible alias
B200_R108_ARMS = B200_R109_ARMS


def _load_lhns_modal() -> Any:
    mod_name = "r109_lhns_run_modal"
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
    mod_name = "r109_study_mod"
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


def _read_ledger_cap_and_cum(ledger_path: Path) -> tuple[float, float]:
    """Read cumulative Modal spend and authoritative cap from ``LEDGER_SM100.md``."""
    lhns_modal = _load_lhns_modal()
    cum = float(lhns_modal._read_ledger_cumulative(ledger_path)) if ledger_path.is_file() else 0.0
    cap = float(LEDGER_BUDGET_CAP_USD)
    if ledger_path.is_file():
        txt = ledger_path.read_text(encoding="utf-8")
        m = re.search(r"Budget cap:\s*\*\*\$([0-9]+(?:\.[0-9]+)?)\*\*", txt)
        if m:
            cap = float(m.group(1))
    return cum, cap


def _arm_steps_for(arm: str, *, full_steps: int, neg_ctrl_steps: int) -> int:
    if arm == "zipsr_cautious_router_on":
        return min(int(full_steps), max(1, int(neg_ctrl_steps)))
    return int(full_steps)


def _build_b200_v3_cfg(
    *,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    depth_mode: str = DEFAULT_DEPTH_MODE,
    v3_overrides: Mapping[str, Any] | None = None,
) -> Any:
    """Build strictly causal ``b200_60m`` Looped H-Net Smol v3 config."""
    study = _load_study_mod()
    if depth_mode in study.NONCAUSAL_LEGACY_DEPTH_MODES:
        raise ValueError(
            f"Non-causal legacy depth_mode {depth_mode!r} is forbidden in Modal Batch 3; "
            f"expected one of {study.CAUSAL_V3_DEPTH_MODES}"
        )
    base = study.get_preset("looped_hnet1_smol", "b200_60m", budget="iso_flop")
    new_stages = tuple(dataclasses.replace(st, ratio_loss_weight=0.50) for st in base.stages)
    eff_steps = max(1, int(steps))
    warmup = min(150, max(1, eff_steps // 20))
    cfg = dataclasses.replace(
        base,
        name=f"{base.name}_r109v3_b200",
        batch_size=int(batch_size),
        micro_steps=1,
        stages=new_stages,
        num_prelude_layers=0,
        num_core_layers=4,
        num_coda_layers=0,
        loop_depth=4,
        depth_mode=str(depth_mode),
        injection_mode="none",
        bptt_steps=None,
        detach_prelude=False,
        checkpoint_core=True,
        core_lr_scale=2.0,
        residual_proj_lr_scale=0.25,
        split_dt_proj=True,
        reset_ssd_on_doc=True,
        keep_residual_2d=True,
        z_loss_coeff=0.0,
        lr_schedule="wsd",
        wsd_decay_fraction=0.20,
        wsd_decay_style="1-sqrt",
        warmup_steps=warmup,
        total_steps=eff_steps,
    )
    return study.apply_v3_overrides(cfg, v3_overrides)


def _plan_r109_corpora_slices(
    corpora_src: Path,
    *,
    steps: int,
    batch_size: int,
    seq_len: int = 2048,
    eval_min_bytes: int = DEFAULT_EVAL_MIN_BYTES,
) -> list[dict[str, Any]]:
    """Compute exact document-aligned train (>= 1.15x budget) & val (>= 1 MiB/domain) slices."""
    train_budget_bytes = int(steps) * int(batch_size) * int(seq_len)
    train_target_bytes = max(4 * 1024 * 1024, math.ceil(train_budget_bytes * 1.15))
    val_target_bytes = max(int(eval_min_bytes), 1_048_576)

    specs: tuple[tuple[str, str, int, bool], ...] = (
        ("mixed", "train", train_target_bytes, True),
        ("mixed", "val", val_target_bytes, True),
        ("fineweb", "val", val_target_bytes, False),
        ("nemotron_code", "val", val_target_bytes, False),
        ("enwik8", "val", val_target_bytes, False),
    )
    plan: list[dict[str, Any]] = []
    for corpus, split, target_bytes, has_domains in specs:
        bin_p = corpora_src / f"{corpus}_{split}.bin"
        docs_p = corpora_src / f"{corpus}_{split}_docs.npy"
        doms_p = corpora_src / f"{corpus}_{split}_domains.npy"
        if not bin_p.is_file() or not docs_p.is_file():
            raise FileNotFoundError(
                f"Missing r109 corpus file {bin_p} or {docs_p}. Verify {corpora_src}."
            )
        src_bytes = int(bin_p.stat().st_size)
        ends = np.load(docs_p).astype(np.int64, copy=False)
        cap = min(src_bytes, int(target_bytes))
        k = int(np.searchsorted(ends, cap, side="left")) + 1
        k = min(max(k, 1), len(ends))
        slice_bytes = int(ends[k - 1])
        if split == "val" and slice_bytes < int(eval_min_bytes) and src_bytes >= int(eval_min_bytes):
            raise RuntimeError(
                f"Val slice {corpus}_{split} ({slice_bytes} B) < required {eval_min_bytes} B"
            )
        plan.append(
            {
                "corpus": corpus,
                "split": split,
                "source_bin": str(bin_p),
                "source_bytes": src_bytes,
                "slice_bytes": slice_bytes,
                "slice_docs": k,
                "total_docs": len(ends),
                "has_domains": bool(has_domains and doms_p.is_file()),
            }
        )

    tok_p = corpora_src / "bpe_mixed_v8192.json"
    if not tok_p.is_file():
        raise FileNotFoundError(f"Missing BPE tokenizer {tok_p}")
    plan.append(
        {
            "corpus": "tokenizer",
            "split": "v8192",
            "source_bin": str(tok_p),
            "source_bytes": int(tok_p.stat().st_size),
            "slice_bytes": int(tok_p.stat().st_size),
            "slice_docs": 0,
            "total_docs": 0,
            "has_domains": False,
        }
    )
    return plan


def _stage_r109_corpora_tarball(
    corpora_src: Path,
    bundle_dir: Path,
    *,
    steps: int,
    batch_size: int,
    seq_len: int = 2048,
    eval_min_bytes: int = DEFAULT_EVAL_MIN_BYTES,
) -> dict[str, Any]:
    """Slice document-aligned ``r109_corpora_300m`` files and pack them into ``corpora.tar.gz``."""
    plan = _plan_r109_corpora_slices(
        corpora_src,
        steps=steps,
        batch_size=batch_size,
        seq_len=seq_len,
        eval_min_bytes=eval_min_bytes,
    )
    corpora_dst = bundle_dir / "corpora"
    corpora_dst.mkdir(parents=True, exist_ok=True)
    total_raw_bytes = 0
    for item in plan:
        corpus = str(item["corpus"])
        split = str(item["split"])
        if corpus == "tokenizer":
            shutil.copy2(Path(item["source_bin"]), corpora_dst / "bpe_mixed_v8192.json")
            total_raw_bytes += int(item["slice_bytes"])
            continue
        k = int(item["slice_docs"])
        n_bytes = int(item["slice_bytes"])
        src_bin = corpora_src / f"{corpus}_{split}.bin"
        src_docs = corpora_src / f"{corpus}_{split}_docs.npy"
        src_doms = corpora_src / f"{corpus}_{split}_domains.npy"
        dst_bin = corpora_dst / f"{corpus}_{split}.bin"
        dst_docs = corpora_dst / f"{corpus}_{split}_docs.npy"
        with src_bin.open("rb") as fin, dst_bin.open("wb") as fout:
            rem = n_bytes
            while rem > 0:
                buf = fin.read(min(rem, 1 << 20))
                if not buf:
                    break
                fout.write(buf)
                rem -= len(buf)
        assert dst_bin.stat().st_size == n_bytes, f"Short slice write for {dst_bin}"
        sub_ends = np.load(src_docs).astype(np.int64, copy=False)[:k].copy()
        assert int(sub_ends[-1]) == n_bytes
        np.save(dst_docs, sub_ends)
        total_raw_bytes += dst_bin.stat().st_size + dst_docs.stat().st_size
        if item["has_domains"] and src_doms.is_file():
            dst_doms = corpora_dst / f"{corpus}_{split}_domains.npy"
            np.save(dst_doms, np.load(src_doms)[:k].copy())
            total_raw_bytes += dst_doms.stat().st_size

    tar_path = bundle_dir / "corpora.tar.gz"
    with tarfile.open(tar_path, "w:gz", compresslevel=3) as tf:
        tf.add(corpora_dst, arcname="corpora")
    return {
        "source_dir": str(corpora_src),
        "tarball_rel": "corpora.tar.gz",
        "tarball_bytes": int(tar_path.stat().st_size),
        "uncompressed_bytes": int(total_raw_bytes),
        "entries": plan,
    }


def _clear_zipsr_compile_caches(study: Any) -> None:
    """Clear public ZipSR compile LRU caches so every cubin writes cleanly into the bundle cache."""
    zmod = study._zipsr
    v4ext = getattr(zmod, "_v4_ext", None)
    for mod in (zmod, v4ext):
        if mod is None:
            continue
        for attr in dir(mod):
            fn = getattr(mod, attr, None)
            if callable(fn) and hasattr(fn, "cache_clear"):
                fn.cache_clear()


def precompile_bundle(
    bundle_dir: Path,
    *,
    steps: int = DEFAULT_STEPS,
    neg_ctrl_steps: int = DEFAULT_NEG_CTRL_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    corpora_dir: Path = DEFAULT_CORPORA_DIR,
    eval_min_bytes: int = DEFAULT_EVAL_MIN_BYTES,
    depth_mode: str = DEFAULT_DEPTH_MODE,
    v3_overrides: Mapping[str, Any] | None = None,
    act_grad_dtype: str = DEFAULT_ACT_GRAD_DTYPE,
    enable_pdl: bool = True,
    model_target: str = "sm_100f",
    zipsr_target: str = "sm_100a",
) -> dict[str, Any]:
    """Offline CPU-only warm-cache parallel precompilation for B200 (``sm_100f`` v3 model + ``sm_100a`` ZipSR v2)."""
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

    warm_home, warm_ptx = lhns_modal._resolve_warm_cache_dirs()
    saved_env = {
        k: os.environ.get(k)
        for k in (
            "CUDA_VISIBLE_DEVICES",
            "SLEEK_PTX_CUBIN_CACHE",
            "SLEEK_HOME",
            "SLEEK_TARGET",
            "SLEEK_DSL_BLOCK",
            "SLEEK_PTX_OFFLINE",
            "SLEEK_AOT_OFFLINE",
            "SLEEK_PRECOMPILED_ONLY",
        )
    }
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(warm_ptx)
    os.environ["SLEEK_HOME"] = str(warm_home)
    os.environ["SLEEK_TARGET"] = str(model_target)
    os.environ["SLEEK_DSL_BLOCK"] = "torch"
    os.environ.pop("SLEEK_PTX_OFFLINE", None)
    os.environ.pop("SLEEK_AOT_OFFLINE", None)
    os.environ.pop("SLEEK_PRECOMPILED_ONLY", None)

    try:
        import model as mdl_mod
        import sleek
        import sleek.autograd as ag
        from sleek.dsl.attention import AttentionVariant

        lhns_modal._clear_sleek_compile_caches()
        _clear_zipsr_compile_caches(study)

        cfg = _build_b200_v3_cfg(
            steps=steps,
            batch_size=batch_size,
            depth_mode=depth_mode,
            v3_overrides=v3_overrides,
        )
        mdl = mdl_mod.LoopedHNetSmolModel(cfg)
        p_specs = mdl.param_specs(dtype="bfloat16")
        b_specs = mdl.batch_specs(batch_size=batch_size, use_embedding_segments=True)
        all_specs = {**b_specs, **p_specs}
        arg_names = list(all_specs.keys())
        p_set = set(p_specs.keys())
        argnums = tuple(idx for idx, nm in enumerate(arg_names) if nm in p_set)
        loss_fn = mdl.make_loss_fn(
            batch_size=batch_size,
            dtype="bfloat16",
            use_embedding_segments=True,
            return_aux=True,
        )

        def _pos_fn(*args: Any) -> Any:
            return loss_fn(**dict(zip(arg_names, args, strict=True)))

        train_step = ag.value_and_grad(
            _pos_fn,
            specs=all_specs,
            argnums=argnums,
            name=f"r109_train_{cfg.name}",
            optimize=True,
            act_grad_dtype=str(act_grad_dtype),
        )
        eval_step = ag.value_and_grad(
            _pos_fn,
            specs=all_specs,
            argnums=(),
            name=f"r109_eval_{cfg.name}",
            optimize=True,
        )
        g_specs = {
            nm: (
                tuple(int(d) for d in train_step.step_graph.specs[f"d_{nm}"].shape),
                str(train_step.step_graph.specs[f"d_{nm}"].dtype),
            )
            for nm in train_step.wrt_names
        }
        lr_scales = mdl.param_lr_scales()
        wd_scales = mdl.param_wd_scales()
        workers = lhns_modal._bundle_max_workers()

        def _compile_attn() -> None:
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

        def _compile_zipsr_arm(arm: str, spec: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
            zc = study.ZipSRAdamW.precompile_kernels(
                p_specs,
                g_specs,
                target=zipsr_target,
                max_grad_norm=float(cfg.max_grad_norm),
                mode="zipsr",
                weight_mode=str(spec["weight_mode"]),
                stochastic_rounding=(spec["weight_mode"] != "bf16_int8_kahan"),
                use_cautious=bool(spec["use_cautious"]),
                cautious_mode=str(spec.get("cautious_mode", "per_tensor")),
                cautious_2d_only=True,
                cautious_exempt_tokens=tuple(spec["cautious_exempt_tokens"]),
                fp32_param_tokens=tuple(spec["fp32_param_tokens"]),
                promote_native_fp32=bool(spec["promote_native_fp32"]),
                param_lr_scales=lr_scales,
                param_wd_scales=wd_scales,
                use_hw_cvt_rs=None,
                allow_spill=False,
                kernel_version="v4",
                use_pdl=bool(enable_pdl),
            )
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
            return arm, arm_st

        with lhns_modal._WarmCacheTracker(warm_home, warm_ptx) as tracker:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, workers)) as pool:
                # 1. ALL base + v3 Mamba-2 + v3 model pure-PTX helpers (already compiled once inside _precompile_all_pure_ptx!)
                ptx_fut = pool.submit(lhns_modal._precompile_all_pure_ptx, model_target)
                # 2. dynamic_doc_attention + train/eval AutogradStep + AdamW + ZipSR v2 arms concurrently
                attn_fut = pool.submit(_compile_attn)
                train_fut = pool.submit(train_step.precompile, target=model_target, allow_spill=False)
                eval_fut = pool.submit(eval_step.precompile, target=model_target, allow_spill=False)
                adamw_fut = pool.submit(
                    ag.AdamW.precompile_kernels,
                    p_specs,
                    g_specs,
                    target=model_target,
                    max_grad_norm=float(cfg.max_grad_norm),
                    master_weights=True,
                    stochastic_rounding=False,
                    allow_spill=False,
                )
                zipsr_futs: list[concurrent.futures.Future[tuple[str, dict[str, Any]]]] = []
                for arm in B200_R109_ARMS:
                    spec = study.optimizer_spec(arm)
                    if spec["kind"] != "zipsr":
                        continue
                    zipsr_futs.append(pool.submit(_compile_zipsr_arm, arm, spec))

                ptx_log = ptx_fut.result()
                attn_fut.result()
                train_fut.result()
                eval_fut.result()
                adamw_fut.result()

                zipsr_precompile_stats: dict[str, Any] = {}
                for zf in zipsr_futs:
                    arm, arm_st = zf.result()
                    zipsr_precompile_stats[arm] = arm_st
                    print(
                        f"[precompile] {arm:38s}@{zipsr_target}: kernels={arm_st['kernels']} "
                        f"cvt_rs_hw={arm_st['cvt_rs_hw']} stack=0B"
                    )

            # Stage ONLY the exact manifest-referenced cubins and AOT .so entries into clean bundle_dir
            tracker.stage_into(ptx_cache, sleek_home)
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # 5. Stage experiment sources, sleek package, libcute_dsl_runtime.so, and r109_corpora_300m slices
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

    corpora_meta = _stage_r109_corpora_tarball(
        corpora_dir,
        bundle_dir,
        steps=int(steps),
        batch_size=int(batch_size),
        seq_len=int(cfg.seq_len),
        eval_min_bytes=int(eval_min_bytes),
    )

    tar_path = bundle_dir / "kernel_cache.tar.gz"
    cubins = list(ptx_cache.rglob("*.cubin"))
    aot_sos = list(sleek_home.rglob("*.so"))
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(ptx_cache, arcname="ptx_cache")
        tf.add(sleek_home, arcname="sleek_home")

    wall_s = time.perf_counter() - t0
    meta = {
        "schema_version": 2,
        "created_utc": dt_mod.datetime.now(dt_mod.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_target": model_target,
        "zipsr_target": zipsr_target,
        "depth_mode": str(cfg.depth_mode),
        "v3_overrides": dict(v3_overrides or {}),
        "act_grad_dtype": str(act_grad_dtype),
        "enable_pdl": bool(enable_pdl),
        "steps": int(steps),
        "neg_ctrl_steps": int(neg_ctrl_steps),
        "batch_size": int(batch_size),
        "seq_len": int(cfg.seq_len),
        "bytes_per_step": int(batch_size) * int(cfg.seq_len),
        "total_bytes_full_arm": int(steps) * int(batch_size) * int(cfg.seq_len),
        "eval_min_bytes": int(eval_min_bytes),
        "unique_params": int(cfg.param_count_breakdown()["total"]),
        "num_param_tensors": len(p_specs),
        "arms": list(B200_R109_ARMS),
        "pkg_stage_rel": "pkg",
        "corpora": corpora_meta,
        "kernel_cache": {
            "tarball_rel": "kernel_cache.tar.gz",
            "tarball_bytes": int(tar_path.stat().st_size),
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
        f"[precompile] READY at {bundle_dir} in {wall_s:.1f}s | tensors={len(p_specs)} "
        f"cubins={len(cubins)} aot_so={len(aot_sos)} "
        f"kcache={tar_path.stat().st_size / (1 << 20):.2f} MiB "
        f"corpora={corpora_meta['tarball_bytes'] / (1 << 20):.2f} MiB"
    )
    return meta


def _run_isolated_interleaved_timing(
    *,
    study: Any,
    mdl: Any,
    arms: Sequence[str],
    trainers: Mapping[str, Any],
    bench_batch_np: Mapping[str, np.ndarray],
    enable_pdl: bool,
    flush_l2_mb: int = 128,
) -> dict[str, dict[str, Any]]:
    """Audit SEVERE-3 fix: isolated palindromic A..F / F..A cold-L2 ``time_graph`` timing."""
    import sleek

    # Warm up every arm & load identical fixed benchmark batch into batch_slots (no H2D inside graph)
    opt_meta: dict[str, dict[str, Any]] = {}
    for arm in arms:
        tr = trainers[arm]
        for _ in range(2):
            tr.step(bench_batch_np)
        sleek.cuda.synchronize()

        grads = tr.runner.grads()
        opt = tr.optimizer
        opt.prepare(grads)

        g_train = getattr(tr.runner, "train_graph", None)
        ginfo = g_train.to_dict() if g_train is not None else {}

        cg_opt = sleek.cuda.CUDAGraph()
        with sleek.cuda.graph(cg_opt):
            opt.step(grads)
        if enable_pdl and arm.startswith("zipsr_") and sleek.cuda.graph_capabilities().get("pdl_edges", False):
            cg_opt.upgrade_pdl_edges()
        opt_ginfo = cg_opt.to_dict()
        del cg_opt

        vram = study._compute_static_vram_breakdown(tr)
        opt_meta[arm] = {
            "graph_nodes": study._graph_nodes_from_dict(ginfo),
            "pdl_edges": int(ginfo.get("pdl_edges", 0)),
            "opt_graph_nodes": study._graph_nodes_from_dict(opt_ginfo),
            "opt_graph_pdl_edges": int(opt_ginfo.get("pdl_edges", 0)),
            "optimizer_kernel_launches": len(getattr(opt, "_bound_updates", [])),
            "clip_uses_fused": bool(getattr(opt, "_clip_uses_fused", False)),
            "clip_launches": len(getattr(opt, "_bound_clip_ops", [])),
            "vram": vram,
        }

    # Palindromic interleaved order: A, B, ..., F, F, ..., B, A
    order = list(arms) + list(reversed(arms))
    samples: dict[str, dict[str, list[float]]] = {
        arm: {
            "opt_cold_us": [],
            "opt_warm_us": [],
            "clip_cold_us": [],
            "train_step_graph_ms": [],
            "train_step_pdl_graph_ms": [],
        }
        for arm in arms
    }

    for arm in order:
        tr = trainers[arm]
        opt = tr.optimizer
        grads = tr.runner.grads()

        t_opt_cold = sleek.cuda.time_graph(
            lambda _o=opt, _g=grads: _o.step(_g),
            warmup=4,
            reps=20,
            flush_l2_mb=flush_l2_mb,
        )
        t_opt_warm = sleek.cuda.time_graph(
            lambda _o=opt, _g=grads: _o.step(_g),
            warmup=4,
            reps=20,
            flush_l2_mb=0,
        )
        t_clip_cold = (
            sleek.cuda.time_graph(
                lambda _o=opt: _o._launch_clip_ops(),
                warmup=4,
                reps=20,
                flush_l2_mb=flush_l2_mb,
            )
            if getattr(opt, "_bound_clip_ops", None)
            else None
        )
        t_step_graph = sleek.cuda.time_graph(
            lambda _r=tr.runner, _o=opt, _g=grads: (_r.runner.run_eager(), _o.step(_g)),
            warmup=2,
            reps=15,
            flush_l2_mb=flush_l2_mb,
        )
        pdl_ms = (
            study._time_existing_graph_cold_l2(
                tr.runner.train_graph,
                warmup=2,
                reps=15,
                flush_l2_mb=flush_l2_mb,
            )
            if tr.runner.train_graph is not None
            else float(t_step_graph.median_ms)
        )

        samples[arm]["opt_cold_us"].append(float(t_opt_cold.median_us))
        samples[arm]["opt_warm_us"].append(float(t_opt_warm.median_us))
        samples[arm]["clip_cold_us"].append(float(t_clip_cold.median_us) if t_clip_cold is not None else 0.0)
        samples[arm]["train_step_graph_ms"].append(float(t_step_graph.median_ms))
        samples[arm]["train_step_pdl_graph_ms"].append(float(pdl_ms))

    out: dict[str, dict[str, Any]] = {}
    for arm in arms:
        s = samples[arm]
        out[arm] = {
            "interleaved_order": order,
            "flush_l2_mb": int(flush_l2_mb),
            "opt_only_cold_l2_us": round(float(statistics.median(s["opt_cold_us"])), 2),
            "opt_only_cold_l2_passes_us": [round(v, 2) for v in s["opt_cold_us"]],
            "opt_only_warm_l2_us": round(float(statistics.median(s["opt_warm_us"])), 2),
            "clip_only_cold_l2_us": round(float(statistics.median(s["clip_cold_us"])), 2),
            "train_step_graph_ms": round(float(statistics.median(s["train_step_graph_ms"])), 3),
            "train_step_graph_passes_ms": [round(v, 3) for v in s["train_step_graph_ms"]],
            "train_step_pdl_graph_ms": round(float(statistics.median(s["train_step_pdl_graph_ms"])), 3),
            **opt_meta[arm],
        }
        print(
            f"[B200-TIMING] {arm:38s} step_graph={out[arm]['train_step_graph_ms']:6.2f}ms "
            f"(pdl={out[arm]['train_step_pdl_graph_ms']:6.2f}ms) | "
            f"opt_cold={out[arm]['opt_only_cold_l2_us']:6.1f}us clip={out[arm]['clip_only_cold_l2_us']:5.1f}us | "
            f"nodes={out[arm]['graph_nodes']}/{out[arm]['opt_graph_nodes']} "
            f"pdl_edges={out[arm]['pdl_edges']}/{out[arm]['opt_graph_pdl_edges']} "
            f"vram={out[arm]['vram']['total_static_vram_mib']:.1f}MiB"
        )
    return out


def _run_remote_b200_worker(
    bundle_root: str,
    steps: int,
    neg_ctrl_steps: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    """Executed inside the air-gapped Modal B200 container (zero PyTorch, zero live ptxas)."""
    t0_all = time.perf_counter()
    broot = Path(bundle_root)
    meta = json.loads((broot / "bundle_meta.json").read_text(encoding="utf-8"))
    cute_so = broot / "lib" / "libcute_dsl_runtime.so"
    if cute_so.is_file():
        ctypes.CDLL(str(cute_so), mode=ctypes.RTLD_GLOBAL)

    work_cache = Path("/tmp/r109_cache")
    if work_cache.exists():
        shutil.rmtree(work_cache)
    work_cache.mkdir(parents=True, exist_ok=True)
    with tarfile.open(broot / "kernel_cache.tar.gz", "r:gz") as tf:
        tf.extractall(work_cache, filter="data")

    work_corpora = Path("/tmp/r109_corpora")
    if work_corpora.exists():
        shutil.rmtree(work_corpora)
    work_corpora.mkdir(parents=True, exist_ok=True)
    if (broot / "corpora.tar.gz").is_file():
        with tarfile.open(broot / "corpora.tar.gz", "r:gz") as tf:
            tf.extractall(work_corpora, filter="data")
        corpora_dir = work_corpora / "corpora"
    else:
        corpora_dir = broot / "corpora"

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(work_cache / "ptx_cache")
    os.environ["SLEEK_HOME"] = str(work_cache / "sleek_home")
    os.environ["SLEEK_RUNTIME_LIBS"] = str(broot / "lib" / "libcute_dsl_runtime.so")
    os.environ["SLEEK_TARGET"] = str(meta.get("model_target", "sm_100f"))
    os.environ["SLEEK_PTX_OFFLINE"] = "1"
    os.environ["SLEEK_AOT_OFFLINE"] = "1"
    os.environ["SLEEK_PRECOMPILED_ONLY"] = "1"
    os.environ["SLEEK_PRECOMPILED_DSL_VERSION"] = str(meta.get("dsl_version", "4.9.0"))
    os.environ["SLEEK_DSL_BLOCK"] = "torch"

    exps_root = broot / "exps"
    for sub in ("looped-hnet-smol", "zipsr-adamw", "zipsr-looped-hnet"):
        p = str(exps_root / sub)
        if p not in sys.path:
            sys.path.insert(0, p)

    import sleek

    if "torch" in sys.modules:
        raise RuntimeError("Zero-PyTorch invariant violated at Modal worker start!")

    # Strict air-gapped subprocess guard: count actual ptxas/nvcc process executions (NOT offline
    # parse_ptxas_version() lookups via find_ptxas(), which return 'not found' without spawning ptxas).
    import subprocess as _sp

    ptxas_calls = 0
    _orig_sp_run = _sp.run
    _orig_sp_popen = _sp.Popen
    _orig_sp_check_output = _sp.check_output

    def _is_ptxas_cmd(args: Any) -> bool:
        if isinstance(args, (list, tuple)) and args:
            cmd0 = os.path.basename(str(args[0])).lower()
            return cmd0 in ("ptxas", "nvcc")
        if isinstance(args, str):
            toks = args.split()
            return bool(toks) and os.path.basename(toks[0]).lower() in ("ptxas", "nvcc")
        return False

    def _guarded_run(args: Any, *a: Any, **kw: Any) -> Any:
        nonlocal ptxas_calls
        if _is_ptxas_cmd(args):
            ptxas_calls += 1
        return _orig_sp_run(args, *a, **kw)

    def _guarded_check_output(args: Any, *a: Any, **kw: Any) -> Any:
        nonlocal ptxas_calls
        if _is_ptxas_cmd(args):
            ptxas_calls += 1
        return _orig_sp_check_output(args, *a, **kw)

    class _GuardedPopen(_orig_sp_popen):  # type: ignore[misc,valid-type]
        def __init__(self, args: Any, *a: Any, **kw: Any) -> None:
            nonlocal ptxas_calls
            if _is_ptxas_cmd(args):
                ptxas_calls += 1
            super().__init__(args, *a, **kw)

    _sp.run = _guarded_run  # type: ignore[assignment]
    _sp.check_output = _guarded_check_output  # type: ignore[assignment]
    _sp.Popen = _GuardedPopen  # type: ignore[misc,assignment]

    study = _load_study_mod()
    dp = study._dp
    mdl_mod = study._mdl

    dev_name = str(sleek.cuda.get_device_properties().name)
    depth_mode = str(meta.get("depth_mode", DEFAULT_DEPTH_MODE))
    v3_overrides = dict(meta.get("v3_overrides") or {})
    act_grad_dtype = str(meta.get("act_grad_dtype", DEFAULT_ACT_GRAD_DTYPE))
    enable_pdl = bool(meta.get("enable_pdl", True))
    eval_min_bytes = int(meta.get("eval_min_bytes", DEFAULT_EVAL_MIN_BYTES))
    zipsr_target = str(meta.get("zipsr_target", "sm_100a"))

    cfg_full = _build_b200_v3_cfg(
        steps=int(steps),
        batch_size=int(batch_size),
        depth_mode=depth_mode,
        v3_overrides=v3_overrides,
    )
    mdl_full = mdl_mod.LoopedHNetSmolModel(cfg_full)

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
            batch_size=int(batch_size),
            seq_len_byte=int(cfg_full.seq_len),
            seq_len_bpe=640,
            max_eval_bytes=eval_min_bytes,
        )
        eval_batches[dk] = list(paired["byte_batches"])

    probe_batches_np = [
        mdl_full.prepare_batch_numpy(pb, use_embedding_segments=True, training=False)
        for pb in eval_batches["mixed_val"][:2]
    ]

    # Phase 1: Build all 6 Trainers simultaneously (~14 GiB of 192 GiB B200) for clean interleaved timing
    bench_sampler = dp.PackedBatchSampler(
        train_split,
        batch_size=int(batch_size),
        seq_len=int(cfg_full.seq_len),
        bpe=None,
        seed=int(seed) + 999,
    )
    bench_batch_np = mdl_full.prepare_batch_numpy(
        bench_sampler.next_batch(),
        use_embedding_segments=True,
        depth_rng=np.random.default_rng(int(seed) + 777),
        training=True,
    )

    trainers: dict[str, Any] = {}
    for arm in B200_R109_ARMS:
        spec = study.optimizer_spec(arm)
        arm_steps = _arm_steps_for(arm, full_steps=int(steps), neg_ctrl_steps=int(neg_ctrl_steps))
        arm_cfg = (
            cfg_full
            if arm_steps == int(steps)
            else _build_b200_v3_cfg(
                steps=arm_steps,
                batch_size=int(batch_size),
                depth_mode=depth_mode,
                v3_overrides=v3_overrides,
            )
        )
        arm_mdl = mdl_full if arm_steps == int(steps) else mdl_mod.LoopedHNetSmolModel(arm_cfg)
        trainers[arm] = study.make_trainer_for_arm(
            arm_mdl,
            arm,
            device="cuda",
            seed=int(seed),
            target=(zipsr_target if spec["kind"] == "zipsr" else None),
            name=f"b200_r109_{arm}",
            enable_pdl=enable_pdl,
            act_grad_dtype=act_grad_dtype,
        )

    interleaved_timing = _run_isolated_interleaved_timing(
        study=study,
        mdl=mdl_full,
        arms=B200_R109_ARMS,
        trainers=trainers,
        bench_batch_np=bench_batch_np,
        enable_pdl=enable_pdl,
        flush_l2_mb=128,
    )

    # Phase 2: Long-horizon 100M-byte training per arm (reset weights cleanly after timing; free as each finishes)
    init_np = mdl_full.init_params(seed=int(seed))
    eval_runner = study.ForwardEvalRunner(
        mdl_full,
        init_np,
        batch_size=int(batch_size),
        device="cuda",
        dtype="bfloat16",
    )

    arms_out: dict[str, Any] = {}
    for arm in B200_R109_ARMS:
        t_arm0 = time.perf_counter()
        tr = trainers.pop(arm)
        spec = study.optimizer_spec(arm)
        lr_mult = float(spec.get("lr_mult", 1.0))
        arm_steps = _arm_steps_for(arm, full_steps=int(steps), neg_ctrl_steps=int(neg_ctrl_steps))
        arm_cfg = (
            cfg_full
            if arm_steps == int(steps)
            else _build_b200_v3_cfg(
                steps=arm_steps,
                batch_size=int(batch_size),
                depth_mode=depth_mode,
                v3_overrides=v3_overrides,
            )
        )
        arm_mdl = mdl_full if arm_steps == int(steps) else mdl_mod.LoopedHNetSmolModel(arm_cfg)

        # Reset weights, optimizer state, LR schedule, and PRNG seed cleanly post-timing!
        tr.reset_weights(
            init_np,
            reset_optimizer=True,
            lr=float(arm_cfg.peak_lr) * lr_mult,
            lr_schedule=study._make_scaled_lr_schedule(arm_mdl, lr_mult),
            seed=int(seed) + 17,
        )
        eval_runner.load_params(study._extract_params_numpy(tr))

        # Periodic eval & router probe schedules
        eval_pts = sorted(
            {0, arm_steps}
            | {s for s in range(500, arm_steps, 500)}
            | {round(arm_steps * 0.8), round(arm_steps * 0.9)}
        )
        eval_set = set(eval_pts)
        probe_every = max(50, min(150, arm_steps // 10)) if arm_steps >= 100 else max(1, arm_steps // 4)

        learning_curve: list[dict[str, Any]] = []
        ev0 = study._eval_batches(eval_runner, arm_mdl, eval_batches["mixed_val"], device="cuda")
        learning_curve.append({"step": 0, "lr": float(tr.optimizer.lr), **ev0})

        snap_prev = study._probe_router_snapshot(eval_runner, arm_mdl, probe_batches_np)
        ovf0 = study._effective_overflow_frac(snap_prev)
        peak_midrun_ovf = ovf0
        peak_midrun_ovf_step = 0
        router_flip_history: list[dict[str, Any]] = [
            {
                "step": 0,
                "F": round(snap_prev["F"], 5),
                "G": round(snap_prev["G"], 5),
                "p_std": round(snap_prev["p_std"], 5),
                "overflow_frac_nonempty": round(snap_prev["overflow_frac_nonempty"], 5),
                "overflow_frac_full_rows": (
                    round(float(snap_prev["overflow_frac_full_rows"]), 5)
                    if snap_prev["overflow_frac_full_rows"] is not None
                    else None
                ),
                "boundary_flip_rate": 0.0,
                "p_eff_abs_delta": 0.0,
            }
        ]
        f_trajectory: list[dict[str, Any]] = [
            {
                "step": 0,
                "F": round(snap_prev["F"], 5),
                "G": round(snap_prev["G"], 5),
                "overflow_frac_full_rows": router_flip_history[0]["overflow_frac_full_rows"],
                "overflow_frac_nonempty": router_flip_history[0]["overflow_frac_nonempty"],
            }
        ]

        sampler = dp.PackedBatchSampler(
            train_split,
            batch_size=int(batch_size),
            seq_len=int(arm_cfg.seq_len),
            bpe=None,
            seed=int(seed),
        )
        prefetcher = study._V3BatchPrefetcher(
            sampler,
            arm_mdl,
            total_steps=arm_steps,
            use_embedding_segments=True,
            seed=int(seed) + 20900,
            maxsize=6,
        )

        nan_count = 0
        spike_count = 0
        ema_loss: float | None = None
        last_loss = 0.0
        train_step_wall = 0.0
        try:
            for step in range(1, arm_steps + 1):
                _pb, b_np = prefetcher.next_item()
                ts0 = time.perf_counter()
                lv = float(tr.step(b_np))
                sleek.cuda.synchronize()
                train_step_wall += time.perf_counter() - ts0
                last_loss = lv

                if not math.isfinite(lv):
                    nan_count += 1
                else:
                    if ema_loss is not None and step > 50 and lv > 1.5 * ema_loss:
                        spike_count += 1
                    ema_loss = lv if ema_loss is None else (0.95 * ema_loss + 0.05 * lv)

                need_probe = (step % probe_every == 0) or (step == arm_steps)
                need_eval = step in eval_set
                if need_probe or need_eval:
                    eval_runner.load_params(study._extract_params_numpy(tr))

                if need_probe:
                    sn = study._probe_router_snapshot(eval_runner, arm_mdl, probe_batches_np)
                    vm = sn["valid_mask"]
                    flip_r = float(np.mean(sn["b_mask"][vm] != snap_prev["b_mask"][vm])) if np.any(vm) else 0.0
                    p_del = float(np.mean(np.abs(sn["p_eff"][vm] - snap_prev["p_eff"][vm]))) if np.any(vm) else 0.0
                    snap_prev = sn
                    ovf_c = study._effective_overflow_frac(sn)
                    if ovf_c > peak_midrun_ovf:
                        peak_midrun_ovf = ovf_c
                        peak_midrun_ovf_step = step
                    ovf_full_r = (
                        round(float(sn["overflow_frac_full_rows"]), 5)
                        if sn["overflow_frac_full_rows"] is not None
                        else None
                    )
                    router_flip_history.append(
                        {
                            "step": step,
                            "F": round(sn["F"], 5),
                            "G": round(sn["G"], 5),
                            "p_std": round(sn["p_std"], 5),
                            "overflow_frac_nonempty": round(sn["overflow_frac_nonempty"], 5),
                            "overflow_frac_full_rows": ovf_full_r,
                            "boundary_flip_rate": round(flip_r, 6),
                            "p_eff_abs_delta": round(p_del, 6),
                        }
                    )
                    f_trajectory.append(
                        {
                            "step": step,
                            "F": round(sn["F"], 5),
                            "G": round(sn["G"], 5),
                            "overflow_frac_full_rows": ovf_full_r,
                            "overflow_frac_nonempty": round(sn["overflow_frac_nonempty"], 5),
                        }
                    )

                if need_eval:
                    ev = study._eval_batches(eval_runner, arm_mdl, eval_batches["mixed_val"], device="cuda")
                    ovf_ev = study._effective_overflow_frac(ev)
                    if ovf_ev > peak_midrun_ovf:
                        peak_midrun_ovf = ovf_ev
                        peak_midrun_ovf_step = step
                    learning_curve.append(
                        {
                            "step": step,
                            "lr": float(tr.optimizer.lr),
                            "train_ema_loss": round(float(ema_loss or 0.0), 5),
                            **ev,
                        }
                    )
        finally:
            prefetcher.close()

        # Final >= 1 MiB per-domain all-batch masked held-out eval
        eval_runner.load_params(study._extract_params_numpy(tr))
        eval_res = {
            dk: study._eval_batches(eval_runner, arm_mdl, bl, device="cuda")
            for dk, bl in eval_batches.items()
        }

        mv = eval_res["mixed_val"]
        ovf_fin = study._effective_overflow_frac(mv)
        if ovf_fin > peak_midrun_ovf:
            peak_midrun_ovf = ovf_fin
            peak_midrun_ovf_step = arm_steps

        timing = interleaved_timing[arm]
        vram = timing["vram"]
        flips_post = [r["boundary_flip_rate"] for r in router_flip_history if r["step"] > 0]
        flips_late = [r["boundary_flip_rate"] for r in router_flip_history if r["step"] >= int(arm_steps * 0.5)]
        train_wall_ms = (train_step_wall * 1000.0) / max(1, arm_steps)

        rec: dict[str, Any] = {
            "arm": arm,
            "params": int(tr.optimizer.total_params),
            "num_param_tensors": len(tr.params),
            "steps": int(arm_steps),
            "total_train_bytes": int(arm_steps) * int(batch_size) * int(arm_cfg.seq_len),
            "train_step_graph_ms": timing["train_step_graph_ms"],
            "train_step_pdl_graph_ms": timing["train_step_pdl_graph_ms"],
            "train_wall_ms_per_step": round(train_wall_ms, 3),
            "opt_only_cold_l2_us": timing["opt_only_cold_l2_us"],
            "opt_only_warm_l2_us": timing["opt_only_warm_l2_us"],
            "clip_only_cold_l2_us": timing["clip_only_cold_l2_us"],
            "graph_nodes": timing["graph_nodes"],
            "pdl_edges": timing["pdl_edges"],
            "opt_graph_nodes": timing["opt_graph_nodes"],
            "opt_graph_pdl_edges": timing["opt_graph_pdl_edges"],
            "optimizer_kernel_launches": timing["optimizer_kernel_launches"],
            "clip_uses_fused": timing["clip_uses_fused"],
            "clip_launches": timing["clip_launches"],
            "params_mib": vram["params_mib"],
            "grads_mib": vram["grads_mib"],
            "opt_mib": vram["opt_mib"],
            "optimizer_state_mib": vram["optimizer_state_mib"],
            "optimizer_bytes_per_param": vram["optimizer_bytes_per_param"],
            "slab_mib": vram["slab_mib"],
            "slab_peak_mib": vram["slab_peak_mib"],
            "total_static_vram_mib": vram["total_static_vram_mib"],
            "total_accounted_mib": vram["total_accounted_mib"],
            "nan_count": int(nan_count),
            "spike_count": int(spike_count),
            "final_train_loss": round(float(last_loss), 5),
            "final_train_ema_loss": round(float(ema_loss or 0.0), 5),
            "final_overflow_frac_full_rows": (
                round(float(mv["overflow_frac_full_rows"]), 6)
                if mv.get("overflow_frac_full_rows") is not None
                else None
            ),
            "final_overflow_frac_nonempty": round(float(mv["overflow_frac_nonempty"]), 6),
            "peak_midrun_overflow_frac": round(float(peak_midrun_ovf), 6),
            "peak_midrun_overflow_step": int(peak_midrun_ovf_step),
            "mean_router_flip_rate": round(float(np.mean(flips_post)), 6) if flips_post else 0.0,
            "mean_router_flip_rate_second_half": round(float(np.mean(flips_late)), 6) if flips_late else 0.0,
            "f_trajectory": f_trajectory,
            "router_flip_history": router_flip_history,
            "learning_curve": learning_curve,
            "eval": eval_res,
            "wall_s": round(time.perf_counter() - t_arm0, 2),
        }
        arms_out[arm] = rec
        print(
            f"[B200] {arm:38s} steps={arm_steps:4d} bpb={mv['bpb']:.4f} "
            f"(fw={eval_res['fineweb_val']['bpb']:.4f} code={eval_res['nemotron_code_val']['bpb']:.4f} "
            f"wiki={eval_res['enwik8_val']['bpb']:.4f}) F={mv['F']:.3f} "
            f"ovf_fin={100*ovf_fin:.1f}% ovf_pk={100*peak_midrun_ovf:.1f}% | "
            f"step_g={timing['train_step_graph_ms']:.2f}ms opt={timing['opt_only_cold_l2_us']:.1f}us "
            f"vram={vram['total_static_vram_mib']:.1f}MiB wall={rec['wall_s']:.1f}s"
        )
        study._cleanup_gpu("cuda", tr)

    study._cleanup_gpu("cuda", eval_runner)

    torch_imported = "torch" in sys.modules
    if torch_imported:
        raise RuntimeError("Zero-PyTorch invariant violated in Modal B200 worker!")
    if ptxas_calls != 0:
        raise RuntimeError(f"Air-gapped invariant violated: ptxas_invocations={ptxas_calls} != 0")

    return {
        "schema_version": 2,
        "updated_utc": dt_mod.datetime.now(dt_mod.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "modal_b200_r109_zipsr_v2",
        "device_name": dev_name,
        "depth_mode": depth_mode,
        "v3_overrides": v3_overrides,
        "act_grad_dtype": act_grad_dtype,
        "enable_pdl": enable_pdl,
        "torch_imported": False,
        "ptxas_invocations": int(ptxas_calls),
        "steps": int(steps),
        "neg_ctrl_steps": int(neg_ctrl_steps),
        "batch_size": int(batch_size),
        "seq_len": int(cfg_full.seq_len),
        "eval_min_bytes": int(eval_min_bytes),
        "interleaved_timing": interleaved_timing,
        "worker_wall_s": round(time.perf_counter() - t0_all, 2),
        "arms": arms_out,
    }


def run_dry_run_preflight(
    bundle_dir: Path,
    *,
    steps: int = DEFAULT_STEPS,
    neg_ctrl_steps: int = DEFAULT_NEG_CTRL_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    corpora_dir: Path = DEFAULT_CORPORA_DIR,
    eval_min_bytes: int = DEFAULT_EVAL_MIN_BYTES,
    depth_mode: str = DEFAULT_DEPTH_MODE,
    v3_overrides: Mapping[str, Any] | None = None,
    act_grad_dtype: str = DEFAULT_ACT_GRAD_DTYPE,
    enable_pdl: bool = True,
    max_usd: float = DEFAULT_MAX_USD,
    require_bundle: bool = False,
) -> dict[str, Any]:
    """Zero-GPU, ``$0.00`` CPU preflight validating causal v3 model, 6 arms, corpora, and budget."""
    if "torch" in sys.modules:
        raise RuntimeError("Zero-PyTorch invariant violated during --dry-run preflight!")

    study = _load_study_mod()
    cfg = _build_b200_v3_cfg(
        steps=steps,
        batch_size=batch_size,
        depth_mode=depth_mode,
        v3_overrides=v3_overrides,
    )
    assert cfg.depth_mode in study.CAUSAL_V3_DEPTH_MODES, f"Non-causal depth_mode: {cfg.depth_mode}"
    assert cfg.split_dt_proj is True
    assert cfg.reset_ssd_on_doc is True
    assert cfg.keep_residual_2d is True
    aligned, align_issues = cfg.check_blackwell_alignment()
    assert aligned, f"Blackwell TMA alignment failed: {align_issues}"

    mdl = study.LoopedHNetSmolModel(cfg)
    p_specs = mdl.param_specs(dtype="bfloat16")
    total_params = int(cfg.param_count_breakdown()["total"])

    import sleek.autograd as ag

    arms_preflight: dict[str, Any] = {}
    for arm in B200_R109_ARMS:
        spec = study.optimizer_spec(arm)
        arm_st = _arm_steps_for(arm, full_steps=int(steps), neg_ctrl_steps=int(neg_ctrl_steps))
        if spec["kind"] == "adamw":
            opt_b = ag.AdamW.estimate_state_bytes(
                p_specs,
                master_weights=bool(spec["master_weights"]),
                max_grad_norm=float(cfg.max_grad_norm),
            )
            caut_exempt_embed = None
            caut_exempt_router = None
        else:
            opt_b = study.ZipSRAdamW.estimate_state_bytes(
                p_specs,
                max_grad_norm=float(cfg.max_grad_norm),
                weight_mode=str(spec["weight_mode"]),
                fp32_param_tokens=tuple(spec["fp32_param_tokens"]),
                promote_native_fp32=bool(spec["promote_native_fp32"]),
            )
            exempt_toks = tuple(spec["cautious_exempt_tokens"])
            caut_exempt_embed = study._zipsr._is_cautious_exempt("byte_embed", exempt_toks)
            caut_exempt_router = study._zipsr._is_cautious_exempt("s0_router_W_q", exempt_toks)
            if spec["use_cautious"]:
                assert caut_exempt_embed is True, f"byte_embed must be cautious-exempt in {arm}"
                if arm != "zipsr_cautious_router_on":
                    assert caut_exempt_router is True, f"router must be cautious-exempt in {arm}"
                else:
                    assert caut_exempt_router is False, f"router must NOT be exempt in {arm}"

        arms_preflight[arm] = {
            "steps": arm_st,
            "train_bytes": arm_st * int(batch_size) * int(cfg.seq_len),
            "lr_mult": float(spec.get("lr_mult", 1.0)),
            "weight_mode": spec.get("weight_mode", "fp32_master"),
            "use_cautious": bool(spec.get("use_cautious", False)),
            "cautious_mode": spec.get("cautious_mode") if spec.get("use_cautious") else None,
            "cautious_exempt_byte_embed": caut_exempt_embed,
            "cautious_exempt_router": caut_exempt_router,
            "opt_state_mib": round(opt_b / (1 << 20), 3),
            "opt_bytes_per_param": round(opt_b / max(1, total_params), 4),
        }

    corpora_plan = _plan_r109_corpora_slices(
        corpora_dir,
        steps=int(steps),
        batch_size=int(batch_size),
        seq_len=int(cfg.seq_len),
        eval_min_bytes=int(eval_min_bytes),
    )

    cum, cap = _read_ledger_cap_and_cum(LEDGER_PATH)
    if max_usd <= 0.0 or max_usd > HARD_MAX_USD:
        raise ValueError(f"--max-usd must be in (0, {HARD_MAX_USD}], got {max_usd}")
    assert cum + float(max_usd) <= cap + 1e-6, (
        f"Ledger budget exceeded: cum=${cum:.4f} + max_usd=${max_usd:.2f} > cap=${cap:.4f}"
    )

    bundle_meta: dict[str, Any] | None = None
    meta_p = bundle_dir / "bundle_meta.json"
    if meta_p.is_file():
        bundle_meta = json.loads(meta_p.read_text(encoding="utf-8"))
        assert int(bundle_meta["kernel_cache"]["cubin_count"]) >= 100, (
            f"Too few cubins: {bundle_meta['kernel_cache']}"
        )
        assert int(bundle_meta["kernel_cache"]["aot_so_count"]) >= 30, (
            f"Too few AOT .so: {bundle_meta['kernel_cache']}"
        )
        for z_arm, z_st in bundle_meta.get("zipsr_precompile", {}).items():
            assert int(z_st.get("max_stack_bytes", 0)) == 0, f"Spill in {z_arm}: {z_st}"
    elif require_bundle:
        raise FileNotFoundError(f"Missing bundle at {bundle_dir}; run --precompile-only first")

    report = {
        "status": "OK",
        "torch_imported": "torch" in sys.modules,
        "model": cfg.name,
        "depth_mode": str(cfg.depth_mode),
        "v3_overrides": dict(v3_overrides or {}),
        "split_dt_proj": bool(cfg.split_dt_proj),
        "reset_ssd_on_doc": bool(cfg.reset_ssd_on_doc),
        "keep_residual_2d": bool(cfg.keep_residual_2d),
        "enable_pdl": bool(enable_pdl),
        "act_grad_dtype": str(act_grad_dtype),
        "unique_params": total_params,
        "num_param_tensors": len(p_specs),
        "batch_size": int(batch_size),
        "seq_len": int(cfg.seq_len),
        "bytes_per_step": int(batch_size) * int(cfg.seq_len),
        "full_steps": int(steps),
        "full_arm_bytes": int(steps) * int(batch_size) * int(cfg.seq_len),
        "neg_ctrl_steps": int(neg_ctrl_steps),
        "arms": arms_preflight,
        "corpora_dir": str(corpora_dir),
        "corpora_plan": [
            {"corpus": c["corpus"], "split": c["split"], "slice_bytes": c["slice_bytes"], "slice_docs": c["slice_docs"]}
            for c in corpora_plan
        ],
        "ledger_cumulative_usd": round(cum, 4),
        "ledger_cap_usd": round(cap, 4),
        "ledger_headroom_usd": round(cap - cum, 4),
        "max_usd": float(max_usd),
        "bundle_present": bundle_meta is not None,
        "bundle_dir": str(bundle_dir),
    }

    b_status = (
        f"cubins={bundle_meta['kernel_cache']['cubin_count']} "
        f"aot_so={bundle_meta['kernel_cache']['aot_so_count']} "
        f"kcache={bundle_meta['kernel_cache']['tarball_bytes'] / (1 << 20):.2f} MiB"
        if bundle_meta is not None
        else "not_precompiled_yet (run --precompile-only before --run)"
    )
    print(
        f"[dry-run] PASS | model={cfg.name} depth={cfg.depth_mode} params={total_params:,} "
        f"tensors={len(p_specs)} BS={batch_size} L={cfg.seq_len} steps={steps} "
        f"({report['full_arm_bytes'] / 1e6:.2f}M B/arm) | arms={len(B200_R109_ARMS)} | "
        f"torch_imported={report['torch_imported']}"
    )
    for arm, st in arms_preflight.items():
        print(
            f"  - {arm:38s} steps={st['steps']:4d} lr_x={st['lr_mult']:.1f} "
            f"opt={st['opt_state_mib']:6.2f} MiB ({st['opt_bytes_per_param']:.3f} B/p) "
            f"caut={st['cautious_mode']}"
        )
    print(
        f"[dry-run] corpora={corpora_dir} | "
        + ", ".join(
            f"{c['corpus']}_{c['split']}={c['slice_bytes'] / 1e6:.2f}MB"
            for c in corpora_plan
            if c["corpus"] != "tokenizer"
        )
    )
    print(
        f"[dry-run] bundle={bundle_dir} ({b_status}) | "
        f"ledger=${cum:.4f}/${cap:.4f} (headroom=${cap - cum:.4f}) max_usd=${max_usd:.2f} -> OK"
    )
    return report


def dispatch_modal(
    bundle_dir: Path,
    *,
    max_usd: float = DEFAULT_MAX_USD,
    steps: int = DEFAULT_STEPS,
    neg_ctrl_steps: int = DEFAULT_NEG_CTRL_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 109,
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

    cum_before, cap = _read_ledger_cap_and_cum(LEDGER_PATH)
    if cum_before + max_usd > cap + 1e-6:
        raise RuntimeError(
            f"Refusing live Modal dispatch: ledger=${cum_before:.4f} + max_usd=${max_usd:.2f} "
            f"exceeds cap ${cap:.4f}"
        )

    pkg_dir = bundle_dir / str(meta["pkg_stage_rel"])
    img = (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.14")
        .pip_install("numpy>=2.0,<3")
        .add_local_dir(str(pkg_dir), "/opt/sleek_pkg", copy=True)
        .add_local_dir(
            str(bundle_dir),
            "/opt/r109_bundle",
            copy=True,
            ignore=[
                "pkg",
                "pkg/**",
                "ptx_cache",
                "ptx_cache/**",
                "sleek_home",
                "sleek_home/**",
                "corpora",
                "corpora/**",
            ],
        )
        .env(
            {
                "PYTHONPATH": "/opt/sleek_pkg:/opt/r109_bundle/exps/zipsr-looped-hnet:/opt/r109_bundle/exps/zipsr-adamw:/opt/r109_bundle/exps/looped-hnet-smol",
                "SLEEK_RUNTIME_LIBS": "/opt/r109_bundle/lib/libcute_dsl_runtime.so",
                "SLEEK_PRECOMPILED_DSL_VERSION": str(meta.get("dsl_version", "4.9.0")),
                "SLEEK_TARGET": str(meta.get("model_target", "sm_100f")),
                "SLEEK_DSL_BLOCK": "torch",
                "SLEEK_PTX_OFFLINE": "1",
                "SLEEK_AOT_OFFLINE": "1",
                "SLEEK_PRECOMPILED_ONLY": "1",
            }
        )
    )

    timeout_s = max(120, int(max_usd / PRICE_B200_USD_PER_S))
    app = modal.App("sleek-r109-zipsr-v2-looped-hnet-v3-b200")

    @app.function(image=img, gpu="B200", timeout=timeout_s, serialized=True)
    def run_b200_job(n_steps: int, n_neg_steps: int, bs: int, s: int) -> dict[str, Any]:
        import importlib.util as _ilu
        from pathlib import Path as _P

        spec = _ilu.spec_from_file_location(
            "r109_remote_modal",
            _P("/opt/r109_bundle/exps/zipsr-looped-hnet/run_modal.py"),
        )
        assert spec is not None and spec.loader is not None
        rm_remote = _ilu.module_from_spec(spec)
        spec.loader.exec_module(rm_remote)
        return rm_remote._run_remote_b200_worker("/opt/r109_bundle", n_steps, n_neg_steps, bs, s)

    t0 = time.perf_counter()
    res: dict[str, Any] | None = None
    run_err: BaseException | None = None
    try:
        with app.run():
            res = run_b200_job.remote(int(steps), int(neg_ctrl_steps), int(batch_size), int(seed))
    except BaseException as exc:
        run_err = exc
        raise
    finally:
        wall_s = time.perf_counter() - t0
        worker_s = float(res.get("worker_wall_s", wall_s)) if isinstance(res, dict) else wall_s
        bill_s = max(worker_s, wall_s)
        est_usd = round(bill_s * PRICE_B200_USD_PER_S, 4)
        if record_ledger:
            git_sha = lhns_modal._current_git_sha(SLEEK_REPO)
            status_str = (
                f"FAIL ({type(run_err).__name__})"
                if run_err is not None
                else ("PASS" if (res and not res["torch_imported"] and res["ptxas_invocations"] == 0) else "WARN")
            )
            cost, cum = lhns_modal._append_ledger(
                LEDGER_PATH,
                tag=f"r109-zipsr-v2-lhns-v3-b200-{steps}st",
                gpu="B200",
                git_sha=git_sha,
                wall_s=bill_s,
                rate=PRICE_B200_USD_PER_S,
                status=status_str,
            )
            print(f"[ledger] Appended B200 row ({status_str}): cost=${cost:.4f} cumulative=${cum:.4f}/${cap:.4f}")

    assert res is not None
    res["client_wall_s"] = round(wall_s, 2)
    res["estimated_usd"] = est_usd
    res["bundle_meta"] = meta

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[modal] Saved receipt to {RESULTS_PATH} (wall={wall_s:.1f}s, worker={worker_s:.1f}s, est=${est_usd:.4f})")
    return res


def main(argv: Sequence[str] | None = None) -> int:
    study = _load_study_mod()
    ap = argparse.ArgumentParser(description="Round 109 Modal Batch 3 Air-Gapped B200 Runner (ZipSR v2 x LHNS v3)")
    ap.add_argument("--precompile-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--require-bundle", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--corpora-dir", type=Path, default=DEFAULT_CORPORA_DIR)
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--neg-ctrl-steps", type=int, default=DEFAULT_NEG_CTRL_STEPS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--eval-min-bytes", type=int, default=DEFAULT_EVAL_MIN_BYTES)
    ap.add_argument("--depth-mode", default=DEFAULT_DEPTH_MODE, choices=study.CAUSAL_V3_DEPTH_MODES)
    ap.add_argument("--v3-overrides", default=None, help="JSON object or k=v,... overrides for LoopedHNetSmol v3")
    ap.add_argument("--act-grad-dtype", default=DEFAULT_ACT_GRAD_DTYPE, choices=("bfloat16", "float32"))
    ap.add_argument("--disable-pdl", action="store_true")
    ap.add_argument("--seed", type=int, default=109)
    ap.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD)
    ap.add_argument("--no-record-ledger", action="store_true")
    args = ap.parse_args(argv)

    v3_ov = study.parse_v3_overrides(args.v3_overrides)
    enable_pdl = not bool(args.disable_pdl)

    if args.precompile_only:
        precompile_bundle(
            args.bundle_dir,
            steps=args.steps,
            neg_ctrl_steps=args.neg_ctrl_steps,
            batch_size=args.batch_size,
            corpora_dir=args.corpora_dir,
            eval_min_bytes=args.eval_min_bytes,
            depth_mode=args.depth_mode,
            v3_overrides=v3_ov,
            act_grad_dtype=args.act_grad_dtype,
            enable_pdl=enable_pdl,
        )
        return 0
    if args.dry_run:
        run_dry_run_preflight(
            args.bundle_dir,
            steps=args.steps,
            neg_ctrl_steps=args.neg_ctrl_steps,
            batch_size=args.batch_size,
            corpora_dir=args.corpora_dir,
            eval_min_bytes=args.eval_min_bytes,
            depth_mode=args.depth_mode,
            v3_overrides=v3_ov,
            act_grad_dtype=args.act_grad_dtype,
            enable_pdl=enable_pdl,
            max_usd=args.max_usd,
            require_bundle=args.require_bundle,
        )
        return 0
    if args.run:
        dispatch_modal(
            args.bundle_dir,
            max_usd=args.max_usd,
            steps=args.steps,
            neg_ctrl_steps=args.neg_ctrl_steps,
            batch_size=args.batch_size,
            seed=args.seed,
            record_ledger=(not args.no_record_ledger),
        )
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
