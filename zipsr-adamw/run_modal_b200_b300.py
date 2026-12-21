#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Precompile ZipSR-AdamW + AdamW-SR + FP32-master AdamW on CPU ($0.00) and verify on Modal B200 & B300.

Three-stage clean-room workflow (100% PyTorch-free, zero remote compilation, zero ptxas on Modal):
  1. ``--build-only`` (local CPU, $0.00): precompiles pure-PTX cubins for BOTH arch-specific
     hardware stochastic rounding (``sm_100a``/``sm_103a``, native ``cvt.rs.bf16x2.f32``) AND
     portable software bit-add SR (``sm_100f``/``sm_103f``), plus portable ``sm_100f`` AOT ``.so``
     for FP32-master ``AdamW``, enforcing strict ``0 B`` local-memory stack spills across every
     kernel.
  2. ``--local-dry-run`` (local RTX 5070 Ti, $0.00): builds the exact same bundle for ``sm_120a``
     and executes the worker with ``SLEEK_PTX_OFFLINE=1`` and ``SLEEK_AOT_OFFLINE=1`` to prove
     100% cache hit before spending a cent on Modal.
  3. ``--gpus B200 B300 --max-usd 0.50``: dispatches ONE bare container per GPU
     (``nvidia/cuda:13.5.1-base-ubuntu24.04``, ``scaledown_window=2``, ``max_containers=1``)
     running:
       - 50-step sub-ULP BF16-SR unbiasedness check (HW ``cvt.rs.bf16x2.f32`` vs SW bit-add SR vs RTN)
       - L2-flushed ``time_graph`` throughput & bandwidth at ``16.78M`` and ``67.11M`` params for:
         * ``AdamW (FP32 master)``
         * ``AdamW-SR (HW cvt.rs)``
         * ``AdamW-SR (SW SR)``
         * ``ZipSRAdamW (zipsr, HW cvt.rs)``
         * ``ZipSRAdamW (zipsr, SW SR)``
         * ``ZipSRAdamW (ze_eden, HW cvt.rs)``
     Saves ``results_modal_b200.json`` and ``results_modal_b300.json`` with exact ``modal_wall_s``,
     ``worker_elapsed_s``, ``usd_per_s``, and ``modal_est_usd``.

Usage:
  # Step 1 (free, CPU-only, under sleek-dev):
  SLEEK_DSL_BLOCK=torch python run_modal_b200_b300.py --build-only

  # Step 2 (free, local RTX 5070 Ti offline smoke, under sleek-dev):
  SLEEK_DSL_BLOCK=torch python run_modal_b200_b300.py --local-dry-run

  # Step 3 (paid, hard $0.50 cap, under sleek-remote or any env with modal):
  python run_modal_b200_b300.py --gpus B200 B300 --max-usd 0.50
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt_mod
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

BASE_IMAGE = "nvidia/cuda:13.5.1-base-ubuntu24.04"
PRICES_USD_PER_S: dict[str, float] = {"B200": 0.0021, "B300": 0.0025}
DEFAULT_BUNDLE = HERE / ".modal_bundle"
BUDGET_LEDGER = HERE / ".modal_budget.jsonl"


def _find_cutlass_runtime_lib() -> Path:
    spec = importlib.util.find_spec("nvidia_cutlass_dsl")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            hits = sorted(Path(loc).rglob("libcute_dsl_runtime.so"))
            if hits:
                return hits[0]
    raise FileNotFoundError("libcute_dsl_runtime.so not found in active venv (run --build-only under sleek-dev)")


# --------------------------------------------------------------------------- Stage 1: CPU Precompile Bundle ($0.00)


def build_bundle(
    bundle_dir: Path,
    *,
    hw_targets: tuple[str, ...],
    sw_targets: tuple[str, ...],
    aot_target: str,
) -> dict[str, Any]:
    """Precompile all pure-PTX cubins (HW cvt.rs + SW bit-add SR) and FP32-master AdamW AOT .so on CPU."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    cubin_dir = bundle_dir / "cubins"
    sleek_home_dir = bundle_dir / "sleek_home"
    cubin_dir.mkdir(parents=True, exist_ok=True)
    sleek_home_dir.mkdir(parents=True, exist_ok=True)

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(cubin_dir)
    os.environ["SLEEK_HOME"] = str(sleek_home_dir)

    from zipsr_adamw import compile_zipsr_cubin

    import sleek._ptx_runtime as _ptx_rt
    import sleek.autograd as ag
    from sleek.autograd._sr_ptx import compile_adamw_bf16_sr_cubin

    # Clear process-local lru_caches so every cubin is guaranteed to flush into SLEEK_PTX_CUBIN_CACHE!
    compile_zipsr_cubin.cache_clear()
    compile_adamw_bf16_sr_cubin.cache_clear()
    from sleek.autograd._sr_ptx import compile_tick_u32_cubin

    compile_tick_u32_cubin.cache_clear()

    compiled_log: list[dict[str, Any]] = []

    def _rec(name: str, tgt: str, stats: dict[str, int], *, has_hw: bool | None = None) -> None:
        assert int(stats.get("stack_bytes", 0)) == 0, (name, tgt, stats)
        assert int(stats.get("spill_stores", 0)) == 0 and int(stats.get("spill_loads", 0)) == 0
        rec: dict[str, Any] = {"name": name, "target": tgt, "regs": int(stats.get("regs", 0)), "stack_bytes": 0}
        if has_hw is not None:
            rec["has_hw_cvt_rs"] = has_hw
        compiled_log.append(rec)
        hw_s = f" cvt.rs={has_hw}" if has_hw is not None else ""
        print(f"  [CPU PREFLIGHT] {name:30s} ({tgt:7s}): regs={rec['regs']:3d} stack=0B{hw_s}")

    # 1. Arch-specific hardware SR targets (sm_100a / sm_103a on datacenter; sm_120a on local dry run)
    for tgt in hw_targets:
        expect_hw = tgt in ("sm_100a", "sm_103a")
        for mode in ("zipsr", "ze_eden"):
            _, _, st, ptx = compile_zipsr_cubin(tgt, "bfloat16", "bfloat16", mode, True, False, None, False)
            assert ("cvt.rs.bf16x2.f32" in ptx) is expect_hw, f"unexpected cvt.rs state on {tgt} {mode}"
            _rec(f"zipsr_{mode}_hw", tgt, st, has_hw=("cvt.rs.bf16x2.f32" in ptx))
        _, _, st_sr, ptx_sr = compile_adamw_bf16_sr_cubin(tgt, "bfloat16", None, False)
        assert ("cvt.rs.bf16x2.f32" in ptx_sr) is expect_hw
        _rec("adamw_bf16_sr_hw", tgt, st_sr, has_hw=("cvt.rs.bf16x2.f32" in ptx_sr))
        _, _, st_tk, _ = ag.StaticArenaOptimizer.compile_tick_u32_cubin(tgt, False, False)
        _rec("tick_u32_noclip", tgt, st_tk)

    # 2. Portable software bit-add SR targets (sm_100f / sm_103f on datacenter; sm_120a with hw=False locally)
    for tgt in sw_targets:
        _, _, st_z, ptx_z = compile_zipsr_cubin(tgt, "bfloat16", "bfloat16", "zipsr", True, False, False, False)
        assert "cvt.rs.bf16x2.f32" not in ptx_z
        _rec("zipsr_sw", tgt, st_z, has_hw=False)
        _, _, st_s, ptx_s = compile_adamw_bf16_sr_cubin(tgt, "bfloat16", False, False)
        assert "cvt.rs.bf16x2.f32" not in ptx_s
        _rec("adamw_bf16_sr_sw", tgt, st_s, has_hw=False)
        _, _, st_tk, _ = ag.StaticArenaOptimizer.compile_tick_u32_cubin(tgt, False, False)
        _rec("tick_u32_noclip_sw", tgt, st_tk)

    # 3. Portable AOT .so kernels for FP32-master AdamW & BF16-RTN stagnation baseline
    ag.AdamW.precompile_kernels(
        {"w": ((4096, 4096), "bfloat16")},
        target=aot_target,
        master_weights=True,
        stochastic_rounding=False,
        allow_spill=False,
    )
    ag.AdamW.precompile_kernels(
        {"w": ((16384,), "bfloat16")},
        target=aot_target,
        master_weights=False,
        stochastic_rounding=False,
        allow_spill=False,
    )
    print(f"  [CPU PREFLIGHT] {'adamw_fp32_master + rtn (AOT)':30s} ({aot_target:7s}): AOT .so 0B")

    rt_lib = _find_cutlass_runtime_lib()
    shutil.copy2(rt_lib, bundle_dir / "libcute_dsl_runtime.so")

    # Stage a clean, dereferenced copy of sleek + compiled _native*.so + sleek_ptx (no editable symlinks)
    import sleek._native as _native_mod
    import sleek_ptx as _sleek_ptx_mod

    pkg_stage = bundle_dir / "pkg"
    if pkg_stage.exists():
        shutil.rmtree(pkg_stage)
    sleek_src = Path(_ptx_rt.__file__).resolve().parent
    shutil.copytree(
        sleek_src,
        pkg_stage / "sleek",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_dev"),
    )
    native_so = Path(_native_mod.__file__).resolve()
    shutil.copy2(native_so, pkg_stage / "sleek" / native_so.name)
    ptx_src = Path(_sleek_ptx_mod.__file__).resolve().parent
    shutil.copytree(
        ptx_src,
        pkg_stage / "sleek_ptx",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    meta = {
        "hw_targets": list(hw_targets),
        "sw_targets": list(sw_targets),
        "aot_target": aot_target,
        "pkg_stage_dir": str(pkg_stage),
        "native_so": native_so.name,
        "cubin_files": len(list(cubin_dir.glob("*.cubin"))),
        "compiled": compiled_log,
    }
    (bundle_dir / "bundle_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built bundle -> {bundle_dir} ({meta['cubin_files']} cubins, aot={aot_target})")
    return meta


# --------------------------------------------------------------------------- Stage 2: Bare GPU Worker (Zero Remote Compile)


def run_worker(bundle_dir: Path, *, local_mode: bool = False) -> dict[str, Any]:
    """Run sub-ULP HW/SW SR verification and L2-flushed 16.78M/67.11M throughput benchmarks (offline cache only)."""
    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(bundle_dir / "cubins")
    os.environ["SLEEK_HOME"] = str(bundle_dir / "sleek_home")
    os.environ["SLEEK_PTX_OFFLINE"] = "1"
    os.environ["SLEEK_AOT_OFFLINE"] = "1"

    from zipsr_adamw import ZipSRAdamW

    import sleek
    import sleek.autograd as ag
    from sleek import _hosted_launch, cuda
    from sleek._dtype import bf16_u16_to_f32, f32_to_bf16_u16

    rt_so = bundle_dir / "libcute_dsl_runtime.so"
    if rt_so.is_file() and not _hosted_launch._LIBS:
        _hosted_launch._LIBS.append(ctypes.CDLL(str(rt_so), mode=ctypes.RTLD_GLOBAL))

    meta = json.loads((bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))
    t0_all = time.perf_counter()
    props = cuda.get_device_properties()
    drv = cuda.driver_version()
    cap = (int(props.major), int(props.minor))

    if local_mode:
        hw_tgt = str(meta["hw_targets"][0])
        sw_tgt = str(meta["sw_targets"][0])
        aot_tgt = str(meta["aot_target"])
        flush_mb = 64
    elif cap == (10, 3):
        hw_tgt, sw_tgt, aot_tgt = "sm_103a", "sm_103f", "sm_100f"
        flush_mb = 128
    elif cap == (10, 0):
        hw_tgt, sw_tgt, aot_tgt = "sm_100a", "sm_100f", "sm_100f"
        flush_mb = 128
    else:
        hw_tgt = str(meta["hw_targets"][0])
        sw_tgt = str(meta["sw_targets"][0])
        aot_tgt = str(meta["aot_target"])
        flush_mb = 64

    print(
        f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.total_memory / (1 << 30):.1f} GiB, "
        f"driver {drv[0]}.{drv[1]}) | hw={hw_tgt} sw={sw_tgt} aot={aot_tgt}"
    )

    def _to_bf16(arr: np.ndarray) -> sleek.Tensor:
        u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
        return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).view(*arr.shape)

    def _from_bf16(t: sleek.Tensor) -> np.ndarray:
        return bf16_u16_to_f32(t.view(sleek.uint16).cpu().numpy())

    # 1. 50-step sub-ULP BF16-SR unbiasedness check (HW cvt.rs.bf16x2 vs SW bit-add SR vs RTN)
    n_test = 16384
    steps_sr = 50
    lr_sr = 1e-3  # BF16 ULP at 1.0 is 7.8125e-3 (7.8x larger than step!)
    expected_mean = 1.0 - steps_sr * lr_sr  # 0.9500
    w0 = np.ones((n_test,), dtype=np.float32)
    g_ones = _to_bf16(np.ones((n_test,), dtype=np.float32))

    w_rtn = _to_bf16(w0)
    w_hw = _to_bf16(w0)
    w_sw = _to_bf16(w0)
    w_zip_hw = _to_bf16(w0)
    w_zip_sw = _to_bf16(w0)

    opt_rtn = ag.AdamW({"w": w_rtn}, lr=lr_sr, weight_decay=0.0, master_weights=False, stochastic_rounding=False, target=aot_tgt)
    opt_hw = ag.AdamW({"w": w_hw}, lr=lr_sr, weight_decay=0.0, master_weights=False, stochastic_rounding=True, target=hw_tgt, seed=17)
    opt_sw = ag.AdamW(
        {"w": w_sw}, lr=lr_sr, weight_decay=0.0, master_weights=False, stochastic_rounding=True, target=sw_tgt, use_hw_cvt_rs=False, seed=17
    )
    opt_zhw = ZipSRAdamW({"w": w_zip_hw}, lr=lr_sr, weight_decay=0.0, mode="zipsr", stochastic_rounding=True, target=hw_tgt, seed=17)
    opt_zsw = ZipSRAdamW(
        {"w": w_zip_sw}, lr=lr_sr, weight_decay=0.0, mode="zipsr", stochastic_rounding=True, target=sw_tgt, use_hw_cvt_rs=False, seed=17
    )

    for _ in range(steps_sr):
        opt_rtn.step({"w": g_ones})
        opt_hw.step({"w": g_ones})
        opt_sw.step({"w": g_ones})
        opt_zhw.step({"w": g_ones})
        opt_zsw.step({"w": g_ones})
    cuda.synchronize()

    m_rtn = float(np.mean(_from_bf16(w_rtn)))
    m_hw = float(np.mean(_from_bf16(w_hw)))
    m_sw = float(np.mean(_from_bf16(w_sw)))
    m_zhw = float(np.mean(_from_bf16(w_zip_hw)))
    m_zsw = float(np.mean(_from_bf16(w_zip_sw)))

    assert m_rtn == 1.0, f"expected BF16-RTN stagnation at 1.0, got {m_rtn}"
    assert abs(m_hw - expected_mean) < 0.012, f"HW SR unbiasedness failed: {m_hw}"
    assert abs(m_sw - expected_mean) < 0.012, f"SW SR unbiasedness failed: {m_sw}"
    assert abs(m_zhw - expected_mean) < 0.015, f"ZipSR HW unbiasedness failed: {m_zhw}"
    assert abs(m_zsw - expected_mean) < 0.015, f"ZipSR SW unbiasedness failed: {m_zsw}"

    sr_check = {
        "pass": True,
        "steps": steps_sr,
        "lr": lr_sr,
        "expected_mean": expected_mean,
        "bf16_rtn_mean": round(m_rtn, 5),
        "adamw_sr_hw_mean": round(m_hw, 5),
        "adamw_sr_sw_mean": round(m_sw, 5),
        "zipsr_hw_mean": round(m_zhw, 5),
        "zipsr_sw_mean": round(m_zsw, 5),
    }
    print(
        f"[SR CHECK PASS] expected={expected_mean:.4f} | RTN={m_rtn:.4f} | "
        f"AdamW-SR(HW={m_hw:.4f}, SW={m_sw:.4f}) | ZipSR(HW={m_zhw:.4f}, SW={m_zsw:.4f})"
    )

    # 2. L2-flushed time_graph throughput & bandwidth at 16.78M and 67.11M BF16 params
    sizes = (("16.78M", (4096, 4096)), ("67.11M", (8192, 8192)))
    bench_out: dict[str, Any] = {}
    for label_sz, shape in sizes:
        n_params = int(math.prod(shape))
        g_bf16 = _to_bf16(np.full(shape, 1e-3, dtype=np.float32))
        variants: dict[str, Any] = {}
        specs = [
            (
                "adamw_fp32_master",
                28.0,
                lambda w: ag.AdamW({"w": w}, lr=1e-3, weight_decay=0.01, master_weights=True, stochastic_rounding=False, target=aot_tgt),
            ),
            (
                "adamw_sr_hw",
                22.0,
                lambda w: ag.AdamW({"w": w}, lr=1e-3, weight_decay=0.01, master_weights=False, stochastic_rounding=True, target=hw_tgt),
            ),
            (
                "adamw_sr_sw",
                22.0,
                lambda w: ag.AdamW(
                    {"w": w},
                    lr=1e-3,
                    weight_decay=0.01,
                    master_weights=False,
                    stochastic_rounding=True,
                    target=sw_tgt,
                    use_hw_cvt_rs=False,
                ),
            ),
            (
                "zipsr_hw",
                8.125,
                lambda w: ZipSRAdamW({"w": w}, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=hw_tgt),
            ),
            (
                "zipsr_sw",
                8.125,
                lambda w: ZipSRAdamW(
                    {"w": w}, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True, target=sw_tgt, use_hw_cvt_rs=False
                ),
            ),
            (
                "ze_eden_hw",
                8.125,
                lambda w: ZipSRAdamW({"w": w}, lr=1e-3, weight_decay=0.01, mode="ze_eden", stochastic_rounding=True, target=hw_tgt),
            ),
        ]
        for vname, traffic_bpp, make_opt in specs:
            w_bf16 = _to_bf16(np.full(shape, 0.5, dtype=np.float32))
            opt = make_opt(w_bf16)
            opt.prepare({"w": g_bf16})
            rep = cuda.time_graph(
                lambda _opt=opt, _g=g_bf16: _opt.step({"w": _g}),
                warmup=5,
                reps=25,
                graph_iters=1,
                flush_l2_mb=flush_mb,
                label=f"{label_sz}_{vname}",
            )
            med_us = round(float(rep.median_us), 2)
            gb_s = round((n_params * traffic_bpp / 1e9) / (med_us / 1e6), 1)
            b_params_s = round((n_params / 1e9) / (med_us / 1e6), 2)
            variants[vname] = {
                "median_us": med_us,
                "min_us": round(float(rep.min_us), 2),
                "p95_us": round(float(rep.p95_us), 2),
                "state_bytes": int(opt.state_bytes),
                "state_bytes_per_param": round(opt.state_bytes / n_params, 4),
                "traffic_bytes_per_param": traffic_bpp,
                "eff_bandwidth_gb_s": gb_s,
                "billion_params_per_s": b_params_s,
            }
            print(
                f"  [{label_sz}] {vname:20s}: {med_us:7.2f} us | {gb_s:7.1f} GB/s | "
                f"{b_params_s:6.2f} B params/s | state={opt.state_bytes / (1 << 20):6.1f} MiB"
            )
            del opt, w_bf16
            cuda.empty_cache()

        fp32_us = variants["adamw_fp32_master"]["median_us"]
        for vrec in variants.values():
            vrec["speedup_vs_fp32_master"] = round(fp32_us / max(1e-6, vrec["median_us"]), 2)
        bench_out[label_sz] = {"shape": list(shape), "params": n_params, "flush_l2_mb": flush_mb, "variants": variants}
        del g_bf16
        cuda.empty_cache()

    elapsed_s = round(time.perf_counter() - t0_all, 2)
    return {
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "vram_gib": round(props.total_memory / (1 << 30), 2),
        "driver": f"{drv[0]}.{drv[1]}",
        "hw_target": hw_tgt,
        "sw_target": sw_tgt,
        "aot_target": aot_tgt,
        "hw_cvt_rs_active": hw_tgt in ("sm_100a", "sm_103a"),
        "worker_elapsed_s": elapsed_s,
        "sr_unbiasedness_check": sr_check,
        "throughput_and_bandwidth": bench_out,
    }


# --------------------------------------------------------------------------- Stage 3: Modal Dispatch w/ Hard USD Cap


def _ledger_spent_usd(ledger_path: Path) -> float:
    if not ledger_path.is_file():
        return 0.0
    total = 0.0
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            total += float(rec.get("modal_est_usd", 0.0))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return total


def _append_ledger(
    ledger_path: Path,
    *,
    gpu: str,
    wall_s: float,
    worker_s: float,
    usd_per_s: float,
    status: str,
) -> float:
    cost = round(wall_s * usd_per_s, 4)
    rec = {
        "ts": dt_mod.datetime.now(dt_mod.UTC).isoformat(timespec="seconds"),
        "gpu": gpu,
        "modal_wall_s": round(wall_s, 2),
        "worker_elapsed_s": round(worker_s, 2),
        "usd_per_s": usd_per_s,
        "modal_est_usd": cost,
        "status": status,
    }
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return cost


def dispatch_modal(gpus: list[str], bundle_dir: Path, *, max_usd: float) -> None:
    import modal

    meta_path = bundle_dir / "bundle_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing bundle at {bundle_dir}; run --build-only first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    pkg_stage_dir = Path(meta["pkg_stage_dir"])
    if not (pkg_stage_dir / "sleek").is_dir():
        raise FileNotFoundError(f"Staged sleek package dir not found: {pkg_stage_dir}")

    img = (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.14")
        .pip_install("numpy>=2.0,<3")
        .add_local_dir(str(pkg_stage_dir), "/opt/sleek_pkg", copy=True)
        .add_local_dir(str(bundle_dir), "/opt/zipsr_bundle", copy=True, ignore=["pkg", "pkg/**"])
        .add_local_file(str(HERE / "zipsr_adamw.py"), "/opt/zipsr_exp/zipsr_adamw.py", copy=True)
        .add_local_file(str(Path(__file__).resolve()), "/opt/zipsr_exp/run_modal_b200_b300.py", copy=True)
        .env(
            {
                "PYTHONPATH": "/opt/sleek_pkg:/opt/zipsr_exp",
                "SLEEK_DSL_BLOCK": "torch",
                "SLEEK_PTX_OFFLINE": "1",
                "SLEEK_AOT_OFFLINE": "1",
            }
        )
    )

    run_spent = 0.0
    for gpu in gpus:
        rate = PRICES_USD_PER_S[gpu]
        # Guard against worst-case 60s launch before spinning up container
        if run_spent + rate * 60.0 > max_usd:
            raise RuntimeError(f"Budget guard tripped before {gpu}: spent=${run_spent:.4f}, max=${max_usd:.2f}")

        app = modal.App(f"sleek-zipsr-{gpu.lower()}")

        @app.function(gpu=gpu, image=img, timeout=120, scaledown_window=2, max_containers=1, serialized=True)
        def _remote_run() -> dict[str, Any]:
            import sys as _sys
            from pathlib import Path as _P

            _sys.path.insert(0, "/opt/zipsr_exp")
            import run_modal_b200_b300 as _drv

            return _drv.run_worker(_P("/opt/zipsr_bundle"), local_mode=False)

        t0 = time.perf_counter()
        status = "ok"
        res: dict[str, Any] | None = None
        try:
            with app.run():
                res = _remote_run.remote()
        except Exception:
            status = "failed"
            raise
        finally:
            wall_s = time.perf_counter() - t0
            worker_s = float(res.get("worker_elapsed_s", 0.0)) if res else 0.0
            cost = _append_ledger(
                BUDGET_LEDGER,
                gpu=gpu,
                wall_s=wall_s,
                worker_s=worker_s,
                usd_per_s=rate,
                status=status,
            )
            run_spent += cost
            cum = _ledger_spent_usd(BUDGET_LEDGER)
            print(
                f"[MODAL {gpu}] modal_wall_s={wall_s:.2f}s worker_elapsed_s={worker_s:.2f}s "
                f"usd_per_s=${rate:.4f} modal_est_usd=${cost:.4f} (run=${run_spent:.4f}/${max_usd:.2f}, ledger=${cum:.4f})"
            )

        if res is not None:
            res["modal_wall_s"] = round(wall_s, 2)
            res["usd_per_s"] = rate
            res["modal_est_usd"] = cost
            out_path = HERE / f"results_modal_{gpu.lower()}.json"
            out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {gpu} results -> {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & dispatch ZipSR-AdamW Blackwell bundle to Modal B200/B300")
    ap.add_argument("--build-only", action="store_true", help="Precompile sm_100a/103a + sm_100f/103f bundle on CPU ($0.00)")
    ap.add_argument("--local-dry-run", action="store_true", help="Build sm_120a bundle & run offline on local GPU ($0.00)")
    ap.add_argument("--gpus", nargs="+", choices=["B200", "B300"], default=[], help="Modal GPUs to verify on")
    ap.add_argument("--max-usd", type=float, default=0.50, help="Hard USD budget cap for Modal dispatch")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Local bundle directory")
    args = ap.parse_args()

    if args.build_only:
        build_bundle(
            args.bundle,
            hw_targets=("sm_100a", "sm_103a"),
            sw_targets=("sm_100f", "sm_103f"),
            aot_target="sm_100f",
        )
        return 0

    if args.local_dry_run:
        local_b = args.bundle.parent / ".modal_bundle_sm120a_dryrun"
        build_bundle(
            local_b,
            hw_targets=("sm_120a",),
            sw_targets=("sm_120a",),
            aot_target="sm_120a",
        )
        # Clear lru_caches so worker proves 100% disk-cache hit with SLEEK_PTX_OFFLINE=1 & SLEEK_AOT_OFFLINE=1
        from zipsr_adamw import compile_zipsr_cubin

        from sleek.autograd._sr_ptx import (
            compile_adamw_bf16_sr_cubin,
            compile_tick_u32_cubin,
        )

        compile_zipsr_cubin.cache_clear()
        compile_adamw_bf16_sr_cubin.cache_clear()
        compile_tick_u32_cubin.cache_clear()
        res = run_worker(local_b, local_mode=True)
        print(f"LOCAL OFFLINE DRY RUN PASS: {res['gpu']} ({res['worker_elapsed_s']}s)")
        return 0

    if args.gpus:
        dispatch_modal(args.gpus, args.bundle, max_usd=float(args.max_usd))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
