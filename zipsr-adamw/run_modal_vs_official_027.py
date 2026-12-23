#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Precompile Sleek Blackwell cubins on CPU ($0.00) & run Sleek vs. ``zipsr-adamw==0.2.7`` on Modal B200.

Three-stage reproducible workflow:
  1. ``--build-only`` (local CPU, $0.00, under ``sleek-dev`` or ``sleek-ref``):
     Precompiles Sleek's ``sm_100a`` (HW ``cvt.rs.bf16x2.f32``), ``sm_100f`` (SW bit-add SR),
     experimental clean-room ``nodiv`` ablation cubins, and ``sm_100f`` FP32-master AOT ``.so``
     with strict ``0 B`` local-memory stack spills, staging a clean dereferenced Sleek package.
  2. ``--local-dry-run`` (local RTX 5070 Ti, $0.00, under ``sleek-ref`` + ``zipsr-027-overlay``):
     Builds the identical bundle for ``sm_120a`` and runs ``bench_vs_official_027.py`` with
     ``SLEEK_PTX_OFFLINE=1`` and ``SLEEK_AOT_OFFLINE=1`` against the official
     ``zipsr-adamw==0.2.7`` wheel to guarantee 100% cache hit before spending a cent on Modal.
  3. ``--gpu B200 --max-usd 0.50`` (under ``sleek-remote``):
     Dispatches ONE single Modal B200 container (``nvidia/cuda:13.5.1-devel-ubuntu24.04``,
     Python ``3.14``, ``torch==2.13.0+cu130``, ``triton==3.7.1``, ``zipsr-adamw==0.2.7``) with
     the offline Sleek bundle mounted, runs the exact same head-to-head worker, saves
     ``results_vs_official_027_modal_b200.json``, and records spend to ``.modal_budget.jsonl``.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt_mod
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BASE_IMAGE = "nvidia/cuda:13.5.1-devel-ubuntu24.04"
PRICES_USD_PER_S: dict[str, float] = {"B200": 0.0021, "B300": 0.0025}
DEFAULT_BUNDLE = HERE / ".modal_bundle_vs_027"
BUDGET_LEDGER = HERE / ".modal_budget.jsonl"

_PRELOADED_LIBS: list[ctypes.CDLL] = []


def _load_local_module(alias: str, filename: str) -> Any:
    if alias in sys.modules:
        return sys.modules[alias]
    path = HERE / filename
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def _find_cutlass_runtime_lib() -> Path:
    search_roots: list[Path] = []
    spec = importlib.util.find_spec("nvidia_cutlass_dsl")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            search_roots.append(Path(loc))
    for venv_name in ("sleek-dev", "sleek-ref"):
        cand_root = Path(f"/data/agent/sleek/venvs/{venv_name}")
        if cand_root.is_dir():
            search_roots.append(cand_root)
    cands: list[Path] = []
    for root in search_roots:
        for p in sorted(root.rglob("libcute_dsl_runtime.so")):
            if "stubs" not in p.parts:
                cands.append(p)
    for p in cands:
        if "cu13" in p.parts:
            return p
    if cands:
        return cands[0]
    raise FileNotFoundError("libcute_dsl_runtime.so not found in active venv or sleek-dev/sleek-ref")


def _find_sleek_native_so() -> Path:
    spec = importlib.util.find_spec("sleek._native")
    if spec is None or not spec.origin:
        raise FileNotFoundError("Could not locate compiled sleek native extension via importlib.util.find_spec")
    return Path(spec.origin).resolve()


# --------------------------------------------------------------------------- Stage 1: CPU Precompile Bundle ($0.00)


def build_bundle(
    bundle_dir: Path,
    *,
    hw_target: str,
    sw_target: str,
    aot_target: str,
) -> dict[str, Any]:
    """Precompile all Sleek cubins (baseline HW/SW, ZE-EDEN, clean-room nodiv ablation) + AOT .so on CPU."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    cubin_dir = bundle_dir / "cubins"
    sleek_home_dir = bundle_dir / "sleek_home"
    cubin_dir.mkdir(parents=True, exist_ok=True)
    sleek_home_dir.mkdir(parents=True, exist_ok=True)

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(cubin_dir)
    os.environ["SLEEK_HOME"] = str(sleek_home_dir)

    sleek_zipsr = _load_local_module("sleek_zipsr_exp", "zipsr_adamw.py")
    bench_mod = _load_local_module("bench_vs_official_027_mod", "bench_vs_official_027.py")

    import sleek
    import sleek.autograd as ag
    import sleek_ptx as _sleek_ptx_mod

    sleek_zipsr.compile_zipsr_cubin.cache_clear()
    sleek_zipsr.compile_zipsr_v3_mt_cubin.cache_clear()
    sleek_zipsr.compile_zipsr_v4_mt_cubin.cache_clear()
    bench_mod.compile_zipsr_nodiv_exp_cubin.cache_clear()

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

    expect_hw = hw_target in ("sm_100a", "sm_103a")

    # 1. Sleek ZipSR v1 baseline, v2, v3, v4 (HW + SW), v3/v4 fused multi-tensor, ZE-EDEN, and clean-room nodiv ablation
    for kv in ("v1", "v2", "v3", "v4"):
        pdl_vals = (True, False) if kv == "v4" else (False,)
        for pdl_v in pdl_vals:
            tag = f"{kv}_pdl{int(pdl_v)}" if kv == "v4" else kv
            _, _, st, ptx = sleek_zipsr.compile_zipsr_cubin(
                hw_target, "bfloat16", "bfloat16", "zipsr", True, False, None, False, kv, pdl_v
            )
            assert ("cvt.rs.bf16x2.f32" in ptx) is expect_hw
            _rec(f"zipsr_{tag}_hw", hw_target, st, has_hw=("cvt.rs.bf16x2.f32" in ptx))
            if sw_target != hw_target and (kv != "v4" or pdl_v):
                _, _, st_sw, ptx_sw = sleek_zipsr.compile_zipsr_cubin(
                    sw_target, "bfloat16", "bfloat16", "zipsr", True, False, False, False, kv, pdl_v
                )
                assert "cvt.rs.bf16x2.f32" not in ptx_sw
                _rec(f"zipsr_{tag}_sw", sw_target, st_sw, has_hw=False)

    _, _, st_mt, ptx_mt = sleek_zipsr.compile_zipsr_v3_mt_cubin(hw_target, True, None, False)
    assert ("cvt.rs.bf16x2.f32" in ptx_mt) is expect_hw
    _rec("zipsr_v3_mt_hw", hw_target, st_mt, has_hw=("cvt.rs.bf16x2.f32" in ptx_mt))
    if sw_target != hw_target:
        _, _, st_mt_sw, ptx_mt_sw = sleek_zipsr.compile_zipsr_v3_mt_cubin(sw_target, True, False, False)
        assert "cvt.rs.bf16x2.f32" not in ptx_mt_sw
        _rec("zipsr_v3_mt_sw", sw_target, st_mt_sw, has_hw=False)

    _, _, st_mt4, ptx_mt4 = sleek_zipsr.compile_zipsr_v4_mt_cubin(hw_target, True, None, False, use_pdl=True)
    assert ("cvt.rs.bf16x2.f32" in ptx_mt4) is expect_hw
    _rec("zipsr_v4_mt_hw", hw_target, st_mt4, has_hw=("cvt.rs.bf16x2.f32" in ptx_mt4))
    if sw_target != hw_target:
        _, _, st_mt4_sw, ptx_mt4_sw = sleek_zipsr.compile_zipsr_v4_mt_cubin(sw_target, True, False, False, use_pdl=True)
        assert "cvt.rs.bf16x2.f32" not in ptx_mt4_sw
        _rec("zipsr_v4_mt_sw", sw_target, st_mt4_sw, has_hw=False)

    _, _, st_ed, ptx_ed = sleek_zipsr.compile_zipsr_cubin(hw_target, "bfloat16", "bfloat16", "ze_eden", True, False, None, False, "v1")
    assert ("cvt.rs.bf16x2.f32" in ptx_ed) is expect_hw
    _rec("zipsr_ze_eden_hw", hw_target, st_ed, has_hw=("cvt.rs.bf16x2.f32" in ptx_ed))

    _, _, st_nd, ptx_nd = bench_mod.compile_zipsr_nodiv_exp_cubin(hw_target, "bfloat16", "bfloat16", True, None, False)
    assert ("cvt.rs.bf16x2.f32" in ptx_nd) is expect_hw
    _rec("zipsr_nodiv_exp", hw_target, st_nd, has_hw=("cvt.rs.bf16x2.f32" in ptx_nd))

    # 2. Pure-PTX tick_u32 & AdamW BF16-SR (public API)
    for tgt in dict.fromkeys((hw_target, sw_target)):
        _, _, st_tk, _ = ag.StaticArenaOptimizer.compile_tick_u32_cubin(tgt, False, False)
        _rec("tick_u32_noclip", tgt, st_tk)

    ag.AdamW.precompile_kernels(
        {"w": ((4096, 4096), "bfloat16")},
        target=hw_target,
        master_weights=False,
        stochastic_rounding=True,
        allow_spill=False,
    )
    print(f"  [CPU PREFLIGHT] {'adamw_bf16_sr_hw':30s} ({hw_target:7s}): 0B")
    if sw_target != hw_target:
        ag.AdamW.precompile_kernels(
            {"w": ((4096, 4096), "bfloat16")},
            target=sw_target,
            master_weights=False,
            stochastic_rounding=True,
            use_hw_cvt_rs=False,
            allow_spill=False,
        )
        print(f"  [CPU PREFLIGHT] {'adamw_bf16_sr_sw':30s} ({sw_target:7s}): 0B")

    # 3. Portable AOT .so kernels for FP32-master AdamW & BF16-RTN stagnation baseline
    for sh in ((4096, 4096), (8192, 8192), (1024, 1024)):
        ag.AdamW.precompile_kernels(
            {"w": (sh, "bfloat16")},
            target=aot_target,
            master_weights=True,
            stochastic_rounding=False,
            allow_spill=False,
        )
    ag.AdamW.precompile_kernels(
        {"w": ((128, 128), "bfloat16")},
        target=aot_target,
        master_weights=False,
        stochastic_rounding=False,
        allow_spill=False,
    )
    print(f"  [CPU PREFLIGHT] {'adamw_fp32_master + rtn (AOT)':30s} ({aot_target:7s}): AOT .so 0B")

    # 4. Compute PTX instruction audit locally on CPU (zero remote ptxas needed)
    ptx_audit = bench_mod.run_cpu_audit(targets=tuple(dict.fromkeys((hw_target, sw_target))))

    rt_lib = _find_cutlass_runtime_lib()
    shutil.copy2(rt_lib, bundle_dir / "libcute_dsl_runtime.so")

    pkg_stage = bundle_dir / "pkg"
    if pkg_stage.exists():
        shutil.rmtree(pkg_stage)
    sleek_src = Path(sleek.__file__).resolve().parent
    shutil.copytree(
        sleek_src,
        pkg_stage / "sleek",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_dev"),
    )
    native_so = _find_sleek_native_so()
    shutil.copy2(native_so, pkg_stage / "sleek" / native_so.name)
    ptx_src = Path(_sleek_ptx_mod.__file__).resolve().parent
    shutil.copytree(
        ptx_src,
        pkg_stage / "sleek_ptx",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    meta = {
        "hw_target": hw_target,
        "sw_target": sw_target,
        "aot_target": aot_target,
        "pkg_stage_dir": str(pkg_stage),
        "native_so": native_so.name,
        "cubin_files": len(list(cubin_dir.glob("*.cubin"))),
        "compiled": compiled_log,
        "sleek_ptx_audit": ptx_audit,
    }
    (bundle_dir / "bundle_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built bundle -> {bundle_dir} ({meta['cubin_files']} cubins, hw={hw_target}, sw={sw_target}, aot={aot_target})")
    return meta


# --------------------------------------------------------------------------- Stage 2: Offline-Sleek + Official-Triton Worker


def run_worker(bundle_dir: Path, *, local_mode: bool = False) -> dict[str, Any]:
    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(bundle_dir / "cubins")
    os.environ["SLEEK_HOME"] = str(bundle_dir / "sleek_home")
    os.environ["SLEEK_PTX_OFFLINE"] = "1"
    os.environ["SLEEK_AOT_OFFLINE"] = "1"

    rt_so = bundle_dir / "libcute_dsl_runtime.so"
    if rt_so.is_file():
        os.environ["SLEEK_RUNTIME_LIBS"] = str(rt_so)
        _PRELOADED_LIBS.append(ctypes.CDLL(str(rt_so), mode=ctypes.RTLD_GLOBAL))

    meta = json.loads((bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))
    bench_mod = _load_local_module("bench_vs_official_027_mod", "bench_vs_official_027.py")
    res = bench_mod.run_head_to_head(
        include_nodiv_exp=True,
        hw_target=str(meta["hw_target"]),
        sw_target=str(meta["sw_target"]),
        aot_target=str(meta["aot_target"]),
        flush_l2_mb=64 if local_mode else 128,
        warmup=5,
        reps=25,
    )
    res["sleek_ptx_audit"] = meta.get("sleek_ptx_audit", {})
    return res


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
    tag: str,
) -> float:
    cost = round(wall_s * usd_per_s, 4)
    rec = {
        "ts": dt_mod.datetime.now(dt_mod.UTC).isoformat(timespec="seconds"),
        "tag": tag,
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


def dispatch_modal(gpu: str, bundle_dir: Path, *, max_usd: float) -> Path:
    import modal

    meta_path = bundle_dir / "bundle_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing bundle at {bundle_dir}; run --build-only first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    pkg_stage_dir = Path(meta["pkg_stage_dir"])
    if not (pkg_stage_dir / "sleek").is_dir():
        raise FileNotFoundError(f"Staged sleek package dir not found: {pkg_stage_dir}")

    rate = PRICES_USD_PER_S[gpu]
    if rate * 60.0 > max_usd:
        raise RuntimeError(f"Budget guard tripped before {gpu}: min 60s reserve=${rate * 60.0:.4f} > max=${max_usd:.2f}")

    img = (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.14")
        .apt_install("gcc")
        .pip_install("numpy>=2.0,<3")
        .pip_install("torch==2.13.0", "triton==3.7.1", index_url="https://download.pytorch.org/whl/cu130")
        .pip_install("zipsr-adamw==0.2.7", extra_options="--no-deps")
        .add_local_dir(str(pkg_stage_dir), "/opt/sleek_pkg", copy=True)
        .add_local_dir(str(bundle_dir), "/opt/zipsr_bundle", copy=True, ignore=["pkg", "pkg/**"])
        .add_local_file(str(HERE / "zipsr_adamw.py"), "/opt/zipsr_exp/zipsr_adamw.py", copy=True)
        .add_local_file(str(HERE / "bench_vs_official_027.py"), "/opt/zipsr_exp/bench_vs_official_027.py", copy=True)
        .add_local_file(str(Path(__file__).resolve()), "/opt/zipsr_exp/run_modal_vs_official_027.py", copy=True)
        .env(
            {
                "PYTHONPATH": "/opt/sleek_pkg",
                "SLEEK_PTX_OFFLINE": "1",
                "SLEEK_AOT_OFFLINE": "1",
            }
        )
    )

    app = modal.App(f"sleek-zipsr-vs-027-{gpu.lower()}")

    @app.function(gpu=gpu, image=img, timeout=240, scaledown_window=2, max_containers=1, serialized=True)
    def _remote_run() -> dict[str, Any]:
        import importlib.util as _ilu
        import sys as _sys
        from pathlib import Path as _P

        spec = _ilu.spec_from_file_location("run_modal_vs_027_drv", _P("/opt/zipsr_exp/run_modal_vs_official_027.py"))
        assert spec is not None and spec.loader is not None
        drv = _ilu.module_from_spec(spec)
        _sys.modules["run_modal_vs_027_drv"] = drv
        spec.loader.exec_module(drv)
        return drv.run_worker(_P("/opt/zipsr_bundle"), local_mode=False)

    t_app0 = time.perf_counter()
    t_gpu0: float | None = None
    status = "ok"
    res: dict[str, Any] | None = None
    try:
        with app.run():
            t_gpu0 = time.perf_counter()
            res = _remote_run.remote()
    except Exception:
        status = "failed"
        raise
    finally:
        t_end = time.perf_counter()
        total_s = t_end - t_app0
        wall_s = (t_end - t_gpu0) if t_gpu0 is not None else 0.0
        worker_s = float(res.get("worker_elapsed_s", 0.0)) if res else 0.0
        cost = _append_ledger(
            BUDGET_LEDGER,
            gpu=gpu,
            wall_s=wall_s,
            worker_s=worker_s,
            usd_per_s=rate,
            status=status,
            tag="r105-vs-official-027",
        )
        cum = _ledger_spent_usd(BUDGET_LEDGER)
        print(
            f"[MODAL {gpu}] total_s={total_s:.2f}s gpu_wall_s={wall_s:.2f}s worker_elapsed_s={worker_s:.2f}s "
            f"usd_per_s=${rate:.4f} modal_est_usd=${cost:.4f} (cap=${max_usd:.2f}, exp_ledger=${cum:.4f})"
        )

    assert res is not None
    res["modal_wall_s"] = round(wall_s, 2)
    res["usd_per_s"] = rate
    res["modal_est_usd"] = cost
    out_path = HERE / f"results_vs_official_027_modal_{gpu.lower()}.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {gpu} head-to-head results -> {out_path}")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & dispatch Sleek vs. zipsr-adamw==0.2.7 head-to-head on Modal B200")
    ap.add_argument("--build-only", action="store_true", help="Precompile sm_100a/sm_100f Sleek bundle on CPU ($0.00)")
    ap.add_argument("--local-dry-run", action="store_true", help="Build sm_120a bundle & run offline head-to-head on local RTX 5070 Ti ($0.00)")
    ap.add_argument("--gpu", choices=["B200", "B300"], default=None, help="Modal GPU to run on")
    ap.add_argument("--max-usd", type=float, default=0.50, help="Hard USD budget cap for Modal dispatch")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Local bundle directory")
    args = ap.parse_args()

    if args.build_only:
        build_bundle(args.bundle, hw_target="sm_100a", sw_target="sm_100f", aot_target="sm_100f")
        return 0

    if args.local_dry_run:
        local_b = args.bundle.parent / ".modal_bundle_vs_027_sm120a"
        build_bundle(local_b, hw_target="sm_120a", sw_target="sm_120a", aot_target="sm_120a")
        sleek_zipsr = _load_local_module("sleek_zipsr_exp", "zipsr_adamw.py")
        bench_mod = _load_local_module("bench_vs_official_027_mod", "bench_vs_official_027.py")
        sleek_zipsr.compile_zipsr_cubin.cache_clear()
        bench_mod.compile_zipsr_nodiv_exp_cubin.cache_clear()
        res = run_worker(local_b, local_mode=True)
        out_path = HERE / "results_vs_official_027_rtx5070ti.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"LOCAL OFFLINE DRY RUN + RTX 5070 Ti BENCHMARK PASS -> {out_path} ({res['worker_elapsed_s']}s)")
        return 0

    if args.gpu:
        dispatch_modal(args.gpu, args.bundle, max_usd=float(args.max_usd))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
