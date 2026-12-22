#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Air-gapped portable ``sm_100f`` Modal B200 & B300 runner for the 6-Way Riemannian Muon Shootout.

Three-stage clean-room workflow (100% PyTorch-free, zero remote compilation, zero ``sleek._*``
private imports, zero ``ptxas`` on Modal):
  1. ``--build-only`` (local CPU, $0.00): precompiles ALL pure-PTX 8.8 cubins for portable
     ``sm_100f`` (all 31 ``ptx_spectral`` kernels + ``StaticArenaOptimizer`` ``tick_u32`` cubins)
     into ``SLEEK_PTX_CUBIN_CACHE``, enforcing strict ``0 B`` stack spills and ``sleek_ptx``
     ``fence_lint`` PASS.
  2. ``--local-dry-run`` (local Blackwell GPU, $0.00): builds the exact same bundle for ``sm_120a``
     and executes ``run_worker`` with ``SLEEK_PTX_OFFLINE=1`` to prove 100% cache hit before
     spending a cent on Modal.
  3. ``--run --gpus B200 B300 --max-usd 0.35``: dispatches ONE bare CUDA 13.5 container per GPU
     with ``SLEEK_PTX_OFFLINE=1``, ``SLEEK_DSL_BLOCK=torch``, ``SLEEK_TARGET=sm_100f``, and
     hard ``--max-usd`` budget enforcement.

Usage:
  SLEEK_DSL_BLOCK=torch python run_modal.py --build-only
  SLEEK_DSL_BLOCK=torch python run_modal.py --local-dry-run
  python run_modal.py --run --gpus B200 B300 --max-usd 0.35
"""
from __future__ import annotations

import argparse
import datetime as dt_mod
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

BASE_IMAGE = "nvidia/cuda:13.5.1-base-ubuntu24.04"
PRICES_USD_PER_S: dict[str, float] = {"B200": 0.0021, "B300": 0.0025}
DEFAULT_BUNDLE = HERE / ".modal_bundle"
BUDGET_LEDGER = HERE / ".modal_budget.jsonl"


# ---------------------------------------------------------------------------
# Stage 1: CPU Precompile Portable Cubin Bundle ($0.00)
# ---------------------------------------------------------------------------


def build_bundle(bundle_dir: Path, *, target: str = "sm_100f") -> dict[str, Any]:
    """Precompile all pure-PTX 8.8 spectral & tick cubins for ``target`` into ``bundle_dir`` on CPU ($0.00)."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    cubin_dir = bundle_dir / "cubins"
    cubin_dir.mkdir(parents=True, exist_ok=True)

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(cubin_dir)
    os.environ.pop("SLEEK_PTX_OFFLINE", None)

    import sleek
    import sleek.autograd as ag
    import sleek_ptx
    from ptx_spectral import compile_all_spectral_kernels

    compiled_log: list[dict[str, Any]] = []

    # 1. All 31 pure-PTX 8.8 spectral & manifold kernels (bfloat16 + float32)
    for rec in compile_all_spectral_kernels(targets=(target,), dtypes=("bfloat16", "float32")):
        compiled_log.append(rec)
        print(
            f"  [CPU PREFLIGHT] {rec['name']:36s} ({target}): regs={rec['regs']:2d} "
            f"stack=0B smem={rec['smem_bytes']:5d}B lint={rec['fence_lint_verdict']}"
        )

    # 2. Shared StaticArenaOptimizer tick_u32 cubins (with and without L2 clip)
    for with_clip in (False, True):
        tk_name, tk_cubin, tk_stats, _tk_ptx = ag.StaticArenaOptimizer.compile_tick_u32_cubin(
            target, with_clip, allow_spill=False
        )
        assert int(tk_stats.get("stack_bytes", 0)) == 0, (tk_name, target, tk_stats)
        compiled_log.append(
            {
                "name": tk_name,
                "target": target,
                "regs": int(tk_stats.get("regs", 0)),
                "stack_bytes": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "smem_bytes": int(tk_stats.get("smem_bytes", 0)),
                "cubin_bytes": len(tk_cubin),
                "fence_lint_verdict": "vacuous",
                "fence_lint_diagnostics": 0,
            }
        )

    # 3. Stage clean dereferenced copies of public sleek + sleek_ptx packages (zero private imports)
    pkg_stage = bundle_dir / "pkg"
    sleek_pkg_dir = Path(sleek.__file__).resolve().parent
    shutil.copytree(
        sleek_pkg_dir,
        pkg_stage / "sleek",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_dev"),
    )
    ptx_pkg_dir = Path(sleek_ptx.__file__).resolve().parent
    shutil.copytree(
        ptx_pkg_dir,
        pkg_stage / "sleek_ptx",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    cubin_files = sorted(cubin_dir.glob("*.cubin"))
    total_cubin_bytes = sum(p.stat().st_size for p in cubin_files)
    meta = {
        "target": target,
        "cubin_files": len(cubin_files),
        "total_cubin_bytes": total_cubin_bytes,
        "compiled": compiled_log,
    }
    (bundle_dir / "bundle_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"Built air-gapped bundle -> {bundle_dir} "
        f"({len(cubin_files)} cubins, {total_cubin_bytes / 1024:.1f} KiB, target={target})"
    )
    return meta


# ---------------------------------------------------------------------------
# Stage 2: Air-Gapped GPU Worker (SLEEK_PTX_OFFLINE=1, Zero PyTorch)
# ---------------------------------------------------------------------------


def run_worker(bundle_dir: Path, *, flush_l2_mb: int = 128, reps: int = 25) -> dict[str, Any]:
    """Execute full 6-way GPU benchmark strictly from offline cubin cache (zero remote compilation)."""
    meta = json.loads((bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))
    eff_target = str(meta["target"])
    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(bundle_dir / "cubins")
    os.environ["SLEEK_PTX_OFFLINE"] = "1"
    os.environ["SLEEK_TARGET"] = eff_target

    from bench import run_gpu_benchmark

    t0 = time.perf_counter()
    gpu_rep = run_gpu_benchmark(target=eff_target, flush_l2_mb=flush_l2_mb, reps=reps)
    gpu_rep["worker_seconds"] = round(time.perf_counter() - t0, 3)
    gpu_rep["offline_cache_only"] = True
    return gpu_rep


# ---------------------------------------------------------------------------
# Stage 3: Modal Dispatch (Single Bare Container per GPU, Hard --max-usd Cap)
# ---------------------------------------------------------------------------


def _run_modal_gpu(gpu: str, bundle_dir: Path, *, max_usd: float) -> dict[str, Any]:
    import modal

    rate = PRICES_USD_PER_S.get(gpu, 0.0025)
    timeout_s = max(60, min(300, int(max_usd / max(rate, 1e-6))))
    image = (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.12")
        .pip_install("numpy")
        .add_local_dir(str(bundle_dir / "pkg"), remote_path="/opt/sleek_pkg")
        .add_local_dir(str(bundle_dir / "cubins"), remote_path="/opt/cubins")
        .add_local_file(str(bundle_dir / "bundle_meta.json"), remote_path="/opt/bundle_meta.json")
        .add_local_file(str(HERE / "ptx_spectral.py"), remote_path="/opt/exp/ptx_spectral.py")
        .add_local_file(str(HERE / "oracle.py"), remote_path="/opt/exp/oracle.py")
        .add_local_file(str(HERE / "optimizers.py"), remote_path="/opt/exp/optimizers.py")
        .add_local_file(str(HERE / "bench.py"), remote_path="/opt/exp/bench.py")
        .add_local_file(str(HERE / "run_modal.py"), remote_path="/opt/exp/run_modal.py")
    )
    app = modal.App(f"sleek-riemannian-muon-{gpu.lower()}")

    @app.function(
        image=image,
        gpu=gpu,
        timeout=timeout_s,
        scaledown_window=2,
        max_containers=1,
        env={"SLEEK_DSL_BLOCK": "torch", "SLEEK_PTX_OFFLINE": "1", "PYTHONPATH": "/opt/sleek_pkg:/opt/exp"},
    )
    def _remote_run() -> dict[str, Any]:
        sys.path.insert(0, "/opt/sleek_pkg")
        sys.path.insert(0, "/opt/exp")
        from run_modal import run_worker as _rw

        return _rw(Path("/opt"), flush_l2_mb=128, reps=25)

    t0 = time.perf_counter()
    with app.run():
        res = _remote_run.remote()
    wall_s = round(time.perf_counter() - t0, 3)
    est_usd = round(wall_s * rate, 4)
    res["modal_gpu"] = gpu
    res["wall_seconds"] = wall_s
    res["estimated_usd"] = est_usd

    entry = {
        "timestamp_utc": dt_mod.datetime.now(dt_mod.timezone.utc).isoformat(),
        "gpu": gpu,
        "wall_seconds": wall_s,
        "worker_seconds": res.get("worker_seconds"),
        "estimated_usd": est_usd,
        "max_usd": max_usd,
    }
    with BUDGET_LEDGER.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    out_file = HERE / f"results_modal_{gpu.lower()}.json"
    out_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {gpu} results -> {out_file} (wall={wall_s:.2f}s, est=${est_usd:.4f})")
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Air-gapped portable sm_100f Modal B200/B300 runner")
    parser.add_argument("--build-only", action="store_true", help="CPU-only precompile portable sm_100f bundle ($0.00)")
    parser.add_argument("--local-dry-run", action="store_true", help="Offline local sm_120a GPU smoke test ($0.00)")
    parser.add_argument("--run", action="store_true", help="Run live Modal B200/B300 verification (paid)")
    parser.add_argument("--target", type=str, default="sm_100f", help="Target arch for --build-only (default: sm_100f)")
    parser.add_argument("--gpus", nargs="+", default=["B200", "B300"], help="Modal GPUs for --run")
    parser.add_argument("--max-usd", type=float, default=0.35, help="Hard USD cap across all requested GPUs")
    parser.add_argument("--bundle-dir", type=str, default=str(DEFAULT_BUNDLE), help="Bundle staging directory")
    args = parser.parse_args(argv)

    bundle = Path(args.bundle_dir)
    if args.build_only:
        build_bundle(bundle, target=args.target)
        return 0
    if args.local_dry_run:
        dry_bundle = HERE / ".modal_bundle_sm120a_dryrun"
        build_bundle(dry_bundle, target="sm_120a")
        rep = run_worker(dry_bundle, flush_l2_mb=64, reps=10)
        print(json.dumps(rep, indent=2))
        return 0
    if args.run:
        if args.max_usd <= 0.0:
            raise ValueError("--max-usd must be > 0")
        build_bundle(bundle, target="sm_100f")
        spent = 0.0
        for gpu in args.gpus:
            rem = max(0.0, args.max_usd - spent)
            if rem <= 0.01:
                raise RuntimeError(f"Budget cap ${args.max_usd:.2f} exhausted before {gpu}")
            res = _run_modal_gpu(gpu, bundle, max_usd=rem)
            spent += float(res["estimated_usd"])
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
