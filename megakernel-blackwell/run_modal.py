#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Air-gapped portable ``sm_100f`` Modal B200 & B300 runner for the Blackwell Decode Megakernel.

Strictly zero-PyTorch (``SLEEK_DSL_BLOCK=torch``) and strictly public ``sleek.*`` APIs only
(zero ``sleek._*`` private imports). Never compiles PTX on Modal (``SLEEK_PTX_OFFLINE=1``).

Workflow:
  1. ``--build-only`` (local CPU, $0.00): precompiles portable ``sm_100f`` cubins (persistent
     megakernel + 5 PDL baselines) into ``SLEEK_PTX_CUBIN_CACHE``, enforcing ``0 B`` stack spills,
     ``sleek_ptx`` ``fence_lint`` / PDL checks, and ``.gpu`` acquire/release pairing.
  2. ``--dry-run`` (local CPU, $0.00): prints exact Modal container spec and worst-case USD cap
     without contacting Modal.
  3. ``--local-dry-run`` (local RTX 5070 Ti, $0.00): builds a ``sm_120a`` bundle and runs
     ``run_worker`` in a fresh subprocess under ``SLEEK_PTX_OFFLINE=1`` to prove 100% cache hit.
  4. ``--run --gpus B200 B300 --max-usd 0.35`` (paid, requires explicit user budget): dispatches
     ONE bare container per GPU, runs verification + Single-Launch Megakernel vs Multi-Kernel
     ``CUDAGraph``+PDL benchmarks, checks cross-card ``B200 == B300`` SHA-256 parity, and logs
     spend to ``.modal_budget.jsonl``.
"""
from __future__ import annotations

import argparse
import datetime as dt_mod
import hashlib
import json
import os
import shutil
import subprocess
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
    """Precompile megakernel + PDL baseline cubins for ``target`` into ``bundle_dir`` on CPU ($0.00)."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    cubin_dir = bundle_dir / "cubins"
    cubin_dir.mkdir(parents=True, exist_ok=True)

    prev_cache = os.environ.get("SLEEK_PTX_CUBIN_CACHE")
    prev_offline = os.environ.get("SLEEK_PTX_OFFLINE")
    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(cubin_dir)
    os.environ.pop("SLEEK_PTX_OFFLINE", None)

    try:
        import sleek
        import sleek_ptx
        from ptx_megakernel import preflight_compile_all

        compiled = preflight_compile_all(targets=(target,))

        # Stage dereferenced copies of public sleek and sleek_ptx packages (includes compiled *.so)
        pkg_stage = bundle_dir / "pkg"
        if pkg_stage.exists():
            shutil.rmtree(pkg_stage)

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
            "pkg_stage_dir": str(pkg_stage),
            "cubin_files": len(cubin_files),
            "total_cubin_bytes": total_cubin_bytes,
            "compiled": compiled[target],
        }
        (bundle_dir / "bundle_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta
    finally:
        if prev_cache is None:
            os.environ.pop("SLEEK_PTX_CUBIN_CACHE", None)
        else:
            os.environ["SLEEK_PTX_CUBIN_CACHE"] = prev_cache
        if prev_offline is not None:
            os.environ["SLEEK_PTX_OFFLINE"] = prev_offline


# ---------------------------------------------------------------------------
# Stage 2: Bare GPU Worker (Zero Remote Compile, SLEEK_PTX_OFFLINE=1)
# ---------------------------------------------------------------------------


def run_worker(bundle_dir: Path, *, local_mode: bool = False) -> dict[str, Any]:
    """Run megakernel verification & A/B/C benchmarks strictly from offline cubin cache."""
    meta = json.loads((bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))
    eff_target = str(meta["target"])

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(bundle_dir / "cubins")
    os.environ["SLEEK_PTX_OFFLINE"] = "1"
    os.environ["SLEEK_TARGET"] = eff_target

    from bench import run_live_benchmark
    from sleek import cuda

    t0 = time.perf_counter()
    props = cuda.get_device_properties()
    drv = cuda.driver_version()
    flush_mb = 64 if local_mode else 128

    presets = ("tiny", "smollm") if local_mode else ("tiny", "smollm", "llama1b")
    bench_results: dict[str, Any] = {}
    digests: dict[str, str] = {}
    for pname in presets:
        res = run_live_benchmark(
            pname,
            seq_pos=31,
            warmup=6,
            reps=30,
            flush_l2_mb=flush_mb,
            target=eff_target,
            verify_oracle=(pname in ("tiny", "smollm")),
        )
        bench_results[pname] = res
        digests[pname] = res["verification"]["megakernel_sha256"]

    digests["combined_sha256"] = hashlib.sha256(
        json.dumps(digests, sort_keys=True).encode("utf-8")
    ).hexdigest()

    return {
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "device_sms": int(props.multi_processor_count),
        "vram_gib": round(props.total_memory / (1 << 30), 2),
        "driver": f"{drv[0]}.{drv[1]}",
        "target": eff_target,
        "offline_cache_only": True,
        "torch_imported": "torch" in sys.modules,
        "worker_elapsed_s": round(time.perf_counter() - t0, 2),
        "digests": digests,
        "benchmarks": bench_results,
    }


# ---------------------------------------------------------------------------
# Stage 3: Modal Dispatch w/ Hard USD Cap & Cross-Card SHA-256 Verification
# ---------------------------------------------------------------------------


def _ledger_spent_usd(ledger_path: Path) -> float:
    if not ledger_path.is_file():
        return 0.0
    total = 0.0
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            total += float(json.loads(line).get("modal_est_usd", 0.0))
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
    if not str(meta.get("target", "")).startswith(("sm_100", "sm_103")):
        raise ValueError(f"Refusing to dispatch non-datacenter bundle target={meta.get('target')!r} to Modal")
    pkg_stage_dir = Path(meta["pkg_stage_dir"])
    if not (pkg_stage_dir / "sleek").is_dir():
        raise FileNotFoundError(f"Staged sleek package dir not found: {pkg_stage_dir}")

    img = (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.14")
        .pip_install("numpy>=2.0,<3")
        .add_local_dir(str(pkg_stage_dir), "/opt/sleek_pkg", copy=True)
        .add_local_dir(str(bundle_dir), "/opt/mk_bundle", copy=True, ignore=["pkg", "pkg/**"])
        .add_local_file(str(HERE / "task_graph.py"), "/opt/mk_exp/task_graph.py", copy=True)
        .add_local_file(str(HERE / "ptx_megakernel.py"), "/opt/mk_exp/ptx_megakernel.py", copy=True)
        .add_local_file(str(HERE / "oracle.py"), "/opt/mk_exp/oracle.py", copy=True)
        .add_local_file(str(HERE / "bench.py"), "/opt/mk_exp/bench.py", copy=True)
        .add_local_file(str(Path(__file__).resolve()), "/opt/mk_exp/run_modal.py", copy=True)
        .env(
            {
                "PYTHONPATH": "/opt/sleek_pkg:/opt/mk_exp",
                "SLEEK_DSL_BLOCK": "torch",
                "SLEEK_PTX_OFFLINE": "1",
                "SLEEK_TARGET": str(meta["target"]),
            }
        )
    )

    run_spent = 0.0
    results_by_gpu: dict[str, dict[str, Any]] = {}
    for gpu in gpus:
        rate = PRICES_USD_PER_S[gpu]
        remaining_usd = max_usd - run_spent
        eff_timeout = min(120, int(remaining_usd / rate))
        if eff_timeout < 30:
            raise RuntimeError(
                f"Budget guard tripped before {gpu}: spent=${run_spent:.4f}, remaining=${remaining_usd:.4f}, "
                f"max=${max_usd:.2f}"
            )

        app = modal.App(f"sleek-megakernel-blackwell-{gpu.lower()}")

        @app.function(gpu=gpu, image=img, timeout=eff_timeout, scaledown_window=2, max_containers=1, serialized=True)
        def _remote_run() -> dict[str, Any]:
            import sys as _sys
            from pathlib import Path as _P

            _sys.path.insert(0, "/opt/mk_exp")
            import run_modal as _drv

            return _drv.run_worker(_P("/opt/mk_bundle"), local_mode=False)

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
                f"[MODAL {gpu}] modal_wall_s={wall_s:.2f}s worker_s={worker_s:.2f}s "
                f"est_usd=${cost:.4f} (run=${run_spent:.4f}/${max_usd:.2f}, ledger=${cum:.4f})"
            )

        if res is not None:
            res["modal_wall_s"] = round(wall_s, 2)
            res["usd_per_s"] = rate
            res["modal_est_usd"] = cost
            results_by_gpu[gpu] = res
            out_path = HERE / f"results_modal_{gpu.lower()}.json"
            out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    if "B200" in results_by_gpu and "B300" in results_by_gpu:
        d_b200 = results_by_gpu["B200"]["digests"]
        d_b300 = results_by_gpu["B300"]["digests"]
        assert d_b200 == d_b300, f"B200 vs B300 digest mismatch:\n  B200={d_b200}\n  B300={d_b300}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build & dispatch portable sm_100f Blackwell Decode Megakernel to Modal B200/B300"
    )
    ap.add_argument("--build-only", action="store_true", help="Precompile portable sm_100f bundle on CPU ($0.00)")
    ap.add_argument("--dry-run", action="store_true", help="Preview Modal plan & budget cap without running ($0.00)")
    ap.add_argument("--local-dry-run", action="store_true", help="Build sm_120a bundle & run offline locally ($0.00)")
    ap.add_argument("--run", action="store_true", help="Execute paid Modal dispatch for --gpus")
    ap.add_argument("--gpus", nargs="+", choices=["B200", "B300"], default=["B200", "B300"])
    ap.add_argument("--max-usd", type=float, default=0.35, help="Hard USD cap for Modal dispatch")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Local bundle directory")
    args = ap.parse_args()

    if args.dry_run:
        est_per_gpu = {g: round(PRICES_USD_PER_S[g] * 35.0, 4) for g in args.gpus}
        plan = {
            "dry_run": True,
            "base_image": BASE_IMAGE,
            "target": "sm_100f",
            "gpus": args.gpus,
            "max_usd_cap": args.max_usd,
            "estimated_35s_usd_per_gpu": est_per_gpu,
            "estimated_total_usd": round(sum(est_per_gpu.values()), 4),
            "bundle_exists": (args.bundle / "bundle_meta.json").is_file(),
            "zero_pytorch": True,
            "offline_ptx_on_modal": True,
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.build_only:
        meta = build_bundle(args.bundle, target="sm_100f")
        print(json.dumps(meta, indent=2))
        return 0

    if args.local_dry_run:
        local_b = args.bundle.parent / ".modal_bundle_sm120a_dryrun"
        build_bundle(local_b, target="sm_120a")
        # Execute worker in a fresh subprocess to guarantee empty in-memory cubin cache under SLEEK_PTX_OFFLINE=1
        env = dict(os.environ)
        env["SLEEK_DSL_BLOCK"] = "torch"
        env["SLEEK_PTX_OFFLINE"] = "1"
        env["SLEEK_PTX_CUBIN_CACHE"] = str(local_b / "cubins")
        code = (
            "import json, pathlib, run_modal; "
            f"res = run_modal.run_worker(pathlib.Path({str(local_b)!r}), local_mode=True); "
            "print(json.dumps(res, indent=2))"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(HERE), env=env, check=False)
        return int(proc.returncode)

    if args.run:
        dispatch_modal(args.gpus, args.bundle, max_usd=float(args.max_usd))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
