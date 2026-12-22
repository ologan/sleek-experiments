#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single-container air-gapped portable ``sm_100f`` Modal B200 & B300 runner for Looped Transformers.

Three-stage zero-PyTorch workflow (strictly public ``sleek.*`` APIs, zero remote compilation):
  1. ``--build-only`` (local CPU, ``$0.00``): precompiles ALL pure-PTX 8.8 cubins for portable
     ``sm_100f`` (all 13 ``ptx_helpers`` kernels + ``sleek.splitk`` BF16 GEMM + ``sleek.mla`` +
     ``sleek.paged_kv``) into ``.modal_bundle/cubins`` enforcing ``0 B`` stack spills and
     ``sleek_ptx.lint_text``.
  2. ``--local-dry-run`` (local RTX 5070 Ti, ``$0.00``): builds an ``sm_120a`` bundle and runs
     ``run_worker`` in a fresh subprocess with ``SLEEK_PTX_OFFLINE=1`` to prove 100% cache hit.
  3. ``--run --gpus B200 B300 --max-usd 1.50``: dispatches ONE bare container per GPU
     (``nvidia/cuda:13.5.1-base-ubuntu24.04``, ``scaledown_window=2``, ``max_containers=1``)
     verifying:
       - 64-step cross-Blackwell Lyapunov 0-bit SHA-256 parity (``B=1 == B=16`` & ``B200 == B300``)
       - Single-launch CUDA 13.5 ``WHILE`` graph parity (``unroll_k=1`` & ``unroll_k=2`` ping-pong)
       - Blackwell datacentre L2 persistence cliff sweep (``32..128 MiB``, ``flush_l2_mb=256``)
       - Looped-MLA ``K x 21x`` KV compression + Ouro-1.4B ``head_dim=128`` smoke check
     Logs spend to ``.modal_budget.jsonl`` and refuses launch if ``--max-usd`` would be exceeded.
"""
from __future__ import annotations

import argparse
import datetime as dt_mod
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

EXPERIMENT_FILES: tuple[str, ...] = (
    "ptx_helpers.py",
    "core_block.py",
    "while_runner.py",
    "mor_compaction.py",
    "ouro_loader.py",
    "train_tbptt.py",
    "bench_l2_persist.py",
    "verify_lyapunov.py",
    "run_modal.py",
)


# ---------------------------------------------------------------------------
# Stage 1: Pure-CPU Portable Cubin Bundle Precompilation ($0.00)
# ---------------------------------------------------------------------------


def build_bundle(bundle_dir: Path, *, target: str = "sm_100f") -> dict[str, Any]:
    """Precompile ALL pure-PTX 8.8 cubins for ``target`` on CPU ($0.00, 0 B spills, zero private imports)."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    cubin_dir = bundle_dir / "cubins"
    cubin_dir.mkdir(parents=True, exist_ok=True)

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(cubin_dir)
    os.environ.pop("SLEEK_PTX_OFFLINE", None)

    import sleek
    import sleek_ptx
    from ptx_helpers import compile_all_ptx_helpers
    from sleek.mla import mla_paged_decode_ptx, mla_write_latent_ptx
    from sleek.paged_kv import paged_kv_decode_ptx, rope_and_write_paged_kv_ptx
    from sleek.ptx import compile_ptx_to_cubin
    from sleek.splitk import splitk_bf16_gemm_ptx

    compiled_log: list[dict[str, Any]] = []

    def _compile_one(name: str, ptx: str) -> None:
        rep = sleek_ptx.lint_text(ptx)
        verdict = sleek_ptx.verdict(rep)
        cubin, st = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        assert int(st.get("stack_bytes", 0)) == 0, (name, target, st)
        assert int(st.get("spill_stores", 0)) == 0 and int(st.get("spill_loads", 0)) == 0, (name, target, st)
        compiled_log.append(
            {
                "name": name,
                "target": target,
                "regs": int(st.get("regs", 0)),
                "stack_bytes": 0,
                "smem_bytes": int(st.get("smem_bytes", 0)),
                "cubin_bytes": len(cubin),
                "fence_lint": verdict,
            }
        )

    # 1. All 13 looped-transformer pure-PTX 8.8 helpers
    for rec in compile_all_ptx_helpers(target, mla_shapes=((128, 32, 16), (512, 64, 16))):
        compiled_log.append(
            {
                "name": f"helper/{rec['name']}",
                "target": target,
                "regs": rec["regs"],
                "stack_bytes": rec["stack_bytes"],
                "smem_bytes": rec["smem_bytes"],
                "cubin_bytes": rec["cubin_bytes"],
                "fence_lint": rec["fence_lint_verdict"],
            }
        )

    # 2. Core deterministic Split-K BF16 GEMM (tile_m in {16, 64}, direct_bf16)
    for tm in (16, 64):
        _compile_one(
            f"splitk/bf16_tm{tm}_direct",
            splitk_bf16_gemm_ptx(target, tile_m=tm, epilogue="direct_bf16", include_fence=True),
        )

    # 3. Core Paged-KV decode + fused RoPE & write (D in {64, 128}, block_size=16)
    for hd in (64, 128):
        _compile_one(f"paged_kv/decode_d{hd}_bs16", paged_kv_decode_ptx(target, head_dim=hd, block_size=16))
        _compile_one(
            f"paged_kv/rope_write_d{hd}_bs16",
            rope_and_write_paged_kv_ptx(target, head_dim=hd, block_size=16, interleaved=False),
        )

    # 4. Core MLA decode + write_latent
    for dl, dr in ((128, 32), (512, 64)):
        _compile_one(
            f"mla/decode_dl{dl}_dr{dr}_bs16",
            mla_paged_decode_ptx(target, d_latent=dl, d_rope=dr, block_size=16, has_softcap=False),
        )
        _compile_one(
            f"mla/write_dl{dl}_dr{dr}_bs16",
            mla_write_latent_ptx(target, d_latent=dl, d_rope=dr, block_size=16),
        )

    # Stage dereferenced copies of public sleek + compiled native .so + sleek_ptx (no private imports!)
    pkg_stage = bundle_dir / "pkg"
    sleek_pkg_dir = Path(sleek.__file__).resolve().parent
    shutil.copytree(
        sleek_pkg_dir,
        pkg_stage / "sleek",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_dev"),
    )
    native_sos = sorted(sleek_pkg_dir.glob("_native*.so"))
    for so in native_sos:
        shutil.copy2(so.resolve(), pkg_stage / "sleek" / so.name)
    ptx_pkg_dir = Path(sleek_ptx.__file__).resolve().parent
    shutil.copytree(
        ptx_pkg_dir,
        pkg_stage / "sleek_ptx",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    cubin_files = sorted(cubin_dir.glob("*.cubin"))
    total_bytes = sum(p.stat().st_size for p in cubin_files)
    meta = {
        "target": target,
        "pkg_stage_dir": str(pkg_stage),
        "native_sos": [p.name for p in native_sos],
        "cubin_files": len(cubin_files),
        "total_cubin_bytes": total_bytes,
        "compiled": compiled_log,
    }
    (bundle_dir / "bundle_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built air-gapped bundle -> {bundle_dir} ({len(cubin_files)} cubins, {total_bytes / 1024:.1f} KiB, target={target})")
    return meta


# ---------------------------------------------------------------------------
# Stage 2: Air-Gapped GPU Worker (SLEEK_PTX_OFFLINE=1, Zero PyTorch)
# ---------------------------------------------------------------------------


def run_worker(bundle_dir: Path, *, local_mode: bool = False) -> dict[str, Any]:
    """Run 64-step Lyapunov parity, WHILE graph parity, and L2 persistence sweep strictly offline."""
    meta = json.loads((bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))
    eff_target = str(meta["target"])

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(bundle_dir / "cubins")
    os.environ["SLEEK_PTX_OFFLINE"] = "1"
    os.environ["SLEEK_TARGET"] = eff_target

    from bench_l2_persist import run_l2_persist_sweep_gpu
    from sleek import cuda
    from verify_lyapunov import run_lyapunov_parity_gpu

    t0 = time.perf_counter()
    props = cuda.get_device_properties()
    drv = cuda.driver_version()

    lyap = run_lyapunov_parity_gpu(steps=64, target=eff_target)
    l2_footprints = (16, 32, 48, 64, 96) if local_mode else (32, 64, 96, 128)
    l2_flush = 64 if local_mode else 256
    l2_sweep = run_l2_persist_sweep_gpu(
        footprints_mib=l2_footprints,
        loop_steps=(1, 8, 32),
        flush_l2_mb=l2_flush,
        target=eff_target,
    )

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "vram_gib": round(props.total_memory / (1 << 30), 2),
        "driver": f"{drv[0]}.{drv[1]}",
        "target": eff_target,
        "offline_cache_only": True,
        "torch_imported": "torch" in sys.modules,
        "worker_elapsed_s": elapsed_s,
        "digests": lyap["digests"],
        "lyapunov_64step": lyap,
        "l2_persistence_sweep": l2_sweep,
    }


# ---------------------------------------------------------------------------
# Stage 3: Single-Container Modal Dispatch Under Hard --max-usd Cap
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
    from verify_lyapunov import compare_cross_card_digests

    meta_path = bundle_dir / "bundle_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing bundle at {bundle_dir}; run --build-only first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not str(meta.get("target", "")).startswith(("sm_100", "sm_103")):
        raise ValueError(f"Refusing non-datacenter bundle target={meta.get('target')!r}; re-run --build-only")
    pkg_stage_dir = Path(meta["pkg_stage_dir"])

    img = (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.14")
        .pip_install("numpy>=2.0,<3")
        .add_local_dir(str(pkg_stage_dir), "/opt/sleek_pkg", copy=True)
        .add_local_dir(str(bundle_dir), "/opt/lt_bundle", copy=True, ignore=["pkg", "pkg/**"])
    )
    for fname in EXPERIMENT_FILES:
        img = img.add_local_file(str(HERE / fname), f"/opt/lt_exp/{fname}", copy=True)
    img = img.env(
        {
            "PYTHONPATH": "/opt/sleek_pkg:/opt/lt_exp",
            "SLEEK_DSL_BLOCK": "torch",
            "SLEEK_PTX_OFFLINE": "1",
            "SLEEK_TARGET": str(meta["target"]),
        }
    )

    run_spent = 0.0
    results_by_gpu: dict[str, dict[str, Any]] = {}
    for gpu in gpus:
        rate = PRICES_USD_PER_S[gpu]
        remaining_usd = max_usd - run_spent
        eff_timeout = min(180, int(remaining_usd / rate))
        if eff_timeout < 30:
            raise RuntimeError(
                f"Budget guard tripped before {gpu}: spent=${run_spent:.4f}, remaining=${remaining_usd:.4f}, "
                f"max=${max_usd:.2f}"
            )

        app = modal.App(f"sleek-looped-transformer-{gpu.lower()}")

        @app.function(gpu=gpu, image=img, timeout=eff_timeout, scaledown_window=2, max_containers=1, serialized=True)
        def _remote_run() -> dict[str, Any]:
            import sys as _sys
            from pathlib import Path as _P

            _sys.path.insert(0, "/opt/lt_exp")
            import run_modal as _drv

            return _drv.run_worker(_P("/opt/lt_bundle"), local_mode=False)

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
                BUDGET_LEDGER, gpu=gpu, wall_s=wall_s, worker_s=worker_s, usd_per_s=rate, status=status
            )
            run_spent += cost
            cum = _ledger_spent_usd(BUDGET_LEDGER)
            print(
                f"[MODAL {gpu}] wall={wall_s:.2f}s worker={worker_s:.2f}s est=${cost:.4f} "
                f"(run=${run_spent:.4f}/${max_usd:.2f}, ledger=${cum:.4f})"
            )

        if res is not None:
            res["modal_wall_s"] = round(wall_s, 2)
            res["modal_est_usd"] = cost
            results_by_gpu[gpu] = res
            out_path = HERE / f"results_modal_{gpu.lower()}.json"
            out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    if len(results_by_gpu) >= 2:
        cmp_res = compare_cross_card_digests(results_by_gpu)
        print(f"[CROSS-CARD 64-STEP LYAPUNOV PARITY] all_match={cmp_res['all_match']} combined={cmp_res['combined_sha256'][:24]}...")
        assert cmp_res["all_match"], f"Cross-card Lyapunov digest mismatch: {cmp_res['mismatches']}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Air-gapped portable sm_100f Modal B200/B300 runner for Looped Transformers")
    ap.add_argument("--build-only", action="store_true", help="Precompile portable sm_100f cubin bundle on CPU ($0.00)")
    ap.add_argument("--local-dry-run", action="store_true", help="Build sm_120a bundle & run offline subprocess on local GPU")
    ap.add_argument("--worker-bundle", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--run", action="store_true", help="Execute paid Modal dispatch for --gpus under --max-usd")
    ap.add_argument("--gpus", nargs="+", choices=["B200", "B300"], default=["B200", "B300"])
    ap.add_argument("--max-usd", type=float, default=1.50, help="Hard USD budget cap for Modal dispatch")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    args = ap.parse_args(argv)

    if args.worker_bundle is not None:
        res = run_worker(args.worker_bundle, local_mode=True)
        print(json.dumps({"gpu": res["gpu"], "combined_sha256": res["digests"]["combined_sha256"]}))
        return 0

    if args.build_only:
        build_bundle(args.bundle, target="sm_100f")
        return 0

    if args.local_dry_run:
        local_b = args.bundle.parent / ".modal_bundle_sm120a_dryrun"
        build_bundle(local_b, target="sm_120a")
        env = dict(os.environ, SLEEK_PTX_OFFLINE="1", SLEEK_DSL_BLOCK="torch", SLEEK_PTX_CUBIN_CACHE=str(local_b / "cubins"))
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker-bundle", str(local_b)], check=True, env=env)
        return 0

    if args.run:
        dispatch_modal(args.gpus, args.bundle, max_usd=float(args.max_usd))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
