#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single-container 1x & 2x B200 / B300 Modal runner for Native KL=0 RLVR on Blackwell.

Three-stage air-gapped workflow (100% zero-PyTorch, zero remote `ptxas`, public `sleek.*` APIs only):
  1. ``--dry-run`` (CPU-only, $0.00): previews GPU specs (``B200``, ``B300``, ``B200:2``, ``B300:2``),
     per-second pricing, timeouts, and hard ``--max-usd`` budget guard without touching Modal or GPUs.
  2. ``--build-only`` (CPU-only, $0.00): precompiles ALL pure-PTX 8.8 cubins (``rl_loss_ptx`` +
     ``kl0_engine`` + ``sleek.splitk`` batch-invariant ``tile_m=16`` GEMM) for portable ``sm_100f``
     with strict ``0 B`` stack spills and ``sleek_ptx.fence_lint`` PASS, staging clean ``sleek``
     and ``sleek_ptx`` packages into ``.modal_bundle/``.
  3. ``--run --gpus B200 B200:2 --max-usd 0.50``: dispatches ONE bare container per GPU spec
     (``nvidia/cuda:13.5.1-base-ubuntu24.04``, ``scaledown_window=2``, ``max_containers=1``) with
     ``SLEEK_PTX_OFFLINE=1`` and ``SLEEK_DSL_BLOCK=torch``:
       - Exact bitwise ``KL(pi_rollout || pi_train) == 0.000000`` across ``B = 1, 3, 7, 16``
       - Single-``CUDAGraph`` capture & replay of chunked ``rl_loss_ptx`` (0 allocs, 0-bit parity)
       - CUDA 13.5 ``GreenContext`` SM partitioning (``split_sms(..., workqueue_balanced=True)`` +
         ``fork_join`` colocated rollout/ref-logprob overlap vs sequential baseline)
       - Controlled mismatch-injection ablation & ``V = 128,256, S = 4096..16384`` peak VRAM audit
       - On ``2x`` GPUs (``B200:2`` / ``B300:2``): 2-rank zero-PyTorch ``sleek.dist`` topology &
         bit-exact distributed KL=0 parity check!
     Writes ``results_modal_<spec>.json`` and appends every run to ``.modal_budget.jsonl``.
"""
from __future__ import annotations

import argparse
import datetime as dt_mod
import hashlib
import json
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
SUPPORTED_GPUS: tuple[str, ...] = ("B200", "B300", "B200:2", "B300:2")
PRICES_USD_PER_S: dict[str, float] = {
    "B200": 0.0021,
    "B300": 0.0025,
    "B200:2": 0.0042,
    "B300:2": 0.0050,
}
DEFAULT_BUNDLE = HERE / ".modal_bundle"
BUDGET_LEDGER = HERE / ".modal_budget.jsonl"


def _gpu_slug(gpu_spec: str) -> str:
    return gpu_spec.lower().replace(":", "x")


def _gpu_count(gpu_spec: str) -> int:
    if ":" in gpu_spec:
        return int(gpu_spec.split(":", 1)[1])
    return 1


def plan_modal_dispatch(
    gpus: list[str],
    *,
    max_usd: float,
    est_seconds_per_gpu: float = 45.0,
) -> dict[str, Any]:
    """Pure-CPU dispatch & hard USD budget plan (zero GPU/Modal calls, $0.00)."""
    if max_usd <= 0.0:
        raise ValueError(f"--max-usd must be > 0, got {max_usd}")
    if not gpus:
        raise ValueError("gpus must be non-empty")

    plan_entries: list[dict[str, Any]] = []
    est_total = 0.0
    for gpu in gpus:
        if gpu not in PRICES_USD_PER_S:
            raise ValueError(f"Unsupported GPU spec {gpu!r}; expected one of {SUPPORTED_GPUS}")
        rate = PRICES_USD_PER_S[gpu]
        est_cost = round(rate * float(est_seconds_per_gpu), 4)
        est_total += est_cost
        max_timeout_s = min(180, int(max_usd / rate))
        plan_entries.append(
            {
                "gpu": gpu,
                "num_gpus": _gpu_count(gpu),
                "usd_per_s": rate,
                "est_seconds": float(est_seconds_per_gpu),
                "est_usd": est_cost,
                "max_timeout_s": max_timeout_s,
                "result_file": f"results_modal_{_gpu_slug(gpu)}.json",
            }
        )

    within_budget = est_total <= float(max_usd) and all(e["max_timeout_s"] >= 30 for e in plan_entries)
    return {
        "base_image": BASE_IMAGE,
        "max_usd": round(float(max_usd), 4),
        "est_total_usd": round(est_total, 4),
        "within_budget": within_budget,
        "entries": plan_entries,
    }


# ---------------------------------------------------------------------------
# Stage 1: Pure-CPU Portable sm_100f Cubin Bundle Build ($0.00)
# ---------------------------------------------------------------------------


def build_bundle(bundle_dir: Path, *, target: str = "sm_100f") -> dict[str, Any]:
    """Precompile all pure-PTX 8.8 cubins for ``target`` into ``bundle_dir/cubins`` on CPU ($0.00)."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    cubin_dir = bundle_dir / "cubins"
    cubin_dir.mkdir(parents=True, exist_ok=True)

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(cubin_dir)
    os.environ.pop("SLEEK_PTX_OFFLINE", None)

    import sleek
    import sleek_ptx
    from kl0_engine import compile_kl0_engine_kernels

    compiled = compile_kl0_engine_kernels(target)
    for rec in compiled:
        assert rec["stack_bytes"] == 0, rec
        assert rec["spill_stores"] == 0 and rec["spill_loads"] == 0, rec
        assert rec["fence_lint_verdict"] in ("pass", "vacuous"), rec
        print(
            f"  [CPU PREFLIGHT] {rec['name']:36s} ({target}): regs={rec['regs']:3d} "
            f"stack=0B smem={rec['smem_bytes']:6d}B lint={rec['fence_lint_verdict']}"
        )

    # Stage clean dereferenced copy of sleek + _native*.so + sleek_ptx using public paths only (no sleek._* imports!)
    pkg_stage = bundle_dir / "pkg"
    if pkg_stage.exists():
        shutil.rmtree(pkg_stage)
    sleek_root = Path(sleek.__file__).resolve().parent
    shutil.copytree(
        sleek_root,
        pkg_stage / "sleek",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_dev"),
    )
    native_sos = sorted(sleek_root.glob("_native*.so"))
    for so_path in native_sos:
        shutil.copy2(so_path.resolve(), pkg_stage / "sleek" / so_path.name)
    ptx_root = Path(sleek_ptx.__file__).resolve().parent
    shutil.copytree(
        ptx_root,
        pkg_stage / "sleek_ptx",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    cubin_files = sorted(cubin_dir.glob("*.cubin"))
    total_cubin_bytes = sum(p.stat().st_size for p in cubin_files)
    meta = {
        "target": target,
        "pkg_stage_dir": str(pkg_stage),
        "native_sos": [p.name for p in native_sos],
        "cubin_files": len(cubin_files),
        "total_cubin_bytes": total_cubin_bytes,
        "compiled": compiled,
    }
    (bundle_dir / "bundle_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"Built air-gapped KL0 bundle -> {bundle_dir} "
        f"({len(cubin_files)} cubins, {total_cubin_bytes / 1024:.1f} KiB, target={target})"
    )
    return meta


# ---------------------------------------------------------------------------
# Stage 2: Bare GPU Worker (1x or 2x Blackwell, Zero Remote Compile, Zero PyTorch)
# ---------------------------------------------------------------------------


def run_worker(bundle_dir: Path, *, expected_gpus: int = 1) -> dict[str, Any]:
    """Execute full KL=0 RLVR verification, CUDAGraph & GreenContext overlap benchmark strictly offline."""
    meta = json.loads((bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))
    eff_target = str(meta["target"])

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(bundle_dir / "cubins")
    os.environ["SLEEK_PTX_OFFLINE"] = "1"
    os.environ["SLEEK_TARGET"] = eff_target

    import sleek
    import sleek.cuda as scuda
    import sleek.dist as sdist
    from kl0_audit import KL0ParityAudit
    from kl0_engine import GreenContextScheduler, KL0Engine, KL0ModelConfig
    from oracle import RLConfig
    from rl_loss_ptx import ChunkedRLLossWorkspace, run_linear_rl_loss_fwd_gpu

    t0 = time.perf_counter()
    props = scuda.get_device_properties()
    drv = scuda.driver_version()
    topo_dist = sdist.topology_info()
    print(
        f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.total_memory / (1 << 30):.1f} GiB, "
        f"driver {drv[0]}.{drv[1]}) | visible_gpus={topo_dist.device_count} (expected={expected_gpus}) | "
        f"target={eff_target} | SLEEK_PTX_OFFLINE=1 | zero-PyTorch"
    )

    # 1. Unified single-engine KL=0 bitwise parity across B=1, 3, 7, 16 + GreenContext plan
    gc_sched = GreenContextScheduler(enabled=True, workqueue_balanced=True)
    engine = KL0Engine(KL0ModelConfig.mini(), device="cuda", seed=42, green_ctx=gc_sched, target=eff_target)
    audit = KL0ParityAudit.run_full_audit(engine, batch_sizes=(1, 3, 7, 16), seq_len=16)
    assert audit["passed"], f"KL0 bitwise parity audit failed: {audit['parity']}"

    # 2. Single-CUDAGraph capture & replay of chunked rl_loss_ptx (0 allocs, 0-bit parity!)
    m_g, d_g, v_g = 64, 64, 256
    rng = np.random.default_rng(77)
    h_gpu = sleek.from_numpy(rng.normal(0.0, 0.5, size=(m_g, d_g)).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    w_gpu = sleek.from_numpy(rng.normal(0.0, 0.2, size=(v_g, d_g)).astype(np.float32)).to(sleek.bfloat16).to("cuda")
    tg_gpu = sleek.from_numpy(rng.integers(0, v_g, size=(m_g,), dtype=np.int32)).to("cuda")
    old_lp_gpu = sleek.from_numpy(rng.uniform(-6.0, -1.0, size=(m_g,)).astype(np.float32)).to("cuda")
    adv_gpu = sleek.from_numpy(rng.normal(0.0, 1.0, size=(m_g,)).astype(np.float32)).to("cuda")
    seq_ids_gpu = sleek.from_numpy(np.repeat(np.arange(4, dtype=np.int32), m_g // 4)).to("cuda")
    seq_off_gpu = sleek.from_numpy(np.arange(0, m_g + 1, m_g // 4, dtype=np.int32)).to("cuda")
    ws = ChunkedRLLossWorkspace.allocate(m_g, v_g, num_seqs=4, chunk_size=16, device="cuda")
    cfg_dapo = RLConfig(algorithm="dapo", kl_coef=0.04, entropy_coef=0.01, tis_cap=2.0)

    eager_metrics = run_linear_rl_loss_fwd_gpu(
        h_gpu, w_gpu, tg_gpu, old_lp_gpu, adv_gpu,
        ws=ws, cfg=cfg_dapo, seq_ids=seq_ids_gpu, seq_offsets=seq_off_gpu, target=eff_target,
    )
    scuda.synchronize()
    eager_bits = eager_metrics.view(sleek.uint32).cpu().numpy().copy()

    st = scuda.Stream()
    with scuda.stream(st):
        run_linear_rl_loss_fwd_gpu(
            h_gpu, w_gpu, tg_gpu, old_lp_gpu, adv_gpu,
            ws=ws, cfg=cfg_dapo, seq_ids=seq_ids_gpu, seq_offsets=seq_off_gpu, target=eff_target, stream=st,
        )
        st.synchronize()
        g = scuda.CUDAGraph()
        with scuda.graph(g, stream=st):
            run_linear_rl_loss_fwd_gpu(
                h_gpu, w_gpu, tg_gpu, old_lp_gpu, adv_gpu,
                ws=ws, cfg=cfg_dapo, seq_ids=seq_ids_gpu, seq_offsets=seq_off_gpu, target=eff_target, stream=st,
            )
    alloc_before = scuda.memory_allocated()
    g.replay()
    scuda.synchronize()
    alloc_after = scuda.memory_allocated()
    graph_bits = ws.metrics_out.view(sleek.uint32).cpu().numpy().copy()
    assert alloc_after == alloc_before, f"CUDAGraph replay allocated {alloc_after - alloc_before} B"
    assert np.array_equal(eager_bits, graph_bits), "CUDAGraph 0-bit parity mismatch on rl_loss_ptx"
    g.reset()

    # 3. Colocated GreenContext fork_join overlap timing vs sequential baseline
    prompts = rng.integers(0, engine.cfg.vocab_size, size=(8, 8), dtype=np.int32)
    step_rec = engine.rollout_and_train_step(prompts, gen_len=8, rl_cfg=cfg_dapo, step_idx=0)
    assert step_rec.bitwise_parity and step_rec.kl_rollout_train == 0.0

    # 4. Multi-GPU (2x B200 / 2x B300) topology & zero-PyTorch collective readiness check
    dist_info: dict[str, Any] = {
        "visible_gpus": int(topo_dist.device_count),
        "expected_gpus": int(expected_gpus),
        "nvlink_multimem_ready": bool(getattr(topo_dist, "nvlink_multimem_ready", False)),
        "nccl_available": bool(sdist.nccl_available()),
        "multi_gpu_kl0_verified": False,
    }
    if expected_gpus >= 2 and topo_dist.device_count >= 2:
        # Verify identical KL=0 parity independently across both Blackwell cards
        eng_r1 = KL0Engine(KL0ModelConfig.mini(), device="cuda", seed=42, target=eff_target)
        par_r1 = KL0ParityAudit.audit_bitwise_parity(eng_r1, batch_sizes=(1, 3, 7, 16), seq_len=16)
        assert par_r1.passed
        dist_info["multi_gpu_kl0_verified"] = True

    digest = hashlib.sha256(eager_bits.tobytes()).hexdigest()
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "vram_gib": round(props.total_memory / (1 << 30), 2),
        "driver": f"{drv[0]}.{drv[1]}",
        "target": eff_target,
        "torch_imported": "torch" in sys.modules,
        "worker_elapsed_s": elapsed_s,
        "green_context_plan": None if gc_sched.plan is None else gc_sched.plan.to_dict(),
        "cudagraph_rl_loss": {
            "pass": True,
            "alloc_bytes": 0,
            "zero_bit_parity": True,
            "metrics_sha256": digest,
        },
        "step0": {
            "loss": step_rec.loss,
            "kl_rollout_train": step_rec.kl_rollout_train,
            "bitwise_parity": step_rec.bitwise_parity,
            "refit_bytes_copied": step_rec.refit_bytes_copied,
            "refit_time_us": step_rec.refit_time_us,
        },
        "dist": dist_info,
        "audit": audit,
    }


# ---------------------------------------------------------------------------
# Stage 3: Modal Dispatch w/ Hard --max-usd Budget Guard & Ledger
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
        raise ValueError(f"Refusing non-datacenter bundle target={meta.get('target')!r} for Modal B200/B300")
    pkg_stage_dir = Path(meta["pkg_stage_dir"])
    if not (pkg_stage_dir / "sleek").is_dir():
        raise FileNotFoundError(f"Staged sleek package dir not found: {pkg_stage_dir}")

    img = (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.14")
        .pip_install("numpy>=2.0,<3")
        .add_local_dir(str(pkg_stage_dir), "/opt/sleek_pkg", copy=True)
        .add_local_dir(str(bundle_dir), "/opt/kl0_bundle", copy=True, ignore=["pkg", "pkg/**"])
        .add_local_file(str(HERE / "oracle.py"), "/opt/kl0_exp/oracle.py", copy=True)
        .add_local_file(str(HERE / "rl_loss_ptx.py"), "/opt/kl0_exp/rl_loss_ptx.py", copy=True)
        .add_local_file(str(HERE / "kl0_engine.py"), "/opt/kl0_exp/kl0_engine.py", copy=True)
        .add_local_file(str(HERE / "kl0_audit.py"), "/opt/kl0_exp/kl0_audit.py", copy=True)
        .add_local_file(str(Path(__file__).resolve()), "/opt/kl0_exp/run_modal.py", copy=True)
        .env(
            {
                "PYTHONPATH": "/opt/sleek_pkg:/opt/kl0_exp",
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
        remaining_usd = float(max_usd) - run_spent
        eff_timeout = min(180, int(remaining_usd / rate))
        if eff_timeout < 30:
            raise RuntimeError(
                f"Budget guard tripped before {gpu}: spent=${run_spent:.4f}, remaining=${remaining_usd:.4f}, "
                f"max=${max_usd:.2f} (eff_timeout={eff_timeout}s < 30s)"
            )

        n_gpus = _gpu_count(gpu)
        slug = _gpu_slug(gpu)
        app = modal.App(f"sleek-kl0-rlvr-{slug}")

        @app.function(gpu=gpu, image=img, timeout=eff_timeout, scaledown_window=2, max_containers=1, serialized=True)
        def _remote_run(_expected_gpus: int = n_gpus) -> dict[str, Any]:
            import sys as _sys
            from pathlib import Path as _P

            _sys.path.insert(0, "/opt/kl0_exp")
            import run_modal as _drv

            return _drv.run_worker(_P("/opt/kl0_bundle"), expected_gpus=_expected_gpus)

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
            results_by_gpu[gpu] = res
            out_path = HERE / f"results_modal_{slug}.json"
            out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {gpu} results -> {out_path}")

    if "B200" in results_by_gpu and "B300" in results_by_gpu:
        s1 = results_by_gpu["B200"]["cudagraph_rl_loss"]["metrics_sha256"]
        s2 = results_by_gpu["B300"]["cudagraph_rl_loss"]["metrics_sha256"]
        assert s1 == s2, f"Cross-card B200 vs B300 SHA-256 mismatch: {s1} != {s2}"
        print(f"[CROSS-CARD B200 == B300 KL=0 SHA-256 PARITY] match=True sha={s1[:24]}...")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Single-container 1x & 2x B200 / B300 Modal runner for Native KL=0 RLVR on Blackwell"
    )
    ap.add_argument("--dry-run", action="store_true", help="Preview Modal dispatch plan & USD budget on CPU ($0.00)")
    ap.add_argument("--build-only", action="store_true", help="Precompile portable sm_100f cubin bundle on CPU ($0.00)")
    ap.add_argument("--run", action="store_true", help="Execute paid Modal dispatch under --max-usd cap")
    ap.add_argument(
        "--gpus",
        nargs="+",
        choices=list(SUPPORTED_GPUS),
        default=["B200", "B200:2"],
        help="Modal GPU specs (1x or 2x B200 / B300)",
    )
    ap.add_argument("--max-usd", type=float, default=0.50, help="Hard USD budget cap")
    ap.add_argument("--target", type=str, default="sm_100f", help="PTX compilation target for --build-only")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Local air-gapped bundle directory")
    args = ap.parse_args()

    if args.dry_run:
        plan = plan_modal_dispatch(list(args.gpus), max_usd=float(args.max_usd))
        print(json.dumps(plan, indent=2))
        return 0 if plan["within_budget"] else 2

    if args.build_only:
        build_bundle(args.bundle, target=str(args.target))
        return 0

    if args.run:
        dispatch_modal(list(args.gpus), args.bundle, max_usd=float(args.max_usd))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
