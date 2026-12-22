#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single-container Modal B200 / B300 Ablation & MFU Benchmark Runner (Zero PyTorch).

Strict budget-disciplined Blackwell workflow:
  1. ``--build-only`` (local CPU, ``$0.00``):
     Compiles ALL pure-PTX 8.8 helper kernels in ``ptx_helpers.py`` across ``sm_100f`` &
     ``sm_103f`` enforcing ``0 B`` local-memory spills and clean ``sleek_ptx.lint_text``, and
     computes ``$0.00`` CPU static-slab VRAM plans on B200/B300 for ``smollm3_3b`` (``adamw``
     vs ``adamw_sr`` masterless BF16-SR), ``smol_proxy_360m``, ``smol_proxy_135m``, and
     ``smol_gpu_smoke``.
  2. ``--dry-run`` (local CPU, ``$0.00``):
     Prints the exact single-container Modal execution plan, estimated wall-clock duration, and
     USD cost estimate checked against ``--max-usd`` without launching any cloud container.
  3. ``--run --gpus B200 --max-usd 0.50`` (paid, user-authorized budget only):
     Dispatches **ONE** Modal container per GPU (``nvidia/cuda:13.5.1-base-ubuntu24.04``,
     ``scaledown_window=2``, ``max_containers=1``, ``SLEEK_DSL_BLOCK=torch``) running the entire
     batched Smol Playbook ablation & MFU benchmark matrix in a single session, recording actual
     cost in ``.modal_budget.jsonl`` and results in ``results_modal_<gpu>.json``.

Usage:
  SLEEK_DSL_BLOCK=torch python run_modal.py --build-only
  SLEEK_DSL_BLOCK=torch python run_modal.py --dry-run --gpus B200 B300 --max-usd 0.50
  python run_modal.py --run --gpus B200 --max-usd 0.50
"""
from __future__ import annotations

import argparse
import datetime as dt_mod
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

BASE_IMAGE = "nvidia/cuda:13.5.1-base-ubuntu24.04"
PRICES_USD_PER_S: dict[str, float] = {"B200": 0.0021, "B300": 0.0025}
GPU_TO_TARGET: dict[str, str] = {"B200": "sm_100f", "B300": "sm_103f"}
ESTIMATED_RUN_SECONDS: dict[str, float] = {"B200": 75.0, "B300": 65.0}
BUDGET_LEDGER = HERE / ".modal_budget.jsonl"

MODAL_ABLATION_VARIANTS: tuple[str, ...] = (
    "baseline_smollm3",
    "full_rope",
    "naive_pack",
    "cosine_lr",
    "untied_embeddings",
    "z_loss_1e4",
    "adamw_sr_masterless",
    "looped_depth2",
)


def estimate_cost_usd(gpus: Sequence[str], *, steps: int) -> dict[str, Any]:
    """Conservative USD cost estimate for single-container batched runs."""
    scale = max(1.0, float(steps) / 30.0)
    per_gpu: dict[str, dict[str, float]] = {}
    total_usd = 0.0
    for gpu in gpus:
        g = gpu.upper()
        if g not in PRICES_USD_PER_S:
            raise ValueError(f"unsupported Modal GPU {gpu!r}; expected one of {sorted(PRICES_USD_PER_S)}")
        est_s = ESTIMATED_RUN_SECONDS[g] * scale
        est_usd = est_s * PRICES_USD_PER_S[g]
        per_gpu[g] = {"est_seconds": round(est_s, 1), "usd_per_sec": PRICES_USD_PER_S[g], "est_usd": round(est_usd, 4)}
        total_usd += est_usd
    return {"per_gpu": per_gpu, "total_est_usd": round(total_usd, 4)}


def cpu_preflight_build(
    *,
    targets: tuple[str, ...] = ("sm_100f", "sm_103f"),
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Stage 1 ($0.00 CPU): compile all pure-PTX helpers + plan Blackwell VRAM for playbook scales."""
    from config import smol_gpu_smoke, smol_proxy_135m, smol_proxy_360m, smollm3_3b
    from model import plan_smol_vram
    from ptx_helpers import compile_all_ptx_helpers

    ptx_records = compile_all_ptx_helpers(targets=targets)

    vram_plans: dict[str, dict[str, Any]] = {}
    for label, cfg, bs in (
        ("smollm3_3b_bs1_adamw", smollm3_3b(), 1),
        ("smollm3_3b_bs1_adamw_sr", smollm3_3b().with_overrides(optimizer_mode="adamw_sr"), 1),
        ("smol_proxy_360m_bs2_adamw", smol_proxy_360m(), 2),
        ("smol_proxy_135m_bs2_adamw", smol_proxy_135m(), 2),
        ("smol_gpu_smoke_bs4_adamw", smol_gpu_smoke(), 4),
    ):
        plan = plan_smol_vram(cfg, batch_size=bs, device="b200", dtype="bfloat16", optimizer_mode=cfg.optimizer_mode)
        vram_plans[label] = {
            "params": cfg.parameter_count(),
            "effective_depth": cfg.effective_depth,
            "batch_size": bs,
            "seq_len": cfg.seq_len,
            "optimizer_mode": cfg.optimizer_mode,
            "total_gb": round(plan["total_accounted_bytes"] / 1e9, 3),
            "params_gb": round(plan["params_bytes"] / 1e9, 3),
            "optimizer_gb": round(plan["optimizer_state_bytes"] / 1e9, 3),
            "slab_peak_gb": round(plan["slab_peak_bytes"] / 1e9, 3),
            "slab_naive_gb": round(plan["slab_naive_bytes"] / 1e9, 3),
            "slab_savings_pct": float(plan["slab_savings_pct"]),
        }

    report = {
        "stage": "cpu_preflight_build",
        "targets": list(targets),
        "ptx_helpers": ptx_records,
        "b200_vram_plans": vram_plans,
    }
    if out_json is not None:
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_remote_worker(
    *,
    gpu_name: str,
    preset: str = "smol_gpu_smoke",
    variants: Sequence[str] = MODAL_ABLATION_VARIANTS,
    batch_size: int = 4,
    steps: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Executed inside the single Modal B200/B300 container (strictly zero-PyTorch)."""
    os.environ["SLEEK_DSL_BLOCK"] = "torch"
    from ablation_runner import run_ablation_suite
    from ptx_helpers import compile_all_ptx_helpers

    target = GPU_TO_TARGET.get(gpu_name.upper(), "sm_100f")
    t0 = time.perf_counter()
    ptx_recs = compile_all_ptx_helpers(targets=(target,))
    suite = run_ablation_suite(
        preset,
        variants=variants,
        batch_size=batch_size,
        steps=steps,
        seed=seed,
        backend="cuda",
        gpu_name=gpu_name.upper(),
        plan_device=gpu_name.lower(),
    )
    elapsed_s = time.perf_counter() - t0
    return {
        "gpu": gpu_name.upper(),
        "target": target,
        "elapsed_s": round(elapsed_s, 2),
        "ptx_helpers": ptx_recs,
        "ablation_suite": suite,
    }


def _record_budget_entry(gpu: str, elapsed_s: float, max_usd: float, status: str) -> None:
    est_usd = elapsed_s * PRICES_USD_PER_S[gpu.upper()]
    entry = {
        "ts_utc": dt_mod.datetime.now(dt_mod.timezone.utc).isoformat(),
        "gpu": gpu.upper(),
        "elapsed_s": round(elapsed_s, 2),
        "est_usd": round(est_usd, 4),
        "max_usd": float(max_usd),
        "status": status,
    }
    with BUDGET_LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def run_on_modal(
    *,
    gpus: Sequence[str],
    preset: str,
    variants: Sequence[str],
    batch_size: int,
    steps: int,
    seed: int,
    max_usd: float,
) -> dict[str, Any]:
    """Dispatch ONE bare Modal container per GPU under a strict ``--max-usd`` cap."""
    est = estimate_cost_usd(gpus, steps=steps)
    if est["total_est_usd"] > float(max_usd):
        raise RuntimeError(
            f"Estimated Modal spend ${est['total_est_usd']:.4f} exceeds --max-usd ${max_usd:.4f}; refusing launch."
        )

    import modal  # imported lazily only in --run mode

    image = (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.12")
        .env({"SLEEK_DSL_BLOCK": "torch", "PYTHONUNBUFFERED": "1"})
        .pip_install("numpy", "ologan-sleek")
        .add_local_dir(str(HERE), remote_path="/workspace/smol-training-playbook")
    )

    all_results: dict[str, Any] = {}
    spent_usd = 0.0
    for gpu in gpus:
        g = gpu.upper()
        remaining = float(max_usd) - spent_usd
        if remaining <= 0.0:
            raise RuntimeError(f"Budget cap ${max_usd:.4f} exhausted before launching {g}")
        timeout_s = max(60, min(600, int(remaining / PRICES_USD_PER_S[g])))

        app = modal.App(f"sleek-smol-playbook-{g.lower()}")

        @app.function(
            image=image,
            gpu=g,
            timeout=timeout_s,
            scaledown_window=2,
            max_containers=1,
        )
        def _remote() -> dict[str, Any]:
            sys.path.insert(0, "/workspace/smol-training-playbook")
            return run_remote_worker(
                gpu_name=g,
                preset=preset,
                variants=variants,
                batch_size=batch_size,
                steps=steps,
                seed=seed,
            )

        t0 = time.perf_counter()
        with app.run():
            res = _remote.remote()
        wall_s = time.perf_counter() - t0
        spent_usd += wall_s * PRICES_USD_PER_S[g]
        _record_budget_entry(g, wall_s, max_usd, "ok")
        out_file = HERE / f"results_modal_{g.lower()}.json"
        out_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        all_results[g] = res
    return all_results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Modal B200/B300 Runner for Smol Training Playbook")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build-only", action="store_true", help="$0.00 CPU PTX preflight + VRAM planning")
    mode.add_argument("--dry-run", action="store_true", help="$0.00 cost preview & execution plan")
    mode.add_argument("--run", action="store_true", help="Execute single-container Modal run under --max-usd")
    parser.add_argument("--gpus", nargs="+", default=["B200"], choices=("B200", "B300"))
    parser.add_argument("--preset", default="smol_gpu_smoke")
    parser.add_argument("--variants", nargs="+", default=list(MODAL_ABLATION_VARIANTS))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-usd", type=float, default=0.50, help="Hard USD budget cap")
    args = parser.parse_args(argv)

    if args.build_only:
        rep = cpu_preflight_build()
        print("CPU Preflight Build (0 B spills + fence_lint + B200 static-slab VRAM plans):")
        for rec in rep["ptx_helpers"]:
            print(
                f"  [PTX] {rec['name']:28s} ({rec['target']}) regs={rec['regs']:2d} "
                f"stack={rec['stack_bytes']}B smem={rec['smem_bytes']:3d}B lint={rec['fence_lint_verdict']}"
            )
        for label, vp in rep["b200_vram_plans"].items():
            print(
                f"  [VRAM] {label:28s}: total={vp['total_gb']:6.2f} GB "
                f"(params={vp['params_gb']:5.2f} GB, opt={vp['optimizer_gb']:5.2f} GB, "
                f"slab={vp['slab_peak_gb']:5.2f} GB, saved={vp['slab_savings_pct']:.1f}%)"
            )
        return 0

    est = estimate_cost_usd(args.gpus, steps=args.steps)
    if args.dry_run:
        plan = {
            "mode": "dry_run",
            "base_image": BASE_IMAGE,
            "gpus": args.gpus,
            "preset": args.preset,
            "variants": args.variants,
            "batch_size": args.batch_size,
            "steps": args.steps,
            "max_usd": args.max_usd,
            "within_budget": est["total_est_usd"] <= args.max_usd,
            "cost_estimate": est,
        }
        print(json.dumps(plan, indent=2))
        return 0 if plan["within_budget"] else 1

    run_on_modal(
        gpus=args.gpus,
        preset=args.preset,
        variants=args.variants,
        batch_size=args.batch_size,
        steps=args.steps,
        seed=args.seed,
        max_usd=args.max_usd,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
