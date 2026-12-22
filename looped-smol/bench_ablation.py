#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CLI Benchmark & Ablation Suite for Zero-PyTorch Blackwell Looped SmolLM3.

Usage:
  # $0.00 CPU preflight + 3B VRAM matrix + PTX 4-target audit + CPU ablations + 64-step Lyapunov oracle
  SLEEK_DSL_BLOCK=torch python bench_ablation.py --cpu-only --json-out /tmp/looped_smol_cpu.json

  # Live Blackwell GPU training, WSD depth extension, PingPongWhileRunner decode, & 64-step GPU Lyapunov parity
  SLEEK_DSL_BLOCK=torch python bench_ablation.py --gpu --json-out /tmp/looped_smol_gpu.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from config import get_preset, looped_smol_3b_equiv, looped_smol_proxy_135m
from decode_while import (
    compile_all_decode_ptx_helpers,
    kv_collapse_analytics,
    plan_smol_core_l2_residency,
    run_lyapunov_parity_cpu,
    run_lyapunov_parity_gpu,
)
from train_looped_smol import (
    plan_3b_vram_matrix,
    run_depth_comparison,
    run_tbptt_comparison,
    run_wsd_depth_extension,
)

__all__ = ["run_benchmark_suite"]


def run_benchmark_suite(
    *,
    device: str = "cpu",
    preset: str | None = None,
    batch_size: int = 2,
    steps: int = 8,
    seed: int = 42,
    gpu_name: str = "RTX5070TI",
    loop_depths: Sequence[int] = (1, 2, 4),
    lyapunov_steps: int = 64,
    include_3b_vram_plan: bool = True,
) -> dict[str, Any]:
    """Execute the full Looped SmolLM3 benchmark & ablation suite and return structured JSON dict."""
    eff_preset = ("looped_smol_tiny_ci" if device == "cpu" else "looped_smol_gpu_smoke") if preset is None else preset
    base_cfg = get_preset(eff_preset)
    cfg_3b = looped_smol_3b_equiv(loop_depth=7)
    cfg_135m = looped_smol_proxy_135m(loop_depth=6)

    ptx_report = compile_all_decode_ptx_helpers()
    vram_3b = plan_3b_vram_matrix(batch_size=1, device="b200") if include_3b_vram_plan else []
    kv_analytics = {
        "smol_3b_equiv_r7_s4096_b16": kv_collapse_analytics(cfg_3b, batch_size=16, seq_len=4096, num_steps=7),
        "smol_3b_equiv_r16_s4096_b16": kv_collapse_analytics(cfg_3b, batch_size=16, seq_len=4096, num_steps=16),
        "smol_3b_equiv_r32_s4096_b16": kv_collapse_analytics(cfg_3b, batch_size=16, seq_len=4096, num_steps=32),
        "proxy_135m_r6_s2048_b16": kv_collapse_analytics(cfg_135m, batch_size=16, seq_len=2048, num_steps=6),
    }
    l2_plans = {
        "gpu_smoke_gqa": plan_smol_core_l2_residency(get_preset("looped_smol_gpu_smoke")),
        "proxy_135m_gqa": plan_smol_core_l2_residency(cfg_135m),
        "proxy_135m_mla": plan_smol_core_l2_residency(cfg_135m.with_overrides(kv_mode="looped_mla")),
        "smol_3b_equiv_gqa": plan_smol_core_l2_residency(cfg_3b),
    }

    depth_results = run_depth_comparison(
        base_cfg,
        loop_depths=loop_depths,
        include_depth_matched_dense=True,
        batch_size=batch_size,
        steps=steps,
        seed=seed,
        device=device,
        gpu_name=gpu_name,
    )
    tbptt_r = max(2, max(int(r) for r in loop_depths))
    tbptt_results = run_tbptt_comparison(
        base_cfg,
        loop_depth=tbptt_r,
        bptt_values=sorted({1, min(2, tbptt_r), tbptt_r}),
        batch_size=batch_size,
        steps=steps,
        seed=seed,
        device=device,
        gpu_name=gpu_name,
    )
    wsd_ext = run_wsd_depth_extension(
        base_cfg,
        stable_r=2,
        decay_rs=(2, 4, 6),
        warmup_steps=max(1, steps // 4),
        stable_steps=max(2, steps // 2),
        decay_steps=max(2, steps // 2),
        batch_size=batch_size,
        seed=seed,
        device=device,
        gpu_name=gpu_name,
    )
    lyapunov = (
        run_lyapunov_parity_cpu(steps=lyapunov_steps, seed=seed)
        if device == "cpu"
        else run_lyapunov_parity_gpu(steps=lyapunov_steps, seed=seed)
    )

    return {
        "schema": "looped-smol-bench-ablation-v1",
        "device": device,
        "preset": eff_preset,
        "batch_size": int(batch_size),
        "steps": int(steps),
        "seed": int(seed),
        "ptx_4target_audit": ptx_report,
        "vram_plan_3b_b200": vram_3b,
        "kv_collapse_analytics": kv_analytics,
        "l2_residency_plans": l2_plans,
        "depth_comparison": depth_results,
        "tbptt_comparison": tbptt_results,
        "wsd_depth_extension": wsd_ext,
        "lyapunov_64step": lyapunov,
    }


def _print_summary(report: dict[str, Any]) -> None:
    print(f"\n=== Looped SmolLM3 Ablation Suite (device={report['device']}, preset={report['preset']}) ===")
    if report["vram_plan_3b_b200"]:
        print("\n[1] $0.00 CPU Trainer.plan_memory — SmolLM3-3B vs Looped 3B-equiv (BS=1, T=4096, BF16, B200):")
        print(f"{'Config':34s} {'Opt':8s} {'UniqL':>5s} {'EffL':>4s} {'Params':>9s} {'SlabGB':>7s} {'Save%':>6s} {'TotalGB':>8s}")
        for row in report["vram_plan_3b_b200"]:
            print(
                f"{row['label']:34s} {row['optimizer']:8s} {row['unique_layers']:5d} {row['effective_depth']:4d} "
                f"{row['parameter_count']/1e9:8.3f}B {row['slab_peak_gb']:7.2f} {row['slab_savings_pct']:6.1f} "
                f"{row['total_vram_gb']:8.2f}"
            )
    print("\n[2] Depth Comparison (Dense r=1 vs Looped r=2,4,...):")
    for r in report["depth_comparison"]:
        print(
            f"  {r['name']:28s} uniq={r['num_unique_layers']:2d} eff={r['effective_depth']:2d} "
            f"params={r['parameter_count']:8,d} loss: {r['initial_loss']:.4f} -> {r['final_loss']:.4f} "
            f"({r['loss_delta']:+.4f})"
        )
    print("\n[3] Full BPTT vs Truncated BPTT:")
    for r in report["tbptt_comparison"]:
        vp = r["vram_plan"]
        print(
            f"  {r['name']:28s} r={r['loop_depth']} k={r['effective_bptt_steps']} "
            f"slab={vp['slab_peak_bytes']/1e6:6.2f}MB loss: {r['initial_loss']:.4f} -> {r['final_loss']:.4f}"
        )
    wsd = report["wsd_depth_extension"]
    print(
        f"\n[4] WSD Mid-Training Depth Extension (r={wsd['stable_r']} stable "
        f"{wsd['stable_phase']['initial_loss']:.4f} -> {wsd['stable_phase']['final_loss']:.4f}):"
    )
    for b in wsd["decay_branches"]:
        print(
            f"  branch r={b['extended_from_r']}->{b['extended_to_r']} (effL={b['effective_depth']:2d}): "
            f"{b['initial_loss']:.4f} -> {b['final_loss']:.4f} ({b['loss_delta']:+.4f})"
        )
    ly = report["lyapunov_64step"]
    print(f"\n[5] 64-Step Lyapunov Parity ({ly['mode']}): combined_sha256={ly['digests']['combined_sha256'][:16]}...")
    for mname, mres in ly["modes"].items():
        print(f"  {mname:16s} 0-bit B=1==B=16: {mres['batch_invariant_0bit']}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-PyTorch Looped SmolLM3 Benchmark & Ablation Suite")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--cpu-only", action="store_true", help="Run $0.00 CPU-only preflight & ablation suite")
    mode.add_argument("--gpu", action="store_true", help="Run live Blackwell GPU training & decode suite")
    ap.add_argument("--preset", default=None, help="Override default config preset")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu-name", default="RTX5070TI")
    ap.add_argument("--loop-depths", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--lyapunov-steps", type=int, default=64)
    ap.add_argument("--skip-3b-plan", action="store_true", help="Skip 3B Trainer.plan_memory matrix for faster smoke runs")
    ap.add_argument("--json-out", type=Path, default=None, help="Write structured JSON results to this path")
    args = ap.parse_args(argv)

    device = "cuda" if args.gpu else "cpu"
    report = run_benchmark_suite(
        device=device,
        preset=args.preset,
        batch_size=args.batch_size,
        steps=args.steps,
        seed=args.seed,
        gpu_name=args.gpu_name,
        loop_depths=args.loop_depths,
        lyapunov_steps=args.lyapunov_steps,
        include_3b_vram_plan=not args.skip_3b_plan,
    )
    _print_summary(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON results: {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
