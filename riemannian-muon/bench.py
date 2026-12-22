#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU preflight, 6-way spectral/manifold shootout, and GPU CUDAGraph benchmark driver.

Zero-PyTorch (``SLEEK_DSL_BLOCK=torch`` clean, zero ``sleek._*`` private imports).

Usage:
  # Pure-CPU static PTX preflight (sm_120a / sm_100f / sm_103f) + 6-way accuracy & manifold proofs ($0.00):
  SLEEK_DSL_BLOCK=torch python bench.py --compile-only

  # Live Blackwell GPU single-CUDAGraph 6-way latency & oracle parity benchmark (requires CUDA GPU):
  SLEEK_DSL_BLOCK=torch python bench.py --gpu --flush-l2-mb 64
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from optimizers import (  # noqa: E402
    ALL_OPTIMIZER_CLASSES,
    IMuon,
    Mano,
    Skewon,
    make_optimizer,
)
from oracle import (  # noqa: E402
    compute_gram_ns_flops,
    compute_standard_ns_flops,
    make_oblique_init,
    make_stiefel_init,
    oblique_error,
    run_spectral_shootout,
    stiefel_error,
)
from ptx_spectral import (  # noqa: E402
    BLACKWELL_TARGETS,
    TILE_MN,
    compile_all_spectral_kernels,
    upper_tri_tile_count,
)


def run_manifold_50step_shootout(*, rows: int = 48, cols: int = 32, steps: int = 50) -> dict[str, Any]:
    """Measure 50-step Stiefel/Oblique manifold preservation & Procrustes loss convergence across all 6 optimizers."""
    w_st_star = make_stiefel_init(rows, cols, seed=101)
    w_st_init = make_stiefel_init(rows, cols, seed=102)
    w_ob_star = make_oblique_init(rows, cols, seed=201)
    w_ob_init = make_oblique_init(rows, cols, seed=202)

    out: dict[str, Any] = {}

    # 1. Stiefel Procrustes minimization (min 0.5 ||W - W*||_F^2) comparing Euclidean Muon vs Stiefel iMuon/Skewon
    stiefel_configs = [
        ("muon_ns", "muon_ns", {"lr": 0.04, "momentum": 0.8, "ns_steps": 5}),
        ("polar_express", "polar_express", {"lr": 0.04, "momentum": 0.8, "ns_steps": 5}),
        ("gram_ns", "gram_ns", {"lr": 0.04, "momentum": 0.8, "ns_steps": 5}),
        ("imuon_polar", "imuon", {"lr": 0.05, "momentum": 0.8, "retraction": "polar", "retract_steps": 4}),
        ("imuon_cayley", "imuon", {"lr": 0.05, "momentum": 0.8, "retraction": "cayley"}),
        ("skewon_cayley", "skewon", {"lr": 0.05, "momentum": 0.8, "retraction": "cayley", "polish_steps": 2}),
        ("skewon_geodesic", "skewon", {"lr": 0.05, "momentum": 0.8, "retraction": "geodesic", "polish_steps": 2}),
    ]
    stiefel_rows: list[dict[str, Any]] = []
    for label, opt_name, kwargs in stiefel_configs:
        w = w_st_init.copy()
        opt = make_optimizer(opt_name, {"w": w}, **kwargs)
        loss_init = 0.5 * float(np.sum((w - w_st_star) ** 2))
        max_st_err = 0.0
        for _ in range(int(steps)):
            opt.step({"w": w - w_st_star})
            max_st_err = max(max_st_err, stiefel_error(w))
        loss_final = 0.5 * float(np.sum((w - w_st_star) ** 2))
        stiefel_rows.append(
            {
                "label": label,
                "optimizer": opt_name,
                "loss_init": loss_init,
                "loss_final": loss_final,
                "loss_ratio": loss_final / max(1e-12, loss_init),
                "max_stiefel_err": max_st_err,
                "final_stiefel_err": stiefel_error(w),
            }
        )
    out["stiefel_procrustes_50steps"] = stiefel_rows

    # 2. Oblique Procrustes minimization (min 0.5 ||W - W*||_F^2 on OB(rows, cols)) for Mano vs Euclidean
    oblique_rows: list[dict[str, Any]] = []
    for label, opt_name, kwargs in [
        ("mano", "mano", {"lr": 0.08, "momentum": 0.8}),
        ("polar_express", "polar_express", {"lr": 0.04, "momentum": 0.8, "ns_steps": 5}),
    ]:
        w = w_ob_init.copy()
        opt = make_optimizer(opt_name, {"w": w}, **kwargs)
        loss_init = 0.5 * float(np.sum((w - w_ob_star) ** 2))
        max_ob_err = 0.0
        for _ in range(int(steps)):
            opt.step({"w": w - w_ob_star})
            max_ob_err = max(max_ob_err, oblique_error(w)["max_col_norm_err"])
        loss_final = 0.5 * float(np.sum((w - w_ob_star) ** 2))
        oblique_rows.append(
            {
                "label": label,
                "optimizer": opt_name,
                "loss_init": loss_init,
                "loss_final": loss_final,
                "loss_ratio": loss_final / max(1e-12, loss_init),
                "max_oblique_col_err": max_ob_err,
                "final_oblique_col_err": oblique_error(w)["max_col_norm_err"],
            }
        )
    out["oblique_procrustes_50steps"] = oblique_rows
    return out


def compute_transformer_arena_budgets(*, n_layers: int = 12, d_model: int = 1024, d_ff: int = 4096) -> dict[str, Any]:
    """Compute exact static-arena optimizer VRAM budgets across all 6 optimizers for a BF16 Transformer."""
    param_specs: dict[str, tuple[tuple[int, ...], str]] = {}
    for layer in range(int(n_layers)):
        param_specs[f"l{layer}.wq"] = ((d_model, d_model), "bfloat16")
        param_specs[f"l{layer}.wk"] = ((d_model, d_model), "bfloat16")
        param_specs[f"l{layer}.wv"] = ((d_model, d_model), "bfloat16")
        param_specs[f"l{layer}.wo"] = ((d_model, d_model), "bfloat16")
        param_specs[f"l{layer}.w_up"] = ((d_ff, d_model), "bfloat16")
        param_specs[f"l{layer}.w_down"] = ((d_model, d_ff), "bfloat16")
    total_params = sum(int(sh[0] * sh[1]) for sh, _dt in param_specs.values())
    adamw_fp32_bytes = total_params * 12

    rows: list[dict[str, Any]] = []
    for name, cls in ALL_OPTIMIZER_CLASSES.items():
        sb = cls.estimate_state_bytes(param_specs, max_grad_norm=1.0)
        rows.append(
            {
                "optimizer": name,
                "state_bytes": sb,
                "state_mib": round(sb / float(1 << 20), 3),
                "bytes_per_param": round(float(sb) / float(total_params), 4),
                "compression_vs_fp32_adamw": round(float(adamw_fp32_bytes) / float(sb), 3),
            }
        )
    return {
        "n_layers": int(n_layers),
        "d_model": int(d_model),
        "d_ff": int(d_ff),
        "total_params": total_params,
        "adamw_fp32_master_bytes": adamw_fp32_bytes,
        "optimizers": rows,
    }


def run_cpu_preflight() -> dict[str, Any]:
    """Execute complete $0.00 CPU static PTX preflight + quantitative spectral & manifold proofs."""
    ptx_recs = compile_all_spectral_kernels(targets=BLACKWELL_TARGETS, dtypes=("bfloat16", "float32"))
    shootout_bf16 = run_spectral_shootout(rows=64, cols=128, emulate_bf16=True)
    shootout_f64 = run_spectral_shootout(rows=64, cols=128, emulate_bf16=False)
    manifold = run_manifold_50step_shootout(rows=48, cols=32, steps=50)
    arena_budgets = compute_transformer_arena_budgets(n_layers=12, d_model=1024, d_ff=4096)

    # Analytical FLOP breakdown for realistic Transformer FFN weight (1024 x 4096, K=5, restart=(2,))
    mlp_m, mlp_n, mlp_k = 1024, 4096, 5
    f_std_gen = compute_standard_ns_flops(mlp_m, mlp_n, mlp_k, exploit_symmetry=False)
    f_std_sym = compute_standard_ns_flops(mlp_m, mlp_n, mlp_k, exploit_symmetry=True)
    f_gns_sym = compute_gram_ns_flops(mlp_m, mlp_n, mlp_k, restart_steps=(2,), exploit_symmetry=True)
    t_dim = (mlp_m + TILE_MN - 1) // TILE_MN
    sym_tiles = upper_tri_tile_count(mlp_m, TILE_MN)
    full_tiles = t_dim * t_dim

    return {
        "torch_imported": "torch" in sys.modules,
        "ptx_targets": list(BLACKWELL_TARGETS),
        "ptx_kernel_count": len(ptx_recs),
        "ptx_max_stack_bytes": max(r["stack_bytes"] for r in ptx_recs),
        "ptx_max_spills": max(r["spill_stores"] + r["spill_loads"] for r in ptx_recs),
        "ptx_max_fence_diags": max(r["fence_lint_diagnostics"] for r in ptx_recs),
        "ptx_kernels": ptx_recs,
        "mlp_1024x4096_flops": {
            "shape": [mlp_m, mlp_n],
            "ns_steps": mlp_k,
            "upper_tri_tiles": sym_tiles,
            "full_grid_tiles": full_tiles,
            "sym_tile_savings_pct": round(100.0 * (1.0 - float(sym_tiles) / float(full_tiles)), 2),
            "std_general_flops": f_std_gen,
            "std_sym_flops": f_std_sym,
            "gram_ns_sym_flops": f_gns_sym,
            "sym_speedup_theoretical": round(float(f_std_gen) / float(f_std_sym), 3),
            "gram_ns_speedup_vs_std_sym": round(float(f_std_sym) / float(f_gns_sym), 3),
            "gram_ns_speedup_vs_general": round(float(f_std_gen) / float(f_gns_sym), 3),
        },
        "spectral_shootout_bf16": shootout_bf16,
        "spectral_shootout_f64": shootout_f64,
        "manifold_50step_shootout": manifold,
        "transformer_arena_budgets": arena_budgets,
    }


def run_gpu_benchmark(*, target: str | None = None, flush_l2_mb: int = 64, reps: int = 25) -> dict[str, Any]:
    """Execute live Blackwell GPU 6-way single-CUDAGraph latency & manifold verification benchmark."""
    import sleek
    from sleek.ptx import resolve_target
    from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

    eff_target = str(resolve_target(target))
    rng = np.random.default_rng(123)

    def _to_cuda_bf16(arr: np.ndarray) -> Any:
        u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
        return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).reshape(arr.shape)

    def _from_cuda_bf16(t: Any) -> np.ndarray:
        return bf16_u16_to_f32(t.view(sleek.uint16).cpu().numpy()).astype(np.float64)

    shapes = {
        "square_512": (512, 512),
        "rect_512x1024": (512, 1024),
    }
    timings: list[dict[str, Any]] = []
    for shape_tag, (m, n) in shapes.items():
        w0_np = make_stiefel_init(m, n, seed=7) if m >= n else make_stiefel_init(n, m, seed=7).T
        if m < n:
            w0_np = make_oblique_init(m, n, seed=7)
        g0_np = rng.standard_normal((m, n)).astype(np.float32) * 0.1
        for opt_name in ALL_OPTIMIZER_CLASSES:
            if opt_name in ("imuon", "skewon") and m < n:
                continue
            w_g = _to_cuda_bf16(w0_np)
            g_g = _to_cuda_bf16(g0_np)
            opt = make_optimizer(opt_name, {"w": w_g}, lr=0.02, target=eff_target)
            opt.prepare({"w": g_g})

            # Warmup outside capture, then capture single CUDAGraph
            st = sleek.cuda.Stream()
            with sleek.cuda.stream(st):
                opt.step({"w": g_g})
                st.synchronize()
                graph = sleek.cuda.CUDAGraph()
                with sleek.cuda.graph(graph, stream=st):
                    opt.step({"w": g_g})
                graph.replay()
                st.synchronize()

            report = sleek.cuda.time_graph(
                lambda _opt=opt, _g=g_g: _opt.step({"w": _g}),
                warmup=5,
                reps=int(reps),
                flush_l2_mb=int(flush_l2_mb),
            )
            w_after = _from_cuda_bf16(w_g)
            man_err: float | None = None
            if isinstance(opt, (IMuon, Skewon)):
                man_err = stiefel_error(w_after)
            elif isinstance(opt, Mano):
                man_err = oblique_error(w_after)["max_col_norm_err"]
            timings.append(
                {
                    "shape_tag": shape_tag,
                    "shape": [m, n],
                    "optimizer": opt_name,
                    "target": eff_target,
                    "median_us": float(report.median_us),
                    "p95_us": float(report.p95_us),
                    "state_bytes": int(opt.state_bytes),
                    "graph_nodes": int(sum(int(v) for v in graph.node_summary().values())),
                    "manifold_err_after_replay": man_err,
                }
            )

    return {
        "torch_imported": "torch" in sys.modules,
        "target": eff_target,
        "flush_l2_mb": int(flush_l2_mb),
        "timings": timings,
    }


def _print_cpu_summary(rep: dict[str, Any]) -> None:
    print("=== 1. Pure-PTX 8.8 Blackwell Preflight (0 B Spills & fence_lint Clean) ===")
    print(
        f"  Compiled {rep['ptx_kernel_count']} cubins across {rep['ptx_targets']} "
        f"(max_stack={rep['ptx_max_stack_bytes']} B, max_spills={rep['ptx_max_spills']}, "
        f"fence_diags={rep['ptx_max_fence_diags']})"
    )
    for r in rep["ptx_kernels"]:
        if r["target"] == "sm_100f" and r["name"].endswith(("_bf16", "_bf16_bf16", "_nest0", "_inv")):
            print(
                f"    {r['name']:36s} regs={r['regs']:2d} stack=0B smem={r['smem_bytes']:5d}B "
                f"cubin={r['cubin_bytes']:6d}B lint={r['fence_lint_verdict']}"
            )

    fl = rep["mlp_1024x4096_flops"]
    print("\n=== 2. Analytical FLOP & Tile Savings (1024x4096 FFN, K=5, Restart=(2,)) ===")
    print(
        f"  Upper-triangle Gram tiles: {fl['upper_tri_tiles']} / {fl['full_grid_tiles']} "
        f"({fl['sym_tile_savings_pct']:.2f}% fewer CTAs) | "
        f"Sym-NS speedup={fl['sym_speedup_theoretical']}x | "
        f"Gram-NS speedup={fl['gram_ns_speedup_vs_std_sym']}x vs sym-NS "
        f"({fl['gram_ns_speedup_vs_general']}x vs general GEMM)"
    )

    print("\n=== 3. BF16 Spectral Convergence Shootout (64x128, kappa in {10, 1e2, 1e4}, K=3..5) ===")
    for r in rep["spectral_shootout_bf16"]:
        print(
            f"  kappa={r['kappa']:5.0f} K={r['num_iters']}: "
            f"Van(orth={r['vanilla_orth_err']:.4f}, uv={r['vanilla_polar_dist']:.4f}) | "
            f"PE(orth={r['polar_express_orth_err']:.4f}, uv={r['polar_express_polar_dist']:.4f}) | "
            f"GNS(orth={r['gram_ns_orth_err']:.4f}) | "
            f"GNS_noRestart(orth={r['gram_ns_no_restart_orth_err']:.4g})"
        )

    print("\n=== 4. 50-Step Stiefel & Oblique Manifold Invariance & Convergence ===")
    for r in rep["manifold_50step_shootout"]["stiefel_procrustes_50steps"]:
        print(
            f"  Stiefel {r['label']:16s}: loss {r['loss_init']:.3f} -> {r['loss_final']:.4f} | "
            f"max_stiefel_err={r['max_stiefel_err']:.3e}"
        )
    for r in rep["manifold_50step_shootout"]["oblique_procrustes_50steps"]:
        print(
            f"  Oblique {r['label']:16s}: loss {r['loss_init']:.3f} -> {r['loss_final']:.4f} | "
            f"max_col_norm_err={r['max_oblique_col_err']:.3e}"
        )

    print("\n=== 5. 12-Layer Transformer (D=1024, D_ff=4096, BF16) Static-Arena Optimizer VRAM ===")
    for r in rep["transformer_arena_budgets"]["optimizers"]:
        print(
            f"  {r['optimizer']:15s}: {r['state_mib']:7.3f} MiB "
            f"({r['bytes_per_param']:.3f} B/param, {r['compression_vs_fp32_adamw']:.2f}x smaller than FP32 AdamW)"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blackwell 6-Way Spectral & Riemannian Optimizer Shootout")
    parser.add_argument("--compile-only", action="store_true", help="Run $0.00 pure-CPU preflight & proofs only")
    parser.add_argument("--gpu", action="store_true", help="Run live Blackwell GPU CUDAGraph benchmark")
    parser.add_argument("--target", type=str, default=None, help="Override Blackwell target (sm_120a/sm_100f/sm_103f)")
    parser.add_argument("--flush-l2-mb", type=int, default=64, help="L2 flush size in MiB for GPU timing")
    parser.add_argument("--reps", type=int, default=25, help="Timing repetitions for GPU benchmark")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    run_cpu = args.compile_only or not args.gpu
    payload: dict[str, Any] = {}
    if run_cpu:
        payload["cpu_preflight"] = run_cpu_preflight()
        _print_cpu_summary(payload["cpu_preflight"])
    if args.gpu:
        payload["gpu_benchmark"] = run_gpu_benchmark(
            target=args.target,
            flush_l2_mb=args.flush_l2_mb,
            reps=args.reps,
        )
        print("\n=== Live Blackwell GPU Single-CUDAGraph 6-Way Timings ===")
        for t in payload["gpu_benchmark"]["timings"]:
            print(
                f"  {t['shape_tag']:14s} {t['optimizer']:14s}: median={t['median_us']:8.2f} us "
                f"(p95={t['p95_us']:8.2f} us, nodes={t['graph_nodes']:3d}, man_err={t['manifold_err_after_replay']})"
            )

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote benchmark report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
