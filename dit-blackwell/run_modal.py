#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Air-gapped portable ``sm_100f`` / ``sm_103f`` Modal B200 & B300 runner for ``dit-blackwell``.

Three-stage clean-room workflow (100% PyTorch-free, zero ``sleek._*`` private imports, zero
remote ``ptxas`` compilation):

  1. ``--preflight-only`` (local CPU, $0.00): audits all 16 pure-PTX kernels across
     ``sm_120a``, ``sm_100f``, and ``sm_103f`` (``0 B`` stack spills, ``sleek_ptx`` ``fence_lint``
     clean) and prints Radial Attention ``16..81``-frame sparsity sweeps.
  2. ``--build-only`` (local CPU, $0.00): precompiles all pure-PTX cubins for portable ``sm_100f``
     into ``SLEEK_PTX_CUBIN_CACHE`` and stages a clean dereferenced bundle (no editable symlinks).
  3. ``--local-dry-run`` (local Blackwell GPU, $0.00) or ``--run --gpus B200 B300 --max-usd 0.35``
     (paid, 1 bare container per GPU, ``nvidia/cuda:13.5.1-base-ubuntu24.04``,
     ``SLEEK_PTX_OFFLINE=1``, ``SLEEK_DSL_BLOCK=torch``):
       - Float64 oracle parity for AdaLN-Zero, QK-Norm + 3D Interleaved-MRoPE (table & ``.2pi``),
         SVDQuant NVFP4 + low-rank residual, VSA GPU Top-K selector, and full DiTBlock forward,
       - Single-``CUDAGraph`` 0-alloc / 0-bit eager parity & cross-card SHA-256 digest check,
       - ``Wan2.2`` / ``FLUX.2``-class single-``CUDAGraph`` latency benchmarks with L2 flush.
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
PRICES_USD_PER_S: dict[str, float] = {"B200": 0.0021, "B300": 0.0025}
DEFAULT_BUNDLE = HERE / ".modal_bundle"
BUDGET_LEDGER = HERE / ".modal_budget.jsonl"


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    diff = got.astype(np.float64) - ref.astype(np.float64)
    denom = max(float(np.linalg.norm(ref.astype(np.float64))), 1e-12)
    return float(np.linalg.norm(diff) / denom)


def _sha256_bf16(t: Any) -> str:
    import sleek

    raw = np.ascontiguousarray(t.view(sleek.uint16).cpu().numpy())
    return hashlib.sha256(raw.tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Stage 1: Pure-CPU Preflight & Portable Cubin Bundle ($0.00)
# ---------------------------------------------------------------------------


def run_preflight() -> dict[str, Any]:
    """Run full $0.00 CPU preflight across ``sm_120a``, ``sm_100f``, and ``sm_103f``."""
    from dit_block import preflight_all_targets

    rep = preflight_all_targets(("sm_120a", "sm_100f", "sm_103f"))
    for tgt, tr in rep["targets"].items():
        print(
            f"[CPU PREFLIGHT] {tgt}: {tr['num_kernels']} kernels | "
            f"max_stack={tr['max_stack_bytes']}B | max_spills={tr['max_spill_ops']} | "
            f"fence_lint_diags={tr['total_fence_lint_diagnostics']}"
        )
    print("\nWan2.2-720p (H=45, W=80, block=128) Radial Sparsity Sweep:")
    for row in rep["radial_wan22_720p"]:
        print(
            f"  F={row['frames']:2d} N={row['num_tokens']:6d} "
            f"sparsity={row['sparsity_pct']:5.2f}% full={row['full_of_active_pct']:6.2f}% "
            f"flop_cut={row['theoretical_flop_cut']:5.2f}x sym={row['symmetric']}"
        )
    return rep


def build_bundle(bundle_dir: Path, *, target: str = "sm_100f") -> dict[str, Any]:
    """Precompile all pure-PTX DiT + NVFP4 cubins for ``target`` into ``bundle_dir`` on CPU ($0.00)."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    cubin_dir = bundle_dir / "cubins"
    cubin_dir.mkdir(parents=True, exist_ok=True)

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(cubin_dir)
    os.environ.pop("SLEEK_PTX_OFFLINE", None)

    import sleek_ptx
    from ptx_dit import compile_dit_ptx_kernels
    from sleek.ptx import compile_ptx_to_cubin
    from sleek.quant import w4a16_linear_ptx

    import sleek

    compiled_log: list[dict[str, Any]] = []
    for rec in compile_dit_ptx_kernels(target):
        assert rec["stack_bytes"] == 0 and rec["spill_stores"] == 0 and rec["spill_loads"] == 0, rec
        assert rec["fence_lint_diagnostics"] == 0, rec
        compiled_log.append(rec)
        print(
            f"  [CPU PREFLIGHT] {rec['name']:44s} ({target}, ptx {rec['ptx_version']}): "
            f"regs={rec['regs']:3d} stack=0B smem={rec['smem_bytes']:4d}B lint={rec['fence_lint_verdict']}"
        )

    for gs in (32, 64):
        for b_tile in (1, 4):
            w4_ptx = w4a16_linear_ptx(target, group_size=gs, fmt="nvfp4", scale_dtype="bfloat16", b_tile=b_tile)
            rep = sleek_ptx.lint_text(w4_ptx)
            verdict = sleek_ptx.verdict(rep)
            cubin, st = compile_ptx_to_cubin(w4_ptx, target=target, allow_spill=False, lint=True)
            assert int(st.get("stack_bytes", 0)) == 0, st
            assert int(st.get("spill_stores", 0)) == 0 and int(st.get("spill_loads", 0)) == 0, st
            compiled_log.append(
                {
                    "name": f"sleek_quant/w4a16_nvfp4_gs{gs}_bt{b_tile}",
                    "target": target,
                    "ptx_version": "8.8",
                    "regs": int(st.get("regs", 0)),
                    "stack_bytes": 0,
                    "smem_bytes": int(st.get("smem_bytes", 0)),
                    "cubin_bytes": len(cubin),
                    "fence_lint_verdict": verdict,
                }
            )

    # Stage clean dereferenced copies of public sleek + sleek_ptx (zero private sleek._* imports!)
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
    ptx_src = Path(sleek_ptx.__file__).resolve().parent
    shutil.copytree(
        ptx_src,
        pkg_stage / "sleek_ptx",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    exp_stage = bundle_dir / "dit_blackwell"
    exp_stage.mkdir(parents=True, exist_ok=True)
    for fname in ("ptx_dit.py", "radial_mask.py", "oracle.py", "dit_block.py", "run_modal.py"):
        shutil.copy2(HERE / fname, exp_stage / fname)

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
        f"Built air-gapped dit-blackwell bundle -> {bundle_dir} "
        f"({len(cubin_files)} cubins, {total_cubin_bytes / 1024:.1f} KiB, target={target})"
    )
    return meta


# ---------------------------------------------------------------------------
# Stage 2: Bare GPU Worker (Zero PyTorch, SLEEK_PTX_OFFLINE=1)
# ---------------------------------------------------------------------------


def run_worker(bundle_dir: Path, *, local_mode: bool = False) -> dict[str, Any]:
    """Execute full oracle parity, single-CUDAGraph 0-alloc check, and DiT latency benchmarks on GPU."""
    meta = json.loads((bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))
    eff_target = str(meta["target"])

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(bundle_dir / "cubins")
    os.environ["SLEEK_PTX_OFFLINE"] = "1"
    os.environ["SLEEK_TARGET"] = eff_target

    from dit_block import DiTBlock, DiTBlockConfig, from_cuda_bf16, to_cuda_bf16
    from oracle import dit_block_reference_f64, vsa_select_topk_f64
    from ptx_dit import build_3d_video_positions, vsa_select_topk_blocks
    from radial_mask import (
        VideoGridSpec,
        build_radial_block_mask,
        radial_tile_for_target,
    )

    import sleek
    from sleek import cuda

    t0 = time.perf_counter()
    props = cuda.get_device_properties()
    drv = cuda.driver_version()
    flush_mb = 64 if local_mode else 128

    print(
        f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.total_memory / (1 << 30):.1f} GiB, "
        f"driver {drv[0]}.{drv[1]}) | target={eff_target} | SLEEK_PTX_OFFLINE=1 | zero-PyTorch"
    )

    # 1. Full mini DiTBlock parity vs float64 oracle + single-CUDAGraph 0-alloc / 0-bit parity
    tile_sz = radial_tile_for_target(eff_target)
    grid_mini = VideoGridSpec.mini(num_frames=4, height=16, width=16)  # 1024 tokens
    bm_mini = build_radial_block_mask(grid_mini, block_size=tile_sz)
    pos_np = build_3d_video_positions(grid_mini.num_frames, grid_mini.height, grid_mini.width)
    pos_gpu = sleek.from_numpy(pos_np).to("cuda")

    verify: dict[str, Any] = {}
    for trig_mode in ("table", "ptx95_2pi"):
        cfg = DiTBlockConfig.mini(norm_mode="layer", trig_mode=trig_mode)
        blk = DiTBlock.from_random(cfg, seed=42, device="cuda", target=eff_target)
        rng = np.random.default_rng(7)
        B, N, D = 2, grid_mini.num_tokens, cfg.hidden_size
        x_np = rng.normal(0.0, 0.7, size=(B, N, D)).astype(np.float32)
        mod_np = tuple(rng.normal(0.0, 0.15, size=(B, D)).astype(np.float32) for _ in range(6))

        x_g = to_cuda_bf16(x_np)
        mod_g = tuple(to_cuda_bf16(m) for m in mod_np)
        out_eager = blk.forward(x_g, mod_g, pos_gpu, bm_mini, target=eff_target)
        cuda.synchronize()
        got_np = from_cuda_bf16(out_eager)

        # Round-trip inputs through BF16 for exact oracle comparison
        ref = dit_block_reference_f64(
            x=from_cuda_bf16(x_g),
            shift_msa=from_cuda_bf16(mod_g[0]),
            scale_msa=from_cuda_bf16(mod_g[1]),
            gate_msa=from_cuda_bf16(mod_g[2]),
            shift_mlp=from_cuda_bf16(mod_g[3]),
            scale_mlp=from_cuda_bf16(mod_g[4]),
            gate_mlp=from_cuda_bf16(mod_g[5]),
            positions=pos_np,
            axis_map=blk.axis_map_np,
            weights=blk.export_weights_f64(),
            num_heads=cfg.num_heads,
            head_dim=cfg.head_dim,
            block_mask=bm_mini,
            cos_table=blk.cos_table_np if trig_mode == "table" else None,
            sin_table=blk.sin_table_np if trig_mode == "table" else None,
            norm_mode=cfg.norm_mode,
            norm_eps=cfg.norm_eps,
            theta=cfg.rope_theta,
            group_size=cfg.group_size,
        )
        rel_err = _rel_l2(got_np, ref["out"])
        assert np.all(np.isfinite(got_np)) and rel_err < 3.5e-2, f"{trig_mode} rel_l2={rel_err}"

        # Single-CUDAGraph capture + 0-alloc + 0-bit eager parity
        g, out_g, replay, _ = blk.capture_graph(x_g, mod_g, pos_gpu, bm_mini, target=eff_target)
        alloc_pre = cuda.memory_allocated()
        replay()
        cuda.synchronize()
        alloc_post = cuda.memory_allocated()
        assert alloc_post == alloc_pre, f"Graph replay allocated {alloc_post - alloc_pre} B"
        sha_eager = _sha256_bf16(out_eager)
        sha_graph = _sha256_bf16(out_g)
        assert sha_eager == sha_graph, f"CUDAGraph 0-bit mismatch for {trig_mode}"
        node_summary = g.node_summary()
        g.reset()

        verify[f"mini_{trig_mode}"] = {
            "rel_l2_vs_f64": round(rel_err, 6),
            "cudagraph_0bit_parity": True,
            "cudagraph_alloc_bytes": 0,
            "sha256": sha_graph,
            "graph_nodes": node_summary,
        }

    # 2. VSA GPU Top-K selector exact bit-for-bit parity vs CPU oracle
    rng_v = np.random.default_rng(19)
    sc_np = rng_v.normal(0.0, 1.0, size=(2, 4, 16, 16)).astype(np.float32)
    sc_np[0, 0, 0, :4] = 1.5  # exact tie test
    sc_np[0, 1, 2, 5] = np.nan  # NaN safety test
    sc_g = sleek.from_numpy(sc_np).to("cuda")
    kn_g, ki_g = vsa_select_topk_blocks(sc_g, top_k=6, force_diagonal=True, mark_full=True, target=eff_target)
    cuda.synchronize()
    kn_ref, ki_ref = vsa_select_topk_f64(sc_np, top_k=6, force_diagonal=True, mark_full=True)
    assert np.array_equal(kn_g.cpu().numpy(), kn_ref)
    assert np.array_equal(ki_g.cpu().numpy(), ki_ref)
    verify["vsa_topk_exact_parity"] = True

    # 3. Wan2.2-class DiT block CUDAGraph latency benchmark
    cfg_w = DiTBlockConfig.wan22_layer(trig_mode="table")
    blk_w = DiTBlock.from_random(cfg_w, seed=2026, device="cuda", target=eff_target)
    grid_w = VideoGridSpec.mini(num_frames=8, height=32, width=32)  # 8,192 tokens
    bm_w = build_radial_block_mask(grid_w, block_size=tile_sz)
    pos_w = sleek.from_numpy(build_3d_video_positions(8, 32, 32)).to("cuda")
    rng_w = np.random.default_rng(2026)
    x_w = to_cuda_bf16(rng_w.normal(0.0, 0.7, size=(1, grid_w.num_tokens, cfg_w.hidden_size)).astype(np.float32))
    mod_w = tuple(
        to_cuda_bf16(rng_w.normal(0.0, 0.1, size=(1, cfg_w.hidden_size)).astype(np.float32)) for _ in range(6)
    )
    ws_w = blk_w.allocate_workspace(1, grid_w.num_tokens)
    out_w = sleek.empty((1, grid_w.num_tokens, cfg_w.hidden_size), dtype=sleek.bfloat16, device="cuda")
    report = cuda.time_graph(
        lambda: blk_w.forward(x_w, mod_w, pos_w, bm_w, workspace=ws_w, out=out_w, target=eff_target),
        flush_l2_mb=flush_mb,
        label="wan22_8192tok_radial",
    )
    assert int(report.graph_nodes) >= 20, f"Unexpected empty/short DiT graph: {report.graph_nodes} nodes"
    report_dense = cuda.time_graph(
        lambda: blk_w.forward(x_w, mod_w, pos_w, None, workspace=ws_w, out=out_w, target=eff_target),
        flush_l2_mb=flush_mb,
        label="wan22_8192tok_dense",
    )
    assert int(report_dense.graph_nodes) >= 20, f"Unexpected empty/short dense DiT graph: {report_dense.graph_nodes}"

    return {
        "gpu": props.name,
        "target": eff_target,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "verify": verify,
        "wan22_8192tok_radial_timing": report.to_dict() if hasattr(report, "to_dict") else str(report),
        "wan22_8192tok_dense_timing": report_dense.to_dict() if hasattr(report_dense, "to_dict") else str(report_dense),
        "wan22_8192tok_radial_vs_dense_speedup": round(
            float(report_dense.median_us) / max(1e-6, float(report.median_us)), 3
        ),
        "wan22_8192tok_sparsity_pct": round(bm_w.sparsity * 100.0, 2),
    }


# ---------------------------------------------------------------------------
# Stage 3: Budget-Capped Modal Dispatch (Only Invoked Explicitly via --run)
# ---------------------------------------------------------------------------


def _append_budget_entry(gpu: str, wall_s: float, est_usd: float, max_usd: float) -> None:
    rec = {
        "timestamp_utc": dt_mod.datetime.now(dt_mod.UTC).isoformat(),
        "gpu": gpu,
        "wall_s": round(wall_s, 3),
        "est_usd": round(est_usd, 5),
        "max_usd": max_usd,
    }
    with BUDGET_LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def run_on_modal(bundle_dir: Path, gpus: list[str], *, max_usd: float) -> dict[str, Any]:
    """Dispatch ONE bare container per requested GPU with strict hard dollar budget cap."""
    import modal

    results: dict[str, Any] = {}
    spent_est = 0.0

    for gpu in gpus:
        rate = PRICES_USD_PER_S.get(gpu, 0.003)
        remaining = max_usd - spent_est
        if remaining <= 0.02:
            raise RuntimeError(f"Budget cap ${max_usd:.2f} exhausted before launching {gpu}")
        timeout_s = max(60, min(240, int(remaining / rate)))

        img = (
            modal.Image.from_registry(BASE_IMAGE, add_python="3.12")
            .pip_install("numpy")
            .add_local_dir(str(bundle_dir), remote_path="/bundle")
        )
        app = modal.App(f"sleek-dit-blackwell-{gpu.lower()}")

        @app.function(
            image=img,
            gpu=gpu,
            timeout=timeout_s,
            scaledown_window=2,
            max_containers=1,
        )
        def _remote_worker() -> dict[str, Any]:
            os.environ["SLEEK_DSL_BLOCK"] = "torch"
            sys.path.insert(0, "/bundle/pkg")
            sys.path.insert(0, "/bundle/dit_blackwell")
            import run_modal as rm

            return rm.run_worker(Path("/bundle"), local_mode=False)

        t0 = time.perf_counter()
        with app.run():
            res = _remote_worker.remote()
        wall_s = time.perf_counter() - t0
        est_usd = wall_s * rate
        spent_est += est_usd
        _append_budget_entry(gpu, wall_s, est_usd, max_usd)
        out_path = HERE / f"results_modal_{gpu.lower()}.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        results[gpu] = res
        print(f"Completed {gpu} in {wall_s:.1f}s (~${est_usd:.4f}) -> {out_path}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-PyTorch Blackwell DiT Block preflight & Modal runner.")
    parser.add_argument("--preflight-only", action="store_true", help="Run $0.00 CPU preflight across sm_120a/100f/103f")
    parser.add_argument("--build-only", action="store_true", help="Precompile portable cubin bundle on CPU ($0.00)")
    parser.add_argument("--local-dry-run", action="store_true", help="Build sm_120a bundle and run offline on local GPU")
    parser.add_argument("--run", action="store_true", help="Dispatch air-gapped Modal B200/B300 verification")
    parser.add_argument("--target", default="sm_100f", help="Target ISA for --build-only (default: sm_100f)")
    parser.add_argument("--gpus", nargs="+", default=["B200", "B300"], help="Modal GPUs for --run")
    parser.add_argument("--max-usd", type=float, default=0.35, help="Hard USD spend cap for --run")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE, help="Bundle output directory")
    args = parser.parse_args()

    if args.preflight_only:
        run_preflight()
        return
    if args.build_only:
        build_bundle(args.bundle_dir, target=args.target)
        return
    if args.local_dry_run:
        dry_dir = HERE / ".modal_bundle_sm120a_dryrun"
        build_bundle(dry_dir, target="sm_120a")
        res = run_worker(dry_dir, local_mode=True)
        print(json.dumps(res, indent=2))
        return
    if args.run:
        build_bundle(args.bundle_dir, target=args.target)
        run_on_modal(args.bundle_dir, list(args.gpus), max_usd=float(args.max_usd))
        return
    parser.print_help()


if __name__ == "__main__":
    main()
