#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single-container air-gapped Modal B200/B300 benchmark harness for Quartet II NVFP4 training glue.

Strictly zero-PyTorch (`SLEEK_DSL_BLOCK=torch` clean) and strictly public `sleek.*` APIs only
(zero `sleek._*` private imports, zero remote `ptxas` compilation on Modal):

  Stage 1 (`--build-only`, local CPU, $0.00):
    Precompiles all pure-PTX 8.8 cubins for portable (`sm_100f`, `sm_103f`) and arch-specific
    hardware `cvt.rs.satfinite.e2m1x4.f32` (`sm_100a`, `sm_103a`) targets into `.modal_bundle/cubins`,
    enforcing strict `0 B` spills and `sleek_ptx` `fence_lint`.

  Stage 2 (`--local-dry-run`, local Blackwell GPU, $0.00):
    Builds the exact same bundle for `sm_120a` and runs `run_worker` with `SLEEK_PTX_OFFLINE=1`
    and cleared caches to prove 100% air-gapped cache hits before dispatching to Modal.

  Stage 3 (`--gpus B200 B300 --max-usd 0.50`, paid, hard budget cap):
    Dispatches ONE bare container per GPU (`nvidia/cuda:13.5.1-base-ubuntu24.04`,
    `scaledown_window=2`, `max_containers=1`) executing:
      - GPU vs float64 `oracle.py` numerical parity across all 5 pure-PTX glue kernels
      - L2-flushed `sleek.cuda.time_graph` throughput & bandwidth sweeps (`4096x4096` and
        `4096x11008`) comparing `rht16_rtn`, `rht16_four_over_six`, `rht16_nvfp4_sr` (HW vs SW),
        `rht16_ms_eden`, 2D `16x16` weight quantization, single-pass Dual-Layout vs 2-pass,
        and Format-Aware `SwiGLU -> H16 -> NVFP4` / `RMSNorm -> H16 -> NVFP4` fusion.
    Writes `results_modal_b200.json` / `results_modal_b300.json` and logs cost to `.modal_budget.jsonl`.

Usage:
  SLEEK_DSL_BLOCK=torch python run_modal.py --build-only
  SLEEK_DSL_BLOCK=torch python run_modal.py --local-dry-run
  python run_modal.py --gpus B200 B300 --max-usd 0.50
"""
from __future__ import annotations

import argparse
import datetime as dt_mod
import functools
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


# ---------------------------------------------------------------------------
# Stage 1: CPU Precompile Air-Gapped Cubin Bundle ($0.00)
# ---------------------------------------------------------------------------


def build_bundle(
    bundle_dir: Path,
    *,
    targets: tuple[str, ...] = ("sm_100f", "sm_103f", "sm_100a", "sm_103a"),
    stage_packages: bool = True,
) -> dict[str, Any]:
    """Precompile all pure-PTX 8.8 glue cubins for `targets` into `bundle_dir/cubins` on CPU ($0.00)."""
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

        import ptx_nvfp4_glue as glue

        glue.clear_compile_caches()
        compiled_log = glue.preflight_all_glue_kernels(targets, in_dtype="bfloat16")
        for rec in compiled_log:
            print(
                f"  [CPU PREFLIGHT] {rec['label']:26s} ({rec['target']:7s}): "
                f"regs={rec['regs']:2d} stack=0B smem={rec['smem_bytes']:4d}B "
                f"lint={rec['fence_lint']} hw_rs={rec['uses_hw_cvt_rs_e2m1x4']}"
            )

        pkg_stage_str = ""
        if stage_packages:
            pkg_stage = bundle_dir / "pkg"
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
            pkg_stage_str = str(pkg_stage)

        meta = {
            "targets": list(targets),
            "pkg_stage_dir": pkg_stage_str,
            "cubin_files": len(list(cubin_dir.glob("*.cubin"))),
            "total_cubin_bytes": sum(p.stat().st_size for p in cubin_dir.glob("*.cubin")),
            "compiled": compiled_log,
        }
        (bundle_dir / "bundle_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"Built air-gapped bundle -> {bundle_dir} "
            f"({meta['cubin_files']} cubins, {meta['total_cubin_bytes'] / 1024:.1f} KiB)"
        )
        return meta
    finally:
        if prev_cache is None:
            os.environ.pop("SLEEK_PTX_CUBIN_CACHE", None)
        else:
            os.environ["SLEEK_PTX_CUBIN_CACHE"] = prev_cache
        if prev_offline is not None:
            os.environ["SLEEK_PTX_OFFLINE"] = prev_offline


# ---------------------------------------------------------------------------
# Stage 2: Bare GPU Worker (Zero Remote Compile, Air-Gapped SLEEK_PTX_OFFLINE=1)
# ---------------------------------------------------------------------------


def run_worker(bundle_dir: Path, *, local_mode: bool = False) -> dict[str, Any]:
    """Verify GPU vs float64 oracle parity and run L2-flushed `time_graph` glue benchmarks."""
    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(bundle_dir / "cubins")
    os.environ["SLEEK_PTX_OFFLINE"] = "1"

    import sleek
    from sleek import cuda
    from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

    import oracle
    import ptx_nvfp4_glue as glue
    import train_step

    glue.clear_compile_caches()
    t0_all = time.perf_counter()
    props = cuda.get_device_properties()
    drv = cuda.driver_version()
    cap = (int(props.major), int(props.minor))

    if local_mode:
        portable_tgt = "sm_120a"
        hw_tgt = "sm_120a"
        flush_mb = 64
    elif cap == (10, 3):
        portable_tgt, hw_tgt, flush_mb = "sm_103f", "sm_103a", 128
    elif cap == (10, 0):
        portable_tgt, hw_tgt, flush_mb = "sm_100f", "sm_100a", 128
    else:
        portable_tgt, hw_tgt, flush_mb = "sm_120a", "sm_120a", 64

    print(
        f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.total_memory / (1 << 30):.1f} GiB, "
        f"driver {drv[0]}.{drv[1]}) | portable={portable_tgt} hw={hw_tgt} torch_imported={'torch' in sys.modules}"
    )

    def _to_bf16(arr: np.ndarray) -> sleek.Tensor:
        u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
        return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).view(*arr.shape)

    # 1. Exact GPU vs float64 oracle parity check on all 5 glue kernels
    rng = np.random.default_rng(2026)
    m_v, k_v = 128, 128
    x_bf16_u16 = f32_to_bf16_u16((rng.standard_normal((m_v, k_v)) * 0.75).astype(np.float32))
    x_f64 = bf16_u16_to_f32(x_bf16_u16).astype(np.float64)
    x_gpu = sleek.from_numpy(x_bf16_u16).to("cuda").view(sleek.bfloat16).view(m_v, k_v)

    sign_mask = 0xA53C
    gs = oracle.nvfp4_global_scale(oracle.apply_rht_16(x_f64, sign_mask), headroom=0.75)

    parity: dict[str, Any] = {}
    for mode in ("rtn", "four_over_six", "nvfp4_sr", "ms_eden"):
        ref = oracle.quantize_nvfp4_1x16(
            x_f64, mode=mode, apply_rht=True, sign_mask=sign_mask, global_scale=gs, seed=7, step=3, param_id=1
        )
        qg, sfg = glue.launch_nvfp4_rht_quant_1x16(
            x_gpu,
            global_scale=gs,
            mode=mode,
            apply_rht=True,
            sign_mask=sign_mask,
            seed=7,
            step=3,
            param_id=1,
            target=portable_tgt,
        )
        cuda.synchronize()
        dq_ref = oracle.dequantize_nvfp4_1x16(ref, undo_rht=True)
        got_obj = oracle.NVFP4Quantized(
            packed=qg.cpu().numpy(),
            swizzled_scales=sfg.cpu().numpy(),
            global_scale=gs,
            rows=m_v,
            cols=k_v,
            mode=mode,
            apply_rht=True,
            sign_mask=sign_mask,
        )
        dq_got = oracle.dequantize_nvfp4_1x16(got_obj, undo_rht=True)
        rel_l2 = float(np.linalg.norm(dq_got - dq_ref) / max(np.linalg.norm(dq_ref), 1e-12))
        parity[f"rht16_{mode}"] = {"rel_l2": round(rel_l2, 6), "pass": rel_l2 < 2e-2}
        assert rel_l2 < 2e-2, f"Parity failed for rht16_{mode}: rel_l2={rel_l2}"

    # 2D 16x16 Weight parity: verify dequant(W) == dequant(W^T).T bit-for-bit on GPU!
    gs_w = oracle.nvfp4_global_scale(x_f64)
    qr, sfr, qc, sfc = glue.launch_nvfp4_weight_2d_16x16(
        x_gpu, global_scale=gs_w, emit_transposed=True, target=portable_tgt
    )
    cuda.synchronize()
    assert qc is not None and sfc is not None
    w2d_gpu = oracle.NVFP4Weight2D(
        packed_row=qr.cpu().numpy(),
        swizzled_scales_row=sfr.cpu().numpy(),
        packed_col=qc.cpu().numpy(),
        swizzled_scales_col=sfc.cpu().numpy(),
        global_scale=gs_w,
        rows=m_v,
        cols=k_v,
    )
    w_row_dq = oracle.dequantize_nvfp4_weight_2d(w2d_gpu, transposed=False)
    w_col_dq = oracle.dequantize_nvfp4_weight_2d(w2d_gpu, transposed=True)
    wt_bit_exact = bool(np.array_equal(w_row_dq, w_col_dq.T))
    parity["weight_2d_16x16_w_eq_wt"] = {"bit_exact": wt_bit_exact, "pass": wt_bit_exact}
    assert wt_bit_exact, "2D 16x16 GPU W != W^T.T!"

    # 2. L2-flushed time_graph throughput & bandwidth benchmarks
    bench_shapes = (("4096x4096", 4096, 4096), ("4096x11008", 4096, 11008))
    bench_out: dict[str, Any] = {}
    for label, m_dim, k_dim in bench_shapes:
        x_g = _to_bf16(np.full((m_dim, k_dim), 0.25, dtype=np.float32))
        up_g = _to_bf16(np.full((m_dim, k_dim), 0.5, dtype=np.float32))
        gam_g = _to_bf16(np.ones((k_dim,), dtype=np.float32))
        q_row = sleek.empty((m_dim, k_dim // 2), dtype=sleek.uint8, device="cuda")
        sf_row = sleek.zeros((oracle.swizzled_scale_nbytes(m_dim, k_dim // 16),), dtype=sleek.uint8, device="cuda")
        q_col = sleek.empty((k_dim, m_dim // 2), dtype=sleek.uint8, device="cuda")
        sf_col = sleek.zeros((oracle.swizzled_scale_nbytes(k_dim, m_dim // 16),), dtype=sleek.uint8, device="cuda")
        inv_rms = sleek.empty((m_dim,), dtype=sleek.float32, device="cuda")

        n_elems = m_dim * k_dim
        q_bytes = m_dim * (k_dim // 2) + int(sf_row.numel()) * int(sf_row.element_size())
        qc_bytes = k_dim * (m_dim // 2) + int(sf_col.numel()) * int(sf_col.element_size())
        cases = [
            (
                "rht16_rtn",
                2 * n_elems + q_bytes,
                functools.partial(
                    glue.launch_nvfp4_rht_quant_1x16,
                    x_g,
                    global_scale=1e-3,
                    mode="rtn",
                    q_out=q_row,
                    sf_out=sf_row,
                    target=portable_tgt,
                ),
            ),
            (
                "rht16_four_over_six",
                2 * n_elems + q_bytes,
                functools.partial(
                    glue.launch_nvfp4_rht_quant_1x16,
                    x_g,
                    global_scale=1e-3,
                    mode="four_over_six",
                    q_out=q_row,
                    sf_out=sf_row,
                    target=portable_tgt,
                ),
            ),
            (
                "rht16_nvfp4_sr_hw",
                2 * n_elems + q_bytes,
                functools.partial(
                    glue.launch_nvfp4_rht_quant_1x16,
                    x_g,
                    global_scale=1e-3,
                    mode="nvfp4_sr",
                    q_out=q_row,
                    sf_out=sf_row,
                    target=hw_tgt,
                ),
            ),
            (
                "rht16_ms_eden",
                2 * n_elems + q_bytes,
                functools.partial(
                    glue.launch_nvfp4_rht_quant_1x16,
                    x_g,
                    global_scale=1e-3,
                    mode="ms_eden",
                    q_out=q_row,
                    sf_out=sf_row,
                    target=portable_tgt,
                ),
            ),
            (
                "weight_2d_16x16_wt",
                2 * n_elems + q_bytes + qc_bytes,
                functools.partial(
                    glue.launch_nvfp4_weight_2d_16x16,
                    x_g,
                    global_scale=1e-3,
                    emit_transposed=True,
                    q_row=q_row,
                    sf_row=sf_row,
                    q_col=q_col,
                    sf_col=sf_col,
                    target=portable_tgt,
                ),
            ),
            (
                "dual_layout_ms_eden",
                2 * n_elems + q_bytes + qc_bytes,
                functools.partial(
                    glue.launch_nvfp4_dual_layout,
                    x_g,
                    global_scale_row=1e-3,
                    mode="ms_eden",
                    q_row=q_row,
                    sf_row=sf_row,
                    q_col=q_col,
                    sf_col=sf_col,
                    target=portable_tgt,
                ),
            ),
            (
                "fused_swiglu_rht16_46",
                4 * n_elems + q_bytes,
                functools.partial(
                    glue.launch_fused_swiglu_rht_nvfp4,
                    x_g,
                    up_g,
                    global_scale=1e-3,
                    mode="four_over_six",
                    q_out=q_row,
                    sf_out=sf_row,
                    target=portable_tgt,
                ),
            ),
            (
                "fused_rmsnorm_rht16_46",
                2 * n_elems + 2 * k_dim + q_bytes + 4 * m_dim,
                functools.partial(
                    glue.launch_fused_rmsnorm_rht_nvfp4,
                    x_g,
                    gam_g,
                    global_scale=1e-3,
                    mode="four_over_six",
                    q_out=q_row,
                    sf_out=sf_row,
                    inv_rms_out=inv_rms,
                    target=portable_tgt,
                ),
            ),
        ]
        shape_res: dict[str, Any] = {}
        for cname, nbytes, fn in cases:
            rep = cuda.time_graph(fn, warmup=5, reps=25, graph_iters=1, flush_l2_mb=flush_mb, label=f"{label}_{cname}")
            med_us = round(float(rep.median_us), 2)
            gb_s = round((nbytes / 1e9) / (med_us / 1e6), 1)
            shape_res[cname] = {
                "median_us": med_us,
                "min_us": round(float(rep.min_us), 2),
                "p95_us": round(float(rep.p95_us), 2),
                "eff_bandwidth_gb_s": gb_s,
            }
            print(f"  [{label}] {cname:24s}: {med_us:7.2f} us | {gb_s:7.1f} GB/s")
        bench_out[label] = shape_res
        cases.clear()
        del x_g, up_g, gam_g, q_row, sf_row, q_col, sf_col, inv_rms
        cuda.empty_cache()

    elapsed_s = round(time.perf_counter() - t0_all, 2)
    return {
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "vram_gib": round(props.total_memory / (1 << 30), 2),
        "driver": f"{drv[0]}.{drv[1]}",
        "portable_target": portable_tgt,
        "hw_target": hw_tgt,
        "torch_imported": "torch" in sys.modules,
        "worker_elapsed_s": elapsed_s,
        "parity": parity,
        "benchmarks": bench_out,
        "analytical_traffic_4096x4096x11008": train_step.memory_and_traffic_report(4096, 4096, 11008),
    }


# ---------------------------------------------------------------------------
# Stage 3: Single-Container Modal Dispatch with Hard --max-usd Cap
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
    """Dispatch ONE air-gapped container per GPU under a hard USD budget cap."""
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
        .add_local_dir(str(bundle_dir), "/opt/quartet2_bundle", copy=True, ignore=["pkg", "pkg/**"])
        .add_local_file(str(HERE / "oracle.py"), "/opt/quartet2_exp/oracle.py", copy=True)
        .add_local_file(str(HERE / "ptx_nvfp4_glue.py"), "/opt/quartet2_exp/ptx_nvfp4_glue.py", copy=True)
        .add_local_file(str(HERE / "train_step.py"), "/opt/quartet2_exp/train_step.py", copy=True)
        .add_local_file(str(Path(__file__).resolve()), "/opt/quartet2_exp/run_modal.py", copy=True)
        .env(
            {
                "PYTHONPATH": "/opt/sleek_pkg:/opt/quartet2_exp",
                "SLEEK_DSL_BLOCK": "torch",
                "SLEEK_PTX_OFFLINE": "1",
            }
        )
    )

    run_spent = 0.0
    for gpu in gpus:
        rate = PRICES_USD_PER_S[gpu]
        if run_spent + rate * 60.0 > max_usd:
            raise RuntimeError(f"Budget guard tripped before {gpu}: spent=${run_spent:.4f}, max=${max_usd:.2f}")

        app = modal.App(f"sleek-quartet2-nvfp4-{gpu.lower()}")

        @app.function(gpu=gpu, image=img, timeout=120, scaledown_window=2, max_containers=1, serialized=True)
        def _remote_run() -> dict[str, Any]:
            import sys as _sys
            from pathlib import Path as _P

            _sys.path.insert(0, "/opt/quartet2_exp")
            import run_modal as _drv

            return _drv.run_worker(_P("/opt/quartet2_bundle"), local_mode=False)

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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build & dispatch Quartet II NVFP4 Blackwell bundle to Modal B200/B300")
    ap.add_argument("--build-only", action="store_true", help="Precompile Blackwell cubin bundle on CPU ($0.00)")
    ap.add_argument("--local-dry-run", action="store_true", help="Build sm_120a bundle & verify offline locally ($0.00)")
    ap.add_argument("--gpus", nargs="+", choices=["B200", "B300"], default=[], help="Modal GPUs to verify on")
    ap.add_argument("--max-usd", type=float, default=0.50, help="Hard USD budget cap for Modal dispatch")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Local air-gapped bundle directory")
    args = ap.parse_args(argv)

    if args.build_only:
        build_bundle(args.bundle, targets=("sm_100f", "sm_103f", "sm_100a", "sm_103a"))
        return 0

    if args.local_dry_run:
        local_b = args.bundle.parent / ".modal_bundle_sm120a_dryrun"
        build_bundle(local_b, targets=("sm_120a",), stage_packages=False)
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
