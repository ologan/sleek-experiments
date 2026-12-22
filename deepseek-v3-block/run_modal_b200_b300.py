#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Air-gapped portable `sm_100f` Modal B200 & B300 runner for the DeepSeek-V3/R1 Blackwell Block.

Three-stage clean-room workflow (100% PyTorch-free, zero remote compilation, zero `ptxas` on Modal):
  1. ``--build-only`` (local CPU, $0.00): precompiles ALL pure-PTX 8.8 cubins for portable ``sm_100f``
     (all 8 ``deepseek_v3_block`` helpers + ``sleek.mla`` + ``sleek.blockwise_fp8`` warp_mma &
     2-CTA ``tcgen05`` ``ab_stages in {4, 6}`` + ``sleek._attn_fp8`` ``kv_stages=2`` default!) into
     ``SLEEK_PTX_CUBIN_CACHE``, enforcing strict ``0 B`` local-memory stack spills and ``fence_lint``.
  2. ``--local-dry-run`` (local RTX 5070 Ti, $0.00): builds the exact same bundle for ``sm_120a`` and
     executes ``run_worker`` with ``SLEEK_PTX_OFFLINE=1`` and cleared caches to prove 100% cache hit
     before spending a cent on Modal.
  3. ``--run --gpus B200 B300 --max-usd 0.35``: dispatches ONE bare container per GPU
     (``nvidia/cuda:13.5.1-base-ubuntu24.04``, ``scaledown_window=2``, ``max_containers=1``) running
     with ``SLEEK_PTX_OFFLINE=1``, ``SLEEK_DSL_BLOCK=torch``, ``SLEEK_TARGET=sm_100f``:
       - Full-block float64 oracle parity (``mini``, ``B=4, 16``), 0-bit determinism
       - Single-``CUDAGraph`` 0-bit parity + 5x in-place ``kv_lens`` mutation + 0 allocs
       - Cross-card ``B200 == B300`` SHA-256 digest match verification
       - Full ``v3_layer`` decode sweep (``B in {1, 8, 32}``, ``L in {512, 2048}``) + ``ab_stages=4`` vs ``6``
       - FP8 ``E4M3`` FA4 prefill (``4x32x4096x128``, ``bf16_diagonal_band=True``, ``kv_stages=2``)
     Saves ``results_modal_b200.json``, ``results_modal_b300.json``, and ``.modal_budget.jsonl``.

Usage:
  # Stage 1 (free, CPU-only, under sleek-dev):
  SLEEK_DSL_BLOCK=torch python run_modal_b200_b300.py --build-only

  # Stage 2 (free, local RTX 5070 Ti offline smoke, under sleek-dev):
  SLEEK_DSL_BLOCK=torch python run_modal_b200_b300.py --local-dry-run

  # Stage 3 (paid, hard $0.35 cap, under sleek-remote or any env with modal):
  python run_modal_b200_b300.py --run --gpus B200 B300 --max-usd 0.35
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


# ---------------------------------------------------------------------------
# Stage 1: CPU Precompile Portable Cubin Bundle ($0.00)
# ---------------------------------------------------------------------------


def build_bundle(bundle_dir: Path, *, target: str = "sm_100f") -> dict[str, Any]:
    """Precompile ALL pure-PTX cubins for ``target`` into ``bundle_dir/cubins`` on CPU ($0.00)."""
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    cubin_dir = bundle_dir / "cubins"
    cubin_dir.mkdir(parents=True, exist_ok=True)

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(cubin_dir)
    os.environ.pop("SLEEK_PTX_OFFLINE", None)

    import sleek._native as _native_mod
    import sleek.ptx as _ptx_rt
    import sleek_ptx as _sleek_ptx_mod
    from deepseek_v3_block import compile_helper_kernels
    from sleek._attn_fp8 import fp8_attn_sm12x_ptx, fp8_attn_tcgen05_ptx
    from sleek.blockwise_fp8 import (
        fp8_blockwise_gemm_ptx,
        fp8_blockwise_tcgen05_ptx,
        quantize_fp8_1x128_ptx,
        quantize_fp8_128x128_ptx,
    )
    from sleek.mla import mla_paged_decode_ptx, mla_write_latent_ptx
    from sleek.ptx import compile_ptx_to_cubin

    compiled_log: list[dict[str, Any]] = []

    def _compile_one(name: str, ptx: str, *, lint: bool = True) -> None:
        reports = _sleek_ptx_mod.lint_text(ptx)
        verdict = _sleek_ptx_mod.verdict(reports)
        cubin, st = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=lint)
        assert int(st.get("stack_bytes", 0)) == 0, (name, target, st)
        assert int(st.get("spill_stores", 0)) == 0 and int(st.get("spill_loads", 0)) == 0, (name, target, st)
        rec = {
            "name": name,
            "target": target,
            "regs": int(st.get("regs", 0)),
            "stack_bytes": 0,
            "smem_bytes": int(st.get("smem_bytes", 0)),
            "cubin_bytes": len(cubin),
            "fence_lint": verdict,
        }
        compiled_log.append(rec)
        print(
            f"  [CPU PREFLIGHT] {name:44s} ({target}): regs={rec['regs']:3d} "
            f"stack=0B smem={rec['smem_bytes']:6d}B lint={verdict}"
        )

    # 1. All 8 deepseek_v3_block helper kernels (mini + v3_layer MLA append shapes)
    for rec in compile_helper_kernels(target, mla_shapes=((128, 32, 16), (512, 64, 16))):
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
        print(
            f"  [CPU PREFLIGHT] {('helper/' + rec['name']):44s} ({target}): regs={rec['regs']:3d} "
            f"stack=0B smem={rec['smem_bytes']:6d}B lint={rec['fence_lint_verdict']}"
        )

    # 2. sleek.mla (decode + write_latent for mini & v3_layer)
    for dl, dr, bs in ((128, 32, 16), (512, 64, 16)):
        _compile_one(
            f"mla/decode_dl{dl}_dr{dr}_bs{bs}",
            mla_paged_decode_ptx(target, d_latent=dl, d_rope=dr, block_size=bs, has_softcap=False),
        )
        _compile_one(
            f"mla/write_dl{dl}_dr{dr}_bs{bs}",
            mla_write_latent_ptx(target, d_latent=dl, d_rope=dr, block_size=bs),
        )

    # 3. sleek.blockwise_fp8 (quantizers + warp_mma + tcgen05 ab_stages=4 & 6)
    _compile_one("fp8/quant_1x128_bf16", quantize_fp8_1x128_ptx(target, in_dtype="bfloat16"))
    _compile_one("fp8/quant_128x128_bf16", quantize_fp8_128x128_ptx(target, in_dtype="bfloat16"))
    _compile_one("fp8/quant_128x128_f32", quantize_fp8_128x128_ptx(target, in_dtype="float32"))
    _compile_one("fp8/warp_mma_dense_bf16", fp8_blockwise_gemm_ptx(target, out_dtype="bfloat16", grouped=False))
    _compile_one("fp8/warp_mma_grouped_bf16", fp8_blockwise_gemm_ptx(target, out_dtype="bfloat16", grouped=True))

    if target.startswith(("sm_100", "sm_103")):
        for grouped in (False, True):
            gtag = "grouped" if grouped else "dense"
            for st_ab in (4, 6):
                _compile_one(
                    f"fp8/tcgen05_{gtag}_ab{st_ab}_acc4_bf16",
                    fp8_blockwise_tcgen05_ptx(
                        target, out_dtype="bfloat16", grouped=grouped, stages=st_ab, acc_stages=4
                    ),
                )

    # 4. sleek._attn_fp8 (kv_stages=2 default on sm_100f/sm_103f; sm12x warp-MMA on sm_120a)
    if target.startswith(("sm_100", "sm_103")):
        for diag in (True, False):
            dtag = "bf16diag" if diag else "fp8only"
            _compile_one(
                f"attn_fp8/tcgen05_d128_kv2_perblk_{dtag}",
                fp8_attn_tcgen05_ptx(
                    target,
                    head_dim=128,
                    causal=True,
                    batched=True,
                    kv_stages=2,
                    v_scale_granularity="per_block",
                    bf16_diagonal_band=diag,
                ),
            )
    elif target.startswith("sm_12"):
        for diag in (True, False):
            dtag = "bf16diag" if diag else "fp8only"
            _compile_one(
                f"attn_fp8/sm12x_d128_perblk_{dtag}",
                fp8_attn_sm12x_ptx(
                    target,
                    head_dim=128,
                    causal=True,
                    batched=True,
                    v_scale_granularity="per_block",
                    bf16_diagonal_band=diag,
                ),
            )

    # Stage clean dereferenced copy of sleek + compiled _native*.so + sleek_ptx (no editable symlinks)
    pkg_stage = bundle_dir / "pkg"
    if pkg_stage.exists():
        shutil.rmtree(pkg_stage)
    sleek_src = Path(_ptx_rt.__file__).resolve().parent
    shutil.copytree(
        sleek_src,
        pkg_stage / "sleek",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_dev"),
    )
    native_so = Path(_native_mod.__file__).resolve()
    shutil.copy2(native_so, pkg_stage / "sleek" / native_so.name)
    ptx_src = Path(_sleek_ptx_mod.__file__).resolve().parent
    shutil.copytree(
        ptx_src,
        pkg_stage / "sleek_ptx",
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    cubin_files = sorted(cubin_dir.glob("*.cubin"))
    total_cubin_bytes = sum(p.stat().st_size for p in cubin_files)
    meta = {
        "target": target,
        "pkg_stage_dir": str(pkg_stage),
        "native_so": native_so.name,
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
# Stage 2: Bare GPU Worker (Zero Remote Compile, SLEEK_PTX_OFFLINE=1)
# ---------------------------------------------------------------------------


def run_worker(bundle_dir: Path, *, local_mode: bool = False) -> dict[str, Any]:
    """Run full verification + v3_layer & FP8 FA4 prefill benchmarks strictly from offline cubin cache."""
    meta = json.loads((bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))
    eff_target = str(meta["target"])

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(bundle_dir / "cubins")
    os.environ["SLEEK_PTX_OFFLINE"] = "1"
    os.environ["SLEEK_TARGET"] = eff_target

    from bench_deepseek_v3_block import (
        _setup_paged_cache,
        _sha256_bf16,
        benchmark_v3_layer,
        verify_accuracy_and_graph,
    )
    from deepseek_v3_block import (
        DeepSeekV3Block,
        DeepSeekV3BlockConfig,
        _from_cuda_bf16,
        _to_cuda_bf16,
    )
    from sleek.mla import MLACache

    import sleek
    from sleek import cuda

    t0_all = time.perf_counter()
    props = cuda.get_device_properties()
    drv = cuda.driver_version()
    flush_mb = 64 if local_mode else 128

    print(
        f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.total_memory / (1 << 30):.1f} GiB, "
        f"driver {drv[0]}.{drv[1]}) | target={eff_target} | SLEEK_PTX_OFFLINE=1 | zero-PyTorch"
    )

    # 1. Float64 oracle accuracy + 0-bit determinism + CUDAGraph parity + FP8 causal isolation
    verify = verify_accuracy_and_graph(target=eff_target)

    # 2. Extra 5-step in-place kv_lens mutation CUDAGraph 0-bit eager parity & digest (cross-card B200 == B300 proof!)
    cfg_mini = DeepSeekV3BlockConfig.mini()
    block_mini = DeepSeekV3Block.from_random(cfg_mini, seed=99, target=eff_target)
    cache_m, pt_m, lens_m, _, _, _, lens_m_np = _setup_paged_cache(
        cfg_mini, 4, 32, extra_blocks=2, seed=31, populate_prefix=True
    )
    cache_e = MLACache.allocate(
        num_blocks=cache_m.num_blocks,
        block_size=cfg_mini.block_size,
        d_latent=cfg_mini.kv_lora_rank,
        d_rope=cfg_mini.qk_rope_head_dim,
    )
    cache_e.ckv_cache.copy_(cache_m.ckv_cache)
    cache_e.kpe_cache.copy_(cache_m.kpe_cache)
    lens_e = sleek.from_numpy(lens_m_np.copy()).to("cuda")
    rng_m = np.random.default_rng(123)
    x_m = _to_cuda_bf16(rng_m.normal(0.0, 0.8, size=(4, cfg_mini.hidden_size)).astype(np.float32))
    g_m, out_m, replay_m = block_mini.capture_decode_graph(x_m, cache_m, pt_m, lens_m, target=eff_target)
    # Sync step-0 write in mirror cache so steps 1..5 start from identical cache contents
    eager_0 = block_mini.forward_decode(x_m, cache_e, pt_m, lens_e, target=eff_target)
    cuda.synchronize()
    assert np.all(np.isfinite(_from_cuda_bf16(eager_0)))
    for step in range(1, 6):
        x_m.copy_(_to_cuda_bf16(rng_m.normal(0.0, 0.8, size=(4, cfg_mini.hidden_size)).astype(np.float32)))
        lens_step = sleek.from_numpy((lens_m_np + step).astype(np.int32)).to("cuda")
        lens_m.copy_(lens_step)
        lens_e.copy_(lens_step)
        cuda.synchronize()
        alloc_pre = cuda.memory_allocated()
        replay_m()
        cuda.synchronize()
        alloc_post = cuda.memory_allocated()
        assert alloc_post == alloc_pre, f"CUDAGraph replay step {step} allocated {alloc_post - alloc_pre} B"
        graph_bits = out_m.view(sleek.uint16).cpu().numpy().copy()
        assert np.all(np.isfinite(_from_cuda_bf16(out_m))), f"Non-finite graph output at step {step}"
        eager_out = block_mini.forward_decode(x_m, cache_e, pt_m, lens_e, target=eff_target)
        cuda.synchronize()
        eager_bits = eager_out.view(sleek.uint16).cpu().numpy().copy()
        assert np.array_equal(graph_bits, eager_bits), f"CUDAGraph 0-bit parity mismatch at mutated step {step}"
    step5_sha = _sha256_bf16(out_m)
    g_m.reset()
    verify["cudagraph_5step_inplace_kv_lens"] = {
        "pass": True,
        "eager_0bit_parity_all_5_steps": True,
        "alloc_bytes": 0,
        "step5_sha256": step5_sha,
    }
    print(f"  [VERIFY CUDAGraph 5x in-place kv_lens] PASS | 0 allocs | 5/5 0-bit eager parity | step5={step5_sha[:16]}...")

    # 3. Full v3_layer decode sweep + FP8 FA4 prefill (default ab_stages=6 on sm_100f)
    bench_default = benchmark_v3_layer(target=eff_target, flush_l2_mb=flush_mb, ab_stages=None)

    # 4. On sm_100f/sm_103f datacenter, compare tcgen05 ab_stages=4 vs 6 on:
    #    - B=32, L=2048 (grouped MoE uses 2-CTA tcgen05, M_moe=128)
    #    - B=64, L=512  (BOTH dense GEMMs M=64 AND grouped MoE M_moe=256 use 2-CTA tcgen05!)
    ab_stages_cmp: dict[str, Any] | None = None
    if eff_target.startswith(("sm_100", "sm_103")):
        cfg_v3 = DeepSeekV3BlockConfig.v3_layer()
        blk_v3 = DeepSeekV3Block.from_random(cfg_v3, seed=2026, target=eff_target)
        ab_stages_cmp = {}
        for B_cmp, L_cmp in ((32, 2048), (64, 512)):
            x_c = _to_cuda_bf16(
                np.random.default_rng(909 + B_cmp).normal(0.0, 0.8, size=(B_cmp, cfg_v3.hidden_size)).astype(np.float32)
            )
            cache_c, pt_c, lens_c, _, _, _, _ = _setup_paged_cache(
                cfg_v3, B_cmp, L_cmp, extra_blocks=1, seed=2180 + B_cmp, populate_prefix=False
            )
            out_c = sleek.empty((B_cmp, cfg_v3.hidden_size), dtype=sleek.bfloat16, device="cuda")
            pt_res: dict[str, Any] = {}
            for st_ab in (4, 6):
                def _run_ab(
                    _s: int = st_ab,
                    _x: Any = x_c,
                    _c: Any = cache_c,
                    _pt: Any = pt_c,
                    _ln: Any = lens_c,
                    _o: Any = out_c,
                ) -> None:
                    blk_v3.forward_decode(_x, _c, _pt, _ln, out=_o, target=eff_target, ab_stages=_s)

                rep = cuda.time_graph(
                    _run_ab,
                    warmup=4,
                    reps=25,
                    graph_iters=1,
                    flush_l2_mb=flush_mb,
                    label=f"v3_b{B_cmp}_l{L_cmp}_ab{st_ab}",
                )
                pt_res[f"ab_stages_{st_ab}"] = {
                    "median_us": round(float(rep.median_us), 2),
                    "min_us": round(float(rep.min_us), 2),
                }
                print(f"  [tcgen05 ab_stages={st_ab} B={B_cmp:2d} L={L_cmp:4d}] gpu_l2f={rep.median_us:.2f}us")
            ab_stages_cmp[f"b{B_cmp}_l{L_cmp}"] = pt_res
            del cache_c, pt_c, lens_c, x_c, out_c
            cuda.empty_cache()
        del blk_v3
        cuda.empty_cache()

    digests = {
        "mini_b4_l64": verify["mini_b4_l64"]["sha256"],
        "mini_b16_l64": verify["mini_b16_l64"]["sha256"],
        "cudagraph_step5": step5_sha,
        "fp8_fa4_prefill": verify["fp8_fa4_prefill_causal_isolation"]["sha256"],
    }
    combined_sha = hashlib.sha256(json.dumps(digests, sort_keys=True).encode("utf-8")).hexdigest()
    digests["combined_sha256"] = combined_sha

    elapsed_s = round(time.perf_counter() - t0_all, 2)
    return {
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "vram_gib": round(props.total_memory / (1 << 30), 2),
        "driver": f"{drv[0]}.{drv[1]}",
        "target": eff_target,
        "offline_cache_only": True,
        "torch_imported": "torch" in sys.modules,
        "worker_elapsed_s": elapsed_s,
        "digests": digests,
        "verification": verify,
        "benchmark": bench_default,
        "tcgen05_ab_stages_comparison": ab_stages_cmp,
    }


# ---------------------------------------------------------------------------
# Stage 3: Modal Dispatch w/ Hard USD Cap & Cross-Card Digest Verification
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
        raise ValueError(
            f"Refusing to dispatch non-datacenter bundle target={meta.get('target')!r} to Modal B200/B300; "
            f"re-run --build-only"
        )
    pkg_stage_dir = Path(meta["pkg_stage_dir"])
    if not (pkg_stage_dir / "sleek").is_dir():
        raise FileNotFoundError(f"Staged sleek package dir not found: {pkg_stage_dir}")

    img = (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.14")
        .pip_install("numpy>=2.0,<3")
        .add_local_dir(str(pkg_stage_dir), "/opt/sleek_pkg", copy=True)
        .add_local_dir(str(bundle_dir), "/opt/ds_bundle", copy=True, ignore=["pkg", "pkg/**"])
        .add_local_file(str(HERE / "deepseek_v3_block.py"), "/opt/ds_exp/deepseek_v3_block.py", copy=True)
        .add_local_file(str(HERE / "bench_deepseek_v3_block.py"), "/opt/ds_exp/bench_deepseek_v3_block.py", copy=True)
        .add_local_file(str(Path(__file__).resolve()), "/opt/ds_exp/run_modal_b200_b300.py", copy=True)
        .env(
            {
                "PYTHONPATH": "/opt/sleek_pkg:/opt/ds_exp",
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
                f"max=${max_usd:.2f} (eff_timeout={eff_timeout}s < 30s)"
            )

        app = modal.App(f"sleek-deepseek-v3-block-{gpu.lower()}")

        @app.function(gpu=gpu, image=img, timeout=eff_timeout, scaledown_window=2, max_containers=1, serialized=True)
        def _remote_run() -> dict[str, Any]:
            import sys as _sys
            from pathlib import Path as _P

            _sys.path.insert(0, "/opt/ds_exp")
            import run_modal_b200_b300 as _drv

            return _drv.run_worker(_P("/opt/ds_bundle"), local_mode=False)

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
            out_path = HERE / f"results_modal_{gpu.lower()}.json"
            out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {gpu} results -> {out_path}")

    if "B200" in results_by_gpu and "B300" in results_by_gpu:
        d_b200 = results_by_gpu["B200"]["digests"]
        d_b300 = results_by_gpu["B300"]["digests"]
        match = d_b200 == d_b300
        print(f"[CROSS-CARD B200 == B300 SHA-256 PARITY] match={match} combined={d_b200['combined_sha256'][:24]}...")
        assert match, f"B200 vs B300 digest mismatch:\n  B200={d_b200}\n  B300={d_b300}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build & dispatch portable sm_100f DeepSeek-V3/R1 Block bundle to Modal B200/B300"
    )
    ap.add_argument("--build-only", action="store_true", help="Precompile portable sm_100f bundle on CPU ($0.00)")
    ap.add_argument("--local-dry-run", action="store_true", help="Build sm_120a bundle & run offline on local GPU ($0.00)")
    ap.add_argument("--run", action="store_true", help="Execute paid Modal dispatch for --gpus")
    ap.add_argument("--gpus", nargs="+", choices=["B200", "B300"], default=["B200", "B300"], help="Modal GPUs")
    ap.add_argument("--max-usd", type=float, default=0.35, help="Hard USD budget cap for Modal dispatch")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Local bundle directory")
    args = ap.parse_args()

    if args.build_only:
        build_bundle(args.bundle, target="sm_100f")
        return 0

    if args.local_dry_run:
        import sleek.ptx as _ptx_rt

        local_b = args.bundle.parent / ".modal_bundle_sm120a_dryrun"
        build_bundle(local_b, target="sm_120a")
        # Clear in-memory caches to prove 100% disk-cache hit under SLEEK_PTX_OFFLINE=1
        _ptx_rt._CUBIN_MEM_CACHE.clear()
        _ptx_rt._NATIVE_KERNEL_CACHE.clear()
        res = run_worker(local_b, local_mode=True)
        print(
            f"LOCAL OFFLINE DRY RUN PASS: {res['gpu']} ({res['worker_elapsed_s']}s) | "
            f"combined_sha256={res['digests']['combined_sha256'][:16]}..."
        )
        return 0

    if args.run:
        dispatch_modal(args.gpus, args.bundle, max_usd=float(args.max_usd))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
