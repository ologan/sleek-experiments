#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark & Verification Harness: Single-Launch Persistent Megakernel vs Multi-Kernel CUDAGraph+PDL.

Strictly zero-PyTorch (``SLEEK_DSL_BLOCK=torch`` clean), built on public ``sleek.*`` APIs only.

Modes:
  - ``--preflight-only`` (CPU, $0.00): runs ``SmTaskGraph.verify()`` (acyclicity, event conservation,
    memory-disjointness, Peled-POR) + compiles and audits all pure-PTX 8.8 kernels across
    ``sm_120a``, ``sm_100f``, and ``sm_103f`` (``0 B`` stack spills, ``sleek_ptx`` ``fence_lint``,
    PDL ordering, and ``.gpu`` acquire/release pairing).
  - Live GPU mode (RTX 5070 Ti / B200 / B300): verifies ``float64`` oracle parity, 0-bit
    determinism, 0-bit parity between Persistent Megakernel and Multi-Kernel ``CUDAGraph``+PDL,
    and measures latency (``us``) + effective HBM bandwidth (``GB/s``) across Eager Multi-Kernel,
    Multi-Kernel ``CUDAGraph``+PDL, and Single-Launch Persistent Megakernel (1-node ``CUDAGraph``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sleek
from sleek import cuda

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from oracle import (  # noqa: E402
    make_random_decode_inputs,
    make_random_weights,
    reference_decode_f64,
    rel_l2_error,
)
from ptx_megakernel import (  # noqa: E402
    BLACKWELL_TARGETS,
    DecodedWeightsGPU,
    MegakernelRunner,
    MultiKernelPdlRunner,
    from_cuda_bf16,
    preflight_compile_all,
    to_cuda_bf16,
)
from task_graph import DecodeModelConfig, build_decode_task_graph  # noqa: E402

PRESETS: dict[str, DecodeModelConfig] = {
    "tiny": DecodeModelConfig.tiny(num_layers=4),
    "smollm": DecodeModelConfig.smollm_135m_scale(num_layers=8),
    "llama1b": DecodeModelConfig.llama_1b_scale(num_layers=16),
}


def _sha256_bf16(t: sleek.Tensor) -> str:
    return hashlib.sha256(t.view(sleek.uint16).cpu().numpy().tobytes()).hexdigest()


def _time_eager_us(fn: Any, *, warmup: int = 5, reps: int = 30) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    cuda.synchronize()
    samples: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e6)
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "median_us": round(float(np.median(arr)), 2),
        "min_us": round(float(np.min(arr)), 2),
        "p95_us": round(float(np.percentile(arr, 95)), 2),
    }


def run_cpu_preflight(
    presets: tuple[str, ...] = ("tiny", "smollm", "llama1b"),
    targets: tuple[str, ...] = BLACKWELL_TARGETS,
) -> dict[str, Any]:
    """Run $0.00 CPU static verification (Peled-POR + PTX 8.8 0 B spill + fence_lint + acq/rel audit)."""
    ptx_stats = preflight_compile_all(targets=targets)
    graph_stats: dict[str, Any] = {}
    sm_map = {"tiny": 8, "smollm": 32, "llama1b": 64}
    for name in presets:
        cfg = PRESETS[name]
        nsms = sm_map.get(name, 16)
        compiled = build_decode_task_graph(cfg, num_sms=nsms).compile(verify=True)
        graph_stats[name] = compiled.summary()
    return {
        "torch_imported": "torch" in sys.modules,
        "targets": list(targets),
        "ptx_preflight": ptx_stats,
        "task_graphs": graph_stats,
    }


def run_live_benchmark(
    preset_name: str,
    *,
    num_sms: int | None = None,
    seq_pos: int = 31,
    warmup: int = 8,
    reps: int = 40,
    flush_l2_mb: int = 64,
    target: str | None = None,
    verify_oracle: bool = True,
) -> dict[str, Any]:
    """Verify accuracy + 0-bit parity and benchmark Single-Launch Megakernel vs Multi-Kernel CUDAGraph+PDL."""
    cfg = PRESETS[preset_name]
    props = cuda.get_device_properties()
    hw_sms = int(props.multi_processor_count)
    eff_sms = min(hw_sms, hw_sms if num_sms is None else int(num_sms))

    # Build & formally verify SM task graph before touching GPU execution
    graph = build_decode_task_graph(cfg, num_sms=eff_sms, insert_layer_barriers=True)
    compiled = graph.compile(verify=True, max_hardware_sms=hw_sms)

    # Generate BF16-rounded weights & inputs so CPU float64 oracle and GPU share identical inputs
    weights_np = make_random_weights(cfg, seed=42, quantize_bf16=True)
    inputs_np = make_random_decode_inputs(cfg, seq_pos=seq_pos, seed=17, quantize_bf16=True)

    weights_gpu = DecodedWeightsGPU.from_numpy_dict(cfg, weights_np)
    x_gpu = to_cuda_bf16(inputs_np["x_in"])
    k_mk = to_cuda_bf16(inputs_np["k_cache"])
    v_mk = to_cuda_bf16(inputs_np["v_cache"])
    k_base = to_cuda_bf16(inputs_np["k_cache"])
    v_base = to_cuda_bf16(inputs_np["v_cache"])

    mk_runner = MegakernelRunner(cfg, weights_gpu, num_sms=eff_sms, compiled_graph=compiled, target=target)
    base_runner = MultiKernelPdlRunner(cfg, weights_gpu, num_sms=eff_sms, target=target)

    # 1. Eager execution & 0-bit determinism check
    out_mk_1 = mk_runner.forward_decode(x_gpu, k_mk, v_mk, seq_pos=seq_pos)
    cuda.synchronize()
    sha_mk_1 = _sha256_bf16(out_mk_1)

    out_mk_2 = mk_runner.forward_decode(x_gpu, k_mk, v_mk, seq_pos=seq_pos)
    cuda.synchronize()
    sha_mk_2 = _sha256_bf16(out_mk_2)
    assert sha_mk_1 == sha_mk_2, f"Megakernel non-deterministic: {sha_mk_1} != {sha_mk_2}"

    out_base = base_runner.forward_decode(x_gpu, k_base, v_base, seq_pos=seq_pos, pdl=True)
    cuda.synchronize()
    sha_base = _sha256_bf16(out_base)

    got_mk = from_cuda_bf16(out_mk_1)
    got_base = from_cuda_bf16(out_base)
    parity_0bit = sha_mk_1 == sha_base
    mk_vs_base_l2 = rel_l2_error(got_mk, got_base)

    # 2. Optional float64 oracle check
    oracle_metrics: dict[str, Any] | None = None
    if verify_oracle:
        ref = reference_decode_f64(
            cfg,
            inputs_np["x_in"],
            weights_np,
            inputs_np["k_cache"],
            inputs_np["v_cache"],
            seq_pos=seq_pos,
            cos_table=inputs_np["cos_table"],
            sin_table=inputs_np["sin_table"],
        )
        mk_l2 = rel_l2_error(got_mk, ref["x_out"])
        mk_max_abs = float(np.max(np.abs(got_mk.astype(np.float64) - ref["x_out"])))
        assert mk_l2 < 0.03, f"Megakernel rel_l2 vs float64 oracle too high: {mk_l2:.5f}"
        oracle_metrics = {
            "rel_l2_vs_f64": round(mk_l2, 6),
            "max_abs_vs_f64": round(mk_max_abs, 5),
        }

    # 3. Capture 1-node Megakernel CUDAGraph & Multi-Kernel CUDAGraph+PDL
    g_mk, out_g_mk, replay_mk = mk_runner.capture_graph(x_gpu, k_mk, v_mk, seq_pos=seq_pos)
    alloc_pre = cuda.memory_allocated()
    out_g_mk.zero_()
    replay_mk()
    cuda.synchronize()
    alloc_post = cuda.memory_allocated()
    sha_g_mk = _sha256_bf16(out_g_mk)
    assert sha_g_mk == sha_mk_1, "1-node Megakernel CUDAGraph parity mismatch"
    assert alloc_post == alloc_pre, f"Megakernel replay allocated {alloc_post - alloc_pre} B"
    mk_graph_nodes = int(g_mk.nodes)
    g_mk.reset()

    g_base, out_g_base, replay_base, pdl_edges = base_runner.capture_graph(
        x_gpu, k_base, v_base, seq_pos=seq_pos, upgrade_pdl=True
    )
    out_g_base.zero_()
    replay_base()
    cuda.synchronize()
    sha_g_base = _sha256_bf16(out_g_base)
    assert sha_g_base == sha_base, "Multi-kernel CUDAGraph+PDL parity mismatch"
    base_graph_nodes = int(g_base.nodes)
    g_base.reset()

    # 4. Timed A/B/C comparison (L2-flushed CUDA-event graph timing + wall-clock eager)
    eager_base_us = _time_eager_us(
        lambda: base_runner.forward_decode(x_gpu, k_base, v_base, seq_pos=seq_pos, pdl=True),
        warmup=warmup,
        reps=reps,
    )
    eager_mk_us = _time_eager_us(
        lambda: mk_runner.forward_decode(x_gpu, k_mk, v_mk, seq_pos=seq_pos),
        warmup=warmup,
        reps=reps,
    )

    rep_mk = cuda.time_graph(
        lambda: mk_runner.forward_decode(x_gpu, k_mk, v_mk, seq_pos=seq_pos),
        warmup=warmup,
        reps=reps,
        graph_iters=1,
        flush_l2_mb=flush_l2_mb,
        label=f"megakernel_{preset_name}",
    )
    rep_base = cuda.time_graph(
        lambda: base_runner.forward_decode(x_gpu, k_base, v_base, seq_pos=seq_pos, pdl=True),
        warmup=warmup,
        reps=reps,
        graph_iters=1,
        flush_l2_mb=flush_l2_mb,
        label=f"multikernel_pdl_{preset_name}",
    )

    weight_bytes = cfg.total_weight_bytes_bf16()
    kv_read_bytes = cfg.num_layers * cfg.num_kv_heads * (seq_pos + 1) * cfg.head_dim * 2 * 2
    total_bytes = weight_bytes + kv_read_bytes
    mk_gbps = (total_bytes / 1e9) / (float(rep_mk.median_us) * 1e-6)
    base_gbps = (total_bytes / 1e9) / (float(rep_base.median_us) * 1e-6)

    return {
        "preset": preset_name,
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "device_sms": hw_sms,
        "grid_sms": eff_sms,
        "seq_pos": seq_pos,
        "torch_imported": "torch" in sys.modules,
        "task_graph": compiled.summary(),
        "verification": {
            "deterministic_0bit": True,
            "megakernel_vs_pdl_0bit_parity": parity_0bit,
            "megakernel_vs_pdl_rel_l2": round(mk_vs_base_l2, 6),
            "megakernel_sha256": sha_mk_1,
            "pdl_baseline_sha256": sha_base,
            "oracle": oracle_metrics,
        },
        "graph_structure": {
            "megakernel_graph_nodes": mk_graph_nodes,
            "multikernel_pdl_graph_nodes": base_graph_nodes,
            "multikernel_pdl_upgraded_edges": pdl_edges,
            "kernel_launch_reduction_x": round(float(base_graph_nodes) / max(1.0, float(mk_graph_nodes)), 2),
        },
        "timing": {
            "flush_l2_mb": flush_l2_mb,
            "eager_multikernel_pdl_us": eager_base_us,
            "eager_megakernel_us": eager_mk_us,
            "graph_megakernel_median_us": round(float(rep_mk.median_us), 2),
            "graph_megakernel_min_us": round(float(rep_mk.min_us), 2),
            "graph_multikernel_pdl_median_us": round(float(rep_base.median_us), 2),
            "graph_multikernel_pdl_min_us": round(float(rep_base.min_us), 2),
            "speedup_graph_vs_multikernel_pdl": round(
                float(rep_base.median_us) / max(float(rep_mk.median_us), 1e-6), 3
            ),
            "speedup_eager_vs_multikernel_pdl": round(
                float(eager_base_us["median_us"]) / max(float(eager_mk_us["median_us"]), 1e-6), 3
            ),
            "effective_bw_megakernel_gbps": round(mk_gbps, 2),
            "effective_bw_multikernel_pdl_gbps": round(base_gbps, 2),
            "streamed_bytes_per_step": total_bytes,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Single-Launch Persistent Megakernel vs Multi-Kernel CUDAGraph+PDL harness"
    )
    ap.add_argument("--preflight-only", action="store_true", help="CPU-only verification & PTX preflight ($0.00)")
    ap.add_argument("--preset", choices=tuple(PRESETS.keys()), default="smollm", help="Decode model preset")
    ap.add_argument("--num-sms", type=int, default=None, help="Persistent grid SM count (default: device SM count)")
    ap.add_argument("--seq-pos", type=int, default=31, help="Decode token index (kv_len = seq_pos + 1)")
    ap.add_argument("--reps", type=int, default=40, help="Benchmark repetitions")
    ap.add_argument("--flush-l2-mb", type=int, default=64, help="L2 cache flush size in MiB")
    ap.add_argument("--target", type=str, default=None, help="Override PTX target (e.g. sm_120a, sm_100f)")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    if args.preflight_only:
        res = run_cpu_preflight()
    else:
        res = run_live_benchmark(
            args.preset,
            num_sms=args.num_sms,
            seq_pos=args.seq_pos,
            reps=args.reps,
            flush_l2_mb=args.flush_l2_mb,
            target=args.target,
        )

    txt = json.dumps(res, indent=2)
    print(txt)
    if args.json_out is not None:
        args.json_out.write_text(txt + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
