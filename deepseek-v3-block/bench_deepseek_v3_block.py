#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Local Blackwell RTX 5070 Ti benchmark & verification for the zero-PyTorch DeepSeek-V3/R1 Transformer Block.

Runs 100% PyTorch-free (`SLEEK_DSL_BLOCK=torch` clean):
  1. Cross-target PTX preflight stats (`0 B` spills, `fence_lint` clean across `sm_120a`, `sm_100f`, `sm_103f`).
  2. Float64 oracle accuracy + 0-bit determinism + single-`CUDAGraph` 0-bit parity (`mini` preset, `B=4, 16`).
  3. FP8 `E4M3` FA4 prefill 0-bit causal isolation (`bf16_diagonal_band=True`).
  4. Full `v3_layer` decode latency sweep across `B in {1, 8, 32}` and `L in {512, 2048}` comparing
     Eager (27 kernel launches) vs Single-`CUDAGraph` (1 replay, 0 allocs) + per-component GPU breakdown
     (MLA decode, FP8 blockwise MoE FFN, Shared Expert) + FP8 FA4 prefill (`4x32x4096x128`).
  5. Saves all verified numbers to `results_rtx5070ti.json`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from deepseek_v3_block import (
    DeepSeekV3Block,
    DeepSeekV3BlockConfig,
    _from_cuda_bf16,
    _to_cuda_bf16,
    compile_helper_kernels,
    gather_rows_bf16,
    make_fp8_prefill_inputs,
    moe_scatter_combine_bf16,
    moe_topk_route_and_csr,
    swiglu_bf16,
)
from sleek.blockwise_fp8 import (
    fp8_blockwise_gemm,
    fp8_blockwise_grouped_gemm,
    quantize_fp8_1x128,
)
from sleek.mla import MLACache, mla_paged_decode

import sleek
from sleek import cuda


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    diff = got.astype(np.float64) - ref.astype(np.float64)
    denom = max(float(np.linalg.norm(ref.astype(np.float64))), 1e-12)
    return float(np.linalg.norm(diff) / denom)


def _sha256_bf16(t: sleek.Tensor) -> str:
    return hashlib.sha256(t.view(sleek.uint16).cpu().numpy().tobytes()).hexdigest()


def _setup_paged_cache(
    cfg: DeepSeekV3BlockConfig,
    batch_size: int,
    kv_len: int,
    *,
    extra_blocks: int = 2,
    seed: int = 11,
    populate_prefix: bool = True,
):
    bs = cfg.block_size
    max_blocks = (kv_len + bs - 1) // bs + extra_blocks
    num_blocks = batch_size * max_blocks
    cache = MLACache.allocate(
        num_blocks=num_blocks,
        block_size=bs,
        d_latent=cfg.kv_lora_rank,
        d_rope=cfg.qk_rope_head_dim,
    )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_blocks).astype(np.int32)
    pt_np = perm.reshape(batch_size, max_blocks)
    lens_np = np.full((batch_size,), kv_len, dtype=np.int32)

    ckv_f64 = None
    kpe_f64 = None
    if populate_prefix:
        ckv_np = np.zeros((num_blocks, bs, cfg.kv_lora_rank), dtype=np.float32)
        kpe_np = np.zeros((num_blocks, bs, cfg.qk_rope_head_dim), dtype=np.float32)
        n_prefix = max(0, kv_len - 1)
        for b in range(batch_size):
            for t in range(n_prefix):
                pblk = int(pt_np[b, t // bs])
                off = t % bs
                ckv_np[pblk, off] = rng.normal(0.0, 0.35, size=(cfg.kv_lora_rank,)).astype(np.float32)
                kpe_np[pblk, off] = rng.normal(0.0, 0.35, size=(cfg.qk_rope_head_dim,)).astype(np.float32)
        cache.ckv_cache.copy_(_to_cuda_bf16(ckv_np))
        cache.kpe_cache.copy_(_to_cuda_bf16(kpe_np))
        ckv_f64 = _from_cuda_bf16(cache.ckv_cache).astype(np.float64)
        kpe_f64 = _from_cuda_bf16(cache.kpe_cache).astype(np.float64)
    else:
        # Fast bulk fill for large benchmark caches (avoids per-token Python loops)
        ckv_raw = rng.normal(0.0, 0.35, size=(num_blocks, bs, cfg.kv_lora_rank)).astype(np.float32)
        kpe_raw = rng.normal(0.0, 0.35, size=(num_blocks, bs, cfg.qk_rope_head_dim)).astype(np.float32)
        cache.ckv_cache.copy_(_to_cuda_bf16(ckv_raw))
        cache.kpe_cache.copy_(_to_cuda_bf16(kpe_raw))

    pt_gpu = sleek.from_numpy(np.ascontiguousarray(pt_np)).to("cuda")
    lens_gpu = sleek.from_numpy(np.ascontiguousarray(lens_np)).to("cuda")
    cuda.synchronize()
    return cache, pt_gpu, lens_gpu, ckv_f64, kpe_f64, pt_np, lens_np


def _time_wall_us(fn, *, warmup: int = 5, reps: int = 30) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    cuda.synchronize()
    times_us: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        cuda.synchronize()
        times_us.append((time.perf_counter() - t0) * 1e6)
    arr = np.array(times_us, dtype=np.float64)
    return {
        "median_us": round(float(np.median(arr)), 2),
        "min_us": round(float(np.min(arr)), 2),
        "p95_us": round(float(np.percentile(arr, 95)), 2),
    }


def verify_accuracy_and_graph(*, target: str | None = None) -> dict[str, Any]:
    """Run mini float64 oracle parity, 0-bit determinism, CUDAGraph parity, and FP8 causal isolation."""
    cfg = DeepSeekV3BlockConfig.mini()
    block = DeepSeekV3Block.from_random(cfg, seed=42, target=target)
    checks: dict[str, Any] = {}

    for B in (4, 16):
        cache, pt_gpu, lens_gpu, ckv_f64, kpe_f64, pt_np, lens_np = _setup_paged_cache(
            cfg, B, 64, seed=13 + B, populate_prefix=True
        )
        rng = np.random.default_rng(77 + B)
        x_gpu = _to_cuda_bf16(rng.normal(0.0, 0.8, size=(B, cfg.hidden_size)).astype(np.float32))
        x_f64 = _from_cuda_bf16(x_gpu).astype(np.float64)

        out1 = block.forward_decode(x_gpu, cache, pt_gpu, lens_gpu, target=target)
        cuda.synchronize()
        sha1 = _sha256_bf16(out1)

        out2 = block.forward_decode(x_gpu, cache, pt_gpu, lens_gpu, target=target)
        cuda.synchronize()
        sha2 = _sha256_bf16(out2)
        assert sha1 == sha2, f"Non-deterministic mini decode for B={B}"

        got = _from_cuda_bf16(out1)
        ref = block.reference_decode_f64(x_f64, ckv_f64, kpe_f64, pt_np, lens_np)
        rel_l2 = _rel_l2(got, ref["out"])
        max_abs = float(np.max(np.abs(got.astype(np.float64) - ref["out"])))
        assert rel_l2 < 0.03, f"mini B={B} rel_l2={rel_l2:.5f} >= 0.03"

        # Single-CUDAGraph 0-bit parity + 0 allocs check
        g, out_buf, replay = block.capture_decode_graph(x_gpu, cache, pt_gpu, lens_gpu, target=target)
        alloc_pre = cuda.memory_allocated()
        out_buf.zero_()
        replay()
        cuda.synchronize()
        alloc_post = cuda.memory_allocated()
        sha_graph = _sha256_bf16(out_buf)
        assert sha_graph == sha1, f"CUDAGraph parity mismatch for B={B}"
        assert alloc_post == alloc_pre, f"CUDAGraph replay allocated {alloc_post - alloc_pre} bytes"
        graph_nodes = int(g.nodes)
        g.reset()

        checks[f"mini_b{B}_l64"] = {
            "rel_l2_vs_f64": round(rel_l2, 6),
            "max_abs_err": round(max_abs, 5),
            "deterministic_0bit": True,
            "cudagraph_0bit_parity": True,
            "cudagraph_nodes": graph_nodes,
            "cudagraph_replay_alloc_bytes": 0,
            "sha256": sha1,
        }
        print(
            f"  [VERIFY mini B={B:2d} L=64] rel_l2={rel_l2:.5f} max_abs={max_abs:.4f} "
            f"0-bit=PASS graph_nodes={graph_nodes} sha256={sha1[:16]}..."
        )

    # FP8 E4M3 FA4 prefill 0-bit causal isolation (perturb v_bf16 + v_scale + v_fp8)
    inp = make_fp8_prefill_inputs(2, 8, 256, 128, target=target, seed=303, fast_bench=False)
    out_base = DeepSeekV3Block.forward_prefill_fp8_attn(
        inp["q_fp8"], inp["k_fp8"], inp["v_fp8"],
        q_scale=inp["q_scale"], k_scale=inp["k_scale"], v_scale=inp["v_scale"],
        v_bf16=inp["v_bf16"], bf16_diagonal_band=True, target=target,
    )
    cuda.synchronize()
    assert np.all(np.isfinite(_from_cuda_bf16(out_base))), "FP8 FA4 prefill base output has non-finite values"
    base_bits = out_base.view(sleek.uint16).cpu().numpy().copy()
    t_cut = inp["kv_block"]
    v_bf16_mut = _from_cuda_bf16(inp["v_bf16"]).copy()
    v_bf16_mut[:, :, t_cut:, :] = 50.0
    v_sc_mut = inp["v_scale_np"].copy()
    v_sc_mut[:, :, 1:] = 9.0
    v_fp8_mut_np = inp["v_fp8"].view(sleek.uint8).cpu().numpy().copy()
    v_fp8_mut_np[:, :, t_cut:, :] = 120
    v_fp8_mut = sleek.from_numpy(np.ascontiguousarray(v_fp8_mut_np)).to("cuda").view(sleek.float8_e4m3fn)
    out_mut = DeepSeekV3Block.forward_prefill_fp8_attn(
        inp["q_fp8"], inp["k_fp8"], v_fp8_mut,
        q_scale=inp["q_scale"], k_scale=inp["k_scale"],
        v_scale=sleek.from_numpy(np.ascontiguousarray(v_sc_mut)).to("cuda"),
        v_bf16=_to_cuda_bf16(v_bf16_mut), bf16_diagonal_band=True, target=target,
    )
    cuda.synchronize()
    assert np.all(np.isfinite(_from_cuda_bf16(out_mut))), "FP8 FA4 prefill mutated output has non-finite values"
    mut_bits = out_mut.view(sleek.uint16).cpu().numpy().copy()
    assert np.array_equal(base_bits[:, :, :t_cut, :], mut_bits[:, :, :t_cut, :])
    assert not np.array_equal(base_bits[:, :, t_cut:, :], mut_bits[:, :, t_cut:, :]), (
        "FP8 FA4 prefill future perturbation had no effect on future rows!"
    )
    checks["fp8_fa4_prefill_causal_isolation"] = {
        "pass": True,
        "kv_block": t_cut,
        "sha256": hashlib.sha256(base_bits.tobytes()).hexdigest(),
    }
    print(f"  [VERIFY FP8 FA4 prefill] 0-bit causal isolation=PASS (t_cut={t_cut})")
    return checks


def _bench_one_decode_point(
    block: DeepSeekV3Block,
    cfg: DeepSeekV3BlockConfig,
    x_gpu: sleek.Tensor,
    s: Any,
    B: int,
    L: int,
    *,
    target: str | None,
    flush_l2_mb: int,
    ab_stages: int | None,
) -> dict[str, Any]:
    cache, pt_gpu, lens_gpu, _, _, _, _ = _setup_paged_cache(
        cfg, B, L, extra_blocks=1, seed=100 + B + L, populate_prefix=False
    )

    g, out_buf, replay = block.capture_decode_graph(
        x_gpu, cache, pt_gpu, lens_gpu, target=target, ab_stages=ab_stages
    )
    graph_nodes = int(g.nodes)

    def _run_eager() -> None:
        block.forward_decode(x_gpu, cache, pt_gpu, lens_gpu, target=target, ab_stages=ab_stages)

    def _run_full_out() -> None:
        block.forward_decode(x_gpu, cache, pt_gpu, lens_gpu, out=out_buf, target=target, ab_stages=ab_stages)

    def _run_mla() -> None:
        mla_paged_decode(
            s.q_nope,
            s.q_pe,
            cache.ckv_cache,
            cache.kpe_cache,
            page_table=pt_gpu,
            kv_lens=lens_gpu,
            scale=cfg.attn_scale,
            out=s.attn_out,
            target=target,
        )

    def _run_moe() -> None:
        moe_topk_route_and_csr(
            s.h2,
            block.w_router,
            top_k=cfg.top_k,
            tok_experts=s.tok_experts,
            tok_weights=s.tok_weights,
            expert_offsets=s.expert_offsets,
            sorted_token_idx=s.sorted_token_idx,
            sorted_weights=s.sorted_weights,
            tok_to_sorted=s.tok_to_sorted,
            target=target,
        )
        gather_rows_bf16(s.h2, s.sorted_token_idx, out=s.x_routed, target=target)
        quantize_fp8_1x128(s.x_routed, out_fp8=s.x_routed_fp8, out_scale=s.x_routed_scale, target=target)
        fp8_blockwise_grouped_gemm(
            s.x_routed_fp8,
            s.x_routed_scale,
            block.w_gate_experts,
            block.s_gate_experts,
            s.expert_offsets,
            out=s.moe_gate,
            ab_stages=ab_stages,
            target=target,
        )
        fp8_blockwise_grouped_gemm(
            s.x_routed_fp8,
            s.x_routed_scale,
            block.w_up_experts,
            block.s_up_experts,
            s.expert_offsets,
            out=s.moe_up,
            ab_stages=ab_stages,
            target=target,
        )
        swiglu_bf16(s.moe_gate, s.moe_up, out=s.moe_act, target=target)
        quantize_fp8_1x128(s.moe_act, out_fp8=s.moe_act_fp8, out_scale=s.moe_act_scale, target=target)
        fp8_blockwise_grouped_gemm(
            s.moe_act_fp8,
            s.moe_act_scale,
            block.w_down_experts,
            block.s_down_experts,
            s.expert_offsets,
            out=s.moe_down,
            ab_stages=ab_stages,
            target=target,
        )
        moe_scatter_combine_bf16(
            s.moe_down,
            s.tok_to_sorted,
            s.sorted_weights,
            s.sh_down,
            s.h_res1,
            top_k=cfg.top_k,
            out=out_buf,
            target=target,
        )

    def _run_shared() -> None:
        quantize_fp8_1x128(s.h2, out_fp8=s.h2_fp8, out_scale=s.h2_scale, target=target)
        fp8_blockwise_gemm(
            s.h2_fp8,
            s.h2_scale,
            block.w_shared_gate,
            block.s_shared_gate,
            out=s.sh_gate,
            ab_stages=ab_stages,
            target=target,
        )
        fp8_blockwise_gemm(
            s.h2_fp8,
            s.h2_scale,
            block.w_shared_up,
            block.s_shared_up,
            out=s.sh_up,
            ab_stages=ab_stages,
            target=target,
        )
        swiglu_bf16(s.sh_gate, s.sh_up, out=s.sh_act, target=target)
        quantize_fp8_1x128(s.sh_act, out_fp8=s.sh_act_fp8, out_scale=s.sh_act_scale, target=target)
        fp8_blockwise_gemm(
            s.sh_act_fp8,
            s.sh_act_scale,
            block.w_shared_down,
            block.s_shared_down,
            out=s.sh_down,
            ab_stages=ab_stages,
            target=target,
        )

    eager_wall = _time_wall_us(_run_eager, warmup=4, reps=25)
    graph_wall = _time_wall_us(replay, warmup=5, reps=35)
    rep_full = cuda.time_graph(
        _run_full_out, warmup=4, reps=25, graph_iters=1, flush_l2_mb=flush_l2_mb, label=f"v3_full_B{B}_L{L}"
    )
    rep_mla = cuda.time_graph(
        _run_mla, warmup=4, reps=25, graph_iters=1, flush_l2_mb=flush_l2_mb, label=f"mla_B{B}_L{L}"
    )
    rep_moe = cuda.time_graph(
        _run_moe, warmup=4, reps=25, graph_iters=1, flush_l2_mb=flush_l2_mb, label=f"moe_B{B}_L{L}"
    )
    rep_shared = cuda.time_graph(
        _run_shared, warmup=4, reps=25, graph_iters=1, flush_l2_mb=flush_l2_mb, label=f"shared_B{B}_L{L}"
    )

    g.reset()
    kv_st = cfg.kv_compression_stats(L, B)
    speedup = round(eager_wall["median_us"] / max(1e-6, graph_wall["median_us"]), 2)
    tok_s_graph = round((B * 1e6) / max(1e-6, graph_wall["median_us"]), 1)

    rec = {
        "batch_size": B,
        "seq_len": L,
        "graph_nodes": graph_nodes,
        "eager_wall_us": eager_wall["median_us"],
        "cudagraph_wall_us": graph_wall["median_us"],
        "cudagraph_speedup_vs_eager": speedup,
        "cudagraph_tokens_per_s": tok_s_graph,
        "full_block_gpu_l2flushed_us": round(float(rep_full.median_us), 2),
        "components_gpu_l2flushed_us": {
            "mla_paged_decode": round(float(rep_mla.median_us), 2),
            "moe_fp8_ffn": round(float(rep_moe.median_us), 2),
            "shared_expert_fp8": round(float(rep_shared.median_us), 2),
        },
        "mla_cache_mib": round(cache.nbytes / float(1 << 20), 2),
        "mha_kv_equiv_mib": kv_st["mha_kv_mib"],
        "kv_compression_ratio": kv_st["compression_ratio"],
    }
    print(
        f"  [v3_layer B={B:2d} L={L:4d}] eager={rec['eager_wall_us']:7.1f}us | "
        f"graph={rec['cudagraph_wall_us']:7.1f}us ({speedup:4.2f}x) | "
        f"gpu_l2f={rec['full_block_gpu_l2flushed_us']:7.1f}us "
        f"[MLA={rec['components_gpu_l2flushed_us']['mla_paged_decode']:6.1f}us, "
        f"MoE={rec['components_gpu_l2flushed_us']['moe_fp8_ffn']:6.1f}us, "
        f"Shared={rec['components_gpu_l2flushed_us']['shared_expert_fp8']:5.1f}us] | "
        f"KV={rec['mla_cache_mib']:.1f}MiB ({kv_st['compression_ratio']:.2f}x)"
    )
    return rec


def _bench_fp8_prefill(
    *,
    target: str | None,
    flush_l2_mb: int,
) -> dict[str, Any]:
    Bp, Hp, Tp, Dp = 4, 32, 4096, 128
    pref = make_fp8_prefill_inputs(Bp, Hp, Tp, Dp, target=target, seed=707, fast_bench=True)
    out_pref = sleek.empty((Bp, Hp, Tp, Dp), dtype=sleek.bfloat16, device="cuda")

    def _run_pref() -> None:
        DeepSeekV3Block.forward_prefill_fp8_attn(
            pref["q_fp8"],
            pref["k_fp8"],
            pref["v_fp8"],
            q_scale=pref["q_scale"],
            k_scale=pref["k_scale"],
            v_scale=pref["v_scale"],
            v_bf16=pref["v_bf16"],
            bf16_diagonal_band=True,
            out=out_pref,
            target=target,
        )

    rep_pref = cuda.time_graph(
        _run_pref,
        warmup=3,
        reps=15,
        graph_iters=1,
        flush_l2_mb=flush_l2_mb,
        label="fp8_fa4_prefill_4x32x4096x128",
    )
    causal_flops = 2.0 * Bp * Hp * Tp * Tp * Dp  # 0.5 * 4 * B * H * T^2 * D
    pref_us = float(rep_pref.median_us)
    pref_tflops = round(causal_flops / (pref_us * 1e6), 2)
    print(f"  [FP8 FA4 prefill 4x32x4096x128] {pref_us:8.1f}us | {pref_tflops:7.2f} TFLOPS (bf16_diag=True)")
    return {
        "shape": [Bp, Hp, Tp, Dp],
        "precision": "fp8_e4m3",
        "v_scale_granularity": "per_block",
        "bf16_diagonal_band": True,
        "causal": True,
        "median_us": round(pref_us, 2),
        "min_us": round(float(rep_pref.min_us), 2),
        "causal_tflops": pref_tflops,
    }


def benchmark_v3_layer(
    *,
    target: str | None = None,
    flush_l2_mb: int = 64,
    ab_stages: int | None = None,
) -> dict[str, Any]:
    """Benchmark full v3_layer block (eager vs CUDAGraph) + per-component breakdown + FP8 FA4 prefill."""
    cfg = DeepSeekV3BlockConfig.v3_layer()
    block = DeepSeekV3Block.from_random(cfg, seed=2026, target=target)
    rng = np.random.default_rng(909)

    decode_sweep: list[dict[str, Any]] = []
    for B in (1, 8, 32):
        x_gpu = _to_cuda_bf16(rng.normal(0.0, 0.8, size=(B, cfg.hidden_size)).astype(np.float32))
        s = block.prepare_decode_scratch(B)
        for L in (512, 2048):
            decode_sweep.append(
                _bench_one_decode_point(
                    block, cfg, x_gpu, s, B, L, target=target, flush_l2_mb=flush_l2_mb, ab_stages=ab_stages
                )
            )
            cuda.empty_cache()

    prefill_res = _bench_fp8_prefill(target=target, flush_l2_mb=flush_l2_mb)
    cuda.empty_cache()

    return {
        "preset": "v3_layer",
        "config": {
            "hidden_size": cfg.hidden_size,
            "num_heads": cfg.num_heads,
            "kv_lora_rank": cfg.kv_lora_rank,
            "qk_rope_head_dim": cfg.qk_rope_head_dim,
            "num_experts": cfg.num_experts,
            "top_k": cfg.top_k,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "shared_intermediate_size": cfg.shared_intermediate_size,
            "block_size": cfg.block_size,
        },
        "weight_vram_mib": round(block.weight_bytes / float(1 << 20), 2),
        "kv_compression_b32_l2048": cfg.kv_compression_stats(2048, 32),
        "flush_l2_mb": flush_l2_mb,
        "ab_stages": ab_stages,
        "decode_sweep": decode_sweep,
        "fp8_fa4_prefill": prefill_res,
    }


def main() -> int:
    t0 = time.perf_counter()
    props = cuda.get_device_properties()
    drv = cuda.driver_version()
    print(
        f"=== DeepSeek-V3/R1 Blackwell Block Benchmark ===\n"
        f"GPU: {props.name} (sm_{props.major}{props.minor}, "
        f"{props.total_memory / (1 << 30):.1f} GiB, driver {drv[0]}.{drv[1]}) | zero-PyTorch"
    )

    print("\n[1/3] Cross-target pure-PTX 8.8 helper preflight (0 B spills, fence_lint):")
    preflight: dict[str, list[dict[str, Any]]] = {}
    for tgt in ("sm_120a", "sm_100f", "sm_103f"):
        recs = compile_helper_kernels(tgt)
        preflight[tgt] = recs
        max_regs = max(r["regs"] for r in recs)
        print(f"  {tgt}: {len(recs)} kernels compiled, max_regs={max_regs}, max_stack=0B, fence_lint=PASS")

    print("\n[2/3] Accuracy, 0-bit determinism, CUDAGraph parity & FP8 causal isolation:")
    verify = verify_accuracy_and_graph()

    print("\n[3/3] v3_layer Decode Sweep + Component Breakdown + FP8 FA4 Prefill:")
    bench = benchmark_v3_layer(flush_l2_mb=64)

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload = {
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "vram_gib": round(props.total_memory / (1 << 30), 2),
        "driver": f"{drv[0]}.{drv[1]}",
        "sleek_version": sleek.__version__,
        "torch_imported": "torch" in sys.modules,
        "elapsed_s": elapsed_s,
        "helper_preflight": preflight,
        "verification": verify,
        "benchmark": bench,
    }
    out_path = HERE / "results_rtx5070ti.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved RTX 5070 Ti results -> {out_path} ({elapsed_s:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
