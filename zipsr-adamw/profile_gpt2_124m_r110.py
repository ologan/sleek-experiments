# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""RTX 5070 Ti end-to-end benchmark & ``nsys`` kernel profiler for Vanilla GPT-2 124M + ZipSR-AdamW v4.

Supports:
  - Arm A (``--arm bf16``): Strict BF16 Parity
  - Arm B (``--arm mxfp8_hybrid``): MXFP8-Hybrid (blocks 0..1 & 10..11 BF16, middle 8 blocks 2..9 MXFP8)

Config: ``BS=8, T=1024, micro_steps=4, single_graph_micro_steps=True`` (32,768 tok/step),
``chunk_size=2048``, ``act_grad_dtype="bfloat16"``, ``enable_pdl=True``,
``ZipSRAdamW(emb_state_fp32=True, cautious_2d_only=True, allow_tail_kahan=True)``.

100% PyTorch-free and uses public Sleek APIs only.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sleek
from gpt2_124m_sleek import (
    SEQ_LEN,
    VOCAB_PADDED,
    VOCAB_SIZE,
    GPT2Config,
    build_gpt2_124m_trainer,
    prepare_gpt2_microbatch,
)
from sleek.quant import bf16_u16_to_f32


def _cuda_profiler_start() -> None:
    lib = ctypes.CDLL("libcuda.so.1")
    rc = int(lib.cuProfilerStart())
    if rc != 0:
        raise RuntimeError(f"cuProfilerStart failed with CUDA error {rc}")


def _cuda_profiler_stop() -> None:
    lib = ctypes.CDLL("libcuda.so.1")
    rc = int(lib.cuProfilerStop())
    if rc != 0:
        raise RuntimeError(f"cuProfilerStop failed with CUDA error {rc}")


def _make_deterministic_batches(
    batch_size: int,
    seq_len: int,
    micro_steps: int,
    *,
    seed: int = 202612,
) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(int(seed))
    batches: list[dict[str, np.ndarray]] = []
    for _ in range(int(micro_steps)):
        x = rng.integers(0, VOCAB_SIZE, size=(batch_size, seq_len), dtype=np.int32)
        y = rng.integers(0, VOCAB_SIZE, size=(batch_size, seq_len), dtype=np.int32)
        batches.append(prepare_gpt2_microbatch(x, y, vocab_padded=VOCAB_PADDED))
    return batches


def _build_arm_trainer(
    arm: str,
    *,
    batch_size: int = 8,
    micro_steps: int = 4,
    chunk_size: int = 8192,
    recompute_logits: bool = False,
) -> tuple[Any, list[dict[str, np.ndarray]]]:
    cfg = GPT2Config(
        precision_mode=arm,
        chunk_size=chunk_size,
        recompute_logits=recompute_logits,
        seq_len=SEQ_LEN,
    )
    trainer = build_gpt2_124m_trainer(
        cfg,
        batch_size=batch_size,
        micro_steps=micro_steps,
        single_graph_micro_steps=True,
        emb_state_fp32=True,
        cautious_2d_only=True,
        allow_tail_kahan=True,
        weight_mode="bf16_sr_noeco",
        act_grad_dtype="bfloat16",
        enable_pdl=True,
        use_wsd_schedule=True,
        seed=42,
        device="cuda",
        name=f"gpt2_124m_{arm}_r110",
    )
    batches = _make_deterministic_batches(batch_size, SEQ_LEN, micro_steps)
    return trainer, batches


def run_bench(
    arm: str,
    *,
    batch_size: int = 8,
    micro_steps: int = 4,
    chunk_size: int = 8192,
    recompute_logits: bool = False,
    warmup: int = 4,
    reps: int = 15,
    out_json: Path | None = None,
) -> dict[str, Any]:
    tokens_per_step = batch_size * SEQ_LEN * micro_steps
    t0 = time.perf_counter()
    trainer, batches = _build_arm_trainer(
        arm,
        batch_size=batch_size,
        micro_steps=micro_steps,
        chunk_size=chunk_size,
        recompute_logits=recompute_logits,
    )
    build_s = time.perf_counter() - t0

    # Run 1 verified step first + warmup
    loss1 = trainer.step(batches, return_loss=True)
    assert loss1 is not None and math.isfinite(loss1), f"non-finite step 1 loss: {loss1}"
    for _ in range(max(1, warmup - 1)):
        trainer.step(batches, return_loss=False)
    loss_warm = trainer.step(batches, return_loss=True)
    assert loss_warm is not None and math.isfinite(loss_warm), f"non-finite warmup loss: {loss_warm}"
    sleek.cuda.synchronize()

    # Verify padded vocab rows stayed identically 0.0 after ZipSRAdamW steps
    wte_after = bf16_u16_to_f32(trainer.params["wte.weight"].cpu().numpy().view(np.uint16))
    wte_pad_max = float(np.max(np.abs(wte_after[VOCAB_SIZE:])))
    assert wte_pad_max == 0.0, f"wte[50257:] drifted to {wte_pad_max}"

    # 1. Pure single-CUDAGraph full_accum_step replay via CUDA events (steady-state & cold-L2)
    ev_s = sleek.cuda.Event(enable_timing=True)
    ev_e = sleek.cuda.Event(enable_timing=True)
    for _ in range(3):
        trainer.runner.full_accum_step()
    sleek.cuda.synchronize()

    warm_ms_list: list[float] = []
    for _ in range(reps):
        ev_s.record()
        trainer.runner.full_accum_step()
        ev_e.record()
        ev_e.synchronize()
        warm_ms_list.append(float(ev_s.elapsed_time(ev_e)))
    warm_arr = np.asarray(warm_ms_list, dtype=np.float64)
    warm_med_ms = float(np.median(warm_arr))
    warm_min_ms = float(np.min(warm_arr))

    # Cold-L2 replay (evict 48 MiB L2 on RTX 5070 Ti with 64 MiB flush buffer before each replay)
    l2_flush_buf = sleek.empty((64 * 1024 * 1024 // 4,), dtype=sleek.uint32, device="cuda")
    cold_ms_list: list[float] = []
    for rep_i in range(min(reps, 10)):
        l2_flush_buf.fill_(rep_i + 1)
        sleek.cuda.synchronize()
        ev_s.record()
        trainer.runner.full_accum_step()
        ev_e.record()
        ev_e.synchronize()
        cold_ms_list.append(float(ev_s.elapsed_time(ev_e)))
    del l2_flush_buf
    cold_med_ms = float(np.median(np.asarray(cold_ms_list, dtype=np.float64)))

    # 2. Full trainer.step(batches, return_loss=False) CUDA-event timing (includes HtoD MEMCPY_BATCH)
    step_ms_list: list[float] = []
    for _ in range(reps):
        ev_s.record()
        trainer.step(batches, return_loss=False)
        ev_e.record()
        ev_e.synchronize()
        step_ms_list.append(float(ev_s.elapsed_time(ev_e)))
    step_ms_arr = np.asarray(step_ms_list, dtype=np.float64)
    full_step_med_ms = float(np.median(step_ms_arr))
    full_step_min_ms = float(np.min(step_ms_arr))

    summ = trainer.summary()
    gi = trainer.graph_info()
    fused_aln = sum(1 for r in trainer.compiled.optimizations if r.rule == "fuse_add_layer_norm")

    mib = float(1024 * 1024)
    slab_peak_mib = float(summ.get("slab_peak_bytes", 0)) / mib
    slab_naive_mib = float(summ.get("slab_naive_bytes", 0)) / mib
    params_mib = float(summ.get("params_bytes", 0)) / mib
    grads_mib = float(summ.get("grads_bytes", 0)) / mib
    opt_mib = float(summ.get("optimizer_state_bytes", 0)) / mib
    accum_mib = float(summ.get("accum_arena_bytes", 0)) / mib
    total_accounted_mib = float(summ.get("total_accounted_bytes", 0)) / mib

    result: dict[str, Any] = {
        "arm": arm,
        "batch_size": batch_size,
        "seq_len": SEQ_LEN,
        "micro_steps": micro_steps,
        "single_graph_micro_steps": True,
        "tokens_per_step": tokens_per_step,
        "chunk_size": chunk_size,
        "recompute_logits": bool(recompute_logits),
        "build_wall_s": round(build_s, 2),
        "loss_step1": round(float(loss1), 6),
        "loss_post_warmup": round(float(loss_warm), 6),
        "wte_pad_max_abs": wte_pad_max,
        "fused_add_layer_norm_count": fused_aln,
        "graph_nodes": gi.get("graph_nodes"),
        "pdl_edges": gi.get("pdl_edges"),
        "replay_warm_median_ms": round(warm_med_ms, 3),
        "replay_warm_min_ms": round(warm_min_ms, 3),
        "replay_warm_tok_per_s": round(tokens_per_step / (warm_med_ms / 1e3), 1),
        "replay_cold_l2_median_ms": round(cold_med_ms, 3),
        "replay_cold_l2_tok_per_s": round(tokens_per_step / (cold_med_ms / 1e3), 1),
        "full_step_median_ms": round(full_step_med_ms, 3),
        "full_step_min_ms": round(full_step_min_ms, 3),
        "full_step_tok_per_s": round(tokens_per_step / (full_step_med_ms / 1e3), 1),
        "slab_peak_mib": round(slab_peak_mib, 2),
        "slab_naive_mib": round(slab_naive_mib, 2),
        "slab_savings_pct": summ.get("slab_savings_pct"),
        "params_mib": round(params_mib, 2),
        "grads_mib": round(grads_mib, 2),
        "optimizer_state_mib": round(opt_mib, 2),
        "accum_arena_mib": round(accum_mib, 2),
        "total_accounted_mib": round(total_accounted_mib, 2),
        "summary": summ,
    }

    print(f"\n=== GPT-2 124M BENCHMARK [{arm}] ===", flush=True)
    print(trainer.explain(), flush=True)
    print(
        f"  Tokens/step:    {tokens_per_step:,} (BS={batch_size} x T={SEQ_LEN} x micro_steps={micro_steps})\n"
        f"  Graph replay:   {result['replay_warm_median_ms']:.3f} ms/step (min {result['replay_warm_min_ms']:.3f} ms) "
        f"-> {result['replay_warm_tok_per_s']:,.1f} tok/s\n"
        f"  Cold-L2 replay: {result['replay_cold_l2_median_ms']:.3f} ms/step "
        f"-> {result['replay_cold_l2_tok_per_s']:,.1f} tok/s\n"
        f"  Full step+HtoD: {result['full_step_median_ms']:.3f} ms/step (min {result['full_step_min_ms']:.3f} ms) "
        f"-> {result['full_step_tok_per_s']:,.1f} tok/s\n"
        f"  VRAM:           slab_peak={result['slab_peak_mib']:.2f} MiB | "
        f"total_accounted={result['total_accounted_mib']:.2f} MiB\n"
        f"  Graph:          nodes={result['graph_nodes']} | pdl_edges={result['pdl_edges']} | "
        f"fused_add_ln={fused_aln}/25\n"
        f"  Loss:           step1={result['loss_step1']:.5f} post_warmup={result['loss_post_warmup']:.5f} | "
        f"wte[50257:]_max={wte_pad_max:.1e}",
        flush=True,
    )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")

    trainer.close()
    return result


def run_nsys_target(
    arm: str,
    *,
    batch_size: int = 8,
    micro_steps: int = 4,
    chunk_size: int = 8192,
    recompute_logits: bool = False,
    warmup: int = 3,
    profile_steps: int = 5,
) -> None:
    """Target workload for ``nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi``."""
    trainer, batches = _build_arm_trainer(
        arm,
        batch_size=batch_size,
        micro_steps=micro_steps,
        chunk_size=chunk_size,
        recompute_logits=recompute_logits,
    )
    for _ in range(warmup):
        trainer.step(batches, return_loss=False)
    sleek.cuda.synchronize()

    _cuda_profiler_start()
    for _ in range(profile_steps):
        trainer.step(batches, return_loss=False)
    sleek.cuda.synchronize()
    _cuda_profiler_stop()

    print(f"[NSYS TARGET DONE] arm={arm} profiled_steps={profile_steps}", flush=True)
    trainer.close()


def _label_chronological_launches(
    launches: list[tuple[int, int, str, int, int, int, int, int, int]],
) -> list[tuple[str, str]]:
    """Return exact ``(bucket_key, semantic_label)`` for every chronological kernel launch."""
    n = len(launches)
    # Pre-tag LCE GEMMs directly adjacent to sleek_chunk_xent_{fwd,bwd}
    lce_role: dict[int, str] = {}
    for i, (_st, _en, dem, _gx, _gy, _gz, _bx, _reg, _sm) in enumerate(launches):
        if "sleek_chunk_xent_fwd" in dem:
            if i >= 1 and "CopyAtom" in launches[i - 1][2]:
                lce_role[i - 1] = "lce_gemm_fwd (V=50304)"
        elif "sleek_chunk_xent_bwd" in dem:
            if i >= 1 and "CopyAtom" in launches[i - 1][2]:
                lce_role[i - 1] = "lce_gemm_fwd_recomp (V=50304)"
            if i + 1 < n and "CopyAtom" in launches[i + 1][2]:
                lce_role[i + 1] = "lce_gemm_dx (V=50304)"
            if i + 2 < n and "CopyAtom" in launches[i + 2][2]:
                lce_role[i + 2] = "lce_gemm_dw_accum (V=50304)"

    # Pre-tag embed_fwd (wte + wpe): the 2 consecutive grid=3072 gather launches immediately
    # before block-0's add_layernorm_fwd (i.e. not preceded by a GEMM or FA4 kernel).
    embed_fwd_idxs: set[int] = set()
    for i in range(n - 2):
        d0, d1, d2 = launches[i][2], launches[i + 1][2], launches[i + 2][2]
        if (
            "tensorptri32genericalign8o1_tensorptrbf16" in d0
            and "tensorptri32genericalign8o1_tensorptrbf16" in d1
            and "add_layernorm_fwd" in d2
        ):
            embed_fwd_idxs.add(i)
            embed_fwd_idxs.add(i + 1)

    out: list[tuple[str, str]] = []
    for i, (_st, _en, dem, gx, gy, gz, bx, reg, sm) in enumerate(launches):
        low = dem.lower()
        if i in lce_role:
            out.append(("2_lce_v50304", lce_role[i]))
            continue
        if "chunk_xent_fwd" in low:
            out.append(("2_lce_v50304", "sleek_chunk_xent_fwd_int32"))
            continue
        if "chunk_xent_bwd" in low:
            out.append(("2_lce_v50304", "sleek_chunk_xent_bwd_ip_int32"))
            continue
        if "xent_reduce_mean" in low:
            out.append(("2_lce_v50304", "sleek_xent_reduce_mean"))
            continue

        # 3. FA4 D=64 (fwd + bwd preprocess/main/postprocess)
        if "cutlass_kernel" in low and (gx, gy, gz) == (12, 8, 16) and reg >= 90:
            out.append(("3_fa4_d64", "fa4_d64_bwd_main"))
            continue
        if dem.startswith("kernel_cutlass_kernel_tensorptrbf16") and (gx, gy, gz) == (16, 12, 8):
            out.append(("3_fa4_d64", "fa4_d64_bwd_preprocess"))
            continue
        if dem.startswith("kernel_cutlass_kernel_tensorptrf32") and (gx, gy, gz) == (16, 12, 8):
            out.append(("3_fa4_d64", "fa4_d64_bwd_postprocess"))
            continue
        if (gx, gy, gz) == (16, 96, 1) and bx == 128 and reg >= 180 and sm >= 32768:
            out.append(("3_fa4_d64", "fa4_d64_fwd"))
            continue

        # 4. d_bias colsum_2d (pure-PTX fast_colsum_2d + legacy CuTe fallback)
        if "colsum_part" in low:
            out.append(("4_dbias_colsum_2d", "sleek_colsum_part_pdl"))
            continue
        if "partial_dw_reduce_v4" in low:
            out.append(("4_dbias_colsum_2d", "sleek_partial_dw_reduce_v4_pdl (colsum/splitk)"))
            continue
        if "kernel_merge0_tensorptrf32" in dem:
            tag = "dbias_colsum_merge0_n3072" if gx >= 64 else "dbias_colsum_merge0_n768"
            out.append(("4_dbias_colsum_2d", tag))
            continue
        if (
            "tensorptrbf16genericalign16oi641_tensorptrf32genericalign16o1_tensorptrf32" in dem
            and gx == 2048
            and bx == 128
        ):
            tag = "dbias_colsum_stage1_n3072" if sm >= 32768 else "dbias_colsum_stage1_n768"
            out.append(("4_dbias_colsum_2d", tag))
            continue

        # 5. QKV split/transpose + O transpose (pure-PTX PDL) vs 8. embedding fwd
        if "qkv_split_transpose_fwd" in low:
            out.append(("5_qkv_o_transpose", "sleek_qkv_split_transpose_fwd_pdl"))
            continue
        if "qkv_split_transpose_bwd" in low:
            out.append(("5_qkv_o_transpose", "sleek_qkv_split_transpose_bwd_pdl"))
            continue
        if "transpose_4d_12" in low:
            out.append(("5_qkv_o_transpose", "sleek_transpose_4d_12_pdl"))
            continue
        if "tensorptri32genericalign8o1_tensorptrbf16" in dem and gx == 3072 and bx == 256:
            if i in embed_fwd_idxs:
                out.append(("8_embedding", "embed_fwd (wte/wpe)"))
            else:
                out.append(("5_qkv_o_transpose", "qkv_o_transpose_4d"))
            continue

        # 8. embedding bwd (ex.segsum)
        if "tensorptri32genericalign8o1_tensorptri32genericalign8o1_tensorptrf32" in dem:
            tag = "embed_bwd_wte_segsum" if gx > 1000 else "embed_bwd_wpe_segsum"
            out.append(("8_embedding", tag))
            continue

        # 6. gelu_tanh fwd (+ fused MX8) + bwd
        if "gelu_tanh_fwd_mx8" in low:
            out.append(("6_gelu_tanh", "sleek_gelu_tanh_fwd_mx8_pdl"))
            continue
        if "gelu_tanh_fwd" in low:
            out.append(("6_gelu_tanh", "sleek_gelu_tanh_fwd"))
            continue
        if "gelu_tanh_bwd" in low:
            out.append(("6_gelu_tanh", "sleek_gelu_tanh_bwd"))
            continue

        # 7. fast_add_layer_norm fwd + bwd (+ MX8 + partial dw/db reduce)
        if "add_layernorm_fwd_mx8" in low:
            out.append(("7_fast_add_layer_norm", "sleek_add_layernorm_fwd_mx8"))
            continue
        if "add_layernorm_fwd" in low:
            out.append(("7_fast_add_layer_norm", "sleek_add_layernorm_fwd"))
            continue
        if "add_layernorm_bwd" in low:
            out.append(("7_fast_add_layer_norm", "sleek_add_layernorm_bwd"))
            continue
        if "layernorm_bwd" in low:
            out.append(("7_fast_add_layer_norm", "sleek_layernorm_bwd (ln_f)"))
            continue
        if "partial_dw_reduce" in low:
            out.append(("7_fast_add_layer_norm", "sleek_partial_dw_reduce_f32 (LN)"))
            continue

        # 9. MT grad_accum + ZipSR v4 + fp32_master_adamw_mt (+ clip / tick / cautious)
        if "mt_grad_accum" in low:
            out.append(("9_grad_accum_and_zipsr_opt", "sleek_mt_grad_accum_f32_pdl"))
            continue
        if "loss_accum" in low:
            out.append(("9_grad_accum_and_zipsr_opt", "sleek_loss_accum_f32_pdl"))
            continue
        if "grad_sumsq_s1" in low:
            out.append(("9_grad_accum_and_zipsr_opt", "sleek_mt_grad_sumsq_s1"))
            continue
        if "grad_sumsq_s2" in low:
            out.append(("9_grad_accum_and_zipsr_opt", "sleek_mt_grad_sumsq_s2"))
            continue
        if "opt_tick" in low:
            out.append(("9_grad_accum_and_zipsr_opt", "sleek_opt_tick_clip_gscale"))
            continue
        if "zipsr_cautious_count" in low:
            out.append(("9_grad_accum_and_zipsr_opt", "sleek_zipsr_cautious_count_mt"))
            continue
        if "zipsr_v4ext_mt" in low:
            out.append(("9_grad_accum_and_zipsr_opt", "sleek_zipsr_v4ext_mt (84.9M)"))
            continue
        if "fp32_master_adamw_mt" in low:
            out.append(("9_grad_accum_and_zipsr_opt", "sleek_fp32_master_adamw_mt (39.5M)"))
            continue
        if "zero_u32" in low:
            out.append(("9_grad_accum_and_zipsr_opt", "sleek_zipsr_zero_u32"))
            continue

        # 1. Core GEMMs (BF16 fwd/dX/dW + MXFP8 fwd/dX/dW + MXFP8 quantizers)
        if "CopyAtom" in dem and "Valuetypebf16" in dem:
            if "TVLayoutSrc1409601" in dem and "TVLayoutSrc1819201" not in dem:
                out.append(("1_core_gemms", "core_bf16_gemm_dw"))
            elif "TVLayoutSrc1819201" in dem and "TVLayoutSrc1409601" in dem:
                out.append(("1_core_gemms", "core_bf16_gemm_dx"))
            else:
                out.append(("1_core_gemms", "core_bf16_gemm_fwd"))
            continue
        if "CopyAtom" in dem and "Valuetypef8E4M3FN" in dem:
            if "o101112" in dem:
                out.append(("1_core_gemms", "core_mxfp8_gemm_dw"))
            else:
                out.append(("1_core_gemms", "core_mxfp8_gemm_fwd_dx"))
            continue
        if "tensorptrf8E4M3FN" in dem:
            if bx == 128 and sm > 0:
                out.append(("1_core_gemms", "mxfp8_dual_quant (hoist W & dY)"))
            elif reg >= 80:
                out.append(("1_core_gemms", "mxfp8_quant_cols (bwd X/dY)"))
            else:
                out.append(("1_core_gemms", "mxfp8_quant_rows (fwd X)"))
            continue

        # Residual fan-out gradient adds (Q+K+V d_h1 add_bf16 & tied wte d_wte add_f32)
        if "tensorptrf32genericalign16oi64div41_tensorptrf32" in dem and gx > 30000:
            out.append(("0_fanout_adds", "d_wte_fanout_add_f32 (tied emb+LCE)"))
            continue
        if "tensorptrbf16genericalign16oi64div81_tensorptrbf16genericalign16oi64div81_tensorptrbf16" in dem:
            out.append(("0_fanout_adds", "d_qkv_fanout_add_bf16 (d_h1 Q+K+V)"))
            continue

        out.append(("0_other", dem[:80]))
    return out


def analyze_sqlite(sqlite_path: Path, *, steps: int = 5, out_json: Path | None = None) -> dict[str, Any]:
    """Parse ``nsys`` SQLite export chronologically and print exact top-20 kernels + 9-bucket breakdown."""
    conn = sqlite3.connect(str(sqlite_path))
    try:
        cur = conn.cursor()
        launches = cur.execute(
            """
            SELECT
                k.start,
                k.end,
                s_dem.value AS dem,
                k.gridX,
                k.gridY,
                k.gridZ,
                k.blockX,
                k.registersPerThread,
                k.staticSharedMemory + k.dynamicSharedMemory AS smem
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
            JOIN StringIds AS s_dem ON k.demangledName = s_dem.id
            ORDER BY k.start ASC
            """
        ).fetchall()
    finally:
        conn.close()

    if not launches:
        raise RuntimeError(f"No kernel rows found in {sqlite_path}")

    labels = _label_chronological_launches(launches)
    total_ns_all = sum(int(r[1] - r[0]) for r in launches)
    total_ms_per_step = (total_ns_all / 1e6) / float(steps)

    by_sem: dict[str, dict[str, Any]] = {}
    buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"total_ns": 0, "calls": 0, "kernels": []}
    )
    for (st_ns, en_ns, _dem, gx, gy, gz, _bx, _reg, _sm), (bkt, sem) in zip(launches, labels, strict=True):
        dur = int(en_ns - st_ns)
        ctas = float(gx * gy * gz)
        rec = by_sem.get(sem)
        if rec is None:
            rec = {"name": sem, "bucket": bkt, "total_ns": 0, "calls": 0, "cta_sum": 0.0}
            by_sem[sem] = rec
        rec["total_ns"] += dur
        rec["calls"] += 1
        rec["cta_sum"] += ctas
        buckets[bkt]["total_ns"] += dur
        buckets[bkt]["calls"] += 1

    ranked = sorted(by_sem.values(), key=lambda r: r["total_ns"], reverse=True)
    top20: list[dict[str, Any]] = []
    for idx, r in enumerate(ranked, 1):
        pct = 100.0 * float(r["total_ns"]) / float(total_ns_all)
        ms_step = (float(r["total_ns"]) / 1e6) / float(steps)
        calls_step = float(r["calls"]) / float(steps)
        avg_us = (float(r["total_ns"]) / float(r["calls"])) / 1e3
        avg_ctas = float(r["cta_sum"]) / float(r["calls"])
        entry = {
            "rank": idx,
            "name": r["name"],
            "bucket": r["bucket"],
            "pct_time": round(pct, 2),
            "ms_per_step": round(ms_step, 3),
            "calls_per_step": round(calls_step, 1),
            "avg_us": round(avg_us, 1),
            "avg_ctas": round(avg_ctas, 1),
        }
        buckets[r["bucket"]]["kernels"].append(entry)
        if len(top20) < 20:
            top20.append(entry)

    bucket_order = [
        ("1_core_gemms", "1. Core GEMMs (fwd, dX, dW + Split-K dW + MXFP8)"),
        ("2_lce_v50304", "2. LCE V=50,304 (GEMMs + PTX xent fwd/bwd)"),
        ("3_fa4_d64", "3. FA4 D=64 (fwd + bwd)"),
        ("4_dbias_colsum_2d", "4. d_bias _make_colsum_2d (Gap #1)"),
        ("5_qkv_o_transpose", "5. QKV / O transpose kernels (Gap #2)"),
        ("6_gelu_tanh", "6. gelu_tanh fwd + bwd (Gap #3)"),
        ("7_fast_add_layer_norm", "7. fast_add_layer_norm fwd + bwd (+ MX8)"),
        ("8_embedding", "8. embedding fwd + bwd"),
        ("9_grad_accum_and_zipsr_opt", "9. MT grad_accum + ZipSR v4 + fp32_master_adamw_mt"),
        ("0_fanout_adds", "Fan-out grad adds (d_wte tied + d_h1 QKV)"),
        ("0_other", "Unclassified / Other"),
    ]

    bucket_summary: dict[str, dict[str, Any]] = {}
    print(f"\n=== NSYS KERNEL BREAKDOWN ({sqlite_path.name}, steps={steps}) ===", flush=True)
    print(
        f"Total GPU kernel time/step: {total_ms_per_step:.3f} ms "
        f"({len(launches) // steps} launches/step, {len(ranked)} semantic kernel groups)\n",
        flush=True,
    )
    print("TOP-20 KERNELS:")
    print(
        f"{'#':>2}  {'%Time':>6}  {'ms/step':>8}  {'calls/st':>8}  {'avg_us':>8}  {'avg_CTAs':>9}  {'Bucket':<26}  Kernel"
    )
    print("-" * 124)
    for k in top20:
        print(
            f"{k['rank']:>2}  {k['pct_time']:>5.2f}%  {k['ms_per_step']:>8.3f}  "
            f"{k['calls_per_step']:>8.1f}  {k['avg_us']:>8.1f}  {k['avg_ctas']:>9.1f}  "
            f"{k['bucket']:<26}  {k['name']}"
        )

    print("\n9-BUCKET BREAKDOWN:")
    print(f"{'Bucket':<54}  {'%Time':>6}  {'ms/step':>8}  {'calls/st':>8}")
    print("-" * 84)
    for bkey, blabel in bucket_order:
        info = buckets.get(bkey, {"total_ns": 0, "calls": 0, "kernels": []})
        pct = 100.0 * float(info["total_ns"]) / float(total_ns_all)
        ms_s = (float(info["total_ns"]) / 1e6) / float(steps)
        c_s = float(info["calls"]) / float(steps)
        bucket_summary[bkey] = {
            "label": blabel,
            "pct_time": round(pct, 2),
            "ms_per_step": round(ms_s, 3),
            "calls_per_step": round(c_s, 1),
            "kernels": info["kernels"],
        }
        print(f"{blabel:<54}  {pct:>5.2f}%  {ms_s:>8.3f}  {c_s:>8.1f}")
        if bkey == "0_other" and info["kernels"]:
            for ok in info["kernels"][:10]:
                print(
                    f"    [other] {ok['pct_time']:>5.2f}%  {ok['ms_per_step']:>7.3f} ms  "
                    f"{ok['calls_per_step']:>6.1f} calls  {ok['name']}"
                )

    report = {
        "sqlite": str(sqlite_path),
        "steps": steps,
        "launches_per_step": len(launches) // steps,
        "total_kernel_ms_per_step": round(total_ms_per_step, 3),
        "semantic_kernel_groups": len(ranked),
        "top20": top20,
        "buckets": bucket_summary,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="RTX 5070 Ti GPT-2 124M + ZipSR-AdamW v4 Profiler")
    ap.add_argument("--arm", choices=("bf16", "mxfp8_hybrid"), default="bf16")
    ap.add_argument("--mode", choices=("bench", "nsys_target", "analyze"), default="bench")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--micro-steps", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=8192)
    ap.add_argument("--recompute-logits", action="store_true", default=False)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--profile-steps", type=int, default=5)
    ap.add_argument("--sqlite", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "analyze":
        if args.sqlite is None:
            ap.error("--sqlite is required for --mode analyze")
        analyze_sqlite(args.sqlite, steps=args.profile_steps, out_json=args.out_json)
        return 0
    if args.mode == "nsys_target":
        run_nsys_target(
            args.arm,
            batch_size=args.batch_size,
            micro_steps=args.micro_steps,
            chunk_size=args.chunk_size,
            recompute_logits=args.recompute_logits,
            warmup=args.warmup,
            profile_steps=args.profile_steps,
        )
        return 0
    run_bench(
        args.arm,
        batch_size=args.batch_size,
        micro_steps=args.micro_steps,
        chunk_size=args.chunk_size,
        recompute_logits=args.recompute_logits,
        warmup=args.warmup,
        reps=args.reps,
        out_json=args.out_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
