#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Air-gapped Modal B200 per-kernel CUDA-Event profiler for GPT-2 124M + ZipSR-AdamW v4.

Why CUDA Events instead of ``nsys`` CUPTI injection on Modal:
  Modal's container sandbox blocks/drops CUPTI ``.nsys-rep`` capture, whereas hardware
  ``cuEventRecord`` around every public ``sleek.ptx.NativeKernel.launch``,
  ``sleek.CompiledKernel.__call__``, ``sleek.CompiledAttention.__call__``, and
  ``sleek.CompiledAttention.backward`` works 100% natively on B200 with ``0.5 us`` hardware
  resolution, exact human-readable Sleek kernel names, exact tensor shapes ``(M, K, N)``,
  exact ``fwd``/``bwd`` phase tags, zero CUPTI overhead, and ~25s runtime (~$0.05-$0.07 on Modal B200).

Also compares eager micro-step x4 vs captured ``CUDAGraph`` replay (and ``CUDAGraph`` with
``pdl=False`` on PTX launches) to isolate any graph/PDL overhead directly on B200.

Usage:
  # Local $0.00 smoke test (RTX 5070 Ti, BS=8x4):
  python profile_modal_b200_nsys.py --local-smoke

  # Paid Modal B200 per-kernel profile (~$0.05-$0.08, hard cap $0.25):
  /data/agent/sleek/venvs/sleek-remote/bin/python profile_modal_b200_nsys.py \\
      --gpu B200 --max-usd 0.25 \\
      --bundle /data/agent/sleek/src/sleek-experiments/zipsr-adamw/.modal_bundle_gpt2_124m
"""
from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

DEFAULT_BUNDLE = HERE / ".modal_bundle_gpt2_124m"
DEFAULT_OUT_JSON = HERE / "results_b200_kernel_profile_r110.json"
BUDGET_LEDGER = HERE / ".modal_budget.jsonl"
BASE_IMAGE = "nvidia/cuda:13.5.1-base-ubuntu24.04"
MODAL_RUNTIME_LIB_DIR = Path("/opt/zipsr_lib")
PRICES_USD_PER_S = {"B200": 0.002081, "B300": 0.002497}


def _now_utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())


def _shape_sig(tensors: dict[str, Any]) -> str:
    parts: list[str] = []
    for k in ("a", "b", "c", "x", "q", "qr", "y", "s"):
        t = tensors.get(k)
        if t is not None and hasattr(t, "shape"):
            parts.append(f"{k}={tuple(int(d) for d in t.shape)}")
    return ",".join(parts) if parts else "-"


def _bucket_of(name: str) -> str:
    low = name.lower()
    if "lce" in low or "chunk_xent" in low:
        return "2_lce_v50304"
    if "attn" in low or "fa4" in low or "_pre" in low or "_main" in low or "_post" in low:
        return "3_fa4_d64"
    if "colsum" in low:
        return "4_dbias_colsum"
    if "qkv_split" in low or "transpose_4d" in low:
        return "5_qkv_o_transpose"
    if "gelu_tanh" in low:
        return "6_gelu_tanh"
    if "layernorm" in low or "rmsnorm" in low:
        return "7_layernorm"
    if "embed" in low:
        return "8_embedding"
    if "partial_dw_reduce" in low:
        return "1b_splitk_or_ln_reduce"
    if "mx8_dualq" in low or "mx8_qrows" in low or "mx8_qcols" in low:
        return "1c_mxfp8_quant"
    if "ag_mx8_" in low:
        return "1a_core_mxfp8_gemm"
    if "ag_gemm_" in low or "bf16_dw_splitk" in low:
        return "1a_core_bf16_gemm"
    if any(
        t in low
        for t in ("mt_grad_accum", "loss_accum", "grad_sumsq", "opt_tick", "zipsr", "fp32_master", "zero_u32")
    ):
        return "9_grad_accum_opt"
    if "ag_add" in low or "add" in low:
        return "0_fanout_add"
    return "0_other"


def _profile_arm_kernels(
    *,
    arm: str,
    meta: dict[str, Any],
    batch_size: int,
    micro_steps: int,
    chunk_size: int,
    recompute_logits: bool,
    attn_fwd_cta_group: int | None = None,
    attn_bwd_persistent: bool | None = None,
    attn_nondet_dq: bool = False,
    label: str | None = None,
    reps: int = 3,
) -> dict[str, Any]:
    import sleek
    import sleek.ptx as _ptx
    from gpt2_124m_sleek import (
        SEQ_LEN,
        VOCAB_PADDED,
        VOCAB_SIZE,
        GPT2Config,
        build_gpt2_124m_trainer,
        prepare_gpt2_microbatch,
    )
    from sleek import CompiledAttention, CompiledKernel

    model_target = str(meta["model_target"])
    zipsr_target = str(meta["zipsr_target"])
    enable_pdl = bool(meta["enable_pdl"])
    tokens_per_step = int(batch_size) * SEQ_LEN * int(micro_steps)

    cfg = GPT2Config(
        precision_mode=arm,
        chunk_size=chunk_size,
        recompute_logits=recompute_logits,
    )
    trainer = build_gpt2_124m_trainer(
        cfg,
        batch_size=int(batch_size),
        micro_steps=int(micro_steps),
        single_graph_micro_steps=True,
        emb_state_fp32=True,
        cautious_2d_only=True,
        allow_tail_kahan=True,
        weight_mode="bf16_sr_noeco",
        act_grad_dtype="bfloat16",
        enable_pdl=enable_pdl,
        attn_nondet_dq=bool(attn_nondet_dq),
        attn_fwd_cta_group=attn_fwd_cta_group,
        attn_bwd_persistent=attn_bwd_persistent,
        use_wsd_schedule=True,
        seed=42,
        device="cuda",
        target=model_target,
        zipsr_target=zipsr_target,
        name=f"gpt2_124m_{label or arm}_kprof",
    )
    try:
        rng = np.random.default_rng(42)
        batches = []
        for _ in range(int(micro_steps)):
            x = rng.integers(0, VOCAB_SIZE, size=(int(batch_size), SEQ_LEN), dtype=np.int32)
            y = rng.integers(0, VOCAB_SIZE, size=(int(batch_size), SEQ_LEN), dtype=np.int32)
            batches.append(prepare_gpt2_microbatch(x, y, vocab_padded=VOCAB_PADDED))

        # Warmup outside profiling (record exact step-1 loss for parity check across FA4 variants!)
        s1_info = trainer.step(batches, return_loss=True)
        loss_s1 = float(s1_info.get("loss", float("nan"))) if isinstance(s1_info, dict) else float(s1_info)
        for _ in range(2):
            trainer.runner.full_accum_step()
        sleek.cuda.synchronize()

        # 1. Exact CUDAGraph full_accum_step timing (5 reps) vs eager micro-step timing (3 reps)
        ev0 = sleek.cuda.Event(enable_timing=True)
        ev1 = sleek.cuda.Event(enable_timing=True)
        graph_full_ms: list[float] = []
        for _ in range(5):
            ev0.record()
            trainer.runner.full_accum_step()
            ev1.record()
            ev1.synchronize()
            graph_full_ms.append(float(ev0.elapsed_time(ev1)))

        # Single micro-step captured graph vs eager (exact apples-to-apples!)
        if trainer.runner.runner.cuda_graph is None:
            trainer.runner.runner.capture(warmup=0)
        sleek.cuda.synchronize()
        micro_graph_ms: list[float] = []
        for _ in range(5):
            ev0.record()
            trainer.runner.runner.replay()
            ev1.record()
            ev1.synchronize()
            micro_graph_ms.append(float(ev0.elapsed_time(ev1)))

        micro_eager_ms: list[float] = []
        for _ in range(5):
            ev0.record()
            trainer.runner.runner.run_eager()
            ev1.record()
            ev1.synchronize()
            micro_eager_ms.append(float(ev0.elapsed_time(ev1)))

        # 2. Capture exact per-kernel hardware CUDA Events for `reps` eager micro-steps (unrolled, zero sync mid-step!)
        phase_state = {"phase": "init"}
        records: list[tuple[str, str, str, Any, Any]] = []  # (phase, name, sig, ev_s, ev_e)

        @contextlib.contextmanager
        def _reg_hook(label: str):
            prev = phase_state["phase"]
            phase_state["phase"] = label
            try:
                yield
            finally:
                phase_state["phase"] = prev

        orig_nk_launch = _ptx.NativeKernel.launch
        orig_ck_call = CompiledKernel.__call__
        orig_attn_call = CompiledAttention.__call__
        orig_attn_bwd = CompiledAttention.backward
        attn_depth = [0]

        def _wrapped_nk_launch(self, grid, block, args, *pos, **kw):
            if attn_depth[0] > 0:
                return orig_nk_launch(self, grid, block, args, *pos, **kw)
            s = sleek.cuda.Event(enable_timing=True)
            e = sleek.cuda.Event(enable_timing=True)
            s.record()
            out = orig_nk_launch(self, grid, block, args, *pos, **kw)
            e.record()
            sig = f"g={tuple(int(x) for x in grid)},b={tuple(int(x) for x in block)}"
            records.append((phase_state["phase"], str(self.name), sig, s, e))
            return out

        def _wrapped_ck_call(self, raster="N", *, stream=None, **tensors):
            if attn_depth[0] > 0:
                return orig_ck_call(self, raster, stream=stream, **tensors)
            launch_obj = self.prepare(raster, **tensors)
            s = sleek.cuda.Event(enable_timing=True)
            e = sleek.cuda.Event(enable_timing=True)
            s.record()
            out = launch_obj(stream=stream)
            e.record()
            records.append((phase_state["phase"], str(self.name), _shape_sig(tensors), s, e))
            return out

        def _wrapped_attn_call(self, q, k, v, *pos, **kw):
            s = sleek.cuda.Event(enable_timing=True)
            e = sleek.cuda.Event(enable_timing=True)
            attn_depth[0] += 1
            try:
                s.record()
                out = orig_attn_call(self, q, k, v, *pos, **kw)
                e.record()
            finally:
                attn_depth[0] -= 1
            sig = f"q={tuple(int(d) for d in q.shape)}" if hasattr(q, "shape") else "-"
            records.append((phase_state["phase"], f"{self.name}_fwd", sig, s, e))
            return out

        def _wrapped_attn_bwd(self, q, k, v, o, lse, do, *pos, **kw):
            s = sleek.cuda.Event(enable_timing=True)
            e = sleek.cuda.Event(enable_timing=True)
            attn_depth[0] += 1
            try:
                s.record()
                out = orig_attn_bwd(self, q, k, v, o, lse, do, *pos, **kw)
                e.record()
            finally:
                attn_depth[0] -= 1
            sig = f"q={tuple(int(d) for d in q.shape)}" if hasattr(q, "shape") else "-"
            records.append((phase_state["phase"], f"{self.name}_bwd", sig, s, e))
            return out

        _ptx.NativeKernel.launch = _wrapped_nk_launch  # type: ignore[method-assign]
        CompiledKernel.__call__ = _wrapped_ck_call  # type: ignore[method-assign]
        CompiledAttention.__call__ = _wrapped_attn_call  # type: ignore[method-assign]
        CompiledAttention.backward = _wrapped_attn_bwd  # type: ignore[method-assign]
        try:
            # 1 warmup eager pass with hooks off? Already warmed above; run `reps` profiled eager micro-steps!
            for _ in range(int(reps)):
                trainer.runner.runner.run_eager(region_hook=_reg_hook)
            sleek.cuda.synchronize()
        finally:
            _ptx.NativeKernel.launch = orig_nk_launch  # type: ignore[method-assign]
            CompiledKernel.__call__ = orig_ck_call  # type: ignore[method-assign]
            CompiledAttention.__call__ = orig_attn_call  # type: ignore[method-assign]
            CompiledAttention.backward = orig_attn_bwd  # type: ignore[method-assign]

        # 3. Also test PTX-PDL-off CUDAGraph replay (exact same binaries, NativeKernel.launch(..., pdl=False))
        #    to isolate whether CUDAGraph PDL edges are helping or hurting!
        pdl_off_graph_ms: list[float] = []
        pdl_off_edges = -1
        def _launch_no_pdl(self, grid, block, args, *pos, **kw):
            kw["pdl"] = False
            return orig_nk_launch(self, grid, block, args, *pos, **kw)

        _ptx.NativeKernel.launch = _launch_no_pdl  # type: ignore[method-assign]
        try:
            cap = sleek.cuda.Stream()
            cap.wait_stream(sleek.cuda.current_stream())
            g_nopdl = sleek.cuda.CUDAGraph()
            with sleek.cuda.graph(g_nopdl, stream=cap):
                trainer.runner.runner.run_eager()
            g_nopdl.upload(cap)
            sleek.cuda.current_stream().wait_stream(cap)
            pdl_off_edges = int(getattr(g_nopdl, "pdl_edges", -1))
            for _ in range(2):
                g_nopdl.replay()
            sleek.cuda.synchronize()
            for _ in range(5):
                ev0.record()
                g_nopdl.replay()
                ev1.record()
                ev1.synchronize()
                pdl_off_graph_ms.append(float(ev0.elapsed_time(ev1)))
        finally:
            _ptx.NativeKernel.launch = orig_nk_launch  # type: ignore[method-assign]

        # Aggregate exact per-kernel timings (average across `reps` micro-steps, scaled to full step = x micro_steps)
        by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        by_bucket: dict[str, dict[str, Any]] = defaultdict(lambda: {"ms": 0.0, "calls": 0})
        by_phase: dict[str, float] = defaultdict(float)
        total_micro_ms = 0.0
        for ph, nm, sig, es, ee in records:
            dt_ms = float(es.elapsed_time(ee))
            total_micro_ms += dt_ms
            by_phase[ph] += dt_ms
            bkt = _bucket_of(nm)
            by_bucket[bkt]["ms"] += dt_ms
            by_bucket[bkt]["calls"] += 1
            k = (ph, nm, sig)
            rec = by_key.get(k)
            if rec is None:
                rec = {"phase": ph, "name": nm, "sig": sig, "bucket": bkt, "ms_sum": 0.0, "calls": 0, "vals_us": []}
                by_key[k] = rec
            rec["ms_sum"] += dt_ms
            rec["calls"] += 1
            rec["vals_us"].append(dt_ms * 1e3)

        total_micro_ms /= float(reps)
        by_phase_avg = {k: round(v / float(reps), 3) for k, v in by_phase.items()}
        ranked = sorted(by_key.values(), key=lambda r: r["ms_sum"], reverse=True)

        top_kernels = []
        for idx, r in enumerate(ranked[:50], 1):
            ms_micro = r["ms_sum"] / float(reps)
            ms_step = ms_micro * float(micro_steps)
            calls_micro = r["calls"] / float(reps)
            avg_us = (r["ms_sum"] * 1e3) / float(r["calls"])
            med_us = float(statistics.median(r["vals_us"]))
            top_kernels.append(
                {
                    "rank": idx,
                    "phase": r["phase"],
                    "bucket": r["bucket"],
                    "name": r["name"],
                    "sig": r["sig"],
                    "pct_micro": round(100.0 * ms_micro / max(1e-9, total_micro_ms), 2),
                    "ms_per_micro": round(ms_micro, 3),
                    "ms_per_step": round(ms_step, 3),
                    "calls_per_micro": round(calls_micro, 1),
                    "avg_us": round(avg_us, 1),
                    "med_us": round(med_us, 1),
                }
            )

        buckets_out = {
            k: {
                "pct_micro": round(100.0 * (v["ms"] / float(reps)) / max(1e-9, total_micro_ms), 2),
                "ms_per_micro": round(v["ms"] / float(reps), 3),
                "ms_per_step": round((v["ms"] / float(reps)) * float(micro_steps), 3),
                "calls_per_micro": round(v["calls"] / float(reps), 1),
            }
            for k, v in sorted(by_bucket.items(), key=lambda kv: kv[1]["ms"], reverse=True)
        }

        gi = trainer.graph_info()
        eff_label = label or arm
        full_ms_med = float(statistics.median(graph_full_ms))
        out = {
            "arm": arm,
            "label": eff_label,
            "attn_fwd_cta_group": attn_fwd_cta_group,
            "attn_bwd_persistent": attn_bwd_persistent,
            "attn_nondet_dq": bool(attn_nondet_dq),
            "loss_s1": round(loss_s1, 6),
            "batch_size": int(batch_size),
            "micro_steps": int(micro_steps),
            "tokens_per_step": tokens_per_step,
            "tok_per_s": round(float(tokens_per_step) / max(1e-9, full_ms_med * 1e-3), 1),
            "graph_nodes": int(gi.get("graph_nodes", 0)),
            "pdl_edges": int(gi.get("pdl_edges", 0)),
            "full_graph_ms_per_step": round(full_ms_med, 3),
            "micro_graph_ms": round(float(statistics.median(micro_graph_ms)), 3),
            "micro_eager_ms": round(float(statistics.median(micro_eager_ms)), 3),
            "micro_graph_ptx_pdl_off_ms": round(float(statistics.median(pdl_off_graph_ms)), 3),
            "micro_graph_ptx_pdl_off_edges": pdl_off_edges,
            "micro_kernel_sum_ms": round(total_micro_ms, 3),
            "micro_launches": len(records) // int(reps),
            "micro_phase_ms": by_phase_avg,
            "buckets": buckets_out,
            "top50_kernels": top_kernels,
        }

        print(
            f"\n=== [KERNEL PROFILE {eff_label} BS={batch_size}x{micro_steps}] ===\n"
            f"  full_graph={out['full_graph_ms_per_step']:.2f}ms/step ({out['tok_per_s']:.0f} tok/s) | "
            f"loss_s1={out['loss_s1']:.6f} | "
            f"1-micro: eager={out['micro_eager_ms']:.2f}ms graph={out['micro_graph_ms']:.2f}ms "
            f"graph_ptx_pdl_off={out['micro_graph_ptx_pdl_off_ms']:.2f}ms | "
            f"kern_sum={out['micro_kernel_sum_ms']:.2f}ms ({out['micro_launches']} launches/micro) | "
            f"phases={out['micro_phase_ms']}",
            flush=True,
        )
        print("  BUCKETS (per 4-micro step):", flush=True)
        for bk, bv in buckets_out.items():
            print(
                f"    {bk:<24s}: {bv['pct_micro']:5.2f}% | {bv['ms_per_micro']:6.2f} ms/micro | "
                f"{bv['ms_per_step']:6.2f} ms/step | {bv['calls_per_micro']:5.1f} calls/micro",
                flush=True,
            )
        print("  TOP-25 KERNELS (by phase, name, shape):", flush=True)
        for tk in top_kernels[:25]:
            print(
                f"    #{tk['rank']:2d} {tk['pct_micro']:5.2f}% {tk['ms_per_micro']:6.2f}ms/u ({tk['ms_per_step']:6.2f}ms/st) "
                f"{tk['calls_per_micro']:4.0f}x {tk['avg_us']:6.1f}us [{tk['phase']:<4s}] {tk['name']} | {tk['sig']}",
                flush=True,
            )
        return out
    finally:
        trainer.close()
        sleek.cuda.empty_cache()


def run_profile_worker(
    bundle_dir: Path,
    *,
    batch_size: int | None = None,
    micro_steps: int | None = None,
    chunk_size: int | None = None,
    recompute_logits: bool | None = None,
    reps: int = 3,
) -> dict[str, Any]:
    import run_modal_gpt2_124m_wsd_4k as drv

    t0 = time.perf_counter()
    meta, work_cache, guard = drv._setup_airgapped_worker_env(Path(bundle_dir))
    try:
        from sleek import cuda

        props = cuda.get_device_properties()
        drv_v = cuda.driver_version()
        bs = int(meta["batch_size"]) if batch_size is None else int(batch_size)
        ms = int(meta["micro_steps"]) if micro_steps is None else int(micro_steps)
        cs = int(meta["chunk_size"]) if chunk_size is None else int(chunk_size)
        rec = bool(meta["recompute_logits"]) if recompute_logits is None else bool(recompute_logits)

        attn_matrix = meta.get("attn_matrix") or [
            [
                meta.get("attn_fwd_cta_group", None),
                meta.get("attn_bwd_persistent", None),
                bool(meta.get("attn_nondet_dq", False)),
            ]
        ]
        arms_out: dict[str, Any] = {}
        for arm in ("bf16", "mxfp8_hybrid"):
            if arm not in meta["arms"]:
                continue
            for cg, ps, nd in attn_matrix:
                cg_s = f"cg{cg}" if cg is not None else "cgDef"
                ps_s = ("pers1" if ps else "pers0") if ps is not None else "persDef"
                nd_s = "nd1" if nd else "nd0"
                key = arm if len(attn_matrix) == 1 else f"{arm}_{cg_s}_{ps_s}_{nd_s}"
                arms_out[key] = _profile_arm_kernels(
                    arm=arm,
                    meta=meta,
                    batch_size=bs,
                    micro_steps=ms,
                    chunk_size=cs,
                    recompute_logits=rec,
                    attn_fwd_cta_group=cg,
                    attn_bwd_persistent=ps,
                    attn_nondet_dq=bool(nd),
                    label=key,
                    reps=reps,
                )

        if len(arms_out) > 1:
            print("\n=== [B200 MATRIX SUMMARY] ===", flush=True)
            for k, v in arms_out.items():
                fa4_ms = v["buckets"].get("3_fa4_d64", {}).get("ms_per_step", 0.0)
                ln_ms = v["buckets"].get("7_layernorm", {}).get("ms_per_step", 0.0)
                gl_ms = v["buckets"].get("6_gelu_tanh", {}).get("ms_per_step", 0.0)
                print(
                    f"  {k:<28s} | step={v['full_graph_ms_per_step']:6.2f}ms ({v['tok_per_s']:8.0f} tok/s) | "
                    f"fa4={fa4_ms:5.1f}ms ln={ln_ms:4.1f}ms gelu={gl_ms:4.1f}ms | loss_s1={v['loss_s1']:.6f}",
                    flush=True,
                )

        if "torch" in sys.modules:
            raise RuntimeError("Zero-PyTorch invariant violated!")
        if guard["ptxas_calls"] != 0:
            raise RuntimeError(f"Air-gapped invariant violated: ptxas_calls={guard['ptxas_calls']}")

        return {
            "schema_version": "sleek_gpt2_124m_b200_kernel_profile.v1",
            "finished_utc": _now_utc_iso(),
            "gpu": props.name,
            "sm": f"sm_{props.major}{props.minor}",
            "vram_gib": round(props.total_memory / float(1 << 30), 2),
            "driver": f"{drv_v[0]}.{drv_v[1]}",
            "model_target": meta["model_target"],
            "zipsr_target": meta["zipsr_target"],
            "air_gapped_ptxas_calls": int(guard["ptxas_calls"]),
            "torch_loaded": False,
            "worker_elapsed_s": round(time.perf_counter() - t0, 2),
            "arms": arms_out,
        }
    finally:
        shutil.rmtree(work_cache, ignore_errors=True)


def dispatch_modal_profile(
    *,
    gpu: str,
    bundle_dir: Path,
    max_usd: float,
    out_json: Path,
) -> dict[str, Any]:
    import modal

    broot = Path(bundle_dir).resolve()
    if not (broot / "bundle_meta.json").is_file():
        raise FileNotFoundError(f"Missing bundle at {broot}")
    dst_self = broot / "exp" / Path(__file__).name
    if Path(__file__).resolve() != dst_self.resolve():
        shutil.copy2(Path(__file__).resolve(), dst_self)

    rate = PRICES_USD_PER_S[gpu]
    timeout_s = max(60, int(max_usd / rate) - 10)
    print(f"[MODAL KERNEL PROFILE] gpu={gpu} (${rate:.6f}/s) max_usd=${max_usd:.2f} timeout={timeout_s}s", flush=True)

    # Exact same base image + layers as run_modal_gpt2_124m_wsd_4k.py -> 0s image rebuild!
    img = (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.14")
        .pip_install("numpy>=2.0,<3")
        .add_local_dir(str(broot / "lib"), str(MODAL_RUNTIME_LIB_DIR), copy=True)
        .add_local_dir(str(broot / "pkg"), "/opt/sleek_pkg", copy=True)
        .add_local_dir(str(broot / "exp"), "/opt/zipsr_exp", copy=True)
        .add_local_dir(
            str(broot),
            "/opt/zipsr_bundle",
            copy=True,
            ignore=["pkg", "pkg/**", "exp", "exp/**", "lib", "lib/**"],
        )
        .env(
            {
                "PYTHONPATH": "/opt/sleek_pkg:/opt/zipsr_exp",
                "SLEEK_RUNTIME_LIBS": str(MODAL_RUNTIME_LIB_DIR / "libcute_dsl_runtime.so"),
                "SLEEK_DSL_BLOCK": "torch",
                "SLEEK_PTX_OFFLINE": "1",
                "SLEEK_AOT_OFFLINE": "1",
                "SLEEK_PRECOMPILED_ONLY": "1",
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2",
            }
        )
    )
    app = modal.App(f"sleek-gpt2-124m-kprof-{gpu.lower()}")

    @app.function(
        gpu=gpu,
        cpu=8.0,
        memory=32768,
        image=img,
        timeout=timeout_s,
        scaledown_window=2,
        max_containers=1,
        serialized=True,
    )
    def _remote_prof() -> dict[str, Any]:
        import sys as _sys
        from pathlib import Path as _P

        _sys.path.insert(0, "/opt/zipsr_exp")
        import profile_modal_b200_nsys as _mod

        return _mod.run_profile_worker(_P("/opt/zipsr_bundle"))

    t0 = time.perf_counter()
    status = "ok"
    res: dict[str, Any] | None = None
    try:
        with app.run():
            res = _remote_prof.remote()
    except Exception:
        status = "failed"
        raise
    finally:
        wall_s = time.perf_counter() - t0
        worker_s = float(res.get("worker_elapsed_s", 0.0)) if res else 0.0
        cost = round(wall_s * rate, 4)
        rec = {
            "ts": _now_utc_iso(),
            "run": "gpt2_124m_b200_kernel_profile",
            "gpu": gpu,
            "arms": ["bf16", "mxfp8_hybrid"],
            "max_steps": 5,
            "modal_wall_s": round(wall_s, 2),
            "worker_elapsed_s": round(worker_s, 2),
            "usd_per_s": rate,
            "modal_est_usd": cost,
            "status": status,
        }
        with BUDGET_LEDGER.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"[MODAL KERNEL PROFILE {gpu}] modal_wall_s={wall_s:.2f}s worker_elapsed_s={worker_s:.2f}s "
            f"modal_est_usd=${cost:.4f} (cap=${max_usd:.2f})",
            flush=True,
        )

    assert res is not None
    res["modal_wall_s"] = round(wall_s, 2)
    res["modal_est_usd"] = cost
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved B200 kernel profile -> {out_json}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Air-gapped Modal B200 per-kernel CUDA-Event profiler")
    ap.add_argument("--gpu", choices=("B200", "B300"), default=None)
    ap.add_argument("--local-smoke", action="store_true", default=False)
    ap.add_argument("--worker-bundle", type=Path, default=None)
    ap.add_argument("--max-usd", type=float, default=0.25)
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    if args.worker_bundle is not None:
        res = run_profile_worker(args.worker_bundle, reps=2)
        if args.out_json is not None:
            args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.local_smoke:
        import os as _os
        import subprocess as _sp

        import run_modal_gpt2_124m_wsd_4k as drv

        tmp_b = HERE / ".modal_bundle_gpt2_124m_kprof_smoke"
        prev_cvd = _os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            drv.build_bundle(
                tmp_b,
                arms=("bf16", "mxfp8_hybrid"),
                model_target="sm_120a",
                zipsr_target="sm_120a",
                batch_size=4,
                micro_steps=2,
                chunk_size=4096,
                recompute_logits=False,
                val_batch_size=4,
                val_chunk_size=4096,
                enable_pdl=True,
                calibrate_shapes=(),
            )
            env = dict(_os.environ)
            if prev_cvd is None:
                env.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                env["CUDA_VISIBLE_DEVICES"] = prev_cvd
            env["PYTHONPATH"] = f"{tmp_b / 'pkg'}:{tmp_b / 'exp'}"
            env["SLEEK_DSL_BLOCK"] = "torch"
            tmp_out = tmp_b / "smoke_out.json"
            _sp.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker-bundle", str(tmp_b), "--out-json", str(tmp_out)],
                check=True,
                env=env,
            )
            res = json.loads(tmp_out.read_text(encoding="utf-8"))
            print(
                f"\n[LOCAL KERNEL PROFILE SMOKE PASS] gpu={res['gpu']} arms={list(res['arms'].keys())} "
                f"ptxas_calls=0 torch_loaded=False worker_wall={res['worker_elapsed_s']}s",
                flush=True,
            )
        finally:
            shutil.rmtree(tmp_b, ignore_errors=True)
        return 0

    if args.gpu is not None:
        dispatch_modal_profile(
            gpu=args.gpu,
            bundle_dir=args.bundle,
            max_usd=args.max_usd,
            out_json=args.out_json,
        )
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
