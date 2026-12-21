#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Reproducible local Blackwell benchmark suite for standalone ``ZipSRAdamW``.

Measures five dimensions end-to-end (100% PyTorch-free with ``--torch-free``; optional PyTorch
comparison with ``--with-torch``) and writes structured JSON (default: ``results_rtx5070ti.json``):

  1. Cross-target PTX compile stats (0 B stack spills, register counts, ``cvt.rs.bf16x2`` presence)
     across all 5 Blackwell targets (``sm_120a``, ``sm_100f``, ``sm_103f``, ``sm_100a``, ``sm_103a``).
  2. Sub-ULP BF16 stagnation experiment (400 steps @ lr=2.5e-4, 31x below BF16 ULP at 1.0):
     BF16-RTN vs Masterless BF16-SR ``AdamW`` vs ``ZipSRAdamW(zipsr)``.
  3. 6-way Causal Transformer convergence sweep (4-layer causal Transformer, D=256, H=4, V=512,
     T=64, B=16, 350 steps, identical init/seed/tokens, single-``CUDAGraph`` step via ``ag.Trainer``):
       - ``adamw_fp32_master`` (12.00 B/p state)
       - ``adamw_bf16_rtn``    (8.00 B/p state — demonstrates BF16-RTN weight stalling)
       - ``adamw_bf16_sr``     (8.00 B/p state — masterless BF16 stochastic rounding)
       - ``zipsr_naive_rtn``   (1.0625 B/p state — demonstrates naive 4-bit state-space RTN degradation)
       - ``zipsr_update_sr``   (1.0625 B/p state — 4-bit preconditioner-space Update-SR)
       - ``zipsr_ze_eden``     (1.0625 B/p state — 4-bit ZE-EDEN calibration)
  4. L2-flushed ``time_graph`` throughput & effective HBM/GDDR bandwidth at 16.78M and 67.11M BF16
     parameters (plus ``torch.optim.AdamW(fused=True)``, ``sleek.torch.AdamW``, and
     ``TorchZipSRAdamW`` when ``--with-torch`` is set).
  5. "What Fits in 16 GB" full-step VRAM budget for 125M, 350M, and 1B Transformer training
     combining ``ZipSRAdamW`` + ``ag.linear_cross_entropy`` + ``ag.checkpoint`` (with live
     pure-CPU ``Trainer.plan_memory`` verification).

Usage:
  SLEEK_DSL_BLOCK=torch python bench_zipsr_adamw.py --torch-free
  python bench_zipsr_adamw.py --with-torch
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from zipsr_adamw import ZipSRAdamW, compile_zipsr_cubin

import sleek
import sleek.autograd as ag
from sleek._dtype import bf16_u16_to_f32, f32_to_bf16_u16
from sleek.autograd._sr_ptx import compile_adamw_bf16_sr_cubin

BLACKWELL_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f", "sm_100a", "sm_103a")


def _to_gpu_bf16(arr: np.ndarray) -> sleek.Tensor:
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).view(*arr.shape)


def _from_gpu_bf16(t: sleek.Tensor) -> np.ndarray:
    return bf16_u16_to_f32(t.view(sleek.uint16).cpu().numpy())


# --------------------------------------------------------------------------- 1. Cross-Target PTX Compile Stats


def bench_cross_target_compile() -> dict[str, Any]:
    """Compile ZipSR, ZE-EDEN, naive-RTN, AdamW-SR, and tick_u32 across all 5 Blackwell targets (0 B spills)."""
    print("\n=== 1. Cross-Target PTX Compile Stats (CPU, 0 B Spill Check) ===")
    out: dict[str, dict[str, Any]] = {}
    for tgt in BLACKWELL_TARGETS:
        expect_hw = tgt in ("sm_100a", "sm_103a")
        t_rec: dict[str, Any] = {"hw_cvt_rs_supported": expect_hw, "kernels": {}}
        for mode in ("zipsr", "ze_eden", "naive_rtn"):
            kname, cubin, stats, ptx = compile_zipsr_cubin(tgt, "bfloat16", "bfloat16", mode, True, False)
            assert stats["stack_bytes"] == 0 and stats["spill_stores"] == 0 and stats["spill_loads"] == 0
            has_hw = "cvt.rs.bf16x2" in ptx
            assert has_hw is expect_hw
            t_rec["kernels"][mode] = {
                "kernel_name": kname,
                "cubin_bytes": len(cubin),
                "regs": int(stats["regs"]),
                "stack_bytes": int(stats["stack_bytes"]),
                "has_hw_cvt_rs": has_hw,
            }
        kname_sr, cubin_sr, stats_sr, ptx_sr = compile_adamw_bf16_sr_cubin(tgt, "bfloat16")
        assert stats_sr["stack_bytes"] == 0
        has_hw_sr = "cvt.rs.bf16x2" in ptx_sr
        assert has_hw_sr is expect_hw
        t_rec["kernels"]["adamw_bf16_sr"] = {
            "kernel_name": kname_sr,
            "cubin_bytes": len(cubin_sr),
            "regs": int(stats_sr["regs"]),
            "stack_bytes": int(stats_sr["stack_bytes"]),
            "has_hw_cvt_rs": has_hw_sr,
        }
        kname_tk, cubin_tk, stats_tk, _ = ag.StaticArenaOptimizer.compile_tick_u32_cubin(tgt, True)
        assert stats_tk["stack_bytes"] == 0
        t_rec["kernels"]["tick_u32_clip"] = {
            "kernel_name": kname_tk,
            "cubin_bytes": len(cubin_tk),
            "regs": int(stats_tk["regs"]),
            "stack_bytes": int(stats_tk["stack_bytes"]),
        }
        out[tgt] = t_rec
        print(
            f"  {tgt:8s}: zipsr={t_rec['kernels']['zipsr']['regs']}r/0B, "
            f"ze_eden={t_rec['kernels']['ze_eden']['regs']}r/0B, "
            f"adamw_sr={t_rec['kernels']['adamw_bf16_sr']['regs']}r/0B, "
            f"cvt.rs.bf16x2={expect_hw}"
        )
    return out


# --------------------------------------------------------------------------- 2. Sub-ULP BF16 Stagnation


def bench_sub_ulp_stagnation() -> dict[str, Any]:
    """400-step sub-ULP BF16 update test (lr=2.5e-4, 31.25x below BF16 ULP 7.8125e-3 at 1.0)."""
    print("\n=== 2. Sub-ULP BF16 Stagnation Experiment (400 steps @ lr=2.5e-4) ===")
    n = 16384
    steps = 400
    lr = 2.5e-4
    ulp_at_1 = 2.0**-7  # 7.8125e-3
    w0 = np.ones(n, dtype=np.float32)
    g_gpu = _to_gpu_bf16(np.ones(n, dtype=np.float32))

    p_rtn = _to_gpu_bf16(w0)
    p_sr = _to_gpu_bf16(w0)
    p_zip = _to_gpu_bf16(w0)

    opt_rtn = ag.AdamW({"w": p_rtn}, lr=lr, weight_decay=0.0, master_weights=False, stochastic_rounding=False)
    opt_sr = ag.AdamW({"w": p_sr}, lr=lr, weight_decay=0.0, master_weights=False, stochastic_rounding=True, seed=11)
    opt_zip = ZipSRAdamW({"w": p_zip}, lr=lr, weight_decay=0.0, mode="zipsr", stochastic_rounding=True, seed=11)

    sample_steps: list[int] = [0]
    traj = {"expected": [1.0], "bf16_rtn": [1.0], "adamw_bf16_sr": [1.0], "zipsr_update_sr": [1.0]}

    for s in range(1, steps + 1):
        opt_rtn.step({"w": g_gpu})
        opt_sr.step({"w": g_gpu})
        opt_zip.step({"w": g_gpu})
        if s % 20 == 0:
            sleek.cuda.synchronize()
            sample_steps.append(s)
            traj["expected"].append(round(1.0 - s * lr, 6))
            traj["bf16_rtn"].append(round(float(np.mean(_from_gpu_bf16(p_rtn))), 6))
            traj["adamw_bf16_sr"].append(round(float(np.mean(_from_gpu_bf16(p_sr))), 6))
            traj["zipsr_update_sr"].append(round(float(np.mean(_from_gpu_bf16(p_zip))), 6))

    sleek.cuda.synchronize()
    expected_final = 1.0 - steps * lr
    m_rtn = float(np.mean(_from_gpu_bf16(p_rtn)))
    m_sr = float(np.mean(_from_gpu_bf16(p_sr)))
    m_zip = float(np.mean(_from_gpu_bf16(p_zip)))
    print(
        f"  expected={expected_final:.4f} | bf16_rtn={m_rtn:.5f} (stalled!) | "
        f"adamw_sr={m_sr:.5f} (err={abs(m_sr - expected_final):.5f}) | "
        f"zipsr={m_zip:.5f} (err={abs(m_zip - expected_final):.5f})"
    )
    return {
        "n": n,
        "steps": steps,
        "lr": lr,
        "bf16_ulp_at_1": ulp_at_1,
        "ulp_over_lr_ratio": round(ulp_at_1 / lr, 2),
        "expected_final": expected_final,
        "bf16_rtn_final_mean": round(m_rtn, 6),
        "adamw_bf16_sr_final_mean": round(m_sr, 6),
        "zipsr_update_sr_final_mean": round(m_zip, 6),
        "sample_steps": sample_steps,
        "trajectories": traj,
    }


# --------------------------------------------------------------------------- 3. 6-Way Causal Transformer Sweep


def _generate_structured_token_batches(
    *,
    num_batches: int,
    batch_size: int,
    seq_len: int,
    vocab: int,
    seed: int = 2026,
) -> list[dict[str, np.ndarray]]:
    """Deterministic Zipfian/power-law Markov + prefix-copy corpus (stress-tests rare-token v~0 & sub-ULP LR)."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, vocab + 1, dtype=np.float64)
    zipf = ranks ** (-1.15)
    zipf /= zipf.sum()
    n_next = 4
    trans = rng.choice(vocab, size=(vocab, n_next), p=zipf).astype(np.int32)
    probs = np.array([0.52, 0.26, 0.14, 0.08], dtype=np.float64)

    batches: list[dict[str, np.ndarray]] = []
    m_tok = batch_size * seq_len
    for _ in range(num_batches):
        seqs = np.empty((batch_size, seq_len + 1), dtype=np.int32)
        starts = rng.choice(vocab, size=batch_size, p=zipf).astype(np.int32)
        for b in range(batch_size):
            tok = int(starts[b])
            seqs[b, 0] = tok
            # First half: Zipfian Markov transitions; second half: 50% copy from earlier prefix (induction task)
            split = seq_len // 2
            for t in range(1, seq_len + 1):
                if t > split and (t - split) < split and (b % 2 == 0):
                    tok = int(seqs[b, t - split])
                else:
                    choice = int(rng.choice(n_next, p=probs))
                    tok = int(trans[tok, choice])
                seqs[b, t] = tok
        ids = seqs[:, :-1].reshape(m_tok).astype(np.int32)
        targets = seqs[:, 1:].reshape(m_tok).astype(np.int32)
        offs, pos = ag.prepare_embedding_segments(ids, vocab_size=vocab)
        batches.append(
            {
                "token_ids": ids,
                "targets": targets,
                "emb_offsets": offs,
                "emb_pos": pos,
            }
        )
    return batches


def bench_transformer_convergence_sweep(*, steps: int = 500) -> dict[str, Any]:
    """6-way causal Transformer convergence sweep (4-layer, D=256, H=4, V=512, T=64, B=16, single-CUDAGraph)."""
    print(f"\n=== 3. 6-Way Zipfian Causal Transformer Convergence Sweep (L=4, D=256, H=4, V=512, T=64, B=16, {steps} steps) ===")
    n_layers = 4
    bsz, seq_len, n_heads, head_dim = 16, 64, 4, 64
    d_model = n_heads * head_dim  # 256
    d_ff = 512
    vocab = 512
    m_tok = bsz * seq_len  # 1024
    base_lr = 4.0e-4
    min_lr = 4.0e-5
    warmup_steps = 25
    betas = (0.9, 0.95)
    eps = 1e-8
    wd = 0.01
    max_grad_norm = 1.0
    num_batches = 64

    cos_np, sin_np = ag.rope_cos_sin(seq_len=seq_len, head_dim=head_dim)
    batches_cpu = _generate_structured_token_batches(
        num_batches=num_batches, batch_size=bsz, seq_len=seq_len, vocab=vocab, seed=2026
    )
    batches_gpu = [{k: sleek.from_numpy(v).to("cuda") for k, v in b.items()} for b in batches_cpu]

    rng = np.random.default_rng(777)
    sd, sf = 1.0 / math.sqrt(d_model), 1.0 / math.sqrt(d_ff)
    init_params: dict[str, np.ndarray] = {
        "emb": (rng.standard_normal((vocab, d_model)) * 0.1).astype(np.float32),
        "wn_final": np.ones((d_model,), dtype=np.float32),
        "w_head": (rng.standard_normal((vocab, d_model)) * sd).astype(np.float32),
    }
    for li in range(n_layers):
        init_params[f"wn1_{li}"] = np.ones((d_model,), dtype=np.float32)
        init_params[f"wq_{li}"] = (rng.standard_normal((d_model, d_model)) * sd).astype(np.float32)
        init_params[f"wk_{li}"] = (rng.standard_normal((d_model, d_model)) * sd).astype(np.float32)
        init_params[f"wv_{li}"] = (rng.standard_normal((d_model, d_model)) * sd).astype(np.float32)
        init_params[f"wo_{li}"] = (rng.standard_normal((d_model, d_model)) * (sd / math.sqrt(2 * n_layers))).astype(np.float32)
        init_params[f"wn2_{li}"] = np.ones((d_model,), dtype=np.float32)
        init_params[f"wg_{li}"] = (rng.standard_normal((d_ff, d_model)) * sd).astype(np.float32)
        init_params[f"wu_{li}"] = (rng.standard_normal((d_ff, d_model)) * sd).astype(np.float32)
        init_params[f"wd_{li}"] = (rng.standard_normal((d_model, d_ff)) * (sf / math.sqrt(2 * n_layers))).astype(np.float32)

    total_params = sum(int(v.size) for v in init_params.values())

    def _tf_layer(h, cos_t, sin_t, wn1, wq, wk, wv, wo, wn2, wg, wu, wd):
        n1 = ag.rms_norm(h, wn1)
        q = ag.transpose(ag.reshape(ag.linear(n1, wq), (bsz, seq_len, n_heads, head_dim)), 1, 2)
        k = ag.transpose(ag.reshape(ag.linear(n1, wk), (bsz, seq_len, n_heads, head_dim)), 1, 2)
        val = ag.transpose(ag.reshape(ag.linear(n1, wv), (bsz, seq_len, n_heads, head_dim)), 1, 2)
        q = ag.rope(q, cos_t, sin_t)
        k = ag.rope(k, cos_t, sin_t)
        ao = ag.attention(q, k, val, causal=True)
        ao = ag.reshape(ag.transpose(ao, 1, 2), (m_tok, d_model))
        h_mid = h + ag.linear(ao, wo)
        n2 = ag.rms_norm(h_mid, wn2)
        mlp = ag.linear(ag.silu(ag.linear(n2, wg)) * ag.linear(n2, wu), wd)
        return h_mid + mlp

    def transformer_loss(token_ids, targets, emb_offsets, emb_pos, cos_t, sin_t, emb, **w):
        with ag.region("embed"):
            h = ag.embedding(emb, token_ids, offsets=emb_offsets, pos=emb_pos)
        for li in range(n_layers):
            h = ag.checkpoint(
                _tf_layer,
                h,
                cos_t,
                sin_t,
                w[f"wn1_{li}"],
                w[f"wq_{li}"],
                w[f"wk_{li}"],
                w[f"wv_{li}"],
                w[f"wo_{li}"],
                w[f"wn2_{li}"],
                w[f"wg_{li}"],
                w[f"wu_{li}"],
                w[f"wd_{li}"],
                name=f"layer_{li}",
                recompute=False,
            )
        with ag.region("lm_head"):
            hn = ag.rms_norm(h, w["wn_final"])
            return ag.cross_entropy(ag.linear(hn, w["w_head"]), targets)

    batch_specs = {
        "token_ids": ((m_tok,), "int32"),
        "targets": ((m_tok,), "int32"),
        "emb_offsets": ((vocab + 1,), "int32"),
        "emb_pos": ((m_tok,), "int32"),
    }
    static_in = {
        "cos_t": sleek.from_numpy(cos_np).to("cuda"),
        "sin_t": sleek.from_numpy(sin_np).to("cuda"),
    }

    configs: list[tuple[str, str, Any]] = [
        (
            "adamw_fp32_master",
            "AdamW (FP32 master, 12 B/p)",
            lambda p: ag.AdamW(
                p, lr=base_lr, betas=betas, eps=eps, weight_decay=wd, max_grad_norm=max_grad_norm, master_weights=True
            ),
        ),
        (
            "adamw_bf16_rtn",
            "AdamW BF16-RTN (8 B/p, no SR)",
            lambda p: ag.AdamW(
                p,
                lr=base_lr,
                betas=betas,
                eps=eps,
                weight_decay=wd,
                max_grad_norm=max_grad_norm,
                master_weights=False,
                stochastic_rounding=False,
            ),
        ),
        (
            "adamw_bf16_sr",
            "AdamW BF16-SR (8 B/p, masterless SR)",
            lambda p: ag.AdamW(
                p,
                lr=base_lr,
                betas=betas,
                eps=eps,
                weight_decay=wd,
                max_grad_norm=max_grad_norm,
                master_weights=False,
                stochastic_rounding=True,
                seed=42,
            ),
        ),
        (
            "zipsr_naive_rtn",
            "4-bit Naive State-RTN (1.0625 B/p)",
            lambda p: ZipSRAdamW(
                p,
                lr=base_lr,
                betas=betas,
                eps=eps,
                weight_decay=wd,
                max_grad_norm=max_grad_norm,
                mode="naive_rtn",
                stochastic_rounding=True,
                seed=42,
            ),
        ),
        (
            "zipsr_update_sr",
            "ZipSR-AdamW Update-SR (1.0625 B/p)",
            lambda p: ZipSRAdamW(
                p,
                lr=base_lr,
                betas=betas,
                eps=eps,
                weight_decay=wd,
                max_grad_norm=max_grad_norm,
                mode="zipsr",
                stochastic_rounding=True,
                seed=42,
            ),
        ),
        (
            "zipsr_ze_eden",
            "ZipSR-AdamW ZE-EDEN (1.0625 B/p)",
            lambda p: ZipSRAdamW(
                p,
                lr=base_lr,
                betas=betas,
                eps=eps,
                weight_decay=wd,
                max_grad_norm=max_grad_norm,
                mode="ze_eden",
                stochastic_rounding=True,
                seed=42,
            ),
        ),
    ]

    runs: dict[str, Any] = {}
    for key, label, opt_factory in configs:
        params_gpu = {
            k: (_to_gpu_bf16(arr) if arr.ndim == 2 else sleek.from_numpy(arr.copy()).to("cuda"))
            for k, arr in init_params.items()
        }
        tr = ag.Trainer(
            transformer_loss,
            params=params_gpu,
            batch_specs=batch_specs,
            static_inputs=static_in,
            lr=base_lr,
            warmup_steps=warmup_steps,
            total_steps=steps,
            min_lr=min_lr,
            optimizer=opt_factory,
            name=f"tf4l_{key}",
        )
        all_losses: list[float] = []
        sampled: list[dict[str, float | int]] = []
        step_times_ms: list[float] = []
        for s in range(1, steps + 1):
            t0 = time.perf_counter()
            loss = tr.step(batches_gpu[(s - 1) % num_batches])
            if s > 5:
                step_times_ms.append((time.perf_counter() - t0) * 1000.0)
            all_losses.append(loss)
            if s == 1 or s % 10 == 0 or s == steps:
                sampled.append({"step": s, "loss": round(loss, 5)})

        sleek.cuda.synchronize()
        epoch_mean = float(np.mean(all_losses[-num_batches:]))
        opt_bytes = int(tr.optimizer.state_bytes)
        runs[key] = {
            "label": label,
            "optimizer_state_bytes": opt_bytes,
            "bytes_per_param": round(opt_bytes / total_params, 4),
            "initial_loss": round(all_losses[0], 5),
            "final_loss": round(all_losses[-1], 5),
            "final_epoch_mean_loss": round(epoch_mean, 5),
            "median_step_ms": round(float(np.median(step_times_ms)), 3),
            "graph_nodes": int(tr.summary()["graph_nodes"] or 0),
            "trajectory": sampled,
        }
        print(
            f"  {key:20s}: state={opt_bytes / (1 << 20):6.2f} MiB ({opt_bytes / total_params:6.3f} B/p) | "
            f"loss {all_losses[0]:.4f} -> {epoch_mean:.4f} (final={all_losses[-1]:.4f}) | "
            f"{runs[key]['median_step_ms']:.2f} ms/step"
        )
        del tr, params_gpu
        sleek.cuda.empty_cache()

    ref_loss = runs["adamw_fp32_master"]["final_epoch_mean_loss"]
    ref_bytes = runs["adamw_fp32_master"]["optimizer_state_bytes"]
    for key, rec in runs.items():
        rec["gap_vs_fp32_master"] = round(rec["final_epoch_mean_loss"] - ref_loss, 5)
        rec["compression_vs_fp32_x"] = round(ref_bytes / max(1, rec["optimizer_state_bytes"]), 2)

    return {
        "model": {
            "layers": n_layers,
            "d_model": d_model,
            "d_ff": d_ff,
            "heads": n_heads,
            "head_dim": head_dim,
            "vocab": vocab,
            "seq_len": seq_len,
            "batch_size": bsz,
            "total_params": total_params,
        },
        "hyperparams": {
            "steps": steps,
            "lr": base_lr,
            "min_lr": min_lr,
            "warmup_steps": warmup_steps,
            "betas": list(betas),
            "eps": eps,
            "weight_decay": wd,
            "max_grad_norm": max_grad_norm,
            "num_batches": num_batches,
        },
        "runs": runs,
    }


# --------------------------------------------------------------------------- 4. Throughput & Effective Bandwidth


def _time_sleek_optimizer(opt: Any, g_gpu: sleek.Tensor, *, label: str, flush_l2_mb: int = 64) -> dict[str, Any]:
    opt.prepare({"w": g_gpu})
    rep = sleek.cuda.time_graph(
        lambda: opt.step({"w": g_gpu}),
        warmup=5,
        reps=25,
        graph_iters=1,
        flush_l2_mb=flush_l2_mb,
        label=label,
    )
    return {
        "median_us": round(float(rep.median_us), 2),
        "min_us": round(float(rep.min_us), 2),
        "p95_us": round(float(rep.p95_us), 2),
    }


def _time_torch_optimizer(fn: Any, *, flush_l2_mb: int = 64, warmup: int = 5, reps: int = 25) -> dict[str, Any]:
    import torch

    flush_buf = torch.empty((flush_l2_mb * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda")
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        fn()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cap_stream):
        fn()
    for _ in range(warmup):
        flush_buf.zero_()
        g.replay()
    torch.cuda.synchronize()

    times_us: list[float] = []
    for _ in range(reps):
        flush_buf.zero_()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        times_us.append(float(e0.elapsed_time(e1)) * 1000.0)
    arr = np.asarray(times_us, dtype=np.float64)
    return {
        "median_us": round(float(np.median(arr)), 2),
        "min_us": round(float(np.min(arr)), 2),
        "p95_us": round(float(np.percentile(arr, 95)), 2),
    }


def bench_throughput_and_bandwidth(*, with_torch: bool) -> dict[str, Any]:
    """L2-flushed time_graph throughput & effective bandwidth at 16.78M and 67.11M BF16 params."""
    print(f"\n=== 4. L2-Flushed Throughput & Effective Bandwidth (with_torch={with_torch}) ===")
    results: dict[str, Any] = {}
    for label_sz, shape in (("16.78M", (4096, 4096)), ("67.11M", (8192, 8192))):
        n_params = int(math.prod(shape))
        print(f"  -- Size {label_sz} ({shape[0]}x{shape[1]} = {n_params:,} BF16 params) --")
        size_rec: dict[str, Any] = {"shape": list(shape), "params": n_params, "variants": {}}

        sleek_specs: list[tuple[str, float, Any]] = [
            (
                "adamw_fp32_master",
                28.0,  # 2B write p + 2B read g + 8B R/W master + 8B R/W m + 8B R/W v
                lambda w: ag.AdamW({"w": w}, lr=1e-3, weight_decay=0.01, master_weights=True, stochastic_rounding=False),
            ),
            (
                "adamw_bf16_sr",
                22.0,  # 4B R/W p + 2B read g + 8B R/W m + 8B R/W v
                lambda w: ag.AdamW({"w": w}, lr=1e-3, weight_decay=0.01, master_weights=False, stochastic_rounding=True),
            ),
            (
                "zipsr_update_sr",
                8.125,  # 4B R/W p + 2B read g + 2B R/W m_q/v_q + 0.125B R/W scales
                lambda w: ZipSRAdamW({"w": w}, lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True),
            ),
            (
                "zipsr_ze_eden",
                8.125,
                lambda w: ZipSRAdamW({"w": w}, lr=1e-3, weight_decay=0.01, mode="ze_eden", stochastic_rounding=True),
            ),
        ]

        g_gpu = sleek.full(shape, 1e-3, dtype=sleek.float32, device="cpu")
        g_bf16 = _to_gpu_bf16(g_gpu.numpy())
        for vname, traffic_bpp, make_opt in sleek_specs:
            w_bf16 = _to_gpu_bf16(np.full(shape, 0.5, dtype=np.float32))
            opt = make_opt(w_bf16)
            t = _time_sleek_optimizer(opt, g_bf16, label=f"{label_sz}_{vname}", flush_l2_mb=64)
            med_us = t["median_us"]
            gb_s = (n_params * traffic_bpp / 1e9) / (med_us / 1e6)
            b_params_s = (n_params / 1e9) / (med_us / 1e6)
            rec = {
                **t,
                "state_bytes": int(opt.state_bytes),
                "state_bytes_per_param": round(opt.state_bytes / n_params, 4),
                "traffic_bytes_per_param": traffic_bpp,
                "eff_bandwidth_gb_s": round(gb_s, 1),
                "billion_params_per_s": round(b_params_s, 2),
            }
            size_rec["variants"][vname] = rec
            print(
                f"    {vname:26s}: {med_us:7.2f} us | {gb_s:6.1f} GB/s | "
                f"{b_params_s:5.2f} B params/s | state={opt.state_bytes / (1 << 20):6.1f} MiB"
            )
            del opt, w_bf16
            sleek.cuda.empty_cache()
        del g_bf16
        sleek.cuda.empty_cache()

        if with_torch:
            import torch
            from zipsr_adamw import TorchZipSRAdamW

            import sleek.torch as st

            torch_specs: list[tuple[str, torch.dtype, float, Any]] = [
                (
                    "torch_fused_adamw_fp32",
                    torch.float32,
                    28.0,  # 8B R/W p + 4B read g + 8B R/W m + 8B R/W v
                    lambda p: torch.optim.AdamW([p], lr=1e-3, weight_decay=0.01, fused=True, capturable=True),
                ),
                (
                    "torch_fused_adamw_bf16",
                    torch.bfloat16,
                    14.0,  # PyTorch fused BF16 stores BF16 moments (4B p + 2B g + 8B m/v; suffers RTN stall!)
                    lambda p: torch.optim.AdamW([p], lr=1e-3, weight_decay=0.01, fused=True, capturable=True),
                ),
                (
                    "sleek_torch_adamw_sr",
                    torch.bfloat16,
                    22.0,
                    lambda p: st.AdamW([p], lr=1e-3, weight_decay=0.01, master_weights=False, stochastic_rounding=True),
                ),
                (
                    "sleek_torch_zipsr",
                    torch.bfloat16,
                    8.125,
                    lambda p: TorchZipSRAdamW([p], lr=1e-3, weight_decay=0.01, mode="zipsr", stochastic_rounding=True),
                ),
            ]
            for vname, tdt, traffic_bpp, make_opt in torch_specs:
                p = torch.full(shape, 0.5, dtype=tdt, device="cuda", requires_grad=True)
                p.grad = torch.full(shape, 1e-3, dtype=tdt, device="cuda")
                opt = make_opt(p)
                if hasattr(opt, "prepare"):
                    opt.prepare()
                t = _time_torch_optimizer(opt.step, flush_l2_mb=64)
                med_us = t["median_us"]
                gb_s = (n_params * traffic_bpp / 1e9) / (med_us / 1e6)
                b_params_s = (n_params / 1e9) / (med_us / 1e6)
                if hasattr(opt, "state_bytes"):
                    st_bytes = int(opt.state_bytes)
                else:
                    st_bytes = sum(
                        int(v.numel()) * int(v.element_size())
                        for sd in opt.state.values()
                        for v in sd.values()
                        if isinstance(v, torch.Tensor)
                    )
                rec = {
                    **t,
                    "state_bytes": st_bytes,
                    "state_bytes_per_param": round(st_bytes / n_params, 4),
                    "traffic_bytes_per_param": traffic_bpp,
                    "eff_bandwidth_gb_s": round(gb_s, 1),
                    "billion_params_per_s": round(b_params_s, 2),
                }
                size_rec["variants"][vname] = rec
                print(
                    f"    {vname:26s}: {med_us:7.2f} us | {gb_s:6.1f} GB/s | "
                    f"{b_params_s:5.2f} B params/s | state={st_bytes / (1 << 20):6.1f} MiB"
                )
                del opt, p
                torch.cuda.empty_cache()

        fp32_us = size_rec["variants"]["adamw_fp32_master"]["median_us"]
        for vrec in size_rec["variants"].values():
            vrec["speedup_vs_fp32_master"] = round(fp32_us / max(1e-6, vrec["median_us"]), 2)
        results[label_sz] = size_rec
    return results


# --------------------------------------------------------------------------- 5. "What Fits in 16 GB" VRAM Budget


def bench_16gb_vram_budget() -> dict[str, Any]:
    """Exact analytical + live CPU Trainer.plan_memory VRAM budget for 125M, 350M, and 1B Transformers on 16 GiB."""
    print("\n=== 5. 'What Fits in 16 GB' Full-Step VRAM Budget (ZipSR + LinearCrossEntropy + Checkpoint) ===")
    gib = float(1 << 30)
    vram_limit_gib = 16.0
    usable_gib = 15.2  # reserving ~0.8 GiB for CUDA context/driver

    # A. Live pure-CPU Trainer.plan_memory verification on a traced Transformer + 32K LM head
    def _traced_lm(x, tg, wn, wg, wu, wd, w_head):
        h = ag.rms_norm(x, wn)
        mlp = ag.linear(ag.silu(ag.linear(h, wg)) * ag.linear(h, wu), wd)
        return ag.cross_entropy(ag.linear(x + mlp, w_head), tg)

    p_specs = {
        "wn": ((1024,), "float32"),
        "wg": ((2816, 1024), "bfloat16"),
        "wu": ((2816, 1024), "bfloat16"),
        "wd": ((1024, 2816), "bfloat16"),
        "w_head": ((32768, 1024), "bfloat16"),
    }
    b_specs = {"x": ((1024, 1024), "bfloat16"), "tg": ((1024,), "int32")}
    plan_fp32_raw = ag.Trainer.plan_memory(
        _traced_lm, param_specs=p_specs, batch_specs=b_specs, optimizer="adamw", optimize=False, device="rtx5070ti"
    )
    plan_zipsr_opt = ag.Trainer.plan_memory(
        _traced_lm, param_specs=p_specs, batch_specs=b_specs, optimizer=ZipSRAdamW, optimize=True, device="rtx5070ti"
    )
    traced_verification = {
        "fp32_materialized_logits": {
            "optimizer_state_mib": round(plan_fp32_raw["optimizer_state_bytes"] / (1 << 20), 2),
            "slab_peak_mib": round(plan_fp32_raw["slab_peak_bytes"] / (1 << 20), 2),
            "total_accounted_mib": round(plan_fp32_raw["total_accounted_bytes"] / (1 << 20), 2),
        },
        "zipsr_fused_lce": {
            "optimizer_state_mib": round(plan_zipsr_opt["optimizer_state_bytes"] / (1 << 20), 2),
            "slab_peak_mib": round(plan_zipsr_opt["slab_peak_bytes"] / (1 << 20), 2),
            "total_accounted_mib": round(plan_zipsr_opt["total_accounted_bytes"] / (1 << 20), 2),
        },
        "total_reduction_x": round(
            plan_fp32_raw["total_accounted_bytes"] / max(1, plan_zipsr_opt["total_accounted_bytes"]), 2
        ),
    }

    # B. Full-model analytical VRAM budgets for 125M, 350M, and 1.2B (Llama-3.2-1B) Transformers (BF16 params & grads)
    models = [
        {"name": "125M", "layers": 12, "d": 768, "h": 12, "hkv": 12, "dff": 2048, "v": 50257, "tied": True, "b": 4, "t": 1024},
        {"name": "350M", "layers": 24, "d": 1024, "h": 16, "hkv": 16, "dff": 2816, "v": 50257, "tied": True, "b": 2, "t": 1024},
        {"name": "1.2B", "layers": 16, "d": 2048, "h": 32, "hkv": 8, "dff": 8192, "v": 128256, "tied": True, "b": 2, "t": 1024},
    ]

    model_budgets: list[dict[str, Any]] = []
    for cfg in models:
        L, D, H, Hkv, Dff, V, B, T = (
            cfg["layers"],
            cfg["d"],
            cfg["h"],
            cfg["hkv"],
            cfg["dff"],
            cfg["v"],
            cfg["b"],
            cfg["t"],
        )
        dh = D // H
        # Exact Llama/SwiGLU parameter count (tied vs untied lm_head)
        per_layer = (
            D * (H * dh)  # q
            + D * (Hkv * dh)  # k
            + D * (Hkv * dh)  # v
            + (H * dh) * D  # o
            + 3 * D * Dff  # gate, up, down
            + 2 * D  # 2x RMSNorm
        )
        n_emb = V * D if cfg["tied"] else 2 * V * D
        n_params = n_emb + L * per_layer + D
        m_tok = B * T

        params_b = n_params * 2
        grads_b = n_params * 2
        # Uncheckpointed activation bytes across L layers (BF16 intermediates: Q/K/V/O + MLP gate/up/act + norms)
        act_per_layer_b = m_tok * (4 * D + 2 * (Hkv * dh) + 3 * Dff) * 2
        act_unckpt_b = L * act_per_layer_b
        # Checkpointed static slab: boundary residuals (L * m_tok * D * 2) + 1 active layer peak (~2 * act_per_layer_b)
        act_ckpt_slab_b = L * m_tok * D * 2 + 2 * act_per_layer_b
        # Materialized FP32 logits + d_logits: 2 * m_tok * V * 4 bytes
        logits_mat_b = 2 * m_tok * V * 4
        # Chunked fused linear_cross_entropy (chunk_size=256): 2 * 256 * V * 4 bytes
        logits_lce_b = 2 * min(256, m_tok) * V * 4

        opt_fp32_b = n_params * 12
        opt_sr_b = n_params * 8
        opt_zipsr_b = math.ceil(n_params * 1.0625)

        def _entry(
            opt_b: int,
            act_b: int,
            logit_b: int,
            *,
            p_b: int = params_b,
            g_b: int = grads_b,
        ) -> dict[str, Any]:
            tot = p_b + g_b + opt_b + act_b + logit_b
            return {
                "params_gib": round(p_b / gib, 3),
                "grads_gib": round(g_b / gib, 3),
                "optimizer_gib": round(opt_b / gib, 3),
                "activations_gib": round(act_b / gib, 3),
                "logits_gib": round(logit_b / gib, 3),
                "total_gib": round(tot / gib, 3),
                "fits_16gb": (tot / gib) <= usable_gib,
            }

        row = {
            "name": cfg["name"],
            "params_m": round(n_params / 1e6, 1),
            "config": cfg,
            "fp32_master_materialized": _entry(opt_fp32_b, act_unckpt_b, logits_mat_b),
            "adamw_sr_lce_ckpt": _entry(opt_sr_b, act_ckpt_slab_b, logits_lce_b),
            "zipsr_lce_ckpt": _entry(opt_zipsr_b, act_ckpt_slab_b, logits_lce_b),
        }
        model_budgets.append(row)
        print(
            f"  {cfg['name']:4s} ({row['params_m']:6.1f}M, B={B}xT={T}, V={V:,}): "
            f"FP32+mat={row['fp32_master_materialized']['total_gib']:5.2f} GiB "
            f"({'FIT' if row['fp32_master_materialized']['fits_16gb'] else 'OOM'}) -> "
            f"AdamW-SR+LCE+ckpt={row['adamw_sr_lce_ckpt']['total_gib']:5.2f} GiB "
            f"({'FIT' if row['adamw_sr_lce_ckpt']['fits_16gb'] else 'OOM'}) -> "
            f"ZipSR+LCE+ckpt={row['zipsr_lce_ckpt']['total_gib']:5.2f} GiB "
            f"({'FIT' if row['zipsr_lce_ckpt']['fits_16gb'] else 'OOM'})"
        )

    return {
        "target_vram_gib": vram_limit_gib,
        "usable_vram_gib": usable_gib,
        "traced_plan_memory_verification": traced_verification,
        "models": model_budgets,
    }


def bench_preconditioner_near_zero() -> dict[str, Any]:
    """Analytical & Monte-Carlo proof of preconditioner-space Update-SR vs state-space SR near v=0."""
    print("\n=== 2b. Near-Zero v Preconditioner-Space Stress Test (v in (0, cb[1]=1e-4), eps=1e-8) ===")
    eps = 1e-8
    v_lo, v_hi = 0.0, 1e-4
    a_lo = math.sqrt(v_lo) + eps
    a_hi = math.sqrt(v_hi) + eps
    psi_lo, psi_hi = 1.0 / a_lo, 1.0 / a_hi
    rng = np.random.default_rng(2026)
    n_mc = 100_000
    rows: list[dict[str, Any]] = []
    for v_val in (1.0e-5, 2.5e-5, 5.0e-5, 8.0e-5):
        a = math.sqrt(v_val) + eps
        psi_exact = 1.0 / a
        # State-space SR: P(round to 0) = (v_hi - v) / (v_hi - v_lo)
        p_lo_state = (v_hi - v_val) / (v_hi - v_lo)
        e_psi_state = p_lo_state * psi_lo + (1.0 - p_lo_state) * psi_hi
        # Cancellation-free preconditioner-space Update-SR: p_lo = a_lo*(a_hi - a) / (a*(a_hi - a_lo))
        p_lo_zipsr = (a_lo * (a_hi - a)) / (a * (a_hi - a_lo))
        u = rng.random(n_mc)
        v_hat = np.where(u < p_lo_zipsr, v_lo, v_hi)
        mc_psi_zipsr = float(np.mean(1.0 / (np.sqrt(v_hat) + eps)))
        row = {
            "v": v_val,
            "psi_exact": round(psi_exact, 2),
            "state_sr_p_zero": round(p_lo_state, 6),
            "state_sr_e_psi": round(e_psi_state, 1),
            "state_sr_blowup_x": round(e_psi_state / psi_exact, 1),
            "zipsr_p_zero": float(f"{p_lo_zipsr:.3e}"),
            "zipsr_mc_e_psi": round(mc_psi_zipsr, 2),
            "zipsr_rel_err_pct": round(abs(mc_psi_zipsr - psi_exact) / psi_exact * 100.0, 4),
        }
        rows.append(row)
        print(
            f"  v={v_val:.1e} | state-SR P(v->0)={row['state_sr_p_zero']:.3f} "
            f"(E[psi]/psi={row['state_sr_blowup_x']:,.0f}x blow-up!) | "
            f"ZIP-SR P(v->0)={row['zipsr_p_zero']:.2e} (rel_err={row['zipsr_rel_err_pct']:.3f}%)"
        )
    return {"eps": eps, "v_lo": v_lo, "v_hi": v_hi, "n_mc": n_mc, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproducible Local Blackwell Benchmark Suite for ZipSR-AdamW")
    ap.add_argument("--torch-free", action="store_true", help="Run 100%% PyTorch-free (skip torch comparison)")
    ap.add_argument("--with-torch", action="store_true", help="Include PyTorch fused AdamW / sleek.torch comparison")
    ap.add_argument("--compile-only", action="store_true", help="Pure-CPU sections only (compile stats + 16 GB budget)")
    ap.add_argument("--steps", type=int, default=500, help="Steps for the 6-way Transformer convergence sweep")
    ap.add_argument("--out", type=Path, default=HERE / "results_rtx5070ti.json", help="Output JSON path")
    args = ap.parse_args()

    if args.torch_free and args.with_torch:
        raise SystemExit("Cannot pass both --torch-free and --with-torch")
    with_torch = bool(args.with_torch) and not bool(args.torch_free)
    if with_torch and os.environ.get("SLEEK_DSL_BLOCK", "") == "torch":
        raise SystemExit("--with-torch conflicts with SLEEK_DSL_BLOCK=torch")

    report: dict[str, Any] = {
        "sleek_version": sleek.__version__,
        "torch_included": with_torch,
        "cross_target_compile": bench_cross_target_compile(),
        "preconditioner_near_zero": bench_preconditioner_near_zero(),
        "vram_budget_16gb": bench_16gb_vram_budget(),
    }

    if not args.compile_only:
        props = sleek.cuda.get_device_properties()
        drv = sleek.cuda.driver_version()
        report["hardware"] = {
            "gpu": props.name,
            "sm": f"sm_{props.major}{props.minor}",
            "vram_gib": round(props.total_memory / (1 << 30), 2),
            "driver": f"{drv[0]}.{drv[1]}",
        }
        print(f"\nHardware: {props.name} (sm_{props.major}{props.minor}, {props.total_memory / (1 << 30):.2f} GiB)")
        report["sub_ulp_stagnation"] = bench_sub_ulp_stagnation()
        report["transformer_convergence_6way"] = bench_transformer_convergence_sweep(steps=int(args.steps))
        report["throughput_and_bandwidth"] = bench_throughput_and_bandwidth(with_torch=with_torch)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
