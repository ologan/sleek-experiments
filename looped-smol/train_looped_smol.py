#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Controlled Playbook Training & Ablation Runner for Zero-PyTorch Looped SmolLM3.

Implements:
  1. **Dense ``r=1`` vs Looped ``r=2, 4, 7``** (both parameter-matched ``12L`` and depth-matched
     ``4 + 4*r + 4`` baselines) on CPU NumPy (``--device cpu``) or Blackwell GPU (``--device cuda``).
  2. **Full BPTT vs Truncated BPTT (``k=1, 2, r``)** via native ``ag.stop_gradient`` with ``$0.00``
     CPU ``ag.Trainer.plan_memory`` VRAM tables (including SmolLM3-3B equiv: ``4 + 7*4 + 4 = 36``
     effective layers with ``~1.200B`` unique params vs ``3.075B`` dense!).
  3. **WSD Mid-Training Depth-Extension Annealing**: train ``r=2`` through Warmup + Stable plateau,
     then seamlessly transfer the exact weight dictionary (identical keys & shapes!) and extend to
     ``r=4`` / ``r=6`` during the WSD ``1-sqrt`` Decay branch.
  4. **Native Track 1 Primitives**: ``ag.Trainer(..., param_lr_scales=..., param_wd_scales=...)``
     (zero custom AdamW wrapper!) and GPU-side ``sleek.dsl.block_mask.build_document_block_mask_gpu``.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sleek.autograd as ag
from config import LoopedSmolConfig, get_preset, looped_smol_3b_equiv
from model import (
    LoopedSmolModel,
    build_doc_block_mask,
    init_looped_smol_params,
    looped_smol_batch_specs,
    looped_smol_forward_ref_f64,
    params_to_cuda,
    plan_looped_smol_vram,
)

__all__ = [
    "GPU_PEAK_BF16_TFLOPS",
    "CosineSchedule",
    "PackedBatch",
    "ThroughputTracker",
    "WSDSchedule",
    "compute_rope_tables_from_pos_ids",
    "cosine_lr",
    "make_boundary_matched_batches",
    "make_lr_schedule",
    "pack_documents",
    "plan_3b_vram_matrix",
    "run_depth_comparison",
    "run_tbptt_comparison",
    "run_training_run",
    "run_wsd_depth_extension",
    "wsd_lr",
]

GPU_PEAK_BF16_TFLOPS: dict[str, float] = {
    "H100": 989.0,
    "B200": 2250.0,
    "B300": 3300.0,
    "RTX5090": 419.0,
    "RTX5070TI": 177.0,
}


# ---------------------------------------------------------------------------
# Smol Playbook WSD (Warmup-Stable-Decay) & Cosine LR Schedules
# ---------------------------------------------------------------------------


def wsd_lr(
    step: float,
    *,
    peak_lr: float,
    min_lr: float = 0.0,
    warmup_steps: int,
    stable_steps: int,
    decay_steps: int,
    decay_style: str = "1-sqrt",
) -> float:
    """Continuous Warmup-Stable-Decay LR schedule (Smol Playbook default ``1-sqrt`` decay)."""
    if peak_lr <= 0.0 or min_lr < 0.0 or min_lr > peak_lr:
        raise ValueError(f"invalid LR bounds: peak_lr={peak_lr}, min_lr={min_lr}")
    if warmup_steps < 0 or stable_steps < 0 or decay_steps < 1:
        raise ValueError(f"invalid WSD durations: warmup={warmup_steps}, stable={stable_steps}, decay={decay_steps}")
    if decay_style not in ("1-sqrt", "cosine", "linear"):
        raise ValueError(f"decay_style must be '1-sqrt', 'cosine', or 'linear', got {decay_style!r}")

    s = max(0.0, float(step))
    w = float(warmup_steps)
    decay_start = float(warmup_steps + stable_steps)
    total = float(warmup_steps + stable_steps + decay_steps)

    if w > 0.0 and s < w:
        return float(peak_lr) * (s / w)
    if s <= decay_start:
        return float(peak_lr)
    if s >= total:
        return float(min_lr)

    u = (s - decay_start) / float(decay_steps)
    if decay_style == "1-sqrt":
        factor = 1.0 - math.sqrt(u)
    elif decay_style == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * u))
    else:
        factor = 1.0 - u
    return float(min_lr) + (float(peak_lr) - float(min_lr)) * factor


def cosine_lr(
    step: float,
    *,
    peak_lr: float,
    min_lr: float = 0.0,
    warmup_steps: int,
    total_steps: int,
) -> float:
    """Continuous linear-warmup + cosine-decay LR schedule."""
    if total_steps < 1 or warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError(f"invalid cosine schedule bounds: warmup={warmup_steps}, total={total_steps}")
    return wsd_lr(
        step,
        peak_lr=peak_lr,
        min_lr=min_lr,
        warmup_steps=warmup_steps,
        stable_steps=0,
        decay_steps=total_steps - warmup_steps,
        decay_style="cosine",
    )


@dataclass(frozen=True)
class WSDSchedule:
    """Stateless WSD schedule supporting mid-training depth-extension decay branching."""

    peak_lr: float
    min_lr: float
    warmup_steps: int
    stable_steps: int
    decay_steps: int
    decay_style: str = "1-sqrt"

    def __post_init__(self) -> None:
        wsd_lr(
            0.0,
            peak_lr=self.peak_lr,
            min_lr=self.min_lr,
            warmup_steps=self.warmup_steps,
            stable_steps=self.stable_steps,
            decay_steps=self.decay_steps,
            decay_style=self.decay_style,
        )

    @property
    def decay_start_step(self) -> int:
        return self.warmup_steps + self.stable_steps

    @property
    def total_steps(self) -> int:
        return self.warmup_steps + self.stable_steps + self.decay_steps

    def __call__(self, step: float) -> float:
        return wsd_lr(
            step,
            peak_lr=self.peak_lr,
            min_lr=self.min_lr,
            warmup_steps=self.warmup_steps,
            stable_steps=self.stable_steps,
            decay_steps=self.decay_steps,
            decay_style=self.decay_style,
        )

    def phase(self, step: float) -> str:
        s = float(step)
        if self.warmup_steps > 0 and s < float(self.warmup_steps):
            return "warmup"
        if s < float(self.decay_start_step):
            return "stable"
        if s < float(self.total_steps):
            return "decay"
        return "post_decay"

    def branch_decay(
        self,
        branch_step: int,
        decay_steps: int,
        *,
        min_lr: float | None = None,
        decay_style: str | None = None,
    ) -> WSDSchedule:
        """Branch a cooldown schedule from any post-warmup checkpoint (e.g. extending ``r=2 -> r=4``)."""
        if branch_step < self.warmup_steps:
            raise ValueError(f"cannot branch decay at step {branch_step} < warmup_steps={self.warmup_steps}")
        return WSDSchedule(
            peak_lr=self.peak_lr,
            min_lr=self.min_lr if min_lr is None else float(min_lr),
            warmup_steps=self.warmup_steps,
            stable_steps=branch_step - self.warmup_steps,
            decay_steps=int(decay_steps),
            decay_style=self.decay_style if decay_style is None else decay_style,
        )


@dataclass(frozen=True)
class CosineSchedule:
    peak_lr: float
    min_lr: float
    warmup_steps: int
    total_steps: int

    def __post_init__(self) -> None:
        cosine_lr(
            0.0,
            peak_lr=self.peak_lr,
            min_lr=self.min_lr,
            warmup_steps=self.warmup_steps,
            total_steps=self.total_steps,
        )

    def __call__(self, step: float) -> float:
        return cosine_lr(
            step,
            peak_lr=self.peak_lr,
            min_lr=self.min_lr,
            warmup_steps=self.warmup_steps,
            total_steps=self.total_steps,
        )


def make_lr_schedule(
    cfg: LoopedSmolConfig,
    *,
    total_steps: int | None = None,
    warmup_steps: int | None = None,
) -> WSDSchedule | CosineSchedule:
    tot = cfg.total_steps if total_steps is None else int(total_steps)
    warm = min(cfg.warmup_steps if warmup_steps is None else int(warmup_steps), max(0, tot - 1))
    if cfg.lr_schedule == "cosine":
        return CosineSchedule(peak_lr=cfg.peak_lr, min_lr=cfg.min_lr, warmup_steps=warm, total_steps=tot)
    decay = max(1, round(tot * cfg.wsd_decay_fraction))
    decay = min(decay, max(1, tot - warm))
    stable = max(0, tot - warm - decay)
    return WSDSchedule(
        peak_lr=cfg.peak_lr,
        min_lr=cfg.min_lr,
        warmup_steps=warm,
        stable_steps=stable,
        decay_steps=decay,
        decay_style=cfg.wsd_decay_style,
    )


# ---------------------------------------------------------------------------
# Intra-Document Sequence Packing & RoPE Position Reset
# ---------------------------------------------------------------------------


def compute_rope_tables_from_pos_ids(
    pos_ids: np.ndarray,
    head_dim: int,
    *,
    theta: float = 50_000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-token FP32 RoPE ``(cos, sin)`` tables of shape ``(B*T, head_dim//2)``."""
    d = int(head_dim)
    if d <= 0 or (d % 2) != 0:
        raise ValueError(f"head_dim must be positive and even, got {d}")
    half = d // 2
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(d)))
    pos_flat = np.asarray(pos_ids, dtype=np.float64).reshape(-1)
    angles = np.outer(pos_flat, inv_freq)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


@dataclass(frozen=True)
class PackedBatch:
    """One deterministic packed batch with intra-document IDs, reset RoPE tables, and BlockMask."""

    input_ids: np.ndarray  # int32[B, T]
    target_ids: np.ndarray  # int32[B, T]
    doc_ids: np.ndarray  # int32[B, T]
    pos_ids: np.ndarray  # int32[B, T]
    rope_cos: np.ndarray  # float32[B*T, head_dim//2]
    rope_sin: np.ndarray  # float32[B*T, head_dim//2]
    block_mask: Any | None
    num_valid_targets: int

    def as_autograd_inputs(self, *, include_segments_vocab: int | None = None) -> dict[str, np.ndarray]:
        inp_flat = np.ascontiguousarray(self.input_ids.reshape(-1), dtype=np.int32)
        tgt_flat = np.ascontiguousarray(self.target_ids.reshape(-1), dtype=np.int32)
        out: dict[str, np.ndarray] = {
            "input_ids": inp_flat,
            "target_ids": tgt_flat,
            "rope_cos": np.ascontiguousarray(self.rope_cos, dtype=np.float32),
            "rope_sin": np.ascontiguousarray(self.rope_sin, dtype=np.float32),
        }
        if include_segments_vocab is not None:
            offsets, pos = ag.prepare_embedding_segments(inp_flat, int(include_segments_vocab))
            out["embed_offsets"] = offsets
            out["embed_pos"] = pos
        return out


def pack_documents(
    documents: Sequence[Sequence[int] | np.ndarray],
    *,
    batch_size: int,
    seq_len: int,
    eos_token_id: int,
    head_dim: int,
    num_heads: int,
    rope_theta: float = 50_000.0,
    use_doc_masking: bool = True,
    mask_cross_doc_targets: bool = True,
    ignore_index: int = -100,
    device: str = "cpu",
    q_block_size: int | None = None,
    kv_block_size: int | None = None,
) -> PackedBatch:
    """Pack variable-length documents into ``(B, T)`` chunks with EOS RoPE resets & ``BlockMask``."""
    b, t = int(batch_size), int(seq_len)
    needed = b * t + 1
    stream: list[int] = []
    idx = 0
    while len(stream) < needed:
        raw = [int(x) for x in documents[idx % len(documents)]]
        if raw:
            stream.extend(raw)
            if raw[-1] != int(eos_token_id):
                stream.append(int(eos_token_id))
        idx += 1

    toks = np.asarray(stream[:needed], dtype=np.int32)
    input_ids = np.array(toks[:-1].reshape(b, t), dtype=np.int32, copy=True)
    target_ids = np.array(toks[1:].reshape(b, t), dtype=np.int32, copy=True)

    if use_doc_masking:
        doc_ids = np.zeros((b, t), dtype=np.int32)
        pos_ids = np.zeros((b, t), dtype=np.int32)
        for row in range(b):
            cur_doc = 0
            cur_pos = 0
            for col in range(t):
                doc_ids[row, col] = cur_doc
                pos_ids[row, col] = cur_pos
                if int(input_ids[row, col]) == int(eos_token_id):
                    if mask_cross_doc_targets:
                        target_ids[row, col] = int(ignore_index)
                    cur_doc += 1
                    cur_pos = 0
                else:
                    cur_pos += 1
        block_mask = build_doc_block_mask(
            doc_ids,
            num_heads=num_heads,
            device=device,
            q_block_size=q_block_size,
            kv_block_size=kv_block_size,
        )
    else:
        doc_ids = np.zeros((b, t), dtype=np.int32)
        pos_ids = np.broadcast_to(np.arange(t, dtype=np.int32)[None, :], (b, t)).copy()
        block_mask = None

    rope_cos, rope_sin = compute_rope_tables_from_pos_ids(pos_ids, head_dim, theta=rope_theta)
    valid_targets = int(np.sum(target_ids != int(ignore_index)))
    return PackedBatch(
        input_ids=input_ids,
        target_ids=target_ids,
        doc_ids=doc_ids,
        pos_ids=pos_ids,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        block_mask=block_mask,
        num_valid_targets=valid_targets,
    )


def make_boundary_matched_batches(
    cfg: LoopedSmolConfig,
    *,
    batch_size: int,
    num_steps: int,
    seed: int = 0,
    docs_per_seq: int = 2,
    device: str = "cpu",
) -> list[PackedBatch]:
    """Generate deterministic packed batches sharing a fixed document-boundary skeleton.

    Shares one static intra-document ``BlockMask`` across steps so GPU training captures ONE
    single-CUDAGraph step via ``build_document_block_mask_gpu`` while feeding fresh structured
    documents on every step.
    """
    b, t = int(batch_size), int(cfg.seq_len)
    n_docs_seq = max(1, min(int(docs_per_seq), t // 4))
    doc_span = t // n_docs_seq
    non_eos = np.array([i for i in range(cfg.vocab_size) if i != cfg.eos_token_id], dtype=np.int32)
    n_toks = int(non_eos.size)

    batches: list[PackedBatch] = []
    shared_bm: Any | None = None
    for step_idx in range(int(num_steps)):
        rng = np.random.default_rng((int(seed), step_idx))
        docs: list[np.ndarray] = []
        for seq_i in range(b):
            rem = t
            for d_i in range(n_docs_seq):
                slot = doc_span if d_i < (n_docs_seq - 1) else rem
                rem -= slot
                content_len = max(1, slot - 1)
                start = int(rng.integers(0, min(8, n_toks)))
                stride = int(((seq_i + d_i) % 3) + 1)
                tok_idx = (start + stride * np.arange(content_len, dtype=np.int64)) % n_toks
                docs.append(non_eos[tok_idx].astype(np.int32))
        docs.append(np.array([non_eos[0]], dtype=np.int32))

        # Only build the BlockMask once on step 0 (all steps share identical doc_ids layout!)
        batch = pack_documents(
            docs,
            batch_size=b,
            seq_len=t,
            eos_token_id=cfg.eos_token_id,
            head_dim=cfg.head_dim,
            num_heads=cfg.num_attention_heads,
            rope_theta=cfg.rope_theta,
            use_doc_masking=cfg.use_doc_masking if step_idx == 0 else False,
            mask_cross_doc_targets=True,
            device=device,
        )
        if step_idx == 0:
            shared_bm = batch.block_mask
        elif cfg.use_doc_masking:
            # Re-pack doc_ids/pos_ids/RoPE with shared_bm reused (zero redundant mask build!)
            b_ref = batches[0]
            tgt = batch.target_ids.copy()
            tgt[batch.input_ids == cfg.eos_token_id] = -100
            batch = PackedBatch(
                input_ids=batch.input_ids,
                target_ids=tgt,
                doc_ids=b_ref.doc_ids,
                pos_ids=b_ref.pos_ids,
                rope_cos=b_ref.rope_cos,
                rope_sin=b_ref.rope_sin,
                block_mask=shared_bm,
                num_valid_targets=int(np.sum(tgt != -100)),
            )
        batches.append(batch)
    return batches


class ThroughputTracker:
    """Tracks training throughput (tokens/s) and Blackwell/Hopper MFU%."""

    def __init__(
        self,
        cfg: LoopedSmolConfig,
        *,
        tokens_per_step: int,
        gpu_name: str = "B200",
        num_gpus: int = 1,
    ) -> None:
        self.cfg = cfg
        self.tokens_per_step = int(tokens_per_step)
        self.gpu_name = gpu_name.upper().replace(" ", "")
        self.num_gpus = int(num_gpus)
        self.flops_per_token = cfg.active_flops_per_token()
        self.peak_tflops = float(GPU_PEAK_BF16_TFLOPS.get(self.gpu_name, 2250.0))
        self.step_times_s: list[float] = []

    def record_step(self, elapsed_s: float) -> dict[str, float]:
        dt = max(1e-9, float(elapsed_s))
        self.step_times_s.append(dt)
        tok_s = float(self.tokens_per_step) / dt
        tflops = (tok_s * self.flops_per_token) / 1e12
        mfu = 100.0 * tflops / (self.peak_tflops * float(self.num_gpus))
        return {"step_ms": dt * 1e3, "tokens_per_sec": tok_s, "achieved_tflops": tflops, "mfu_pct": mfu}

    def summary(self, *, skip_warmup: int = 0) -> dict[str, Any]:
        times = self.step_times_s[int(skip_warmup) :] or self.step_times_s
        if not times:
            return {"steps": 0, "tokens_per_sec": 0.0, "achieved_tflops": 0.0, "mfu_pct": 0.0}
        med_s = float(np.median(times))
        mean_s = float(np.mean(times))
        tok_s = float(self.tokens_per_step) / med_s
        tflops = (tok_s * self.flops_per_token) / 1e12
        mfu = 100.0 * tflops / (self.peak_tflops * float(self.num_gpus))
        return {
            "steps": len(times),
            "gpu_name": self.gpu_name,
            "tokens_per_step": self.tokens_per_step,
            "median_step_ms": round(med_s * 1e3, 3),
            "mean_step_ms": round(mean_s * 1e3, 3),
            "tokens_per_sec": round(tok_s, 2),
            "achieved_tflops": round(tflops, 3),
            "mfu_pct": round(mfu, 3),
        }


# ---------------------------------------------------------------------------
# Single Controlled Training Run (CPU NumPy or Live Blackwell CUDA)
# ---------------------------------------------------------------------------


def _extract_params_numpy(params_live: dict[str, Any], *, device: str) -> dict[str, np.ndarray]:
    if device == "cpu":
        return {k: np.array(v, dtype=np.float32, copy=True) for k, v in params_live.items()}
    import sleek
    from sleek.quant import bf16_u16_to_f32

    out: dict[str, np.ndarray] = {}
    for k, t in params_live.items():
        if t.dtype == sleek.bfloat16:
            out[k] = bf16_u16_to_f32(t.view(sleek.uint16).cpu().numpy())
        else:
            out[k] = t.cpu().numpy().astype(np.float32, copy=True)
    return out


def run_training_run(
    cfg: LoopedSmolConfig,
    *,
    batch_size: int = 2,
    steps: int = 12,
    seed: int = 42,
    device: str = "cpu",
    gpu_name: str = "RTX5070TI",
    plan_device: str = "b200",
    initial_params_np: dict[str, np.ndarray] | None = None,
    lr_schedule: WSDSchedule | CosineSchedule | None = None,
    step_offset: int = 0,
    return_params: bool = False,
) -> dict[str, Any]:
    """Run one controlled Looped SmolLM3 training run using native ``ag.Trainer`` + ``param_wd_scales``."""
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")

    # 1. $0.00 CPU static-slab VRAM plan
    vram_plan = plan_looped_smol_vram(
        cfg,
        batch_size=batch_size,
        device=plan_device,
        dtype="bfloat16",
        optimizer_mode=cfg.optimizer_mode,
    )

    # 2. Deterministic packed batches (GPU uses Track 1 build_document_block_mask_gpu!)
    batches = make_boundary_matched_batches(
        cfg,
        batch_size=batch_size,
        num_steps=steps,
        seed=seed + step_offset,
        device=device,
    )
    shared_bm = batches[0].block_mask if cfg.use_doc_masking else None
    use_seg = device == "cuda"

    # 3. Model & native Track 1 Trainer (native param_wd_scales & param_lr_scales — zero custom AdamW!)
    model = LoopedSmolModel(cfg)
    params_np = (
        {k: np.array(v, dtype=np.float32, copy=True) for k, v in initial_params_np.items()}
        if initial_params_np is not None
        else init_looped_smol_params(cfg, seed=seed)
    )
    live_dtype = cfg.dtype if device == "cuda" else "float32"
    params_live: dict[str, Any] = params_to_cuda(params_np, dtype=live_dtype) if device == "cuda" else params_np

    b_specs = looped_smol_batch_specs(cfg, batch_size=batch_size, use_embedding_segments=use_seg)
    loss_fn = model.make_loss_fn(
        batch_size=batch_size,
        block_mask=shared_bm,
        use_embedding_segments=use_seg,
    )
    allow_unused = cfg.has_detached_prelude or (cfg.use_ouro_exit_gate and cfg.loop_depth == 1)
    sched = (
        make_lr_schedule(cfg, total_steps=steps, warmup_steps=min(cfg.warmup_steps, max(1, steps // 5)))
        if lr_schedule is None
        else lr_schedule
    )

    trainer = ag.Trainer(
        loss_fn,
        params=params_live,
        batch_specs=b_specs,
        lr=cfg.peak_lr,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        eps=cfg.adam_eps,
        weight_decay=cfg.weight_decay,
        param_lr_scales=model.param_lr_scales(),
        param_wd_scales=model.param_wd_scales(),
        max_grad_norm=cfg.max_grad_norm,
        master_weights=(cfg.optimizer_mode != "adamw_sr"),
        stochastic_rounding=(cfg.optimizer_mode == "adamw_sr"),
        optimizer=cfg.optimizer_mode,
        total_steps=None,
        allow_unused_params=allow_unused,
        name=f"train_{cfg.name}_r{cfg.loop_depth}_k{cfg.effective_bptt_steps}",
    )
    # Prove zero aliasing in static slab before stepping
    trainer.compiled.slab_plan.verify_no_overlap()

    tracker = ThroughputTracker(cfg, tokens_per_step=batch_size * cfg.seq_len, gpu_name=gpu_name)
    loss_history: list[float] = []
    lr_history: list[float] = []
    has_rope = cfg.any_uses_rope()

    try:
        for i, batch in enumerate(batches):
            cur_lr = float(sched(step_offset + i + 1))
            trainer.optimizer.set_lr(cur_lr)
            batch_dict = batch.as_autograd_inputs(include_segments_vocab=cfg.vocab_size if use_seg else None)
            if not has_rope:
                batch_dict.pop("rope_cos", None)
                batch_dict.pop("rope_sin", None)
            t0 = time.perf_counter()
            loss_val = float(trainer.step(batch_dict))
            dt = time.perf_counter() - t0
            tracker.record_step(dt)
            loss_history.append(loss_val)
            lr_history.append(cur_lr)
    finally:
        trainer.close()

    oracle_loss = None
    if device == "cpu":
        last_b = batches[-1]
        oracle = looped_smol_forward_ref_f64(
            cfg,
            params_np,
            last_b.input_ids,
            target_ids=last_b.target_ids,
            doc_ids=last_b.doc_ids if cfg.use_doc_masking else None,
            rope_cos=last_b.rope_cos if has_rope else None,
            rope_sin=last_b.rope_sin if has_rope else None,
        )
        oracle_loss = float(oracle["loss"])

    result: dict[str, Any] = {
        "name": cfg.name,
        "device": device,
        "seed": int(seed),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "seq_len": int(cfg.seq_len),
        "loop_depth": int(cfg.loop_depth),
        "effective_bptt_steps": int(cfg.effective_bptt_steps),
        "num_unique_layers": int(cfg.num_unique_layers),
        "effective_depth": int(cfg.effective_depth),
        "parameter_count": int(cfg.parameter_count()),
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
        "min_loss": float(min(loss_history)),
        "loss_delta": loss_history[-1] - loss_history[0],
        "final_oracle_loss": oracle_loss,
        "loss_history": loss_history,
        "lr_history": lr_history,
        "vram_plan": {
            "device": plan_device,
            "total_accounted_bytes": int(vram_plan["total_accounted_bytes"]),
            "params_bytes": int(vram_plan["params_bytes"]),
            "optimizer_state_bytes": int(vram_plan["optimizer_state_bytes"]),
            "slab_peak_bytes": int(vram_plan["slab_peak_bytes"]),
            "slab_naive_bytes": int(vram_plan["slab_naive_bytes"]),
            "slab_savings_pct": float(vram_plan["slab_savings_pct"]),
            "fits": bool(vram_plan.get("fits", True)),
        },
        "throughput": tracker.summary(skip_warmup=min(2, max(0, steps // 4))),
    }
    if return_params:
        result["trained_params_np"] = _extract_params_numpy(params_live, device=device)
    return result


# ---------------------------------------------------------------------------
# Controlled Playbook Experiments (Depth Sweep, TBPTT Sweep, WSD Depth Extension, 3B VRAM Matrix)
# ---------------------------------------------------------------------------


def plan_3b_vram_matrix(
    *,
    batch_size: int = 1,
    device: str = "b200",
    seq_len: int | None = None,
) -> list[dict[str, Any]]:
    """Compute the ``$0.00`` CPU ``Trainer.plan_memory`` VRAM table for SmolLM3-3B vs Looped 3B-equiv."""
    base_3b = looped_smol_3b_equiv(loop_depth=7)
    if seq_len is not None:
        base_3b = base_3b.with_overrides(seq_len=int(seq_len))

    configs: list[tuple[str, LoopedSmolConfig, str]] = [
        ("dense_smollm3_3b_36L", base_3b.as_dense_depth_matched(name="dense_smollm3_3b"), "adamw"),
        ("dense_smollm3_3b_36L_sr", base_3b.as_dense_depth_matched(name="dense_smollm3_3b"), "adamw_sr"),
        ("dense_param_matched_12L", base_3b.as_dense_param_matched(name="dense_1_2b_12L"), "adamw"),
        ("looped_3b_r7_full_bptt_k7", base_3b.with_overrides(bptt_steps=None), "adamw"),
        ("looped_3b_r7_full_bptt_k7_sr", base_3b.with_overrides(bptt_steps=None), "adamw_sr"),
        ("looped_3b_r7_tbptt_k2", base_3b.with_overrides(bptt_steps=2), "adamw"),
        ("looped_3b_r7_tbptt_k1", base_3b.with_overrides(bptt_steps=1), "adamw"),
        ("looped_3b_r7_tbptt_k1_sr", base_3b.with_overrides(bptt_steps=1), "adamw_sr"),
        ("looped_3b_r7_tbptt_k1_ckpt_sr", base_3b.with_overrides(bptt_steps=1, checkpoint_core=True), "adamw_sr"),
    ]

    rows: list[dict[str, Any]] = []
    for label, cfg, opt_mode in configs:
        plan = plan_looped_smol_vram(
            cfg,
            batch_size=batch_size,
            device=device,
            dtype="bfloat16",
            optimizer_mode=opt_mode,
        )
        rows.append(
            {
                "label": label,
                "optimizer": opt_mode,
                "unique_layers": cfg.num_unique_layers,
                "effective_depth": cfg.effective_depth,
                "loop_depth": cfg.loop_depth,
                "bptt_steps": cfg.effective_bptt_steps,
                "checkpoint_core": cfg.checkpoint_core,
                "parameter_count": cfg.parameter_count(),
                "params_gb": round(int(plan["params_bytes"]) / 1e9, 3),
                "optimizer_gb": round(int(plan["optimizer_state_bytes"]) / 1e9, 3),
                "slab_peak_gb": round(int(plan["slab_peak_bytes"]) / 1e9, 3),
                "slab_naive_gb": round(int(plan["slab_naive_bytes"]) / 1e9, 3),
                "slab_savings_pct": round(float(plan["slab_savings_pct"]), 2),
                "total_vram_gb": round(int(plan["total_accounted_bytes"]) / 1e9, 3),
                "fits": bool(plan.get("fits", True)),
            }
        )
    return rows


def run_depth_comparison(
    base_cfg: LoopedSmolConfig,
    *,
    loop_depths: Sequence[int] = (1, 2, 4, 7),
    include_depth_matched_dense: bool = True,
    batch_size: int = 2,
    steps: int = 10,
    seed: int = 42,
    device: str = "cpu",
    gpu_name: str = "RTX5070TI",
) -> list[dict[str, Any]]:
    """Compare Dense ``r=1`` (param-matched & depth-matched) vs Looped ``r in {2, 4, 7}``."""
    results: list[dict[str, Any]] = []
    # Parameter-matched dense baseline (r=1, same unique layers as Prelude+Core+Coda)
    pm_cfg = base_cfg.as_dense_param_matched(name="dense_r1_param_matched")
    results.append(
        run_training_run(pm_cfg, batch_size=batch_size, steps=steps, seed=seed, device=device, gpu_name=gpu_name)
    )
    for r in loop_depths:
        r_int = int(r)
        if r_int == 1:
            cfg_r = base_cfg.with_loop_depth(1, name="looped_r1")
        else:
            cfg_r = base_cfg.with_loop_depth(r_int, name=f"looped_r{r_int}")
        results.append(
            run_training_run(cfg_r, batch_size=batch_size, steps=steps, seed=seed, device=device, gpu_name=gpu_name)
        )
    if include_depth_matched_dense and any(int(r) > 1 for r in loop_depths):
        ref_r = 2 if 2 in loop_depths else max(int(r) for r in loop_depths)
        dm_cfg = base_cfg.with_loop_depth(ref_r).as_dense_depth_matched(name=f"dense_depth_matched_r{ref_r}")
        results.append(
            run_training_run(dm_cfg, batch_size=batch_size, steps=steps, seed=seed, device=device, gpu_name=gpu_name)
        )
    return results


def run_tbptt_comparison(
    base_cfg: LoopedSmolConfig,
    *,
    loop_depth: int = 4,
    bptt_values: Sequence[int] = (1, 2, 4),
    batch_size: int = 2,
    steps: int = 10,
    seed: int = 42,
    device: str = "cpu",
    gpu_name: str = "RTX5070TI",
) -> list[dict[str, Any]]:
    """Compare Full BPTT (``k == r``) vs Truncated BPTT (``k in {1, 2}``) on loss & slab VRAM."""
    results: list[dict[str, Any]] = []
    for k in bptt_values:
        k_int = min(int(k), int(loop_depth))
        label = f"full_bptt_r{loop_depth}_k{k_int}" if k_int == loop_depth else f"tbptt_r{loop_depth}_k{k_int}"
        cfg_k = base_cfg.with_loop_depth(loop_depth, bptt_steps=k_int, name=label)
        results.append(
            run_training_run(cfg_k, batch_size=batch_size, steps=steps, seed=seed, device=device, gpu_name=gpu_name)
        )
    return results


def run_wsd_depth_extension(
    base_cfg: LoopedSmolConfig,
    *,
    stable_r: int = 2,
    decay_rs: Sequence[int] = (2, 4, 6),
    warmup_steps: int = 2,
    stable_steps: int = 6,
    decay_steps: int = 6,
    batch_size: int = 2,
    seed: int = 42,
    device: str = "cpu",
    gpu_name: str = "RTX5070TI",
) -> dict[str, Any]:
    """Playbook WSD Mid-Training Depth-Extension Annealing (``r=2`` Stable -> ``r=4`` / ``r=6`` ``1-sqrt`` Decay).

    1. Trains ``r = stable_r`` through Warmup + Stable plateau at constant ``peak_lr``.
    2. Branches from the exact same post-Stable weight dictionary (100% identical keys & shapes!)
       into ``decay_rs`` (e.g. ``r=2`` control, ``r=4`` extended, ``r=6`` extended) over the WSD
       ``1-sqrt`` cooldown phase.
    """
    pre_steps = int(warmup_steps) + int(stable_steps)
    full_sched = WSDSchedule(
        peak_lr=base_cfg.peak_lr,
        min_lr=base_cfg.min_lr,
        warmup_steps=int(warmup_steps),
        stable_steps=int(stable_steps),
        decay_steps=int(decay_steps),
        decay_style="1-sqrt",
    )

    # Phase 1: Warmup + Stable at r = stable_r
    cfg_stable = base_cfg.with_loop_depth(stable_r, name=f"wsd_stable_r{stable_r}")
    stable_res = run_training_run(
        cfg_stable,
        batch_size=batch_size,
        steps=pre_steps,
        seed=seed,
        device=device,
        gpu_name=gpu_name,
        lr_schedule=full_sched,
        step_offset=0,
        return_params=True,
    )
    ckpt_params = stable_res.pop("trained_params_np")

    # Phase 2: Branch exact weights into each WSD 1-sqrt Decay depth r in decay_rs
    decay_sched = full_sched.branch_decay(branch_step=pre_steps, decay_steps=int(decay_steps), decay_style="1-sqrt")
    branches: list[dict[str, Any]] = []
    for target_r in decay_rs:
        cfg_branch = base_cfg.with_loop_depth(int(target_r), name=f"wsd_decay_r{stable_r}_to_r{int(target_r)}")
        # Assert 100% parameter key & shape invariance across depth extension!
        src_keys = set(ckpt_params.keys())
        dst_specs = LoopedSmolModel(cfg_branch).param_specs(dtype="float32")
        if src_keys != set(dst_specs.keys()):
            raise RuntimeError("Parameter keys changed during depth extension!")
        for k, (sh, _dt) in dst_specs.items():
            if tuple(ckpt_params[k].shape) != sh:
                raise RuntimeError(f"Parameter shape mismatch for {k}: {ckpt_params[k].shape} vs {sh}")

        branch_res = run_training_run(
            cfg_branch,
            batch_size=batch_size,
            steps=int(decay_steps),
            seed=seed,
            device=device,
            gpu_name=gpu_name,
            initial_params_np=ckpt_params,
            lr_schedule=decay_sched,
            step_offset=pre_steps,
            return_params=False,
        )
        branch_res["extended_from_r"] = int(stable_r)
        branch_res["extended_to_r"] = int(target_r)
        branch_res["param_transfer_exact"] = True
        branches.append(branch_res)

    return {
        "schema": "looped-smol-wsd-depth-extension-v1",
        "device": device,
        "stable_r": int(stable_r),
        "decay_rs": [int(r) for r in decay_rs],
        "warmup_steps": int(warmup_steps),
        "stable_steps": int(stable_steps),
        "decay_steps": int(decay_steps),
        "decay_style": "1-sqrt",
        "stable_phase": stable_res,
        "decay_branches": branches,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-PyTorch Looped SmolLM3 Playbook Training & Ablation Runner")
    ap.add_argument("--preset", default="looped_smol_tiny_ci", help="Config preset name")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--mode", choices=("single", "depth", "tbptt", "wsd-extend", "plan-3b"), default="wsd-extend")
    ap.add_argument("--loop-depth", type=int, default=None)
    ap.add_argument("--bptt-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu-name", default="RTX5070TI")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    cfg = get_preset(args.preset)
    if args.loop_depth is not None:
        cfg = cfg.with_loop_depth(args.loop_depth, bptt_steps=args.bptt_steps)
    elif args.bptt_steps is not None:
        cfg = cfg.with_overrides(bptt_steps=args.bptt_steps)

    if args.mode == "plan-3b":
        out: Any = {"plan_3b_b200": plan_3b_vram_matrix(batch_size=1, device="b200")}
    elif args.mode == "single":
        out = run_training_run(
            cfg, batch_size=args.batch_size, steps=args.steps, seed=args.seed, device=args.device, gpu_name=args.gpu_name
        )
    elif args.mode == "depth":
        out = {
            "depth_comparison": run_depth_comparison(
                cfg,
                loop_depths=(1, 2, 4),
                batch_size=args.batch_size,
                steps=args.steps,
                seed=args.seed,
                device=args.device,
                gpu_name=args.gpu_name,
            )
        }
    elif args.mode == "tbptt":
        r_val = max(2, cfg.loop_depth)
        out = {
            "tbptt_comparison": run_tbptt_comparison(
                cfg,
                loop_depth=r_val,
                bptt_values=sorted({1, min(2, r_val), r_val}),
                batch_size=args.batch_size,
                steps=args.steps,
                seed=args.seed,
                device=args.device,
                gpu_name=args.gpu_name,
            )
        }
    else:
        out = run_wsd_depth_extension(
            cfg,
            stable_r=2,
            decay_rs=(2, 4, 6),
            warmup_steps=max(1, args.steps // 6),
            stable_steps=max(2, args.steps // 2),
            decay_steps=max(2, args.steps // 2),
            batch_size=args.batch_size,
            seed=args.seed,
            device=args.device,
            gpu_name=args.gpu_name,
        )

    text = json.dumps(out, indent=2) + "\n"
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
