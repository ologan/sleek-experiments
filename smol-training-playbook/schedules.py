# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""WSD & Cosine LR schedules, deterministic intra-document packer, and MFU telemetry.

Implements exact recipes from the Smol Training Playbook:
  1. **WSD (Warmup-Stable-Decay)** learning-rate schedule (§'Learning Rate Schedules: Beyond
     Cosine Decay'): linear warmup -> constant stable plateau -> ``1-sqrt`` / ``cosine`` / ``linear``
     cooldown (default 10% decay for SmolLM3), plus mid-training ``branch_decay(...)`` checkpoint
     branching without restarting training.
  2. **Deterministic Intra-Document Sequence Packer** (§'Document Masking'): concatenates
     variable-length documents with EOS separators into fixed ``(B, T)`` chunks, emitting
     ``(input_ids, target_ids, doc_ids, pos_ids)`` with per-document RoPE position resets and
     ``sleek.create_block_mask(..., doc_id=doc_ids)`` so unrelated documents have zero leakage.
  3. **Throughput & MFU Tracker** (§'Optimizing Training Throughput'): tracks tokens/sec,
     achieved TFLOPS, and Blackwell/Hopper MFU.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import sleek
from config import SmolPlaybookConfig

__all__ = [
    "GPU_PEAK_BF16_TFLOPS",
    "CosineSchedule",
    "IntraDocPacker",
    "PackedBatch",
    "ThroughputTracker",
    "WSDSchedule",
    "build_intra_doc_block_mask",
    "compute_rope_tables_from_pos_ids",
    "cosine_lr",
    "make_lr_schedule",
    "make_synthetic_documents",
    "pack_documents",
    "wsd_lr",
]

# Peak dense BF16 Tensor Core TFLOPS (without 2:4 sparsity) for MFU reporting
GPU_PEAK_BF16_TFLOPS: dict[str, float] = {
    "H100": 989.0,
    "B200": 2250.0,
    "B300": 3300.0,
    "RTX5090": 419.0,
    "RTX5070TI": 177.0,
}


# ---------------------------------------------------------------------------
# Learning-Rate Schedules: WSD & Cosine
# ---------------------------------------------------------------------------


def wsd_lr(
    step: float | int,
    *,
    peak_lr: float,
    min_lr: float = 0.0,
    warmup_steps: int,
    stable_steps: int,
    decay_steps: int,
    decay_style: str = "1-sqrt",
) -> float:
    """Continuous Warmup-Stable-Decay (WSD) learning-rate schedule.

    Exact boundary values (guaranteed continuous across phase transitions):
      - ``step == 0`` (when ``warmup_steps > 0``): ``0.0``
      - ``step == warmup_steps``: ``peak_lr``
      - ``step == warmup_steps + stable_steps``: ``peak_lr``
      - ``step >= warmup_steps + stable_steps + decay_steps``: ``min_lr``

    Decay phase ``u = (step - (warmup_steps + stable_steps)) / decay_steps in [0, 1]``:
      - ``"1-sqrt"`` (MiniCPM / Hägele et al.): ``1 - sqrt(u)``
      - ``"cosine"``: ``0.5 * (1 + cos(pi * u))``
      - ``"linear"``: ``1 - u``
    """
    if peak_lr <= 0.0 or min_lr < 0.0 or min_lr > peak_lr:
        raise ValueError(f"invalid LR bounds: peak_lr={peak_lr}, min_lr={min_lr}")
    if warmup_steps < 0 or stable_steps < 0 or decay_steps < 1:
        raise ValueError(
            f"invalid WSD durations: warmup={warmup_steps}, stable={stable_steps}, decay={decay_steps}"
        )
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
    step: float | int,
    *,
    peak_lr: float,
    min_lr: float = 0.0,
    warmup_steps: int,
    total_steps: int,
) -> float:
    """Continuous linear-warmup + cosine-decay LR schedule matching ``wsd_lr`` boundary semantics."""
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError(f"warmup_steps ({warmup_steps}) must be in [0, total_steps={total_steps})")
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
    """Stateful-free Warmup-Stable-Decay schedule with mid-training checkpoint branching."""

    peak_lr: float
    min_lr: float
    warmup_steps: int
    stable_steps: int
    decay_steps: int
    decay_style: str = "1-sqrt"

    def __post_init__(self) -> None:
        # Reuse exact validation from wsd_lr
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

    def __call__(self, step: float | int) -> float:
        return wsd_lr(
            step,
            peak_lr=self.peak_lr,
            min_lr=self.min_lr,
            warmup_steps=self.warmup_steps,
            stable_steps=self.stable_steps,
            decay_steps=self.decay_steps,
            decay_style=self.decay_style,
        )

    def phase(self, step: float | int) -> str:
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
    ) -> "WSDSchedule":
        """Branch a new cooldown run from any stable-phase checkpoint (Playbook §'WSD').

        Enables mid-training annealing ablations (e.g., testing Stage 2/3 data mixes at 7T tokens)
        without restarting pretraining from scratch.
        """
        if branch_step < self.warmup_steps:
            raise ValueError(f"cannot branch decay at step {branch_step} before warmup_steps={self.warmup_steps}")
        if decay_steps < 1:
            raise ValueError(f"decay_steps must be >= 1, got {decay_steps}")
        return WSDSchedule(
            peak_lr=self.peak_lr,
            min_lr=self.min_lr if min_lr is None else float(min_lr),
            warmup_steps=self.warmup_steps,
            stable_steps=branch_step - self.warmup_steps,
            decay_steps=decay_steps,
            decay_style=self.decay_style if decay_style is None else decay_style,
        )


@dataclass(frozen=True)
class CosineSchedule:
    """Linear warmup + cosine decay schedule."""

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

    def __call__(self, step: float | int) -> float:
        return cosine_lr(
            step,
            peak_lr=self.peak_lr,
            min_lr=self.min_lr,
            warmup_steps=self.warmup_steps,
            total_steps=self.total_steps,
        )

    def phase(self, step: float | int) -> str:
        s = float(step)
        if self.warmup_steps > 0 and s < float(self.warmup_steps):
            return "warmup"
        if s < float(self.total_steps):
            return "decay"
        return "post_decay"


def make_lr_schedule(
    cfg: SmolPlaybookConfig,
    *,
    total_steps: int | None = None,
    warmup_steps: int | None = None,
) -> WSDSchedule | CosineSchedule:
    """Build the configured ``WSDSchedule`` or ``CosineSchedule`` from ``SmolPlaybookConfig``."""
    tot = cfg.total_steps if total_steps is None else int(total_steps)
    warm = min(cfg.warmup_steps if warmup_steps is None else int(warmup_steps), max(0, tot - 1))
    if cfg.lr_schedule == "cosine":
        return CosineSchedule(
            peak_lr=cfg.peak_lr,
            min_lr=cfg.min_lr,
            warmup_steps=warm,
            total_steps=tot,
        )
    decay = max(1, int(round(tot * cfg.wsd_decay_fraction)))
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
    """Compute exact per-token FP32 RoPE ``(cos, sin)`` tables of shape ``(B*T, head_dim//2)``.

    Because each token carries its own intra-document ``pos_id`` (resetting to ``0`` after each EOS
    boundary when ``use_doc_masking=True``), flattening ``pos_ids`` to ``(B*T,)`` lets
    ``sleek.autograd.rope(x, cos, sin)`` apply exact per-document rotations across packed batches.
    """
    d = int(head_dim)
    if d <= 0 or (d % 2) != 0:
        raise ValueError(f"head_dim must be positive and even, got {d}")
    half = d // 2
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(d)))
    pos_flat = np.asarray(pos_ids, dtype=np.float64).reshape(-1)
    angles = np.outer(pos_flat, inv_freq)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def build_intra_doc_block_mask(
    doc_ids: np.ndarray,
    *,
    num_heads: int,
    q_block_size: int | None = None,
    kv_block_size: int | None = None,
) -> Any:
    """Create a ``sleek.create_block_mask`` causal + intra-document ``BlockMask`` from ``doc_ids[B, T]``."""
    docs = np.ascontiguousarray(doc_ids, dtype=np.int32)
    if docs.ndim != 2:
        raise ValueError(f"doc_ids must have shape (B, T), got {docs.shape}")
    b_dim, t_dim = int(docs.shape[0]), int(docs.shape[1])
    # Use 128-token Blackwell tiles for GPU-sized sequences; smaller exact divisor tiles for CPU CI.
    qb = (128 if t_dim >= 128 and (t_dim % 128 == 0) else min(t_dim, 16)) if q_block_size is None else int(q_block_size)
    kb = (128 if t_dim >= 128 and (t_dim % 128 == 0) else min(t_dim, 16)) if kv_block_size is None else int(kv_block_size)
    return sleek.create_block_mask(
        lambda b, h, q, k: q >= k,
        B=b_dim,
        H=int(num_heads),
        Q_LEN=t_dim,
        KV_LEN=t_dim,
        q_block_size=qb,
        kv_block_size=kb,
        doc_id=docs,
    )


@dataclass(frozen=True)
class PackedBatch:
    """One deterministic packed training batch with exact intra-document metadata."""

    input_ids: np.ndarray  # int32[B, T]
    target_ids: np.ndarray  # int32[B, T], ignore_index=-100 at cross-doc transitions
    doc_ids: np.ndarray  # int32[B, T]
    pos_ids: np.ndarray  # int32[B, T]
    rope_cos: np.ndarray  # float32[B*T, head_dim//2]
    rope_sin: np.ndarray  # float32[B*T, head_dim//2]
    block_mask: Any | None  # sleek BlockMask when use_doc_masking=True else None
    num_valid_targets: int

    def as_autograd_inputs(self, *, include_segments_vocab: int | None = None) -> dict[str, np.ndarray]:
        """Flatten ``input_ids``/``target_ids`` into the dict consumed by ``sleek.autograd.Trainer``."""
        inp_flat = np.ascontiguousarray(self.input_ids.reshape(-1), dtype=np.int32)
        tgt_flat = np.ascontiguousarray(self.target_ids.reshape(-1), dtype=np.int32)
        out: dict[str, np.ndarray] = {
            "input_ids": inp_flat,
            "target_ids": tgt_flat,
            "rope_cos": np.ascontiguousarray(self.rope_cos, dtype=np.float32),
            "rope_sin": np.ascontiguousarray(self.rope_sin, dtype=np.float32),
        }
        if include_segments_vocab is not None:
            import sleek.autograd as ag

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
    q_block_size: int | None = None,
    kv_block_size: int | None = None,
) -> PackedBatch:
    """Pack variable-length documents into one fixed ``(B, T)`` batch without padding waste.

    Follows Playbook §'Document Masking':
      - Appends ``eos_token_id`` to each document (if not already terminated by EOS) and concatenates
        into a continuous stream, taking ``B * T + 1`` tokens so every input position has a next token.
      - When ``use_doc_masking=True``:
          * ``doc_ids[b, t]`` increments immediately after each ``eos_token_id``.
          * ``pos_ids[b, t]`` resets to ``0`` at every new document start (so RoPE rotations do not
            leak absolute offsets from earlier packed documents!).
          * If ``mask_cross_doc_targets=True``, whenever ``input_ids[b, t] == eos_token_id``,
            ``target_ids[b, t] = ignore_index`` so the model is never forced to predict the first token
            of an unrelated subsequent document from the previous document's EOS token.
          * Builds a ``sleek.create_block_mask(..., doc_id=doc_ids)`` enforcing causal + intra-doc isolation.
      - When ``use_doc_masking=False`` (Playbook naive-packing ablation):
          * ``doc_ids`` is all zeros, ``pos_ids`` runs ``0..T-1``, ``block_mask`` is ``None``.
    """
    b = int(batch_size)
    t = int(seq_len)
    if b < 1 or t < 1:
        raise ValueError(f"batch_size and seq_len must be >= 1, got {(b, t)}")
    if not documents:
        raise ValueError("documents must be non-empty")

    needed = b * t + 1
    stream: list[int] = []
    doc_idx = 0
    while len(stream) < needed:
        raw = [int(x) for x in documents[doc_idx % len(documents)]]
        if raw:
            stream.extend(raw)
            if raw[-1] != eos_token_id:
                stream.append(int(eos_token_id))
        doc_idx += 1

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
        block_mask = build_intra_doc_block_mask(
            doc_ids,
            num_heads=num_heads,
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


def make_synthetic_documents(
    *,
    vocab_size: int,
    num_docs: int = 64,
    min_len: int = 5,
    max_len: int = 12,
    eos_token_id: int = 2,
    seed: int = 0,
) -> list[np.ndarray]:
    """Generate deterministic structured documents (repeating arithmetic/motif patterns).

    Produces learnable token patterns with realistic variable lengths (so multiple documents pack
    into every training sequence, directly exercising intra-document masking and RoPE resets).
    """
    rng = np.random.default_rng(int(seed))
    non_eos = np.array([i for i in range(vocab_size) if i != eos_token_id], dtype=np.int32)
    if non_eos.size < 4:
        raise ValueError(f"vocab_size ({vocab_size}) too small for synthetic corpus")
    n_toks = non_eos.size
    docs: list[np.ndarray] = []
    for d in range(int(num_docs)):
        length = int(rng.integers(min_len, max_len + 1))
        # Each document follows a clean modular-step motif (easy to learn rapidly in smoke runs)
        start = int(rng.integers(0, n_toks))
        stride = int((d % 5) + 1)
        idx = (start + stride * np.arange(length, dtype=np.int64)) % n_toks
        docs.append(non_eos[idx].astype(np.int32))
    return docs


class IntraDocPacker:
    """Deterministic sequence-shuffled document packer (Playbook Mystery #3: shuffle at sequence level)."""

    def __init__(
        self,
        documents: Sequence[Sequence[int] | np.ndarray],
        cfg: SmolPlaybookConfig,
        *,
        batch_size: int,
        seed: int = 0,
        mask_cross_doc_targets: bool = True,
        fixed_doc_layout: bool = False,
    ) -> None:
        self.documents = [np.asarray(d, dtype=np.int32) for d in documents if len(d) > 0]
        if not self.documents:
            raise ValueError("IntraDocPacker requires at least one non-empty document")
        self.cfg = cfg
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.mask_cross_doc_targets = bool(mask_cross_doc_targets)
        self.fixed_doc_layout = bool(fixed_doc_layout)
        self._rng = np.random.default_rng(self.seed)
        self._cursor = 0
        self._order = np.arange(len(self.documents), dtype=np.int64)
        if not self.fixed_doc_layout:
            self._rng.shuffle(self._order)

    def next_batch(self) -> PackedBatch:
        """Emit the next deterministic ``PackedBatch``."""
        b, t = self.batch_size, self.cfg.seq_len
        needed = b * t + 1
        chosen: list[np.ndarray] = []
        collected = 0
        while collected < needed:
            if self._cursor >= len(self._order):
                self._cursor = 0
                if not self.fixed_doc_layout:
                    self._rng.shuffle(self._order)
            doc = self.documents[int(self._order[self._cursor])]
            self._cursor += 1
            chosen.append(doc)
            collected += int(doc.size) + 1
        return pack_documents(
            chosen,
            batch_size=b,
            seq_len=t,
            eos_token_id=self.cfg.eos_token_id,
            head_dim=self.cfg.head_dim,
            num_heads=self.cfg.num_attention_heads,
            rope_theta=self.cfg.rope_theta,
            use_doc_masking=self.cfg.use_doc_masking,
            mask_cross_doc_targets=self.mask_cross_doc_targets,
        )


# ---------------------------------------------------------------------------
# Throughput & MFU Instrumentation
# ---------------------------------------------------------------------------


class ThroughputTracker:
    """Tracks training throughput (tokens/s) and Model FLOPs Utilization (MFU%)."""

    def __init__(
        self,
        cfg: SmolPlaybookConfig,
        *,
        tokens_per_step: int,
        gpu_name: str = "B200",
        num_gpus: int = 1,
        use_playbook_6n: bool = False,
    ) -> None:
        self.cfg = cfg
        self.tokens_per_step = int(tokens_per_step)
        self.gpu_name = gpu_name.upper().replace(" ", "")
        self.num_gpus = int(num_gpus)
        self.flops_per_token = (
            cfg.playbook_6n_flops_per_token() if use_playbook_6n else cfg.active_flops_per_token()
        )
        self.peak_tflops_per_gpu = float(GPU_PEAK_BF16_TFLOPS.get(self.gpu_name, 2250.0))
        self.step_times_s: list[float] = []

    def record_step(self, elapsed_s: float) -> dict[str, float]:
        dt = max(1e-9, float(elapsed_s))
        self.step_times_s.append(dt)
        tok_s = float(self.tokens_per_step) / dt
        tflops = (tok_s * self.flops_per_token) / 1e12
        mfu = 100.0 * tflops / (self.peak_tflops_per_gpu * float(self.num_gpus))
        return {
            "step_ms": dt * 1e3,
            "tokens_per_sec": tok_s,
            "tokens_per_sec_per_gpu": tok_s / float(self.num_gpus),
            "achieved_tflops": tflops,
            "mfu_pct": mfu,
        }

    def summary(self, *, skip_warmup: int = 0) -> dict[str, Any]:
        times = self.step_times_s[int(skip_warmup) :] or self.step_times_s
        if not times:
            return {"steps": 0, "tokens_per_sec": 0.0, "achieved_tflops": 0.0, "mfu_pct": 0.0}
        med_s = float(np.median(times))
        mean_s = float(np.mean(times))
        tok_s = float(self.tokens_per_step) / med_s
        tflops = (tok_s * self.flops_per_token) / 1e12
        mfu = 100.0 * tflops / (self.peak_tflops_per_gpu * float(self.num_gpus))
        return {
            "steps": len(times),
            "gpu_name": self.gpu_name,
            "num_gpus": self.num_gpus,
            "tokens_per_step": self.tokens_per_step,
            "median_step_ms": med_s * 1e3,
            "mean_step_ms": mean_s * 1e3,
            "tokens_per_sec": tok_s,
            "tokens_per_sec_per_gpu": tok_s / float(self.num_gpus),
            "achieved_tflops": tflops,
            "peak_tflops_total": self.peak_tflops_per_gpu * float(self.num_gpus),
            "mfu_pct": mfu,
        }


# Ensure public signature check for Callable import cleanliness
_LRCallable = Callable[[float | int], float]
