# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Mixture-of-Recursions (MoR) Ragged Per-Token Early-Exit Compaction Runner.

Eliminates ``torch.nonzero`` GPU->CPU host syncs and padded-mask FLOP waste during token-choice
adaptive recursion (Bae et al., NeurIPS 2025, arXiv:2507.10524) by composing:

  1. ``sleek.algorithms.select_flagged`` (CUDAGraph-safe device-wide stream compaction returning
     ``Bounded(indices, count)`` with GPU-resident ``int32`` active count and explicit ``Workspace``).
  2. ``gather_rows_bounded`` & ``scatter_rows_bounded`` (pure-PTX 8.8 ``0 B``-spill kernels with
     2-instruction inactive-CTA early exit and zero-atomic deterministic scatter).
  3. ``mor_update_flags`` (pure-PTX 8.8 monotone per-token router flag update).

Includes exact ``float64`` NumPy oracles (``mor_compacted_reference_f64`` and
``mor_dense_masked_reference_f64``) proving **bit-exact** equivalence between compacted ragged
execution and dense masked execution across arbitrary survival schedules.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from ptx_helpers import (
    gather_rows_bounded,
    gather_rows_bounded_ref_f64,
    mor_update_flags,
    mor_update_flags_ref_f64,
    scatter_rows_bounded,
    scatter_rows_bounded_ref_f64,
)

__all__ = [
    "MoRCompactionRunner",
    "MoRReferenceResult",
    "mor_compacted_reference_f64",
    "mor_compute_savings_report",
    "mor_dense_masked_reference_f64",
    "mor_select_flagged_ref",
]


def mor_select_flagged_ref(token_ids: np.ndarray, flags: np.ndarray) -> tuple[np.ndarray, int]:
    """Exact CPU reference for ``sleek.algorithms.select_flagged(token_ids, flags)``."""
    ids = np.asarray(token_ids, dtype=np.int32).reshape(-1)
    fl = np.asarray(flags, dtype=np.int32).reshape(-1)
    if ids.shape != fl.shape:
        raise ValueError(f"shape mismatch: token_ids={ids.shape} vs flags={fl.shape}")
    kept = ids[fl != 0]
    out = np.zeros_like(ids)
    cnt = int(kept.shape[0])
    if cnt > 0:
        out[:cnt] = kept
    return out, cnt


@dataclass(frozen=True)
class MoRReferenceResult:
    """Complete trace of a Mixture-of-Recursions multi-step rollout."""

    final_hidden: np.ndarray
    survival_counts: tuple[int, ...]
    exit_depths: np.ndarray
    total_active_token_steps: int
    dense_token_steps: int

    @property
    def compute_reduction_ratio(self) -> float:
        return float(self.dense_token_steps) / max(1.0, float(self.total_active_token_steps))


def mor_compacted_reference_f64(
    h_init: np.ndarray,
    step_fn: Callable[[np.ndarray, int], np.ndarray],
    *,
    num_recursions: int,
    initial_flags: np.ndarray | None = None,
    router_weights: Sequence[tuple[np.ndarray, float, float]] | None = None,
    schedule_flags: Sequence[np.ndarray] | None = None,
) -> MoRReferenceResult:
    """Exact NumPy oracle for compacted MoR: ``select_flagged -> gather -> step -> scatter -> flags``.

    Supports either learned per-step routers ``router_weights=[(w_r, b_r, thr_r), ...]`` or
    explicit pre-computed monotone survival flag arrays ``schedule_flags=[flags_0, flags_1, ...]``.
    Note: ``step_fn(h_compact_active, step_idx)`` receives ONLY the ``active_count`` compacted rows!
    """
    h = np.asarray(h_init, dtype=np.float64).copy()
    B = int(h.shape[0])
    R = int(num_recursions)
    token_ids = np.arange(B, dtype=np.int32)

    if schedule_flags is not None:
        if len(schedule_flags) < R:
            raise ValueError(f"schedule_flags needs >= {R} steps, got {len(schedule_flags)}")
        cur_flags = (np.asarray(schedule_flags[0], dtype=np.int32) != 0).astype(np.int32)
    elif initial_flags is not None:
        cur_flags = (np.asarray(initial_flags, dtype=np.int32) != 0).astype(np.int32)
    else:
        cur_flags = np.ones((B,), dtype=np.int32)

    exit_depths = np.zeros((B,), dtype=np.int32)
    counts: list[int] = []

    for r in range(R):
        if schedule_flags is not None and r > 0:
            # Enforce monotone survival (once exited, stays exited)
            cur_flags = ((cur_flags != 0) & (np.asarray(schedule_flags[r], dtype=np.int32) != 0)).astype(np.int32)

        indices, cnt = mor_select_flagged_ref(token_ids, cur_flags)
        counts.append(cnt)
        if cnt == 0:
            break

        # Gather active rows into contiguous prefix [0..cnt)
        h_compact = gather_rows_bounded_ref_f64(h, indices, cnt)
        # Execute core block STRICTLY on the cnt active rows (zero padded FLOPs!)
        h_refined_active = np.asarray(step_fn(h_compact[:cnt], r), dtype=np.float64)
        h_compact_out = np.zeros_like(h_compact)
        h_compact_out[:cnt] = h_refined_active
        # Scatter refined rows back into full batch buffer
        h = scatter_rows_bounded_ref_f64(h, h_compact_out, indices, cnt, accumulate=False)
        exit_depths[indices[:cnt]] = r + 1

        if schedule_flags is None and router_weights is not None and r < len(router_weights):
            w_r, b_r, thr_r = router_weights[r]
            cur_flags = mor_update_flags_ref_f64(h, w_r, cur_flags, b_router=b_r, threshold=thr_r)

    return MoRReferenceResult(
        final_hidden=h,
        survival_counts=tuple(counts),
        exit_depths=exit_depths,
        total_active_token_steps=int(sum(counts)),
        dense_token_steps=B * R,
    )


def mor_dense_masked_reference_f64(
    h_init: np.ndarray,
    step_fn: Callable[[np.ndarray, int], np.ndarray],
    *,
    num_recursions: int,
    initial_flags: np.ndarray | None = None,
    router_weights: Sequence[tuple[np.ndarray, float, float]] | None = None,
    schedule_flags: Sequence[np.ndarray] | None = None,
) -> MoRReferenceResult:
    """Exact dense masked reference (runs ``step_fn`` on all ``B`` rows and masks inactive rows).

    Used to prove **bit-exact** equivalence with ``mor_compacted_reference_f64``.
    """
    h = np.asarray(h_init, dtype=np.float64).copy()
    B = int(h.shape[0])
    R = int(num_recursions)

    if schedule_flags is not None:
        cur_flags = (np.asarray(schedule_flags[0], dtype=np.int32) != 0).astype(np.int32)
    elif initial_flags is not None:
        cur_flags = (np.asarray(initial_flags, dtype=np.int32) != 0).astype(np.int32)
    else:
        cur_flags = np.ones((B,), dtype=np.int32)

    exit_depths = np.zeros((B,), dtype=np.int32)
    counts: list[int] = []

    for r in range(R):
        if schedule_flags is not None and r > 0:
            cur_flags = ((cur_flags != 0) & (np.asarray(schedule_flags[r], dtype=np.int32) != 0)).astype(np.int32)

        cnt = int(np.sum(cur_flags != 0))
        counts.append(cnt)
        if cnt == 0:
            break

        h_all_new = np.asarray(step_fn(h, r), dtype=np.float64)
        mask = (cur_flags != 0)[:, None]
        h = np.where(mask, h_all_new, h)
        exit_depths = np.where(cur_flags != 0, r + 1, exit_depths)

        if schedule_flags is None and router_weights is not None and r < len(router_weights):
            w_r, b_r, thr_r = router_weights[r]
            cur_flags = mor_update_flags_ref_f64(h, w_r, cur_flags, b_router=b_r, threshold=thr_r)

    return MoRReferenceResult(
        final_hidden=h,
        survival_counts=tuple(counts),
        exit_depths=exit_depths,
        total_active_token_steps=int(sum(counts)),
        dense_token_steps=B * R,
    )


def mor_compute_savings_report(
    survival_ratios: Sequence[float] = (1.0, 0.65, 0.35, 0.15),
    *,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Compute exact MoR active-token FLOP and row-bandwidth savings for a survival schedule."""
    B = int(batch_size)
    counts = [int(round(B * float(p))) for p in survival_ratios]
    dense_toks = B * len(counts)
    active_toks = sum(counts)
    saved_frac = 1.0 - (float(active_toks) / max(1.0, float(dense_toks)))
    return {
        "batch_size": B,
        "num_recursions": len(counts),
        "survival_ratios": [round(float(p), 4) for p in survival_ratios],
        "active_counts": counts,
        "dense_token_steps": dense_toks,
        "compacted_token_steps": active_toks,
        "flop_speedup_upper_bound": round(float(dense_toks) / max(1.0, float(active_toks)), 4),
        "saved_compute_fraction": round(saved_frac, 4),
    }


class MoRCompactionRunner:
    """Zero-PyTorch, CUDAGraph-safe Mixture-of-Recursions ragged compaction engine on Blackwell.

    Pre-allocates all compaction metadata, ``sleek.algorithms.Workspace``, and gather/scatter
    scratch buffers up front so every recursion step runs with **0 dynamic allocations** and
    **0 GPU->CPU host synchronizations**.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        hidden_size: int,
        workspace_bytes: int = 1 << 20,
        target: str | None = None,
    ) -> None:
        import sleek
        import sleek.algorithms as alg

        self.batch_size = int(batch_size)
        self.hidden_size = int(hidden_size)
        self.target = target

        self.token_ids = sleek.from_numpy(np.arange(self.batch_size, dtype=np.int32)).to("cuda")
        self.flags_cur = sleek.full((self.batch_size,), 1, dtype=sleek.uint8, device="cuda")
        self.flags_next = sleek.zeros((self.batch_size,), dtype=sleek.uint8, device="cuda")
        self.active_indices = sleek.zeros((self.batch_size,), dtype=sleek.int32, device="cuda")
        self.active_count = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
        self.h_compact_in = sleek.empty((self.batch_size, self.hidden_size), dtype=sleek.bfloat16, device="cuda")
        self.h_compact_out = sleek.empty((self.batch_size, self.hidden_size), dtype=sleek.bfloat16, device="cuda")
        self.alg_ws = alg.Workspace(int(workspace_bytes))

    def compact_step(
        self,
        h_state: Any,
        step_fn: Callable[[Any, Any, Any], None],
        *,
        w_router: Any = None,
        b_router: float = 0.0,
        threshold: float = 0.5,
        stream: Any = None,
    ) -> Any:
        """Run one zero-sync MoR compaction step: ``select_flagged -> gather -> step -> scatter -> flags``.

        ``step_fn(h_compact_in, h_compact_out, active_count)`` operates on the compacted prefix
        ``[0..active_count[0])`` without syncing to CPU. Returns the GPU ``Bounded`` descriptor.
        """
        import contextlib

        import sleek.algorithms as alg
        from sleek import cuda

        ctx = cuda.stream(stream) if stream is not None else contextlib.nullcontext()
        with ctx:
            bounded = alg.select_flagged(
                self.token_ids,
                self.flags_cur,
                out=self.active_indices,
                count=self.active_count,
                workspace=self.alg_ws,
            )
        gather_rows_bounded(
            h_state,
            bounded.data,
            bounded.count,
            out=self.h_compact_in,
            target=self.target,
            stream=stream,
        )
        step_fn(self.h_compact_in, self.h_compact_out, bounded.count)
        scatter_rows_bounded(
            h_state,
            self.h_compact_out,
            bounded.data,
            bounded.count,
            accumulate=False,
            target=self.target,
            stream=stream,
        )
        if w_router is not None:
            mor_update_flags(
                h_state,
                w_router,
                self.flags_cur,
                self.flags_next,
                b_router=b_router,
                threshold=threshold,
                target=self.target,
                stream=stream,
            )
            self.flags_cur, self.flags_next = self.flags_next, self.flags_cur
        return bounded
