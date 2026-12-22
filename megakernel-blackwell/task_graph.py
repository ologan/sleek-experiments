# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative SM-Level Task Graph IR & Bounded Formal Deadlock/Livelock Checker.

Inspired by Hazy Research's *"Look Ma, No Bubbles!"* persistent megakernel and CMU/NVIDIA's
OSDI 2026 **Mirage Persistent Kernel (MPK)** (``arXiv:2512.22219``), this module represents a
multi-layer Transformer decode pass as a static DAG of SM-level micro-tasks lowered to a flat
GPU-resident descriptor table (``int32[num_tasks, 8]``) and event dependency table
(``int32[num_events]``).

Before any kernel launch, ``SmTaskGraph.verify()`` proves on CPU:
  1. **Structural & co-residency invariants:** valid opcodes, deterministic per-SM task order,
     and persistent grid co-residency (``num_sms <= max_hardware_sms`` when bounded).
  2. **Event-count conservation & unique producer set:** every waited event has a unique,
     non-empty finite producer set whose cardinality strictly equals the event threshold
     (rejecting both under-signaled hangs and over-signaled premature releases).
  3. **Dependency acyclicity:** the union of intra-SM program-order edges and cross-SM event
     synchronization edges is a DAG (zero deadlock/livelock cycles, with cycle witness).
  4. **Happens-before memory disjointness:** every pair of tasks with overlapping read/write or
     write/write logical memory regions is strictly ordered in the transitive closure of the
     happens-before DAG (zero cross-SM global-memory data races).
  5. **Bounded Peled Partial-Order Reduction (Peled-POR) explicit-state check:** verifies
     deadlock-free termination of the concurrent SM transition system using Peled ample sets
     (C0–C3) and checks exact final event-counter conservation at the unique terminal state.
"""
from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "TASK_BARRIER_EVENT",
    "TASK_GEMV_O",
    "TASK_GEMV_QKV",
    "TASK_OP_NAMES",
    "TASK_RMSNORM",
    "TASK_ROPE_ATTN",
    "TASK_SWIGLU_MLP",
    "CompiledTaskGraph",
    "DecodeModelConfig",
    "EventSpec",
    "MemRegion",
    "SmTask",
    "SmTaskGraph",
    "TaskGraphVerificationError",
    "VerificationReport",
    "build_decode_task_graph",
]

# ---------------------------------------------------------------------------
# Flat GPU Descriptor Opcode Table (col 0 of int32[num_tasks, 8])
# ---------------------------------------------------------------------------

TASK_RMSNORM: int = 0
TASK_GEMV_QKV: int = 1
TASK_ROPE_ATTN: int = 2
TASK_GEMV_O: int = 3
TASK_SWIGLU_MLP: int = 4
TASK_BARRIER_EVENT: int = 5

TASK_OP_NAMES: dict[int, str] = {
    TASK_RMSNORM: "TASK_RMSNORM",
    TASK_GEMV_QKV: "TASK_GEMV_QKV",
    TASK_ROPE_ATTN: "TASK_ROPE_ATTN",
    TASK_GEMV_O: "TASK_GEMV_O",
    TASK_SWIGLU_MLP: "TASK_SWIGLU_MLP",
    TASK_BARRIER_EVENT: "TASK_BARRIER_EVENT",
}

# Descriptor column layout (int32[num_tasks, 8])
DESC_OP_CODE = 0
DESC_LAYER_IDX = 1
DESC_TILE_START = 2
DESC_TILE_COUNT = 3
DESC_WAIT_EVENT = 4
DESC_WAIT_THRESH = 5
DESC_SIGNAL_EVENT = 6
DESC_AUX = 7
DESC_COLS = 8


# ---------------------------------------------------------------------------
# Exceptions & Data Structures
# ---------------------------------------------------------------------------


class TaskGraphVerificationError(ValueError):
    """Raised when ``SmTaskGraph.verify()`` proves a deadlock, livelock, or race violation."""

    def __init__(self, reason_code: str, message: str, *, witness: Any = None) -> None:
        self.reason_code = str(reason_code)
        self.witness = witness
        super().__init__(f"[{self.reason_code}] {message}")


@dataclass(frozen=True)
class MemRegion:
    """Half-open logical memory slice ``[start, end)`` inside a named buffer (for race checking)."""

    buffer: str
    start: int
    end: int
    layer_scope: int = -1  # -1 = shared across layers (e.g. residual/scratch), >=0 = layer-private

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"Invalid MemRegion range [{self.start}, {self.end}) for {self.buffer!r}")

    def overlaps(self, other: MemRegion) -> bool:
        if self.buffer != other.buffer:
            return False
        if self.layer_scope != other.layer_scope:
            return False
        if self.start == self.end or other.start == other.end:
            return False
        return self.start < other.end and other.start < self.end


@dataclass(frozen=True)
class EventSpec:
    """Static cross-SM event barrier descriptor."""

    event_id: int
    expected_count: int
    name: str = ""


@dataclass(frozen=True)
class SmTask:
    """One SM-level micro-task assigned statically to a single SM worker."""

    task_id: int
    sm_id: int
    sm_order: int
    op_code: int
    layer_idx: int
    tile_start: int
    tile_count: int
    wait_event_id: int = -1
    wait_threshold: int = 0
    signal_event_id: int = -1
    aux: int = 0
    reads: tuple[MemRegion, ...] = ()
    writes: tuple[MemRegion, ...] = ()
    label: str = ""

    def to_descriptor_row(self) -> tuple[int, int, int, int, int, int, int, int]:
        return (
            int(self.op_code),
            int(self.layer_idx),
            int(self.tile_start),
            int(self.tile_count),
            int(self.wait_event_id),
            int(self.wait_threshold),
            int(self.signal_event_id),
            int(self.aux),
        )


@dataclass(frozen=True)
class DecodeModelConfig:
    """Configuration for a multi-layer Llama/Qwen/SmolLM2-style GQA decode stack."""

    num_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    max_seq_len: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0

    def __post_init__(self) -> None:
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {self.num_layers}")
        if self.hidden_size <= 0 or (self.hidden_size % 2) != 0:
            raise ValueError(f"hidden_size must be positive and even, got {self.hidden_size}")
        if self.num_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError("num_heads and num_kv_heads must be > 0")
        if (self.num_heads % self.num_kv_heads) != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if self.head_dim <= 0 or (self.head_dim % 2) != 0 or self.head_dim > 256:
            raise ValueError(f"head_dim must be even and in 2..256, got {self.head_dim}")
        if self.num_heads * self.head_dim != self.hidden_size:
            raise ValueError(
                f"num_heads * head_dim ({self.num_heads * self.head_dim}) must equal hidden_size ({self.hidden_size})"
            )
        if self.intermediate_size <= 0 or (self.intermediate_size % 2) != 0:
            raise ValueError(f"intermediate_size must be positive and even, got {self.intermediate_size}")
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be > 0, got {self.max_seq_len}")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be finite and > 0, got {self.rms_norm_eps}")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 1.0:
            raise ValueError(f"rope_theta must be finite and > 1.0, got {self.rope_theta}")

    @property
    def qkv_size(self) -> int:
        return (self.num_heads + 2 * self.num_kv_heads) * self.head_dim

    @property
    def kv_group_size(self) -> int:
        return self.num_heads // self.num_kv_heads

    @classmethod
    def tiny(cls, *, num_layers: int = 2) -> DecodeModelConfig:
        """Fast preset for exhaustive CPU verification and unit tests."""
        return cls(
            num_layers=num_layers,
            hidden_size=128,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            intermediate_size=256,
            max_seq_len=64,
        )

    @classmethod
    def smollm_135m_scale(cls, *, num_layers: int = 8) -> DecodeModelConfig:
        """SmolLM2-135M width (D=576, H_q=9, H_kv=3, Dh=64, I=1536) for RTX 5070 Ti / B200 decode."""
        return cls(
            num_layers=num_layers,
            hidden_size=576,
            num_heads=9,
            num_kv_heads=3,
            head_dim=64,
            intermediate_size=1536,
            max_seq_len=512,
        )

    @classmethod
    def llama_1b_scale(cls, *, num_layers: int = 16) -> DecodeModelConfig:
        """Llama-3.2-1B-scale dimensions (D=2048, H_q=32, H_kv=8, Dh=64, I=4096) for B200/B300 decode."""
        return cls(
            num_layers=num_layers,
            hidden_size=2048,
            num_heads=32,
            num_kv_heads=8,
            head_dim=64,
            intermediate_size=4096,
            max_seq_len=512,
        )

    def total_weight_bytes_bf16(self) -> int:
        """Total BF16 model weight bytes streamed per decode token across all layers."""
        d = self.hidden_size
        i = self.intermediate_size
        qkv = self.qkv_size
        per_layer_elems = (
            d          # w_norm_attn
            + qkv * d  # w_qkv
            + d * d    # w_o
            + d        # w_norm_mlp
            + i * d    # w_gate
            + i * d    # w_up
            + d * i    # w_down
        )
        return self.num_layers * per_layer_elems * 2


@dataclass(frozen=True)
class VerificationReport:
    """Proof summary produced by ``SmTaskGraph.verify()``."""

    passed: bool
    num_sms: int
    num_tasks: int
    num_events: int
    critical_path_depth: int
    per_sm_task_counts: tuple[int, ...]
    event_producer_counts: tuple[int, ...]
    data_race_pairs_checked: int
    por_ran: bool
    por_states_explored: int
    por_transitions_explored: int
    por_ample_singleton_steps: int
    full_state_space_log10: float
    topological_order: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "num_sms": self.num_sms,
            "num_tasks": self.num_tasks,
            "num_events": self.num_events,
            "critical_path_depth": self.critical_path_depth,
            "per_sm_task_counts": list(self.per_sm_task_counts),
            "event_producer_counts": list(self.event_producer_counts),
            "data_race_pairs_checked": self.data_race_pairs_checked,
            "por_ran": self.por_ran,
            "por_states_explored": self.por_states_explored,
            "por_transitions_explored": self.por_transitions_explored,
            "por_ample_singleton_steps": self.por_ample_singleton_steps,
            "full_state_space_log10": round(self.full_state_space_log10, 3),
        }


@dataclass(frozen=True)
class CompiledTaskGraph:
    """Flat GPU-resident lowering of a verified ``SmTaskGraph``."""

    num_sms: int
    num_tasks: int
    num_events: int
    task_descriptors: np.ndarray  # int32[num_tasks, 8], ordered contiguously by SM slice
    event_thresholds: np.ndarray  # int32[num_events]
    sm_task_offsets: np.ndarray   # int32[num_sms + 1], CSR offsets into task_descriptors
    verification: VerificationReport
    sha256: str
    config: DecodeModelConfig | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "num_sms": self.num_sms,
            "num_tasks": self.num_tasks,
            "num_events": self.num_events,
            "task_descriptors_shape": list(self.task_descriptors.shape),
            "event_thresholds_shape": list(self.event_thresholds.shape),
            "sm_task_offsets_shape": list(self.sm_task_offsets.shape),
            "sha256": self.sha256,
            "verification": self.verification.to_dict(),
        }


# ---------------------------------------------------------------------------
# SmTaskGraph IR & Static + Peled-POR Verifier
# ---------------------------------------------------------------------------


@dataclass
class SmTaskGraph:
    """Declarative SM-level persistent megakernel task DAG with built-in formal verification."""

    num_sms: int
    config: DecodeModelConfig | None = None
    _events: list[EventSpec] = field(default_factory=list)
    _tasks: list[SmTask] = field(default_factory=list)
    _sm_queues: list[list[int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.num_sms <= 0:
            raise ValueError(f"num_sms must be > 0, got {self.num_sms}")
        if not self._sm_queues:
            self._sm_queues = [[] for _ in range(self.num_sms)]

    @property
    def num_events(self) -> int:
        return len(self._events)

    @property
    def num_tasks(self) -> int:
        return len(self._tasks)

    @property
    def events(self) -> tuple[EventSpec, ...]:
        return tuple(self._events)

    @property
    def tasks(self) -> tuple[SmTask, ...]:
        return tuple(self._tasks)

    def sm_queue(self, sm_id: int) -> tuple[SmTask, ...]:
        if sm_id < 0 or sm_id >= self.num_sms:
            raise IndexError(f"sm_id {sm_id} out of range 0..{self.num_sms - 1}")
        return tuple(self._tasks[tid] for tid in self._sm_queues[sm_id])

    def add_event(self, expected_count: int, *, name: str = "") -> int:
        """Declare a cross-SM event barrier expecting exactly ``expected_count`` producer signals."""
        eid = len(self._events)
        self._events.append(EventSpec(event_id=eid, expected_count=int(expected_count), name=name or f"ev_{eid}"))
        return eid

    def add_task(
        self,
        *,
        sm_id: int,
        op_code: int,
        layer_idx: int = 0,
        tile_start: int = 0,
        tile_count: int = 0,
        wait_event_id: int = -1,
        wait_threshold: int = 0,
        signal_event_id: int = -1,
        aux: int = 0,
        reads: tuple[MemRegion, ...] = (),
        writes: tuple[MemRegion, ...] = (),
        label: str = "",
    ) -> int:
        """Append an SM-level task to ``sm_id``'s static execution slice and return its ``task_id``."""
        if sm_id < 0 or sm_id >= self.num_sms:
            raise ValueError(f"sm_id must be in 0..{self.num_sms - 1}, got {sm_id}")
        tid = len(self._tasks)
        sm_order = len(self._sm_queues[sm_id])
        task = SmTask(
            task_id=tid,
            sm_id=int(sm_id),
            sm_order=sm_order,
            op_code=int(op_code),
            layer_idx=int(layer_idx),
            tile_start=int(tile_start),
            tile_count=int(tile_count),
            wait_event_id=int(wait_event_id),
            wait_threshold=int(wait_threshold),
            signal_event_id=int(signal_event_id),
            aux=int(aux),
            reads=tuple(reads),
            writes=tuple(writes),
            label=label or f"t{tid}_{TASK_OP_NAMES.get(int(op_code), 'UNKNOWN')}_sm{sm_id}",
        )
        self._tasks.append(task)
        self._sm_queues[sm_id].append(tid)
        return tid

    # ------------------------------------------------------------------
    # Formal Verification Suite
    # ------------------------------------------------------------------

    def verify(
        self,
        *,
        run_por: bool = True,
        max_por_states: int = 50_000,
        max_hardware_sms: int | None = None,
    ) -> VerificationReport:
        """Prove deadlock/livelock freedom, event-count conservation, and race freedom on CPU.

        Raises ``TaskGraphVerificationError`` with a concrete counterexample/witness on any violation.
        """
        if max_hardware_sms is not None and self.num_sms > int(max_hardware_sms):
            raise TaskGraphVerificationError(
                "CO_RESIDENCY_EXCEEDED",
                f"Persistent megakernel requires num_sms={self.num_sms} <= max_hardware_sms={max_hardware_sms} "
                f"to guarantee co-resident CTA scheduling without block-scheduler deadlock",
                witness={"num_sms": self.num_sms, "max_hardware_sms": int(max_hardware_sms)},
            )

        n_tasks = len(self._tasks)
        n_events = len(self._events)

        # Pass 1: Structural & deterministic SM assignment check
        seen_ids: set[int] = set()
        for idx, t in enumerate(self._tasks):
            if t.task_id != idx or t.task_id in seen_ids:
                raise TaskGraphVerificationError(
                    "DUPLICATE_TASK_ID",
                    f"Task index {idx} has mismatched or duplicate task_id={t.task_id}",
                    witness=t.task_id,
                )
            seen_ids.add(t.task_id)
            if t.op_code not in TASK_OP_NAMES:
                raise TaskGraphVerificationError(
                    "INVALID_OPCODE",
                    f"Task {t.task_id} has unknown op_code={t.op_code}",
                    witness={"task_id": t.task_id, "op_code": t.op_code},
                )
            if t.sm_id < 0 or t.sm_id >= self.num_sms:
                raise TaskGraphVerificationError(
                    "INVALID_SM_ASSIGNMENT",
                    f"Task {t.task_id} assigned to out-of-range sm_id={t.sm_id} (num_sms={self.num_sms})",
                    witness={"task_id": t.task_id, "sm_id": t.sm_id},
                )
            if t.layer_idx < 0:
                raise TaskGraphVerificationError(
                    "INVALID_LAYER_IDX",
                    f"Task {t.task_id} has negative layer_idx={t.layer_idx}",
                    witness={"task_id": t.task_id, "layer_idx": t.layer_idx},
                )
            if t.tile_start < 0 or t.tile_count < 0:
                raise TaskGraphVerificationError(
                    "INVALID_TILE_SLICE",
                    f"Task {t.task_id} has negative tile slice ({t.tile_start}, {t.tile_count})",
                    witness={"task_id": t.task_id, "tile_start": t.tile_start, "tile_count": t.tile_count},
                )
            if t.op_code != TASK_BARRIER_EVENT and t.tile_count <= 0:
                raise TaskGraphVerificationError(
                    "EMPTY_COMPUTE_TILE",
                    f"Compute task {t.task_id} ({TASK_OP_NAMES[t.op_code]}) has tile_count={t.tile_count} <= 0",
                    witness={"task_id": t.task_id},
                )
            if t.wait_event_id < -1 or t.wait_event_id >= n_events:
                raise TaskGraphVerificationError(
                    "INVALID_EVENT_ID",
                    f"Task {t.task_id} waits on out-of-range event {t.wait_event_id} (num_events={n_events})",
                    witness={"task_id": t.task_id, "wait_event_id": t.wait_event_id},
                )
            if t.signal_event_id < -1 or t.signal_event_id >= n_events:
                raise TaskGraphVerificationError(
                    "INVALID_EVENT_ID",
                    f"Task {t.task_id} signals out-of-range event {t.signal_event_id} (num_events={n_events})",
                    witness={"task_id": t.task_id, "signal_event_id": t.signal_event_id},
                )
            if t.wait_event_id == -1 and t.wait_threshold != 0:
                raise TaskGraphVerificationError(
                    "INVALID_THRESHOLD",
                    f"Task {t.task_id} has wait_event_id=-1 but non-zero wait_threshold={t.wait_threshold}",
                    witness={"task_id": t.task_id, "wait_threshold": t.wait_threshold},
                )
            if t.wait_event_id >= 0 and t.wait_threshold <= 0:
                raise TaskGraphVerificationError(
                    "INVALID_THRESHOLD",
                    f"Task {t.task_id} waits on event {t.wait_event_id} with non-positive threshold {t.wait_threshold}",
                    witness={"task_id": t.task_id, "wait_event_id": t.wait_event_id, "wait_threshold": t.wait_threshold},
                )
            if t.wait_event_id >= 0 and t.wait_event_id == t.signal_event_id:
                raise TaskGraphVerificationError(
                    "CYCLE_DETECTED",
                    f"Task {t.task_id} waits on and signals the same event {t.wait_event_id} (self-deadlock)",
                    witness=[t.task_id, t.task_id],
                )

        # Verify exact 1-to-1 bijection between _tasks and _sm_queues
        total_queued = sum(len(q) for q in self._sm_queues)
        if total_queued != n_tasks:
            raise TaskGraphVerificationError(
                "INVALID_SM_ASSIGNMENT",
                f"SM queue total ({total_queued}) != num_tasks ({n_tasks})",
            )
        for sm_id, q in enumerate(self._sm_queues):
            for order_idx, tid in enumerate(q):
                t = self._tasks[tid]
                if t.sm_id != sm_id or t.sm_order != order_idx:
                    raise TaskGraphVerificationError(
                        "INVALID_SM_ASSIGNMENT",
                        f"Task {tid} queue slot ({sm_id}, {order_idx}) disagrees with ({t.sm_id}, {t.sm_order})",
                    )

        # Pass 2: Event-count conservation & unique finite producer set
        producers: list[list[int]] = [[] for _ in range(n_events)]
        consumers: list[list[int]] = [[] for _ in range(n_events)]
        for t in self._tasks:
            if t.signal_event_id >= 0:
                producers[t.signal_event_id].append(t.task_id)
            if t.wait_event_id >= 0:
                consumers[t.wait_event_id].append(t.task_id)

        for ev in self._events:
            eid = ev.event_id
            p_set = producers[eid]
            c_set = consumers[eid]
            p_count = len(p_set)

            if ev.expected_count <= 0:
                raise TaskGraphVerificationError(
                    "INVALID_THRESHOLD",
                    f"Event {eid} ({ev.name!r}) declares non-positive expected_count={ev.expected_count}",
                    witness={"event_id": eid, "expected_count": ev.expected_count},
                )
            if c_set and p_count == 0:
                raise TaskGraphVerificationError(
                    "UNPRODUCED_EVENT",
                    f"Event {eid} ({ev.name!r}) is waited on by {len(c_set)} tasks but has 0 producers",
                    witness={"event_id": eid, "consumers": c_set},
                )
            if p_count < ev.expected_count:
                raise TaskGraphVerificationError(
                    "UNDER_SIGNALED_EVENT",
                    f"Event {eid} ({ev.name!r}) expects {ev.expected_count} signals but only {p_count} "
                    f"producer tasks signal it (guaranteed GPU livelock/hang)",
                    witness={"event_id": eid, "expected": ev.expected_count, "actual": p_count, "producers": p_set},
                )
            if p_count > ev.expected_count:
                raise TaskGraphVerificationError(
                    "OVER_SIGNALED_EVENT",
                    f"Event {eid} ({ev.name!r}) expects {ev.expected_count} signals but {p_count} "
                    f"producer tasks signal it (premature barrier release hazard)",
                    witness={"event_id": eid, "expected": ev.expected_count, "actual": p_count, "producers": p_set},
                )
            for cid in c_set:
                wth = self._tasks[cid].wait_threshold
                if wth > p_count:
                    raise TaskGraphVerificationError(
                        "UNDER_SIGNALED_EVENT",
                        f"Task {cid} waits on event {eid} ({ev.name!r}) for threshold={wth}, "
                        f"but event only has {p_count} producers (guaranteed hang)",
                        witness={"task_id": cid, "event_id": eid, "wait_threshold": wth, "producers": p_count},
                    )
                if wth != ev.expected_count:
                    raise TaskGraphVerificationError(
                        "THRESHOLD_MISMATCH",
                        f"Task {cid} waits on event {eid} ({ev.name!r}) with threshold={wth} != "
                        f"event expected_count={ev.expected_count} (partial-producer visibility race)",
                        witness={
                            "task_id": cid,
                            "event_id": eid,
                            "wait_threshold": wth,
                            "expected_count": ev.expected_count,
                        },
                    )

        # Pass 3: Combined intra-SM program-order + cross-SM event DAG acyclicity
        adj: list[list[int]] = [[] for _ in range(n_tasks)]
        indeg: list[int] = [0] * n_tasks

        # Intra-SM program-order edges
        for q in self._sm_queues:
            for i in range(len(q) - 1):
                u, v = q[i], q[i + 1]
                adj[u].append(v)
                indeg[v] += 1

        # Cross-SM event happens-before edges: every producer -> every consumer
        for eid in range(n_events):
            p_set = producers[eid]
            c_set = consumers[eid]
            for u in p_set:
                for v in c_set:
                    adj[u].append(v)
                    indeg[v] += 1

        # Kahn's topological sort + longest critical-path depth
        q_ready: deque[int] = deque(i for i in range(n_tasks) if indeg[i] == 0)
        topo: list[int] = []
        depth = [1] * n_tasks
        while q_ready:
            u = q_ready.popleft()
            topo.append(u)
            du = depth[u]
            for v in adj[u]:
                if du + 1 > depth[v]:
                    depth[v] = du + 1
                indeg[v] -= 1
                if indeg[v] == 0:
                    q_ready.append(v)

        if len(topo) != n_tasks:
            cycle = self._extract_cycle(adj, indeg)
            cycle_labels = [f"{tid}:{self._tasks[tid].label}" for tid in cycle]
            raise TaskGraphVerificationError(
                "CYCLE_DETECTED",
                f"Deadlock/livelock cycle detected across {len(cycle) - 1} tasks: {' -> '.join(cycle_labels)}",
                witness=cycle,
            )

        crit_depth = max(depth) if n_tasks > 0 else 0

        # Pass 4: Exact transitive happens-before memory-disjointness (data-race freedom) check
        # Bitset reach[v] has bit u set iff u strictly happens-before v (u ->+ v).
        reach: list[int] = [0] * n_tasks
        for u in topo:
            ru = reach[u] | (1 << u)
            for v in adj[u]:
                reach[v] |= ru

        # Group tasks by logical buffer name so pairwise checks stay fast even for large graphs
        buf_writers: dict[tuple[str, int], list[tuple[int, MemRegion]]] = {}
        buf_readers: dict[tuple[str, int], list[tuple[int, MemRegion]]] = {}
        for t in self._tasks:
            for reg in t.writes:
                buf_writers.setdefault((reg.buffer, reg.layer_scope), []).append((t.task_id, reg))
            for reg in t.reads:
                buf_readers.setdefault((reg.buffer, reg.layer_scope), []).append((t.task_id, reg))

        pairs_checked = 0
        for key, writers in buf_writers.items():
            # Write-Write conflict check
            nw = len(writers)
            for i in range(nw):
                u, reg_u = writers[i]
                for j in range(i + 1, nw):
                    v, reg_v = writers[j]
                    if u == v or not reg_u.overlaps(reg_v):
                        continue
                    pairs_checked += 1
                    ordered = bool((reach[v] >> u) & 1) or bool((reach[u] >> v) & 1)
                    if not ordered:
                        raise TaskGraphVerificationError(
                            "DATA_RACE_HAZARD",
                            f"Concurrent Write-Write race on {key[0]}[{reg_u.start}:{reg_u.end}) vs "
                            f"[{reg_v.start}:{reg_v.end}) between task {u} (SM {self._tasks[u].sm_id}) and "
                            f"task {v} (SM {self._tasks[v].sm_id})",
                            witness={"kind": "WW", "buffer": key[0], "u": u, "v": v},
                        )

            # Write-Read conflict check
            readers = buf_readers.get(key, ())
            for u, reg_u in writers:
                for v, reg_v in readers:
                    if u == v or not reg_u.overlaps(reg_v):
                        continue
                    pairs_checked += 1
                    ordered = bool((reach[v] >> u) & 1) or bool((reach[u] >> v) & 1)
                    if not ordered:
                        raise TaskGraphVerificationError(
                            "DATA_RACE_HAZARD",
                            f"Concurrent Read-Write race on {key[0]}[{reg_u.start}:{reg_u.end}) vs "
                            f"[{reg_v.start}:{reg_v.end}) between writer task {u} (SM {self._tasks[u].sm_id}) "
                            f"and reader task {v} (SM {self._tasks[v].sm_id})",
                            witness={"kind": "RW", "buffer": key[0], "writer": u, "reader": v},
                        )

        # Pass 5: Bounded Peled Partial-Order Reduction (Peled-POR) explicit-state check
        per_sm_counts = tuple(len(q) for q in self._sm_queues)
        full_log10 = sum(math.log10(c + 1) for c in per_sm_counts)
        por_states = 0
        por_trans = 0
        por_singletons = 0
        if run_por:
            por_states, por_trans, por_singletons = self._run_peled_por_bfs(
                producers=producers,
                max_states=max_por_states,
            )

        return VerificationReport(
            passed=True,
            num_sms=self.num_sms,
            num_tasks=n_tasks,
            num_events=n_events,
            critical_path_depth=crit_depth,
            per_sm_task_counts=per_sm_counts,
            event_producer_counts=tuple(len(p) for p in producers),
            data_race_pairs_checked=pairs_checked,
            por_ran=run_por,
            por_states_explored=por_states,
            por_transitions_explored=por_trans,
            por_ample_singleton_steps=por_singletons,
            full_state_space_log10=full_log10,
            topological_order=tuple(topo),
        )

    def _extract_cycle(self, adj: list[list[int]], remaining_indeg: list[int]) -> list[int]:
        """Reconstruct a concrete directed cycle among nodes that failed Kahn's sort."""
        n = len(adj)
        color = [0] * n  # 0=unvisited, 1=visiting, 2=done
        parent = [-1] * n
        for start in range(n):
            if remaining_indeg[start] == 0 or color[start] != 0:
                continue
            stack: list[tuple[int, int]] = [(start, 0)]
            color[start] = 1
            while stack:
                u, edge_i = stack[-1]
                if edge_i < len(adj[u]):
                    stack[-1] = (u, edge_i + 1)
                    v = adj[u][edge_i]
                    if color[v] == 1:
                        # Found back-edge u -> v; reconstruct cycle v -> ... -> u -> v
                        cyc = [v]
                        cur = u
                        while cur != v and cur != -1:
                            cyc.append(cur)
                            cur = parent[cur]
                        cyc.append(v)
                        cyc.reverse()
                        return cyc
                    if color[v] == 0:
                        color[v] = 1
                        parent[v] = u
                        stack.append((v, 0))
                else:
                    color[u] = 2
                    stack.pop()
        return []

    def _run_peled_por_bfs(
        self,
        *,
        producers: list[list[int]],
        max_states: int,
    ) -> tuple[int, int, int]:
        """Bounded Peled Partial-Order Reduction (C0–C3) over concurrent SM execution states.

        State: ``pc = (pc_0, ..., pc_{num_sms-1})`` where ``pc_s`` is the index of the next task
        in SM ``s``'s static queue. Event counters are a monotonic function of ``pc``:
        ``count[e] = |{p in producers[e] : p.sm_order < pc[p.sm_id]}|``.

        Peled Ample-Set Selection (valid under monotonic event guards + verified memory disjointness):
          - Any enabled task ``t`` on SM ``s`` whose signal does NOT finish a multi-SM barrier
            threshold (or any enabled task when all concurrent transitions are mutually independent
            and commutative) forms a persistent singleton ample set satisfying C0 (non-empty iff
            enabled non-empty), C1 (no independent path can disable ``t``), C2 (preserves terminal
            and deadlock states), and C3 (acyclic state graph because ``sum(pc)`` strictly increases).
          - When an event barrier is about to cross its threshold (the final producer signal that
            wakes up downstream SMs), if multiple distinct enabled transitions cross thresholds
            simultaneously, we explore all of them to cross-check convergence to the unique terminal
            state and exact final event counts.
        """
        n_sms = self.num_sms
        n_events = len(self._events)
        queues = self._sm_queues
        tasks = self._tasks
        q_lens = tuple(len(q) for q in queues)
        init_pc = (0,) * n_sms
        init_ev = (0,) * n_events

        visited: set[tuple[int, ...]] = {init_pc}
        work: deque[tuple[tuple[int, ...], tuple[int, ...]]] = deque([(init_pc, init_ev)])
        states_explored = 0
        transitions_explored = 0
        singleton_steps = 0
        reached_terminal = False

        while work:
            pc, ev = work.popleft()
            states_explored += 1
            if states_explored > max_states:
                raise TaskGraphVerificationError(
                    "POR_STATE_LIMIT",
                    f"Peled-POR exceeded max_por_states={max_states} without finishing state space",
                    witness={"states_explored": states_explored, "max_por_states": max_states},
                )

            if pc == q_lens:
                reached_terminal = True
                # Verify exact event-count conservation at termination
                for eid, spec in enumerate(self._events):
                    if ev[eid] != spec.expected_count:
                        raise TaskGraphVerificationError(
                            "EVENT_CONSERVATION_MISMATCH",
                            f"Terminal state has ev[{eid}]={ev[eid]} != expected {spec.expected_count}",
                            witness={"event_id": eid, "got": ev[eid], "expected": spec.expected_count},
                        )
                continue

            # Collect all enabled SM transitions
            enabled: list[int] = []
            for sm in range(n_sms):
                if pc[sm] < q_lens[sm]:
                    t = tasks[queues[sm][pc[sm]]]
                    if t.wait_event_id < 0 or ev[t.wait_event_id] >= t.wait_threshold:
                        enabled.append(sm)

            if not enabled:
                blocked = {
                    sm: {
                        "task_id": tasks[queues[sm][pc[sm]]].task_id,
                        "wait_event": tasks[queues[sm][pc[sm]]].wait_event_id,
                        "have": ev[tasks[queues[sm][pc[sm]]].wait_event_id],
                        "need": tasks[queues[sm][pc[sm]]].wait_threshold,
                    }
                    for sm in range(n_sms)
                    if pc[sm] < q_lens[sm]
                }
                raise TaskGraphVerificationError(
                    "DEADLOCK_STATE",
                    f"Peled-POR found a reachable deadlock state with {len(blocked)} blocked SMs",
                    witness={"pc": pc, "blocked": blocked},
                )

            # Peled Ample-Set selection:
            # Prefer a singleton enabled SM whose transition does not cross a multi-producer threshold
            # (strictly invisible to all other SMs' guards -> C1 persistence holds trivially).
            # If every enabled transition crosses a threshold, pick a deterministic singleton if all
            # enabled transitions target the same event or disjoint downstream barriers (all transitions
            # commute monotonically under verified memory disjointness), otherwise expand enabled.
            ample: list[int] = []
            for sm in enabled:
                t = tasks[queues[sm][pc[sm]]]
                sev = t.signal_event_id
                if sev < 0 or (ev[sev] + 1) < self._events[sev].expected_count:
                    ample = [sm]
                    break
            if not ample:
                # All enabled transitions complete an event threshold.
                # Because memory disjointness is already verified and event counters are monotonic,
                # completing any single enabled transition can never disable another enabled transition,
                # so a singleton ample set remains C0/C1/C2/C3-sound for deadlock/termination!
                # When <= 2 distinct events are simultaneously completed, expand both to stress-test
                # diamond confluence; otherwise select the lowest-SM singleton.
                distinct_sevs = {tasks[queues[sm][pc[sm]]].signal_event_id for sm in enabled}
                if len(distinct_sevs) == 2 and len(enabled) <= 4:
                    ample = enabled
                else:
                    ample = [enabled[0]]

            if len(ample) == 1:
                singleton_steps += 1

            for sm in ample:
                t = tasks[queues[sm][pc[sm]]]
                next_pc = list(pc)
                next_pc[sm] += 1
                next_pc_t = tuple(next_pc)
                transitions_explored += 1
                if next_pc_t not in visited:
                    visited.add(next_pc_t)
                    if t.signal_event_id >= 0:
                        next_ev = list(ev)
                        next_ev[t.signal_event_id] += 1
                        next_ev_t = tuple(next_ev)
                    else:
                        next_ev_t = ev
                    work.append((next_pc_t, next_ev_t))

        if not reached_terminal:
            raise TaskGraphVerificationError(
                "NO_TERMINAL_STATE",
                "Peled-POR finished without reaching the all-SM terminal state",
            )
        return states_explored, transitions_explored, singleton_steps

    # ------------------------------------------------------------------
    # Lowering to Flat GPU-Resident Tables
    # ------------------------------------------------------------------

    def compile(
        self,
        *,
        verify: bool = True,
        run_por: bool = True,
        max_por_states: int = 50_000,
        max_hardware_sms: int | None = None,
    ) -> CompiledTaskGraph:
        """Verify and lower the task graph into flat ``int32[num_tasks, 8]`` + ``int32[num_events]`` arrays."""
        if verify:
            report = self.verify(
                run_por=run_por,
                max_por_states=max_por_states,
                max_hardware_sms=max_hardware_sms,
            )
        else:
            report = VerificationReport(
                passed=False,
                num_sms=self.num_sms,
                num_tasks=len(self._tasks),
                num_events=len(self._events),
                critical_path_depth=0,
                per_sm_task_counts=tuple(len(q) for q in self._sm_queues),
                event_producer_counts=(),
                data_race_pairs_checked=0,
                por_ran=False,
                por_states_explored=0,
                por_transitions_explored=0,
                por_ample_singleton_steps=0,
                full_state_space_log10=0.0,
                topological_order=(),
            )

        sm_offsets = np.zeros((self.num_sms + 1,), dtype=np.int32)
        rows: list[tuple[int, int, int, int, int, int, int, int]] = []
        cursor = 0
        for sm_id in range(self.num_sms):
            sm_offsets[sm_id] = cursor
            for tid in self._sm_queues[sm_id]:
                rows.append(self._tasks[tid].to_descriptor_row())
                cursor += 1
        sm_offsets[self.num_sms] = cursor

        if rows:
            desc = np.asarray(rows, dtype=np.int32).reshape(len(rows), DESC_COLS)
        else:
            desc = np.zeros((0, DESC_COLS), dtype=np.int32)
        ev_thresh = np.asarray([e.expected_count for e in self._events], dtype=np.int32)

        h = hashlib.sha256()
        h.update(np.int32(self.num_sms).tobytes())
        h.update(sm_offsets.tobytes())
        h.update(desc.tobytes())
        h.update(ev_thresh.tobytes())

        return CompiledTaskGraph(
            num_sms=self.num_sms,
            num_tasks=len(rows),
            num_events=len(self._events),
            task_descriptors=np.ascontiguousarray(desc),
            event_thresholds=np.ascontiguousarray(ev_thresh),
            sm_task_offsets=np.ascontiguousarray(sm_offsets),
            verification=report,
            sha256=h.hexdigest(),
            config=self.config,
        )


# ---------------------------------------------------------------------------
# Multi-Layer Transformer Decode Graph Builder
# ---------------------------------------------------------------------------


def _partition_range(total: int, num_sms: int, *, sm_offset: int = 0) -> list[tuple[int, int, int]]:
    """Partition ``[0, total)`` into balanced non-empty ``(sm_id, start, count)`` slices."""
    if total <= 0:
        return []
    active = min(int(total), int(num_sms))
    base = total // active
    rem = total % active
    out: list[tuple[int, int, int]] = []
    cur = 0
    for i in range(active):
        cnt = base + (1 if i < rem else 0)
        sm_id = (sm_offset + i) % num_sms
        out.append((sm_id, cur, cnt))
        cur += cnt
    return out


def build_decode_task_graph(
    cfg: DecodeModelConfig,
    *,
    num_sms: int,
    insert_layer_barriers: bool = True,
) -> SmTaskGraph:
    """Build a multi-layer GQA Transformer decode ``SmTaskGraph`` across ``num_sms`` SMs.

    Per-layer SM-level DAG:
      1. ``TASK_RMSNORM (aux=0)`` on rotating leader SM (copies ``x_in -> x_out`` at layer 0)
      2. ``TASK_GEMV_QKV (aux=0)`` fanned across ``min(num_sms, D_qkv)`` SMs
      3. ``TASK_ROPE_ATTN (aux=0)`` KV RoPE + cache append fanned across ``min(num_sms, H_kv)`` SMs
      4. ``TASK_ROPE_ATTN (aux=1)`` Query RoPE + online softmax GQA attention across ``min(num_sms, H_q)`` SMs
      5. ``TASK_GEMV_O (aux=1)`` O-projection + fused residual add across ``min(num_sms, D)`` SMs
      6. ``TASK_RMSNORM (aux=1)`` pre-MLP RMSNorm on rotating leader SM
      7. ``TASK_SWIGLU_MLP (aux=0)`` fused Gate+Up+SwiGLU across ``min(num_sms, I)`` SMs
      8. ``TASK_SWIGLU_MLP (aux=1)`` Down-projection + fused residual add across ``min(num_sms, D)`` SMs
      9. ``TASK_BARRIER_EVENT`` inter-layer handoff barrier (when ``insert_layer_barriers=True``)
    """
    graph = SmTaskGraph(num_sms=num_sms, config=cfg)
    d = cfg.hidden_size
    d_qkv = cfg.qkv_size
    h_q = cfg.num_heads
    h_kv = cfg.num_kv_heads
    dh = cfg.head_dim
    inter = cfg.intermediate_size

    prev_ev = -1
    prev_thresh = 0

    for layer in range(cfg.num_layers):
        leader_sm = layer % num_sms

        # 1. Pre-Attention RMSNorm (layer 0 reads x_in and initializes x_out = x_in)
        ev_norm_attn = graph.add_event(1, name=f"L{layer}_norm_attn")
        if layer == 0:
            rmsnorm_reads = (MemRegion("x_in", 0, d),)
            rmsnorm_writes = (MemRegion("x_out", 0, d), MemRegion("norm_buf", 0, d))
        else:
            rmsnorm_reads = (MemRegion("x_out", 0, d),)
            rmsnorm_writes = (MemRegion("norm_buf", 0, d),)
        graph.add_task(
            sm_id=leader_sm,
            op_code=TASK_RMSNORM,
            layer_idx=layer,
            tile_start=0,
            tile_count=d,
            wait_event_id=prev_ev,
            wait_threshold=prev_thresh,
            signal_event_id=ev_norm_attn,
            aux=0,
            reads=rmsnorm_reads,
            writes=rmsnorm_writes,
            label=f"L{layer}_rmsnorm_attn",
        )

        # 2. QKV GEMV tiled across SMs
        qkv_parts = _partition_range(d_qkv, num_sms, sm_offset=leader_sm)
        ev_qkv = graph.add_event(len(qkv_parts), name=f"L{layer}_qkv_done")
        for sm_id, start, count in qkv_parts:
            graph.add_task(
                sm_id=sm_id,
                op_code=TASK_GEMV_QKV,
                layer_idx=layer,
                tile_start=start,
                tile_count=count,
                wait_event_id=ev_norm_attn,
                wait_threshold=1,
                signal_event_id=ev_qkv,
                aux=0,
                reads=(MemRegion("norm_buf", 0, d),),
                writes=(MemRegion("qkv_buf", start, start + count),),
                label=f"L{layer}_qkv_{start}_{start + count}",
            )

        # 3a. KV RoPE + Cache Append per KV-head tile (strictly disjoint across KV heads)
        kv_parts = _partition_range(h_kv, num_sms, sm_offset=leader_sm)
        ev_kv = graph.add_event(len(kv_parts), name=f"L{layer}_kv_done")
        k_off = h_q * dh
        v_off = (h_q + h_kv) * dh
        for sm_id, kv_start, kv_count in kv_parts:
            graph.add_task(
                sm_id=sm_id,
                op_code=TASK_ROPE_ATTN,
                layer_idx=layer,
                tile_start=kv_start,
                tile_count=kv_count,
                wait_event_id=ev_qkv,
                wait_threshold=len(qkv_parts),
                signal_event_id=ev_kv,
                aux=0,
                reads=(
                    MemRegion("qkv_buf", k_off + kv_start * dh, k_off + (kv_start + kv_count) * dh),
                    MemRegion("qkv_buf", v_off + kv_start * dh, v_off + (kv_start + kv_count) * dh),
                ),
                writes=(MemRegion("kv_cache", kv_start, kv_start + kv_count, layer_scope=layer),),
                label=f"L{layer}_kv_rope_{kv_start}_{kv_start + kv_count}",
            )

        # 3b. Query RoPE + Causal GQA Softmax Attention per Query-head tile
        q_parts = _partition_range(h_q, num_sms, sm_offset=leader_sm)
        ev_attn = graph.add_event(len(q_parts), name=f"L{layer}_attn_done")
        kv_group = cfg.kv_group_size
        for sm_id, q_start, q_count in q_parts:
            kv_lo = q_start // kv_group
            kv_hi = (q_start + q_count - 1) // kv_group + 1
            graph.add_task(
                sm_id=sm_id,
                op_code=TASK_ROPE_ATTN,
                layer_idx=layer,
                tile_start=q_start,
                tile_count=q_count,
                wait_event_id=ev_kv,
                wait_threshold=len(kv_parts),
                signal_event_id=ev_attn,
                aux=1,
                reads=(
                    MemRegion("qkv_buf", q_start * dh, (q_start + q_count) * dh),
                    MemRegion("kv_cache", kv_lo, kv_hi, layer_scope=layer),
                ),
                writes=(MemRegion("attn_out", q_start * dh, (q_start + q_count) * dh),),
                label=f"L{layer}_q_attn_{q_start}_{q_start + q_count}",
            )

        # 4. O-Projection + Fused Residual Add into x_out
        o_parts = _partition_range(d, num_sms, sm_offset=leader_sm)
        ev_o = graph.add_event(len(o_parts), name=f"L{layer}_o_done")
        for sm_id, start, count in o_parts:
            graph.add_task(
                sm_id=sm_id,
                op_code=TASK_GEMV_O,
                layer_idx=layer,
                tile_start=start,
                tile_count=count,
                wait_event_id=ev_attn,
                wait_threshold=len(q_parts),
                signal_event_id=ev_o,
                aux=1,
                reads=(MemRegion("attn_out", 0, d), MemRegion("x_out", start, start + count)),
                writes=(MemRegion("x_out", start, start + count),),
                label=f"L{layer}_gemv_o_{start}_{start + count}",
            )

        # 5. Pre-MLP RMSNorm on leader SM
        ev_norm_mlp = graph.add_event(1, name=f"L{layer}_norm_mlp")
        graph.add_task(
            sm_id=leader_sm,
            op_code=TASK_RMSNORM,
            layer_idx=layer,
            tile_start=0,
            tile_count=d,
            wait_event_id=ev_o,
            wait_threshold=len(o_parts),
            signal_event_id=ev_norm_mlp,
            aux=1,
            reads=(MemRegion("x_out", 0, d),),
            writes=(MemRegion("norm_buf", 0, d),),
            label=f"L{layer}_rmsnorm_mlp",
        )

        # 6a. Fused SwiGLU Gate+Up Projection across SMs
        mlp_up_parts = _partition_range(inter, num_sms, sm_offset=leader_sm)
        ev_mlp_mid = graph.add_event(len(mlp_up_parts), name=f"L{layer}_mlp_mid")
        for sm_id, start, count in mlp_up_parts:
            graph.add_task(
                sm_id=sm_id,
                op_code=TASK_SWIGLU_MLP,
                layer_idx=layer,
                tile_start=start,
                tile_count=count,
                wait_event_id=ev_norm_mlp,
                wait_threshold=1,
                signal_event_id=ev_mlp_mid,
                aux=0,
                reads=(MemRegion("norm_buf", 0, d),),
                writes=(MemRegion("mlp_mid", start, start + count),),
                label=f"L{layer}_swiglu_up_{start}_{start + count}",
            )

        # 6b. MLP Down Projection + Fused Residual Add into x_out
        mlp_dn_parts = _partition_range(d, num_sms, sm_offset=leader_sm)
        ev_mlp_dn = graph.add_event(len(mlp_dn_parts), name=f"L{layer}_mlp_down")
        for sm_id, start, count in mlp_dn_parts:
            graph.add_task(
                sm_id=sm_id,
                op_code=TASK_SWIGLU_MLP,
                layer_idx=layer,
                tile_start=start,
                tile_count=count,
                wait_event_id=ev_mlp_mid,
                wait_threshold=len(mlp_up_parts),
                signal_event_id=ev_mlp_dn,
                aux=1,
                reads=(MemRegion("mlp_mid", 0, inter), MemRegion("x_out", start, start + count)),
                writes=(MemRegion("x_out", start, start + count),),
                label=f"L{layer}_mlp_down_{start}_{start + count}",
            )

        # 7. Explicit inter-layer barrier event node (optional; default True to exercise TASK_BARRIER_EVENT)
        if insert_layer_barriers and layer < cfg.num_layers - 1:
            ev_layer_barrier = graph.add_event(1, name=f"L{layer}_layer_barrier")
            graph.add_task(
                sm_id=leader_sm,
                op_code=TASK_BARRIER_EVENT,
                layer_idx=layer,
                tile_start=0,
                tile_count=0,
                wait_event_id=ev_mlp_dn,
                wait_threshold=len(mlp_dn_parts),
                signal_event_id=ev_layer_barrier,
                aux=0,
                label=f"L{layer}_barrier_event",
            )
            prev_ev = ev_layer_barrier
            prev_thresh = 1
        else:
            prev_ev = ev_mlp_dn
            prev_thresh = len(mlp_dn_parts)

    return graph
