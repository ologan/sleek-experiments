# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Independent Pure-NumPy ``float64`` Oracle & Flat ``SmTaskGraph`` CPU Simulator.

Provides two completely independent verification paths (strictly zero PyTorch):
  1. ``reference_decode_f64``: direct linear-algebra reference for a multi-layer GQA
     Transformer decode step (RMSNorm -> QKV -> Split-Half RoPE + KV Cache Append ->
     Causal GQA Softmax Attention -> O-proj + Residual -> RMSNorm -> SwiGLU MLP + Residual).
  2. ``simulate_compiled_task_graph_f64``: flat-table CPU interpreter that executes ONLY
     the compiled GPU descriptor table ``int32[num_tasks, 8]``, ``sm_task_offsets``, and
     ``event_thresholds`` under arbitrary valid SM interleaving policies (``"fifo"``,
     ``"reverse_sm"``, ``"random"``), proving exact ``float64`` equivalence and
     interleaving confluence before ever touching a GPU.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from ptx_megakernel import build_rope_tables
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16
from task_graph import (
    DESC_AUX,
    DESC_LAYER_IDX,
    DESC_OP_CODE,
    DESC_SIGNAL_EVENT,
    DESC_TILE_COUNT,
    DESC_TILE_START,
    DESC_WAIT_EVENT,
    DESC_WAIT_THRESH,
    TASK_BARRIER_EVENT,
    TASK_GEMV_O,
    TASK_GEMV_QKV,
    TASK_RMSNORM,
    TASK_ROPE_ATTN,
    TASK_SWIGLU_MLP,
    CompiledTaskGraph,
    DecodeModelConfig,
)

__all__ = [
    "bf16_round_f64",
    "make_random_decode_inputs",
    "make_random_weights",
    "reference_decode_f64",
    "rel_l2_error",
    "simulate_compiled_task_graph_f64",
]


def bf16_round_f64(arr: np.ndarray) -> np.ndarray:
    """Round an array through exact IEEE round-to-nearest-even BF16 and return ``float64``."""
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return bf16_u16_to_f32(u16).astype(np.float64)


def rel_l2_error(got: np.ndarray, ref: np.ndarray) -> float:
    """Compute relative L2 error ``||got - ref||_2 / max(||ref||_2, 1e-12)``."""
    g = np.asarray(got, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    denom = max(float(np.linalg.norm(r)), 1e-12)
    return float(np.linalg.norm(g - r) / denom)


def make_random_weights(
    cfg: DecodeModelConfig,
    *,
    seed: int = 42,
    quantize_bf16: bool = False,
) -> dict[str, np.ndarray]:
    """Generate deterministic well-conditioned multi-layer decode weights."""
    rng = np.random.default_rng(seed)
    n_l = cfg.num_layers
    d = cfg.hidden_size
    dqkv = cfg.qkv_size
    inter = cfg.intermediate_size

    s_d = 1.0 / np.sqrt(float(d))
    s_i = 1.0 / np.sqrt(float(inter))
    weights: dict[str, np.ndarray] = {
        "w_norm_attn": (1.0 + 0.1 * rng.standard_normal((n_l, d))).astype(np.float64),
        "w_qkv": (rng.standard_normal((n_l, dqkv, d)) * s_d).astype(np.float64),
        "w_o": (rng.standard_normal((n_l, d, d)) * (s_d * 0.5)).astype(np.float64),
        "w_norm_mlp": (1.0 + 0.1 * rng.standard_normal((n_l, d))).astype(np.float64),
        "w_gate": (rng.standard_normal((n_l, inter, d)) * s_d).astype(np.float64),
        "w_up": (rng.standard_normal((n_l, inter, d)) * s_d).astype(np.float64),
        "w_down": (rng.standard_normal((n_l, d, inter)) * (s_i * 0.5)).astype(np.float64),
    }
    if quantize_bf16:
        weights = {k: bf16_round_f64(v) for k, v in weights.items()}
    return weights


def make_random_decode_inputs(
    cfg: DecodeModelConfig,
    *,
    seq_pos: int,
    seed: int = 7,
    quantize_bf16: bool = False,
) -> dict[str, np.ndarray]:
    """Generate decode input ``x_in[D]`` and prefix KV cache populated on ``[0 .. seq_pos - 1]``."""
    if seq_pos < 0 or seq_pos >= cfg.max_seq_len:
        raise ValueError(f"seq_pos must be in 0..{cfg.max_seq_len - 1}, got {seq_pos}")
    rng = np.random.default_rng(seed)
    x_in = (rng.standard_normal((cfg.hidden_size,)) * 0.8).astype(np.float64)
    k_cache = np.zeros((cfg.num_layers, cfg.num_kv_heads, cfg.max_seq_len, cfg.head_dim), dtype=np.float64)
    v_cache = np.zeros((cfg.num_layers, cfg.num_kv_heads, cfg.max_seq_len, cfg.head_dim), dtype=np.float64)
    if seq_pos > 0:
        k_cache[:, :, :seq_pos, :] = rng.standard_normal(
            (cfg.num_layers, cfg.num_kv_heads, seq_pos, cfg.head_dim)
        ) * 0.4
        v_cache[:, :, :seq_pos, :] = rng.standard_normal(
            (cfg.num_layers, cfg.num_kv_heads, seq_pos, cfg.head_dim)
        ) * 0.4
    if quantize_bf16:
        x_in = bf16_round_f64(x_in)
        k_cache = bf16_round_f64(k_cache)
        v_cache = bf16_round_f64(v_cache)
    cos_f32, sin_f32 = build_rope_tables(cfg)
    return {
        "x_in": x_in,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "cos_table": cos_f32.astype(np.float64),
        "sin_table": sin_f32.astype(np.float64),
    }


def _apply_rope_split_half_f64(vec: np.ndarray, cos_row: np.ndarray, sin_row: np.ndarray) -> np.ndarray:
    half = vec.shape[-1] // 2
    x0 = vec[..., :half]
    x1 = vec[..., half:]
    r0 = x0 * cos_row - x1 * sin_row
    r1 = x0 * sin_row + x1 * cos_row
    return np.concatenate([r0, r1], axis=-1)


def _silu_f64(x: np.ndarray) -> np.ndarray:
    neg = np.clip(-x, -88.0, 88.0)
    return x / (1.0 + np.exp(neg))


def reference_decode_f64(
    cfg: DecodeModelConfig,
    x_in: np.ndarray,
    weights: dict[str, np.ndarray],
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    *,
    seq_pos: int,
    cos_table: np.ndarray | None = None,
    sin_table: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Independent pure-NumPy ``float64`` reference for multi-layer GQA Transformer decode."""
    if seq_pos < 0 or seq_pos >= cfg.max_seq_len:
        raise ValueError(f"seq_pos={seq_pos} out of range 0..{cfg.max_seq_len - 1}")
    if cos_table is None or sin_table is None:
        c32, s32 = build_rope_tables(cfg)
        cos_f64 = c32.astype(np.float64)
        sin_f64 = s32.astype(np.float64)
    else:
        cos_f64 = np.asarray(cos_table, dtype=np.float64)
        sin_f64 = np.asarray(sin_table, dtype=np.float64)

    x = np.asarray(x_in, dtype=np.float64).copy()
    k_c = np.asarray(k_cache, dtype=np.float64).copy()
    v_c = np.asarray(v_cache, dtype=np.float64).copy()

    h_q = cfg.num_heads
    h_kv = cfg.num_kv_heads
    dh = cfg.head_dim
    kv_group = cfg.kv_group_size
    scale = 1.0 / np.sqrt(float(dh))
    cos_pos = cos_f64[seq_pos]
    sin_pos = sin_f64[seq_pos]

    for layer in range(cfg.num_layers):
        # 1. Pre-Attention RMSNorm
        inv_rms = 1.0 / np.sqrt(np.mean(x * x) + cfg.rms_norm_eps)
        norm = (x * inv_rms) * np.asarray(weights["w_norm_attn"][layer], dtype=np.float64)

        # 2. QKV GEMV
        qkv = np.asarray(weights["w_qkv"][layer], dtype=np.float64) @ norm
        q_raw = qkv[: h_q * dh].reshape(h_q, dh)
        k_raw = qkv[h_q * dh : (h_q + h_kv) * dh].reshape(h_kv, dh)
        v_raw = qkv[(h_q + h_kv) * dh :].reshape(h_kv, dh)

        # 3a. KV RoPE + cache append
        k_rot = _apply_rope_split_half_f64(k_raw, cos_pos, sin_pos)
        k_c[layer, :, seq_pos, :] = k_rot
        v_c[layer, :, seq_pos, :] = v_raw

        # 3b. Query RoPE + Causal GQA Softmax Attention over [0 .. seq_pos]
        q_rot = _apply_rope_split_half_f64(q_raw, cos_pos, sin_pos)
        attn_out = np.zeros((h_q, dh), dtype=np.float64)
        for qh in range(h_q):
            kvh = qh // kv_group
            k_hist = k_c[layer, kvh, : seq_pos + 1, :]
            v_hist = v_c[layer, kvh, : seq_pos + 1, :]
            scores = (k_hist @ q_rot[qh]) * scale
            m = np.max(scores)
            ex = np.exp(scores - m)
            probs = ex / np.sum(ex)
            attn_out[qh] = probs @ v_hist
        attn_flat = attn_out.reshape(cfg.hidden_size)

        # 4. O-Projection + Residual
        x = x + np.asarray(weights["w_o"][layer], dtype=np.float64) @ attn_flat

        # 5. Pre-MLP RMSNorm
        inv_rms_m = 1.0 / np.sqrt(np.mean(x * x) + cfg.rms_norm_eps)
        norm_m = (x * inv_rms_m) * np.asarray(weights["w_norm_mlp"][layer], dtype=np.float64)

        # 6. Fused SwiGLU MLP + Residual
        gate = np.asarray(weights["w_gate"][layer], dtype=np.float64) @ norm_m
        up = np.asarray(weights["w_up"][layer], dtype=np.float64) @ norm_m
        mlp_mid = _silu_f64(gate) * up
        x = x + np.asarray(weights["w_down"][layer], dtype=np.float64) @ mlp_mid

    return {"x_out": x, "k_cache": k_c, "v_cache": v_c}


def simulate_compiled_task_graph_f64(
    compiled: CompiledTaskGraph,
    cfg: DecodeModelConfig,
    x_in: np.ndarray,
    weights: dict[str, np.ndarray],
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    *,
    seq_pos: int,
    cos_table: np.ndarray | None = None,
    sin_table: np.ndarray | None = None,
    schedule: str = "fifo",
    seed: int = 0,
    bf16_round: bool = False,
) -> dict[str, Any]:
    """Execute a compiled ``SmTaskGraph`` directly from its flat ``int32`` tables on CPU.

    Supports ``schedule in {"fifo", "reverse_sm", "random"}`` to prove bit/float64 invariance
    across arbitrary valid concurrent SM interleavings.
    """
    if schedule not in ("fifo", "reverse_sm", "random"):
        raise ValueError(f"Unknown schedule {schedule!r}; expected 'fifo', 'reverse_sm', or 'random'")
    if seq_pos < 0 or seq_pos >= cfg.max_seq_len:
        raise ValueError(f"seq_pos={seq_pos} out of range 0..{cfg.max_seq_len - 1}")

    if cos_table is None or sin_table is None:
        c32, s32 = build_rope_tables(cfg)
        cos_f64 = c32.astype(np.float64)
        sin_f64 = s32.astype(np.float64)
    else:
        cos_f64 = np.asarray(cos_table, dtype=np.float64)
        sin_f64 = np.asarray(sin_table, dtype=np.float64)

    def _quant(arr: np.ndarray) -> np.ndarray:
        return bf16_round_f64(arr) if bf16_round else arr

    desc = compiled.task_descriptors
    offsets = compiled.sm_task_offsets
    ev_thresh = compiled.event_thresholds
    num_sms = compiled.num_sms
    num_events = compiled.num_events

    # Device-equivalent buffers
    x_in_buf = _quant(np.asarray(x_in, dtype=np.float64).copy())
    x_out_buf = np.zeros((cfg.hidden_size,), dtype=np.float64)
    norm_buf = np.zeros((cfg.hidden_size,), dtype=np.float64)
    qkv_buf = np.zeros((cfg.qkv_size,), dtype=np.float64)
    attn_out_buf = np.zeros((cfg.hidden_size,), dtype=np.float64)
    mlp_mid_buf = np.zeros((cfg.intermediate_size,), dtype=np.float64)
    k_c = _quant(np.asarray(k_cache, dtype=np.float64).copy())
    v_c = _quant(np.asarray(v_cache, dtype=np.float64).copy())
    w_map = {k: _quant(np.asarray(v, dtype=np.float64)) for k, v in weights.items()}

    # Concurrent SM cursors & event counters
    pc = [int(offsets[s]) for s in range(num_sms)]
    pc_end = [int(offsets[s + 1]) for s in range(num_sms)]
    ev_cnt = np.zeros((num_events,), dtype=np.int32)
    rng = np.random.default_rng(seed)
    executed_trace: list[tuple[int, int, int]] = []  # (sm_id, desc_row_idx, op_code)

    h_q = cfg.num_heads
    h_kv = cfg.num_kv_heads
    dh = cfg.head_dim
    kv_group = cfg.kv_group_size
    scale = 1.0 / np.sqrt(float(dh))
    cos_pos = cos_f64[seq_pos]
    sin_pos = sin_f64[seq_pos]

    while any(pc[s] < pc_end[s] for s in range(num_sms)):
        ready_sms: list[int] = []
        for s in range(num_sms):
            if pc[s] < pc_end[s]:
                row = desc[pc[s]]
                wev = int(row[DESC_WAIT_EVENT])
                wth = int(row[DESC_WAIT_THRESH])
                if wev < 0 or int(ev_cnt[wev]) >= wth:
                    ready_sms.append(s)
        if not ready_sms:
            raise RuntimeError(
                f"Deadlock during CPU SmTaskGraph simulation! pc={pc}, pc_end={pc_end}, ev_cnt={ev_cnt.tolist()}"
            )

        if schedule == "fifo":
            chosen_sm = ready_sms[0]
        elif schedule == "reverse_sm":
            chosen_sm = ready_sms[-1]
        else:
            chosen_sm = int(ready_sms[int(rng.integers(0, len(ready_sms)))])

        row_idx = pc[chosen_sm]
        row = desc[row_idx]
        op = int(row[DESC_OP_CODE])
        layer = int(row[DESC_LAYER_IDX])
        start = int(row[DESC_TILE_START])
        count = int(row[DESC_TILE_COUNT])
        sev = int(row[DESC_SIGNAL_EVENT])
        aux = int(row[DESC_AUX])

        if op == TASK_RMSNORM:
            if aux == 0 and layer == 0:
                src = x_in_buf
                x_out_buf[:] = x_in_buf
            else:
                src = x_out_buf
            w_rms = w_map["w_norm_attn"][layer] if aux == 0 else w_map["w_norm_mlp"][layer]
            inv_rms = 1.0 / np.sqrt(np.mean(src * src) + cfg.rms_norm_eps)
            norm_buf[:] = _quant((src * inv_rms) * w_rms)

        elif op == TASK_GEMV_QKV:
            w_slice = w_map["w_qkv"][layer, start : start + count, :]
            qkv_buf[start : start + count] = _quant(w_slice @ norm_buf)

        elif op == TASK_ROPE_ATTN:
            if aux == 0:
                # KV RoPE + cache append
                k_base = h_q * dh
                v_base = (h_q + h_kv) * dh
                for kvh in range(start, start + count):
                    k_vec = qkv_buf[k_base + kvh * dh : k_base + (kvh + 1) * dh]
                    v_vec = qkv_buf[v_base + kvh * dh : v_base + (kvh + 1) * dh]
                    k_c[layer, kvh, seq_pos, :] = _quant(_apply_rope_split_half_f64(k_vec, cos_pos, sin_pos))
                    v_c[layer, kvh, seq_pos, :] = _quant(v_vec)
            else:
                # Query RoPE + Causal GQA Softmax Attention
                for qh in range(start, start + count):
                    q_vec = qkv_buf[qh * dh : (qh + 1) * dh]
                    q_rot = _apply_rope_split_half_f64(q_vec, cos_pos, sin_pos)
                    kvh = qh // kv_group
                    k_hist = k_c[layer, kvh, : seq_pos + 1, :]
                    v_hist = v_c[layer, kvh, : seq_pos + 1, :]
                    scores = (k_hist @ q_rot) * scale
                    m = np.max(scores)
                    ex = np.exp(scores - m)
                    probs = ex / np.sum(ex)
                    attn_out_buf[qh * dh : (qh + 1) * dh] = _quant(probs @ v_hist)

        elif op == TASK_GEMV_O:
            w_slice = w_map["w_o"][layer, start : start + count, :]
            out = w_slice @ attn_out_buf
            if aux != 0:
                out = out + x_out_buf[start : start + count]
            x_out_buf[start : start + count] = _quant(out)

        elif op == TASK_SWIGLU_MLP:
            if aux == 0:
                wg = w_map["w_gate"][layer, start : start + count, :]
                wu = w_map["w_up"][layer, start : start + count, :]
                mlp_mid_buf[start : start + count] = _quant(_silu_f64(wg @ norm_buf) * (wu @ norm_buf))
            else:
                wd = w_map["w_down"][layer, start : start + count, :]
                x_out_buf[start : start + count] = _quant(x_out_buf[start : start + count] + wd @ mlp_mid_buf)

        elif op == TASK_BARRIER_EVENT:
            pass
        else:
            raise ValueError(f"Unknown opcode {op} in task row {row_idx}")

        if sev >= 0:
            ev_cnt[sev] += 1
        executed_trace.append((chosen_sm, row_idx, op))
        pc[chosen_sm] += 1

    # Confirm exact event-count conservation at termination
    if not np.array_equal(ev_cnt, ev_thresh):
        raise RuntimeError(f"Event-count conservation violated: got {ev_cnt.tolist()}, expected {ev_thresh.tolist()}")

    return {
        "x_out": x_out_buf,
        "k_cache": k_c,
        "v_cache": v_c,
        "tasks_executed": len(executed_trace),
        "event_counts": ev_cnt.copy(),
        "schedule": schedule,
    }
