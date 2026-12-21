#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Lesson 4: Multi-site Attention (Q, K, V, O), GQA sharing, and 3-site Triangle contractions as wire budgets.

Run (CPU only, NumPy):
    python3 04_attention_routing.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from atg_lab.geometry import half_perimeter, wire_cost_lower_bound
from atg_lab.nn_probes import attention_wire_budget


def _associative_recall_error(
    n_pairs: int,
    d_head: int,
    *,
    n_kv_heads: int,
    n_q_heads: int,
    d_model: int = 256,
    seed: int = 0,
) -> float:
    """Empirical multi-head / GQA associative-retrieval error through a fixed-model KV bottleneck.

    Stores `n_pairs` random key->value bindings in R^{d_model}, routes them through `n_kv_heads`
    KV heads of width `d_head` (total KV bottleneck = n_kv_heads * d_head, each head normalized
    fairly), and reconstructs the target R^{d_model} value via linear output projection.
    """
    rng = np.random.default_rng(seed)
    keys = rng.standard_normal((n_pairs, d_model))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    vals = rng.standard_normal((n_pairs, d_model))
    vals /= np.linalg.norm(vals, axis=1, keepdims=True)

    d_kv = min(d_model, n_kv_heads * d_head)
    # Orthonormal random projection P_kv in R^{d_model x d_kv} representing the KV wire bottleneck
    q_orth, _ = np.linalg.qr(rng.standard_normal((d_model, d_kv)))
    p_kv = q_orth[:, :d_kv]  # (d_model, d_kv)

    k_proj = keys @ p_kv  # (n_pairs, d_kv)
    v_proj = vals @ p_kv  # (n_pairs, d_kv)

    # Split fairly into active heads inside the KV channel (per-head cosine attention)
    eff_heads = max(1, d_kv // d_head)
    eff_d = d_kv // eff_heads
    k_h = k_proj[:, : eff_heads * eff_d].reshape(n_pairs, eff_heads, eff_d)
    v_h = v_proj[:, : eff_heads * eff_d].reshape(n_pairs, eff_heads, eff_d)
    k_norm = k_h / np.maximum(1e-9, np.linalg.norm(k_h, axis=2, keepdims=True))

    q_h = k_norm + 0.12 * rng.standard_normal(k_norm.shape) / math.sqrt(eff_d)
    q_h /= np.maximum(1e-9, np.linalg.norm(q_h, axis=2, keepdims=True))

    out_h = np.zeros_like(v_h)
    beta = math.sqrt(float(eff_d)) * 3.0
    for h in range(eff_heads):
        scores = (q_h[:, h, :] @ k_norm[:, h, :].T) * beta
        scores -= scores.max(axis=1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=1, keepdims=True)
        out_h[:, h, :] = probs @ v_h[:, h, :]

    # Lift retrieved KV representation back to R^{d_model} via p_kv^T
    retrieved_kv = np.zeros_like(v_proj)
    retrieved_kv[:, : eff_heads * eff_d] = out_h.reshape(n_pairs, eff_heads * eff_d)
    y_hat = retrieved_kv @ p_kv.T
    _ = n_q_heads  # query head count shapes routing parallelism; KV channel caps stored subspace
    return float(np.linalg.norm(y_hat - vals) / np.linalg.norm(vals))


def main() -> None:
    print("=" * 72)
    print("Lesson 4: Attention (Q,K,V,O), GQA Sharing & 3-Site Triangle Routing")
    print("=" * 72)

    print("\n1. Geometric wire budgets across MHA, GQA, and MQA (unit-square 4-site layout):")
    configs = [
        ("MHA (8Q : 8KV, D=64)", 8, 8, 64),
        ("GQA 4:1 (8Q : 2KV, D=64)", 8, 2, 64),
        ("MQA (8Q : 1KV, D=64)", 8, 1, 64),
        ("GQA 4:1 wide (8Q : 2KV, D=128)", 8, 2, 128),
        ("MQA tiny head (8Q : 1KV, D=16)", 8, 1, 16),
    ]
    print(f"   {'Config':<32} {'GQA':>5} {'KV bits':>8} {'4-site floor':>13} {'Recall RelErr (N=64)':>22}")
    print("   " + "-" * 86)
    for name, hq, hkv, d in configs:
        b = attention_wire_budget(head_dim=d, n_q_heads=hq, n_kv_heads=hkv)
        err = _associative_recall_error(64, d, n_kv_heads=hkv, n_q_heads=hq, seed=7)
        print(f"   {name:<32} {b['gqa_sharing_ratio']:5.1f} {b['kv_channel_bits']:8.3f} {b['wire_cost_4site_kv_bottleneck']:13.3f} {err:22.5f}")

    print("\n2. 3-site Triangle Contraction (P_ij, P_jk -> P_ik, e.g. protein pair tracks):")
    tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3.0) * 0.5]])
    hp = half_perimeter(tri)
    print(f"   3 sites at unit equilateral triangle -> half-perimeter = {hp:.4f}")
    for c_dim in (16, 32, 64, 128):
        print(f"   Channel width C={c_dim:<4d} -> 3-site wire floor = {wire_cost_lower_bound(tri, c_dim):.3f} bits (log2 C = {math.log2(c_dim):.1f})")

    print("\n   Takeaway: Attention and triangle updates separate cleanly into multi-site")
    print("   routing budgets — shrinking KV head channels lowers the 4-site wire floor")
    print("   until associative recall hits an interference cliff once N_pairs > d_head.")


if __name__ == "__main__":
    main()
