# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Neural-network ATG probes: SwiGLU / bilinear GLU as restricted unit 3-tensors & attention wire budgets."""
from __future__ import annotations

import json
import math
import pathlib
import struct
from typing import Any

import numpy as np

from .geometry import half_perimeter, wire_cost_lower_bound
from .tensors import effective_entropy_rank


def bilinear_glu_tensor(w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray) -> np.ndarray:
    """Explicit order-3 bilinear GLU tensor T[a, b, c] = sum_m W_g[m, a] W_u[m, b] W_d[c, m].

    T is literally the local linear restriction (W_g^T, W_u^T, W_d) applied to the diagonal
    unit 3-tensor <d_ff>. Only call directly for small widths (d <= 64); use
    `khatri_rao_mode_spectra` for real Transformer widths (d = 512..4096).
    """
    return np.einsum("ma,mb,cm->abc", w_gate, w_up, w_down, optimize=True)


def khatri_rao_mode_spectra(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
) -> dict[str, Any]:
    """Compute the EXACT singular-value spectra of all three mode flattenings of T = sum_m g_m otimes u_m otimes d_m
    WITHOUT ever materializing the O(d^3) 3-tensor!

    Uses the exact Khatri-Rao Gram identity:
        T_(0) T_(0)^T = W_g^T ( (W_u W_u^T) * (W_d^T W_d) ) W_g
        T_(1) T_(1)^T = W_u^T ( (W_g W_g^T) * (W_d^T W_d) ) W_u
        T_(2) T_(2)^T = W_d   ( (W_g W_g^T) * (W_u W_u^T) ) W_d^T
    where `*` denotes the entrywise (Hadamard) product of (d_ff x d_ff) Gram matrices.
    """
    wg = np.asarray(w_gate, dtype=np.float64)  # (d_ff, d)
    wu = np.asarray(w_up, dtype=np.float64)    # (d_ff, d)
    wd = np.asarray(w_down, dtype=np.float64)  # (d, d_ff)

    gg = wg @ wg.T  # (d_ff, d_ff)
    gu = wu @ wu.T  # (d_ff, d_ff)
    gd = wd.T @ wd  # (d_ff, d_ff)

    def _sv_from_gram(gram_sym: np.ndarray) -> np.ndarray:
        sym = 0.5 * (gram_sym + gram_sym.T)
        evals = np.linalg.eigvalsh(sym)
        evals = np.clip(evals[::-1], 0.0, None)
        return np.sqrt(evals)

    sv_gate = _sv_from_gram(wg.T @ ((gu * gd) @ wg))
    sv_up = _sv_from_gram(wu.T @ ((gg * gd) @ wu))
    sv_down = _sv_from_gram(wd @ ((gg * gu) @ wd.T))

    # Frobenius norm squared of T: sum_{m,m'} (gg * gu * gd)_{m,m'}
    frob_sq = float(np.sum(gg * gu * gd))
    frob = math.sqrt(max(0.0, frob_sq))

    return {
        "d_model": int(wg.shape[1]),
        "d_ff": int(wg.shape[0]),
        "frob_norm": frob,
        "sv_gate": sv_gate,
        "sv_up": sv_up,
        "sv_down": sv_down,
        "eff_rank_gate": effective_entropy_rank(sv_gate),
        "eff_rank_up": effective_entropy_rank(sv_up),
        "eff_rank_down": effective_entropy_rank(sv_down),
    }


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _svd_truncate(mat: np.ndarray, rank: int) -> np.ndarray:
    u, s, vt = np.linalg.svd(mat, full_matrices=False)
    r = min(rank, len(s))
    return (u[:, :r] * s[:r]) @ vt[:r, :]


def swiglu_compression_sweep(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    ranks: list[int],
    n_samples: int = 256,
    seed: int = 0,
    nonlinear: bool = True,
) -> list[dict[str, float | int]]:
    """Compare 2-way matrix SVD compression vs. 3-way neuron-rank pruning on a SwiGLU/GLU block.

    At a matched bottleneck budget `r`:
      - 2-way SVD independently truncates each of (W_g, W_u, W_d) to rank r (preserving all d_ff
        internal gate wires while bottlenecking the 3 external matrix legs).
      - 3-way neuron pruning retains only the top-r diagonal unit-tensor wires (scored by
        ||g_m|| * ||u_m|| * ||d_m||), directly testing the diagonal unit tensor <r> capacity floor.
    """
    wg = np.asarray(w_gate, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    wd = np.asarray(w_down, dtype=np.float64)
    d_ff, d = wg.shape

    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_samples, d)) / math.sqrt(d)

    def _forward(g: np.ndarray, u: np.ndarray, dn: np.ndarray) -> np.ndarray:
        h_g = x @ g.T
        h_u = x @ u.T
        act = _silu(h_g) * h_u if nonlinear else (h_g * h_u)
        return act @ dn.T

    y_ref = _forward(wg, wu, wd)
    y_norm = max(1e-12, float(np.linalg.norm(y_ref)))

    # 3-way wire importance score per hidden unit m in [0, d_ff)
    wire_scores = (
        np.linalg.norm(wg, axis=1)
        * np.linalg.norm(wu, axis=1)
        * np.linalg.norm(wd, axis=0)
    )
    order = np.argsort(wire_scores)[::-1]

    # Unit equilateral triangle for the 3 sites (gate, up, down) -> half-perimeter = 1.5
    tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3.0) * 0.5]])

    rows: list[dict[str, float | int]] = []
    for r in ranks:
        r_mat = min(r, d, d_ff)
        r_wire = min(r, d_ff)

        y_svd = _forward(_svd_truncate(wg, r_mat), _svd_truncate(wu, r_mat), _svd_truncate(wd, r_mat))
        err_svd = float(np.linalg.norm(y_svd - y_ref) / y_norm)

        keep = order[:r_wire]
        y_wire = _forward(wg[keep], wu[keep], wd[:, keep])
        err_wire = float(np.linalg.norm(y_wire - y_ref) / y_norm)

        rows.append({
            "rank": int(r),
            "wire_cost_3way_bits": round(wire_cost_lower_bound(tri, max(1, r_wire)), 3),
            "rel_err_2way_svd": round(err_svd, 5),
            "rel_err_3way_wire_prune": round(err_wire, 5),
        })
    return rows


def load_safetensors_swiglu_triples(
    path: str | pathlib.Path,
    *,
    max_layers: int = 4,
) -> list[dict[str, Any]]:
    """Minimal zero-dependency safetensors reader extracting (gate_proj, up_proj, down_proj) triples.

    Supports standard Llama / SmolLM2 / Qwen naming (`*.mlp.{gate_proj,up_proj,down_proj}.weight`)
    for F32, F16, and BF16 weights with zero external dependencies beyond NumPy.
    """
    p = pathlib.Path(path)
    with p.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_offset = 8 + hdr_len

        def _read_tensor(name: str) -> np.ndarray:
            meta = hdr[name]
            dt = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            f.seek(data_offset + start)
            raw = f.read(end - start)
            if dt == "F32":
                return np.frombuffer(raw, dtype=np.float32).reshape(shape).astype(np.float64)
            if dt == "F16":
                return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float64)
            if dt == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                u32 = u16.astype(np.uint32) << np.uint32(16)
                return u32.view(np.float32).astype(np.float64)
            raise ValueError(f"Unsupported safetensors dtype {dt!r} for {name}")

        # Group by layer prefix
        prefixes = sorted(
            {
                k[: -len("gate_proj.weight")]
                for k in hdr
                if k.endswith("gate_proj.weight")
                and (k[: -len("gate_proj.weight")] + "up_proj.weight") in hdr
                and (k[: -len("gate_proj.weight")] + "down_proj.weight") in hdr
            }
        )
        triples: list[dict[str, Any]] = []
        for pref in prefixes[:max_layers]:
            triples.append({
                "name": pref.rstrip("."),
                "w_gate": _read_tensor(pref + "gate_proj.weight"),
                "w_up": _read_tensor(pref + "up_proj.weight"),
                "w_down": _read_tensor(pref + "down_proj.weight"),
            })
        return triples


def attention_wire_budget(
    *,
    head_dim: int,
    n_q_heads: int,
    n_kv_heads: int,
    sites: np.ndarray | None = None,
) -> dict[str, float]:
    """Compare geometric wire budgets for 4-site Attention (Q, K, V, O) and 3-site Triangle contractions.

    Treats Q-K matching and V-O value transport as pairwise/multi-site channels on a unit square
    (Q, K, V, O) vs. a unit equilateral triangle (P_ij, P_jk, P_ik).
    """
    if sites is None:
        sites = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    hp_4 = half_perimeter(sites)
    tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3.0) * 0.5]], dtype=np.float64)
    hp_3 = half_perimeter(tri)
    gqa_ratio = float(n_q_heads) / float(max(1, n_kv_heads))
    kv_bits = math.log2(max(2, n_kv_heads * head_dim))
    q_bits = math.log2(max(2, n_q_heads * head_dim))
    return {
        "half_perimeter_4site": round(hp_4, 4),
        "half_perimeter_3site": round(hp_3, 4),
        "gqa_sharing_ratio": round(gqa_ratio, 2),
        "kv_channel_bits": round(kv_bits, 3),
        "q_channel_bits": round(q_bits, 3),
        "wire_cost_4site_kv_bottleneck": round(hp_4 * kv_bits, 3),
        "wire_cost_3site_triangle": round(hp_3 * math.log2(max(2, head_dim)), 3),
    }
