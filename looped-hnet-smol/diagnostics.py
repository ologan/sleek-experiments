# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Paper-Grade Mechanistic Diagnostics & 2-D Compute Visualization for **Looped H-Net Smol**.

100% PyTorch-free, zero private ``sleek._*`` imports (Python stdlib + ``numpy`` only).

Provides:
  1. ``extract_2d_compute_map`` — aligns raw UTF-8 byte streams with H-Net spatial routing
     (``s0_b_mask``, ``s0_p_eff``, ``s0_chunk_starts/ends``, ``s0_raw_b_sum``) and Looped Core
     recurrent depth distributions (``exit_probs`` -> ``E[r_j]``), rendering publication-grade
     ASCII/Unicode 2-D compute maps and exact Pearson & Spearman ``corr(chunk_len, E[r_j])``.
  2. ``compute_stage_grad_norms`` — aggregates L2 gradient norms by architectural component
     (``embed``, ``s0_enc``, ``s0_router``, ``s0_dechunk``, ``s0_dec``, ``s1_all``, ``prelude``,
     ``core``, ``exit_gate``, ``coda``, ``total``) for RQ3b TBPTT gradient-starvation and RQ3d
     core-LR diagnostics.
  3. ``summarize_trajectory_contraction`` — quantifies fixed-point contraction ratios across
     recurrent steps ``||h_k - h_{k-1}||_2``.
  4. ``router_health_report`` & ``RouterHealthAccumulator`` — all-batch masked monitoring of
     boundary rate ``F``, compression ratio error, static-capacity ``M_cap`` overflow rate
     (both non-empty rows and full-length rows), router probability sample std, and depth-gate
     entropy, strictly masking ``doc_id == -1`` padding.
  5. ``sample_std`` — unbiased ``ddof=1`` sample standard deviation helper.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "COMPONENT_KEYS",
    "RouterHealthAccumulator",
    "compute_stage_grad_norms",
    "extract_2d_compute_map",
    "format_2d_compute_table",
    "grad_norm_ratios",
    "pearson_corr",
    "router_health_report",
    "sample_std",
    "spearman_corr",
    "summarize_trajectory_contraction",
]

COMPONENT_KEYS: tuple[str, ...] = (
    "embed",
    "s0_enc",
    "s0_router",
    "s0_dechunk",
    "s0_dec",
    "s1_all",
    "prelude",
    "core",
    "exit_gate",
    "coda",
    "total",
)


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Correlation Statistics (Pearson & Tie-Aware Spearman)
# ---------------------------------------------------------------------------


def sample_std(vals: Sequence[float] | np.ndarray) -> float:
    """Unbiased float64 sample standard deviation (``ddof=1`` when ``len >= 2``, else ``0.0``)."""
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        return 0.0
    return float(np.std(arr, ddof=1))


def _chan_merge(
    n_a: int,
    mean_a: float,
    m2_a: float,
    vals_b: np.ndarray,
) -> tuple[int, float, float]:
    """Exact numerically stable parallel Chan/Welford merge for online mean & M2."""
    arr = np.asarray(vals_b, dtype=np.float64).reshape(-1)
    n_b = int(arr.size)
    if n_b == 0:
        return n_a, mean_a, m2_a
    mean_b = float(np.mean(arr))
    diff_b = arr - mean_b
    m2_b = float(np.dot(diff_b, diff_b))
    if n_a == 0:
        return n_b, mean_b, m2_b
    n_tot = n_a + n_b
    delta = mean_b - mean_a
    mean_new = mean_a + delta * (float(n_b) / float(n_tot))
    m2_new = m2_a + m2_b + delta * delta * (float(n_a) * float(n_b) / float(n_tot))
    return n_tot, mean_new, m2_new


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute exact 1-based average ranks with tie handling."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = arr.size
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty((n,), dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * float(i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearson_corr(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Exact float64 Pearson correlation coefficient (returns ``0.0`` if constant or < 2 samples)."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.size != ya.size or xa.size < 2:
        return 0.0
    xc = xa - float(np.mean(xa))
    yc = ya - float(np.mean(ya))
    denom = math.sqrt(float(np.sum(xc * xc) * np.sum(yc * yc)))
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(float(np.sum(xc * yc)) / denom, -1.0, 1.0))


def spearman_corr(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Exact tie-aware Spearman rank correlation coefficient."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.size != ya.size or xa.size < 2:
        return 0.0
    return pearson_corr(_average_ranks(xa), _average_ranks(ya))


def _escape_chunk_text(raw: bytes) -> str:
    txt = raw.decode("utf-8", errors="replace")
    return txt.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")


# ---------------------------------------------------------------------------
# 1. 2-D Spatial x Depth Compute Map Extraction & Rendering
# ---------------------------------------------------------------------------


def _resolve_stage0_expected_depth(
    aux_dict: Mapping[str, np.ndarray],
    *,
    b_idx: int,
    m0: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Map ``exit_probs`` (from stage 0 or stage 1) onto per-stage-0-chunk expected depth ``E[r_j]``."""
    ep_raw = aux_dict.get("exit_probs")
    if ep_raw is None:
        return np.ones((m0,), dtype=np.float64), None
    ep = np.asarray(ep_raw, dtype=np.float64)
    if ep.ndim == 2:
        ep = ep[None, :, :]
    ep_b = ep[b_idx]  # [M_core, r]
    m_core, r_dim = ep_b.shape
    steps = np.arange(1, r_dim + 1, dtype=np.float64)
    exp_core = ep_b @ steps  # [M_core]

    if m_core == m0:
        return exp_core, ep_b

    # 2-stage H-Net: exit_probs live on stage-1 chunks; project back onto stage-0 chunks via s1 spans
    s1_starts = aux_dict.get("s1_chunk_starts")
    s1_ends = aux_dict.get("s1_chunk_ends")
    s1_counts = aux_dict.get("s1_chunk_counts")
    if s1_starts is not None and s1_ends is not None and s1_counts is not None:
        st1 = np.asarray(s1_starts, dtype=np.int64)[b_idx]
        en1 = np.asarray(s1_ends, dtype=np.int64)[b_idx]
        cnt1 = int(np.asarray(s1_counts, dtype=np.int64).reshape(-1)[b_idx])
        exp_s0 = np.ones((m0,), dtype=np.float64)
        ep_s0 = np.zeros((m0, r_dim), dtype=np.float64)
        ep_s0[:, 0] = 1.0
        for c1 in range(min(cnt1, m_core)):
            lo = max(0, int(st1[c1]))
            hi = min(m0, int(en1[c1]))
            if hi > lo:
                exp_s0[lo:hi] = exp_core[c1]
                ep_s0[lo:hi] = ep_b[c1]
        return exp_s0, ep_s0

    out_len = min(m0, m_core)
    exp_s0 = np.ones((m0,), dtype=np.float64)
    exp_s0[:out_len] = exp_core[:out_len]
    return exp_s0, None


def extract_2d_compute_map(
    raw_bytes: bytes | bytearray | np.ndarray,
    aux_dict: Mapping[str, np.ndarray],
    *,
    batch_idx: int = 0,
    max_bytes: int = 256,
    doc_domains: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Align raw UTF-8 bytes with H-Net spatial chunks and Looped Core expected depth ``E[r_j]``.

    Works for both 1-stage and 2-stage H-Net (with or without looping) as well as non-hierarchical
    looped models (treating each input unit as a length-1 chunk).

    Returns a JSON-serializable report containing:
      - ``rendered_map``: publication-ready annotated string ``tok|[r=2.8] ...``
      - ``chunks``: list of per-chunk dicts (``start``, ``end``, ``length``, ``boundary_prob``,
        ``expected_depth``, ``text``, ``doc_id``, optional ``domain``)
      - ``pearson_len_depth`` & ``spearman_len_depth``: exact ``corr(chunk_len, E[r_j])``
      - ``pearson_prob_depth`` & ``spearman_prob_depth``: exact ``corr(P_j, E[r_j])``
      - ``mean_chunk_len``, ``empirical_compression``, ``mean_expected_depth``, ``depth_std``
      - ``overflow_rate`` (batch-wide fraction with ``s0_raw_b_sum > M_cap``)
      - ``per_domain`` breakdown when ``doc_domains`` is provided.
    """
    if isinstance(raw_bytes, np.ndarray):
        raw = np.asarray(raw_bytes, dtype=np.uint8).tobytes()
    else:
        raw = bytes(raw_bytes)

    b_idx = int(batch_idx)
    cap_bytes = max(1, int(max_bytes))

    has_s0 = "s0_chunk_starts" in aux_dict and "s0_chunk_ends" in aux_dict and "s0_chunk_counts" in aux_dict
    chunks: list[dict[str, Any]] = []
    overflow_rate = 0.0
    m_cap = 0

    if has_s0:
        b_mask = np.asarray(aux_dict["s0_b_mask"], dtype=np.int32)
        p_eff = np.asarray(aux_dict["s0_p_eff"], dtype=np.float64)
        c_starts = np.asarray(aux_dict["s0_chunk_starts"], dtype=np.int64)
        c_ends = np.asarray(aux_dict["s0_chunk_ends"], dtype=np.int64)
        c_counts = np.asarray(aux_dict["s0_chunk_counts"], dtype=np.int64)
        c_docs = (
            np.asarray(aux_dict["s0_chunk_doc_id"], dtype=np.int64)
            if "s0_chunk_doc_id" in aux_dict
            else np.zeros_like(c_starts)
        )
        m_cap = int(c_starts.shape[1])

        if "s0_raw_b_sum" in aux_dict:
            raw_sums = np.asarray(aux_dict["s0_raw_b_sum"], dtype=np.float64).reshape(-1)
        else:
            raw_sums = np.sum(b_mask, axis=-1, dtype=np.float64)
        non_empty = c_counts.reshape(-1) > 0
        if raw_sums.size == non_empty.size and np.any(non_empty):
            overflow_rate = float(np.mean(raw_sums[non_empty] > float(m_cap)))
        else:
            overflow_rate = float(np.mean(raw_sums > float(m_cap))) if raw_sums.size else 0.0

        exp_depth, ep_aligned = _resolve_stage0_expected_depth(aux_dict, b_idx=b_idx, m0=m_cap)
        n_chunks = int(c_counts.reshape(-1)[b_idx])
        p_row = p_eff[b_idx] if p_eff.ndim == 2 else p_eff.reshape(-1)

        for j in range(min(n_chunks, m_cap)):
            st = int(c_starts[b_idx, j])
            en = int(c_ends[b_idx, j])
            did = int(c_docs[b_idx, j])
            if st < 0 or en <= st or did < 0:
                continue
            span = raw[st : min(en, len(raw))]
            p_j = float(p_row[st]) if 0 <= st < p_row.size else 1.0
            rec: dict[str, Any] = {
                "chunk_idx": j,
                "start": st,
                "end": en,
                "length": en - st,
                "doc_id": did,
                "boundary_prob": p_j,
                "expected_depth": float(exp_depth[j]),
                "text": _escape_chunk_text(span),
            }
            if ep_aligned is not None:
                rec["exit_probs"] = [round(float(v), 5) for v in ep_aligned[j]]
            if doc_domains is not None and did in doc_domains:
                rec["domain"] = str(doc_domains[did])
            chunks.append(rec)
    else:
        # Non-hierarchical fallback (e.g. looped_bpe_smol)
        ep_raw = aux_dict.get("exit_probs")
        if ep_raw is not None:
            ep = np.asarray(ep_raw, dtype=np.float64)
            ep_b = ep[b_idx] if ep.ndim == 3 else ep
            m_cap = int(ep_b.shape[0])
            steps = np.arange(1, ep_b.shape[1] + 1, dtype=np.float64)
            exp_d = ep_b @ steps
        else:
            m_cap = min(len(raw), cap_bytes)
            ep_b = None
            exp_d = np.ones((m_cap,), dtype=np.float64)
        for j in range(min(m_cap, len(raw))):
            rec = {
                "chunk_idx": j,
                "start": j,
                "end": j + 1,
                "length": 1,
                "doc_id": 0,
                "boundary_prob": 1.0,
                "expected_depth": float(exp_d[j]),
                "text": _escape_chunk_text(raw[j : j + 1]),
            }
            if ep_b is not None:
                rec["exit_probs"] = [round(float(v), 5) for v in ep_b[j]]
            chunks.append(rec)

    lens = np.asarray([c["length"] for c in chunks], dtype=np.float64)
    depths = np.asarray([c["expected_depth"] for c in chunks], dtype=np.float64)
    probs = np.asarray([c["boundary_prob"] for c in chunks], dtype=np.float64)

    # Render compact 2-D compute map capped to max_bytes
    pieces: list[str] = []
    for c in chunks:
        if c["start"] >= cap_bytes:
            break
        pieces.append(f"{c['text']}|[r={c['expected_depth']:.1f}]")
    rendered_map = "".join(pieces)

    per_domain: dict[str, dict[str, float]] = {}
    if doc_domains is not None:
        dom_buckets: dict[str, list[dict[str, Any]]] = {}
        for c in chunks:
            dm = c.get("domain")
            if dm is not None:
                dom_buckets.setdefault(str(dm), []).append(c)
        for dm, items in sorted(dom_buckets.items()):
            dl = np.asarray([it["length"] for it in items], dtype=np.float64)
            dd = np.asarray([it["expected_depth"] for it in items], dtype=np.float64)
            per_domain[dm] = {
                "num_chunks": float(len(items)),
                "mean_chunk_len": float(np.mean(dl)) if dl.size else 0.0,
                "mean_expected_depth": float(np.mean(dd)) if dd.size else 0.0,
                "pearson_len_depth": pearson_corr(dl, dd),
                "spearman_len_depth": spearman_corr(dl, dd),
            }

    mean_len = float(np.mean(lens)) if lens.size else 0.0
    total_covered_bytes = float(np.sum(lens)) if lens.size else 0.0
    return {
        "rendered_map": rendered_map,
        "chunks": chunks,
        "num_valid_chunks": len(chunks),
        "m_cap": m_cap,
        "covered_bytes": int(total_covered_bytes),
        "mean_chunk_len": mean_len,
        "empirical_compression": total_covered_bytes / float(max(1, len(chunks))),
        "mean_expected_depth": float(np.mean(depths)) if depths.size else 0.0,
        "depth_std": sample_std(depths),
        "pearson_len_depth": pearson_corr(lens, depths),
        "spearman_len_depth": spearman_corr(lens, depths),
        "pearson_prob_depth": pearson_corr(probs, depths),
        "spearman_prob_depth": spearman_corr(probs, depths),
        "overflow_rate": overflow_rate,
        "per_domain": per_domain,
    }


def format_2d_compute_table(compute_map: Mapping[str, Any], *, max_chunks: int = 32) -> str:
    """Format a crisp ASCII table of spatial chunks and per-chunk expected loop depths."""
    lines = [
        f"{'idx':>4s} {'span':>9s} {'len':>4s} {'P_j':>6s} {'E[r]':>6s}  text",
        "-" * 56,
    ]
    for c in list(compute_map.get("chunks", []))[: max(1, int(max_chunks))]:
        span = f"{c['start']}:{c['end']}"
        lines.append(
            f"{c['chunk_idx']:4d} {span:>9s} {c['length']:4d} "
            f"{c['boundary_prob']:6.3f} {c['expected_depth']:6.2f}  {c['text']!r}"
        )
    lines.append("-" * 56)
    lines.append(
        f"mean_len={compute_map.get('mean_chunk_len', 0.0):.2f}  "
        f"mean_depth={compute_map.get('mean_expected_depth', 0.0):.2f}  "
        f"pearson(len,r)={compute_map.get('pearson_len_depth', 0.0):+.3f}  "
        f"spearman(len,r)={compute_map.get('spearman_len_depth', 0.0):+.3f}  "
        f"overflow={100.0 * float(compute_map.get('overflow_rate', 0.0)):.1f}%"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Per-Stage Gradient Norm Decomposition (RQ3b TBPTT & RQ3d Core LR)
# ---------------------------------------------------------------------------


def _classify_param_component(name: str) -> str:
    if name in ("embed_weight", "byte_embed", "lm_head", "lm_head_weight", "final_norm"):
        return "embed"
    if name.startswith("s0_enc"):
        return "s0_enc"
    if name.startswith("s0_router_"):
        return "s0_router"
    if name.startswith("s0_dechunk_"):
        return "s0_dechunk"
    if name.startswith("s0_dec"):
        return "s0_dec"
    if name.startswith("s1_"):
        return "s1_all"
    if name.startswith("pre_"):
        return "prelude"
    if name.startswith("coda_"):
        return "coda"
    if "exit_gate" in name:
        return "exit_gate"
    if name.startswith("core_"):
        return "core"
    return "core"


def compute_stage_grad_norms(grads: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Aggregate exact float64 L2 gradient norms across architectural components."""
    sq_sums: dict[str, float] = {k: 0.0 for k in COMPONENT_KEYS}
    for name, arr in grads.items():
        g = np.asarray(arr, dtype=np.float64)
        s2 = float(np.sum(g * g))
        comp = _classify_param_component(str(name))
        sq_sums[comp] += s2
        sq_sums["total"] += s2
    return {k: math.sqrt(v) for k, v in sq_sums.items()}


def grad_norm_ratios(stage_norms: Mapping[str, float], *, eps: float = 1e-12) -> dict[str, float]:
    """Compute dimensionless diagnostic ratios from ``compute_stage_grad_norms`` output."""
    tot = max(float(stage_norms.get("total", 0.0)), eps)
    core = max(float(stage_norms.get("core", 0.0)), eps)
    return {
        "s0_enc_over_total": float(stage_norms.get("s0_enc", 0.0)) / tot,
        "s0_router_over_total": float(stage_norms.get("s0_router", 0.0)) / tot,
        "prelude_over_core": float(stage_norms.get("prelude", 0.0)) / core,
        "core_over_total": float(stage_norms.get("core", 0.0)) / tot,
        "exit_gate_over_core": float(stage_norms.get("exit_gate", 0.0)) / core,
        "coda_over_core": float(stage_norms.get("coda", 0.0)) / core,
    }


# ---------------------------------------------------------------------------
# 3. Recurrent Trajectory Contraction & Router Health Reports
# ---------------------------------------------------------------------------


def summarize_trajectory_contraction(step_deltas: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Quantify contraction of ``||h_k - h_{k-1}||_2`` across recurrent core iterations."""
    arr = np.asarray(step_deltas, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=0)
    arr = arr.reshape(-1)
    r = int(arr.size)
    if r == 0:
        return {
            "num_steps": 0,
            "step_deltas": [],
            "contraction_ratios": [],
            "mean_contraction_ratio": 1.0,
            "final_to_first_ratio": 1.0,
            "is_contracting": False,
            "is_monotone_contracting": False,
        }
    ratios: list[float] = []
    for k in range(1, r):
        denom = max(float(arr[k - 1]), 1e-12)
        ratios.append(float(arr[k]) / denom)
    first = max(float(arr[0]), 1e-12)
    final_to_first = float(arr[-1]) / first
    return {
        "num_steps": r,
        "step_deltas": [float(v) for v in arr],
        "contraction_ratios": ratios,
        "mean_contraction_ratio": float(np.mean(ratios)) if ratios else 1.0,
        "final_to_first_ratio": final_to_first,
        "is_contracting": bool(r >= 2 and arr[-1] < arr[0]),
        "is_monotone_contracting": bool(r >= 2 and all(arr[k] < arr[k - 1] for k in range(1, r))),
    }


@dataclass
class _StageHealthState:
    m_cap: int = 0
    seq_len: int = 0
    n_valid_pos: int = 0
    sum_b: float = 0.0
    p_n: int = 0
    p_mean: float = 0.0
    p_m2: float = 0.0
    n_rows_total: int = 0
    n_nonempty_rows: int = 0
    n_full_rows: int = 0
    sum_row_valid_len: float = 0.0
    sum_row_chunks: float = 0.0
    sum_full_row_valid_len: float = 0.0
    sum_full_row_chunks: float = 0.0
    n_overflow_nonempty: int = 0
    n_overflow_full: int = 0
    max_raw_b_sum: float = 0.0


@dataclass
class _DepthHealthState:
    r_dim: int = 0
    n_items: int = 0
    sum_probs: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    sum_entropy: float = 0.0
    d_n: int = 0
    d_mean: float = 0.0
    d_m2: float = 0.0


def _resolve_stage_valid_mask(
    si: int,
    aux_dict: Mapping[str, np.ndarray],
    shape_2d: tuple[int, int],
    *,
    valid_mask: np.ndarray | None,
    doc_id: np.ndarray | None,
) -> tuple[np.ndarray, bool]:
    """Return boolean ``[B, S]`` active-position mask and whether an explicit mask was available."""
    b_dim, seq_l = shape_2d
    n_elems = b_dim * seq_l
    if si == 0:
        mask: np.ndarray | None = None
        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=np.bool_)
            if vm.size != n_elems:
                raise ValueError(
                    f"valid_mask size {vm.size} does not match s0 shape {shape_2d}"
                )
            mask = vm.reshape(b_dim, seq_l)
        if doc_id is not None:
            dm = np.asarray(doc_id)
            if dm.size != n_elems:
                raise ValueError(f"doc_id size {dm.size} does not match s0 shape {shape_2d}")
            doc_valid = dm.reshape(b_dim, seq_l) >= 0
            mask = doc_valid if mask is None else (mask & doc_valid)
        if mask is None and "doc_id" in aux_dict:
            aux_doc = np.asarray(aux_dict["doc_id"])
            if aux_doc.size == n_elems:
                mask = aux_doc.reshape(b_dim, seq_l) >= 0
        if mask is not None:
            return mask, True
        return np.ones((b_dim, seq_l), dtype=np.bool_), False

    prev_doc_key = f"s{si - 1}_chunk_doc_id"
    if prev_doc_key in aux_dict:
        prev_doc = np.asarray(aux_dict[prev_doc_key])
        if prev_doc.size == n_elems:
            return prev_doc.reshape(b_dim, seq_l) >= 0, True
    return np.ones((b_dim, seq_l), dtype=np.bool_), False


class RouterHealthAccumulator:
    """Exact all-batch masked accumulator for H-Net router health, overflow, and depth telemetry.

    Eliminates padded-tail batch skew by:
      1. Strictly masking ``s0_b_mask`` / ``s0_p_eff`` by ``valid_mask = (doc_id >= 0)`` (and
         masking ``s1_*`` by ``s0_chunk_doc_id >= 0``).
      2. Ignoring 100%-padded rows (``row_valid_len == 0``) when computing ``mean_chunk_count``,
         ``empirical_compression = sum(row_valid_len) / sum(row_chunks)``, and overflow rates.
      3. Reporting BOTH ``overflow_frac_nonempty`` (fraction of non-empty rows with
         ``raw_b_sum > m_cap``) and ``overflow_frac_full_rows`` (fraction of full-length rows
         with ``raw_b_sum > m_cap``).
      4. Aggregating exact global sums and Chan/Welford unbiased sample standard deviations
         (``ddof=1``) across every evaluated batch.
    """

    def __init__(self, *, target_ratios: Sequence[float] | None = None) -> None:
        self.target_ratios: tuple[float, ...] | None = (
            tuple(float(r) for r in target_ratios) if target_ratios is not None else None
        )
        self._num_batches: int = 0
        self._stages: dict[int, _StageHealthState] = {}
        self._depth: _DepthHealthState = _DepthHealthState()
        self._loss_sums: dict[str, float] = {}
        self._loss_weights: dict[str, float] = {}
        self._step_delta_sum: np.ndarray | None = None
        self._step_delta_weight: float = 0.0

    def update(
        self,
        aux_dict: Mapping[str, np.ndarray],
        *,
        valid_mask: np.ndarray | None = None,
        doc_id: np.ndarray | None = None,
        weight: float | None = None,
    ) -> None:
        """Ingest one evaluation batch's ``aux_dict`` and optional ``doc_id`` / ``valid_mask``."""
        self._num_batches += 1
        batch_weight: float | None = float(weight) if weight is not None else None
        s0_full_rows: np.ndarray | None = None
        s0_b_dim: int | None = None

        for si in (0, 1):
            p_key = f"s{si}_p_eff"
            b_key = f"s{si}_b_mask"
            cnt_key = f"s{si}_chunk_counts"
            st_key = f"s{si}_chunk_starts"
            if p_key not in aux_dict or b_key not in aux_dict or cnt_key not in aux_dict:
                continue

            p_arr = np.asarray(aux_dict[p_key], dtype=np.float64)
            b_arr = np.asarray(aux_dict[b_key], dtype=np.float64)
            if p_arr.ndim == 1:
                p_arr = p_arr[None, :]
            if b_arr.ndim == 1:
                b_arr = b_arr[None, :]
            if p_arr.shape != b_arr.shape:
                p_arr = p_arr.reshape(b_arr.shape)
            b_dim, seq_l = int(b_arr.shape[0]), int(b_arr.shape[1])

            cnts = np.asarray(aux_dict[cnt_key], dtype=np.float64).reshape(-1)
            if cnts.size != b_dim:
                raise ValueError(
                    f"s{si}_chunk_counts size {cnts.size} != batch size {b_dim}"
                )
            m_cap = (
                int(np.asarray(aux_dict[st_key]).shape[1])
                if st_key in aux_dict
                else int(np.max(cnts)) if cnts.size else 0
            )

            mask_2d, has_explicit_mask = _resolve_stage_valid_mask(
                si,
                aux_dict,
                (b_dim, seq_l),
                valid_mask=valid_mask,
                doc_id=doc_id,
            )
            row_valid_len = np.sum(mask_2d, axis=1, dtype=np.int64)
            non_empty = row_valid_len > 0

            if si == 0:
                full_rows = (row_valid_len == seq_l) & non_empty
                s0_full_rows = full_rows
                s0_b_dim = b_dim
                if batch_weight is None and has_explicit_mask:
                    batch_weight = float(np.sum(row_valid_len, dtype=np.int64))
            elif s0_full_rows is not None and s0_b_dim == b_dim:
                full_rows = s0_full_rows & non_empty
            else:
                full_rows = (row_valid_len == seq_l) & non_empty

            raw_sum_key = f"s{si}_raw_b_sum"
            if raw_sum_key in aux_dict:
                raw_sums = np.asarray(aux_dict[raw_sum_key], dtype=np.float64).reshape(-1)
            else:
                raw_sums = np.sum(np.where(mask_2d, b_arr, 0.0), axis=-1, dtype=np.float64)

            st = self._stages.get(si)
            if st is None:
                st = _StageHealthState(m_cap=m_cap, seq_len=seq_l)
                self._stages[si] = st
            else:
                st.m_cap = max(st.m_cap, m_cap)
                st.seq_len = max(st.seq_len, seq_l)

            valid_b = b_arr[mask_2d]
            valid_p = p_arr[mask_2d]
            n_val = int(valid_b.size)
            if n_val > 0:
                st.n_valid_pos += n_val
                st.sum_b += float(np.sum(valid_b, dtype=np.float64))
                st.p_n, st.p_mean, st.p_m2 = _chan_merge(st.p_n, st.p_mean, st.p_m2, valid_p)

            st.n_rows_total += b_dim
            n_ne = int(np.sum(non_empty))
            if n_ne > 0:
                st.n_nonempty_rows += n_ne
                st.sum_row_valid_len += float(np.sum(row_valid_len[non_empty], dtype=np.float64))
                st.sum_row_chunks += float(np.sum(cnts[non_empty], dtype=np.float64))
                ovf_mask = raw_sums > float(m_cap)
                st.n_overflow_nonempty += int(np.sum(ovf_mask & non_empty))
                st.max_raw_b_sum = max(st.max_raw_b_sum, float(np.max(raw_sums[non_empty])))

                n_full = int(np.sum(full_rows))
                if n_full > 0:
                    st.n_full_rows += n_full
                    st.sum_full_row_valid_len += float(
                        np.sum(row_valid_len[full_rows], dtype=np.float64)
                    )
                    st.sum_full_row_chunks += float(np.sum(cnts[full_rows], dtype=np.float64))
                    st.n_overflow_full += int(np.sum(ovf_mask & full_rows))

        if "exit_probs" in aux_dict:
            ep = np.asarray(aux_dict["exit_probs"], dtype=np.float64)
            r_dim = int(ep.shape[-1])
            flat = ep.reshape(-1, r_dim)
            ep_valid: np.ndarray | None = None
            for cand in ("s1_chunk_doc_id", "s0_chunk_doc_id"):
                if cand in aux_dict and np.asarray(aux_dict[cand]).size == flat.shape[0]:
                    ep_valid = np.asarray(aux_dict[cand]).reshape(-1) >= 0
                    break
            if ep_valid is None:
                if valid_mask is not None and np.asarray(valid_mask).size == flat.shape[0]:
                    ep_valid = np.asarray(valid_mask, dtype=np.bool_).reshape(-1)
                if doc_id is not None and np.asarray(doc_id).size == flat.shape[0]:
                    dm_v = np.asarray(doc_id).reshape(-1) >= 0
                    ep_valid = dm_v if ep_valid is None else (ep_valid & dm_v)
                elif ep_valid is None and "doc_id" in aux_dict:
                    aux_doc = np.asarray(aux_dict["doc_id"])
                    if aux_doc.size == flat.shape[0]:
                        ep_valid = aux_doc.reshape(-1) >= 0

            if ep_valid is not None:
                if batch_weight is None:
                    batch_weight = float(np.sum(ep_valid))
                flat = flat[ep_valid]

            if self._depth.r_dim == 0:
                self._depth.r_dim = r_dim
                self._depth.sum_probs = np.zeros((r_dim,), dtype=np.float64)

            n_ep = int(flat.shape[0])
            if n_ep > 0:
                steps = np.arange(1, r_dim + 1, dtype=np.float64)
                exp_depths = flat @ steps
                p_safe = np.clip(flat, 1e-12, 1.0)
                ent_sum = float(np.sum(-np.sum(p_safe * np.log(p_safe), axis=-1)))
                self._depth.n_items += n_ep
                self._depth.sum_probs = self._depth.sum_probs + np.sum(flat, axis=0)
                self._depth.sum_entropy += ent_sum
                self._depth.d_n, self._depth.d_mean, self._depth.d_m2 = _chan_merge(
                    self._depth.d_n,
                    self._depth.d_mean,
                    self._depth.d_m2,
                    exp_depths,
                )

        if batch_weight is None:
            if valid_mask is not None:
                batch_weight = float(np.sum(np.asarray(valid_mask, dtype=np.bool_)))
            elif doc_id is not None:
                batch_weight = float(np.sum(np.asarray(doc_id) >= 0))
            else:
                batch_weight = 1.0

        if batch_weight > 0.0:
            for lk in ("lm_loss", "ratio_loss", "mor_loss"):
                if lk in aux_dict:
                    lv = float(np.asarray(aux_dict[lk], dtype=np.float64).reshape(-1)[0])
                    if math.isfinite(lv):
                        self._loss_sums[lk] = self._loss_sums.get(lk, 0.0) + lv * batch_weight
                        self._loss_weights[lk] = self._loss_weights.get(lk, 0.0) + batch_weight
            if "step_deltas" in aux_dict:
                sd = np.asarray(aux_dict["step_deltas"], dtype=np.float64)
                if sd.ndim == 2:
                    sd = np.mean(sd, axis=0)
                sd = sd.reshape(-1)
                if sd.size > 0 and bool(np.all(np.isfinite(sd))):
                    if self._step_delta_sum is None:
                        self._step_delta_sum = sd * batch_weight
                    else:
                        self._step_delta_sum = self._step_delta_sum + sd * batch_weight
                    self._step_delta_weight += batch_weight

    def finalize(self) -> dict[str, Any]:
        """Compute exact globally aggregated router health, overflow, and depth telemetry."""
        stages_report: dict[str, dict[str, Any]] = {}
        for si in sorted(self._stages):
            st = self._stages[si]
            f_rate = (st.sum_b / float(st.n_valid_pos)) if st.n_valid_pos > 0 else 0.0
            mean_p = st.p_mean if st.p_n > 0 else 0.0
            p_std = math.sqrt(max(0.0, st.p_m2) / float(st.p_n - 1)) if st.p_n >= 2 else 0.0
            emp_comp = (
                st.sum_row_valid_len / max(1e-6, st.sum_row_chunks)
                if st.n_nonempty_rows > 0
                else 0.0
            )
            mean_cnt = (
                st.sum_row_chunks / float(st.n_nonempty_rows) if st.n_nonempty_rows > 0 else 0.0
            )
            mean_full_cnt = (
                st.sum_full_row_chunks / float(st.n_full_rows) if st.n_full_rows > 0 else 0.0
            )
            ovf_nonempty = (
                float(st.n_overflow_nonempty) / float(st.n_nonempty_rows)
                if st.n_nonempty_rows > 0
                else 0.0
            )
            ovf_full: float | None = (
                float(st.n_overflow_full) / float(st.n_full_rows) if st.n_full_rows > 0 else None
            )
            tgt = (
                float(self.target_ratios[si])
                if (self.target_ratios is not None and si < len(self.target_ratios))
                else None
            )
            stages_report[f"s{si}"] = {
                "mean_p_eff": float(mean_p),
                "p_eff_std": float(p_std),
                "boundary_rate_F": float(f_rate),
                "empirical_compression": float(emp_comp),
                "target_ratio": tgt,
                "ratio_error": (None if tgt is None else abs(emp_comp - tgt)),
                "mean_chunk_count": float(mean_cnt),
                "mean_full_row_chunk_count": float(mean_full_cnt),
                "m_cap": int(st.m_cap),
                "capacity_utilization": float(mean_cnt) / float(max(1, st.m_cap)),
                "full_row_capacity_utilization": (
                    float(mean_full_cnt) / float(max(1, st.m_cap)) if st.n_full_rows > 0 else None
                ),
                "overflow_rate": float(ovf_nonempty),
                "overflow_frac": float(ovf_nonempty),
                "overflow_frac_nonempty": float(ovf_nonempty),
                "overflow_frac_full_rows": ovf_full,
                "max_raw_b_sum": float(st.max_raw_b_sum),
                "n_valid_positions": int(st.n_valid_pos),
                "n_rows_total": int(st.n_rows_total),
                "n_nonempty_rows": int(st.n_nonempty_rows),
                "n_full_rows": int(st.n_full_rows),
                "n_overflow_nonempty": int(st.n_overflow_nonempty),
                "n_overflow_full": int(st.n_overflow_full),
                "collapsed": bool(
                    st.n_valid_pos > 0 and (f_rate < 0.02 or f_rate > 0.90 or p_std < 1e-4)
                ),
            }

        depth_report: dict[str, Any] = {}
        if self._depth.r_dim > 0:
            r_dim = int(self._depth.r_dim)
            n_it = int(self._depth.n_items)
            mean_probs = (
                (self._depth.sum_probs / float(n_it))
                if n_it > 0
                else np.zeros((r_dim,), dtype=np.float64)
            )
            mean_ent = (self._depth.sum_entropy / float(n_it)) if n_it > 0 else 0.0
            max_ent = math.log(float(max(1, r_dim)))
            d_std = (
                math.sqrt(max(0.0, self._depth.d_m2) / float(self._depth.d_n - 1))
                if self._depth.d_n >= 2
                else 0.0
            )
            depth_report = {
                "loop_depth": r_dim,
                "n_valid_items": n_it,
                "mean_expected_depth": float(self._depth.d_mean) if self._depth.d_n > 0 else 0.0,
                "depth_std": float(d_std),
                "mean_exit_probs": [float(v) for v in mean_probs],
                "mean_entropy_nats": float(mean_ent),
                "normalized_entropy": (mean_ent / max_ent) if max_ent > 0.0 else 0.0,
                "exit_collapsed": bool(
                    n_it > 0 and r_dim >= 2 and float(np.max(mean_probs)) > 0.98
                ),
            }

        def _weighted_loss(key: str) -> float | None:
            w = self._loss_weights.get(key, 0.0)
            return (self._loss_sums[key] / w) if w > 0.0 else None

        contraction = (
            summarize_trajectory_contraction(self._step_delta_sum / self._step_delta_weight)
            if (self._step_delta_sum is not None and self._step_delta_weight > 0.0)
            else None
        )

        return {
            "num_batches": int(self._num_batches),
            "lm_loss": _weighted_loss("lm_loss"),
            "ratio_loss": _weighted_loss("ratio_loss"),
            "mor_loss": _weighted_loss("mor_loss"),
            "stages": stages_report,
            "depth": depth_report,
            "contraction": contraction,
        }


def router_health_report(
    aux_dict: Mapping[str, np.ndarray],
    *,
    target_ratios: Sequence[float] | None = None,
    valid_mask: np.ndarray | None = None,
    doc_id: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize H-Net boundary router health, ``M_cap`` overflow, and depth-gate entropy.

    When ``valid_mask`` or ``doc_id`` is provided, strictly masks out ``doc_id == -1`` padding
    and 100%-padded rows (delegating to :class:`RouterHealthAccumulator`).
    """
    acc = RouterHealthAccumulator(target_ratios=target_ratios)
    acc.update(aux_dict, valid_mask=valid_mask, doc_id=doc_id)
    return acc.finalize()
