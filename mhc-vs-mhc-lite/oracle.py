# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Independent pure-NumPy ``float64`` oracle for DeepSeek mHC vs. mHC-lite.

References:
  - DeepSeek mHC (*Manifold-Constrained Hyper-Connections*, arXiv:2512.24880):
      H_pre  = sigmoid(h_pre_logits)                     in (0, 1)^4
      H_post = 2 * sigmoid(h_post_logits)                in (0, 2)^4
      H_res  = SinkhornKnopp_{t_max=20}(h_res_logits)    in R^{4x4}_+
      x_out  = H_res @ x + H_post^T @ f(H_pre @ x)

  - mHC-lite (*mHC-lite: You Don't Need 20 Sinkhorn-Knopp Iterations*, arXiv:2601.05732):
      H_pre  = sigmoid(h_pre_logits)                     in (0, 1)^4
      H_post = 2 * sigmoid(h_post_logits)                in (0, 2)^4
      alpha  = softmax(a_logits)                         in Delta^{23}
      H_res  = sum_{k=0}^{23} alpha_k * P_k              in Birkhoff polytope B_4 (exact!)
      x_out  = H_res @ x + H_post^T @ f(H_pre @ x)

Provides:
  - Exact ``float64`` forward passes and analytic reverse-mode VJPs for both algorithms.
  - Doubly-stochastic conservation metrics (``max |H 1 - 1|``, ``max |H^T 1 - 1|``).
  - Spectral-norm gain bound verification (``sigma_max(H) <= 1``, ``||prod H_l||_2 <= 1``).
  - Central finite-difference ``gradcheck`` covering all inputs and logits.
  - 64-layer residual signal amplification stability study comparing Unconstrained
    Hyper-Connections vs. DeepSeek mHC (t_max=20) vs. mHC-lite (exact BvN).
"""
from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import numpy as np

NUM_STREAMS = 4
NUM_PERMS = 24
DEFAULT_SINKHORN_ITERS = 20
SINKHORN_EPS = 1e-12
SIGMOID_CLAMP = 80.0

# Canonical lexicographic ordering of all 4! = 24 permutations in S_4.
# Index 0 is the identity permutation (0, 1, 2, 3).
PERMS_S4: tuple[tuple[int, int, int, int], ...] = tuple(
    (int(p[0]), int(p[1]), int(p[2]), int(p[3]))
    for p in itertools.permutations(range(NUM_STREAMS))
)
assert len(PERMS_S4) == NUM_PERMS

# Fixed (24, 4, 4) permutation matrices P_k where P_k[r, pi_k(r)] = 1.0.
PERM_MATRICES_F64: np.ndarray = np.zeros((NUM_PERMS, NUM_STREAMS, NUM_STREAMS), dtype=np.float64)
for _k, _perm in enumerate(PERMS_S4):
    for _r, _c in enumerate(_perm):
        PERM_MATRICES_F64[_k, _r, _c] = 1.0
PERM_MATRICES_F64.setflags(write=False)

# For each flattened entry idx = r*4 + c, the exact 3! = 6 permutation indices k with P_k[r, c] = 1.
ENTRY_TO_PERMS: tuple[tuple[int, ...], ...] = tuple(
    tuple(k for k, p in enumerate(PERMS_S4) if p[idx // NUM_STREAMS] == (idx % NUM_STREAMS))
    for idx in range(NUM_STREAMS * NUM_STREAMS)
)
assert all(len(g) == 6 for g in ENTRY_TO_PERMS)


def sigmoid_f64(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid in ``float64`` matching the PTX ``[-80, 80]`` clamp."""
    zf = np.clip(np.asarray(z, dtype=np.float64), -SIGMOID_CLAMP, SIGMOID_CLAMP)
    return 1.0 / (1.0 + np.exp(-zf))


# ---------------------------------------------------------------------------
# Sinkhorn-Knopp (DeepSeek mHC, n=4, t_max=20) — Forward & Exact Reverse Adjoint
# ---------------------------------------------------------------------------


def sinkhorn_knopp_f64(
    h_res_logits: np.ndarray,
    *,
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    eps: float = SINKHORN_EPS,
    return_trace: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Project raw logits ``[..., 4, 4]`` onto near-doubly-stochastic matrices via Sinkhorn-Knopp.

    Convention per iteration ``t = 0 .. num_iters - 1``:
      1. Shift-stabilized exponential: ``M^(0) = exp(Z - max(Z))`` (exact invariance under step 1).
      2. Row normalization: ``r^(t)_i = max(sum_j M^(t)_ij, eps)``, ``R^(t)_ij = M^(t)_ij / r^(t)_i``.
      3. Column normalization: ``c^(t)_j = max(sum_i R^(t)_ij, eps)``, ``M^(t+1)_ij = R^(t)_ij / c^(t)_j``.
    """
    if num_iters < 0:
        raise ValueError(f"num_iters must be >= 0, got {num_iters}")
    z = np.asarray(h_res_logits, dtype=np.float64)
    if z.shape[-2:] != (NUM_STREAMS, NUM_STREAMS):
        raise ValueError(f"h_res_logits must end with (4, 4), got {z.shape}")

    z_max = np.max(z, axis=(-2, -1), keepdims=True)
    m = np.exp(z - z_max)
    m0 = m.copy()

    if return_trace:
        lead = z.shape[:-2]
        r_trace = np.empty((num_iters, *lead, NUM_STREAMS, NUM_STREAMS), dtype=np.float64)
        m_trace = np.empty((num_iters, *lead, NUM_STREAMS, NUM_STREAMS), dtype=np.float64)
        r_sum_trace = np.empty((num_iters, *lead, NUM_STREAMS, 1), dtype=np.float64)
        c_sum_trace = np.empty((num_iters, *lead, 1, NUM_STREAMS), dtype=np.float64)

    for t in range(num_iters):
        r_sum = np.maximum(np.sum(m, axis=-1, keepdims=True), eps)
        r_mat = m / r_sum
        c_sum = np.maximum(np.sum(r_mat, axis=-2, keepdims=True), eps)
        m = r_mat / c_sum
        if return_trace:
            r_trace[t] = r_mat
            m_trace[t] = m
            r_sum_trace[t] = r_sum
            c_sum_trace[t] = c_sum

    if return_trace:
        trace = {
            "m0": m0,
            "r_trace": r_trace,
            "m_trace": m_trace,
            "r_sum_trace": r_sum_trace,
            "c_sum_trace": c_sum_trace,
        }
        return m, trace
    return m


def sinkhorn_knopp_bwd_f64(
    dH_res: np.ndarray,
    h_res_logits: np.ndarray,
    *,
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    eps: float = SINKHORN_EPS,
) -> np.ndarray:
    """Exact reverse-mode analytic VJP through ``num_iters`` Sinkhorn-Knopp iterations.

    Given upstream cotangent ``dH_res`` with shape ``[..., 4, 4]``, returns ``dZ`` of the same shape.
    """
    _, trace = sinkhorn_knopp_f64(h_res_logits, num_iters=num_iters, eps=eps, return_trace=True)
    g = np.asarray(dH_res, dtype=np.float64).copy()

    r_trace = trace["r_trace"]
    m_trace = trace["m_trace"]
    r_sum_trace = trace["r_sum_trace"]
    c_sum_trace = trace["c_sum_trace"]

    for t in range(num_iters - 1, -1, -1):
        # Adjoint of column normalization: M = R / c_sum
        dot_c = np.sum(g * m_trace[t], axis=-2, keepdims=True)
        g = (g - dot_c) / c_sum_trace[t]
        # Adjoint of row normalization: R = M_prev / r_sum
        dot_r = np.sum(g * r_trace[t], axis=-1, keepdims=True)
        g = (g - dot_r) / r_sum_trace[t]

    # Adjoint of M^(0) = exp(Z - max(Z)).
    # Because row normalization is strictly scale-invariant (sum_j dM^(0)_ij * M^(0)_ij == 0 per row),
    # the max-shift derivative vanishes identically whenever num_iters >= 1.
    dz = g * trace["m0"]
    if num_iters == 0:
        z = np.asarray(h_res_logits, dtype=np.float64)
        z_flat = z.reshape(-1, NUM_STREAMS * NUM_STREAMS)
        dz_flat = dz.reshape(-1, NUM_STREAMS * NUM_STREAMS)
        argm = np.argmax(z_flat, axis=-1)
        tot = np.sum(dz_flat, axis=-1)
        dz_flat[np.arange(z_flat.shape[0]), argm] -= tot
        dz = dz_flat.reshape(z.shape)
    return dz


# ---------------------------------------------------------------------------
# Birkhoff–von Neumann Convex Combination (mHC-lite, n=4, 4!=24 Permutations)
# ---------------------------------------------------------------------------


def bvn_mix_f64(a_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Birkhoff–von Neumann doubly-stochastic mixing matrix from 24 permutation logits.

    Args:
      a_logits: Array of shape ``[..., 24]``.

    Returns:
      ``(H_res, alpha)`` where ``H_res`` has shape ``[..., 4, 4]`` and ``alpha`` has shape ``[..., 24]``.
    """
    a = np.asarray(a_logits, dtype=np.float64)
    if a.shape[-1] != NUM_PERMS:
        raise ValueError(f"a_logits last dim must be {NUM_PERMS}, got {a.shape}")
    a_shift = a - np.max(a, axis=-1, keepdims=True)
    ex = np.exp(a_shift)
    alpha = ex / np.sum(ex, axis=-1, keepdims=True)
    h_res = np.einsum("...k,kij->...ij", alpha, PERM_MATRICES_F64)
    return h_res, alpha


def bvn_mix_bwd_f64(dH_res: np.ndarray, a_logits: np.ndarray) -> np.ndarray:
    """Exact analytic reverse-mode VJP through 24-permutation Birkhoff–von Neumann mixing."""
    _, alpha = bvn_mix_f64(a_logits)
    dh = np.asarray(dH_res, dtype=np.float64)
    # g_k = <dH_res, P_k>_F = sum_{r=0}^3 dH_res[r, pi_k(r)]
    g = np.einsum("...ij,kij->...k", dh, PERM_MATRICES_F64)
    g_bar = np.sum(alpha * g, axis=-1, keepdims=True)
    return alpha * (g - g_bar)


# ---------------------------------------------------------------------------
# Pre-Mix & Post+Residual Stream Mix (Forward & Analytic Backward)
# ---------------------------------------------------------------------------


def mhc_pre_fwd_f64(x: np.ndarray, h_pre_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pre-branch collapse: ``H_pre = sigmoid(h_pre_logits)``, ``x_in = sum_j H_pre[j] * x[:, j, :]``."""
    xf = np.asarray(x, dtype=np.float64)
    if xf.ndim != 3 or xf.shape[1] != NUM_STREAMS:
        raise ValueError(f"x must have shape (M, 4, D), got {xf.shape}")
    h_pre = sigmoid_f64(h_pre_logits)
    if h_pre.shape != (xf.shape[0], NUM_STREAMS):
        raise ValueError(f"h_pre_logits must have shape ({xf.shape[0]}, 4), got {h_pre.shape}")
    x_in = np.einsum("mj,mjd->md", h_pre, xf)
    return x_in, h_pre


def mhc_pre_bwd_f64(
    dx_in: np.ndarray,
    x: np.ndarray,
    h_pre_logits: np.ndarray,
    *,
    dx_acc: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytic backward VJP for ``mhc_pre_fwd_f64`` (optionally accumulating into ``dx_acc``)."""
    dxi = np.asarray(dx_in, dtype=np.float64)
    xf = np.asarray(x, dtype=np.float64)
    h_pre = sigmoid_f64(h_pre_logits)
    dx = h_pre[:, :, None] * dxi[:, None, :]
    if dx_acc is not None:
        dx = dx + np.asarray(dx_acc, dtype=np.float64)
    dh_pre = np.einsum("md,mjd->mj", dxi, xf)
    dh_pre_logits = dh_pre * h_pre * (1.0 - h_pre)
    return dx, dh_pre_logits


def mhc_post_res_fwd_f64(
    x: np.ndarray,
    y: np.ndarray,
    h_res_logits: np.ndarray,
    h_post_logits: np.ndarray,
    *,
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    eps: float = SINKHORN_EPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """DeepSeek mHC fused stream mix: ``x_out = Sinkhorn(h_res_logits) @ x + (2*sigmoid(h_post))^T @ y``."""
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    if xf.ndim != 3 or xf.shape[1] != NUM_STREAMS:
        raise ValueError(f"x must have shape (M, 4, D), got {xf.shape}")
    M, _, D = xf.shape
    if yf.shape != (M, D):
        raise ValueError(f"y must have shape ({M}, {D}), got {yf.shape}")

    h_res = sinkhorn_knopp_f64(h_res_logits, num_iters=num_iters, eps=eps)
    assert isinstance(h_res, np.ndarray)
    h_post = 2.0 * sigmoid_f64(h_post_logits)
    x_out = np.einsum("mij,mjd->mid", h_res, xf) + h_post[:, :, None] * yf[:, None, :]
    return x_out, h_res, h_post


def mhc_post_res_bwd_f64(
    dx_out: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    h_res_logits: np.ndarray,
    h_post_logits: np.ndarray,
    *,
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    eps: float = SINKHORN_EPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytic backward VJP for ``mhc_post_res_fwd_f64``."""
    dxo = np.asarray(dx_out, dtype=np.float64)
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)

    h_res = sinkhorn_knopp_f64(h_res_logits, num_iters=num_iters, eps=eps)
    assert isinstance(h_res, np.ndarray)
    h_post = 2.0 * sigmoid_f64(h_post_logits)

    dx = np.einsum("mij,mid->mjd", h_res, dxo)
    dy = np.einsum("mi,mid->md", h_post, dxo)
    dH_res = np.einsum("mid,mjd->mij", dxo, xf)
    dH_post = np.einsum("mid,md->mi", dxo, yf)

    dh_res_logits = sinkhorn_knopp_bwd_f64(dH_res, h_res_logits, num_iters=num_iters, eps=eps)
    dh_post_logits = dH_post * h_post * (1.0 - 0.5 * h_post)
    return dx, dy, dh_res_logits, dh_post_logits


def mhc_lite_post_res_fwd_f64(
    x: np.ndarray,
    y: np.ndarray,
    a_logits: np.ndarray,
    h_post_logits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """mHC-lite fused stream mix: ``x_out = (sum_k softmax(a)_k P_k) @ x + (2*sigmoid(h_post))^T @ y``."""
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    if xf.ndim != 3 or xf.shape[1] != NUM_STREAMS:
        raise ValueError(f"x must have shape (M, 4, D), got {xf.shape}")
    M, _, D = xf.shape
    if yf.shape != (M, D):
        raise ValueError(f"y must have shape ({M}, {D}), got {yf.shape}")

    h_res, alpha = bvn_mix_f64(a_logits)
    h_post = 2.0 * sigmoid_f64(h_post_logits)
    x_out = np.einsum("mij,mjd->mid", h_res, xf) + h_post[:, :, None] * yf[:, None, :]
    return x_out, h_res, h_post, alpha


def mhc_lite_post_res_bwd_f64(
    dx_out: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    a_logits: np.ndarray,
    h_post_logits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytic backward VJP for ``mhc_lite_post_res_fwd_f64``."""
    dxo = np.asarray(dx_out, dtype=np.float64)
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)

    h_res, _ = bvn_mix_f64(a_logits)
    h_post = 2.0 * sigmoid_f64(h_post_logits)

    dx = np.einsum("mij,mid->mjd", h_res, dxo)
    dy = np.einsum("mi,mid->md", h_post, dxo)
    dH_res = np.einsum("mid,mjd->mij", dxo, xf)
    dH_post = np.einsum("mid,md->mi", dxo, yf)

    da_logits = bvn_mix_bwd_f64(dH_res, a_logits)
    dh_post_logits = dH_post * h_post * (1.0 - 0.5 * h_post)
    return dx, dy, da_logits, dh_post_logits


def _default_sublayer_fwd(x_in: np.ndarray) -> np.ndarray:
    return np.tanh(x_in)


def _default_sublayer_bwd(dy: np.ndarray, x_in: np.ndarray) -> np.ndarray:
    t = np.tanh(x_in)
    return dy * (1.0 - t * t)


def mhc_full_layer_fwd_f64(
    x: np.ndarray,
    h_res_logits: np.ndarray,
    h_pre_logits: np.ndarray,
    h_post_logits: np.ndarray,
    *,
    sublayer_fwd: Callable[[np.ndarray], np.ndarray] = _default_sublayer_fwd,
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    eps: float = SINKHORN_EPS,
) -> dict[str, np.ndarray]:
    """Complete mHC residual layer: ``x_out = H_res @ x + H_post^T @ f(H_pre @ x)``."""
    x_in, h_pre = mhc_pre_fwd_f64(x, h_pre_logits)
    y = np.asarray(sublayer_fwd(x_in), dtype=np.float64)
    x_out, h_res, h_post = mhc_post_res_fwd_f64(
        x, y, h_res_logits, h_post_logits, num_iters=num_iters, eps=eps
    )
    return {"x_out": x_out, "x_in": x_in, "y": y, "H_res": h_res, "H_pre": h_pre, "H_post": h_post}


def mhc_full_layer_bwd_f64(
    dx_out: np.ndarray,
    x: np.ndarray,
    h_res_logits: np.ndarray,
    h_pre_logits: np.ndarray,
    h_post_logits: np.ndarray,
    *,
    sublayer_fwd: Callable[[np.ndarray], np.ndarray] = _default_sublayer_fwd,
    sublayer_bwd: Callable[[np.ndarray, np.ndarray], np.ndarray] = _default_sublayer_bwd,
    num_iters: int = DEFAULT_SINKHORN_ITERS,
    eps: float = SINKHORN_EPS,
) -> dict[str, np.ndarray]:
    """Complete analytic backward VJP for ``mhc_full_layer_fwd_f64``."""
    x_in, _ = mhc_pre_fwd_f64(x, h_pre_logits)
    y = np.asarray(sublayer_fwd(x_in), dtype=np.float64)
    dx_res, dy, dh_res_logits, dh_post_logits = mhc_post_res_bwd_f64(
        dx_out, x, y, h_res_logits, h_post_logits, num_iters=num_iters, eps=eps
    )
    dx_in = np.asarray(sublayer_bwd(dy, x_in), dtype=np.float64)
    dx, dh_pre_logits = mhc_pre_bwd_f64(dx_in, x, h_pre_logits, dx_acc=dx_res)
    return {
        "dx": dx,
        "dh_res_logits": dh_res_logits,
        "dh_pre_logits": dh_pre_logits,
        "dh_post_logits": dh_post_logits,
    }


def mhc_lite_full_layer_fwd_f64(
    x: np.ndarray,
    a_logits: np.ndarray,
    h_pre_logits: np.ndarray,
    h_post_logits: np.ndarray,
    *,
    sublayer_fwd: Callable[[np.ndarray], np.ndarray] = _default_sublayer_fwd,
) -> dict[str, np.ndarray]:
    """Complete mHC-lite residual layer: ``x_out = H_res(a) @ x + H_post^T @ f(H_pre @ x)``."""
    x_in, h_pre = mhc_pre_fwd_f64(x, h_pre_logits)
    y = np.asarray(sublayer_fwd(x_in), dtype=np.float64)
    x_out, h_res, h_post, alpha = mhc_lite_post_res_fwd_f64(x, y, a_logits, h_post_logits)
    return {
        "x_out": x_out,
        "x_in": x_in,
        "y": y,
        "H_res": h_res,
        "H_pre": h_pre,
        "H_post": h_post,
        "alpha": alpha,
    }


def mhc_lite_full_layer_bwd_f64(
    dx_out: np.ndarray,
    x: np.ndarray,
    a_logits: np.ndarray,
    h_pre_logits: np.ndarray,
    h_post_logits: np.ndarray,
    *,
    sublayer_fwd: Callable[[np.ndarray], np.ndarray] = _default_sublayer_fwd,
    sublayer_bwd: Callable[[np.ndarray, np.ndarray], np.ndarray] = _default_sublayer_bwd,
) -> dict[str, np.ndarray]:
    """Complete analytic backward VJP for ``mhc_lite_full_layer_fwd_f64``."""
    x_in, _ = mhc_pre_fwd_f64(x, h_pre_logits)
    y = np.asarray(sublayer_fwd(x_in), dtype=np.float64)
    dx_res, dy, da_logits, dh_post_logits = mhc_lite_post_res_bwd_f64(
        dx_out, x, y, a_logits, h_post_logits
    )
    dx_in = np.asarray(sublayer_bwd(dy, x_in), dtype=np.float64)
    dx, dh_pre_logits = mhc_pre_bwd_f64(dx_in, x, h_pre_logits, dx_acc=dx_res)
    return {
        "dx": dx,
        "da_logits": da_logits,
        "dh_pre_logits": dh_pre_logits,
        "dh_post_logits": dh_post_logits,
    }


# ---------------------------------------------------------------------------
# Birkhoff Polytope Conservation & Spectral-Norm Gain Metrics
# ---------------------------------------------------------------------------


def doubly_stochastic_error(h: np.ndarray) -> dict[str, float | bool]:
    """Measure doubly-stochastic conservation error ``max(|H 1 - 1|, |H^T 1 - 1|)`` and non-negativity."""
    hf = np.asarray(h, dtype=np.float64)
    if hf.shape[-2:] != (NUM_STREAMS, NUM_STREAMS):
        raise ValueError(f"Expected trailing shape (4, 4), got {hf.shape}")
    row_err = float(np.max(np.abs(np.sum(hf, axis=-1) - 1.0)))
    col_err = float(np.max(np.abs(np.sum(hf, axis=-2) - 1.0)))
    min_entry = float(np.min(hf))
    return {
        "max_row_err": row_err,
        "max_col_err": col_err,
        "max_ds_err": max(row_err, col_err),
        "min_entry": min_entry,
        "is_nonnegative": bool(min_entry >= -1e-15),
    }


def spectral_norm_gain_bound(h: np.ndarray, *, tol: float = 1e-12) -> dict[str, float | bool]:
    """Compute spectral norm ``||H||_2`` and DeepSeek mHC forward/backward Amax gain magnitudes.

    For any exact doubly-stochastic matrix ``H`` in the Birkhoff polytope ``B_n``:
      - ``||H||_inf = max_i sum_j |H_ij| == 1.0`` (forward signal gain),
      - ``||H||_1   = max_j sum_i |H_ij| == 1.0`` (backward gradient gain),
      - ``||H||_2   = sigma_max(H)       == 1.0`` (non-expansive spectral bound).
    """
    hf = np.asarray(h, dtype=np.float64)
    if hf.shape[-2:] != (NUM_STREAMS, NUM_STREAMS):
        raise ValueError(f"Expected trailing shape (4, 4), got {hf.shape}")
    sv = np.linalg.svd(hf, compute_uv=False)
    max_sv = float(np.max(sv[..., 0]))
    min_sv = float(np.min(sv[..., -1]))
    amax_fwd = float(np.max(np.sum(np.abs(hf), axis=-1)))
    amax_bwd = float(np.max(np.sum(np.abs(hf), axis=-2)))
    return {
        "max_singular_value": max_sv,
        "min_singular_value": min_sv,
        "amax_fwd_gain": amax_fwd,
        "amax_bwd_gain": amax_bwd,
        "satisfies_unit_bound": bool(max_sv <= 1.0 + tol and amax_fwd <= 1.0 + tol and amax_bwd <= 1.0 + tol),
    }


# ---------------------------------------------------------------------------
# Central Finite-Difference Gradcheck (float64)
# ---------------------------------------------------------------------------


def finite_difference_gradcheck(
    fn_scalar: Callable[[dict[str, np.ndarray]], float],
    analytic_grads: dict[str, np.ndarray],
    inputs: dict[str, np.ndarray],
    *,
    eps: float = 1e-6,
    rtol: float = 1e-5,
    atol: float = 1e-7,
) -> dict[str, Any]:
    """Verify analytic gradients against central finite differences ``(f(x+e) - f(x-e)) / (2e)``.

    Every key in ``analytic_grads`` must appear in ``inputs`` (never vacuously passes).
    """
    missing = [k for k in analytic_grads if k not in inputs]
    if missing:
        raise ValueError(f"analytic_grads keys not found in inputs: {missing}")
    if not analytic_grads:
        raise ValueError("analytic_grads must be non-empty")

    per_input: dict[str, dict[str, float | bool]] = {}
    all_passed = True

    for name, ana_raw in analytic_grads.items():
        arr = inputs[name]
        base = np.asarray(arr, dtype=np.float64).copy()
        num_g = np.zeros_like(base)
        work = {k: np.asarray(v, dtype=np.float64).copy() for k, v in inputs.items()}

        it = np.nditer(base, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            orig = base[idx]
            work[name][idx] = orig + eps
            f_plus = float(fn_scalar(work))
            work[name][idx] = orig - eps
            f_minus = float(fn_scalar(work))
            work[name][idx] = orig
            num_g[idx] = (f_plus - f_minus) / (2.0 * eps)
            it.iternext()

        ana_g = np.asarray(ana_raw, dtype=np.float64)
        abs_err = np.abs(ana_g - num_g)
        denom = np.maximum(np.maximum(np.abs(ana_g), np.abs(num_g)), 1e-12)
        rel_err = abs_err / denom
        ok = bool(np.allclose(ana_g, num_g, rtol=rtol, atol=atol))
        all_passed = all_passed and ok
        per_input[name] = {
            "max_abs_err": float(np.max(abs_err)),
            "max_rel_err": float(np.max(rel_err)),
            "passed": ok,
        }

    return {"passed": all_passed, "eps": eps, "rtol": rtol, "atol": atol, "inputs": per_input}


# ---------------------------------------------------------------------------
# 64-Layer Residual Signal Amplification Stability Study
# ---------------------------------------------------------------------------


def stability_64layer_study(
    *,
    num_layers: int = 64,
    sinkhorn_iters: int = DEFAULT_SINKHORN_ITERS,
    logit_scales: tuple[float, ...] = (1.0, 4.0),
    unconstrained_perturbation_std: float = 0.25,
    hidden_dim: int = 128,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare 64-layer composite residual gain & signal stability across HC, mHC, and mHC-lite.

    Tracks across depth ``l = 1 .. num_layers``:
      - Unconstrained Hyper-Connections: ``H^(l) = I_4 + delta^(l)`` (no Birkhoff constraint).
      - DeepSeek mHC: ``H^(l) = SinkhornKnopp_{t_max}(Z^(l))`` at both standard (``sigma=1.0``)
        and high-sharpness (``sigma=4.0``) logit scales where finite-iteration Sinkhorn drift surfaces.
      - mHC-lite: ``H^(l) = sum_{k=0}^{23} softmax(a^(l))_k P_k`` at identical logit scales
        (exact Birkhoff polytope conservation to machine epsilon at ALL logit scales!).
    """
    rng = np.random.default_rng(seed)

    def _trace_product(mats: np.ndarray, *, x0: np.ndarray, h_pre_all: np.ndarray, h_post_all: np.ndarray) -> dict[str, Any]:
        prod = np.eye(NUM_STREAMS, dtype=np.float64)
        x = x0.copy()
        rms0 = float(np.sqrt(np.mean(x * x)))

        layer_ds_errs: list[float] = []
        prod_ds_errs: list[float] = []
        fwd_gains: list[float] = []
        bwd_gains: list[float] = []
        spectral_norms: list[float] = []
        signal_rms_ratios: list[float] = []

        for ell in range(num_layers):
            h_l = mats[ell]
            layer_ds_errs.append(float(doubly_stochastic_error(h_l)["max_ds_err"]))
            prod = h_l @ prod
            prod_ds_errs.append(float(doubly_stochastic_error(prod)["max_ds_err"]))
            sb = spectral_norm_gain_bound(prod)
            fwd_gains.append(float(sb["amax_fwd_gain"]))
            bwd_gains.append(float(sb["amax_bwd_gain"]))
            spectral_norms.append(float(sb["max_singular_value"]))

            # Residual activation propagation with bounded RMSNorm-ed residual branch
            x_in = np.einsum("j,jd->d", h_pre_all[ell], x)
            rms_in = float(np.sqrt(np.mean(x_in * x_in) + 1e-6))
            y_branch = 0.05 * np.tanh(x_in / rms_in)
            x = h_l @ x + h_post_all[ell][:, None] * y_branch[None, :]
            signal_rms_ratios.append(float(np.sqrt(np.mean(x * x)) / max(rms0, 1e-12)))

        return {
            "max_layer_ds_err": max(layer_ds_errs),
            "final_composite_ds_err": prod_ds_errs[-1],
            "max_composite_ds_err": max(prod_ds_errs),
            "final_amax_fwd_gain": fwd_gains[-1],
            "peak_amax_fwd_gain": max(fwd_gains),
            "final_amax_bwd_gain": bwd_gains[-1],
            "peak_amax_bwd_gain": max(bwd_gains),
            "final_spectral_norm": spectral_norms[-1],
            "peak_spectral_norm": max(spectral_norms),
            "final_signal_rms_ratio": signal_rms_ratios[-1],
            "peak_signal_rms_ratio": max(signal_rms_ratios),
            "checkpoints": {
                str(d): {
                    "amax_fwd_gain": fwd_gains[d - 1],
                    "amax_bwd_gain": bwd_gains[d - 1],
                    "spectral_norm": spectral_norms[d - 1],
                    "composite_ds_err": prod_ds_errs[d - 1],
                    "signal_rms_ratio": signal_rms_ratios[d - 1],
                }
                for d in (1, 8, 16, 32, 48, num_layers)
                if d <= num_layers
            },
        }

    x0 = rng.standard_normal((NUM_STREAMS, hidden_dim))
    h_pre_all = sigmoid_f64(rng.normal(0.0, 0.5, size=(num_layers, NUM_STREAMS)))
    h_post_all = 2.0 * sigmoid_f64(rng.normal(-1.0, 0.5, size=(num_layers, NUM_STREAMS)))

    # 1. Unconstrained Hyper-Connections (HC): H^(l) = I + N(0, sigma_hc^2)
    hc_mats = np.eye(NUM_STREAMS, dtype=np.float64)[None, :, :] + rng.normal(
        0.0, unconstrained_perturbation_std, size=(num_layers, NUM_STREAMS, NUM_STREAMS)
    )
    results: dict[str, Any] = {
        "num_layers": num_layers,
        "sinkhorn_iters": sinkhorn_iters,
        "unconstrained_hc": _trace_product(hc_mats, x0=x0, h_pre_all=h_pre_all, h_post_all=h_post_all),
        "by_logit_scale": {},
    }

    # 2. DeepSeek mHC (t_max=20 Sinkhorn) vs. mHC-lite (exact 24-perm BvN) across logit scales
    for scale in logit_scales:
        z_mhc = rng.normal(0.0, scale, size=(num_layers, NUM_STREAMS, NUM_STREAMS))
        # Add structured near-degenerate stress on high-scale test (classic slow-Sinkhorn regime:
        # strong off-diagonal block imbalance where 20 Sinkhorn iterations still exhibit residual drift).
        if scale >= 3.0:
            z_mhc[:, 0, 1] += scale * 1.5
            z_mhc[:, 1, 0] -= scale * 1.5
            z_mhc[:, 2, 3] += scale * 1.5
            z_mhc[:, 3, 2] -= scale * 1.5
        mhc_mats = sinkhorn_knopp_f64(z_mhc, num_iters=sinkhorn_iters)
        assert isinstance(mhc_mats, np.ndarray)

        a_lite = rng.normal(0.0, scale, size=(num_layers, NUM_PERMS))
        if scale >= 3.0:
            a_lite[:, 0] += scale * 1.5
        lite_mats, _ = bvn_mix_f64(a_lite)

        results["by_logit_scale"][f"sigma_{scale:g}"] = {
            "logit_scale": scale,
            "mhc_sinkhorn": _trace_product(mhc_mats, x0=x0, h_pre_all=h_pre_all, h_post_all=h_post_all),
            "mhc_lite_bvn": _trace_product(lite_mats, x0=x0, h_pre_all=h_pre_all, h_post_all=h_post_all),
        }

    return results
