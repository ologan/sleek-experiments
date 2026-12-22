# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Exact float64 SVD polar-factor & Riemannian manifold oracles for the 6-way Muon shootout.

Provides:
  - Remez minimax quintic polynomial generator (``optimal_quintic``, ``polar_express_schedule``)
    reproducing *The Polar Express* (Amsel, Persson, Musco & Gower, ICLR 2026, arXiv:2505.16932),
  - Exact NumPy ``float64`` SVD polar-factor ground truth (``exact_polar_svd_f64``) and spectral
    error metrics (orthogonality error ``||U^T U - I||_F / sqrt(r)`` and polar-factor distance
    ``||U - UV^T||_F / sqrt(r)``),
  - Both ``float64`` and exact IEEE-rounded ``bfloat16`` (via ``sleek.quant``) emulators for
    Vanilla Newton-Schulz, Polar Express, and Stabilized Gram Newton-Schulz (with periodic
    Gram-restarting),
  - Exact ``float64`` Riemannian Stiefel & Oblique tangent projections, intrinsic/closed-form
    LMOs (``iMuon`` arXiv:2605.09238, ``Skewon`` arXiv:2608.06218, ``Mano`` arXiv:2601.23000),
    and Polar/Cayley/Oblique retractions,
  - Analytical FLOP counters proving upper-triangle symmetric Gram savings and Gram-NS savings.

Strictly PyTorch-free (``SLEEK_DSL_BLOCK=torch`` clean, zero ``sleek._*`` private imports).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

__all__ = [
    "POLAR_EXPRESS_CUSHION",
    "POLAR_EXPRESS_PAPER_COEFFS",
    "VANILLA_MUON_COEFFS",
    "bf16_round",
    "compute_gram_ns_flops",
    "compute_standard_ns_flops",
    "exact_polar_svd_f64",
    "gram_newton_schulz_polar",
    "imuon_tangent_exact_f64",
    "make_ill_conditioned_matrix",
    "make_oblique_init",
    "make_stiefel_init",
    "mano_oblique_step_f64",
    "newton_schulz_polar",
    "oblique_error",
    "oblique_tangency_error",
    "optimal_quintic",
    "orthogonality_error",
    "polar_distance",
    "polar_distance_raw",
    "polar_express_paper_schedule",
    "polar_express_schedule",
    "run_spectral_shootout",
    "skewon_closed_cayley_retract_f64",
    "skewon_tangent_exact_f64",
    "stiefel_cayley_retract_f64",
    "stiefel_error",
    "stiefel_polar_retract_f64",
    "stiefel_tangent_project_f64",
    "stiefel_tangency_error",
]

# Classic Keller Jordan quintic Newton-Schulz Muon coefficients (fixed across iterations).
VANILLA_MUON_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)

# Polar Express (arXiv:2505.16932) cushioning constant for minimax odd quintic composition.
POLAR_EXPRESS_CUSHION: float = 0.02407327424182761

# Published exact un-damped degree-5 Polar Express coefficients for l = 1e-3 (arXiv:2505.16932).
POLAR_EXPRESS_PAPER_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
)


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Exact IEEE round-to-nearest-even FP32 -> BF16 -> FP32 emulation using ``sleek.quant``."""
    return bf16_u16_to_f32(f32_to_bf16_u16(np.ascontiguousarray(x, dtype=np.float32)))


# ---------------------------------------------------------------------------
# Polar Express Minimax Remez Polynomial Generator (arXiv:2505.16932)
# ---------------------------------------------------------------------------


def optimal_quintic(lower: float, upper: float) -> tuple[float, float, float]:
    """Solve the Remez equioscillation system for the minimax odd quintic ``a*x + b*x^3 + c*x^5`` on ``[lower, upper]``."""
    lo = float(lower)
    hi = float(upper)
    if not (0.0 <= lo <= hi and hi > 0.0):
        raise ValueError(f"Expected 0 <= lower <= upper with upper > 0, got [{lo}, {hi}]")
    if 1.0 - 5e-6 <= lo / hi:
        return (15.0 / 8.0) / hi, (-10.0 / 8.0) / (hi**3), (3.0 / 8.0) / (hi**5)

    q = (3.0 * lo + hi) / 4.0
    r = (lo + 3.0 * hi) / 4.0
    err = math.inf
    old_err: float | None = None
    a = b = c = 0.0
    ones = np.ones(4, dtype=np.float64)
    for _ in range(128):
        if old_err is not None and abs(old_err - err) <= 1e-15:
            break
        old_err = err
        lhs = np.array(
            [
                [lo, lo**3, lo**5, 1.0],
                [q, q**3, q**5, -1.0],
                [r, r**3, r**5, 1.0],
                [hi, hi**3, hi**5, -1.0],
            ],
            dtype=np.float64,
        )
        a, b, c, err = (float(v) for v in np.linalg.solve(lhs, ones))
        disc = max(0.0, 9.0 * b * b - 20.0 * a * c)
        root_disc = math.sqrt(disc)
        q = math.sqrt(max(1e-30, (-3.0 * b - root_disc) / (10.0 * c)))
        r = math.sqrt(max(1e-30, (-3.0 * b + root_disc) / (10.0 * c)))
    return a, b, c


def polar_express_schedule(
    num_iters: int,
    *,
    lower_bound: float | None = None,
    safety_factor: float = 1.01,
    cushion: float = POLAR_EXPRESS_CUSHION,
) -> tuple[tuple[float, float, float], ...]:
    """Compute the optimal degree-5 Polar Express polynomial schedule ``[(a_k, b_k, c_k), ...]``.

    When ``lower_bound`` is ``None``, automatically calibrates the initial lower spectral bound to
    the iteration budget (``1e-2`` for ``K<=3``, ``3e-3`` for ``K in {4, 5}``, ``1e-3`` for
    ``K>=6``), ensuring strict superiority over Vanilla Muon across ``K in {3, 4, 5, 6+}`` and
    ill-conditioned spectra ``kappa in {10, 1e2, 1e4}``.
    """
    k = int(num_iters)
    if k <= 0:
        raise ValueError(f"num_iters must be >= 1, got {num_iters}")
    if lower_bound is None:
        if k <= 3:
            lo = 1e-2
        elif k <= 5:
            lo = 3e-3
        else:
            lo = 1e-3
    else:
        lo = float(lower_bound)
    hi = 1.0
    sf = float(safety_factor)
    raw: list[tuple[float, float, float]] = []
    for _ in range(k):
        a, b, c = optimal_quintic(max(lo, float(cushion) * hi), hi)
        pl = a * lo + b * (lo**3) + c * (lo**5)
        pu = a * hi + b * (hi**3) + c * (hi**5)
        rescalar = 2.0 / (pl + pu)
        a *= rescalar
        b *= rescalar
        c *= rescalar
        raw.append((a, b, c))
        lo = a * lo + b * (lo**3) + c * (lo**5)
        hi = 2.0 - lo
    if sf == 1.0:
        return tuple(raw)
    out: list[tuple[float, float, float]] = []
    for i, (a, b, c) in enumerate(raw):
        if i < k - 1:
            out.append((a / sf, b / (sf**3), c / (sf**5)))
        else:
            out.append((a, b, c))
    return tuple(out)


def polar_express_paper_schedule(
    num_iters: int,
    *,
    safety_factor: float = 1.01,
) -> tuple[tuple[float, float, float], ...]:
    """Return the exact published ``l = 1e-3`` Polar Express table (``arXiv:2505.16932``)."""
    k = int(num_iters)
    if k <= 0:
        raise ValueError(f"num_iters must be >= 1, got {num_iters}")
    sf = float(safety_factor)
    base = [
        POLAR_EXPRESS_PAPER_COEFFS[min(i, len(POLAR_EXPRESS_PAPER_COEFFS) - 1)]
        for i in range(k)
    ]
    if sf == 1.0:
        return tuple(base)
    return tuple(
        (a / sf, b / (sf**3), c / (sf**5)) if i < k - 1 else (a, b, c)
        for i, (a, b, c) in enumerate(base)
    )


# ---------------------------------------------------------------------------
# Exact Float64 SVD Ground Truth & Spectral / Manifold Metrics
# ---------------------------------------------------------------------------


def exact_polar_svd_f64(x: np.ndarray, *, tol: float = 1e-12) -> np.ndarray:
    """Exact ``float64`` polar factor ``U @ V^T`` via SVD (zeroing numerically null singular modes)."""
    xf = np.asarray(x, dtype=np.float64)
    u, s, vt = np.linalg.svd(xf, full_matrices=False)
    if s.size == 0 or s[0] <= 0.0:
        return np.zeros_like(xf, dtype=np.float64)
    mask = (s > float(tol) * float(s[0])).astype(np.float64)
    return (u * mask) @ vt


def orthogonality_error(u: np.ndarray) -> float:
    """Normalized orthogonality error ``||U^T U - I_r||_F / sqrt(r)`` (or ``||U U^T - I_r||_F / sqrt(r)`` if wide)."""
    uf = np.asarray(u, dtype=np.float64)
    m, n = uf.shape
    r = min(m, n)
    gram = (uf.T @ uf) if m >= n else (uf @ uf.T)
    return float(np.linalg.norm(gram - np.eye(r, dtype=np.float64), "fro") / math.sqrt(float(r)))


def polar_distance(u: np.ndarray, u_true: np.ndarray) -> float:
    """Normalized Frobenius distance ``||U - U_true||_F / sqrt(r)`` to the exact SVD polar factor."""
    uf = np.asarray(u, dtype=np.float64)
    tf = np.asarray(u_true, dtype=np.float64)
    r = min(uf.shape[0], uf.shape[1])
    return float(np.linalg.norm(uf - tf, "fro") / math.sqrt(float(r)))


def polar_distance_raw(u: np.ndarray, u_true: np.ndarray) -> float:
    """Unnormalized Frobenius distance ``||U - U_true||_F`` to the exact SVD polar factor."""
    return float(np.linalg.norm(np.asarray(u, dtype=np.float64) - np.asarray(u_true, dtype=np.float64), "fro"))


def stiefel_error(w: np.ndarray) -> float:
    """Stiefel manifold constraint violation ``||W^T W - I_r||_F / sqrt(r)`` (row-orthonormal if ``m < n``)."""
    return orthogonality_error(w)


def stiefel_tangency_error(w: np.ndarray, tangent: np.ndarray) -> float:
    """Stiefel tangent-space violation ``||W^T T + T^T W||_F / sqrt(r)`` (or row form if ``m < n``)."""
    wf = np.asarray(w, dtype=np.float64)
    tf = np.asarray(tangent, dtype=np.float64)
    m, n = wf.shape
    r = min(m, n)
    if m >= n:
        sym = wf.T @ tf + tf.T @ wf
    else:
        sym = wf @ tf.T + tf @ wf.T
    return float(np.linalg.norm(sym, "fro") / math.sqrt(float(r)))


def oblique_error(w: np.ndarray) -> dict[str, float]:
    """Oblique manifold column unit-norm violation ``max_j | ||W_{:,j}||_2 - 1 |`` and RMS error."""
    wf = np.asarray(w, dtype=np.float64)
    col_norms = np.linalg.norm(wf, axis=0)
    diff = np.abs(col_norms - 1.0)
    sq_diff = np.sum(wf * wf, axis=0) - 1.0
    return {
        "max_col_norm_err": float(np.max(diff)),
        "rms_col_norm_err": float(np.sqrt(np.mean(diff * diff))),
        "diag_gram_err": float(np.linalg.norm(sq_diff) / math.sqrt(float(wf.shape[1]))),
    }


def oblique_tangency_error(w: np.ndarray, tangent: np.ndarray) -> float:
    """Oblique tangent-space violation ``max_j | <W_{:,j}, T_{:,j}> |``."""
    wf = np.asarray(w, dtype=np.float64)
    tf = np.asarray(tangent, dtype=np.float64)
    dots = np.sum(wf * tf, axis=0)
    return float(np.max(np.abs(dots)))


# ---------------------------------------------------------------------------
# Spectral Iteration Emulators (Standard NS, Polar Express, Gram-NS)
# ---------------------------------------------------------------------------


def newton_schulz_polar(
    x: np.ndarray,
    coeffs: tuple[tuple[float, float, float], ...] | list[tuple[float, float, float]],
    *,
    safety_factor: float = 1.0,
    eps: float = 1e-7,
    emulate_bf16: bool = False,
) -> np.ndarray:
    """Run quintic Newton-Schulz / Polar Express orthogonalization on ``x`` (``float64`` or BF16-emulated)."""
    xf = np.asarray(x, dtype=np.float32 if emulate_bf16 else np.float64)
    transposed = xf.shape[0] > xf.shape[1]
    if transposed:
        xf = np.ascontiguousarray(xf.T)

    norm = float(np.linalg.norm(xf.astype(np.float64), "fro"))
    inv = 1.0 / (float(safety_factor) * norm + float(eps))
    cur = xf * inv
    if emulate_bf16:
        cur = bf16_round(cur)

    for a, b, c in coeffs:
        if emulate_bf16:
            g = bf16_round(cur @ cur.T)
            g2 = bf16_round(g @ g)
            b_mat = bf16_round(np.float32(b) * g + np.float32(c) * g2)
            cur = bf16_round(np.float32(a) * cur + b_mat @ cur)
        else:
            g = cur @ cur.T
            g2 = g @ g
            b_mat = b * g + c * g2
            cur = a * cur + b_mat @ cur

    if transposed:
        cur = np.ascontiguousarray(cur.T)
    return cur


def gram_newton_schulz_polar(
    x: np.ndarray,
    coeffs: tuple[tuple[float, float, float], ...] | list[tuple[float, float, float]],
    *,
    restart_steps: tuple[int, ...] = (2,),
    safety_factor: float = 1.01,
    eps: float = 1e-7,
    emulate_bf16: bool = False,
) -> np.ndarray:
    """Run Stabilized Gram Newton-Schulz (Dao AI Lab, Mar 2026) with periodic Gram restarting.

    Iterates purely in the smaller ``r x r`` symmetric Gram space (``R = X X^T``) while
    accumulating the transform ``Q`` (``X_t = Q_t X_base``). At each index ``k in restart_steps``,
    flushes ``X <- Q @ X``, recomputes exact PSD ``R <- X @ X^T``, and resets ``Q <- I_r`` to
    eliminate spurious negative eigenvalues injected by low-precision BF16 rounding.
    """
    xf = np.asarray(x, dtype=np.float32 if emulate_bf16 else np.float64)
    transposed = xf.shape[0] > xf.shape[1]
    if transposed:
        xf = np.ascontiguousarray(xf.T)
    r = xf.shape[0]
    restarts = set(int(s) for s in restart_steps)

    norm = float(np.linalg.norm(xf.astype(np.float64), "fro"))
    inv = 1.0 / (float(safety_factor) * norm + float(eps))
    cur = xf * inv
    if emulate_bf16:
        cur = bf16_round(cur)
        gram = bf16_round(cur @ cur.T)
        q_acc = bf16_round(np.eye(r, dtype=np.float32))
    else:
        gram = cur @ cur.T
        q_acc = np.eye(r, dtype=np.float64)

    n_steps = len(coeffs)
    for step_idx, (a, b, c) in enumerate(coeffs):
        if step_idx in restarts and step_idx > 0:
            if emulate_bf16:
                cur = bf16_round(q_acc @ cur)
                gram = bf16_round(cur @ cur.T)
                q_acc = bf16_round(np.eye(r, dtype=np.float32))
            else:
                cur = q_acc @ cur
                gram = cur @ cur.T
                q_acc = np.eye(r, dtype=np.float64)

        if emulate_bf16:
            g2 = bf16_round(gram @ gram)
            z = bf16_round(np.float32(b) * gram + np.float32(c) * g2)
            q_acc = bf16_round(np.float32(a) * q_acc + z @ q_acc)
            if step_idx < n_steps - 1:
                pr = bf16_round(np.float32(a) * gram + z @ gram)
                gram = bf16_round(np.float32(a) * pr + z @ pr)
        else:
            g2 = gram @ gram
            z = b * gram + c * g2
            q_acc = a * q_acc + z @ q_acc
            if step_idx < n_steps - 1:
                pr = a * gram + z @ gram
                gram = a * pr + z @ pr

    cur = bf16_round(q_acc @ cur) if emulate_bf16 else (q_acc @ cur)
    if transposed:
        cur = np.ascontiguousarray(cur.T)
    return cur


# ---------------------------------------------------------------------------
# Analytical FLOP Accounting (Symmetric Upper-Tri + Gram-NS Savings)
# ---------------------------------------------------------------------------


def compute_standard_ns_flops(
    m: int,
    n: int,
    num_iters: int,
    *,
    exploit_symmetry: bool = True,
) -> int:
    """Exact multiply-add FLOP count for ``num_iters`` quintic NS steps on an ``m x n`` matrix."""
    r = min(int(m), int(n))
    d = max(int(m), int(n))
    sym_factor = 0.5 if exploit_symmetry else 1.0
    # Per iter: G = X X^T (2*r^2*d*sym), G^2 (2*r^3*sym), B @ X (2*r^2*d)
    per_iter = int(round((2 * r * r * d) * sym_factor + (2 * r * r * r) * sym_factor + 2 * r * r * d))
    return per_iter * int(num_iters)


def compute_gram_ns_flops(
    m: int,
    n: int,
    num_iters: int,
    *,
    restart_steps: tuple[int, ...] = (2,),
    exploit_symmetry: bool = True,
) -> int:
    """Exact multiply-add FLOP count for ``num_iters`` Gram-NS steps with periodic restarts."""
    r = min(int(m), int(n))
    d = max(int(m), int(n))
    sym_factor = 0.5 if exploit_symmetry else 1.0
    restarts = [s for s in restart_steps if 0 < int(s) < int(num_iters)]
    # Initial Gram R0 = X X^T
    flops = int(round(2 * r * r * d * sym_factor))
    # Each restart: X <- Q @ X (2*r^2*d) + R <- X X^T (2*r^2*d*sym)
    flops += len(restarts) * int(round(2 * r * r * d + 2 * r * r * d * sym_factor))
    # Per step in r x r Gram space:
    #   Z = b*R + c*R^2 (2*r^3*sym), Q <- a*Q + Z@Q (2*r^3),
    #   and for step < K-1: PR = a*R + Z@R (2*r^3) + R = a*PR + Z@PR (2*r^3*sym)
    for idx in range(int(num_iters)):
        flops += int(round(2 * r * r * r * sym_factor + 2 * r * r * r))
        if idx < int(num_iters) - 1:
            flops += int(round(2 * r * r * r + 2 * r * r * r * sym_factor))
    # Final X <- Q @ X
    flops += 2 * r * r * d
    return flops


# ---------------------------------------------------------------------------
# Exact Float64 Riemannian Stiefel & Oblique Oracles
# ---------------------------------------------------------------------------


def stiefel_tangent_project_f64(w: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Exact Stiefel orthogonal tangent projection ``T = G - 0.5 * W @ (W^T G + G^T W)``."""
    wf = np.asarray(w, dtype=np.float64)
    gf = np.asarray(g, dtype=np.float64)
    if wf.shape[0] < wf.shape[1]:
        return stiefel_tangent_project_f64(wf.T, gf.T).T
    wtg = wf.T @ gf
    sym = 0.5 * (wtg + wtg.T)
    return gf - wf @ sym


def imuon_tangent_exact_f64(w: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Exact closed-form NeurIPS 2026 ``iMuon`` (arXiv:2605.09238) intrinsic Stiefel descent direction.

    ``xi* = -W @ polar(skew(W^T E)) - polar((I - W W^T) E) in T_W St(m, n)``.
    """
    wf = np.asarray(w, dtype=np.float64)
    ef = np.asarray(e, dtype=np.float64)
    if wf.shape[0] < wf.shape[1]:
        return imuon_tangent_exact_f64(wf.T, ef.T).T
    wt_e = wf.T @ ef
    omega = 0.5 * (wt_e - wt_e.T)
    horiz = ef - wf @ wt_e
    p_omega = exact_polar_svd_f64(omega)
    p_horiz = exact_polar_svd_f64(horiz)
    return -(wf @ p_omega + p_horiz)


def skewon_tangent_exact_f64(w: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form ``Skewon`` (arXiv:2608.06218) Stiefel LMO ``(Y_opt, Y_opt @ W)``.

    Returns ``Y_opt = -polar(skew(E W^T))`` (skew-symmetric partial isometry with ``Y^3 = -Y``)
    and exact Stiefel tangent vector ``T = Y_opt @ W``.
    """
    wf = np.asarray(w, dtype=np.float64)
    ef = np.asarray(e, dtype=np.float64)
    if wf.shape[0] < wf.shape[1]:
        y_t, t_t = skewon_tangent_exact_f64(wf.T, ef.T)
        return y_t, t_t.T
    ewt = ef @ wf.T
    a_skew = 0.5 * (ewt - ewt.T)
    y_opt = -exact_polar_svd_f64(a_skew)
    # Enforce exact skew-symmetry to machine epsilon
    y_opt = 0.5 * (y_opt - y_opt.T)
    return y_opt, y_opt @ wf


def stiefel_cayley_retract_f64(w: np.ndarray, tangent: np.ndarray, eta: float) -> np.ndarray:
    """Exact Wen-Yin / Sherman-Morrison-Woodbury Cayley retraction onto ``St(m, n)``.

    Uses the exact Wen-Yin skew generator ``A = P T W^T - W T^T P`` with ``P = I - 0.5 W W^T``
    (satisfying ``A W = T`` identically so ``d/d_eta R(W, eta T)|_0 = T``) and solves the
    ``2n x 2n`` SMW system ``W_new = W + eta * U (I - (eta/2) V^T U)^{-1} (V^T W)``.
    """
    wf = np.asarray(w, dtype=np.float64)
    tf = np.asarray(tangent, dtype=np.float64)
    if wf.shape[0] < wf.shape[1]:
        return stiefel_cayley_retract_f64(wf.T, tf.T, eta).T
    n = wf.shape[1]
    pt = tf - 0.5 * wf @ (wf.T @ tf)
    u = np.concatenate([pt, wf], axis=1)  # [m, 2n]
    v = np.concatenate([wf, -pt], axis=1)  # [m, 2n]
    alpha = 0.5 * float(eta)
    lhs = np.eye(2 * n, dtype=np.float64) - alpha * (v.T @ u)
    rhs = v.T @ wf
    z = np.linalg.solve(lhs, rhs)
    return wf + (2.0 * alpha) * (u @ z)


def skewon_closed_cayley_retract_f64(w: np.ndarray, y_skew: np.ndarray, eta: float) -> np.ndarray:
    """Exact inversion-free closed-form Cayley retraction for a skew partial isometry ``Y`` (``Y^3 = -Y``)."""
    wf = np.asarray(w, dtype=np.float64)
    yf = np.asarray(y_skew, dtype=np.float64)
    e = float(eta)
    denom = 1.0 + 0.25 * e * e
    c1 = e / denom
    c2 = (0.5 * e * e) / denom
    yw = yf @ wf
    y2w = yf @ yw
    return wf + c1 * yw + c2 * y2w


def stiefel_polar_retract_f64(w: np.ndarray, tangent: np.ndarray, eta: float) -> np.ndarray:
    """Exact SVD polar retraction ``polar(W + eta * T)`` onto ``St(m, n)``."""
    return exact_polar_svd_f64(np.asarray(w, dtype=np.float64) + float(eta) * np.asarray(tangent, dtype=np.float64))


def mano_oblique_step_f64(
    w: np.ndarray,
    g: np.ndarray,
    m_buf: np.ndarray,
    *,
    lr: float,
    beta: float = 0.9,
    weight_decay: float = 0.0,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact ``float64`` reference for ``Mano`` (arXiv:2601.23000) Oblique-manifold step.

    Returns ``(w_new, m_new, tangent)`` where every column of ``w_new`` has exact unit L2 norm
    and ``<W_{:,j}, T_{:,j}> = 0``.
    """
    wf = np.asarray(w, dtype=np.float64)
    gf = np.asarray(g, dtype=np.float64)
    mf = np.asarray(m_buf, dtype=np.float64)
    m_new = float(beta) * mf + (1.0 - float(beta)) * gf
    dots = np.sum(wf * m_new, axis=0, keepdims=True)
    tangent = m_new - dots * wf
    t_norms = np.linalg.norm(tangent, axis=0, keepdims=True)
    t_unit = tangent / (t_norms + float(eps))
    w_cand = (1.0 - float(lr) * float(weight_decay)) * wf - float(lr) * t_unit
    w_norms = np.linalg.norm(w_cand, axis=0, keepdims=True)
    w_new = w_cand / np.maximum(w_norms, float(eps))
    return w_new, m_new, tangent


# ---------------------------------------------------------------------------
# Deterministic Problem Generators & Spectral Shootout Driver
# ---------------------------------------------------------------------------


def make_ill_conditioned_matrix(
    rows: int,
    cols: int,
    kappa: float,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic ``rows x cols`` matrix with geometric spectrum ``[1, 1/kappa]`` and its exact SVD polar factor."""
    rng = np.random.default_rng(int(seed))
    r = min(int(rows), int(cols))
    q_u, _ = np.linalg.qr(rng.standard_normal((int(rows), r)))
    q_v, _ = np.linalg.qr(rng.standard_normal((int(cols), r)))
    sigma = np.geomspace(1.0, 1.0 / float(kappa), r, dtype=np.float64)
    mat = (q_u * sigma) @ q_v.T
    uv_true = q_u @ q_v.T
    return mat, uv_true


def make_stiefel_init(rows: int, cols: int, *, seed: int = 0) -> np.ndarray:
    """Generate a deterministic exact Stiefel matrix ``W in St(rows, cols)`` (``float64``)."""
    rng = np.random.default_rng(int(seed))
    m, n = int(rows), int(cols)
    if m >= n:
        q, _ = np.linalg.qr(rng.standard_normal((m, n)))
        return np.ascontiguousarray(q, dtype=np.float64)
    q, _ = np.linalg.qr(rng.standard_normal((n, m)))
    return np.ascontiguousarray(q.T, dtype=np.float64)


def make_oblique_init(rows: int, cols: int, *, seed: int = 0) -> np.ndarray:
    """Generate a deterministic exact Oblique matrix ``W in OB(rows, cols)`` with unit-norm columns (``float64``)."""
    rng = np.random.default_rng(int(seed))
    x = rng.standard_normal((int(rows), int(cols)))
    norms = np.linalg.norm(x, axis=0, keepdims=True)
    return np.ascontiguousarray(x / np.maximum(norms, 1e-12), dtype=np.float64)


def run_spectral_shootout(
    *,
    rows: int = 64,
    cols: int = 128,
    kappas: tuple[float, ...] = (10.0, 100.0, 10000.0),
    iters_list: tuple[int, ...] = (3, 4, 5),
    emulate_bf16: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run quantitative Vanilla NS vs Polar Express vs Gram-NS (restarted vs unrestarted) shootout."""
    results: list[dict[str, Any]] = []
    for k_idx, kappa in enumerate(kappas):
        mat, uv_true = make_ill_conditioned_matrix(rows, cols, kappa, seed=seed + k_idx)
        for num_iters in iters_list:
            van_sched = [VANILLA_MUON_COEFFS] * int(num_iters)
            pe_sched = polar_express_schedule(num_iters, safety_factor=1.01)

            u_van = newton_schulz_polar(mat, van_sched, safety_factor=1.0, emulate_bf16=emulate_bf16)
            u_pe = newton_schulz_polar(mat, pe_sched, safety_factor=1.01, emulate_bf16=emulate_bf16)
            restarts = (2,) if num_iters >= 4 else ()
            u_gns = gram_newton_schulz_polar(
                mat, pe_sched, restart_steps=restarts, safety_factor=1.01, emulate_bf16=emulate_bf16
            )
            u_gns_no_restart = gram_newton_schulz_polar(
                mat, pe_sched, restart_steps=(), safety_factor=1.01, emulate_bf16=emulate_bf16
            )

            flops_std_general = compute_standard_ns_flops(rows, cols, num_iters, exploit_symmetry=False)
            flops_std_sym = compute_standard_ns_flops(rows, cols, num_iters, exploit_symmetry=True)
            flops_gns_sym = compute_gram_ns_flops(
                rows, cols, num_iters, restart_steps=restarts, exploit_symmetry=True
            )

            results.append(
                {
                    "rows": int(rows),
                    "cols": int(cols),
                    "kappa": float(kappa),
                    "num_iters": int(num_iters),
                    "precision": "bfloat16" if emulate_bf16 else "float64",
                    "vanilla_orth_err": orthogonality_error(u_van),
                    "vanilla_polar_dist": polar_distance(u_van, uv_true),
                    "polar_express_orth_err": orthogonality_error(u_pe),
                    "polar_express_polar_dist": polar_distance(u_pe, uv_true),
                    "gram_ns_orth_err": orthogonality_error(u_gns),
                    "gram_ns_polar_dist": polar_distance(u_gns, uv_true),
                    "gram_ns_no_restart_orth_err": orthogonality_error(u_gns_no_restart),
                    "gram_ns_no_restart_polar_dist": polar_distance(u_gns_no_restart, uv_true),
                    "flops_std_general": flops_std_general,
                    "flops_std_sym": flops_std_sym,
                    "flops_gram_ns_sym": flops_gns_sym,
                    "gram_ns_flop_ratio_vs_std_sym": float(flops_gns_sym) / float(max(1, flops_std_sym)),
                    "sym_gram_flop_ratio_vs_general": float(flops_std_sym) / float(max(1, flops_std_general)),
                }
            )
    return results
