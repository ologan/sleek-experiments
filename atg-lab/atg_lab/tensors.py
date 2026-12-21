# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Core order-3 tensors, local linear restrictions, mode flattenings, Koszul/Strassen bounds, and CP-ALS."""
from __future__ import annotations

import numpy as np


def unit_tensor(rank: int, *, order: int = 3) -> np.ndarray:
    """Diagonal unit tensor <r> = sum_{i=0}^{r-1} e_i^{otimes order}."""
    if rank < 1 or order < 2:
        raise ValueError("rank >= 1 and order >= 2 required")
    t = np.zeros((rank,) * order, dtype=np.float64)
    idx = np.arange(rank)
    t[(idx,) * order] = 1.0
    return t


def matmul_tensor(m: int, k: int, n: int) -> np.ndarray:
    """Matrix multiplication 3-tensor <m, k, n> of shape (m*k, k*n, m*n).

    Entry T[(a,b), (b',c), (a',c')] = 1 iff a == a', b == b', c == c'.
    For <2, 2, 2>: shape (4, 4, 4), flattening ranks (4, 4, 4), exact tensor rank 7 (Strassen).
    """
    t = np.zeros((m * k, k * n, m * n), dtype=np.float64)
    for a in range(m):
        for b in range(k):
            for c in range(n):
                t[a * k + b, b * n + c, a * n + c] = 1.0
    return t


def w_tensor() -> np.ndarray:
    """The 2x2x2 W-tensor: e_001 + e_010 + e_100.

    Famous minimal example separating 2-way flattenings from 3-way obstructions:
      - All three 2-way mode flattening ranks equal 2
      - Border rank equals 2 (limit of rank-2 tensors as eps -> 0)
      - Exact tensor rank equals 3
    """
    t = np.zeros((2, 2, 2), dtype=np.float64)
    t[0, 0, 1] = 1.0
    t[0, 1, 0] = 1.0
    t[1, 0, 0] = 1.0
    return t


def local_restriction(t: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Apply independent local linear maps (A, B, C) at the three tensor sites.

    T'_{i'j'k'} = sum_{i,j,k} A_{i'i} B_{j'j} C_{k'k} T_{ijk}.
    In ATG and Strassen's asymptotic spectrum, local linear restrictions are free
    morphisms and can NEVER increase rank, flattening ranks, or geometric wire cost.
    """
    return np.einsum("ai,bj,ck,ijk->abc", a, b, c, t, optimize=True)


def mode_unfold(t: np.ndarray, mode: int) -> np.ndarray:
    """Unfold an order-k tensor along `mode` into a 2D matrix of shape (shape[mode], prod(other))."""
    return np.moveaxis(t, mode, 0).reshape(t.shape[mode], -1)


def flattening_spectra(t: np.ndarray) -> list[np.ndarray]:
    """Singular values of every 2-way mode unfolding of tensor `t`."""
    return [np.linalg.svd(mode_unfold(t, m), compute_uv=False) for m in range(t.ndim)]


def effective_entropy_rank(sv: np.ndarray, eps: float = 1e-15) -> float:
    """Roy-Vetterli spectral effective rank: exp(H(sv^2 / sum(sv^2)))."""
    p = np.asarray(sv, dtype=np.float64) ** 2
    s = float(p.sum())
    if s <= eps:
        return 0.0
    p = p / s
    p = p[p > eps]
    return float(np.exp(-np.sum(p * np.log(p))))


def flattening_ranks(t: np.ndarray, *, tol: float = 1e-9) -> tuple[int, ...]:
    """Numerical matrix rank of each 2-way mode flattening."""
    ranks = []
    for sv in flattening_spectra(t):
        if len(sv) == 0 or sv[0] <= 0.0:
            ranks.append(0)
        else:
            ranks.append(int(np.sum(sv > tol * sv[0])))
    return tuple(ranks)


def koszul_flattening_bound(t: np.ndarray, *, tol: float = 1e-9, seed: int = 0) -> dict[str, float | int]:
    """Strassen/Koszul flattening lower bound for an order-3 tensor T in R^{a x b x c}.

    For a random generic slice combination S = sum_k alpha_k T[:, :, k] (or along the smallest
    axis), builds the Koszul / Strassen skew-commutator map in exterior degree 1:
        K_T : R^c x R^a -> Lambda^2(R^c) x R^b   (via x wedge y_k * T_k)
    For an order-3 tensor of shape (a, b, c) with p = 1:
        rank(T) >= ceil(rank(K_T) / min(c - 1, ...))
    Specifically, the classic Strassen (1983) / Landsberg-Ottaviani Koszul flattening of
    degree p=1 maps (A^* otimes Lambda^1(C)) -> (B otimes Lambda^2(C)) and satisfies:
        rank(K_1(T)) <= rank(T) * (c - 1)   =>   rank(T) >= ceil(rank(K_1(T)) / (c - 1))
    Wait: for T in R^{a x b x c} with c = 3, degree p=1 gives rank(T) >= ceil(rank(K_1)/(c-1)).
    We also evaluate Strassen's commutator test for square slices (a == b) when a generic slice
    is invertible: rank(T) >= a + ceil(0.5 * rank(T_1 T_0^{-1} T_2 - T_2 T_0^{-1} T_1)).
    """
    if t.ndim != 3:
        raise ValueError("Expected an order-3 tensor")
    flat = flattening_ranks(t, tol=tol)
    best_lb = max(flat)
    method = "mode_flattening"

    # Try Strassen's classic 1983 lower bound across all 3 mode orientations where slice is square
    rng = np.random.default_rng(seed)
    strassen_lb = best_lb
    for perm in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        tp = np.transpose(t, perm)
        n1, n2, n3 = tp.shape
        if n1 != n2 or n3 < 3:
            continue
        # Find an invertible linear combination of slices
        w = rng.standard_normal(n3)
        s0 = np.tensordot(tp, w, axes=([2], [0]))
        sv0 = np.linalg.svd(s0, compute_uv=False)
        if sv0[-1] <= tol * sv0[0]:
            continue
        s0_inv = np.linalg.inv(s0)
        # Check pairwise commutators among slices
        max_comm_rank = 0
        for i in range(n3):
            for j in range(i + 1, n3):
                m1 = tp[:, :, i] @ s0_inv
                m2 = tp[:, :, j] @ s0_inv
                comm = m1 @ m2 - m2 @ m1
                svc = np.linalg.svd(comm, compute_uv=False)
                rc = int(np.sum(svc > tol * max(1.0, sv0[0]))) if len(svc) else 0
                max_comm_rank = max(max_comm_rank, rc)
        cand = n1 + (max_comm_rank + 1) // 2
        strassen_lb = max(strassen_lb, cand)

    if strassen_lb > best_lb:
        best_lb = strassen_lb
        method = "strassen_commutator"

    # Also evaluate Koszul flattening of degree p=1 across all 3 modes (choosing c >= 3)
    koszul_lb = best_lb
    for perm in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        tp = np.transpose(t, perm)
        na, nb, nc = tp.shape
        if nc < 3 or na * nc > 512 or nb * (nc * (nc - 1) // 2) > 512:
            continue
        pairs = [(i, j) for i in range(nc) for j in range(i + 1, nc)]
        kmat = np.zeros((nb * len(pairs), na * nc), dtype=np.float64)
        for p_idx, (i, j) in enumerate(pairs):
            # Mapping e_k -> (e_k wedge e_l): (i, j) receives +T[:,:,j] from k=i and -T[:,:,i] from k=j
            r0, r1 = p_idx * nb, (p_idx + 1) * nb
            kmat[r0:r1, i * na : (i + 1) * na] += tp[:, :, j].T
            kmat[r0:r1, j * na : (j + 1) * na] -= tp[:, :, i].T
        svk = np.linalg.svd(kmat, compute_uv=False)
        rk = int(np.sum(svk > tol * svk[0])) if len(svk) and svk[0] > 0 else 0
        cand = (rk + (nc - 2)) // (nc - 1)
        koszul_lb = max(koszul_lb, cand)

    if koszul_lb > best_lb:
        best_lb = koszul_lb
        method = "koszul_p1"

    return {
        "flattening_ranks": flat,
        "max_flattening_rank": max(flat),
        "lower_bound": int(best_lb),
        "method": method,
    }


def cp_als(
    t: np.ndarray,
    rank: int,
    *,
    n_iters: int = 250,
    tol: float = 1e-8,
    seed: int = 0,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], float]:
    """Deterministic Alternating Least Squares (CP-ALS) rank-R approximation of a 3-tensor."""
    if t.ndim != 3:
        raise ValueError("Expected an order-3 tensor")
    rng = np.random.default_rng(seed)
    a_dim, b_dim, c_dim = t.shape
    u = rng.standard_normal((a_dim, rank))
    v = rng.standard_normal((b_dim, rank))
    w = rng.standard_normal((c_dim, rank))

    t0 = mode_unfold(t, 0)
    t1 = mode_unfold(t, 1)
    t2 = mode_unfold(t, 2)
    t_norm = float(np.linalg.norm(t))
    if t_norm == 0.0:
        return (np.zeros_like(u), np.zeros_like(v), np.zeros_like(w)), 0.0

    reg = 1e-12 * np.eye(rank)

    def _kr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # Column-wise Khatri-Rao product of (I, R) and (J, R) -> (I*J, R)
        return np.einsum("ir,jr->ijr", x, y).reshape(-1, rank)

    prev_err = float("inf")
    for _ in range(n_iters):
        # Update U
        gram_vw = (v.T @ v) * (w.T @ w) + reg
        u = np.linalg.solve(gram_vw, _kr(v, w).T @ t0.T).T
        # Update V
        gram_uw = (u.T @ u) * (w.T @ w) + reg
        v = np.linalg.solve(gram_uw, _kr(u, w).T @ t1.T).T
        # Update W
        gram_uv = (u.T @ u) * (v.T @ v) + reg
        w = np.linalg.solve(gram_uv, _kr(u, v).T @ t2.T).T

        recon = np.einsum("ir,jr,kr->ijk", u, v, w)
        err = float(np.linalg.norm(t - recon) / t_norm)
        if abs(prev_err - err) < tol or err < tol:
            return (u, v, w), err
        prev_err = err

    recon = np.einsum("ir,jr,kr->ijk", u, v, w)
    return (u, v, w), float(np.linalg.norm(t - recon) / t_norm)
