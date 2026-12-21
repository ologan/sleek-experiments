# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Arithmetic turn: mod-p rank, exact integer Smith Normal Form, two-error tests, and dyadic quantization grids."""
from __future__ import annotations

import numpy as np

from .tensors import flattening_spectra, mode_unfold

# Standard 16-level E2M1 MXFP4 positive/negative magnitude grid (exact dyadic rationals)
E2M1_LEVELS = np.array(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=np.float32,
)

# Standard 16-level NF4 codebook on [-1, 1]
NF4_LEVELS = np.array(
    [
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
        0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
        0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
    ],
    dtype=np.float32,
)


def rank_mod_prime(mat: np.ndarray, p: int = 2) -> int:
    """Exact rank of an integer matrix over the finite field F_p."""
    a = [[int(x) % p for x in row] for row in np.asarray(mat, dtype=np.int64)]
    m = len(a)
    n = len(a[0]) if m else 0
    rank = 0
    for col in range(n):
        pivot = None
        for r in range(rank, m):
            if a[r][col] % p != 0:
                pivot = r
                break
        if pivot is None:
            continue
        a[rank], a[pivot] = a[pivot], a[rank]
        inv = pow(a[rank][col], p - 2, p)
        for j in range(col, n):
            a[rank][j] = (a[rank][j] * inv) % p
        for r in range(m):
            if r != rank and a[r][col] != 0:
                f = a[r][col]
                for j in range(col, n):
                    a[r][j] = (a[r][j] - f * a[rank][j]) % p
        rank += 1
        if rank == m:
            break
    return rank


def smith_normal_form_diag(mat: np.ndarray) -> list[int]:
    """Exact nonzero Smith Normal Form invariant factors (d_1 | d_2 | ... | d_r) over Z.

    Uses Python arbitrary-precision integers (exact for small integer matrices).
    """
    a = [[int(x) for x in row] for row in np.asarray(mat, dtype=np.int64)]
    m = len(a)
    n = len(a[0]) if m else 0
    k = 0
    inv_factors: list[int] = []

    while k < m and k < n:
        # Find smallest nonzero absolute entry in submatrix [k:, k:]
        best_val = None
        best_pos = None
        for i in range(k, m):
            for j in range(k, n):
                v = abs(a[i][j])
                if v != 0 and (best_val is None or v < best_val):
                    best_val = v
                    best_pos = (i, j)
        if best_pos is None:
            break

        pi, pj = best_pos
        a[k], a[pi] = a[pi], a[k]
        for i in range(m):
            a[i][k], a[i][pj] = a[i][pj], a[i][k]
        if a[k][k] < 0:
            for j in range(k, n):
                a[k][j] = -a[k][j]

        # Eliminate row k and col k until all other entries in row/col k are 0 and pivot divides submatrix
        changed = True
        while changed:
            changed = False
            piv = a[k][k]
            for i in range(k + 1, m):
                if a[i][k] != 0:
                    q = a[i][k] // piv
                    for j in range(k, n):
                        a[i][j] -= q * a[k][j]
                    if a[i][k] != 0:
                        a[k], a[i] = a[i], a[k]
                        if a[k][k] < 0:
                            for j in range(k, n):
                                a[k][j] = -a[k][j]
                        changed = True
                        break
            if changed:
                continue
            piv = a[k][k]
            for j in range(k + 1, n):
                if a[k][j] != 0:
                    q = a[k][j] // piv
                    for i in range(k, m):
                        a[i][j] -= q * a[i][k]
                    if a[k][j] != 0:
                        for i in range(m):
                            a[i][k], a[i][j] = a[i][j], a[i][k]
                        if a[k][k] < 0:
                            for jj in range(k, n):
                                a[k][jj] = -a[k][jj]
                        changed = True
                        break
            if changed:
                continue
            # Ensure pivot divides every entry in submatrix [k+1:, k+1:]
            piv = a[k][k]
            for i in range(k + 1, m):
                for j in range(k + 1, n):
                    if a[i][j] % piv != 0:
                        for jj in range(k, n):
                            a[k][jj] += a[i][jj]
                        changed = True
                        break
                if changed:
                    break

        inv_factors.append(abs(a[k][k]))
        k += 1

    return inv_factors


def v2_valuation(n: int) -> int:
    """2-adic valuation v_2(n): largest k such that 2^k divides n."""
    if n == 0:
        return 999
    v = 0
    x = abs(n)
    while (x & 1) == 0:
        x >>= 1
        v += 1
    return v


def two_error_experiment(
    t_int: np.ndarray,
    *,
    eps_euclid: float = 0.05,
    power_k: int = 4,
    seed: int = 0,
) -> dict[str, object]:
    """Toy playground for ATG's dual-error perspective (Euclidean noise + 2^k-divisible error).

    Compares:
      - Exact integer tensor T_int (real singular values + exact Z/2^k Z invariant factors)
      - Euclidean-only perturbation T_int + E_euclid (||E_euclid||_F = eps_euclid)
      - Arithmetic-only perturbation T_int + 2^k * E_arith (same mod 2^k!)
      - Combined dual perturbation T_int + E_euclid + 2^k * E_arith
    """
    t0 = np.asarray(t_int, dtype=np.int64)
    rng = np.random.default_rng(seed)

    # Small Euclidean error scaled to exact Frobenius norm eps_euclid
    raw_e = rng.standard_normal(t0.shape)
    e_euclid = raw_e * (eps_euclid / max(1e-12, float(np.linalg.norm(raw_e))))

    # Large integer error divisible by 2^k
    mod = 1 << power_k
    e_arith_int = rng.integers(-2, 3, size=t0.shape, dtype=np.int64) * mod

    t_euclid = t0.astype(np.float64) + e_euclid
    t_arith = t0 + e_arith_int
    t_both = t_arith.astype(np.float64) + e_euclid

    # Mode-0 invariant factors over Z and rank surviving mod 2^k (factors with v_2(d) < k)
    u0_orig = mode_unfold(t0, 0)
    u0_arith = mode_unfold(t_arith, 0)
    snf_orig = smith_normal_form_diag(u0_orig)
    snf_arith = smith_normal_form_diag(u0_arith)
    rank_mod_2_orig = rank_mod_prime(u0_orig, p=2)
    rank_mod_2_arith = rank_mod_prime(u0_arith, p=2)
    surviving_mod_2k_orig = sum(1 for d in snf_orig if v2_valuation(d) < power_k)
    surviving_mod_2k_arith = sum(1 for d in snf_arith if v2_valuation(d) < power_k)

    sv_orig = flattening_spectra(t0.astype(np.float64))[0]
    sv_euclid = flattening_spectra(t_euclid)[0]
    sv_both = flattening_spectra(t_both)[0]

    return {
        "modulus": mod,
        "eps_euclid": eps_euclid,
        "sv_mode0_orig": np.round(sv_orig, 4).tolist(),
        "sv_mode0_euclid": np.round(sv_euclid, 4).tolist(),
        "sv_mode0_both": np.round(sv_both, 4).tolist(),
        "snf_orig": snf_orig,
        "snf_arith": snf_arith,
        "rank_mod2_orig": rank_mod_2_orig,
        "rank_mod2_arith": rank_mod_2_arith,
        "surviving_mod_2k_orig": surviving_mod_2k_orig,
        "surviving_mod_2k_arith": surviving_mod_2k_arith,
    }


def quantize_bf16_rtne(x: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even FP32 -> BF16 -> FP32 (pure NumPy, bit-exact)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u = arr.view(np.uint32).copy()
    is_nan = (u & 0x7FFFFFFF) > 0x7F800000
    lsb = (u >> 16) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    rounded = np.where(is_nan, u | np.uint32(0x00400000), rounded)
    out = (rounded & np.uint32(0xFFFF0000)).view(np.float32)
    return out


def quantize_bf16_sr(x: np.ndarray, *, seed: int = 0) -> np.ndarray:
    """Unbiased stochastic rounding FP32 -> BF16 -> FP32 (pure NumPy)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    rng = np.random.default_rng(seed)
    rand16 = rng.integers(0, 65536, size=u.shape, dtype=np.uint32)
    is_special = (u & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    added = u + rand16
    out_u = np.where(is_special, u, added) & np.uint32(0xFFFF0000)
    return out_u.view(np.float32)


def quantize_mxfp4_e2m1_block(x: np.ndarray, *, block_size: int = 32) -> np.ndarray:
    """Block-scaled dyadic MXFP4 (E8M0 power-of-two shared exponent + E2M1 values)."""
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    flat = arr.reshape(-1)
    pad = (-len(flat)) % block_size
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float32)])
    blocks = flat.reshape(-1, block_size)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    # Power-of-two (E8M0) shared scale s = 2^ceil(log2(amax / 6.0))
    safe_amax = np.where(amax > 0.0, amax, 1.0)
    exp = np.ceil(np.log2(safe_amax / 6.0))
    scale = np.where(amax > 0.0, np.exp2(exp), 1.0).astype(np.float32)
    scaled = blocks / scale
    # Nearest E2M1 level
    idx = np.argmin(np.abs(scaled[..., None] - E2M1_LEVELS[None, None, :]), axis=-1)
    deq = E2M1_LEVELS[idx] * scale
    out = deq.reshape(-1)[: arr.size].reshape(orig_shape)
    return out


def quantize_nf4_block(x: np.ndarray, *, block_size: int = 32) -> np.ndarray:
    """Block-scaled 4-bit NormalFloat (NF4) quantization -> dequantized FP32."""
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    flat = arr.reshape(-1)
    pad = (-len(flat)) % block_size
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float32)])
    blocks = flat.reshape(-1, block_size)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scale = np.where(amax > 0.0, amax, 1.0).astype(np.float32)
    scaled = np.clip(blocks / scale, -1.0, 1.0)
    idx = np.argmin(np.abs(scaled[..., None] - NF4_LEVELS[None, None, :]), axis=-1)
    deq = NF4_LEVELS[idx] * scale
    return deq.reshape(-1)[: arr.size].reshape(orig_shape)
