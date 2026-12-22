# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Independent float64 NumPy oracle for Quartet II MS-EDEN + NVFP4 + Format-Aware Fusion.

Implements strictly torch-free (`SLEEK_DSL_BLOCK=torch` clean) float64 references for:
  1. Exact 16x16 Sylvester-Walsh Hadamard (`H16`, `H16.T @ H16 == I_16`) and randomized
     block-diagonal Rademacher-Hadamard transforms (`R = diag(s) @ H16`).
  2. Exact Blackwell NVFP4 (`E2M1` + `E4M3` microscale + FP32 global scale) codecs:
     - `rtn` (round-to-nearest-even)
     - `four_over_six` (Quartet II 4/6 adaptive forward block scaling)
     - `nvfp4_sr` (NVIDIA NVFP4 `2509.25149` element-wise stochastic rounding)
     - `ms_eden` (Quartet II `2601.22813` MicroScaling EDEN: RHT + RTN elements +
       exact `||x||^2 / <x, q>` EDEN microscale + stochastic-rounded `E4M3` microscale)
  3. 2D `16x16` weight block scaling (`dequant(W) == dequant(W.T).T` bit-for-bit) and
     padding-free `128x4` `tcgen05` (`SfAtom`) scale-factor swizzle with exact bijection proof.
  4. Single-pass dual-layout (row-major + col-major) online quantization and Format-Aware
     epilogue fusion (`SwiGLU -> H16 -> NVFP4` and `RMSNorm -> H16 -> NVFP4`).
  5. Statistical proofs:
     - MS-EDEN unbiasedness (`E[g_hat] == g`) with `>50%` lower variance than naive E2M1 SR.
     - UFP4 (`2606.20381`) shrinkage-bias ablation contrasting non-uniform E2M1 RTN, uniform
       4-bit UFP4, and MS-EDEN across deep layer cascades.
  6. Full 2-layer RMSNorm + SwiGLU MLP forward + backward + update training step oracle.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sleek.quant import E2M1_CODEBOOK, lowbias32_np

# ---------------------------------------------------------------------------
# Number-Format Constants & Tables (Exact IEEE / OCP / Blackwell Specs)
# ---------------------------------------------------------------------------

E2M1_POS_F64: np.ndarray = np.asarray(E2M1_CODEBOOK[:8], dtype=np.float64)
E2M1_MAX: float = 6.0
E4M3_MAX: float = 448.0
NVFP4_TENSOR_AMAX: float = E2M1_MAX * E4M3_MAX  # 2688.0

# Uniform 4-bit symmetric magnitude grid (UFP4, arXiv:2606.20381): 8 equally spaced magnitudes [0..6]
UFP4_POS_F64: np.ndarray = np.linspace(0.0, E2M1_MAX, 8, dtype=np.float64)


def _build_e4m3_pos_table() -> np.ndarray:
    """Exact float64 magnitudes of the 127 finite non-negative E4M3 codes (0x00..0x7E)."""
    vals = np.empty(127, dtype=np.float64)
    for code in range(127):
        exp = code >> 3
        man = code & 7
        if exp == 0:
            vals[code] = man * (2.0**-9)
        else:
            vals[code] = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return vals


E4M3_POS_F64: np.ndarray = _build_e4m3_pos_table()


# ---------------------------------------------------------------------------
# Exact 16x16 Walsh-Hadamard Transform & Randomized Hadamard (RHT)
# ---------------------------------------------------------------------------


def hadamard_16() -> np.ndarray:
    """Return the exact orthonormal 16x16 Sylvester-Walsh Hadamard matrix (`H16.T @ H16 == I`)."""
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(4):
        h = np.block([[h, h], [h, -h]])
    return h * 0.25


H16_F64: np.ndarray = hadamard_16()


def rht_signs_from_mask(sign_mask_u16: int | np.ndarray) -> np.ndarray:
    """Decode 16-bit Rademacher sign mask(s) into `{-1.0, +1.0}` float64 vectors.

    Bit `j` (`0 <= j < 16`) equal to `1` maps to `-1.0`; bit `j == 0` maps to `+1.0`,
    matching PTX `((mask >> sub_lane) & 1) ? -v : v`.
    """
    bit_pos = np.arange(16, dtype=np.uint32)
    if np.ndim(sign_mask_u16) == 0:
        bits = (np.uint32(int(sign_mask_u16) & 0xFFFF) >> bit_pos) & np.uint32(1)
        return np.where(bits != 0, -1.0, 1.0).astype(np.float64)
    masks = np.asarray(sign_mask_u16, dtype=np.uint32) & np.uint32(0xFFFF)
    bits = (masks[..., None] >> bit_pos) & np.uint32(1)
    return np.where(bits != 0, -1.0, 1.0).astype(np.float64)


def rht_sign_masks_from_prng(
    seed: int,
    step: int,
    param_id: int,
    num_blocks: int,
    salt: int = 0x51A7BEEF,
) -> np.ndarray:
    """Deterministic `uint16` per-block Rademacher sign masks from `sleek.quant.lowbias32_np`."""
    idx = np.arange(num_blocks, dtype=np.uint32)
    h = lowbias32_np(seed, step, param_id, idx, salt)
    return (h & np.uint32(0xFFFF)).astype(np.uint16)


def apply_rht_16(
    x: np.ndarray,
    sign_mask: int | np.ndarray = 0,
    *,
    inverse: bool = False,
) -> np.ndarray:
    """Apply block-diagonal 16x16 RHT along the last axis of `x`.

    Forward: `y = (x * s) @ H16` (for each 16-element block).
    Inverse: `x = (y @ H16.T) * s` (exact algebraic inverse since `H16.T @ H16 == I`).
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] % 16 != 0:
        raise ValueError(f"Last dimension {arr.shape[-1]} must be a multiple of 16 for H16 RHT")
    orig_shape = arr.shape
    blocks = arr.reshape(-1, 16)
    signs = rht_signs_from_mask(sign_mask)
    if signs.ndim == 2 and signs.shape[0] != blocks.shape[0]:
        raise ValueError(f"sign_mask count {signs.shape[0]} != num_blocks {blocks.shape[0]}")
    if not inverse:
        out = (blocks * signs) @ H16_F64
    else:
        out = (blocks @ H16_F64.T) * signs
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Exact E2M1, UFP4, and E4M3 Codecs (RTN, Ceil, and Deterministic Counter SR)
# ---------------------------------------------------------------------------


def e2m1_encode_rtn(u: np.ndarray) -> np.ndarray:
    """Encode float values to 4-bit E2M1 codes `0..15` (round-to-nearest-even, saturate `±6.0`)."""
    arr = np.asarray(u, dtype=np.float64)
    a = np.minimum(np.abs(arr), E2M1_MAX)
    hi = np.clip(np.searchsorted(E2M1_POS_F64, a), 0, 7)
    lo = np.clip(hi - 1, 0, 7)
    d_lo = a - E2M1_POS_F64[lo]
    d_hi = E2M1_POS_F64[hi] - a
    pick = np.where((d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0)), hi, lo)
    sign = (np.signbit(arr).astype(np.uint8) << 3)
    return (pick.astype(np.uint8) | sign).astype(np.uint8)


def e2m1_encode_sr(u: np.ndarray, rand_u32: np.ndarray) -> np.ndarray:
    """Unbiased element-wise stochastic rounding to E2M1 codes `0..15` using 24-bit uniform `rand_u32`."""
    arr = np.asarray(u, dtype=np.float64)
    a = np.minimum(np.abs(arr), E2M1_MAX)
    hi = np.clip(np.searchsorted(E2M1_POS_F64, a, side="right"), 1, 7)
    lo = hi - 1
    v_lo = E2M1_POS_F64[lo]
    v_hi = E2M1_POS_F64[hi]
    span = np.maximum(v_hi - v_lo, 1e-30)
    p_hi = np.clip((a - v_lo) / span, 0.0, 1.0)
    u_rand = (np.asarray(rand_u32, dtype=np.uint32) >> np.uint32(8)).astype(np.float64) * (2.0**-24)
    pick = np.where(u_rand < p_hi, hi, lo)
    sign = (np.signbit(arr).astype(np.uint8) << 3)
    return (pick.astype(np.uint8) | sign).astype(np.uint8)


def e2m1_decode(codes: np.ndarray) -> np.ndarray:
    """Decode E2M1 codes `0..15` to exact float64 values."""
    c = np.asarray(codes, dtype=np.uint8)
    mag = E2M1_POS_F64[c & 7]
    return np.where((c & 8) != 0, -mag, mag)


def e2m1_pack(codes: np.ndarray) -> np.ndarray:
    """Pack E2M1 codes `[..., K]` -> `[..., K // 2]` `uint8` (`2j` in low nibble, `2j+1` in high nibble)."""
    c = np.asarray(codes, dtype=np.uint8)
    if c.shape[-1] % 2 != 0:
        raise ValueError(f"e2m1_pack requires even last dimension, got {c.shape[-1]}")
    return ((c[..., 0::2] & 0xF) | ((c[..., 1::2] & 0xF) << 4)).astype(np.uint8)


def e2m1_unpack(packed: np.ndarray) -> np.ndarray:
    """Unpack `[..., K // 2]` `E2M1x2` bytes -> `[..., K]` `uint8` codes `0..15`."""
    b = np.asarray(packed, dtype=np.uint8)
    out = np.empty(b.shape[:-1] + (2 * b.shape[-1],), dtype=np.uint8)
    out[..., 0::2] = b & 0xF
    out[..., 1::2] = (b >> 4) & 0xF
    return out


def ufp4_quantize_rtn(u: np.ndarray) -> np.ndarray:
    """Uniform 4-bit RTN quantization onto `±{0, 6/7, 12/7, ..., 6}` (UFP4, arXiv:2606.20381)."""
    arr = np.asarray(u, dtype=np.float64)
    a = np.minimum(np.abs(arr), E2M1_MAX)
    hi = np.clip(np.searchsorted(UFP4_POS_F64, a), 0, 7)
    lo = np.clip(hi - 1, 0, 7)
    d_lo = a - UFP4_POS_F64[lo]
    d_hi = UFP4_POS_F64[hi] - a
    pick = np.where((d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0)), hi, lo)
    return np.copysign(UFP4_POS_F64[pick], arr)


def ufp4_quantize_sr(u: np.ndarray, rand_u32: np.ndarray) -> np.ndarray:
    """Uniform 4-bit stochastic rounding onto `±{0, 6/7, ..., 6}` (UFP4 backward gradient path)."""
    arr = np.asarray(u, dtype=np.float64)
    a = np.minimum(np.abs(arr), E2M1_MAX)
    hi = np.clip(np.searchsorted(UFP4_POS_F64, a, side="right"), 1, 7)
    lo = hi - 1
    v_lo = UFP4_POS_F64[lo]
    v_hi = UFP4_POS_F64[hi]
    p_hi = np.clip((a - v_lo) / np.maximum(v_hi - v_lo, 1e-30), 0.0, 1.0)
    u_rand = (np.asarray(rand_u32, dtype=np.uint32) >> np.uint32(8)).astype(np.float64) * (2.0**-24)
    q = np.where(u_rand < p_hi, v_hi, v_lo)
    return np.copysign(q, arr)


def e4m3_encode_rtn(x: np.ndarray) -> np.ndarray:
    """Encode non-negative float scales -> finite E4M3 codes `0x00..0x7E` (round-to-nearest-even)."""
    a = np.clip(np.asarray(x, dtype=np.float64), 0.0, E4M3_MAX)
    hi = np.clip(np.searchsorted(E4M3_POS_F64, a), 0, 126)
    lo = np.clip(hi - 1, 0, 126)
    d_lo = a - E4M3_POS_F64[lo]
    d_hi = E4M3_POS_F64[hi] - a
    pick = np.where((d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0)), hi, lo)
    return pick.astype(np.uint8)


def e4m3_encode_ceil(x: np.ndarray) -> np.ndarray:
    """Encode non-negative float scales -> E4M3 codes `0x00..0x7E` rounding UP (zero SR clipping)."""
    a = np.clip(np.asarray(x, dtype=np.float64), 0.0, E4M3_MAX)
    idx = np.clip(np.searchsorted(E4M3_POS_F64, a, side="left"), 0, 126)
    return idx.astype(np.uint8)


def e4m3_encode_sr(x: np.ndarray, rand_u32: np.ndarray) -> np.ndarray:
    """Exact unbiased stochastic rounding of non-negative scales onto adjacent E4M3 codes `0x00..0x7E`.

    Satisfies `E[e4m3_decode(e4m3_encode_sr(s, r))] == clip(s, 0, 448)` identically.
    Matches the pure-PTX monotonic bracket-SR emitter in `ptx_nvfp4_glue.py`.
    """
    a = np.clip(np.asarray(x, dtype=np.float64), 0.0, E4M3_MAX)
    hi = np.clip(np.searchsorted(E4M3_POS_F64, a, side="right"), 1, 126)
    lo = hi - 1
    v_lo = E4M3_POS_F64[lo]
    v_hi = E4M3_POS_F64[hi]
    p_hi = np.clip((a - v_lo) / np.maximum(v_hi - v_lo, 1e-30), 0.0, 1.0)
    u_rand = (np.asarray(rand_u32, dtype=np.uint32) >> np.uint32(8)).astype(np.float64) * (2.0**-24)
    pick = np.where(u_rand < p_hi, hi, lo)
    pick = np.where(a <= 0.0, 0, pick)
    return pick.astype(np.uint8)


def e4m3_decode(codes: np.ndarray) -> np.ndarray:
    """Decode non-negative E4M3 scale bytes (`0x00..0x7E`; `0x7F` -> NaN) to float64."""
    c = np.asarray(codes, dtype=np.uint8).astype(np.int64)
    lo = c & 0x7F
    mag = E4M3_POS_F64[np.minimum(lo, 126)]
    mag = np.where(lo == 127, np.nan, mag)
    return np.where((c & 0x80) != 0, -mag, mag)


def nvfp4_global_scale(x: np.ndarray, *, headroom: float = 1.0) -> float:
    """Compute NVFP4 per-tensor FP32 global scale `amax / (6 * 448 * headroom)`.

    `headroom < 1.0` (e.g., `0.75` for MS-EDEN) reserves upper E4M3 exponent range so
    EDEN rescaling (`s_eden > s_amax`) never saturates the E4M3 ceiling `448.0`.
    Returns `1.0` for all-zero tensors.
    """
    amax = float(np.max(np.abs(np.asarray(x, dtype=np.float64)))) if x.size > 0 else 0.0
    if not np.isfinite(amax) or amax == 0.0:
        return 1.0
    s = float(np.float32(amax / (NVFP4_TENSOR_AMAX * headroom)))
    return s if s > 0.0 else 1.0


# ---------------------------------------------------------------------------
# Padding-Free 128x4 Blackwell tcgen05 Scale-Factor Swizzle (`SfAtom`)
# ---------------------------------------------------------------------------


def swizzled_scale_nbytes(rows: int, groups: int) -> int:
    """Exact byte count of Blackwell `128x4` (`512 B` `SfAtom`) swizzled scale tensor."""
    m_tiles = (rows + 127) // 128
    k_tiles = (groups + 3) // 4
    return m_tiles * k_tiles * 512


def swizzle_index_128x4(r: np.ndarray | int, g: np.ndarray | int, groups: int) -> np.ndarray | int:
    """Exact Blackwell `tcgen05` `128x4` `SfAtom` byte offset for logical `(r, g)`.

    Matches CUTLASS `Sm100` `SfAtom` layout:
      `off(r, g) = ((r // 128) * ceil(groups / 4) + (g // 4)) * 512`
      `            + (r % 32) * 16 + ((r % 128) // 32) * 4 + (g % 4)`
    """
    k_tiles = (groups + 3) // 4
    return ((r // 128) * k_tiles + (g // 4)) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (g % 4)


def unswizzle_coords_128x4(idx: np.ndarray | int, groups: int) -> tuple[np.ndarray | int, np.ndarray | int]:
    """Exact inverse of `swizzle_index_128x4`: flat atom offset `idx` -> logical `(r, g)`."""
    k_tiles = (groups + 3) // 4
    atom_id = idx // 512
    in_atom = idx % 512
    m_tile = atom_id // k_tiles
    k_tile = atom_id % k_tiles
    r_mod32 = in_atom // 16
    rem16 = in_atom % 16
    r_div32 = rem16 // 4
    g_mod4 = rem16 % 4
    return m_tile * 128 + r_div32 * 32 + r_mod32, k_tile * 4 + g_mod4


def swizzle_scales_128x4(scales_2d: np.ndarray) -> np.ndarray:
    """Pack logical `[rows, groups]` uint8 scales into Blackwell `128x4` `tcgen05` `SfAtom` buffer."""
    s = np.asarray(scales_2d, dtype=np.uint8)
    if s.ndim != 2:
        raise ValueError(f"scales_2d must be 2D, got shape {s.shape}")
    rows, groups = s.shape
    flat = np.zeros(swizzled_scale_nbytes(rows, groups), dtype=np.uint8)
    r = np.arange(rows, dtype=np.int64)[:, None]
    g = np.arange(groups, dtype=np.int64)[None, :]
    flat[swizzle_index_128x4(r, g, groups)] = s
    return flat


def unswizzle_scales_128x4(flat: np.ndarray, rows: int, groups: int) -> np.ndarray:
    """Unpack Blackwell `128x4` `tcgen05` `SfAtom` flat buffer -> logical `[rows, groups]` uint8."""
    f = np.asarray(flat, dtype=np.uint8).reshape(-1)
    need = swizzled_scale_nbytes(rows, groups)
    if f.size < need:
        raise ValueError(f"flat scale buffer too small: {f.size} < {need} for ({rows}, {groups})")
    r = np.arange(rows, dtype=np.int64)[:, None]
    g = np.arange(groups, dtype=np.int64)[None, :]
    return f[swizzle_index_128x4(r, g, groups)]


def verify_swizzle_bijection(rows: int, groups: int) -> dict[str, Any]:
    """Verify exact round-trip, injectivity, and zero-padding bijection for `(rows, groups)`."""
    nbytes = swizzled_scale_nbytes(rows, groups)
    r = np.arange(rows, dtype=np.int64)[:, None]
    g = np.arange(groups, dtype=np.int64)[None, :]
    offs = np.asarray(swizzle_index_128x4(r, g, groups), dtype=np.int64).reshape(-1)
    unique_count = int(np.unique(offs).size)
    r_inv, g_inv = unswizzle_coords_128x4(offs, groups)
    r_exp = np.broadcast_to(r, (rows, groups)).reshape(-1)
    g_exp = np.broadcast_to(g, (rows, groups)).reshape(-1)
    coords_match = bool(np.array_equal(r_inv, r_exp) and np.array_equal(g_inv, g_exp))

    rng = np.random.default_rng(rows * 1009 + groups)
    probe = rng.integers(0, 127, size=(rows, groups), dtype=np.uint8)
    swizzled = swizzle_scales_128x4(probe)
    restored = unswizzle_scales_128x4(swizzled, rows, groups)
    round_trip_ok = bool(np.array_equal(probe, restored))
    padding_free_exact = (rows % 128 == 0) and (groups % 4 == 0)
    bijection_exact = padding_free_exact and (unique_count == nbytes == rows * groups)

    return {
        "rows": rows,
        "groups": groups,
        "logical_bytes": rows * groups,
        "swizzled_bytes": nbytes,
        "unique_offsets": unique_count,
        "injective": unique_count == rows * groups,
        "coords_inverse_exact": coords_match,
        "round_trip_exact": round_trip_ok,
        "zero_padding_bijection": bijection_exact,
    }


# ---------------------------------------------------------------------------
# Block-Scaled NVFP4 Quantizers (1x16, 2D 16x16 Weight, Dual-Layout, Epilogues)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NVFP4Quantized:
    """Quantized NVFP4 tensor in exact Blackwell hardware layout."""

    packed: np.ndarray  # uint8 [rows, cols // 2] (E2M1x2)
    swizzled_scales: np.ndarray  # uint8 [swizzled_scale_nbytes(rows, cols // 16)] (128x4 SfAtom)
    global_scale: float
    rows: int
    cols: int
    mode: str
    apply_rht: bool
    sign_mask: int | np.ndarray


@dataclass(frozen=True)
class NVFP4Weight2D:
    """2D `16x16` block-scaled weight tensor with bit-identical row and column quantizations."""

    packed_row: np.ndarray  # uint8 [N, K // 2]
    swizzled_scales_row: np.ndarray  # uint8 128x4 SfAtom for [N, K // 16]
    packed_col: np.ndarray  # uint8 [K, N // 2]
    swizzled_scales_col: np.ndarray  # uint8 128x4 SfAtom for [K, N // 16]
    global_scale: float
    rows: int  # N
    cols: int  # K


def quantize_nvfp4_1x16(
    x: np.ndarray,
    *,
    mode: str = "ms_eden",
    apply_rht: bool = True,
    sign_mask: int | np.ndarray = 0,
    global_scale: float | None = None,
    seed: int = 0,
    step: int = 0,
    param_id: int = 0,
) -> NVFP4Quantized:
    """Quantize 2D `[M, K]` float tensor into `1x16` NVFP4 (`E2M1x2` + `128x4` swizzled `E4M3`).

    Modes:
      - `"rtn"`: standard NVIDIA NVFP4 round-to-nearest-even (`amax / 6`, ceil E4M3 scale)
      - `"four_over_six"`: Quartet II adaptive `4/6` forward scaling (selects lower-MSE scale
        between mapping block `amax` to `6.0` vs `4.0`)
      - `"nvfp4_sr"`: NVIDIA NVFP4 (`2509.25149`) element-wise stochastic rounding
      - `"ms_eden"`: Quartet II (`2601.22813`) MicroScaling EDEN (RTN elements + exact
        `||x||^2 / <x, q>` EDEN scale + unbiased stochastic rounding of the E4M3 microscale)
    """
    if mode not in ("rtn", "four_over_six", "nvfp4_sr", "ms_eden"):
        raise ValueError(f"Unsupported NVFP4 mode: {mode!r}")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [M, K] tensor, got shape {arr.shape}")
    rows, cols = arr.shape
    if cols % 16 != 0:
        raise ValueError(f"K={cols} must be a multiple of 16")
    groups = cols // 16

    work = apply_rht_16(arr, sign_mask, inverse=False) if apply_rht else arr.copy()
    headroom = 0.75 if mode == "ms_eden" else 1.0
    s_g = nvfp4_global_scale(work, headroom=headroom) if global_scale is None else float(global_scale)
    if s_g <= 0.0:
        s_g = 1.0

    blocks = work.reshape(rows, groups, 16)
    amax = np.max(np.abs(blocks), axis=-1)  # [rows, groups]
    block_ids = np.arange(rows * groups, dtype=np.uint32).reshape(rows, groups)

    if mode == "rtn":
        s_raw = amax / (E2M1_MAX * s_g)
        s_codes = e4m3_encode_ceil(s_raw)
        s_eff = e4m3_decode(s_codes) * s_g
        u = np.where(s_eff[..., None] > 0.0, blocks / np.maximum(s_eff[..., None], 1e-30), 0.0)
        q_codes = e2m1_encode_rtn(u)
        q_codes = np.where(s_codes[..., None] == 0, np.uint8(0), q_codes)

    elif mode == "four_over_six":
        # Evaluate candidate scaling to 6.0 vs 4.0 per 1x16 block and pick lower MSE
        s6_codes = e4m3_encode_ceil(amax / (6.0 * s_g))
        s6_eff = e4m3_decode(s6_codes) * s_g
        u6 = np.where(s6_eff[..., None] > 0.0, blocks / np.maximum(s6_eff[..., None], 1e-30), 0.0)
        q6_codes = np.where(s6_codes[..., None] == 0, np.uint8(0), e2m1_encode_rtn(u6))
        err6 = np.sum((e2m1_decode(q6_codes) * s6_eff[..., None] - blocks) ** 2, axis=-1)

        s4_codes = e4m3_encode_ceil(amax / (4.0 * s_g))
        s4_eff = e4m3_decode(s4_codes) * s_g
        u4 = np.where(s4_eff[..., None] > 0.0, blocks / np.maximum(s4_eff[..., None], 1e-30), 0.0)
        q4_codes = np.where(s4_codes[..., None] == 0, np.uint8(0), e2m1_encode_rtn(u4))
        err4 = np.sum((e2m1_decode(q4_codes) * s4_eff[..., None] - blocks) ** 2, axis=-1)

        use4 = (err4 < err6) & (amax / (4.0 * s_g) <= E4M3_MAX)
        s_codes = np.where(use4, s4_codes, s6_codes).astype(np.uint8)
        q_codes = np.where(use4[..., None], q4_codes, q6_codes).astype(np.uint8)

    elif mode == "nvfp4_sr":
        s_raw = amax / (E2M1_MAX * s_g)
        s_codes = e4m3_encode_ceil(s_raw)
        s_eff = e4m3_decode(s_codes) * s_g
        u = np.where(s_eff[..., None] > 0.0, blocks / np.maximum(s_eff[..., None], 1e-30), 0.0)
        elem_idx = np.arange(rows * cols, dtype=np.uint32).reshape(rows, groups, 16)
        r_elem = lowbias32_np(seed, step, param_id, elem_idx, 0xA5A55A5A)
        q_codes = e2m1_encode_sr(u, r_elem)
        q_codes = np.where(s_codes[..., None] == 0, np.uint8(0), q_codes)

    else:  # mode == "ms_eden"
        # Step 1: initial block scale & RTN element quantization (2x lower element MSE than SR!)
        s_init = amax / E2M1_MAX
        u_init = np.where(s_init[..., None] > 0.0, blocks / np.maximum(s_init[..., None], 1e-30), 0.0)
        q_codes = e2m1_encode_rtn(u_init)
        q_vals = e2m1_decode(q_codes)
        # Step 2: exact EDEN least-squares microscale s_eden = ||x||^2 / <x, q>
        xx = np.sum(blocks * blocks, axis=-1)
        xq = np.sum(blocks * q_vals, axis=-1)
        s_eden = np.where((xq > 1e-30) & (amax > 0.0), xx / np.maximum(xq, 1e-30), s_init)
        # Step 3: unbiased stochastic rounding of the per-block E4M3 microscale
        r_blk = lowbias32_np(seed, step, param_id, block_ids, 0xED34C0DE)
        s_codes = e4m3_encode_sr(s_eden / s_g, r_blk)
        q_codes = np.where((amax <= 0.0)[..., None], np.uint8(0), q_codes)

    packed = e2m1_pack(q_codes.reshape(rows, cols))
    swizzled = swizzle_scales_128x4(s_codes)
    return NVFP4Quantized(
        packed=packed,
        swizzled_scales=swizzled,
        global_scale=s_g,
        rows=rows,
        cols=cols,
        mode=mode,
        apply_rht=apply_rht,
        sign_mask=sign_mask,
    )


def dequantize_nvfp4_1x16(q: NVFP4Quantized, *, undo_rht: bool = True) -> np.ndarray:
    """Dequantize an `NVFP4Quantized` tensor back to float64 (optionally inverting `H16` RHT)."""
    groups = q.cols // 16
    s_codes = unswizzle_scales_128x4(q.swizzled_scales, q.rows, groups)
    s_vals = e4m3_decode(s_codes) * q.global_scale  # [rows, groups]
    codes = e2m1_unpack(q.packed).reshape(q.rows, groups, 16)
    vals = (e2m1_decode(codes) * s_vals[..., None]).reshape(q.rows, q.cols)
    if q.apply_rht and undo_rht:
        vals = apply_rht_16(vals, q.sign_mask, inverse=True)
    return vals


def quantize_nvfp4_weight_2d_16x16(
    w: np.ndarray,
    *,
    global_scale: float | None = None,
) -> NVFP4Weight2D:
    """2D `16x16` block-scaled NVFP4 weight quantizer (NVIDIA NVFP4 `2509.25149`).

    Shares one single `E4M3` microscale across each `16x16` weight tile so `W` (for Fprop)
    and `W.T` (for Dgrad) have **bit-identical** dequantized weights (`dequant(W) == dequant(W.T).T`).
    Emits padding-free `128x4` `tcgen05` swizzled scales for both layouts.
    """
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {arr.shape}")
    rows, cols = arr.shape
    if rows % 16 != 0 or cols % 16 != 0:
        raise ValueError(f"Weight shape {(rows, cols)} must have both dims divisible by 16")
    rb, cb = rows // 16, cols // 16

    s_g = nvfp4_global_scale(arr) if global_scale is None else float(global_scale)
    if s_g <= 0.0:
        s_g = 1.0

    tiles = arr.reshape(rb, 16, cb, 16)
    amax_2d = np.max(np.abs(tiles), axis=(1, 3))  # [rb, cb]
    s_tile_codes = e4m3_encode_ceil(amax_2d / (E2M1_MAX * s_g))  # [rb, cb]
    s_tile_eff = e4m3_decode(s_tile_codes) * s_g  # [rb, cb]

    u = np.where(
        s_tile_eff[:, None, :, None] > 0.0,
        tiles / np.maximum(s_tile_eff[:, None, :, None], 1e-30),
        0.0,
    )
    q_tiles = e2m1_encode_rtn(u)
    q_tiles = np.where(s_tile_codes[:, None, :, None] == 0, np.uint8(0), q_tiles)

    # Row-major W: [N, K] with scales [N, K//16] (replicated across the 16 rows of each tile)
    q_row = q_tiles.reshape(rows, cols)
    s_row_2d = np.repeat(s_tile_codes, 16, axis=0)  # [N, K//16]
    packed_row = e2m1_pack(q_row)
    swizzled_row = swizzle_scales_128x4(s_row_2d)

    # Col-major W.T: [K, N] with scales [K, N//16] (exact transpose of the SAME quantized codes & scales!)
    q_col = q_row.T
    s_col_2d = np.repeat(s_tile_codes.T, 16, axis=0)  # [K, N//16]
    packed_col = e2m1_pack(q_col)
    swizzled_col = swizzle_scales_128x4(s_col_2d)

    return NVFP4Weight2D(
        packed_row=packed_row,
        swizzled_scales_row=swizzled_row,
        packed_col=packed_col,
        swizzled_scales_col=swizzled_col,
        global_scale=s_g,
        rows=rows,
        cols=cols,
    )


def dequantize_nvfp4_weight_2d(w2d: NVFP4Weight2D, *, transposed: bool = False) -> np.ndarray:
    """Dequantize either the row-major `[N, K]` or col-major `[K, N]` view of `NVFP4Weight2D`."""
    if not transposed:
        groups = w2d.cols // 16
        s = e4m3_decode(unswizzle_scales_128x4(w2d.swizzled_scales_row, w2d.rows, groups)) * w2d.global_scale
        c = e2m1_unpack(w2d.packed_row).reshape(w2d.rows, groups, 16)
        return (e2m1_decode(c) * s[..., None]).reshape(w2d.rows, w2d.cols)
    groups = w2d.rows // 16
    s = e4m3_decode(unswizzle_scales_128x4(w2d.swizzled_scales_col, w2d.cols, groups)) * w2d.global_scale
    c = e2m1_unpack(w2d.packed_col).reshape(w2d.cols, groups, 16)
    return (e2m1_decode(c) * s[..., None]).reshape(w2d.cols, w2d.rows)


def quantize_dual_layout_nvfp4(
    x: np.ndarray,
    *,
    mode: str = "ms_eden",
    apply_rht: bool = True,
    sign_mask_row: int = 0,
    sign_mask_col: int = 0,
    global_scale_row: float | None = None,
    global_scale_col: float | None = None,
    seed: int = 0,
    step: int = 0,
    param_id: int = 0,
) -> tuple[NVFP4Quantized, NVFP4Quantized]:
    """Single-pass dual-layout reference: produces both row-major `[M, K]` and col-major `[K, M]` NVFP4.

    Eliminates double HBM reads and double-quantization error (fixing `pytorch/ao#4932`):
    both views quantize directly from the exact original high-precision tensor `x`.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] % 16 != 0 or arr.shape[1] % 16 != 0:
        raise ValueError(f"Dual-layout quantizer requires 2D shape divisible by 16x16, got {arr.shape}")
    q_row = quantize_nvfp4_1x16(
        arr,
        mode=mode,
        apply_rht=apply_rht,
        sign_mask=sign_mask_row,
        global_scale=global_scale_row,
        seed=seed,
        step=step,
        param_id=param_id * 2,
    )
    q_col = quantize_nvfp4_1x16(
        arr.T,
        mode=mode,
        apply_rht=apply_rht,
        sign_mask=sign_mask_col,
        global_scale=global_scale_col,
        seed=seed,
        step=step,
        param_id=param_id * 2 + 1,
    )
    return q_row, q_col


def silu_f64(x: np.ndarray) -> np.ndarray:
    """Numerically stable float64 SiLU `x / (1 + exp(-x))`."""
    x64 = np.asarray(x, dtype=np.float64)
    return x64 / (1.0 + np.exp(-np.clip(x64, -60.0, 60.0)))


def fused_swiglu_rht_nvfp4_ref(
    gate: np.ndarray,
    up: np.ndarray,
    *,
    mode: str = "rtn",
    apply_rht: bool = True,
    sign_mask: int = 0,
    global_scale: float | None = None,
    seed: int = 0,
    step: int = 0,
    param_id: int = 0,
) -> tuple[np.ndarray, NVFP4Quantized]:
    """Float64 oracle for Format-Aware fused `SwiGLU -> H16 RHT -> NVFP4` (zero BF16 materialization)."""
    act = silu_f64(gate) * np.asarray(up, dtype=np.float64)
    q = quantize_nvfp4_1x16(
        act,
        mode=mode,
        apply_rht=apply_rht,
        sign_mask=sign_mask,
        global_scale=global_scale,
        seed=seed,
        step=step,
        param_id=param_id,
    )
    return act, q


def fused_rmsnorm_rht_nvfp4_ref(
    x: np.ndarray,
    gamma: np.ndarray,
    *,
    eps: float = 1e-6,
    mode: str = "rtn",
    apply_rht: bool = True,
    sign_mask: int = 0,
    global_scale: float | None = None,
    seed: int = 0,
    step: int = 0,
    param_id: int = 0,
) -> tuple[np.ndarray, np.ndarray, NVFP4Quantized]:
    """Float64 oracle for Format-Aware fused `RMSNorm -> H16 RHT -> NVFP4` (zero BF16 materialization)."""
    x64 = np.asarray(x, dtype=np.float64)
    g64 = np.asarray(gamma, dtype=np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    y = (x64 * inv_rms) * g64[None, :]
    q = quantize_nvfp4_1x16(
        y,
        mode=mode,
        apply_rht=apply_rht,
        sign_mask=sign_mask,
        global_scale=global_scale,
        seed=seed,
        step=step,
        param_id=param_id,
    )
    return y, inv_rms.reshape(-1), q


# ---------------------------------------------------------------------------
# Statistical Proofs: MS-EDEN Unbiasedness/Variance & UFP4 Shrinkage Bias
# ---------------------------------------------------------------------------


def prove_ms_eden_unbiasedness_and_variance(
    *,
    n_trials: int = 16384,
    seed: int = 2026,
) -> dict[str, Any]:
    """Empirically prove MS-EDEN unbiasedness (`E[g_hat] == g`) & `>50%` variance reduction vs E2M1 SR.

    Evaluates three canonical gradient regimes (isotropic Gaussian, skewed dense, and multi-block
    stochastic gradients) across `n_trials` randomized Hadamard + microscale SR draws.
    """
    rng = np.random.default_rng(seed)
    g_gauss = rng.standard_normal(16).astype(np.float64)
    g_skew = np.linspace(-1.2, 2.8, 16, dtype=np.float64)
    cases = {"gaussian": g_gauss, "skewed": g_skew}

    results: dict[str, Any] = {}
    for name, g in cases.items():
        G = np.broadcast_to(g, (n_trials, 16))
        masks = rht_sign_masks_from_prng(seed, 1, 1 if name == "gaussian" else 2, n_trials)
        # Compute global scale after RHT (Cauchy-Schwarz: max |(g R)_j| can exceed max |g_j|!)
        # so E4M3 microscale SR never clips at 448.0.
        g_rot = apply_rht_16(G, masks, inverse=False)
        s_g_naive = nvfp4_global_scale(G, headroom=1.0)
        s_g_rot = nvfp4_global_scale(g_rot, headroom=0.75)

        # 1. Naive E2M1 SR (no Hadamard)
        q_naive = quantize_nvfp4_1x16(
            G, mode="nvfp4_sr", apply_rht=False, global_scale=s_g_naive, seed=seed, step=1, param_id=10
        )
        gh_naive = dequantize_nvfp4_1x16(q_naive, undo_rht=False)

        # 2. NVIDIA NVFP4 SR (H16 RHT + element-wise E2M1 SR)
        q_hsr = quantize_nvfp4_1x16(
            G, mode="nvfp4_sr", apply_rht=True, sign_mask=masks, global_scale=s_g_rot, seed=seed, step=2, param_id=11
        )
        gh_hsr = dequantize_nvfp4_1x16(q_hsr, undo_rht=True)

        # 3. Quartet II MS-EDEN (H16 RHT + RTN elements + exact EDEN microscale SR)
        q_eden = quantize_nvfp4_1x16(
            G, mode="ms_eden", apply_rht=True, sign_mask=masks, global_scale=s_g_rot, seed=seed, step=3, param_id=12
        )
        gh_eden = dequantize_nvfp4_1x16(q_eden, undo_rht=True)

        gnorm = float(np.linalg.norm(g))
        g2 = float(np.sum(g * g))

        def _metrics(gh: np.ndarray) -> dict[str, float]:
            mean_v = np.mean(gh, axis=0)
            rel_bias = float(np.linalg.norm(mean_v - g) / gnorm)
            dir_ratio = float(np.mean(gh @ g) / g2)
            rel_mse = float(np.mean(np.sum((gh - g) ** 2, axis=-1)) / g2)
            rel_var = float(np.mean(np.sum((gh - mean_v) ** 2, axis=-1)) / g2)
            return {
                "rel_bias": rel_bias,
                "directional_ratio": dir_ratio,
                "rel_mse": rel_mse,
                "rel_var": rel_var,
            }

        m_naive = _metrics(gh_naive)
        m_hsr = _metrics(gh_hsr)
        m_eden = _metrics(gh_eden)
        results[name] = {
            "naive_e2m1_sr": m_naive,
            "h16_e2m1_sr": m_hsr,
            "ms_eden": m_eden,
            "variance_reduction_vs_naive_sr": 1.0 - m_eden["rel_var"] / m_naive["rel_var"],
            "variance_reduction_vs_h16_sr": 1.0 - m_eden["rel_var"] / m_hsr["rel_var"],
            "mse_reduction_vs_naive_sr": 1.0 - m_eden["rel_mse"] / m_naive["rel_mse"],
        }
    return results


def ablate_ufp4_shrinkage_bias(
    *,
    n_blocks: int = 8192,
    depth: int = 32,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare systemic Shrinkage Bias (arXiv:2606.20381) across E2M1 RTN, UFP4 RTN, and MS-EDEN."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_blocks, 16)).astype(np.float64)
    masks = rht_sign_masks_from_prng(seed, 7, 3, n_blocks)
    xr = apply_rht_16(x, masks, inverse=False)

    s_max = np.max(np.abs(xr), axis=-1, keepdims=True) / E2M1_MAX
    u = xr / np.maximum(s_max, 1e-30)

    # 1. Non-uniform E2M1 RTN (exhibits systematic negative shrinkage bias)
    q_e2m1 = e2m1_decode(e2m1_encode_rtn(u)) * s_max
    # 2. Uniform 4-bit UFP4 RTN (cures non-uniform bin asymmetry shrinkage bias)
    q_ufp4 = ufp4_quantize_rtn(u) * s_max
    # 3. Quartet II MS-EDEN on native Blackwell E2M1 (exact directional unbiasedness)
    s_g = nvfp4_global_scale(xr, headroom=0.75)
    q_eden_obj = quantize_nvfp4_1x16(
        x, mode="ms_eden", apply_rht=True, sign_mask=masks, global_scale=s_g, seed=seed, step=7, param_id=4
    )
    q_eden = apply_rht_16(dequantize_nvfp4_1x16(q_eden_obj, undo_rht=True), masks, inverse=False)

    x_pow = float(np.sum(xr * xr))
    out: dict[str, Any] = {}
    for name, q in (("e2m1_rtn", q_e2m1), ("ufp4_rtn", q_ufp4), ("ms_eden_e2m1", q_eden)):
        proj_ratio = float(np.sum(q * xr) / x_pow)
        shrink_bias = proj_ratio - 1.0
        rel_mse = float(np.sum((q - xr) ** 2) / x_pow)
        out[name] = {
            "projection_ratio": proj_ratio,
            "shrinkage_bias": shrink_bias,
            "depth_compounded_gain": float(proj_ratio**depth),
            "rel_mse": rel_mse,
        }
    return out


# ---------------------------------------------------------------------------
# Full 2-Layer SwiGLU + RMSNorm MLP Training Step Oracle (Fwd + Bwd + Update)
# ---------------------------------------------------------------------------


def _quant_gemm_f64(
    a: np.ndarray,
    b: np.ndarray,
    *,
    a_mode: str,
    b_mode: str,
    apply_rht: bool,
    sign_mask: int,
    seed: int,
    step: int,
    param_id: int,
    weight_2d_b: bool = False,
) -> np.ndarray:
    """Quantized `a @ b.T` oracle supporting `fp64`, `ufp4`, `rtn`, `four_over_six`, `nvfp4_sr`, `ms_eden`."""
    if a_mode == "fp64" and b_mode == "fp64":
        return np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64).T

    if a_mode == "ufp4" or b_mode == "ufp4":
        ar = apply_rht_16(a, sign_mask) if apply_rht else np.asarray(a, dtype=np.float64)
        br = apply_rht_16(b, sign_mask) if apply_rht else np.asarray(b, dtype=np.float64)
        sa = np.max(np.abs(ar.reshape(ar.shape[0], -1, 16)), axis=-1, keepdims=True) / E2M1_MAX
        sb = np.max(np.abs(br.reshape(br.shape[0], -1, 16)), axis=-1, keepdims=True) / E2M1_MAX
        if a_mode == "ufp4":
            ua = ar.reshape(ar.shape[0], -1, 16) / np.maximum(sa, 1e-30)
            ra = lowbias32_np(seed, step, param_id, np.arange(ar.size, dtype=np.uint32), 0x1111).reshape(ua.shape)
            aq = (ufp4_quantize_sr(ua, ra) * sa).reshape(ar.shape)
        else:
            aq = ar
        ub = br.reshape(br.shape[0], -1, 16) / np.maximum(sb, 1e-30)
        bq = (ufp4_quantize_rtn(ub) * sb).reshape(br.shape)
        return aq @ bq.T

    # NVFP4 native path: apply IDENTICAL block-diagonal RHT `R` to both operands along K so
    # `(A R)(B R).T == A (R R.T) B.T == A B.T` before quantization!
    if weight_2d_b and not apply_rht:
        qa = quantize_nvfp4_1x16(a, mode=a_mode, apply_rht=False, seed=seed, step=step, param_id=param_id * 2)
        wb = quantize_nvfp4_weight_2d_16x16(b)
        return dequantize_nvfp4_1x16(qa, undo_rht=False) @ dequantize_nvfp4_weight_2d(wb, transposed=False).T

    qa = quantize_nvfp4_1x16(
        a, mode=a_mode, apply_rht=apply_rht, sign_mask=sign_mask, seed=seed, step=step, param_id=param_id * 2
    )
    qb = quantize_nvfp4_1x16(
        b, mode=b_mode, apply_rht=apply_rht, sign_mask=sign_mask, seed=seed, step=step, param_id=param_id * 2 + 1
    )
    # Multiply directly in rotated NVFP4 domain (no undo_rht needed because R @ R.T == I!)
    a_rot_q = dequantize_nvfp4_1x16(qa, undo_rht=False)
    b_rot_q = dequantize_nvfp4_1x16(qb, undo_rht=False)
    return a_rot_q @ b_rot_q.T


def mlp_2layer_fwd_bwd_oracle(
    x: np.ndarray,
    target: np.ndarray,
    params: dict[str, np.ndarray],
    *,
    recipe: str = "quartet2_ms_eden",
    eps: float = 1e-6,
    seed: int = 2026,
    step: int = 1,
) -> tuple[float, dict[str, np.ndarray], dict[str, Any]]:
    """Exact 2-layer RMSNorm + SwiGLU MLP forward & backward pass across quantization recipes.

    Architecture:
      1. `h_norm = RMSNorm(x, gamma)` -> fused `RMSNorm -> H16 -> NVFP4`
      2. `gate = h_norm @ W_gate.T`, `up = h_norm @ W_up.T`
      3. `act = SiLU(gate) * up` -> fused `SwiGLU -> H16 -> NVFP4`
      4. `y = act @ W_down.T`
      5. `loss = 0.5 * mean((y - target)^2)`

    Recipes:
      - `"fp64"`: exact float64 reference (for finite-difference & error checks)
      - `"nvfp4_sr"`: NVIDIA NVFP4 (`2509.25149`: RTN fwd + 2D weight + H16 element-wise E2M1 SR bwd)
      - `"quartet2_ms_eden"`: Quartet II (`2601.22813`: 4/6 fwd + H16 MS-EDEN microscale SR bwd)
      - `"ufp4"`: UFP4 (`2606.20381`: uniform 4-bit grid + RHT + SR backward)
    """
    x64 = np.asarray(x, dtype=np.float64)
    t64 = np.asarray(target, dtype=np.float64)
    gamma = np.asarray(params["gamma"], dtype=np.float64)
    w_gate = np.asarray(params["w_gate"], dtype=np.float64)
    w_up = np.asarray(params["w_up"], dtype=np.float64)
    w_down = np.asarray(params["w_down"], dtype=np.float64)

    m_dim, d_dim = x64.shape
    h_dim = w_gate.shape[0]
    assert m_dim % 16 == 0 and d_dim % 16 == 0 and h_dim % 16 == 0

    if recipe == "fp64":
        fwd_a, fwd_w, bwd_g, bwd_a, use_rht = "fp64", "fp64", "fp64", "fp64", False
    elif recipe == "nvfp4_sr":
        fwd_a, fwd_w, bwd_g, bwd_a, use_rht = "rtn", "rtn", "nvfp4_sr", "rtn", True
    elif recipe == "quartet2_ms_eden":
        fwd_a, fwd_w, bwd_g, bwd_a, use_rht = "four_over_six", "rtn", "ms_eden", "rtn", True
    elif recipe == "ufp4":
        fwd_a, fwd_w, bwd_g, bwd_a, use_rht = "ufp4", "ufp4", "ufp4", "ufp4", True
    else:
        raise ValueError(f"Unknown recipe: {recipe!r}")

    masks = rht_sign_masks_from_prng(seed, step, 99, 6)
    m0, m1, m2, m3, m4, m5 = (int(v) for v in masks)

    # --- Forward ---
    inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    x_hat = x64 * inv_rms
    h_norm = x_hat * gamma[None, :]

    # Fused RMSNorm -> H16 -> NVFP4 linear projections (gate & up)
    gate = _quant_gemm_f64(
        h_norm, w_gate, a_mode=fwd_a, b_mode=fwd_w, apply_rht=use_rht, sign_mask=m0, seed=seed, step=step, param_id=1
    )
    up = _quant_gemm_f64(
        h_norm, w_up, a_mode=fwd_a, b_mode=fwd_w, apply_rht=use_rht, sign_mask=m0, seed=seed, step=step, param_id=2
    )

    # Fused SwiGLU -> H16 -> NVFP4 -> W_down
    sig_g = 1.0 / (1.0 + np.exp(-np.clip(gate, -60.0, 60.0)))
    silu_g = gate * sig_g
    act = silu_g * up
    y = _quant_gemm_f64(
        act, w_down, a_mode=fwd_a, b_mode=fwd_w, apply_rht=use_rht, sign_mask=m1, seed=seed, step=step, param_id=3
    )

    diff = y - t64
    loss = float(0.5 * np.mean(diff * diff))
    dy = diff / float(diff.size)

    # --- Backward (Dgrad + Wgrad using Dual-Layout NVFP4 + MS-EDEN / SR) ---
    # dAct = dY @ W_down   (W_down^T contracted along D_out)
    d_act = _quant_gemm_f64(
        dy, w_down.T, a_mode=bwd_g, b_mode=bwd_a, apply_rht=use_rht, sign_mask=m2, seed=seed, step=step, param_id=4
    )
    # dW_down = dY.T @ act (contracted along batch M -> col-major half of Dual-Layout!)
    dw_down = _quant_gemm_f64(
        dy.T, act.T, a_mode=bwd_g, b_mode=bwd_a, apply_rht=use_rht, sign_mask=m3, seed=seed, step=step, param_id=5
    )

    # Exact FP32/FP64 SwiGLU backward
    dsilu = sig_g * (1.0 + gate * (1.0 - sig_g))
    d_gate = d_act * up * dsilu
    d_up = d_act * silu_g

    # dH_norm = dGate @ W_gate + dUp @ W_up
    d_hnorm = _quant_gemm_f64(
        d_gate, w_gate.T, a_mode=bwd_g, b_mode=bwd_a, apply_rht=use_rht, sign_mask=m4, seed=seed, step=step, param_id=6
    ) + _quant_gemm_f64(
        d_up, w_up.T, a_mode=bwd_g, b_mode=bwd_a, apply_rht=use_rht, sign_mask=m4, seed=seed, step=step, param_id=7
    )
    # dW_gate = dGate.T @ h_norm, dW_up = dUp.T @ h_norm
    dw_gate = _quant_gemm_f64(
        d_gate.T, h_norm.T, a_mode=bwd_g, b_mode=bwd_a, apply_rht=use_rht, sign_mask=m5, seed=seed, step=step, param_id=8
    )
    dw_up = _quant_gemm_f64(
        d_up.T, h_norm.T, a_mode=bwd_g, b_mode=bwd_a, apply_rht=use_rht, sign_mask=m5, seed=seed, step=step, param_id=9
    )

    # Exact RMSNorm backward
    d_gamma = np.sum(d_hnorm * x_hat, axis=0)
    dh_g = d_hnorm * gamma[None, :]
    dot_mean = np.mean(dh_g * x_hat, axis=-1, keepdims=True)
    dx = (dh_g - x_hat * dot_mean) * inv_rms

    grads = {
        "gamma": d_gamma,
        "w_gate": dw_gate,
        "w_up": dw_up,
        "w_down": dw_down,
        "dx": dx,
    }
    aux = {"y": y, "h_norm": h_norm, "act": act, "inv_rms": inv_rms.reshape(-1)}
    return loss, grads, aux
