# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Radial Attention (``arXiv:2506.19852``, NeurIPS 2025) CSR ``BlockMask`` Builder & VSA Block Selector.

Implements:
  1. **Radial Attention** (Li et al., NeurIPS 2025, ``arXiv:2506.19852``):
     $O(n \\log n)$ spatiotemporal energy-decay ``mask_mod`` builder for ``(F, H, W)`` video latent
     grids, producing Sleek's native CSR ``BlockMask`` via public ``sleek.create_block_mask`` (plus
     a bit-exact vectorized CSR fast path for ultra-long Wan2.2 720p 81-frame 291,600-token grids).
  2. **Wan2.2 / FLUX.2 Sparsity Sweeps** across ``F in [16..81]`` frames verifying exact sparsity %,
     ``FULL`` branchless tile %, theoretical FLOP reduction, and $O(n \\log n)$ scaling bounds.
  3. **``VSABlockScoreSelector``**:
     GPU-friendly Video Sparse Attention (``arXiv:2505.13389`` / ``arXiv:2609.32882``) coarse 3D
     cube scorer + CPU CSR ``BlockMask`` builder + zero-host-sync ``CUDAGraph``-capturable pure-PTX
     8.8 Top-K block selector stub (``ptx_dit.vsa_select_topk_blocks``).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from ptx_dit import vsa_select_topk_blocks
from sleek.dsl.attention import BlockMask

import sleek

__all__ = [
    "FULL_BLOCK_BIT_U32",
    "VSABlockScoreSelector",
    "VideoGridSpec",
    "build_csr_block_mask_from_state",
    "build_radial_block_mask",
    "make_radial_mask_mod",
    "radial_block_state",
    "radial_sparsity_sweep",
    "radial_tile_for_target",
]

FULL_BLOCK_BIT_U32 = np.uint32(0x80000000)


@dataclass(frozen=True)
class VideoGridSpec:
    """3D spatiotemporal video latent grid ``(F, H, W)``."""

    num_frames: int
    height: int
    width: int

    def __post_init__(self) -> None:
        if self.num_frames <= 0 or self.height <= 0 or self.width <= 0:
            raise ValueError(
                f"VideoGridSpec dimensions must be > 0, got ({self.num_frames}, {self.height}, {self.width})"
            )

    @property
    def tokens_per_frame(self) -> int:
        return int(self.height) * int(self.width)

    @property
    def num_tokens(self) -> int:
        return int(self.num_frames) * self.tokens_per_frame

    @classmethod
    def mini(cls, num_frames: int = 8, height: int = 8, width: int = 8) -> VideoGridSpec:
        """Compact 3D video grid for fast CPU/GPU oracle parity tests."""
        return cls(num_frames=num_frames, height=height, width=width)

    @classmethod
    def wan22_480p(cls, num_frames: int = 21) -> VideoGridSpec:
        """Wan2.2 480p latent spatial grid ``(F, 30, 52)`` (``1,560`` tokens/frame)."""
        return cls(num_frames=num_frames, height=30, width=52)

    @classmethod
    def wan22_720p(cls, num_frames: int = 21) -> VideoGridSpec:
        """Wan2.2 720p latent spatial grid ``(F, 45, 80)`` (``3,600`` tokens/frame; 75,600 @ 21F)."""
        return cls(num_frames=num_frames, height=45, width=80)


def radial_tile_for_target(target: str) -> int:
    """Return the square Radial block size guaranteeing 100% ``FULL`` interior tiles on ``target``.

    - ``sm_120a`` / ``sm_121a`` FA4 uses ``Br=64, Bc in {64, 128}`` -> ``128`` divides cleanly.
    - ``sm_100f`` / ``sm_103f`` FA4 uses ``Br=256, Bc=128`` -> ``256`` guarantees zero PARTIAL
      tiles when ``BlockMask.adapt(256, 128)`` splits each ``256x256`` FULL tile into two
      ``256x128`` FULL tiles (while keeping exact symmetry ``M == M.T``).
    """
    t = str(target).lower()
    if t.startswith(("sm_100", "sm_103", "sm_107", "sm_110")):
        return 256
    return 128


def _eval_radial_pair_active(
    q_tok: np.ndarray,
    k_tok: np.ndarray,
    *,
    tokens_per_frame: int,
    block_size: int,
    decay_factor: float,
    dense_first_frame: bool,
    min_band_blocks: int,
) -> np.ndarray:
    """Evaluate symmetric Radial Attention spatiotemporal energy-decay predicate on token coordinates."""
    s_per_frame = int(tokens_per_frame)
    f_q = q_tok // s_per_frame
    s_q = q_tok % s_per_frame
    f_k = k_tok // s_per_frame
    s_k = k_tok % s_per_frame

    df = np.abs(f_q - f_k)
    ds = np.abs(s_q - s_k)

    # Same frame (df == 0): full intra-frame spatial attention
    same_frame = df == 0

    # Cross-frame (df >= 1): log-octave b = floor(log2(df)), spatial diagonal band halves per octave
    # Total band width W_b = S / (decay_factor * 2^(b+1)) -> half-width r_b = W_b / 2 = S / (decay_factor * 2^(b+2))
    df_pos = np.maximum(df, 1)
    band = np.floor(np.log2(df_pos.astype(np.float64))).astype(np.int64)
    min_half = max(0, (int(min_band_blocks) * int(block_size)) // 2)
    half_width = np.maximum(
        np.int64(min_half),
        np.floor(float(s_per_frame) / (float(decay_factor) * np.ldexp(1.0, band + 2))).astype(np.int64),
    )

    active = same_frame | (ds <= half_width)
    if dense_first_frame:
        active = active | (f_q == 0) | (f_k == 0)
    return active


def make_radial_mask_mod(
    grid: VideoGridSpec,
    *,
    block_size: int = 128,
    q_block_size: int | None = None,
    kv_block_size: int | None = None,
    decay_factor: float = 1.0,
    dense_first_frame: bool = False,
    min_band_blocks: int = 1,
    block_aligned: bool = True,
) -> Callable[[int, int, np.ndarray, np.ndarray], np.ndarray]:
    """Create a FlexAttention-compatible ``mask_mod(b, h, q_idx, kv_idx)`` for Radial Attention.

    Parameters
    ----------
    grid:
        3D spatiotemporal latent grid ``(F, H, W)``.
    block_size:
        Default block granularity (tokens per block, typically ``128`` or ``256``).
    decay_factor:
        Exponential decay multiplier ``>= 1.0`` controlling spatial band narrowing across temporal
        octaves (higher values increase sparsity).
    dense_first_frame:
        If ``True``, frame 0 acts as a bidirectional global sink frame (strictly symmetric).
    min_band_blocks:
        Minimum diagonal spatial bandwidth (in units of ``block_size``) at maximal temporal distance.
    block_aligned:
        If ``True`` (default, matching ``arXiv:2506.19852`` Section 3.3 hardware-efficient block
        mask), evaluates the decay rule at tile center coordinates so every active interior tile
        is 100% ``FULL`` (branchless fast-path in Sleek FA4).
    """
    bs = int(block_size)
    qb = bs if q_block_size is None else int(q_block_size)
    kb = bs if kv_block_size is None else int(kv_block_size)
    if bs <= 0 or qb <= 0 or kb <= 0:
        raise ValueError(f"block sizes must be positive, got block_size={block_size}, qb={qb}, kb={kb}")
    if not math.isfinite(decay_factor) or decay_factor < 1.0:
        raise ValueError(f"decay_factor must be finite and >= 1.0, got {decay_factor}")
    if min_band_blocks < 0:
        raise ValueError(f"min_band_blocks must be >= 0, got {min_band_blocks}")

    n_tokens = grid.num_tokens
    s_per_frame = grid.tokens_per_frame

    def radial_mask_mod(b: int, h: int, q_idx: np.ndarray, kv_idx: np.ndarray) -> np.ndarray:
        del b, h
        q_arr = np.asarray(q_idx, dtype=np.int64)
        k_arr = np.asarray(kv_idx, dtype=np.int64)
        if block_aligned:
            q_rep = np.minimum((q_arr // qb) * qb + (qb // 2), n_tokens - 1)
            k_rep = np.minimum((k_arr // kb) * kb + (kb // 2), n_tokens - 1)
        else:
            q_rep = q_arr
            k_rep = k_arr
        return _eval_radial_pair_active(
            q_rep,
            k_rep,
            tokens_per_frame=s_per_frame,
            block_size=bs,
            decay_factor=decay_factor,
            dense_first_frame=dense_first_frame,
            min_band_blocks=min_band_blocks,
        )

    return radial_mask_mod


def radial_block_state(
    grid: VideoGridSpec,
    *,
    block_size: int = 128,
    q_block_size: int | None = None,
    kv_block_size: int | None = None,
    decay_factor: float = 1.0,
    dense_first_frame: bool = False,
    min_band_blocks: int = 1,
) -> np.ndarray:
    """Compute vectorized ``int8[1, 1, n_q_blocks, n_kv_blocks]`` Radial block state in ``{0, 1, 2}``.

    Matches ``sleek.create_block_mask(make_radial_mask_mod(..., block_aligned=True), ...)``
    bit-for-bit, including exact ``PARTIAL (1)`` classification on ragged tail tiles when
    ``N % qb != 0`` or ``N % kb != 0``, while running in milliseconds even on 81-frame 720p grids.
    """
    bs = int(block_size)
    qb = bs if q_block_size is None else int(q_block_size)
    kb = bs if kv_block_size is None else int(kv_block_size)
    if bs <= 0 or qb <= 0 or kb <= 0:
        raise ValueError(f"block sizes must be positive, got block_size={block_size}, qb={qb}, kb={kb}")
    if not math.isfinite(decay_factor) or decay_factor < 1.0:
        raise ValueError(f"decay_factor must be finite and >= 1.0, got {decay_factor}")
    if min_band_blocks < 0:
        raise ValueError(f"min_band_blocks must be >= 0, got {min_band_blocks}")

    n_tokens = grid.num_tokens
    nq = (n_tokens + qb - 1) // qb
    nkv = (n_tokens + kb - 1) // kb

    q_rep = np.minimum(np.arange(nq, dtype=np.int64) * qb + (qb // 2), n_tokens - 1)[:, None]
    k_rep = np.minimum(np.arange(nkv, dtype=np.int64) * kb + (kb // 2), n_tokens - 1)[None, :]
    active = _eval_radial_pair_active(
        q_rep,
        k_rep,
        tokens_per_frame=grid.tokens_per_frame,
        block_size=bs,
        decay_factor=decay_factor,
        dense_first_frame=dense_first_frame,
        min_band_blocks=min_band_blocks,
    )

    # Full interior tiles get state 2; ragged boundary tiles (if N % qb != 0 or N % kb != 0) get state 1
    q_full = (np.arange(nq, dtype=np.int64) * qb + qb) <= n_tokens
    k_full = (np.arange(nkv, dtype=np.int64) * kb + kb) <= n_tokens
    tile_full = q_full[:, None] & k_full[None, :]
    state = np.where(active, np.where(tile_full, np.int8(2), np.int8(1)), np.int8(0))
    return state[None, None, :, :]


def build_csr_block_mask_from_state(
    state: np.ndarray,
    *,
    q_len: int,
    kv_len: int,
    q_block_size: int,
    kv_block_size: int,
    mask_mod: Any = None,
) -> BlockMask:
    """Build a public Sleek ``BlockMask`` CSR schedule directly from ``int8[B, H, NQ, NKV]`` state.

    Produces identical ``kv_num_blocks``, ``kv_indices`` (bit-31 ``FULL`` flag), ``q_num_blocks``,
    ``q_indices``, and deterministic backward ``q_sem_ranks`` to ``sleek.create_block_mask``.
    """
    st = np.asarray(state, dtype=np.int8)
    if st.ndim != 4:
        raise ValueError(f"Expected 4-D block_state [B, H, NQ, NKV], got {st.shape}")
    B, H, nq, nkv = st.shape
    active = st > 0

    kv_num = active.sum(axis=3, dtype=np.int32)
    max_kv = max(1, int(kv_num.max()))
    kv_idx = np.zeros((B, H, nq, max_kv), dtype=np.int32)

    q_num = active.sum(axis=2, dtype=np.int32)
    max_q = max(1, int(q_num.max()))
    q_idx = np.zeros((B, H, nkv, max_q), dtype=np.int32)
    q_sem = np.zeros((B, H, nkv, max_q), dtype=np.int32)

    for b in range(B):
        for h in range(H):
            st_bh = st[b, h]
            for qi in range(nq):
                ks = np.flatnonzero(st_bh[qi] > 0)
                if ks.size:
                    enc = ks.astype(np.int32)
                    full_flags = st_bh[qi, ks] == 2
                    enc = np.where(
                        full_flags,
                        (enc.astype(np.uint32) | FULL_BLOCK_BIT_U32).view(np.int32),
                        enc,
                    )
                    kv_idx[b, h, qi, : ks.size] = enc
            qb_rank_counter = np.zeros((nq,), dtype=np.int32)
            for ki in range(nkv):
                qs = np.flatnonzero(st_bh[:, ki] > 0)
                if qs.size:
                    enc = qs.astype(np.int32)
                    full_flags = st_bh[qs, ki] == 2
                    enc = np.where(
                        full_flags,
                        (enc.astype(np.uint32) | FULL_BLOCK_BIT_U32).view(np.int32),
                        enc,
                    )
                    q_idx[b, h, ki, : qs.size] = enc
                    q_sem[b, h, ki, : qs.size] = qb_rank_counter[qs]
                    qb_rank_counter[qs] += 1

    return BlockMask(
        batch_size=int(B),
        num_heads=int(H),
        q_len=int(q_len),
        kv_len=int(kv_len),
        q_block_size=int(q_block_size),
        kv_block_size=int(kv_block_size),
        kv_num_blocks=kv_num,
        kv_indices=kv_idx,
        q_num_blocks=q_num,
        q_indices=q_idx,
        q_sem_ranks=q_sem,
        block_state=st,
        mask_mod=mask_mod,
    )


def build_radial_block_mask(
    grid: VideoGridSpec,
    *,
    block_size: int = 128,
    q_block_size: int | None = None,
    kv_block_size: int | None = None,
    decay_factor: float = 1.0,
    dense_first_frame: bool = False,
    min_band_blocks: int = 1,
    block_aligned: bool = True,
    fast: bool | None = None,
) -> BlockMask:
    """Build Sleek's native CSR ``BlockMask`` for Radial Attention on ``grid = (F, H, W)``.

    Uses public ``sleek.create_block_mask(mask_mod, ...)`` directly when ``fast=False`` or for
    normal grids (``nq * nkv <= 16384``). Automatically switches to the bit-identical vectorized
    CSR builder on massive long-video grids (e.g., 81-frame 720p ``291,600`` tokens) unless
    ``fast=False`` is explicitly requested.
    """
    bs = int(block_size)
    qb = bs if q_block_size is None else int(q_block_size)
    kb = bs if kv_block_size is None else int(kv_block_size)
    n_tokens = grid.num_tokens
    nq = (n_tokens + qb - 1) // qb
    nkv = (n_tokens + kb - 1) // kb

    mask_mod = make_radial_mask_mod(
        grid,
        block_size=bs,
        q_block_size=qb,
        kv_block_size=kb,
        decay_factor=decay_factor,
        dense_first_frame=dense_first_frame,
        min_band_blocks=min_band_blocks,
        block_aligned=block_aligned,
    )

    use_fast = (nq * nkv > 16384) if fast is None else bool(fast)
    if use_fast and block_aligned:
        st = radial_block_state(
            grid,
            block_size=bs,
            q_block_size=qb,
            kv_block_size=kb,
            decay_factor=decay_factor,
            dense_first_frame=dense_first_frame,
            min_band_blocks=min_band_blocks,
        )
        return build_csr_block_mask_from_state(
            st,
            q_len=n_tokens,
            kv_len=n_tokens,
            q_block_size=qb,
            kv_block_size=kb,
            mask_mod=mask_mod,
        )

    return sleek.create_block_mask(
        mask_mod,
        B=None,
        H=None,
        Q_LEN=n_tokens,
        KV_LEN=n_tokens,
        q_block_size=qb,
        kv_block_size=kb,
    )


def radial_sparsity_sweep(
    height: int,
    width: int,
    frame_counts: tuple[int, ...] = (16, 21, 33, 49, 81),
    *,
    block_size: int = 128,
    decay_factor: float = 1.0,
    dense_first_frame: bool = False,
    min_band_blocks: int = 1,
    build_csr: bool = False,
) -> list[dict[str, Any]]:
    """Report exact Radial Attention sparsity %, active blocks, and $O(n \\log n)$ scaling across frames."""
    rows: list[dict[str, Any]] = []
    for f in frame_counts:
        grid = VideoGridSpec(num_frames=int(f), height=int(height), width=int(width))
        st = radial_block_state(
            grid,
            block_size=block_size,
            decay_factor=decay_factor,
            dense_first_frame=dense_first_frame,
            min_band_blocks=min_band_blocks,
        )
        st2 = st[0, 0]
        total_blocks = int(st2.size)
        active_blocks = int((st2 > 0).sum())
        full_blocks = int((st2 == 2).sum())
        sparsity = float(total_blocks - active_blocks) / float(total_blocks)
        density = float(active_blocks) / float(total_blocks)
        flop_reduction = (1.0 / density) if density > 0.0 else float("inf")
        # Normalized O(n log n) constant: active_blocks / (nq * (S / block_size) * (1 + log2(F)))
        blocks_per_frame = max(1.0, float(grid.tokens_per_frame) / float(block_size))
        nq = int(st2.shape[0])
        nlogn_budget = float(nq) * blocks_per_frame * (1.0 + math.log2(max(1, int(f))))
        nlogn_ratio = float(active_blocks) / max(nlogn_budget, 1e-12)

        rec: dict[str, Any] = {
            "frames": int(f),
            "height": int(height),
            "width": int(width),
            "tokens_per_frame": grid.tokens_per_frame,
            "num_tokens": grid.num_tokens,
            "block_size": int(block_size),
            "grid_blocks": int(nq),
            "total_tiles": total_blocks,
            "active_tiles": active_blocks,
            "full_tiles": full_blocks,
            "sparsity_pct": round(sparsity * 100.0, 2),
            "active_pct": round(density * 100.0, 2),
            "full_of_active_pct": round((100.0 * full_blocks / max(1, active_blocks)), 2),
            "theoretical_flop_cut": round(flop_reduction, 2),
            "symmetric": bool(np.array_equal(st2, st2.T)),
            "nlogn_ratio": round(nlogn_ratio, 4),
        }
        if build_csr:
            bm = build_csr_block_mask_from_state(
                st,
                q_len=grid.num_tokens,
                kv_len=grid.num_tokens,
                q_block_size=block_size,
                kv_block_size=block_size,
            )
            rec["max_kv_blocks_per_q"] = int(bm.kv_num_blocks.max())
            rec["csr_bytes"] = int(
                bm.kv_num_blocks.nbytes
                + bm.kv_indices.nbytes
                + bm.q_num_blocks.nbytes
                + bm.q_indices.nbytes
                + bm.q_sem_ranks.nbytes
            )
        rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# GPU-Friendly Video Sparse Attention (VSA / VSA2) Block-Score Selector
# ---------------------------------------------------------------------------


@dataclass
class VSABlockScoreSelector:
    """GPU-friendly Video Sparse Attention (``arXiv:2505.13389`` / ``arXiv:2609.32882``) selector.

    Bridges coarse 3D cube pooling scores ``block_scores: F32[B, H, NQ, NKV]`` to Sleek's CSR
    ``BlockMask`` format:
      - ``pool_tokens_to_blocks_np`` + ``score_blocks_np``: CPU reference coarse block pooling &
        scaled dot-product affinity scorer.
      - ``select_cpu``: deterministic Top-K block selection producing a full Sleek ``BlockMask``
        with ascending CSR ``kv_indices``, bit-31 ``FULL`` tags, and exact backward ``q_sem_ranks``.
      - ``select_gpu``: zero-host-sync, ``CUDAGraph``-capturable pure-PTX 8.8 GPU Top-K kernel
        (``ptx_dit.vsa_select_topk_blocks``) writing directly into static GPU CSR buffers.
    """

    block_size: int = 128
    top_k: int = 16
    force_diagonal: bool = True
    mark_full: bool = True

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {self.block_size}")
        if self.top_k <= 0 or self.top_k > 256:
            raise ValueError(f"top_k must be in 1..256, got {self.top_k}")

    def pool_tokens_to_blocks_np(self, x_bhnd: np.ndarray) -> np.ndarray:
        """Mean-pool ``[B, H, N, D]`` tokens into coarse ``[B, H, n_blocks, D]`` block representatives."""
        x = np.asarray(x_bhnd, dtype=np.float64)
        if x.ndim != 4:
            raise ValueError(f"Expected 4-D [B, H, N, D], got {x.shape}")
        B, H, N, D = x.shape
        bs = self.block_size
        nb = (N + bs - 1) // bs
        pooled = np.zeros((B, H, nb, D), dtype=np.float64)
        for bi in range(nb):
            s0 = bi * bs
            s1 = min(N, s0 + bs)
            pooled[:, :, bi, :] = x[:, :, s0:s1, :].mean(axis=2)
        return pooled.astype(np.float32)

    def score_blocks_np(self, q_bhnd: np.ndarray, k_bhnd: np.ndarray) -> np.ndarray:
        """Compute coarse VSA block affinity scores ``F32[B, H, NQ, NKV]``."""
        qc = self.pool_tokens_to_blocks_np(q_bhnd).astype(np.float64)
        kc = self.pool_tokens_to_blocks_np(k_bhnd).astype(np.float64)
        d = float(qc.shape[-1])
        scores = np.einsum("bhqd,bhkd->bhqk", qc, kc) / math.sqrt(d)
        return np.ascontiguousarray(scores.astype(np.float32))

    def select_cpu(
        self,
        block_scores: np.ndarray,
        *,
        q_len: int | None = None,
        kv_len: int | None = None,
        symmetrize: bool = False,
    ) -> BlockMask:
        """Select Top-K KV blocks per query block and build a Sleek CSR ``BlockMask``."""
        sc = np.asarray(block_scores, dtype=np.float32)
        if sc.ndim != 4:
            raise ValueError(f"Expected 4-D block_scores [B, H, NQ, NKV], got {sc.shape}")
        B, H, nq, nkv = sc.shape
        eff_q_len = (nq * self.block_size) if q_len is None else int(q_len)
        eff_kv_len = (nkv * self.block_size) if kv_len is None else int(kv_len)
        eff_k = min(self.top_k, nkv)

        # Canonicalize NaN -> -inf to match GPU kernel deterministically
        sc_clean = np.where(np.isnan(sc), np.float32(-np.inf), sc)
        active = np.zeros((B, H, nq, nkv), dtype=bool)
        for b in range(B):
            for h in range(H):
                for qi in range(nq):
                    row = sc_clean[b, h, qi]
                    chosen: list[int] = []
                    if self.force_diagonal:
                        diag_k = qi % nkv
                        chosen.append(diag_k)
                    # Deterministic strict total order: (-score, idx) ascending
                    order = sorted(range(nkv), key=lambda k_i: (-float(row[k_i]), k_i))
                    for k_i in order:
                        if len(chosen) >= eff_k:
                            break
                        if self.force_diagonal and k_i == (qi % nkv):
                            continue
                        chosen.append(k_i)
                    active[b, h, qi, chosen] = True

        if symmetrize:
            if nq != nkv:
                raise ValueError(f"symmetrize=True requires nq == nkv, got {nq} vs {nkv}")
            active = active | np.swapaxes(active, -1, -2)

        q_full = (np.arange(nq, dtype=np.int64) * self.block_size + self.block_size) <= eff_q_len
        k_full = (np.arange(nkv, dtype=np.int64) * self.block_size + self.block_size) <= eff_kv_len
        tile_full = q_full[:, None] & k_full[None, :]
        full_val = np.int8(2) if self.mark_full else np.int8(1)
        state = np.where(active, np.where(tile_full[None, None, :, :], full_val, np.int8(1)), np.int8(0))
        return build_csr_block_mask_from_state(
            state,
            q_len=eff_q_len,
            kv_len=eff_kv_len,
            q_block_size=self.block_size,
            kv_block_size=self.block_size,
        )

    def select_gpu(
        self,
        block_scores_gpu: Any,
        *,
        kv_num_blocks_gpu: Any = None,
        kv_indices_gpu: Any = None,
        target: str | None = None,
        stream: Any = None,
    ) -> tuple[Any, Any]:
        """Zero-host-sync, ``CUDAGraph``-capturable GPU Top-K CSR block selector."""
        return vsa_select_topk_blocks(
            block_scores_gpu,
            self.top_k,
            force_diagonal=self.force_diagonal,
            mark_full=self.mark_full,
            kv_num_blocks=kv_num_blocks_gpu,
            kv_indices=kv_indices_gpu,
            target=target,
            stream=stream,
        )
