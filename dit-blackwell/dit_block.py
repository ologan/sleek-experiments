# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Single-``CUDAGraph`` Blackwell Video/Image Diffusion Transformer Block.

Implements a complete ``Wan2.2`` / ``FLUX.2``-class DiT block strictly on public ``sleek.*``
APIs (zero ``torch``, zero ``sleek._*`` private imports):

  1. Fused ``AdaLN-Zero`` modulation + LayerNorm/RMSNorm (pure-PTX 8.8, ``0 B`` spills),
  2. ``SVDQuant`` NVFP4 + rank-``r`` BF16 residual QKV/Out/FFN linear layers
     (``sleek.quant.w4a16_linear(..., fmt="nvfp4")`` + single-kernel ``svdquant_lowrank_residual_bf16``),
  3. Fused ``QK-Norm + 3D Interleaved-MRoPE`` with fused ``BNHD -> BHND`` transpose
     (PTX 8.8 exact table lookup OR PTX 9.5 ``.2pi`` cycle trig),
  4. ``sleek.attention`` with native **Radial Attention** (``arXiv:2506.19852``) CSR ``BlockMask``
     (100% ``FULL`` branchless interior fast-path on ``sm_120a`` and ``sm_100f``/``sm_103f``),
  5. Fused ``AdaLN-Zero`` gated residual connections and pure-PTX 8.8 GELU FFN,
  6. Static ``DiTBlockWorkspace`` + ``capture_graph()`` capturing all 22 kernels into **one single**
     zero-allocation ``sleek.cuda.CUDAGraph``.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import sleek_ptx
from ptx_dit import (
    adaln_zero_norm_bf16,
    build_interleaved_mrope_axis_map,
    build_mrope_cos_sin_tables,
    compile_dit_ptx_kernels,
    gated_residual_add_bf16,
    gelu_tanh_bf16,
    qk_norm_mrope_3d_bf16,
    svdquant_decompose,
    svdquant_lowrank_residual_bf16,
    transpose_4d_middle_bf16,
)
from radial_mask import (
    VideoGridSpec,
    build_radial_block_mask,
    radial_sparsity_sweep,
    radial_tile_for_target,
)
from sleek.dsl.attention import AttentionVariant, BlockMask
from sleek.ptx import compile_ptx_to_cubin, resolve_stream, resolve_target
from sleek.quant import (
    bf16_u16_to_f32,
    dequantize_w4_groupwise,
    f32_to_bf16_u16,
    w4a16_linear,
    w4a16_linear_ptx,
)

import sleek
from sleek import cuda

__all__ = [
    "DiTBlock",
    "DiTBlockConfig",
    "DiTBlockWorkspace",
    "SVDQuantLinearWeights",
    "from_cuda_bf16",
    "preflight_all_targets",
    "to_cuda_bf16",
]

_VALID_HEAD_DIMS = (64, 128, 256)
_VALID_GROUP_SIZES = (32, 64, 128)
_VALID_SVD_RANKS = (16, 32)


def to_cuda_bf16(arr: np.ndarray) -> Any:
    """Upload a NumPy float array to CUDA as contiguous ``sleek.bfloat16`` (zero PyTorch)."""
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).reshape(tuple(int(d) for d in arr.shape))


def from_cuda_bf16(t: Any) -> np.ndarray:
    """Download a CUDA ``sleek.bfloat16`` tensor to NumPy ``float32`` (zero PyTorch)."""
    return bf16_u16_to_f32(t.view(sleek.uint16).cpu().numpy())


# ---------------------------------------------------------------------------
# Configuration & Memory / HBM Accounting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiTBlockConfig:
    """Configuration for a Wan2.2 / FLUX.2-class Blackwell DiT Block."""

    hidden_size: int
    num_heads: int
    head_dim: int
    ffn_dim: int
    num_kv_heads: int | None = None
    svd_rank: int = 16
    group_size: int = 32
    norm_mode: str = "layer"
    has_norm_weight: bool = True
    trig_mode: str = "table"
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_pos: int = 256

    def __post_init__(self) -> None:
        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be > 0, got {self.hidden_size}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {self.num_heads}")
        if self.head_dim not in _VALID_HEAD_DIMS:
            raise ValueError(f"head_dim must be in {_VALID_HEAD_DIMS}, got {self.head_dim}")
        if self.num_heads * self.head_dim != self.hidden_size:
            raise ValueError(
                f"num_heads * head_dim ({self.num_heads} * {self.head_dim}) must equal hidden_size={self.hidden_size}"
            )
        h_kv = self.eff_num_kv_heads
        if h_kv <= 0 or (self.num_heads % h_kv) != 0:
            raise ValueError(f"num_heads={self.num_heads} must be divisible by num_kv_heads={h_kv}")
        if self.group_size not in _VALID_GROUP_SIZES:
            raise ValueError(f"group_size must be in {_VALID_GROUP_SIZES}, got {self.group_size}")
        if (self.hidden_size % self.group_size) != 0 or (self.ffn_dim % self.group_size) != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} and ffn_dim={self.ffn_dim} must be multiples of group_size={self.group_size}"
            )
        if self.svd_rank not in _VALID_SVD_RANKS:
            raise ValueError(f"svd_rank must be in {_VALID_SVD_RANKS}, got {self.svd_rank}")
        if self.svd_rank > min(self.hidden_size, self.ffn_dim, h_kv * self.head_dim):
            raise ValueError(f"svd_rank={self.svd_rank} exceeds smallest linear projection dimension")
        if self.norm_mode not in ("layer", "rms"):
            raise ValueError(f"norm_mode must be 'layer' or 'rms', got {self.norm_mode!r}")
        if self.trig_mode not in ("table", "ptx95_2pi"):
            raise ValueError(f"trig_mode must be 'table' or 'ptx95_2pi', got {self.trig_mode!r}")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be finite and > 0, got {self.norm_eps}")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be finite and > 0, got {self.rope_theta}")
        if self.max_pos <= 0:
            raise ValueError(f"max_pos must be > 0, got {self.max_pos}")

    @property
    def eff_num_kv_heads(self) -> int:
        return self.num_heads if self.num_kv_heads is None else int(self.num_kv_heads)

    @property
    def kv_proj_dim(self) -> int:
        return self.eff_num_kv_heads * self.head_dim

    @classmethod
    def mini(cls, *, norm_mode: str = "layer", trig_mode: str = "table") -> DiTBlockConfig:
        """Compact preset for fast CPU float64 oracle and GPU parity testing."""
        return cls(
            hidden_size=512,
            num_heads=8,
            head_dim=64,
            ffn_dim=1024,
            svd_rank=16,
            group_size=32,
            norm_mode=norm_mode,
            trig_mode=trig_mode,
            max_pos=128,
        )

    @classmethod
    def wan22_layer(cls, *, trig_mode: str = "table") -> DiTBlockConfig:
        """Wan2.2-1.3B / 5B-class DiT block (``D=1536, H=12, Dh=128, FFN=6144, rank=32``)."""
        return cls(
            hidden_size=1536,
            num_heads=12,
            head_dim=128,
            ffn_dim=6144,
            svd_rank=32,
            group_size=32,
            norm_mode="rms",
            trig_mode=trig_mode,
            max_pos=256,
        )

    @classmethod
    def wan22_14b_layer(cls, *, trig_mode: str = "table") -> DiTBlockConfig:
        """Wan2.2-14B-class DiT block (``D=5120, H=40, Dh=128, FFN=13824, rank=32``)."""
        return cls(
            hidden_size=5120,
            num_heads=40,
            head_dim=128,
            ffn_dim=13824,
            svd_rank=32,
            group_size=32,
            norm_mode="rms",
            trig_mode=trig_mode,
            max_pos=256,
        )

    @classmethod
    def flux2_layer(cls, *, trig_mode: str = "table") -> DiTBlockConfig:
        """FLUX.2-class DiT block (``D=3072, H=24, Dh=128, FFN=12288, rank=32``)."""
        return cls(
            hidden_size=3072,
            num_heads=24,
            head_dim=128,
            ffn_dim=12288,
            svd_rank=32,
            group_size=32,
            norm_mode="layer",
            trig_mode=trig_mode,
            max_pos=256,
        )

    def weight_memory_stats(self) -> dict[str, Any]:
        """Compare dense BF16 linear weight bytes vs SVDQuant NVFP4 + rank-``r`` BF16 bytes."""
        D = self.hidden_size
        Dk = self.kv_proj_dim
        F = self.ffn_dim
        r = self.svd_rank
        gs = self.group_size

        # 6 linear layers: Q, K, V, O, FC1, FC2 as (N_out, K_in)
        shapes = [(D, D), (Dk, D), (Dk, D), (D, D), (F, D), (D, F)]
        bf16_bytes = sum(n * k * 2 for n, k in shapes)
        nvfp4_nibble_bytes = sum(n * (k // 2) for n, k in shapes)
        nvfp4_scale_bytes = sum(n * (k // gs) * 2 for n, k in shapes)
        lowrank_bf16_bytes = sum((k * r + r * n) * 2 for n, k in shapes)
        svdquant_total_bytes = nvfp4_nibble_bytes + nvfp4_scale_bytes + lowrank_bf16_bytes
        return {
            "bf16_weight_bytes": bf16_bytes,
            "nvfp4_nibble_bytes": nvfp4_nibble_bytes,
            "nvfp4_scale_bytes": nvfp4_scale_bytes,
            "lowrank_bf16_bytes": lowrank_bf16_bytes,
            "svdquant_total_bytes": svdquant_total_bytes,
            "bf16_mib": round(bf16_bytes / float(1 << 20), 4),
            "svdquant_mib": round(svdquant_total_bytes / float(1 << 20), 4),
            "compression_ratio": round(float(bf16_bytes) / float(svdquant_total_bytes), 4),
        }

    def hbm_pass_savings(self, batch_size: int, seq_len: int) -> dict[str, Any]:
        """Account for exact elementwise HBM traffic eliminated by Sleek pure-PTX fusion per block."""
        M = int(batch_size) * int(seq_len)
        D = self.hidden_size
        Dk = self.kv_proj_dim
        F = self.ffn_dim
        r = self.svd_rank

        # 1. AdaLN-Zero (2 sublayers): unfused = Norm (2) + Mul (2) + Add (2) = 6 passes; fused = 2 (R+W) -> saves 4 passes/sublayer
        adaln_saved_bytes = 2 * (4 * M * D * 2)
        # 2. Gated Residual Add (2 sublayers): unfused = gate*sub (2) + x+tmp (2) = 4; fused = 2 -> saves 2 passes/sublayer
        gate_saved_bytes = 2 * (2 * M * D * 2)
        # 3. Fused QK-Norm + 3D-MRoPE + BNHD->BHND (Q + K): unfused = QKNorm(2) + RoPE(2) + Transpose(2) = 6; fused = 2 -> saves 4 passes each
        qkmrope_saved_bytes = 4 * M * (D + Dk) * 2
        # 4. Single-kernel SVDQuant low-rank residual (6 linears): eliminates Z[M, r] (R+W) + R[M, N_out] (R+W)
        out_dims = (D, Dk, Dk, D, F, D)
        svd_saved_bytes = sum(2 * M * (r + n_out) * 2 for n_out in out_dims)

        total_saved = adaln_saved_bytes + gate_saved_bytes + qkmrope_saved_bytes + svd_saved_bytes
        return {
            "tokens": M,
            "adaln_saved_bytes": adaln_saved_bytes,
            "gated_res_saved_bytes": gate_saved_bytes,
            "qkmrope_saved_bytes": qkmrope_saved_bytes,
            "svdquant_saved_bytes": svd_saved_bytes,
            "total_hbm_bytes_saved": total_saved,
            "total_hbm_mib_saved": round(total_saved / float(1 << 20), 3),
        }


# ---------------------------------------------------------------------------
# SVDQuant Linear Weight Container & Static GPU Scratch Workspace
# ---------------------------------------------------------------------------


@dataclass
class SVDQuantLinearWeights:
    """NVFP4 packed weight + groupwise BF16 scales + rank-``r`` BF16 ``(U, V)`` low-rank branch."""

    w_packed_u8_np: np.ndarray       # uint8[N, K // 2]
    w_scales_u16_np: np.ndarray      # uint16[N, K // group_size] (BF16 raw bits)
    u_u16_np: np.ndarray             # uint16[K, r] (BF16 raw bits)
    v_u16_np: np.ndarray             # uint16[r, N] (BF16 raw bits)
    group_size: int
    rank: int
    # Optional CUDA handles (populated when uploaded to GPU)
    w_packed_gpu: Any = None
    w_scales_gpu: Any = None
    u_gpu: Any = None
    v_gpu: Any = None

    @property
    def out_features(self) -> int:
        return int(self.w_packed_u8_np.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.w_packed_u8_np.shape[1]) * 2

    @classmethod
    def from_float_weight(
        cls,
        weight_nk: np.ndarray,
        *,
        rank: int,
        group_size: int,
        device: str = "cpu",
    ) -> SVDQuantLinearWeights:
        dec = svdquant_decompose(weight_nk, rank=rank, group_size=group_size)
        obj = cls(
            w_packed_u8_np=dec["w_packed_u8"],
            w_scales_u16_np=dec["w_scales_bf16_u16"],
            u_u16_np=dec["u_bf16_u16"],
            v_u16_np=dec["v_bf16_u16"],
            group_size=int(group_size),
            rank=int(rank),
        )
        if device == "cuda":
            obj.upload_cuda()
        elif device != "cpu":
            raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")
        return obj

    def upload_cuda(self) -> None:
        self.w_packed_gpu = sleek.from_numpy(np.ascontiguousarray(self.w_packed_u8_np)).to("cuda")
        self.w_scales_gpu = (
            sleek.from_numpy(np.ascontiguousarray(self.w_scales_u16_np))
            .to("cuda")
            .view(sleek.bfloat16)
            .reshape(self.w_scales_u16_np.shape)
        )
        self.u_gpu = (
            sleek.from_numpy(np.ascontiguousarray(self.u_u16_np))
            .to("cuda")
            .view(sleek.bfloat16)
            .reshape(self.u_u16_np.shape)
        )
        self.v_gpu = (
            sleek.from_numpy(np.ascontiguousarray(self.v_u16_np))
            .to("cuda")
            .view(sleek.bfloat16)
            .reshape(self.v_u16_np.shape)
        )

    def as_oracle_tuple(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(w_packed_u8, w_scales_u16, u_f64, v_f64)`` matching exact BF16 GPU weights."""
        return (
            self.w_packed_u8_np,
            self.w_scales_u16_np,
            bf16_u16_to_f32(self.u_u16_np).astype(np.float64),
            bf16_u16_to_f32(self.v_u16_np).astype(np.float64),
        )

    def effective_weight_f64(self) -> np.ndarray:
        """Return exact dequantized ``W_nvfp4 + V.T @ U.T`` in ``float64``."""
        w_q = dequantize_w4_groupwise(
            self.w_packed_u8_np, self.w_scales_u16_np, group_size=self.group_size, fmt="nvfp4"
        )
        u_f = bf16_u16_to_f32(self.u_u16_np).astype(np.float64)
        v_f = bf16_u16_to_f32(self.v_u16_np).astype(np.float64)
        return w_q + (u_f @ v_f).T


@dataclass
class DiTBlockWorkspace:
    """Pre-allocated static GPU activation arena for zero-allocation single-``CUDAGraph`` execution."""

    batch_size: int
    seq_len: int
    h1: Any
    q_flat: Any
    k_flat: Any
    v_flat: Any
    q_bhnd: Any
    k_bhnd: Any
    v_bhnd: Any
    attn_bhnd: Any
    attn_flat: Any
    proj_out: Any
    x_mid: Any
    h2: Any
    ffn_up: Any
    ffn_act: Any
    ffn_down: Any
    attn_lse: Any = None

    @classmethod
    def allocate(cls, config: DiTBlockConfig, batch_size: int, seq_len: int) -> DiTBlockWorkspace:
        B, N = int(batch_size), int(seq_len)
        M = B * N
        D = config.hidden_size
        H = config.num_heads
        Hkv = config.eff_num_kv_heads
        Dh = config.head_dim
        F = config.ffn_dim

        def _bf16(shape: tuple[int, ...]) -> Any:
            return sleek.empty(shape, dtype=sleek.bfloat16, device="cuda")

        return cls(
            batch_size=B,
            seq_len=N,
            h1=_bf16((M, D)),
            q_flat=_bf16((M, H * Dh)),
            k_flat=_bf16((M, Hkv * Dh)),
            v_flat=_bf16((M, Hkv * Dh)),
            q_bhnd=_bf16((B, H, N, Dh)),
            k_bhnd=_bf16((B, Hkv, N, Dh)),
            v_bhnd=_bf16((B, Hkv, N, Dh)),
            attn_bhnd=_bf16((B, H, N, Dh)),
            attn_flat=_bf16((M, H * Dh)),
            proj_out=_bf16((M, D)),
            x_mid=_bf16((B, N, D)),
            h2=_bf16((M, D)),
            ffn_up=_bf16((M, F)),
            ffn_act=_bf16((M, F)),
            ffn_down=_bf16((M, D)),
            attn_lse=sleek.empty((B, H, N), dtype=sleek.float32, device="cuda"),
        )


# ---------------------------------------------------------------------------
# Full Zero-PyTorch Single-CUDAGraph DiT Block
# ---------------------------------------------------------------------------


def _sample_outlier_weight(
    rng: np.random.Generator,
    n_out: int,
    k_in: int,
    *,
    outlier_rank: int = 8,
    outlier_scale: float = 3.5,
) -> np.ndarray:
    """Generate realistic DiT linear weights with a heavy low-rank outlier component (SVDQuant regime)."""
    base = rng.normal(0.0, 1.0 / math.sqrt(float(k_in)), size=(n_out, k_in)).astype(np.float64)
    r_o = min(int(outlier_rank), n_out, k_in)
    a = rng.normal(0.0, 1.0 / math.sqrt(float(r_o)), size=(n_out, r_o))
    b = rng.normal(0.0, 1.0 / math.sqrt(float(k_in)), size=(r_o, k_in))
    return (base + float(outlier_scale) * (a @ b)).astype(np.float32)


class DiTBlock:
    """Zero-PyTorch Blackwell Video/Image DiT Block with single-``CUDAGraph`` capture."""

    def __init__(
        self,
        config: DiTBlockConfig,
        *,
        w_q: SVDQuantLinearWeights,
        w_k: SVDQuantLinearWeights,
        w_v: SVDQuantLinearWeights,
        w_o: SVDQuantLinearWeights,
        w_fc1: SVDQuantLinearWeights,
        w_fc2: SVDQuantLinearWeights,
        w_q_norm_u16: np.ndarray,
        w_k_norm_u16: np.ndarray,
        w_norm1_u16: np.ndarray | None = None,
        w_norm2_u16: np.ndarray | None = None,
        device: str = "cpu",
        target: str | None = None,
    ) -> None:
        self.config = config
        self.device = device
        self.target = target

        self.w_q = w_q
        self.w_k = w_k
        self.w_v = w_v
        self.w_o = w_o
        self.w_fc1 = w_fc1
        self.w_fc2 = w_fc2

        self.w_q_norm_u16 = np.ascontiguousarray(w_q_norm_u16, dtype=np.uint16)
        self.w_k_norm_u16 = np.ascontiguousarray(w_k_norm_u16, dtype=np.uint16)
        self.w_norm1_u16 = None if w_norm1_u16 is None else np.ascontiguousarray(w_norm1_u16, dtype=np.uint16)
        self.w_norm2_u16 = None if w_norm2_u16 is None else np.ascontiguousarray(w_norm2_u16, dtype=np.uint16)

        self.axis_map_np = build_interleaved_mrope_axis_map(config.head_dim)
        self.cos_table_np, self.sin_table_np, self.inv_freq_2pi_np = build_mrope_cos_sin_tables(
            config.max_pos, config.head_dim, theta=config.rope_theta
        )

        # GPU handles (populated when device == "cuda")
        self.w_q_norm_gpu: Any = None
        self.w_k_norm_gpu: Any = None
        self.w_norm1_gpu: Any = None
        self.w_norm2_gpu: Any = None
        self.axis_map_gpu: Any = None
        self.cos_table_gpu: Any = None
        self.sin_table_gpu: Any = None
        self.inv_freq_2pi_gpu: Any = None

        if device == "cuda":
            self.to_cuda()
        elif device != "cpu":
            raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")

    def to_cuda(self) -> DiTBlock:
        """Upload all quantized weights, norm weights, and 3D-MRoPE tables to CUDA."""
        for lin in (self.w_q, self.w_k, self.w_v, self.w_o, self.w_fc1, self.w_fc2):
            if lin.w_packed_gpu is None:
                lin.upload_cuda()

        def _up_bf16(u16: np.ndarray) -> Any:
            return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).reshape(u16.shape)

        self.w_q_norm_gpu = _up_bf16(self.w_q_norm_u16)
        self.w_k_norm_gpu = _up_bf16(self.w_k_norm_u16)
        self.w_norm1_gpu = None if self.w_norm1_u16 is None else _up_bf16(self.w_norm1_u16)
        self.w_norm2_gpu = None if self.w_norm2_u16 is None else _up_bf16(self.w_norm2_u16)
        self.axis_map_gpu = sleek.from_numpy(self.axis_map_np).to("cuda")
        self.cos_table_gpu = sleek.from_numpy(self.cos_table_np).to("cuda")
        self.sin_table_gpu = sleek.from_numpy(self.sin_table_np).to("cuda")
        self.inv_freq_2pi_gpu = sleek.from_numpy(self.inv_freq_2pi_np).to("cuda")
        self.device = "cuda"
        return self

    @classmethod
    def from_random(
        cls,
        config: DiTBlockConfig,
        *,
        seed: int = 0,
        device: str = "cpu",
        target: str | None = None,
    ) -> DiTBlock:
        """Instantiate a DiTBlock with deterministic SVDQuant NVFP4 + low-rank weights."""
        rng = np.random.default_rng(seed)
        D = config.hidden_size
        Dk = config.kv_proj_dim
        Dh = config.head_dim
        F = config.ffn_dim
        r = config.svd_rank
        gs = config.group_size

        def _make_lin(n_out: int, k_in: int) -> SVDQuantLinearWeights:
            w = _sample_outlier_weight(rng, n_out, k_in, outlier_rank=min(8, r))
            return SVDQuantLinearWeights.from_float_weight(w, rank=r, group_size=gs, device=device)

        w_q_norm_u16 = f32_to_bf16_u16(rng.normal(1.0, 0.05, size=(Dh,)).astype(np.float32))
        w_k_norm_u16 = f32_to_bf16_u16(rng.normal(1.0, 0.05, size=(Dh,)).astype(np.float32))
        w_norm1_u16 = (
            f32_to_bf16_u16(rng.normal(1.0, 0.05, size=(D,)).astype(np.float32))
            if config.has_norm_weight
            else None
        )
        w_norm2_u16 = (
            f32_to_bf16_u16(rng.normal(1.0, 0.05, size=(D,)).astype(np.float32))
            if config.has_norm_weight
            else None
        )
        return cls(
            config,
            w_q=_make_lin(D, D),
            w_k=_make_lin(Dk, D),
            w_v=_make_lin(Dk, D),
            w_o=_make_lin(D, D),
            w_fc1=_make_lin(F, D),
            w_fc2=_make_lin(D, F),
            w_q_norm_u16=w_q_norm_u16,
            w_k_norm_u16=w_k_norm_u16,
            w_norm1_u16=w_norm1_u16,
            w_norm2_u16=w_norm2_u16,
            device=device,
            target=target,
        )

    def export_weights_f64(self) -> dict[str, Any]:
        """Export exact dequantized weights matching GPU bit representations for ``oracle.dit_block_reference_f64``."""
        out: dict[str, Any] = {
            "svd_q": self.w_q.as_oracle_tuple(),
            "svd_k": self.w_k.as_oracle_tuple(),
            "svd_v": self.w_v.as_oracle_tuple(),
            "svd_o": self.w_o.as_oracle_tuple(),
            "svd_fc1": self.w_fc1.as_oracle_tuple(),
            "svd_fc2": self.w_fc2.as_oracle_tuple(),
            "w_q_norm": bf16_u16_to_f32(self.w_q_norm_u16).astype(np.float64),
            "w_k_norm": bf16_u16_to_f32(self.w_k_norm_u16).astype(np.float64),
        }
        if self.w_norm1_u16 is not None:
            out["w_norm1"] = bf16_u16_to_f32(self.w_norm1_u16).astype(np.float64)
        if self.w_norm2_u16 is not None:
            out["w_norm2"] = bf16_u16_to_f32(self.w_norm2_u16).astype(np.float64)
        return out

    def allocate_workspace(self, batch_size: int, seq_len: int) -> DiTBlockWorkspace:
        return DiTBlockWorkspace.allocate(self.config, batch_size, seq_len)

    def _svdquant_linear_gpu(
        self,
        x_bf16: Any,
        lin: SVDQuantLinearWeights,
        *,
        out: Any,
        target: str,
        stream: Any,
    ) -> Any:
        w4a16_linear(
            x_bf16,
            lin.w_packed_gpu,
            lin.w_scales_gpu,
            group_size=lin.group_size,
            fmt="nvfp4",
            out=out,
            target=target,
            stream=stream,
        )
        return svdquant_lowrank_residual_bf16(
            x_bf16,
            lin.u_gpu,
            lin.v_gpu,
            out,
            alpha=1.0,
            out=out,
            target=target,
            stream=stream,
        )

    def forward(
        self,
        x: Any,
        mod: tuple[Any, Any, Any, Any, Any, Any],
        positions: Any,
        block_mask: BlockMask | None = None,
        *,
        workspace: DiTBlockWorkspace | None = None,
        out: Any = None,
        target: str | None = None,
        stream: Any = None,
    ) -> Any:
        """Execute full zero-PyTorch DiT block forward pass on CUDA (0 allocations with ``workspace`` & ``out``).

        Parameters
        ----------
        x:
            Input hidden states ``BF16[B, N, D]``.
        mod:
            6-tuple ``(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)``, each ``BF16[B, D]``.
        positions:
            3D token coordinates ``I32[3, N]`` for ``(t, h, w)``.
        block_mask:
            Radial Attention (or VSA) CSR ``BlockMask`` passed to ``sleek.attention``.
        """
        if self.device != "cuda":
            raise RuntimeError("DiTBlock.forward requires device='cuda' (call block.to_cuda() first)")
        if len(x.shape) != 3:
            raise ValueError(f"DiTBlock.forward expects 3-D x [B, N, D], got {tuple(x.shape)}")
        B, N, D = (int(v) for v in x.shape)
        cfg = self.config
        if D != cfg.hidden_size:
            raise ValueError(f"DiTBlock.forward: x hidden dim {D} != config.hidden_size {cfg.hidden_size}")
        if len(mod) != 6:
            raise ValueError(f"DiTBlock.forward: mod must be a 6-tuple of [B, D] tensors, got len={len(mod)}")
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod

        eff_target = str(resolve_target(target or self.target))
        eff_stream = resolve_stream(ref=x, stream=stream)
        ws = self.allocate_workspace(B, N) if workspace is None else workspace
        if out is None:
            out = sleek.empty((B, N, D), dtype=sleek.bfloat16, device="cuda")

        H = cfg.num_heads
        Hkv = cfg.eff_num_kv_heads
        Dh = cfg.head_dim

        # 1. Sublayer 1: AdaLN-Zero Norm
        adaln_zero_norm_bf16(
            x.reshape(B * N, D),
            shift_msa,
            scale_msa,
            weight=self.w_norm1_gpu,
            mode=cfg.norm_mode,
            eps=cfg.norm_eps,
            out=ws.h1,
            target=eff_target,
            stream=eff_stream,
        )

        # 2. SVDQuant NVFP4 + rank-r BF16 QKV projections
        self._svdquant_linear_gpu(ws.h1, self.w_q, out=ws.q_flat, target=eff_target, stream=eff_stream)
        self._svdquant_linear_gpu(ws.h1, self.w_k, out=ws.k_flat, target=eff_target, stream=eff_stream)
        self._svdquant_linear_gpu(ws.h1, self.w_v, out=ws.v_flat, target=eff_target, stream=eff_stream)

        # 3. Fused QK-Norm + 3D Interleaved-MRoPE + BNHD->BHND layout transform
        mrope_kw: dict[str, Any] = {
            "trig_mode": cfg.trig_mode,
            "layout": "bnhd_to_bhnd",
            "eps": cfg.norm_eps,
            "target": eff_target,
            "stream": eff_stream,
        }
        if cfg.trig_mode == "table":
            mrope_kw["cos_table"] = self.cos_table_gpu
            mrope_kw["sin_table"] = self.sin_table_gpu
        else:
            mrope_kw["inv_freq_over_2pi"] = self.inv_freq_2pi_gpu

        qk_norm_mrope_3d_bf16(
            ws.q_flat.reshape(B, N, H, Dh),
            self.w_q_norm_gpu,
            positions,
            self.axis_map_gpu,
            out=ws.q_bhnd,
            **mrope_kw,
        )
        qk_norm_mrope_3d_bf16(
            ws.k_flat.reshape(B, N, Hkv, Dh),
            self.w_k_norm_gpu,
            positions,
            self.axis_map_gpu,
            out=ws.k_bhnd,
            **mrope_kw,
        )
        transpose_4d_middle_bf16(
            ws.v_flat.reshape(B, N, Hkv, Dh),
            out=ws.v_bhnd,
            target=eff_target,
            stream=eff_stream,
        )

        # 4. Radial Sparse Attention via sleek.attention (bidirectional, CSR BlockMask)
        sleek.attention(
            ws.q_bhnd,
            ws.k_bhnd,
            ws.v_bhnd,
            block_mask=block_mask,
            causal=None if block_mask is not None else False,
            out=ws.attn_bhnd,
            lse=ws.attn_lse,
            target=eff_target,
            stream=eff_stream,
        )

        # 5. Output layout transform + SVDQuant output projection + AdaLN-Zero gated residual
        transpose_4d_middle_bf16(
            ws.attn_bhnd,
            out=ws.attn_flat.reshape(B, N, H, Dh),
            target=eff_target,
            stream=eff_stream,
        )
        self._svdquant_linear_gpu(ws.attn_flat, self.w_o, out=ws.proj_out, target=eff_target, stream=eff_stream)
        gated_residual_add_bf16(
            x,
            gate_msa,
            ws.proj_out.reshape(B, N, D),
            out=ws.x_mid,
            target=eff_target,
            stream=eff_stream,
        )

        # 6. Sublayer 2: AdaLN-Zero Norm -> FFN (SVDQuant FC1 -> GELU -> SVDQuant FC2) -> Gated Residual
        adaln_zero_norm_bf16(
            ws.x_mid.reshape(B * N, D),
            shift_mlp,
            scale_mlp,
            weight=self.w_norm2_gpu,
            mode=cfg.norm_mode,
            eps=cfg.norm_eps,
            out=ws.h2,
            target=eff_target,
            stream=eff_stream,
        )
        self._svdquant_linear_gpu(ws.h2, self.w_fc1, out=ws.ffn_up, target=eff_target, stream=eff_stream)
        gelu_tanh_bf16(ws.ffn_up, out=ws.ffn_act, target=eff_target, stream=eff_stream)
        self._svdquant_linear_gpu(ws.ffn_act, self.w_fc2, out=ws.ffn_down, target=eff_target, stream=eff_stream)
        gated_residual_add_bf16(
            ws.x_mid,
            gate_mlp,
            ws.ffn_down.reshape(B, N, D),
            out=out,
            target=eff_target,
            stream=eff_stream,
        )
        return out

    def capture_graph(
        self,
        x: Any,
        mod: tuple[Any, Any, Any, Any, Any, Any],
        positions: Any,
        block_mask: BlockMask | None = None,
        *,
        target: str | None = None,
    ) -> tuple[Any, Any, Callable[[], None], DiTBlockWorkspace]:
        """Warm up and capture the entire 22-kernel DiT block into one single ``sleek.cuda.CUDAGraph``."""
        B, N, D = (int(v) for v in x.shape)
        ws = self.allocate_workspace(B, N)
        out = sleek.empty((B, N, D), dtype=sleek.bfloat16, device="cuda")
        eff_target = str(resolve_target(target or self.target))

        st = cuda.Stream()
        with cuda.stream(st):
            self.forward(x, mod, positions, block_mask, workspace=ws, out=out, target=eff_target, stream=st)
            st.synchronize()
            g = cuda.CUDAGraph()
            with cuda.graph(g, stream=st):
                self.forward(x, mod, positions, block_mask, workspace=ws, out=out, target=eff_target, stream=st)
        g.upload()

        def _replay() -> None:
            g.replay(stream=st)

        return g, out, _replay, ws


# ---------------------------------------------------------------------------
# Full $0.00 CPU Preflight (sm_120a / sm_100f / sm_103f)
# ---------------------------------------------------------------------------


def preflight_all_targets(
    targets: tuple[str, ...] = ("sm_120a", "sm_100f", "sm_103f"),
) -> dict[str, Any]:
    """Run full zero-cost CPU preflight across Blackwell targets (0 B spills, fence_lint, Radial sweeps)."""
    target_reports: dict[str, Any] = {}
    for tgt in targets:
        dit_recs = compile_dit_ptx_kernels(tgt)

        # Also preflight public sleek.quant NVFP4 W4A16 linear kernels used inside DiTBlock
        w4_recs: list[dict[str, Any]] = []
        for b_tile in (1, 4):
            w4_ptx = w4a16_linear_ptx(tgt, group_size=32, fmt="nvfp4", scale_dtype="bfloat16", b_tile=b_tile)
            rep = sleek_ptx.lint_text(w4_ptx)
            verdict = sleek_ptx.verdict(rep)
            n_diag = sum(len(getattr(r, "diagnostics", ())) for r in rep)
            cubin, st = compile_ptx_to_cubin(w4_ptx, target=tgt, allow_spill=False, lint=True)
            w4_recs.append(
                {
                    "name": f"sleek_quant/w4a16_nvfp4_gs32_bt{b_tile}",
                    "target": tgt,
                    "ptx_version": "8.8",
                    "regs": int(st.get("regs", 0)),
                    "stack_bytes": int(st.get("stack_bytes", 0)),
                    "spill_stores": int(st.get("spill_stores", 0)),
                    "spill_loads": int(st.get("spill_loads", 0)),
                    "smem_bytes": int(st.get("smem_bytes", 0)),
                    "cubin_bytes": len(cubin),
                    "fence_lint_verdict": verdict,
                    "fence_lint_diagnostics": n_diag,
                }
            )

        # Explain Sleek's Tier-1 bidirectional BlockMask AttentionVariant on target
        tile_sz = radial_tile_for_target(tgt)
        sample_grid = VideoGridSpec.mini(num_frames=8, height=32, width=32)  # 8192 tokens (4..8 blks/frame)
        sample_bm = build_radial_block_mask(sample_grid, block_size=tile_sz)
        variant = AttentionVariant(head_dim=128, causal=False, batched=True, block_mask=True)
        attn_explain = sleek.explain(variant, target=tgt, block_mask=sample_bm)

        all_recs = dit_recs + w4_recs
        max_stack = max(r["stack_bytes"] for r in all_recs)
        max_spills = max(max(r["spill_stores"], r["spill_loads"]) for r in all_recs)
        total_diags = sum(r["fence_lint_diagnostics"] for r in all_recs)
        target_reports[tgt] = {
            "num_kernels": len(all_recs),
            "max_stack_bytes": max_stack,
            "max_spill_ops": max_spills,
            "total_fence_lint_diagnostics": total_diags,
            "radial_tile_size": tile_sz,
            "attention_explain": attn_explain,
            "kernels": all_recs,
        }

    radial_wan480 = radial_sparsity_sweep(30, 52, frame_counts=(16, 21, 33, 49, 81), block_size=128)
    radial_wan720 = radial_sparsity_sweep(45, 80, frame_counts=(16, 21, 33, 49, 81), block_size=128)
    return {
        "targets": target_reports,
        "radial_wan22_480p": radial_wan480,
        "radial_wan22_720p": radial_wan720,
        "memory_wan22_1_3b": DiTBlockConfig.wan22_layer().weight_memory_stats(),
        "memory_wan22_14b": DiTBlockConfig.wan22_14b_layer().weight_memory_stats(),
        "memory_flux2": DiTBlockConfig.flux2_layer().weight_memory_stats(),
    }
