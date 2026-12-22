# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch DeepSeek-V3/R1 Blackwell Transformer Block (Absorbed MLA + FP8 Blockwise MoE + FA4 Prefill).

Standalone experiment composing Sleek's public Round 93-96 APIs (`sleek`, `sleek.mla`,
`sleek.blockwise_fp8`, `sleek.attention`, `sleek.ptx`, `sleek.cuda`) with six clean-room
pure-PTX 8.8 zero-spill helper kernels (`0 B` local-memory stack spills and `sleek_ptx.fence_lint`
clean across `sm_120a`, `sm_100f`, and `sm_103f`):

  1. ``rms_norm_bf16_ptx``: 8-warp deterministic CTA-reduced BF16 RMSNorm (``[M, D] -> [M, D]``).
  2. ``swiglu_bf16_ptx``: BF16 SwiGLU activation ``silu(gate) * up`` (``[M, I] -> [M, I]``).
  3. ``residual_add_bf16_ptx``: BF16 residual addition ``a + b -> out`` (``[M, D] -> [M, D]``).
  4. ``mla_append_kv_ptx``: zero-host-sync paged ``MLACache`` append at ``pos = kv_lens[b] - 1``.
  5. ``moe_topk_route_and_csr_ptx`` + ``gather_rows_bf16_ptx``: single-CTA DeepSeek-V3 sigmoid Top-K
     router + deterministic counting sort into CSR ``expert_offsets[E + 1]``,
     ``sorted_token_idx[M * top_k]``, ``sorted_weights[M * top_k]``, ``tok_to_sorted[M * top_k]``,
     and coalesced BF16 token gather (zero host sync).
  6. ``moe_scatter_combine_bf16_ptx``: atomic-free, 0-bit deterministic weighted MoE gather-combine
     with shared expert output and pre-FFN residual into ``out[M, D]``.

The entire 27-kernel absorbed decode block executes with **0 dynamic allocations** and **0 host
synchronizations**, capturing into **one single ``sleek.cuda.CUDAGraph``** that replays with
0-bit parity even as ``kv_lens`` mutates in-place on GPU.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sleek.blockwise_fp8 import (
    fp8_blockwise_gemm,
    fp8_blockwise_grouped_gemm,
    fp8_e4m3fn_u8_to_f32,
    quantize_fp8_1x128,
    quantize_fp8_128x128,
)
from sleek.mla import MLACache, mla_paged_decode
from sleek.ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    emit_cta_reduce_sum_256,
    emit_warp_reduce_sum,
    f32_hex,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

from sleek import cuda

__all__ = [
    "DeepSeekV3Block",
    "DeepSeekV3BlockConfig",
    "compile_helper_kernels",
    "deepseek_v3_block_reference_f64",
    "f32_to_e4m3fn_u8",
    "gather_rows_bf16",
    "gather_rows_bf16_ptx",
    "make_fp8_prefill_inputs",
    "mla_append_kv",
    "mla_append_kv_ptx",
    "moe_scatter_combine_bf16",
    "moe_scatter_combine_bf16_ptx",
    "moe_topk_route_and_csr",
    "moe_topk_route_and_csr_ptx",
    "residual_add_bf16",
    "residual_add_bf16_ptx",
    "rms_norm_bf16",
    "rms_norm_bf16_ptx",
    "swiglu_bf16",
    "swiglu_bf16_ptx",
]

_LOG2E_HEX = f32_hex(1.0 / math.log(2.0))  # 0f3FB8AA3B
_CLAMP_EXP_LO_HEX = f32_hex(-88.0)
_CLAMP_EXP_HI_HEX = f32_hex(88.0)
_ROUTER_EPS_HEX = f32_hex(1e-12)
_NEG_INF_HEX = "0fFF800000"

_BLOCK_SHIFT: dict[int, int] = {16: 4, 32: 5, 64: 6}
_VALID_D_LATENT = (128, 256, 512)
_VALID_D_ROPE = (32, 64)
_MAX_ROUTER_EXPERTS = 256

# Exact monotonic IEEE/OCP E4M3FN positive finite table [0.0 .. 448.0] for pure-NumPy quantization.
_E4M3_POS_TABLE = fp8_e4m3fn_u8_to_f32(np.arange(127, dtype=np.uint8))
_E4M3_POS_MIDS = (0.5 * (_E4M3_POS_TABLE[:-1] + _E4M3_POS_TABLE[1:])).astype(np.float32)


def f32_to_e4m3fn_u8(x: np.ndarray) -> np.ndarray:
    """Quantize a NumPy float array to IEEE/OCP FP8 E4M3FN ``uint8`` codes (zero PyTorch; preserves NaN -> 0x7F)."""
    xf = np.asarray(x, dtype=np.float32)
    is_nan = np.isnan(xf)
    sign = (np.signbit(xf).astype(np.uint8)) << 7
    mag = np.clip(np.where(is_nan, np.float32(0.0), np.abs(xf)), np.float32(0.0), np.float32(448.0))
    idx = np.searchsorted(_E4M3_POS_MIDS, mag, side="left").astype(np.uint8)
    out = (sign | idx).astype(np.uint8)
    if np.any(is_nan):
        out = np.where(is_nan, np.uint8(0x7F) | sign, out)
    return out


def _to_cuda_bf16(arr: np.ndarray) -> Any:
    import sleek

    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).reshape(tuple(int(d) for d in arr.shape))


def _from_cuda_bf16(t: Any) -> np.ndarray:
    import sleek

    return bf16_u16_to_f32(t.view(sleek.uint16).cpu().numpy())


def _from_cuda_fp8_dequant_f64(w_fp8: Any, scale_b: Any) -> np.ndarray:
    """Dequantize a 2-D ``[N, K]`` or 3-D ``[E, N, K]`` FP8 ``128x128`` weight tensor to float64."""
    import sleek

    raw_u8 = w_fp8.view(sleek.uint8).cpu().numpy()
    w_f64 = fp8_e4m3fn_u8_to_f32(raw_u8).astype(np.float64)
    sc_f64 = scale_b.cpu().numpy().astype(np.float64)
    if w_f64.ndim == 2:
        N, K = w_f64.shape
        return (
            w_f64.reshape(N // 128, 128, K // 128, 128) * sc_f64[:, None, :, None]
        ).reshape(N, K)
    if w_f64.ndim == 3:
        E, N, K = w_f64.shape
        return (
            w_f64.reshape(E, N // 128, 128, K // 128, 128) * sc_f64[:, :, None, :, None]
        ).reshape(E, N, K)
    raise ValueError(f"Expected 2-D or 3-D FP8 weight, got shape {w_f64.shape}")


def _check_cuda_tensor(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = dtype_name(t)
    if got_dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")
    return got_dt


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeepSeekV3BlockConfig:
    """Configuration for a standalone DeepSeek-V3/R1 Blackwell Transformer Block."""

    hidden_size: int
    num_heads: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    num_experts: int
    top_k: int
    moe_intermediate_size: int
    shared_intermediate_size: int
    block_size: int = 16
    qk_nope_head_dim: int = 128
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or (self.hidden_size % 128) != 0:
            raise ValueError(f"hidden_size must be positive and divisible by 128, got {self.hidden_size}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {self.num_heads}")
        if self.kv_lora_rank not in _VALID_D_LATENT:
            raise ValueError(f"kv_lora_rank must be in {_VALID_D_LATENT}, got {self.kv_lora_rank}")
        if self.qk_rope_head_dim not in _VALID_D_ROPE:
            raise ValueError(f"qk_rope_head_dim must be in {_VALID_D_ROPE}, got {self.qk_rope_head_dim}")
        if self.block_size not in _BLOCK_SHIFT:
            raise ValueError(f"block_size must be in {tuple(_BLOCK_SHIFT)}, got {self.block_size}")
        if (self.num_heads * self.kv_lora_rank) % 128 != 0:
            raise ValueError("num_heads * kv_lora_rank must be divisible by 128")
        if (self.num_heads * self.qk_rope_head_dim) % 128 != 0:
            raise ValueError("num_heads * qk_rope_head_dim must be divisible by 128")
        if self.num_experts <= 0 or self.num_experts > _MAX_ROUTER_EXPERTS:
            raise ValueError(f"num_experts must be in 1..{_MAX_ROUTER_EXPERTS}, got {self.num_experts}")
        if self.top_k <= 0 or self.top_k > self.num_experts:
            raise ValueError(f"top_k must be in 1..{self.num_experts}, got {self.top_k}")
        if self.moe_intermediate_size <= 0 or (self.moe_intermediate_size % 128) != 0:
            raise ValueError(
                f"moe_intermediate_size must be positive and divisible by 128, got {self.moe_intermediate_size}"
            )
        if self.shared_intermediate_size <= 0 or (self.shared_intermediate_size % 128) != 0:
            raise ValueError(
                f"shared_intermediate_size must be positive and divisible by 128, got {self.shared_intermediate_size}"
            )
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be finite and > 0, got {self.rms_norm_eps}")

    @property
    def k_pe_padded_dim(self) -> int:
        """Row-padded output dimension for ``w_k_pe`` FP8 ``128x128`` GEMM (multiple of 128)."""
        return ((self.qk_rope_head_dim + 127) // 128) * 128

    @property
    def attn_scale(self) -> float:
        """Default absorbed MLA attention scale ``1 / sqrt(D_latent + D_rope)``."""
        return 1.0 / math.sqrt(float(self.kv_lora_rank + self.qk_rope_head_dim))

    @classmethod
    def mini(cls) -> DeepSeekV3BlockConfig:
        """Compact preset for fast float64 oracle verification and unit testing."""
        return cls(
            hidden_size=512,
            num_heads=8,
            kv_lora_rank=128,
            qk_rope_head_dim=32,
            num_experts=8,
            top_k=2,
            moe_intermediate_size=512,
            shared_intermediate_size=512,
            block_size=16,
            qk_nope_head_dim=64,
        )

    @classmethod
    def v3_layer(cls) -> DeepSeekV3BlockConfig:
        """Realistic DeepSeek-V3/R1 latent dimensions (D_latent=512, D_rope=64) fitting 16 GB & B200/B300."""
        return cls(
            hidden_size=2048,
            num_heads=32,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            num_experts=16,
            top_k=4,
            moe_intermediate_size=1024,
            shared_intermediate_size=1024,
            block_size=16,
            qk_nope_head_dim=128,
        )

    def kv_compression_stats(
        self,
        seq_len: int,
        batch_size: int = 1,
        *,
        mha_head_dim: int | None = None,
    ) -> dict[str, Any]:
        """Compute exact MLA vs standard MHA BF16 KV-cache bytes and compression ratios."""
        if seq_len < 0 or batch_size < 0:
            raise ValueError(f"seq_len and batch_size must be >= 0, got seq_len={seq_len}, batch_size={batch_size}")
        d_qk = (self.qk_nope_head_dim + self.qk_rope_head_dim) if mha_head_dim is None else int(mha_head_dim)
        if d_qk <= 0:
            raise ValueError(f"mha_head_dim must be > 0, got {d_qk}")

        mla_elems_per_tok = self.kv_lora_rank + self.qk_rope_head_dim
        mha_elems_per_tok = 2 * self.num_heads * d_qk
        mha_d128_elems_per_tok = 2 * self.num_heads * 128

        tokens = int(batch_size) * int(seq_len)
        mla_bytes = tokens * mla_elems_per_tok * 2
        mha_bytes = tokens * mha_elems_per_tok * 2
        mha_d128_bytes = tokens * mha_d128_elems_per_tok * 2

        ratio_vs_mha = float(mha_elems_per_tok) / float(mla_elems_per_tok)
        ratio_vs_mha_d128 = float(mha_d128_elems_per_tok) / float(mla_elems_per_tok)

        # Reference full DeepSeek-V3 (H=128, D_qk=192, D_latent=512, D_rope=64) compression ratios
        full_v3_mla_elems = 512 + 64
        full_v3_ratio_dqk192 = float(2 * 128 * 192) / float(full_v3_mla_elems)
        full_v3_ratio_d128 = float(2 * 128 * 128) / float(full_v3_mla_elems)

        return {
            "batch_size": int(batch_size),
            "seq_len": int(seq_len),
            "num_heads": self.num_heads,
            "mha_head_dim": d_qk,
            "mla_elems_per_token": mla_elems_per_tok,
            "mha_elems_per_token": mha_elems_per_tok,
            "mla_bytes_per_token": mla_elems_per_tok * 2,
            "mha_bytes_per_token": mha_elems_per_tok * 2,
            "mla_kv_bytes": mla_bytes,
            "mha_kv_bytes": mha_bytes,
            "mha_d128_kv_bytes": mha_d128_bytes,
            "mla_kv_mib": round(mla_bytes / float(1 << 20), 4),
            "mha_kv_mib": round(mha_bytes / float(1 << 20), 4),
            "compression_ratio": round(ratio_vs_mha, 4),
            "compression_ratio_vs_mha_d128": round(ratio_vs_mha_d128, 4),
            "bytes_saved": mha_bytes - mla_bytes,
            "full_deepseek_v3_h128_ratio_vs_dqk192": round(full_v3_ratio_dqk192, 4),
            "full_deepseek_v3_h128_ratio_vs_d128": round(full_v3_ratio_d128, 4),
        }


# ---------------------------------------------------------------------------
# Pure-PTX 8.8 Zero-Spill Helper Kernels (sm_120a / sm_100f / sm_103f)
# ---------------------------------------------------------------------------


def rms_norm_bf16_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill deterministic 8-warp BF16 RMSNorm (``[M, D] -> [M, D]``)."""
    cta_red = "\n".join(
        emit_cta_reduce_sum_256(
            "%f_ss",
            "smem_red",
            lane_reg="%r_lane",
            warp_reg="%r_warp",
            tmp_f32="%f_sh",
            tmp_u64="%rd_tmp",
            ptr_u64="%rd_sm",
            pred_reg="%p_l0",
            label="AFTER_RMS_RED",
        )
    )
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry deepseek_rms_norm_bf16(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_d,
    .param .f32 p_eps
) {{
    .shared .align 4 .f32 smem_red[8];
    .reg .pred %p_loop, %p_l0;
    .reg .b16 %h_x, %h_w, %h_o;
    .reg .u32 %r_row, %r_tid, %r_lane, %r_warp, %r_d, %r_c;
    .reg .u64 %rd_x_row, %rd_w, %rd_o_row, %rd_tmp, %rd_sm, %rd_p;
    .reg .f32 %f_ss, %f_x, %f_w, %f_sh, %f_d, %f_eps, %f_inv;

    mov.u32 %r_row, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_warp, %r_tid, 5;
    ld.param.u32 %r_d, [p_d];
    ld.param.f32 %f_eps, [p_eps];

    // Base pointers for this row (BF16 = 2 bytes)
    mul.wide.u32 %rd_tmp, %r_row, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_x_row, [p_x];
    add.u64 %rd_x_row, %rd_x_row, %rd_tmp;
    ld.param.u64 %rd_o_row, [p_out];
    add.u64 %rd_o_row, %rd_o_row, %rd_tmp;
    ld.param.u64 %rd_w, [p_w];

    // Pass 1: accumulate sum(x^2) in FP32
    mov.f32 %f_ss, 0f00000000;
    mov.u32 %r_c, %r_tid;
L_SUM:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra L_SUM_DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_p, %rd_x_row, %rd_tmp;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;
    fma.rn.f32 %f_ss, %f_x, %f_x, %f_ss;
    add.u32 %r_c, %r_c, 256;
    bra L_SUM;
L_SUM_DONE:

{cta_red}

    // inv_rms = 1 / sqrt(sum_sq / D + eps)
    cvt.rn.f32.u32 %f_d, %r_d;
    div.rn.f32 %f_ss, %f_ss, %f_d;
    add.f32 %f_ss, %f_ss, %f_eps;
    sqrt.rn.f32 %f_ss, %f_ss;
    div.rn.f32 %f_inv, 0f3F800000, %f_ss;

    // Pass 2: normalize and scale by weight
    mov.u32 %r_c, %r_tid;
L_NORM:
    setp.lt.u32 %p_loop, %r_c, %r_d;
    @!%p_loop bra L_DONE;
    mul.wide.u32 %rd_tmp, %r_c, 2;
    add.u64 %rd_p, %rd_x_row, %rd_tmp;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;
    add.u64 %rd_p, %rd_w, %rd_tmp;
    ld.global.u16 %h_w, [%rd_p];
    cvt.f32.bf16 %f_w, %h_w;
    mul.rn.f32 %f_x, %f_x, %f_inv;
    mul.rn.f32 %f_x, %f_x, %f_w;
    cvt.rn.bf16.f32 %h_o, %f_x;
    add.u64 %rd_p, %rd_o_row, %rd_tmp;
    st.global.u16 [%rd_p], %h_o;
    add.u32 %r_c, %r_c, 256;
    bra L_NORM;
L_DONE:
    ret;
}}
"""


def swiglu_bf16_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill BF16 SwiGLU kernel ``out = silu(gate) * up``."""
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry deepseek_swiglu_bf16(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
) {{
    .reg .pred %p_in;
    .reg .b16 %h_g, %h_u, %h_o;
    .reg .u32 %r_idx, %r_n, %r_cta, %r_tid;
    .reg .u64 %rd_off, %rd_g, %rd_u, %rd_o;
    .reg .f32 %f_g, %f_u, %f_ng, %f_e, %f_den, %f_silu, %f_res;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_idx, %r_cta, 256, %r_tid;
    ld.param.u32 %r_n, [p_n];
    setp.lt.u32 %p_in, %r_idx, %r_n;
    @!%p_in bra DONE;

    mul.wide.u32 %rd_off, %r_idx, 2;
    ld.param.u64 %rd_g, [p_gate];
    add.u64 %rd_g, %rd_g, %rd_off;
    ld.global.u16 %h_g, [%rd_g];
    cvt.f32.bf16 %f_g, %h_g;

    ld.param.u64 %rd_u, [p_up];
    add.u64 %rd_u, %rd_u, %rd_off;
    ld.global.u16 %h_u, [%rd_u];
    cvt.f32.bf16 %f_u, %h_u;

    // silu(g) = g / (1 + exp(-g)) with safe clamp on -g
    neg.f32 %f_ng, %f_g;
    max.f32 %f_ng, %f_ng, {_CLAMP_EXP_LO_HEX};
    min.f32 %f_ng, %f_ng, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f_ng, %f_ng, {_LOG2E_HEX};
    ex2.approx.f32 %f_e, %f_ng;
    add.f32 %f_den, %f_e, 0f3F800000;
    div.rn.f32 %f_silu, %f_g, %f_den;
    mul.rn.f32 %f_res, %f_silu, %f_u;

    cvt.rn.bf16.f32 %h_o, %f_res;
    ld.param.u64 %rd_o, [p_out];
    add.u64 %rd_o, %rd_o, %rd_off;
    st.global.u16 [%rd_o], %h_o;
DONE:
    ret;
}}
"""


def residual_add_bf16_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill BF16 residual add kernel ``out = a + b``."""
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry deepseek_residual_add_bf16(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_out,
    .param .u32 p_n
) {{
    .reg .pred %p_in;
    .reg .b16 %h_a, %h_b, %h_o;
    .reg .u32 %r_idx, %r_n, %r_cta, %r_tid;
    .reg .u64 %rd_off, %rd_p;
    .reg .f32 %f_a, %f_b, %f_o;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_idx, %r_cta, 256, %r_tid;
    ld.param.u32 %r_n, [p_n];
    setp.lt.u32 %p_in, %r_idx, %r_n;
    @!%p_in bra DONE;

    mul.wide.u32 %rd_off, %r_idx, 2;
    ld.param.u64 %rd_p, [p_a];
    add.u64 %rd_p, %rd_p, %rd_off;
    ld.global.u16 %h_a, [%rd_p];
    cvt.f32.bf16 %f_a, %h_a;

    ld.param.u64 %rd_p, [p_b];
    add.u64 %rd_p, %rd_p, %rd_off;
    ld.global.u16 %h_b, [%rd_p];
    cvt.f32.bf16 %f_b, %h_b;

    add.f32 %f_o, %f_a, %f_b;
    cvt.rn.bf16.f32 %h_o, %f_o;
    ld.param.u64 %rd_p, [p_out];
    add.u64 %rd_p, %rd_p, %rd_off;
    st.global.u16 [%rd_p], %h_o;
DONE:
    ret;
}}
"""


def mla_append_kv_ptx(
    target: str,
    *,
    d_latent: int,
    d_rope: int,
    block_size: int,
) -> str:
    """Emit pure-PTX 8.8 zero-spill zero-host-sync paged ``MLACache`` append kernel (1 warp/seq).

    Writes ``c_kv[b, 0:D_latent]`` and ``k_pe[b, 0:D_rope]`` (row stride ``kpe_stride`` BF16 elems)
    into the paged slot for logical position ``pos = kv_lens[b] - 1`` looked up in
    ``page_table[b, pos // block_size]``. Sequences with ``kv_lens[b] <= 0`` or out-of-range page
    indices are skipped safely.
    """
    if d_latent not in _VALID_D_LATENT:
        raise ValueError(f"mla_append_kv_ptx: d_latent must be in {_VALID_D_LATENT}, got {d_latent}")
    if d_rope not in _VALID_D_ROPE:
        raise ValueError(f"mla_append_kv_ptx: d_rope must be in {_VALID_D_ROPE}, got {d_rope}")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"mla_append_kv_ptx: block_size must be in {tuple(_BLOCK_SHIFT)}, got {block_size}")

    bshift = _BLOCK_SHIFT[block_size]
    bmask = block_size - 1
    entry_name = f"deepseek_mla_append_kv_bf16_dl{d_latent}_dr{d_rope}_bs{block_size}"

    if d_latent == 128:
        ckv_lane_shift = 3
        ckv_regs = ".reg .b32 %rc0, %rc1;"
        ckv_copy = """    ld.global.v2.b32 {%rc0, %rc1}, [%rd_ckv_s];
    st.global.v2.b32 [%rd_ckv_d], {%rc0, %rc1};"""
    elif d_latent == 256:
        ckv_lane_shift = 4
        ckv_regs = ".reg .b32 %rc0, %rc1, %rc2, %rc3;"
        ckv_copy = """    ld.global.v4.b32 {%rc0, %rc1, %rc2, %rc3}, [%rd_ckv_s];
    st.global.v4.b32 [%rd_ckv_d], {%rc0, %rc1, %rc2, %rc3};"""
    else:  # d_latent == 512
        ckv_lane_shift = 4
        ckv_regs = ".reg .b32 %rc0, %rc1, %rc2, %rc3;"
        ckv_copy = """    ld.global.v4.b32 {%rc0, %rc1, %rc2, %rc3}, [%rd_ckv_s];
    st.global.v4.b32 [%rd_ckv_d], {%rc0, %rc1, %rc2, %rc3};
    ld.global.v4.b32 {%rc0, %rc1, %rc2, %rc3}, [%rd_ckv_s+512];
    st.global.v4.b32 [%rd_ckv_d+512], {%rc0, %rc1, %rc2, %rc3};"""

    if d_rope == 32:
        kpe_lane_shift = 1
        kpe_regs = ".reg .b16 %hk0;"
        kpe_copy = """    ld.global.u16 %hk0, [%rd_kpe_s];
    st.global.u16 [%rd_kpe_d], %hk0;"""
    else:  # d_rope == 64 (2 coalesced u16 lanes -> safe for arbitrary odd or even kpe_stride)
        kpe_lane_shift = 1
        kpe_regs = ".reg .b16 %hk0, %hk1;"
        kpe_copy = """    ld.global.u16 %hk0, [%rd_kpe_s];
    ld.global.u16 %hk1, [%rd_kpe_s+64];
    st.global.u16 [%rd_kpe_d], %hk0;
    st.global.u16 [%rd_kpe_d+64], %hk1;"""

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_ckv,
    .param .u64 p_kpe,
    .param .u64 p_ckv_cache,
    .param .u64 p_kpe_cache,
    .param .u64 p_page_table,
    .param .u64 p_kv_lens,
    .param .u32 p_max_blocks,
    .param .u32 p_num_blocks,
    .param .u32 p_kpe_stride
) {{
    .reg .pred %p_skip;
    .reg .s32 %s_len, %s_pos, %s_pblk;
    .reg .u32 %r_b, %r_lane, %r_pos, %r_lblk, %r_off, %r_pblk, %r_maxb, %r_numb, %r_lin, %r_lb, %r_kstride;
    .reg .u64 %rd_tmp, %rd_lb, %rd_pt, %rd_len;
    .reg .u64 %rd_ckv_s, %rd_ckv_d, %rd_kpe_s, %rd_kpe_d;
    {ckv_regs}
    {kpe_regs}

    mov.u32 %r_b, %ctaid.x;
    mov.u32 %r_lane, %tid.x;

    // Load kv_lens[b]; skip if <= 0
    ld.param.u64 %rd_len, [p_kv_lens];
    mul.wide.u32 %rd_tmp, %r_b, 4;
    add.u64 %rd_len, %rd_len, %rd_tmp;
    ld.global.s32 %s_len, [%rd_len];
    setp.le.s32 %p_skip, %s_len, 0;
    @%p_skip bra DONE;

    sub.s32 %s_pos, %s_len, 1;
    mov.b32 %r_pos, %s_pos;
    shr.u32 %r_lblk, %r_pos, {bshift};
    and.b32 %r_off, %r_pos, {bmask};

    ld.param.u32 %r_maxb, [p_max_blocks];
    setp.ge.u32 %p_skip, %r_lblk, %r_maxb;
    @%p_skip bra DONE;

    // Lookup physical block from page_table[b, log_blk]
    mul.wide.u32 %rd_tmp, %r_b, %r_maxb;
    cvt.u64.u32 %rd_lb, %r_lblk;
    add.u64 %rd_tmp, %rd_tmp, %rd_lb;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    ld.param.u64 %rd_pt, [p_page_table];
    add.u64 %rd_pt, %rd_pt, %rd_tmp;
    ld.global.s32 %s_pblk, [%rd_pt];
    setp.lt.s32 %p_skip, %s_pblk, 0;
    @%p_skip bra DONE;
    mov.b32 %r_pblk, %s_pblk;
    ld.param.u32 %r_numb, [p_num_blocks];
    setp.ge.u32 %p_skip, %r_pblk, %r_numb;
    @%p_skip bra DONE;

    shl.b32 %r_lin, %r_pblk, {bshift};
    add.u32 %r_lin, %r_lin, %r_off;

    // Copy c_kv[b, :] -> ckv_cache[lin_slot, :]
    shl.b32 %r_lb, %r_lane, {ckv_lane_shift};
    cvt.u64.u32 %rd_lb, %r_lb;
    ld.param.u64 %rd_ckv_s, [p_ckv];
    mul.wide.u32 %rd_tmp, %r_b, {d_latent * 2};
    add.u64 %rd_ckv_s, %rd_ckv_s, %rd_tmp;
    add.u64 %rd_ckv_s, %rd_ckv_s, %rd_lb;

    ld.param.u64 %rd_ckv_d, [p_ckv_cache];
    mul.wide.u32 %rd_tmp, %r_lin, {d_latent * 2};
    add.u64 %rd_ckv_d, %rd_ckv_d, %rd_tmp;
    add.u64 %rd_ckv_d, %rd_ckv_d, %rd_lb;
{ckv_copy}

    // Copy k_pe[b, 0:d_rope] (with row stride p_kpe_stride) -> kpe_cache[lin_slot, :]
    shl.b32 %r_lb, %r_lane, {kpe_lane_shift};
    cvt.u64.u32 %rd_lb, %r_lb;
    ld.param.u32 %r_kstride, [p_kpe_stride];
    mul.wide.u32 %rd_tmp, %r_b, %r_kstride;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_kpe_s, [p_kpe];
    add.u64 %rd_kpe_s, %rd_kpe_s, %rd_tmp;
    add.u64 %rd_kpe_s, %rd_kpe_s, %rd_lb;

    ld.param.u64 %rd_kpe_d, [p_kpe_cache];
    mul.wide.u32 %rd_tmp, %r_lin, {d_rope * 2};
    add.u64 %rd_kpe_d, %rd_kpe_d, %rd_tmp;
    add.u64 %rd_kpe_d, %rd_kpe_d, %rd_lb;
{kpe_copy}

DONE:
    ret;
}}
"""


def moe_topk_route_and_csr_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill single-CTA DeepSeek-V3 sigmoid Top-K router + deterministic CSR sort.

    Supports arbitrary ``M >= 1``, ``D >= 1``, ``1 <= E <= 256``, and ``1 <= top_k <= E`` with:
      - Exact FP32 router logits ``x @ w_router^T`` and DeepSeek-V3 sigmoid gating ``1 / (1 + exp(-z))``.
      - Deterministic strict-``>`` Top-K selection (lowest expert index breaks ties identically to NumPy).
      - Normalized Top-K routing weights summing to ``1.0`` (clamped denom ``max(sum_w, 1e-12)``).
      - Deterministic counting sort producing CSR ``expert_offsets[E + 1]``,
        ``sorted_token_idx[M * top_k]``, ``sorted_weights[M * top_k]``, and inverse map
        ``tok_to_sorted[M * top_k]`` (zero host sync, ``CUDAGraph``-safe).
    """
    warp_red = "\n".join(emit_warp_reduce_sum("%f_dot", "%f_sh", indent="        "))
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry deepseek_moe_topk_route_and_csr_bf16(
    .param .u64 p_x,
    .param .u64 p_w_router,
    .param .u64 p_tok_experts,
    .param .u64 p_tok_weights,
    .param .u64 p_expert_offsets,
    .param .u64 p_sorted_token_idx,
    .param .u64 p_sorted_weights,
    .param .u64 p_tok_to_sorted,
    .param .u32 p_m,
    .param .u32 p_d,
    .param .u32 p_e,
    .param .u32 p_topk
) {{
    .shared .align 4 .f32 smem_scores[2048];
    .shared .align 4 .u8 smem_used[2048];
    .shared .align 4 .u32 smem_counts[256];
    .shared .align 4 .u32 smem_cursor[256];

    .reg .pred %p_m, %p_e, %p_d, %p_l0, %p_k, %p_gt, %p_t0, %p_i, %p_used, %p_have, %p_take, %p_nan;
    .reg .b16 %h_x;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_m_lim, %r_d_lim, %r_e_lim, %r_topk;
    .reg .u32 %r_m, %r_e, %r_d, %r_k, %r_best_e, %r_i, %r_ntot, %r_acc, %r_cnt, %r_pos, %r_sm_base, %r_u;
    .reg .u64 %rd_x, %rd_w, %rd_x_row, %rd_w_row, %rd_te, %rd_tw, %rd_eo, %rd_sti, %rd_sw, %rd_t2s;
    .reg .u64 %rd_tmp, %rd_p, %rd_sm;
    .reg .f32 %f_dot, %f_sh, %f_x, %f_w, %f_ng, %f_ex, %f_sc, %f_best, %f_v, %f_sumw, %f_den;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;

    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_w, [p_w_router];
    ld.param.u64 %rd_te, [p_tok_experts];
    ld.param.u64 %rd_tw, [p_tok_weights];
    ld.param.u64 %rd_eo, [p_expert_offsets];
    ld.param.u64 %rd_sti, [p_sorted_token_idx];
    ld.param.u64 %rd_sw, [p_sorted_weights];
    ld.param.u64 %rd_t2s, [p_tok_to_sorted];
    ld.param.u32 %r_m_lim, [p_m];
    ld.param.u32 %r_d_lim, [p_d];
    ld.param.u32 %r_e_lim, [p_e];
    ld.param.u32 %r_topk, [p_topk];

    shl.b32 %r_sm_base, %r_warp, 8;
    setp.eq.u32 %p_l0, %r_lane, 0;

    // ------------------------------------------------------------------
    // Phase 1: 8 warps compute router sigmoid logits + deterministic Top-K
    // ------------------------------------------------------------------
    mov.u32 %r_m, %r_warp;
L_TOK:
    setp.lt.u32 %p_m, %r_m, %r_m_lim;
    @!%p_m bra L_PHASE1_DONE;

    mul.wide.u32 %rd_tmp, %r_m, %r_d_lim;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_x_row, %rd_x, %rd_tmp;

    mov.u32 %r_e, 0;
L_EXP_LOGIT:
    setp.lt.u32 %p_e, %r_e, %r_e_lim;
    @!%p_e bra L_EXP_LOGIT_DONE;

    mul.wide.u32 %rd_tmp, %r_e, %r_d_lim;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_w_row, %rd_w, %rd_tmp;

    mov.f32 %f_dot, 0f00000000;
    mov.u32 %r_d, %r_lane;
L_DOT:
    setp.lt.u32 %p_d, %r_d, %r_d_lim;
    @!%p_d bra L_DOT_DONE;
    mul.wide.u32 %rd_tmp, %r_d, 2;
    add.u64 %rd_p, %rd_x_row, %rd_tmp;
    ld.global.u16 %h_x, [%rd_p];
    cvt.f32.bf16 %f_x, %h_x;
    mul.wide.u32 %rd_tmp, %r_d, 4;
    add.u64 %rd_p, %rd_w_row, %rd_tmp;
    ld.global.f32 %f_w, [%rd_p];
    fma.rn.f32 %f_dot, %f_x, %f_w, %f_dot;
    add.u32 %r_d, %r_d, 32;
    bra L_DOT;
L_DOT_DONE:

{warp_red}

    @!%p_l0 bra L_NEXT_EXP;
    // Store raw FP32 logit and clear used flag (sigmoid is strictly monotonic; avoids FP32 saturation ties)
    add.u32 %r_i, %r_sm_base, %r_e;
    mul.wide.u32 %rd_tmp, %r_i, 4;
    mov.u64 %rd_sm, smem_scores;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    st.shared.f32 [%rd_sm], %f_dot;
    cvt.u64.u32 %rd_tmp, %r_i;
    mov.u64 %rd_sm, smem_used;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    st.shared.u8 [%rd_sm], 0;

L_NEXT_EXP:
    add.u32 %r_e, %r_e, 1;
    bra L_EXP_LOGIT;
L_EXP_LOGIT_DONE:

    // Lane 0 performs deterministic strict-greater Top-K on raw logits (with explicit used flags for -inf/NaN),
    // then DeepSeek-V3 sigmoid & normalization (propagating NaN honestly).
    @!%p_l0 bra L_NEXT_TOK;
    mov.f32 %f_sumw, 0f00000000;
    mov.u32 %r_k, 0;
L_TOPK:
    setp.lt.u32 %p_k, %r_k, %r_topk;
    @!%p_k bra L_TOPK_DONE;

    setp.ne.u32 %p_have, 0, 0;
    mov.f32 %f_best, {_NEG_INF_HEX};
    mov.u32 %r_best_e, 0;
    mov.u32 %r_e, 0;
L_SCAN:
    setp.lt.u32 %p_e, %r_e, %r_e_lim;
    @!%p_e bra L_SCAN_DONE;
    add.u32 %r_i, %r_sm_base, %r_e;
    cvt.u64.u32 %rd_tmp, %r_i;
    mov.u64 %rd_sm, smem_used;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    ld.shared.u8 %r_u, [%rd_sm];
    setp.ne.u32 %p_used, %r_u, 0;
    @%p_used bra L_SCAN_NEXT;

    mul.wide.u32 %rd_tmp, %r_i, 4;
    mov.u64 %rd_sm, smem_scores;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    ld.shared.f32 %f_v, [%rd_sm];
    setp.gt.f32 %p_gt, %f_v, %f_best;
    not.pred %p_take, %p_have;
    or.pred %p_take, %p_take, %p_gt;
    selp.f32 %f_best, %f_v, %f_best, %p_take;
    selp.u32 %r_best_e, %r_e, %r_best_e, %p_take;
    setp.eq.u32 %p_have, 0, 0;
L_SCAN_NEXT:
    add.u32 %r_e, %r_e, 1;
    bra L_SCAN;
L_SCAN_DONE:

    // Mark selected expert as used (prevents duplicate selection even on all -inf / NaN rows)
    add.u32 %r_i, %r_sm_base, %r_best_e;
    cvt.u64.u32 %rd_tmp, %r_i;
    mov.u64 %rd_sm, smem_used;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    st.shared.u8 [%rd_sm], 1;

    // DeepSeek-V3 sigmoid weight for selected winner: 1 / (1 + exp(-best_logit)), preserving NaN
    setp.neu.f32 %p_nan, %f_best, %f_best;
    neg.f32 %f_ng, %f_best;
    max.f32 %f_ng, %f_ng, {_CLAMP_EXP_LO_HEX};
    min.f32 %f_ng, %f_ng, {_CLAMP_EXP_HI_HEX};
    mul.rn.f32 %f_ng, %f_ng, {_LOG2E_HEX};
    ex2.approx.f32 %f_ex, %f_ng;
    add.f32 %f_den, %f_ex, 0f3F800000;
    div.rn.f32 %f_sc, 0f3F800000, %f_den;
    selp.f32 %f_sc, %f_best, %f_sc, %p_nan;

    // Store tok_experts[m * topk + k] and unnormalized tok_weights[m * topk + k]
    mad.lo.u32 %r_i, %r_m, %r_topk, %r_k;
    mul.wide.u32 %rd_tmp, %r_i, 4;
    add.u64 %rd_p, %rd_te, %rd_tmp;
    st.global.u32 [%rd_p], %r_best_e;
    add.u64 %rd_p, %rd_tw, %rd_tmp;
    st.global.f32 [%rd_p], %f_sc;
    add.f32 %f_sumw, %f_sumw, %f_sc;

    add.u32 %r_k, %r_k, 1;
    bra L_TOPK;
L_TOPK_DONE:

    // Normalize weights: w /= max(sum_w, 1e-12), preserving NaN if sum_w is NaN
    setp.neu.f32 %p_nan, %f_sumw, %f_sumw;
    max.f32 %f_den, %f_sumw, {_ROUTER_EPS_HEX};
    selp.f32 %f_den, %f_sumw, %f_den, %p_nan;
    mov.u32 %r_k, 0;
L_NORM_W:
    setp.lt.u32 %p_k, %r_k, %r_topk;
    @!%p_k bra L_NEXT_TOK;
    mad.lo.u32 %r_i, %r_m, %r_topk, %r_k;
    mul.wide.u32 %rd_tmp, %r_i, 4;
    add.u64 %rd_p, %rd_tw, %rd_tmp;
    ld.global.f32 %f_v, [%rd_p];
    div.rn.f32 %f_v, %f_v, %f_den;
    st.global.f32 [%rd_p], %f_v;
    add.u32 %r_k, %r_k, 1;
    bra L_NORM_W;

L_NEXT_TOK:
    bar.warp.sync 0xffffffff;
    add.u32 %r_m, %r_m, 8;
    bra L_TOK;
L_PHASE1_DONE:

    // Zero smem_counts[0..255] in parallel and synchronize Phase 1 global writes
    mul.wide.u32 %rd_tmp, %r_tid, 4;
    mov.u64 %rd_sm, smem_counts;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    st.shared.u32 [%rd_sm], 0;
    bar.sync 0;

    // ------------------------------------------------------------------
    // Phase 2: Thread 0 deterministic counting sort + CSR offsets
    // ------------------------------------------------------------------
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra DONE;

    mul.lo.u32 %r_ntot, %r_m_lim, %r_topk;
    mov.u32 %r_i, 0;
L_HIST:
    setp.lt.u32 %p_i, %r_i, %r_ntot;
    @!%p_i bra L_HIST_DONE;
    mul.wide.u32 %rd_tmp, %r_i, 4;
    add.u64 %rd_p, %rd_te, %rd_tmp;
    ld.global.u32 %r_e, [%rd_p];
    mul.wide.u32 %rd_tmp, %r_e, 4;
    mov.u64 %rd_sm, smem_counts;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    ld.shared.u32 %r_cnt, [%rd_sm];
    add.u32 %r_cnt, %r_cnt, 1;
    st.shared.u32 [%rd_sm], %r_cnt;
    add.u32 %r_i, %r_i, 1;
    bra L_HIST;
L_HIST_DONE:

    // Exclusive prefix sum -> expert_offsets[0..E] and smem_cursor[0..E-1]
    mov.u32 %r_acc, 0;
    mov.u32 %r_e, 0;
L_PREFIX:
    setp.lt.u32 %p_e, %r_e, %r_e_lim;
    @!%p_e bra L_PREFIX_DONE;
    mul.wide.u32 %rd_tmp, %r_e, 4;
    add.u64 %rd_p, %rd_eo, %rd_tmp;
    st.global.u32 [%rd_p], %r_acc;
    mov.u64 %rd_sm, smem_cursor;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    st.shared.u32 [%rd_sm], %r_acc;
    mov.u64 %rd_sm, smem_counts;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    ld.shared.u32 %r_cnt, [%rd_sm];
    add.u32 %r_acc, %r_acc, %r_cnt;
    add.u32 %r_e, %r_e, 1;
    bra L_PREFIX;
L_PREFIX_DONE:
    mul.wide.u32 %rd_tmp, %r_e_lim, 4;
    add.u64 %rd_p, %rd_eo, %rd_tmp;
    st.global.u32 [%rd_p], %r_acc;

    // Deterministic CSR scatter in strictly increasing (m, k) order
    mov.u32 %r_i, 0;
    mov.u32 %r_m, 0;
L_SCAT_M:
    setp.lt.u32 %p_m, %r_m, %r_m_lim;
    @!%p_m bra DONE;
    mov.u32 %r_k, 0;
L_SCAT_K:
    setp.lt.u32 %p_k, %r_k, %r_topk;
    @!%p_k bra L_SCAT_M_NEXT;

    mul.wide.u32 %rd_tmp, %r_i, 4;
    add.u64 %rd_p, %rd_te, %rd_tmp;
    ld.global.u32 %r_e, [%rd_p];
    add.u64 %rd_p, %rd_tw, %rd_tmp;
    ld.global.f32 %f_v, [%rd_p];

    mul.wide.u32 %rd_tmp, %r_e, 4;
    mov.u64 %rd_sm, smem_cursor;
    add.u64 %rd_sm, %rd_sm, %rd_tmp;
    ld.shared.u32 %r_pos, [%rd_sm];
    add.u32 %r_cnt, %r_pos, 1;
    st.shared.u32 [%rd_sm], %r_cnt;

    mul.wide.u32 %rd_tmp, %r_pos, 4;
    add.u64 %rd_p, %rd_sti, %rd_tmp;
    st.global.u32 [%rd_p], %r_m;
    add.u64 %rd_p, %rd_sw, %rd_tmp;
    st.global.f32 [%rd_p], %f_v;

    mul.wide.u32 %rd_tmp, %r_i, 4;
    add.u64 %rd_p, %rd_t2s, %rd_tmp;
    st.global.u32 [%rd_p], %r_pos;

    add.u32 %r_i, %r_i, 1;
    add.u32 %r_k, %r_k, 1;
    bra L_SCAT_K;
L_SCAT_M_NEXT:
    add.u32 %r_m, %r_m, 1;
    bra L_SCAT_M;

DONE:
    ret;
}}
"""


def gather_rows_bf16_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill coalesced BF16 row gather ``dst[pos, :] = src[indices[pos], :]``."""
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry deepseek_gather_rows_bf16(
    .param .u64 p_src,
    .param .u64 p_indices,
    .param .u64 p_dst,
    .param .u32 p_d
) {{
    .reg .pred %p_loop, %p_tail, %p_t0, %p_unaligned;
    .reg .b16 %h_t;
    .reg .b32 %r_val;
    .reg .u32 %r_pos, %r_tid, %r_tok, %r_d, %r_pairs, %r_p, %r_odd;
    .reg .u64 %rd_idx, %rd_src_row, %rd_dst_row, %rd_tmp, %rd_ps, %rd_pd, %rd_align;

    mov.u32 %r_pos, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    ld.param.u32 %r_d, [p_d];

    ld.param.u64 %rd_idx, [p_indices];
    mul.wide.u32 %rd_tmp, %r_pos, 4;
    add.u64 %rd_idx, %rd_idx, %rd_tmp;
    ld.global.u32 %r_tok, [%rd_idx];

    mul.wide.u32 %rd_tmp, %r_tok, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_src_row, [p_src];
    add.u64 %rd_src_row, %rd_src_row, %rd_tmp;

    mul.wide.u32 %rd_tmp, %r_pos, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    ld.param.u64 %rd_dst_row, [p_dst];
    add.u64 %rd_dst_row, %rd_dst_row, %rd_tmp;

    // Guard 4B alignment for vectorized b32 path (handles odd D and unaligned 2B slices safely)
    or.b64 %rd_align, %rd_src_row, %rd_dst_row;
    and.b64 %rd_align, %rd_align, 3;
    setp.ne.u64 %p_unaligned, %rd_align, 0;
    @%p_unaligned bra L_COPY_U16_INIT;

    shr.u32 %r_pairs, %r_d, 1;
    mov.u32 %r_p, %r_tid;
L_COPY:
    setp.lt.u32 %p_loop, %r_p, %r_pairs;
    @!%p_loop bra L_TAIL;
    mul.wide.u32 %rd_tmp, %r_p, 4;
    add.u64 %rd_ps, %rd_src_row, %rd_tmp;
    ld.global.b32 %r_val, [%rd_ps];
    add.u64 %rd_pd, %rd_dst_row, %rd_tmp;
    st.global.b32 [%rd_pd], %r_val;
    add.u32 %r_p, %r_p, 256;
    bra L_COPY;

L_TAIL:
    and.b32 %r_odd, %r_d, 1;
    setp.eq.u32 %p_t0, %r_tid, 0;
    setp.ne.u32 %p_tail, %r_odd, 0;
    and.pred %p_tail, %p_tail, %p_t0;
    @!%p_tail bra DONE;
    sub.u32 %r_p, %r_d, 1;
    mul.wide.u32 %rd_tmp, %r_p, 2;
    add.u64 %rd_ps, %rd_src_row, %rd_tmp;
    ld.global.u16 %h_t, [%rd_ps];
    add.u64 %rd_pd, %rd_dst_row, %rd_tmp;
    st.global.u16 [%rd_pd], %h_t;
    bra DONE;

L_COPY_U16_INIT:
    mov.u32 %r_p, %r_tid;
L_COPY_U16:
    setp.lt.u32 %p_loop, %r_p, %r_d;
    @!%p_loop bra DONE;
    mul.wide.u32 %rd_tmp, %r_p, 2;
    add.u64 %rd_ps, %rd_src_row, %rd_tmp;
    ld.global.u16 %h_t, [%rd_ps];
    add.u64 %rd_pd, %rd_dst_row, %rd_tmp;
    st.global.u16 [%rd_pd], %h_t;
    add.u32 %r_p, %r_p, 256;
    bra L_COPY_U16;
DONE:
    ret;
}}
"""


def moe_scatter_combine_bf16_ptx(target: str) -> str:
    """Emit pure-PTX 8.8 zero-spill atomic-free 0-bit deterministic MoE scatter-combine + residual."""
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry deepseek_moe_scatter_combine_bf16(
    .param .u64 p_moe_out,
    .param .u64 p_tok_to_sorted,
    .param .u64 p_sorted_weights,
    .param .u64 p_shared_out,
    .param .u64 p_residual,
    .param .u64 p_out,
    .param .u32 p_d,
    .param .u32 p_topk
) {{
    .reg .pred %p_in, %p_k;
    .reg .b16 %h_v, %h_sh, %h_res, %h_o;
    .reg .u32 %r_col, %r_m, %r_d, %r_topk, %r_k, %r_slot, %r_pos, %r_cta, %r_tid;
    .reg .u64 %rd_moe, %rd_t2s, %rd_sw, %rd_sh, %rd_res, %rd_out;
    .reg .u64 %rd_tmp, %rd_col2, %rd_row2, %rd_p;
    .reg .f32 %f_acc, %f_w, %f_v, %f_sh, %f_res;

    mov.u32 %r_m, %ctaid.x;
    mov.u32 %r_cta, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %r_col, %r_cta, 256, %r_tid;
    ld.param.u32 %r_d, [p_d];
    setp.lt.u32 %p_in, %r_col, %r_d;
    @!%p_in bra DONE;

    ld.param.u32 %r_topk, [p_topk];
    ld.param.u64 %rd_moe, [p_moe_out];
    ld.param.u64 %rd_t2s, [p_tok_to_sorted];
    ld.param.u64 %rd_sw, [p_sorted_weights];
    ld.param.u64 %rd_sh, [p_shared_out];
    ld.param.u64 %rd_res, [p_residual];
    ld.param.u64 %rd_out, [p_out];

    mul.wide.u32 %rd_col2, %r_col, 2;
    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_k, 0;
L_COMB:
    setp.lt.u32 %p_k, %r_k, %r_topk;
    @!%p_k bra L_COMB_DONE;

    mad.lo.u32 %r_slot, %r_m, %r_topk, %r_k;
    mul.wide.u32 %rd_tmp, %r_slot, 4;
    add.u64 %rd_p, %rd_t2s, %rd_tmp;
    ld.global.u32 %r_pos, [%rd_p];

    mul.wide.u32 %rd_tmp, %r_pos, 4;
    add.u64 %rd_p, %rd_sw, %rd_tmp;
    ld.global.f32 %f_w, [%rd_p];

    mul.wide.u32 %rd_tmp, %r_pos, %r_d;
    shl.b64 %rd_tmp, %rd_tmp, 1;
    add.u64 %rd_p, %rd_moe, %rd_tmp;
    add.u64 %rd_p, %rd_p, %rd_col2;
    ld.global.u16 %h_v, [%rd_p];
    cvt.f32.bf16 %f_v, %h_v;

    fma.rn.f32 %f_acc, %f_w, %f_v, %f_acc;
    add.u32 %r_k, %r_k, 1;
    bra L_COMB;
L_COMB_DONE:

    mul.wide.u32 %rd_row2, %r_m, %r_d;
    shl.b64 %rd_row2, %rd_row2, 1;
    add.u64 %rd_row2, %rd_row2, %rd_col2;

    add.u64 %rd_p, %rd_sh, %rd_row2;
    ld.global.u16 %h_sh, [%rd_p];
    cvt.f32.bf16 %f_sh, %h_sh;

    add.u64 %rd_p, %rd_res, %rd_row2;
    ld.global.u16 %h_res, [%rd_p];
    cvt.f32.bf16 %f_res, %h_res;

    add.f32 %f_acc, %f_acc, %f_sh;
    add.f32 %f_acc, %f_acc, %f_res;

    cvt.rn.bf16.f32 %h_o, %f_acc;
    add.u64 %rd_p, %rd_out, %rd_row2;
    st.global.u16 [%rd_p], %h_o;
DONE:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# Kernel Compilation, Preflight & Launchers
# ---------------------------------------------------------------------------


def compile_helper_kernels(
    target: str,
    *,
    mla_shapes: tuple[tuple[int, int, int], ...] = ((128, 32, 16), (512, 64, 16)),
) -> list[dict[str, Any]]:
    """Compile all pure-PTX 8.8 helper kernels for ``target`` enforcing ``0 B`` spills and ``fence_lint``."""
    import sleek_ptx

    specs: list[tuple[str, str]] = [
        ("rms_norm_bf16", rms_norm_bf16_ptx(target)),
        ("swiglu_bf16", swiglu_bf16_ptx(target)),
        ("residual_add_bf16", residual_add_bf16_ptx(target)),
        ("moe_topk_route_and_csr", moe_topk_route_and_csr_ptx(target)),
        ("gather_rows_bf16", gather_rows_bf16_ptx(target)),
        ("moe_scatter_combine_bf16", moe_scatter_combine_bf16_ptx(target)),
    ]
    for dl, dr, bs in mla_shapes:
        specs.append(
            (
                f"mla_append_kv_dl{dl}_dr{dr}_bs{bs}",
                mla_append_kv_ptx(target, d_latent=dl, d_rope=dr, block_size=bs),
            )
        )

    out: list[dict[str, Any]] = []
    for name, ptx in specs:
        reports = sleek_ptx.lint_text(ptx)
        verdict = sleek_ptx.verdict(reports)
        diags = sleek_ptx.diagnostics(reports)
        cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        out.append(
            {
                "name": name,
                "target": target,
                "regs": int(stats.get("regs", 0)),
                "stack_bytes": int(stats.get("stack_bytes", 0)),
                "spill_stores": int(stats.get("spill_stores", 0)),
                "spill_loads": int(stats.get("spill_loads", 0)),
                "smem_bytes": int(stats.get("smem_bytes", 0)),
                "cubin_bytes": len(cubin),
                "fence_lint_verdict": verdict,
                "fence_lint_diagnostics": len(diags),
            }
        )
    return out


def _get_helper_kernel(
    key_tag: str,
    target: str,
    entry_name: str,
    ptx_fn: Callable[[], str],
    extra_key: tuple[Any, ...] = (),
) -> NativeKernel:
    def _compile() -> bytes:
        ptx = ptx_fn()
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "deepseek_v3_block",
        (key_tag, target, *extra_key),
        entry_name,
        _compile,
    )


def rms_norm_bf16(
    x: Any,
    weight: Any,
    *,
    eps: float = 1e-6,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Launch pure-PTX deterministic BF16 RMSNorm on ``x: [M, D]``, ``weight: [D]``."""
    if len(x.shape) != 2 or len(weight.shape) != 1:
        raise ValueError(f"rms_norm_bf16 expects x [M, D] and weight [D], got {tuple(x.shape)}, {tuple(weight.shape)}")
    M, D = (int(v) for v in x.shape)
    if int(weight.shape[0]) != D or M <= 0 or D <= 0:
        raise ValueError(f"rms_norm_bf16 shape mismatch: x={(M, D)}, weight={tuple(weight.shape)}")
    _check_cuda_tensor("x", x, ("bfloat16",), "rms_norm_bf16")
    _check_cuda_tensor("weight", weight, ("bfloat16",), "rms_norm_bf16")
    if out is None:
        out = alloc_like(x, (M, D), dtype="bfloat16")
    else:
        if tuple(int(v) for v in out.shape) != (M, D):
            raise ValueError(f"rms_norm_bf16: out shape {tuple(out.shape)} != {(M, D)}")
        _check_cuda_tensor("out", out, ("bfloat16",), "rms_norm_bf16")

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=x, stream=stream)
    nk = _get_helper_kernel(
        "rms_norm_bf16",
        eff_target,
        "deepseek_rms_norm_bf16",
        lambda: rms_norm_bf16_ptx(eff_target),
    )
    nk.launch(
        grid=(M, 1, 1),
        block=(256, 1, 1),
        args=[x, weight, out, ("u32", D), ("f32", float(eps))],
        stream=eff_stream,
    )
    return out


def swiglu_bf16(
    gate: Any,
    up: Any,
    *,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Launch pure-PTX BF16 SwiGLU ``silu(gate) * up``."""
    if tuple(int(v) for v in gate.shape) != tuple(int(v) for v in up.shape):
        raise ValueError(f"swiglu_bf16 shape mismatch: gate={tuple(gate.shape)}, up={tuple(up.shape)}")
    _check_cuda_tensor("gate", gate, ("bfloat16",), "swiglu_bf16")
    _check_cuda_tensor("up", up, ("bfloat16",), "swiglu_bf16")
    shp = tuple(int(v) for v in gate.shape)
    if out is None:
        out = alloc_like(gate, shp, dtype="bfloat16")
    else:
        if tuple(int(v) for v in out.shape) != shp:
            raise ValueError(f"swiglu_bf16: out shape {tuple(out.shape)} != {shp}")
        _check_cuda_tensor("out", out, ("bfloat16",), "swiglu_bf16")

    n = int(math.prod(shp))
    if n == 0:
        return out
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=gate, stream=stream)
    nk = _get_helper_kernel(
        "swiglu_bf16",
        eff_target,
        "deepseek_swiglu_bf16",
        lambda: swiglu_bf16_ptx(eff_target),
    )
    nk.launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[gate, up, out, ("u32", n)],
        stream=eff_stream,
    )
    return out


def residual_add_bf16(
    a: Any,
    b: Any,
    *,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Launch pure-PTX BF16 residual add ``a + b -> out``."""
    if tuple(int(v) for v in a.shape) != tuple(int(v) for v in b.shape):
        raise ValueError(f"residual_add_bf16 shape mismatch: a={tuple(a.shape)}, b={tuple(b.shape)}")
    _check_cuda_tensor("a", a, ("bfloat16",), "residual_add_bf16")
    _check_cuda_tensor("b", b, ("bfloat16",), "residual_add_bf16")
    shp = tuple(int(v) for v in a.shape)
    if out is None:
        out = alloc_like(a, shp, dtype="bfloat16")
    else:
        if tuple(int(v) for v in out.shape) != shp:
            raise ValueError(f"residual_add_bf16: out shape {tuple(out.shape)} != {shp}")
        _check_cuda_tensor("out", out, ("bfloat16",), "residual_add_bf16")

    n = int(math.prod(shp))
    if n == 0:
        return out
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=a, stream=stream)
    nk = _get_helper_kernel(
        "residual_add_bf16",
        eff_target,
        "deepseek_residual_add_bf16",
        lambda: residual_add_bf16_ptx(eff_target),
    )
    nk.launch(
        grid=((n + 255) // 256, 1, 1),
        block=(256, 1, 1),
        args=[a, b, out, ("u32", n)],
        stream=eff_stream,
    )
    return out


def mla_append_kv(
    c_kv: Any,
    k_pe: Any,
    mla_cache: MLACache,
    page_table: Any,
    kv_lens: Any,
    *,
    target: str | None = None,
    stream: Any = None,
) -> None:
    """Append ``c_kv [B, D_latent]`` and ``k_pe [B, >= D_rope]`` into paged ``MLACache`` with zero host sync."""
    if len(c_kv.shape) != 2 or len(k_pe.shape) != 2:
        raise ValueError(f"mla_append_kv expects 2-D c_kv and k_pe, got {tuple(c_kv.shape)}, {tuple(k_pe.shape)}")
    B, d_latent = (int(v) for v in c_kv.shape)
    B_k, kpe_stride = (int(v) for v in k_pe.shape)
    if B_k != B or d_latent != mla_cache.d_latent or kpe_stride < mla_cache.d_rope:
        raise ValueError(
            f"mla_append_kv shape mismatch: c_kv={tuple(c_kv.shape)}, k_pe={tuple(k_pe.shape)}, "
            f"cache=(d_latent={mla_cache.d_latent}, d_rope={mla_cache.d_rope})"
        )
    if len(page_table.shape) != 2 or int(page_table.shape[0]) != B:
        raise ValueError(f"mla_append_kv: page_table shape {tuple(page_table.shape)} incompatible with B={B}")
    if len(kv_lens.shape) != 1 or int(kv_lens.shape[0]) != B:
        raise ValueError(f"mla_append_kv: kv_lens shape {tuple(kv_lens.shape)} incompatible with B={B}")

    _check_cuda_tensor("c_kv", c_kv, ("bfloat16",), "mla_append_kv")
    _check_cuda_tensor("k_pe", k_pe, ("bfloat16",), "mla_append_kv")
    _check_cuda_tensor("page_table", page_table, ("int32",), "mla_append_kv")
    _check_cuda_tensor("kv_lens", kv_lens, ("int32",), "mla_append_kv")
    if int(c_kv.data_ptr()) % 16 != 0 or int(mla_cache.ckv_cache.data_ptr()) % 16 != 0:
        raise ValueError("mla_append_kv: c_kv and mla_cache.ckv_cache must be 16-byte aligned")
    if B == 0:
        return

    max_blocks = int(page_table.shape[1])
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=c_kv, stream=stream)
    dl, dr, bs = mla_cache.d_latent, mla_cache.d_rope, mla_cache.block_size
    entry = f"deepseek_mla_append_kv_bf16_dl{dl}_dr{dr}_bs{bs}"
    nk = _get_helper_kernel(
        "mla_append_kv",
        eff_target,
        entry,
        lambda: mla_append_kv_ptx(eff_target, d_latent=dl, d_rope=dr, block_size=bs),
        extra_key=(dl, dr, bs),
    )
    nk.launch(
        grid=(B, 1, 1),
        block=(32, 1, 1),
        args=[
            c_kv,
            k_pe,
            mla_cache.ckv_cache,
            mla_cache.kpe_cache,
            page_table,
            kv_lens,
            ("u32", max_blocks),
            ("u32", mla_cache.num_blocks),
            ("u32", kpe_stride),
        ],
        stream=eff_stream,
    )


def moe_topk_route_and_csr(
    x: Any,
    w_router: Any,
    *,
    top_k: int,
    tok_experts: Any = None,
    tok_weights: Any = None,
    expert_offsets: Any = None,
    sorted_token_idx: Any = None,
    sorted_weights: Any = None,
    tok_to_sorted: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> tuple[Any, Any, Any, Any]:
    """Run single-CTA DeepSeek-V3 sigmoid Top-K router + deterministic CSR sort with zero host sync.

    Returns ``(expert_offsets [E+1], sorted_token_idx [M*top_k], sorted_weights [M*top_k], tok_to_sorted [M*top_k])``.
    """
    if len(x.shape) != 2 or len(w_router.shape) != 2:
        raise ValueError(f"moe_topk_route_and_csr expects 2-D x and w_router, got {tuple(x.shape)}, {tuple(w_router.shape)}")
    M, D = (int(v) for v in x.shape)
    E, Dw = (int(v) for v in w_router.shape)
    K = int(top_k)
    if Dw != D or M <= 0 or D <= 0 or E <= 0 or E > _MAX_ROUTER_EXPERTS or K <= 0 or K > E:
        raise ValueError(f"moe_topk_route_and_csr invalid dims: x={(M, D)}, w_router={(E, Dw)}, top_k={K}")
    _check_cuda_tensor("x", x, ("bfloat16",), "moe_topk_route_and_csr")
    _check_cuda_tensor("w_router", w_router, ("float32",), "moe_topk_route_and_csr")

    M_tot = M * K

    def _validate_or_alloc(buf: Any, name: str, shape: tuple[int, ...], dt: str) -> Any:
        if buf is None:
            return alloc_like(x, shape, dtype=dt)
        if tuple(int(v) for v in buf.shape) != shape:
            raise ValueError(f"moe_topk_route_and_csr: {name} shape {tuple(buf.shape)} != {shape}")
        _check_cuda_tensor(name, buf, (dt,), "moe_topk_route_and_csr")
        return buf

    tok_experts = _validate_or_alloc(tok_experts, "tok_experts", (M_tot,), "int32")
    tok_weights = _validate_or_alloc(tok_weights, "tok_weights", (M_tot,), "float32")
    expert_offsets = _validate_or_alloc(expert_offsets, "expert_offsets", (E + 1,), "int32")
    sorted_token_idx = _validate_or_alloc(sorted_token_idx, "sorted_token_idx", (M_tot,), "int32")
    sorted_weights = _validate_or_alloc(sorted_weights, "sorted_weights", (M_tot,), "float32")
    tok_to_sorted = _validate_or_alloc(tok_to_sorted, "tok_to_sorted", (M_tot,), "int32")

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=x, stream=stream)
    nk = _get_helper_kernel(
        "moe_topk_route_and_csr",
        eff_target,
        "deepseek_moe_topk_route_and_csr_bf16",
        lambda: moe_topk_route_and_csr_ptx(eff_target),
    )
    nk.launch(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[
            x,
            w_router,
            tok_experts,
            tok_weights,
            expert_offsets,
            sorted_token_idx,
            sorted_weights,
            tok_to_sorted,
            ("u32", M),
            ("u32", D),
            ("u32", E),
            ("u32", K),
        ],
        stream=eff_stream,
    )
    return expert_offsets, sorted_token_idx, sorted_weights, tok_to_sorted


def gather_rows_bf16(
    src: Any,
    indices: Any,
    *,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Gather rows ``out[pos, :] = src[indices[pos], :]`` in BF16 with zero host sync."""
    if len(src.shape) != 2 or len(indices.shape) != 1:
        raise ValueError(f"gather_rows_bf16 expects src [M, D] and indices [N], got {tuple(src.shape)}, {tuple(indices.shape)}")
    _, D = (int(v) for v in src.shape)
    N = int(indices.shape[0])
    _check_cuda_tensor("src", src, ("bfloat16",), "gather_rows_bf16")
    _check_cuda_tensor("indices", indices, ("int32",), "gather_rows_bf16")
    if out is None:
        out = alloc_like(src, (N, D), dtype="bfloat16")
    else:
        if tuple(int(v) for v in out.shape) != (N, D):
            raise ValueError(f"gather_rows_bf16: out shape {tuple(out.shape)} != {(N, D)}")
        _check_cuda_tensor("out", out, ("bfloat16",), "gather_rows_bf16")
    if N == 0 or D == 0:
        return out

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=src, stream=stream)
    nk = _get_helper_kernel(
        "gather_rows_bf16",
        eff_target,
        "deepseek_gather_rows_bf16",
        lambda: gather_rows_bf16_ptx(eff_target),
    )
    nk.launch(
        grid=(N, 1, 1),
        block=(256, 1, 1),
        args=[src, indices, out, ("u32", D)],
        stream=eff_stream,
    )
    return out


def moe_scatter_combine_bf16(
    moe_out: Any,
    tok_to_sorted: Any,
    sorted_weights: Any,
    shared_out: Any,
    residual: Any,
    *,
    top_k: int,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
) -> Any:
    """Deterministically combine weighted routed MoE outputs + shared expert + residual (zero atomics)."""
    if len(shared_out.shape) != 2 or len(residual.shape) != 2 or len(moe_out.shape) != 2:
        raise ValueError("moe_scatter_combine_bf16 expects 2-D moe_out, shared_out, and residual")
    M, D = (int(v) for v in shared_out.shape)
    K = int(top_k)
    if K <= 0:
        raise ValueError(f"moe_scatter_combine_bf16: top_k must be > 0, got {K}")
    if tuple(int(v) for v in residual.shape) != (M, D) or tuple(int(v) for v in moe_out.shape) != (M * K, D):
        raise ValueError(
            f"moe_scatter_combine_bf16 shape mismatch: moe_out={tuple(moe_out.shape)}, "
            f"shared_out={(M, D)}, residual={tuple(residual.shape)}, top_k={K}"
        )
    if tuple(int(v) for v in tok_to_sorted.shape) != (M * K,):
        raise ValueError(f"moe_scatter_combine_bf16: tok_to_sorted shape {tuple(tok_to_sorted.shape)} != {(M * K,)}")
    if tuple(int(v) for v in sorted_weights.shape) != (M * K,):
        raise ValueError(f"moe_scatter_combine_bf16: sorted_weights shape {tuple(sorted_weights.shape)} != {(M * K,)}")
    _check_cuda_tensor("moe_out", moe_out, ("bfloat16",), "moe_scatter_combine_bf16")
    _check_cuda_tensor("tok_to_sorted", tok_to_sorted, ("int32",), "moe_scatter_combine_bf16")
    _check_cuda_tensor("sorted_weights", sorted_weights, ("float32",), "moe_scatter_combine_bf16")
    _check_cuda_tensor("shared_out", shared_out, ("bfloat16",), "moe_scatter_combine_bf16")
    _check_cuda_tensor("residual", residual, ("bfloat16",), "moe_scatter_combine_bf16")
    if out is None:
        out = alloc_like(shared_out, (M, D), dtype="bfloat16")
    else:
        if tuple(int(v) for v in out.shape) != (M, D):
            raise ValueError(f"moe_scatter_combine_bf16: out shape {tuple(out.shape)} != {(M, D)}")
        _check_cuda_tensor("out", out, ("bfloat16",), "moe_scatter_combine_bf16")
    if M == 0 or D == 0:
        return out

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=shared_out, stream=stream)
    nk = _get_helper_kernel(
        "moe_scatter_combine_bf16",
        eff_target,
        "deepseek_moe_scatter_combine_bf16",
        lambda: moe_scatter_combine_bf16_ptx(eff_target),
    )
    nk.launch(
        grid=(M, (D + 255) // 256, 1),
        block=(256, 1, 1),
        args=[moe_out, tok_to_sorted, sorted_weights, shared_out, residual, out, ("u32", D), ("u32", K)],
        stream=eff_stream,
    )
    return out


# ---------------------------------------------------------------------------
# Static Decode Scratch Buffers & DeepSeekV3Block
# ---------------------------------------------------------------------------


@dataclass
class _DecodeScratch:
    """Pre-allocated static GPU scratch buffers for a fixed batch size ``B`` (0 allocs per step)."""

    batch_size: int
    h1: Any
    h1_fp8: Any
    h1_scale: Any
    q_nope_2d: Any
    q_nope: Any
    q_pe_2d: Any
    q_pe: Any
    c_kv: Any
    k_pe_pad: Any
    attn_out: Any
    attn_out_2d: Any
    attn_fp8: Any
    attn_scale: Any
    o_proj: Any
    h_res1: Any
    h2: Any
    tok_experts: Any
    tok_weights: Any
    expert_offsets: Any
    sorted_token_idx: Any
    sorted_weights: Any
    tok_to_sorted: Any
    x_routed: Any
    x_routed_fp8: Any
    x_routed_scale: Any
    moe_gate: Any
    moe_up: Any
    moe_act: Any
    moe_act_fp8: Any
    moe_act_scale: Any
    moe_down: Any
    h2_fp8: Any
    h2_scale: Any
    sh_gate: Any
    sh_up: Any
    sh_act: Any
    sh_act_fp8: Any
    sh_act_scale: Any
    sh_down: Any
    out: Any

    @property
    def nbytes(self) -> int:
        seen: set[int] = set()
        total = 0
        for field in (
            self.h1, self.h1_fp8, self.h1_scale, self.q_nope_2d, self.q_pe_2d,
            self.c_kv, self.k_pe_pad, self.attn_out, self.attn_fp8, self.attn_scale,
            self.o_proj, self.h_res1, self.h2, self.tok_experts, self.tok_weights,
            self.expert_offsets, self.sorted_token_idx, self.sorted_weights, self.tok_to_sorted,
            self.x_routed, self.x_routed_fp8, self.x_routed_scale,
            self.moe_gate, self.moe_up, self.moe_act, self.moe_act_fp8, self.moe_act_scale,
            self.moe_down, self.h2_fp8, self.h2_scale,
            self.sh_gate, self.sh_up, self.sh_act, self.sh_act_fp8, self.sh_act_scale,
            self.sh_down, self.out,
        ):
            ptr = int(field.data_ptr())
            if ptr not in seen:
                seen.add(ptr)
                total += int(field.numel()) * int(field.element_size())
        return total


class DeepSeekV3Block:
    """Zero-PyTorch DeepSeek-V3/R1 Blackwell Transformer Block (Absorbed MLA + FP8 MoE + Shared Expert).

    All linear weights are quantized in FP8 ``E4M3FN`` with ``128x128`` FP32 block scales; RMSNorm
    weights are BF16; router weights are FP32. Static decode scratch buffers are pre-allocated per
    batch size so ``forward_decode`` and ``capture_decode_graph`` perform **0 allocations** and
    **0 host synchronizations** per decode step.
    """

    def __init__(
        self,
        config: DeepSeekV3BlockConfig,
        *,
        weights: dict[str, Any],
        target: str | None = None,
    ) -> None:
        self.config = config
        self.target = target
        self.w_norm1 = weights["w_norm1"]
        self.w_norm2 = weights["w_norm2"]
        self.w_router = weights["w_router"]

        self.w_q_nope, self.s_q_nope = weights["w_q_nope"]
        self.w_q_pe, self.s_q_pe = weights["w_q_pe"]
        self.w_kv_lat, self.s_kv_lat = weights["w_kv_lat"]
        self.w_k_pe, self.s_k_pe = weights["w_k_pe"]
        self.w_o, self.s_o = weights["w_o"]

        self.w_gate_experts, self.s_gate_experts = weights["w_gate_experts"]
        self.w_up_experts, self.s_up_experts = weights["w_up_experts"]
        self.w_down_experts, self.s_down_experts = weights["w_down_experts"]

        self.w_shared_gate, self.s_shared_gate = weights["w_shared_gate"]
        self.w_shared_up, self.s_shared_up = weights["w_shared_up"]
        self.w_shared_down, self.s_shared_down = weights["w_shared_down"]

        self._scratch_by_batch: dict[int, _DecodeScratch] = {}

    @classmethod
    def from_random(
        cls,
        config: DeepSeekV3BlockConfig,
        *,
        seed: int = 42,
        target: str | None = None,
    ) -> DeepSeekV3Block:
        """Create a randomly initialized ``DeepSeekV3Block`` quantized to FP8 ``128x128`` on CUDA."""
        import sleek

        rng = np.random.default_rng(int(seed))
        D = config.hidden_size
        H = config.num_heads
        Dl = config.kv_lora_rank
        Dr = config.qk_rope_head_dim
        Dr_pad = config.k_pe_padded_dim
        E = config.num_experts
        Im = config.moe_intermediate_size
        Is = config.shared_intermediate_size

        def _q_weight(
            shape: tuple[int, ...],
            fan_in: int,
            *,
            scale_mult: float = 1.0,
            zero_tail_rows: int = 0,
        ) -> tuple[Any, Any]:
            std = float(scale_mult) / math.sqrt(float(fan_in))
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
            if zero_tail_rows > 0:
                arr[zero_tail_rows:, :] = 0.0
            t_bf16 = _to_cuda_bf16(arr)
            return quantize_fp8_128x128(t_bf16, target=target)

        w_norm1 = _to_cuda_bf16(1.0 + rng.normal(0.0, 0.05, size=(D,)).astype(np.float32))
        w_norm2 = _to_cuda_bf16(1.0 + rng.normal(0.0, 0.05, size=(D,)).astype(np.float32))
        w_router_np = rng.normal(0.0, 1.0 / math.sqrt(float(D)), size=(E, D)).astype(np.float32)
        w_router = sleek.from_numpy(w_router_np).to("cuda")

        # Residual-branch output projections use standard Transformer 0.5 / sqrt(fan_in) scaling
        weights = {
            "w_norm1": w_norm1,
            "w_norm2": w_norm2,
            "w_router": w_router,
            "w_q_nope": _q_weight((H * Dl, D), D),
            "w_q_pe": _q_weight((H * Dr, D), D),
            "w_kv_lat": _q_weight((Dl, D), D),
            "w_k_pe": _q_weight((Dr_pad, D), D, zero_tail_rows=Dr),
            "w_o": _q_weight((D, H * Dl), H * Dl, scale_mult=0.5),
            "w_gate_experts": _q_weight((E, Im, D), D),
            "w_up_experts": _q_weight((E, Im, D), D),
            "w_down_experts": _q_weight((E, D, Im), Im, scale_mult=0.5),
            "w_shared_gate": _q_weight((Is, D), D),
            "w_shared_up": _q_weight((Is, D), D),
            "w_shared_down": _q_weight((D, Is), Is, scale_mult=0.5),
        }
        cuda.synchronize()
        return cls(config, weights=weights, target=target)

    @property
    def weight_bytes(self) -> int:
        """Total CUDA VRAM bytes held by quantized FP8 weights, scales, norms, and router."""
        tensors = (
            self.w_norm1, self.w_norm2, self.w_router,
            self.w_q_nope, self.s_q_nope, self.w_q_pe, self.s_q_pe,
            self.w_kv_lat, self.s_kv_lat, self.w_k_pe, self.s_k_pe,
            self.w_o, self.s_o,
            self.w_gate_experts, self.s_gate_experts,
            self.w_up_experts, self.s_up_experts,
            self.w_down_experts, self.s_down_experts,
            self.w_shared_gate, self.s_shared_gate,
            self.w_shared_up, self.s_shared_up,
            self.w_shared_down, self.s_shared_down,
        )
        return sum(int(t.numel()) * int(t.element_size()) for t in tensors)

    def prepare_decode_scratch(self, batch_size: int) -> _DecodeScratch:
        """Pre-allocate (or retrieve cached) static GPU scratch buffers for batch size ``B``."""
        import sleek

        B = int(batch_size)
        if B <= 0:
            raise ValueError(f"batch_size must be > 0, got {B}")
        hit = self._scratch_by_batch.get(B)
        if hit is not None:
            return hit

        c = self.config
        D = c.hidden_size
        H = c.num_heads
        Dl = c.kv_lora_rank
        Dr = c.qk_rope_head_dim
        Dr_pad = c.k_pe_padded_dim
        E = c.num_experts
        K = c.top_k
        Im = c.moe_intermediate_size
        Is = c.shared_intermediate_size
        M_tot = B * K

        bf16 = sleek.bfloat16
        fp8 = sleek.float8_e4m3fn
        f32 = sleek.float32
        i32 = sleek.int32

        q_nope_2d = sleek.empty((B, H * Dl), dtype=bf16, device="cuda")
        q_pe_2d = sleek.empty((B, H * Dr), dtype=bf16, device="cuda")
        attn_out = sleek.empty((B, H, Dl), dtype=bf16, device="cuda")

        scratch = _DecodeScratch(
            batch_size=B,
            h1=sleek.empty((B, D), dtype=bf16, device="cuda"),
            h1_fp8=sleek.empty((B, D), dtype=fp8, device="cuda"),
            h1_scale=sleek.empty((B, D // 128), dtype=f32, device="cuda"),
            q_nope_2d=q_nope_2d,
            q_nope=q_nope_2d.reshape((B, H, Dl)),
            q_pe_2d=q_pe_2d,
            q_pe=q_pe_2d.reshape((B, H, Dr)),
            c_kv=sleek.empty((B, Dl), dtype=bf16, device="cuda"),
            k_pe_pad=sleek.empty((B, Dr_pad), dtype=bf16, device="cuda"),
            attn_out=attn_out,
            attn_out_2d=attn_out.reshape((B, H * Dl)),
            attn_fp8=sleek.empty((B, H * Dl), dtype=fp8, device="cuda"),
            attn_scale=sleek.empty((B, (H * Dl) // 128), dtype=f32, device="cuda"),
            o_proj=sleek.empty((B, D), dtype=bf16, device="cuda"),
            h_res1=sleek.empty((B, D), dtype=bf16, device="cuda"),
            h2=sleek.empty((B, D), dtype=bf16, device="cuda"),
            tok_experts=sleek.empty((M_tot,), dtype=i32, device="cuda"),
            tok_weights=sleek.empty((M_tot,), dtype=f32, device="cuda"),
            expert_offsets=sleek.empty((E + 1,), dtype=i32, device="cuda"),
            sorted_token_idx=sleek.empty((M_tot,), dtype=i32, device="cuda"),
            sorted_weights=sleek.empty((M_tot,), dtype=f32, device="cuda"),
            tok_to_sorted=sleek.empty((M_tot,), dtype=i32, device="cuda"),
            x_routed=sleek.empty((M_tot, D), dtype=bf16, device="cuda"),
            x_routed_fp8=sleek.empty((M_tot, D), dtype=fp8, device="cuda"),
            x_routed_scale=sleek.empty((M_tot, D // 128), dtype=f32, device="cuda"),
            moe_gate=sleek.empty((M_tot, Im), dtype=bf16, device="cuda"),
            moe_up=sleek.empty((M_tot, Im), dtype=bf16, device="cuda"),
            moe_act=sleek.empty((M_tot, Im), dtype=bf16, device="cuda"),
            moe_act_fp8=sleek.empty((M_tot, Im), dtype=fp8, device="cuda"),
            moe_act_scale=sleek.empty((M_tot, Im // 128), dtype=f32, device="cuda"),
            moe_down=sleek.empty((M_tot, D), dtype=bf16, device="cuda"),
            h2_fp8=sleek.empty((B, D), dtype=fp8, device="cuda"),
            h2_scale=sleek.empty((B, D // 128), dtype=f32, device="cuda"),
            sh_gate=sleek.empty((B, Is), dtype=bf16, device="cuda"),
            sh_up=sleek.empty((B, Is), dtype=bf16, device="cuda"),
            sh_act=sleek.empty((B, Is), dtype=bf16, device="cuda"),
            sh_act_fp8=sleek.empty((B, Is), dtype=fp8, device="cuda"),
            sh_act_scale=sleek.empty((B, Is // 128), dtype=f32, device="cuda"),
            sh_down=sleek.empty((B, D), dtype=bf16, device="cuda"),
            out=sleek.empty((B, D), dtype=bf16, device="cuda"),
        )
        self._scratch_by_batch[B] = scratch
        return scratch

    def forward_decode(
        self,
        x_bf16: Any,
        mla_cache: MLACache,
        page_table: Any,
        kv_lens: Any,
        *,
        out: Any = None,
        target: str | None = None,
        stream: Any = None,
        ab_stages: int | None = None,
    ) -> Any:
        """Execute one full DeepSeek-V3/R1 absorbed decode Transformer block (zero allocs once prepared).

        Appends each sequence's compressed latent ``(c_kv[b], k_pe[b])`` at logical cache position
        ``pos = kv_lens[b] - 1`` (non-mutating ``kv_lens``), runs absorbed ``mla_paged_decode`` over
        ``[0 .. kv_lens[b] - 1]``, O-projection, residual + RMSNorm2, GPU sigmoid Top-K router + CSR
        gather, FP8 blockwise grouped MoE FFN + FP8 blockwise shared dense expert, and deterministic
        atomic-free scatter-combine + residual.
        """
        c = self.config
        if len(x_bf16.shape) != 2 or int(x_bf16.shape[1]) != c.hidden_size:
            raise ValueError(
                f"forward_decode expects x_bf16 [B, {c.hidden_size}], got {tuple(x_bf16.shape)}"
            )
        B = int(x_bf16.shape[0])
        if B <= 0:
            raise ValueError(f"forward_decode expects B > 0, got {B}")
        _check_cuda_tensor("x_bf16", x_bf16, ("bfloat16",), "forward_decode")
        if len(page_table.shape) != 2 or int(page_table.shape[0]) != B:
            raise ValueError(f"forward_decode: page_table shape {tuple(page_table.shape)} incompatible with B={B}")
        if len(kv_lens.shape) != 1 or int(kv_lens.shape[0]) != B:
            raise ValueError(f"forward_decode: kv_lens shape {tuple(kv_lens.shape)} incompatible with B={B}")
        _check_cuda_tensor("page_table", page_table, ("int32",), "forward_decode")
        _check_cuda_tensor("kv_lens", kv_lens, ("int32",), "forward_decode")
        if (
            mla_cache.d_latent != c.kv_lora_rank
            or mla_cache.d_rope != c.qk_rope_head_dim
            or mla_cache.block_size != c.block_size
        ):
            raise ValueError(
                f"forward_decode: mla_cache {(mla_cache.d_latent, mla_cache.d_rope, mla_cache.block_size)} "
                f"!= config {(c.kv_lora_rank, c.qk_rope_head_dim, c.block_size)}"
            )
        if out is not None:
            if tuple(int(v) for v in out.shape) != (B, c.hidden_size):
                raise ValueError(f"forward_decode: out shape {tuple(out.shape)} != {(B, c.hidden_size)}")
            _check_cuda_tensor("out", out, ("bfloat16",), "forward_decode")
        eff_target = target if target is not None else self.target
        s = self.prepare_decode_scratch(B)
        out_buf = s.out if out is None else out

        # 1. Pre-attention RMSNorm + FP8 1x128 quant + Q_nope / Q_pe / c_kv / k_pe projections
        with cuda.graph_region("attn/norm_qkv_proj"):
            rms_norm_bf16(x_bf16, self.w_norm1, eps=c.rms_norm_eps, out=s.h1, target=eff_target, stream=stream)
            quantize_fp8_1x128(s.h1, out_fp8=s.h1_fp8, out_scale=s.h1_scale, target=eff_target, stream=stream)
            fp8_blockwise_gemm(
                s.h1_fp8, s.h1_scale, self.w_q_nope, self.s_q_nope,
                out=s.q_nope_2d, ab_stages=ab_stages, target=eff_target, stream=stream,
            )
            fp8_blockwise_gemm(
                s.h1_fp8, s.h1_scale, self.w_q_pe, self.s_q_pe,
                out=s.q_pe_2d, ab_stages=ab_stages, target=eff_target, stream=stream,
            )
            fp8_blockwise_gemm(
                s.h1_fp8, s.h1_scale, self.w_kv_lat, self.s_kv_lat,
                out=s.c_kv, ab_stages=ab_stages, target=eff_target, stream=stream,
            )
            fp8_blockwise_gemm(
                s.h1_fp8, s.h1_scale, self.w_k_pe, self.s_k_pe,
                out=s.k_pe_pad, ab_stages=ab_stages, target=eff_target, stream=stream,
            )

        # 2. Zero-host-sync paged MLACache append + absorbed mla_paged_decode
        with cuda.graph_region("attn/mla_cache_decode"):
            mla_append_kv(
                s.c_kv, s.k_pe_pad, mla_cache, page_table, kv_lens,
                target=eff_target, stream=stream,
            )
            mla_paged_decode(
                s.q_nope,
                s.q_pe,
                mla_cache.ckv_cache,
                mla_cache.kpe_cache,
                page_table=page_table,
                kv_lens=kv_lens,
                scale=c.attn_scale,
                out=s.attn_out,
                target=eff_target,
                stream=stream,
            )

        # 3. Attention output projection + residual + pre-FFN RMSNorm
        with cuda.graph_region("attn/o_proj_residual"):
            quantize_fp8_1x128(
                s.attn_out_2d, out_fp8=s.attn_fp8, out_scale=s.attn_scale, target=eff_target, stream=stream
            )
            fp8_blockwise_gemm(
                s.attn_fp8, s.attn_scale, self.w_o, self.s_o,
                out=s.o_proj, ab_stages=ab_stages, target=eff_target, stream=stream,
            )
            residual_add_bf16(x_bf16, s.o_proj, out=s.h_res1, target=eff_target, stream=stream)
            rms_norm_bf16(s.h_res1, self.w_norm2, eps=c.rms_norm_eps, out=s.h2, target=eff_target, stream=stream)

        # 4. GPU sigmoid Top-K router + deterministic CSR counting sort + BF16 token gather
        with cuda.graph_region("ffn/router_csr_gather"):
            moe_topk_route_and_csr(
                s.h2,
                self.w_router,
                top_k=c.top_k,
                tok_experts=s.tok_experts,
                tok_weights=s.tok_weights,
                expert_offsets=s.expert_offsets,
                sorted_token_idx=s.sorted_token_idx,
                sorted_weights=s.sorted_weights,
                tok_to_sorted=s.tok_to_sorted,
                target=eff_target,
                stream=stream,
            )
            gather_rows_bf16(s.h2, s.sorted_token_idx, out=s.x_routed, target=eff_target, stream=stream)

        # 5. FP8 Blockwise Grouped MoE Experts (Gate + Up -> SwiGLU -> Down)
        with cuda.graph_region("ffn/moe_grouped_fp8"):
            quantize_fp8_1x128(
                s.x_routed, out_fp8=s.x_routed_fp8, out_scale=s.x_routed_scale, target=eff_target, stream=stream
            )
            fp8_blockwise_grouped_gemm(
                s.x_routed_fp8, s.x_routed_scale, self.w_gate_experts, self.s_gate_experts,
                s.expert_offsets, out=s.moe_gate, ab_stages=ab_stages, target=eff_target, stream=stream,
            )
            fp8_blockwise_grouped_gemm(
                s.x_routed_fp8, s.x_routed_scale, self.w_up_experts, self.s_up_experts,
                s.expert_offsets, out=s.moe_up, ab_stages=ab_stages, target=eff_target, stream=stream,
            )
            swiglu_bf16(s.moe_gate, s.moe_up, out=s.moe_act, target=eff_target, stream=stream)
            quantize_fp8_1x128(
                s.moe_act, out_fp8=s.moe_act_fp8, out_scale=s.moe_act_scale, target=eff_target, stream=stream
            )
            fp8_blockwise_grouped_gemm(
                s.moe_act_fp8, s.moe_act_scale, self.w_down_experts, self.s_down_experts,
                s.expert_offsets, out=s.moe_down, ab_stages=ab_stages, target=eff_target, stream=stream,
            )

        # 6. Shared Dense Expert (Gate + Up -> SwiGLU -> Down)
        with cuda.graph_region("ffn/shared_expert_fp8"):
            quantize_fp8_1x128(s.h2, out_fp8=s.h2_fp8, out_scale=s.h2_scale, target=eff_target, stream=stream)
            fp8_blockwise_gemm(
                s.h2_fp8, s.h2_scale, self.w_shared_gate, self.s_shared_gate,
                out=s.sh_gate, ab_stages=ab_stages, target=eff_target, stream=stream,
            )
            fp8_blockwise_gemm(
                s.h2_fp8, s.h2_scale, self.w_shared_up, self.s_shared_up,
                out=s.sh_up, ab_stages=ab_stages, target=eff_target, stream=stream,
            )
            swiglu_bf16(s.sh_gate, s.sh_up, out=s.sh_act, target=eff_target, stream=stream)
            quantize_fp8_1x128(
                s.sh_act, out_fp8=s.sh_act_fp8, out_scale=s.sh_act_scale, target=eff_target, stream=stream
            )
            fp8_blockwise_gemm(
                s.sh_act_fp8, s.sh_act_scale, self.w_shared_down, self.s_shared_down,
                out=s.sh_down, ab_stages=ab_stages, target=eff_target, stream=stream,
            )

        # 7. Atomic-free deterministic weighted scatter-combine + shared expert + residual
        with cuda.graph_region("ffn/scatter_combine"):
            moe_scatter_combine_bf16(
                s.moe_down,
                s.tok_to_sorted,
                s.sorted_weights,
                s.sh_down,
                s.h_res1,
                top_k=c.top_k,
                out=out_buf,
                target=eff_target,
                stream=stream,
            )
        return out_buf

    @staticmethod
    def forward_prefill_fp8_attn(
        q_fp8: Any,
        k_fp8: Any,
        v_fp8: Any,
        *,
        q_scale: Any,
        k_scale: Any,
        v_scale: Any,
        v_bf16: Any,
        bf16_diagonal_band: bool = True,
        v_scale_granularity: str = "per_block",
        causal: bool = True,
        scale: float | None = None,
        out: Any = None,
        return_lse: bool = False,
        target: str | None = None,
        stream: Any = None,
    ) -> Any:
        """Execute Sleek FP8 ``E4M3`` FlashAttention-4 prefill forward (``kv_stages=2`` default on B200/B300)."""
        import sleek

        return sleek.attention(
            q_fp8,
            k_fp8,
            v_fp8,
            causal=causal,
            precision="fp8_e4m3",
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            v_scale_granularity=v_scale_granularity,
            bf16_diagonal_band=bf16_diagonal_band,
            v_bf16=v_bf16,
            scale=scale,
            out=out,
            return_lse=return_lse,
            target=target,
            stream=stream,
        )

    def capture_decode_graph(
        self,
        x_bf16: Any,
        mla_cache: MLACache,
        page_table: Any,
        kv_lens: Any,
        *,
        target: str | None = None,
        ab_stages: int | None = None,
    ) -> tuple[cuda.CUDAGraph, Any, Callable[..., Any]]:
        """Capture the entire ``forward_decode`` block into ONE single ``sleek.cuda.CUDAGraph``.

        Returns ``(graph, out_buf, replay_fn)`` where ``replay_fn(stream=None)`` launches the
        captured executable graph with 0 dynamic allocations and 0 host syncs and returns ``out_buf``.
        """
        import sleek

        B = int(x_bf16.shape[0])
        eff_target = target if target is not None else self.target
        self.prepare_decode_scratch(B)
        out_buf = sleek.empty((B, self.config.hidden_size), dtype=sleek.bfloat16, device="cuda")

        cap_stream = cuda.Stream()
        # Warmup once on side stream so all NativeKernels and TMA descriptors are cached prior to capture
        self.forward_decode(
            x_bf16,
            mla_cache,
            page_table,
            kv_lens,
            out=out_buf,
            target=eff_target,
            stream=cap_stream,
            ab_stages=ab_stages,
        )
        cap_stream.synchronize()

        g = cuda.CUDAGraph()
        with cuda.graph(g, stream=cap_stream):
            self.forward_decode(
                x_bf16,
                mla_cache,
                page_table,
                kv_lens,
                out=out_buf,
                target=eff_target,
                stream=cap_stream,
                ab_stages=ab_stages,
            )
        g.upload()

        def _replay(stream: Any = None) -> Any:
            g.replay(stream=stream)
            return out_buf

        return g, out_buf, _replay

    def export_dequantized_weights_f64(self) -> dict[str, np.ndarray]:
        """Dequantize all stored FP8 ``128x128`` weights, norms, and router to exact float64 on host."""
        Dr = self.config.qk_rope_head_dim
        return {
            "w_norm1": _from_cuda_bf16(self.w_norm1).astype(np.float64),
            "w_norm2": _from_cuda_bf16(self.w_norm2).astype(np.float64),
            "w_router": self.w_router.cpu().numpy().astype(np.float64),
            "w_q_nope": _from_cuda_fp8_dequant_f64(self.w_q_nope, self.s_q_nope),
            "w_q_pe": _from_cuda_fp8_dequant_f64(self.w_q_pe, self.s_q_pe),
            "w_kv_lat": _from_cuda_fp8_dequant_f64(self.w_kv_lat, self.s_kv_lat),
            "w_k_pe": _from_cuda_fp8_dequant_f64(self.w_k_pe, self.s_k_pe)[:Dr, :],
            "w_o": _from_cuda_fp8_dequant_f64(self.w_o, self.s_o),
            "w_gate_experts": _from_cuda_fp8_dequant_f64(self.w_gate_experts, self.s_gate_experts),
            "w_up_experts": _from_cuda_fp8_dequant_f64(self.w_up_experts, self.s_up_experts),
            "w_down_experts": _from_cuda_fp8_dequant_f64(self.w_down_experts, self.s_down_experts),
            "w_shared_gate": _from_cuda_fp8_dequant_f64(self.w_shared_gate, self.s_shared_gate),
            "w_shared_up": _from_cuda_fp8_dequant_f64(self.w_shared_up, self.s_shared_up),
            "w_shared_down": _from_cuda_fp8_dequant_f64(self.w_shared_down, self.s_shared_down),
        }

    def reference_decode_f64(
        self,
        x_np: np.ndarray,
        ckv_cache_np: np.ndarray,
        kpe_cache_np: np.ndarray,
        page_table_np: np.ndarray,
        kv_lens_np: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Run the independent float64 oracle against this block's exact dequantized weights."""
        w = self.export_dequantized_weights_f64()
        return deepseek_v3_block_reference_f64(
            x=x_np,
            ckv_cache=ckv_cache_np,
            kpe_cache=kpe_cache_np,
            page_table=page_table_np,
            kv_lens=kv_lens_np,
            config=self.config,
            **w,
        )


# ---------------------------------------------------------------------------
# Pure-NumPy Float64 Reference Oracle & Prefill Input Helper
# ---------------------------------------------------------------------------


def _rms_norm_f64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * w[None, :]


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    neg = np.clip(-x, -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(neg))


def _silu_f64(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid_f64(x)


def moe_route_and_csr_reference_f64(
    x: np.ndarray,
    w_router: np.ndarray,
    *,
    top_k: int,
) -> dict[str, np.ndarray]:
    """Pure-NumPy float64 reference for DeepSeek-V3 sigmoid Top-K routing + deterministic CSR sort."""
    x64 = np.asarray(x, dtype=np.float64)
    wr64 = np.asarray(w_router, dtype=np.float64)
    M, _ = x64.shape
    E, _ = wr64.shape
    K = int(top_k)

    logits = x64 @ wr64.T
    scores = _sigmoid_f64(logits)

    topk_experts = np.zeros((M, K), dtype=np.int32)
    topk_weights = np.zeros((M, K), dtype=np.float64)
    for m in range(M):
        z_row = logits[m]
        used = np.zeros((E,), dtype=bool)
        for k in range(K):
            have = False
            best_z = float("-inf")
            best_e = 0
            for e in range(E):
                if used[e]:
                    continue
                v = float(z_row[e])
                if (not have) or (v > best_z):
                    best_z = v
                    best_e = e
                    have = True
            used[best_e] = True
            topk_experts[m, k] = best_e
            topk_weights[m, k] = float("nan") if math.isnan(best_z) else float(scores[m, best_e])
        sum_w = float(np.sum(topk_weights[m]))
        denom = float("nan") if math.isnan(sum_w) else max(sum_w, 1e-12)
        topk_weights[m] /= denom

    counts = np.zeros((E,), dtype=np.int32)
    for m in range(M):
        for k in range(K):
            counts[topk_experts[m, k]] += 1

    expert_offsets = np.zeros((E + 1,), dtype=np.int32)
    expert_offsets[1:] = np.cumsum(counts, dtype=np.int32)

    cursor = expert_offsets[:-1].copy()
    M_tot = M * K
    sorted_token_idx = np.zeros((M_tot,), dtype=np.int32)
    sorted_weights = np.zeros((M_tot,), dtype=np.float64)
    tok_to_sorted = np.zeros((M_tot,), dtype=np.int32)
    idx = 0
    for m in range(M):
        for k in range(K):
            e = int(topk_experts[m, k])
            pos = int(cursor[e])
            cursor[e] = pos + 1
            sorted_token_idx[pos] = m
            sorted_weights[pos] = topk_weights[m, k]
            tok_to_sorted[idx] = pos
            idx += 1

    return {
        "scores": scores,
        "topk_experts": topk_experts,
        "topk_weights": topk_weights,
        "expert_offsets": expert_offsets,
        "sorted_token_idx": sorted_token_idx,
        "sorted_weights": sorted_weights,
        "tok_to_sorted": tok_to_sorted,
    }


def deepseek_v3_block_reference_f64(
    *,
    x: np.ndarray,
    ckv_cache: np.ndarray,
    kpe_cache: np.ndarray,
    page_table: np.ndarray,
    kv_lens: np.ndarray,
    config: DeepSeekV3BlockConfig,
    w_norm1: np.ndarray,
    w_norm2: np.ndarray,
    w_router: np.ndarray,
    w_q_nope: np.ndarray,
    w_q_pe: np.ndarray,
    w_kv_lat: np.ndarray,
    w_k_pe: np.ndarray,
    w_o: np.ndarray,
    w_gate_experts: np.ndarray,
    w_up_experts: np.ndarray,
    w_down_experts: np.ndarray,
    w_shared_gate: np.ndarray,
    w_shared_up: np.ndarray,
    w_shared_down: np.ndarray,
) -> dict[str, np.ndarray]:
    """Independent pure-NumPy float64 mathematical reference for the full DeepSeek-V3 decode block."""
    x64 = np.asarray(x, dtype=np.float64)
    ckv_buf = np.asarray(ckv_cache, dtype=np.float64).copy()
    kpe_buf = np.asarray(kpe_cache, dtype=np.float64).copy()
    pt = np.asarray(page_table, dtype=np.int32)
    lens = np.asarray(kv_lens, dtype=np.int32)

    B, D = x64.shape
    H = config.num_heads
    Dl = config.kv_lora_rank
    Dr = config.qk_rope_head_dim
    bs = config.block_size
    num_blocks = ckv_buf.shape[0]
    max_blocks = pt.shape[1]

    # 1. RMSNorm1 + absorbed Q/K/V projections
    h1 = _rms_norm_f64(x64, np.asarray(w_norm1, dtype=np.float64), config.rms_norm_eps)
    q_nope = (h1 @ np.asarray(w_q_nope, dtype=np.float64).T).reshape(B, H, Dl)
    q_pe = (h1 @ np.asarray(w_q_pe, dtype=np.float64).T).reshape(B, H, Dr)
    c_kv = h1 @ np.asarray(w_kv_lat, dtype=np.float64).T
    k_pe = h1 @ np.asarray(w_k_pe, dtype=np.float64).T

    # 2. Paged MLACache append at pos = kv_lens[b] - 1
    for b in range(B):
        L_b = int(lens[b])
        if L_b <= 0:
            continue
        pos = L_b - 1
        lblk = pos // bs
        off = pos % bs
        if lblk < max_blocks:
            pblk = int(pt[b, lblk])
            if 0 <= pblk < num_blocks:
                ckv_buf[pblk, off] = c_kv[b]
                kpe_buf[pblk, off] = k_pe[b]

    # 3. Exact float64 absorbed MLA paged attention
    attn_out = np.zeros((B, H, Dl), dtype=np.float64)
    scale = config.attn_scale
    for b in range(B):
        L_b = int(lens[b])
        if L_b <= 0:
            continue
        k_c_list = np.empty((L_b, Dl), dtype=np.float64)
        k_p_list = np.empty((L_b, Dr), dtype=np.float64)
        for t in range(L_b):
            pblk = int(pt[b, t // bs])
            off = t % bs
            k_c_list[t] = ckv_buf[pblk, off]
            k_p_list[t] = kpe_buf[pblk, off]
        for h in range(H):
            logits = (k_c_list @ q_nope[b, h] + k_p_list @ q_pe[b, h]) * scale
            m_val = float(np.max(logits))
            ex = np.exp(logits - m_val)
            probs = ex / float(np.sum(ex))
            attn_out[b, h] = probs @ k_c_list

    # 4. O-proj + residual + RMSNorm2
    o_proj = attn_out.reshape(B, H * Dl) @ np.asarray(w_o, dtype=np.float64).T
    h_res1 = x64 + o_proj
    h2 = _rms_norm_f64(h_res1, np.asarray(w_norm2, dtype=np.float64), config.rms_norm_eps)

    # 5. DeepSeek-V3 sigmoid Top-K routing + CSR
    route = moe_route_and_csr_reference_f64(h2, np.asarray(w_router, dtype=np.float64), top_k=config.top_k)
    topk_experts = route["topk_experts"]
    topk_weights = route["topk_weights"]

    # 6. Routed MoE SwiGLU experts
    wg = np.asarray(w_gate_experts, dtype=np.float64)
    wu = np.asarray(w_up_experts, dtype=np.float64)
    wd = np.asarray(w_down_experts, dtype=np.float64)
    moe_sum = np.zeros((B, D), dtype=np.float64)
    for b in range(B):
        for k in range(config.top_k):
            e = int(topk_experts[b, k])
            w_k = float(topk_weights[b, k])
            g = h2[b] @ wg[e].T
            u = h2[b] @ wu[e].T
            act = _silu_f64(g) * u
            moe_sum[b] += w_k * (act @ wd[e].T)

    # 7. Shared dense SwiGLU expert
    sh_g = h2 @ np.asarray(w_shared_gate, dtype=np.float64).T
    sh_u = h2 @ np.asarray(w_shared_up, dtype=np.float64).T
    sh_out = (_silu_f64(sh_g) * sh_u) @ np.asarray(w_shared_down, dtype=np.float64).T

    # 8. Residual combine
    out = h_res1 + sh_out + moe_sum
    return {
        "out": out,
        "h1": h1,
        "attn_out": attn_out,
        "h_res1": h_res1,
        "h2": h2,
        "shared_out": sh_out,
        "moe_sum": moe_sum,
        "ckv_cache_after": ckv_buf,
        "kpe_cache_after": kpe_buf,
        **route,
    }


def make_fp8_prefill_inputs(
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int = 128,
    *,
    target: str | None = None,
    seed: int = 123,
    fast_bench: bool = False,
) -> dict[str, Any]:
    """Create FP8 ``E4M3FN`` Q/K/V + per-head Q/K scales + per-block V scales + ``v_bf16`` (zero PyTorch)."""
    import sleek

    eff_target = str(resolve_target(target))
    kv_block = 64 if eff_target.startswith("sm_12") else 128
    n_kv_blk = (int(seq_len) + kv_block - 1) // kv_block
    shape = (int(batch_size), int(num_heads), int(seq_len), int(head_dim))
    rng = np.random.default_rng(int(seed))

    if fast_bench:
        # Fast deterministic finite E4M3FN code generation (avoids multi-second CPU searchsorted on 67M elems)
        def _rand_e4m3_u8() -> np.ndarray:
            sign = rng.integers(0, 2, size=shape, dtype=np.uint8) << 7
            # Codes 24..72 correspond to well-conditioned magnitudes [~0.03 .. ~4.0]
            mag = rng.integers(24, 72, size=shape, dtype=np.uint8)
            return sign | mag

        q_u8 = _rand_e4m3_u8()
        k_u8 = _rand_e4m3_u8()
        v_u8 = _rand_e4m3_u8()
        q_sc_np = rng.uniform(0.05, 0.25, size=(batch_size, num_heads)).astype(np.float32)
        k_sc_np = rng.uniform(0.05, 0.25, size=(batch_size, num_heads)).astype(np.float32)
        v_sc_np = rng.uniform(0.05, 0.25, size=(batch_size, num_heads, n_kv_blk)).astype(np.float32)
        v_bf16_u16 = f32_to_bf16_u16(
            (fp8_e4m3fn_u8_to_f32(v_u8) * np.repeat(v_sc_np, kv_block, axis=2)[:, :, :seq_len, None]).astype(
                np.float32
            )
        )
        v_bf16 = sleek.from_numpy(v_bf16_u16).to("cuda").view(sleek.bfloat16).reshape(shape)
    else:
        q_f32 = rng.normal(0.0, 0.5, size=shape).astype(np.float32)
        k_f32 = rng.normal(0.0, 0.5, size=shape).astype(np.float32)
        v_f32 = rng.normal(0.0, 0.5, size=shape).astype(np.float32)

        q_sc_np = np.maximum(np.max(np.abs(q_f32), axis=(2, 3)) / 448.0, 1e-6).astype(np.float32)
        k_sc_np = np.maximum(np.max(np.abs(k_f32), axis=(2, 3)) / 448.0, 1e-6).astype(np.float32)

        q_u8 = f32_to_e4m3fn_u8(q_f32 / q_sc_np[:, :, None, None])
        k_u8 = f32_to_e4m3fn_u8(k_f32 / k_sc_np[:, :, None, None])

        v_sc_np = np.empty((batch_size, num_heads, n_kv_blk), dtype=np.float32)
        v_u8 = np.empty(shape, dtype=np.uint8)
        for bi in range(n_kv_blk):
            t0 = bi * kv_block
            t1 = min(int(seq_len), t0 + kv_block)
            blk = v_f32[:, :, t0:t1, :]
            sc = np.maximum(np.max(np.abs(blk), axis=(2, 3)) / 448.0, 1e-6).astype(np.float32)
            v_sc_np[:, :, bi] = sc
            v_u8[:, :, t0:t1, :] = f32_to_e4m3fn_u8(blk / sc[:, :, None, None])

        v_bf16 = _to_cuda_bf16(v_f32)

    q_fp8 = sleek.from_numpy(np.ascontiguousarray(q_u8)).to("cuda").view(sleek.float8_e4m3fn).reshape(shape)
    k_fp8 = sleek.from_numpy(np.ascontiguousarray(k_u8)).to("cuda").view(sleek.float8_e4m3fn).reshape(shape)
    v_fp8 = sleek.from_numpy(np.ascontiguousarray(v_u8)).to("cuda").view(sleek.float8_e4m3fn).reshape(shape)
    q_scale = sleek.from_numpy(np.ascontiguousarray(q_sc_np)).to("cuda")
    k_scale = sleek.from_numpy(np.ascontiguousarray(k_sc_np)).to("cuda")
    v_scale = sleek.from_numpy(np.ascontiguousarray(v_sc_np)).to("cuda")
    cuda.synchronize()
    return {
        "q_fp8": q_fp8,
        "k_fp8": k_fp8,
        "v_fp8": v_fp8,
        "q_scale": q_scale,
        "k_scale": k_scale,
        "v_scale": v_scale,
        "v_bf16": v_bf16,
        "kv_block": kv_block,
        "n_kv_blk": n_kv_blk,
        "v_scale_np": v_sc_np,
    }
