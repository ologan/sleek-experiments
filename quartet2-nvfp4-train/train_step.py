# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""End-to-End 4-Bit Zero-PyTorch Blackwell Pretraining Step.

Unites four frontier 2025-2026 Blackwell pretraining techniques strictly on public `sleek.*` APIs
(`SLEEK_DSL_BLOCK=torch` clean, zero `sleek._*` private imports):
  1. **NVIDIA NVFP4 (`arXiv:2509.25149`)**: `1x16` NVFP4 (`E2M1` + `E4M3` microscale + FP32
     global scale), 2D `16x16` weight block scaling, and padding-free `128x4` `tcgen05` scale swizzle.
  2. **Quartet II (`arXiv:2601.22813`)**: `4/6` adaptive forward block scaling + **MS-EDEN**
     microscale stochastic rounding on backward gradients (`>50%` lower variance than E2M1 SR).
  3. **Format-Aware Fusion (`arXiv:2610.00053`)**: fused `RMSNorm -> H16 -> NVFP4`, fused
     `SwiGLU -> H16 -> NVFP4`, and single-pass Dual-Layout (`row-major` + `col-major`) online
     quantization eliminating double HBM reads (`pytorch/ao#4932`).
  4. **ZipSR-AdamW (`sleek-experiments/zipsr-adamw`)**: masterless BF16-SR parameter updates with
     4-bit NF4 first moment + 4-bit zero-inclusive preconditioner-space SR second moment
     (`~1.0625 B/param` optimizer state = `11.3x` smaller than FP32-master AdamW!).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

import sleek
from sleek.dsl import BF16, NVFP4, dims, kernel
from sleek.quant import (
    NF4_CODEBOOK,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
    lowbias32_np,
    sr_f32_to_bf16_u16_np,
)

from oracle import mlp_2layer_fwd_bwd_oracle, swizzled_scale_nbytes
from ptx_nvfp4_glue import (
    PORTABLE_BLACKWELL_TARGETS,
    compile_fused_rmsnorm_rht_nvfp4,
    compile_fused_swiglu_rht_nvfp4,
    compile_nvfp4_dual_layout,
    compile_nvfp4_rht_quant_1x16,
    compile_nvfp4_weight_2d_16x16,
)

# Zero-inclusive 16-level preconditioner-space second-moment codebook matching `zipsr-adamw`.
ZIPSR_V_CODEBOOK: tuple[float, ...] = (
    0.0,
    1.0e-4,
    3.5e-4,
    1.0e-3,
    2.8e-3,
    7.0e-3,
    1.6e-2,
    3.4e-2,
    6.8e-2,
    1.25e-1,
    2.15e-1,
    3.35e-1,
    4.85e-1,
    6.55e-1,
    8.30e-1,
    1.0,
)
ZIPSR_BLOCK_SIZE: int = 128

_NF4_F64 = np.asarray(NF4_CODEBOOK, dtype=np.float64)
_ZIP_V_F64 = np.asarray(ZIPSR_V_CODEBOOK, dtype=np.float64)


# ---------------------------------------------------------------------------
# Public Sleek DSL NVFP4 GEMM Consumer Contract (128x4 SfAtom Compatible)
# ---------------------------------------------------------------------------


def build_nvfp4_gemm_program(target: str = "sm_100f") -> Any:
    """Build a public `@sleek.dsl.kernel` Blackwell NVFP4 GEMM consuming our `128x4` swizzled outputs."""
    m_dim, n_dim, k_dim = dims(M=None, N=None, K=None)

    def quartet2_nvfp4_gemm(a, b):
        return {"c": BF16(a @ b.T)}

    # Populate runtime Spec objects directly (PEP 563 stringifies inline annotations).
    quartet2_nvfp4_gemm.__annotations__ = {"a": NVFP4[m_dim, k_dim], "b": NVFP4[n_dim, k_dim]}
    return kernel(target=target)(quartet2_nvfp4_gemm)


def explain_nvfp4_gemm(target: str = "sm_100f") -> str:
    """Return `sleek.explain(...)` for the Blackwell NVFP4 GEMM consumer on `target`."""
    return str(sleek.explain(build_nvfp4_gemm_program(target)))


# ---------------------------------------------------------------------------
# Self-Contained Torch-Free ZipSR-AdamW (Masterless BF16-SR + 4-bit m, v)
# ---------------------------------------------------------------------------


class ZipSRAdamWState:
    """Zero-PyTorch 4-bit ZipSR-AdamW optimizer (`~1.0625 B/param` vs `12.0 B/param` FP32-master).

    Matches `sleek-experiments/zipsr-adamw` semantics:
      - First moment `m`: 4-bit NF4 (`block_size=128`, FP32 per-block scale)
      - Second moment `v`: 4-bit zero-inclusive preconditioner-space SR (`Update-SR` preserving
        `E[1 / (sqrt(v_hat) + eps)] == 1 / (sqrt(v) + eps)`)
      - Weights: masterless BF16 with unbiased counter-PRNG stochastic rounding (`sr_f32_to_bf16_u16_np`)
    """

    def __init__(
        self,
        params: dict[str, np.ndarray],
        *,
        lr: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        max_grad_norm: float | None = 1.0,
        masterless_bf16: bool = True,
        seed: int = 2026,
    ) -> None:
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = max_grad_norm
        self.masterless_bf16 = bool(masterless_bf16)
        self.seed = int(seed)
        self.step_count = 0

        self.m_q: dict[str, np.ndarray] = {}
        self.v_q: dict[str, np.ndarray] = {}
        self.s_m: dict[str, np.ndarray] = {}
        self.s_v: dict[str, np.ndarray] = {}
        self.param_ids: dict[str, int] = {}

        for pid, (name, arr) in enumerate(params.items()):
            n = int(arr.size)
            n_blks = (n + ZIPSR_BLOCK_SIZE - 1) // ZIPSR_BLOCK_SIZE
            pad_n = n_blks * ZIPSR_BLOCK_SIZE
            self.m_q[name] = np.full((pad_n // 2,), 0x77, dtype=np.uint8)  # NF4 code 7 == 0.0
            self.v_q[name] = np.zeros((pad_n // 2,), dtype=np.uint8)  # ZIP-SR code 0 == 0.0
            self.s_m[name] = np.zeros((n_blks,), dtype=np.float32)
            self.s_v[name] = np.zeros((n_blks,), dtype=np.float32)
            self.param_ids[name] = pid

    @property
    def state_bytes(self) -> int:
        total = 0
        for name in self.m_q:
            total += int(self.m_q[name].nbytes + self.v_q[name].nbytes + self.s_m[name].nbytes + self.s_v[name].nbytes)
        return total

    @staticmethod
    def estimate_state_bytes(param_shapes: dict[str, tuple[int, ...]]) -> int:
        total = 0
        for shape in param_shapes.values():
            n = int(math.prod(shape))
            n_blks = (n + ZIPSR_BLOCK_SIZE - 1) // ZIPSR_BLOCK_SIZE
            # m_q (0.5 B) + v_q (0.5 B) + s_m (4 B / 128) + s_v (4 B / 128) = 1.0625 B/param
            total += n_blks * (ZIPSR_BLOCK_SIZE + 8)
        return total

    @staticmethod
    def _unpack_nibbles(packed: np.ndarray, n: int) -> np.ndarray:
        out = np.empty(packed.size * 2, dtype=np.uint8)
        out[0::2] = packed & 0xF
        out[1::2] = (packed >> 4) & 0xF
        return out[:n]

    @staticmethod
    def _pack_nibbles(codes: np.ndarray, pad_n: int) -> np.ndarray:
        buf = np.zeros(pad_n, dtype=np.uint8)
        buf[: codes.size] = codes
        return ((buf[0::2] & 0xF) | ((buf[1::2] & 0xF) << 4)).astype(np.uint8)

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> float:
        """Apply one ZipSR-AdamW update in-place on `params` and return global L2 gradient norm."""
        self.step_count += 1
        t = self.step_count
        inv_bc1 = 1.0 / (1.0 - self.beta1**t)
        inv_bc2 = 1.0 / (1.0 - self.beta2**t)
        inv_bc2_next = 1.0 / (1.0 - self.beta2 ** (t + 1))

        # Global L2 gradient clipping
        gn2 = 0.0
        for name in params:
            g = np.asarray(grads[name], dtype=np.float64)
            gn2 += float(np.sum(g * g))
        gnorm = math.sqrt(gn2)
        clip_s = 1.0
        if self.max_grad_norm is not None and gnorm > self.max_grad_norm and gnorm > 0.0:
            clip_s = float(self.max_grad_norm) / gnorm

        for name, p in params.items():
            pid = self.param_ids[name]
            n = int(p.size)
            n_blks = (n + ZIPSR_BLOCK_SIZE - 1) // ZIPSR_BLOCK_SIZE
            pad_n = n_blks * ZIPSR_BLOCK_SIZE

            p_flat = np.asarray(p, dtype=np.float64).reshape(-1)
            g_flat = np.asarray(grads[name], dtype=np.float64).reshape(-1) * clip_s

            # Decode 4-bit m and v
            m_codes = self._unpack_nibbles(self.m_q[name], n)
            v_codes = self._unpack_nibbles(self.v_q[name], n)
            blk_idx = np.arange(n, dtype=np.int64) // ZIPSR_BLOCK_SIZE
            m_old = _NF4_F64[m_codes] * self.s_m[name].astype(np.float64)[blk_idx]
            v_old = _ZIP_V_F64[v_codes] * self.s_v[name].astype(np.float64)[blk_idx]

            # Exact FP64/FP32 AdamW moments & decoupled weight decay
            m_new = self.beta1 * m_old + (1.0 - self.beta1) * g_flat
            v_new = np.maximum(0.0, self.beta2 * v_old + (1.0 - self.beta2) * (g_flat * g_flat))
            m_hat = m_new * inv_bc1
            v_hat = v_new * inv_bc2
            upd = m_hat / (np.sqrt(v_hat) + self.eps)
            p_new = p_flat * (1.0 - self.lr * self.weight_decay) - self.lr * upd

            # Masterless BF16 parameter stochastic rounding (eliminates BF16 RTN sub-ULP stagnation!)
            if self.masterless_bf16:
                r_w = lowbias32_np(self.seed, t, pid, np.arange(n, dtype=np.uint32), 0x00000000)
                u16_sr = sr_f32_to_bf16_u16_np(p_new.astype(np.float32), r_w)
                p_out = bf16_u16_to_f32(u16_sr).astype(p.dtype)
            else:
                p_out = p_new.astype(p.dtype)
            params[name][...] = p_out.reshape(p.shape)

            # Re-quantize m -> NF4 (RTN per 128-elem block)
            m_pad = np.zeros(pad_n, dtype=np.float64)
            m_pad[:n] = m_new
            m_blk = m_pad.reshape(n_blks, ZIPSR_BLOCK_SIZE)
            sm = np.max(np.abs(m_blk), axis=-1)
            self.s_m[name] = sm.astype(np.float32)
            u_m = np.where(sm[:, None] > 0.0, m_blk / np.maximum(sm[:, None], 1e-30), 0.0)
            hi_m = np.clip(np.searchsorted(_NF4_F64, u_m), 0, 15)
            lo_m = np.clip(hi_m - 1, 0, 15)
            pick_m = np.where(np.abs(u_m - _NF4_F64[hi_m]) < np.abs(u_m - _NF4_F64[lo_m]), hi_m, lo_m)
            self.m_q[name] = self._pack_nibbles(pick_m.reshape(-1)[:n].astype(np.uint8), pad_n)

            # Re-quantize v -> 4-bit ZIP-SR (Zero-Inclusive Preconditioner-Space Update-SR!)
            v_pad = np.zeros(pad_n, dtype=np.float64)
            v_pad[:n] = v_new
            v_blk = v_pad.reshape(n_blks, ZIPSR_BLOCK_SIZE)
            sv = np.max(v_blk, axis=-1)
            self.s_v[name] = sv.astype(np.float32)
            u_v = np.where(sv[:, None] > 0.0, v_blk / np.maximum(sv[:, None], 1e-30), 0.0)
            hi_v = np.clip(np.searchsorted(_ZIP_V_F64, u_v, side="right"), 1, 15)
            lo_v = hi_v - 1
            # Cancellation-free preconditioner-space SR probability:
            # psi(v) = 1 / (sqrt(v * inv_bc2_next) + eps)
            a_lo = np.sqrt(_ZIP_V_F64[lo_v] * sv[:, None] * inv_bc2_next) + self.eps
            a_hi = np.sqrt(_ZIP_V_F64[hi_v] * sv[:, None] * inv_bc2_next) + self.eps
            a_tr = np.sqrt(v_blk * inv_bc2_next) + self.eps
            denom_a = np.maximum(a_tr * (a_hi - a_lo), 1e-30)
            p_lo = np.clip((a_lo * (a_hi - a_tr)) / denom_a, 0.0, 1.0)
            p_hi = 1.0 - p_lo
            r_v = lowbias32_np(self.seed, t, pid, np.arange(pad_n, dtype=np.uint32), 0x9E3779B9).reshape(
                n_blks, ZIPSR_BLOCK_SIZE
            )
            u_rv = (r_v >> np.uint32(8)).astype(np.float64) * (2.0**-24)
            pick_v = np.where(sv[:, None] > 0.0, np.where(u_rv < p_hi, hi_v, lo_v), 0)
            self.v_q[name] = self._pack_nibbles(pick_v.reshape(-1)[:n].astype(np.uint8), pad_n)

        return gnorm


class FP32AdamWState:
    """Reference FP32-master AdamW (`12.0 B/param` state: FP32 master + m + v) for A/B comparison."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        *,
        lr: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        max_grad_norm: float | None = 1.0,
    ) -> None:
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = max_grad_norm
        self.step_count = 0
        self.m = {k: np.zeros_like(v, dtype=np.float64) for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=np.float64) for k, v in params.items()}

    @property
    def state_bytes(self) -> int:
        # 12 B/param in standard BF16 + FP32 master + FP32 m + FP32 v
        return sum(int(arr.size) * 12 for arr in self.m.values())

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> float:
        self.step_count += 1
        t = self.step_count
        inv_bc1 = 1.0 / (1.0 - self.beta1**t)
        inv_bc2 = 1.0 / (1.0 - self.beta2**t)
        gn2 = sum(float(np.sum(np.asarray(grads[k], dtype=np.float64) ** 2)) for k in params)
        gnorm = math.sqrt(gn2)
        clip_s = (
            float(self.max_grad_norm) / gnorm
            if (self.max_grad_norm is not None and gnorm > self.max_grad_norm and gnorm > 0.0)
            else 1.0
        )
        for name, p in params.items():
            g = np.asarray(grads[name], dtype=np.float64) * clip_s
            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * g
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (g * g)
            upd = (self.m[name] * inv_bc1) / (np.sqrt(self.v[name] * inv_bc2) + self.eps)
            p_new = np.asarray(p, dtype=np.float64) * (1.0 - self.lr * self.weight_decay) - self.lr * upd
            params[name][...] = p_new.astype(p.dtype)
        return gnorm


# ---------------------------------------------------------------------------
# Exact HBM Traffic & VRAM Accounting (Format-Aware Fusion + Dual-Layout + ZipSR)
# ---------------------------------------------------------------------------


def memory_and_traffic_report(batch_tokens: int, d_model: int, d_ff: int) -> dict[str, Any]:
    """Compute exact non-GEMM quantization HBM traffic & optimizer VRAM savings for one 2-layer MLP step.

    Compares:
      - Unfused baseline (`pytorch/ao#4932` double-read + BF16 epilogue materialization + separate
        linear->128x4 swizzle + FP32-master AdamW)
      - **Quartet II + Format-Aware Fusion + Dual-Layout + ZipSR-AdamW** (zero intermediate BF16
        epilogue stores, single-pass dual-layout HBM reads, padding-free direct `128x4` swizzle,
        and `1.0625 B/param` masterless ZipSR-AdamW states).
    """
    m, d, h = int(batch_tokens), int(d_model), int(d_ff)
    shapes = {"gamma": (d,), "w_gate": (h, d), "w_up": (h, d), "w_down": (d, h)}
    total_params = sum(int(math.prod(s)) for s in shapes.values())

    # Parameter + Optimizer VRAM (BF16 weights = 2 B/param)
    bf16_param_bytes = total_params * 2
    fp32_adamw_state_bytes = total_params * 12  # FP32 master + m + v
    zipsr_state_bytes = ZipSRAdamWState.estimate_state_bytes(shapes)

    # Non-GEMM quantization glue HBM traffic (bytes) for 1 fwd+bwd step:
    # 1. RMSNorm -> NVFP4 (M x D)
    q_md = m * (d // 2) + swizzled_scale_nbytes(m, d // 16)
    lin_sf_md = m * (d // 16)
    #   Unfused: RMSNorm reads X(2MD)+gam(2D) writes BF16(2MD); RHT reads/writes BF16(4MD);
    #            Quant reads BF16(2MD) writes Q+linSF; Swizzle reads linSF writes swizSF
    unfused_rmsnorm = 2 * m * d + 2 * d + 2 * m * d + 4 * m * d + 2 * m * d + q_md + 2 * lin_sf_md
    #   Format-Aware Fused: reads X(2MD)+gam(2D) writes Q+swizSF + inv_rms(4M)
    fused_rmsnorm = 2 * m * d + 2 * d + q_md + 4 * m

    # 2. SwiGLU -> NVFP4 (M x H)
    q_mh = m * (h // 2) + swizzled_scale_nbytes(m, h // 16)
    lin_sf_mh = m * (h // 16)
    unfused_swiglu = 4 * m * h + 2 * m * h + 4 * m * h + 2 * m * h + q_mh + 2 * lin_sf_mh
    fused_swiglu = 4 * m * h + q_mh

    # 3. Backward Dual-Layout online quant on dY (M x D), dGate (M x H), dUp (M x H):
    #   Unfused (pytorch/ao#4932): reads BF16 TWICE (once row-major, once transposed) + separate RHT & swizzle
    def _dual_bytes(rows: int, cols: int) -> tuple[int, int]:
        qr = rows * (cols // 2) + swizzled_scale_nbytes(rows, cols // 16)
        qc = cols * (rows // 2) + swizzled_scale_nbytes(cols, rows // 16)
        lin_sf = rows * (cols // 16) + cols * (rows // 16)
        unfused = 2 * (2 * rows * cols) + 2 * (2 * rows * cols) + qr + qc + 2 * lin_sf
        fused = 2 * rows * cols + qr + qc
        return unfused, fused

    u_dy, f_dy = _dual_bytes(m, d)
    u_dg, f_dg = _dual_bytes(m, h)
    u_du, f_du = _dual_bytes(m, h)

    # 4. 2D 16x16 Weight quantization (W_gate, W_up, W_down) emitting both W and W^T
    w_elems = 3 * h * d
    w_out_bytes = (
        2 * (h * (d // 2) + swizzled_scale_nbytes(h, d // 16) + d * (h // 2) + swizzled_scale_nbytes(d, h // 16))
        + (d * (h // 2) + swizzled_scale_nbytes(d, h // 16) + h * (d // 2) + swizzled_scale_nbytes(h, d // 16))
    )
    unfused_w = 2 * (2 * w_elems) + w_out_bytes
    fused_w = 2 * w_elems + w_out_bytes

    total_unfused_glue = unfused_rmsnorm + unfused_swiglu + u_dy + u_dg + u_du + unfused_w
    total_fused_glue = fused_rmsnorm + fused_swiglu + f_dy + f_dg + f_du + fused_w

    return {
        "shape": {"M": m, "D": d, "H": h},
        "total_params": total_params,
        "optimizer_vram": {
            "fp32_master_adamw_bytes": fp32_adamw_state_bytes,
            "zipsr_adamw_bytes": zipsr_state_bytes,
            "optimizer_compression_x": round(fp32_adamw_state_bytes / zipsr_state_bytes, 2),
            "total_param_plus_opt_fp32_bytes": bf16_param_bytes + fp32_adamw_state_bytes,
            "total_param_plus_opt_zipsr_bytes": bf16_param_bytes + zipsr_state_bytes,
            "total_param_plus_opt_savings_x": round(
                (bf16_param_bytes + fp32_adamw_state_bytes) / (bf16_param_bytes + zipsr_state_bytes), 2
            ),
        },
        "glue_hbm_traffic": {
            "unfused_bytes": total_unfused_glue,
            "fused_bytes": total_fused_glue,
            "bytes_saved": total_unfused_glue - total_fused_glue,
            "reduction_pct": round((1.0 - total_fused_glue / total_unfused_glue) * 100.0, 2),
            "speedup_bandwidth_bound_x": round(total_unfused_glue / total_fused_glue, 2),
        },
    }


# ---------------------------------------------------------------------------
# End-to-End 2-Layer NVFP4 Pretraining Trainer (CPU Reference + GPU Preflight)
# ---------------------------------------------------------------------------


@dataclass
class StepMetrics:
    step: int
    loss: float
    grad_norm: float
    recipe: str
    optimizer: str


class Quartet2NVFP4Trainer:
    """End-to-end 2-layer RMSNorm + SwiGLU MLP trainer combining Quartet II MS-EDEN + ZipSR-AdamW."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        recipe: str = "quartet2_ms_eden",
        optimizer: str = "zipsr_adamw",
        lr: float = 2e-2,
        weight_decay: float = 1e-2,
        max_grad_norm: float = 1.0,
        seed: int = 2026,
    ) -> None:
        if d_model % 16 != 0 or d_ff % 16 != 0:
            raise ValueError("d_model and d_ff must be multiples of 16")
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.recipe = str(recipe)
        self.optimizer_name = str(optimizer)
        self.seed = int(seed)
        self.step_count = 0

        rng = np.random.default_rng(seed)
        s_in = 1.0 / math.sqrt(d_model)
        s_h = 1.0 / math.sqrt(d_ff)
        # Initialize BF16-representable weights so CPU & GPU start identically
        self.params: dict[str, np.ndarray] = {
            "gamma": bf16_u16_to_f32(f32_to_bf16_u16(np.ones((d_model,), dtype=np.float32))).astype(np.float64),
            "w_gate": bf16_u16_to_f32(
                f32_to_bf16_u16((rng.standard_normal((d_ff, d_model)) * s_in * 0.5).astype(np.float32))
            ).astype(np.float64),
            "w_up": bf16_u16_to_f32(
                f32_to_bf16_u16((rng.standard_normal((d_ff, d_model)) * s_in * 0.5).astype(np.float32))
            ).astype(np.float64),
            "w_down": bf16_u16_to_f32(
                f32_to_bf16_u16((rng.standard_normal((d_model, d_ff)) * s_h * 0.5).astype(np.float32))
            ).astype(np.float64),
        }

        if optimizer == "zipsr_adamw":
            self.opt: ZipSRAdamWState | FP32AdamWState = ZipSRAdamWState(
                self.params, lr=lr, weight_decay=weight_decay, max_grad_norm=max_grad_norm, seed=seed
            )
        elif optimizer == "adamw_fp32":
            self.opt = FP32AdamWState(
                self.params, lr=lr, weight_decay=weight_decay, max_grad_norm=max_grad_norm
            )
        else:
            raise ValueError(f"Unsupported optimizer {optimizer!r}; expected 'zipsr_adamw' or 'adamw_fp32'")

    def step_cpu(self, x: np.ndarray, target: np.ndarray) -> StepMetrics:
        """Run one full 4-bit forward + backward + ZipSR-AdamW step on CPU."""
        self.step_count += 1
        loss, grads, _ = mlp_2layer_fwd_bwd_oracle(
            x,
            target,
            self.params,
            recipe=self.recipe,
            seed=self.seed,
            step=self.step_count,
        )
        param_grads = {k: grads[k] for k in self.params}
        gnorm = self.opt.step(self.params, param_grads)
        return StepMetrics(
            step=self.step_count,
            loss=loss,
            grad_norm=gnorm,
            recipe=self.recipe,
            optimizer=self.optimizer_name,
        )

    @staticmethod
    def precompile_step_kernels(
        targets: tuple[str, ...] = PORTABLE_BLACKWELL_TARGETS,
        *,
        in_dtype: str = "bfloat16",
    ) -> list[dict[str, Any]]:
        """Precompile every PTX glue kernel required for one full Quartet II NVFP4 training step on CPU."""
        out: list[dict[str, Any]] = []
        for tgt in targets:
            compiled = [
                ("fused_rmsnorm_rht16_46", compile_fused_rmsnorm_rht_nvfp4(tgt, in_dtype, "four_over_six", True)),
                ("fused_swiglu_rht16_46", compile_fused_swiglu_rht_nvfp4(tgt, in_dtype, "four_over_six", True)),
                ("weight_2d_16x16_wt", compile_nvfp4_weight_2d_16x16(tgt, in_dtype, True)),
                ("dual_layout_ms_eden", compile_nvfp4_dual_layout(tgt, in_dtype, "ms_eden", True)),
                ("dual_layout_nvfp4_sr", compile_nvfp4_dual_layout(tgt, in_dtype, "nvfp4_sr", True)),
                ("rht16_ms_eden", compile_nvfp4_rht_quant_1x16(tgt, in_dtype, "ms_eden", True)),
            ]
            for label, (kname, _cubin, st, _ptx) in compiled:
                out.append(
                    {
                        "label": label,
                        "kernel_name": kname,
                        "target": tgt,
                        "regs": int(st["regs"]),
                        "stack_bytes": int(st["stack_bytes"]),
                        "smem_bytes": int(st["smem_bytes"]),
                        "fence_lint": str(st["fence_lint"]),
                    }
                )
        return out


def run_synthetic_pretraining_proof(
    *,
    steps: int = 10,
    batch_tokens: int = 32,
    d_model: int = 32,
    d_ff: int = 64,
    recipe: str = "quartet2_ms_eden",
    optimizer: str = "zipsr_adamw",
    lr: float = 2.5e-2,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run an end-to-end synthetic `steps`-step 2-layer SwiGLU pretraining loop and return loss trajectory."""
    rng = np.random.default_rng(seed + 77)
    x = rng.standard_normal((batch_tokens, d_model)).astype(np.float64) * 0.8
    # Smooth learnable teacher mapping
    w_t1 = rng.standard_normal((d_ff, d_model)) / math.sqrt(d_model)
    w_t2 = rng.standard_normal((d_model, d_ff)) / math.sqrt(d_ff)
    z = x @ w_t1.T
    target = ((z / (1.0 + np.exp(-z))) * (x @ w_t1.T)) @ w_t2.T

    trainer = Quartet2NVFP4Trainer(
        d_model,
        d_ff,
        recipe=recipe,
        optimizer=optimizer,
        lr=lr,
        weight_decay=1e-3,
        max_grad_norm=2.0,
        seed=seed,
    )
    losses: list[float] = []
    grad_norms: list[float] = []
    for _ in range(steps):
        m = trainer.step_cpu(x, target)
        losses.append(m.loss)
        grad_norms.append(m.grad_norm)

    return {
        "recipe": recipe,
        "optimizer": optimizer,
        "steps": steps,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_drop_ratio": losses[-1] / max(losses[0], 1e-30),
        "losses": losses,
        "grad_norms": grad_norms,
        "optimizer_state_bytes": trainer.opt.state_bytes,
    }
