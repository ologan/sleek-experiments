# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Exact float64 NumPy oracle for KL=0 RLVR losses, analytic gradients, batch-invariant BF16 forward, and VRAM math.

Zero-PyTorch clean-room reference backing:
  - ``rl_loss_ptx.py`` (GRPO / DAPO Clip-Higher / GSPO / CISPO + Schulman k3 ref KL + TIS + entropy bonus)
  - ``kl0_engine.py`` (batch-invariant BF16 transformer rollout + trainer sharing one parameter slab)
  - ``kl0_audit.py`` (exact KL=0 parity, mismatch-injection ablation, and peak VRAM comparison)

All RLVR objectives are implemented in exact float64 with closed-form analytical gradients verified against
central finite differences (``eps = 1e-6``) in ``tests/test_kl0_rlvr_cpu.py``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

__all__ = [
    "ALGORITHMS",
    "ALG_TO_ID",
    "LOSS_NORMS",
    "NORM_TO_ID",
    "RLConfig",
    "RLLossOracleResult",
    "batch_invariant_bf16_causal_attn_np",
    "batch_invariant_bf16_linear_np",
    "batch_invariant_bf16_rms_norm_np",
    "batch_invariant_bf16_rope_np",
    "batch_invariant_bf16_swiglu_np",
    "choose_rl_chunk_size",
    "chunk_spans",
    "compute_group_advantages_f64",
    "estimate_rl_vram_comparison",
    "extract_logprobs_and_entropy_f64",
    "extract_logprobs_chunked_bf16_np",
    "linear_rl_loss_bwd_f64",
    "linear_rl_loss_fwd_f64",
    "rl_policy_grad_f64",
    "schulman_k3_kl_f64",
]

ALGORITHMS: tuple[str, ...] = ("grpo", "dapo", "gspo", "cispo")
ALG_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(ALGORITHMS)}

LOSS_NORMS: tuple[str, ...] = ("token_mean", "seq_mean")
NORM_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(LOSS_NORMS)}

_DEFAULT_RL_SCRATCH_BYTES = 16 << 20  # 16 MiB static [B_c, V] BF16 scratch budget (B_c=64 at V=128K)
_RATIO_LOG_CLAMP = 20.0
_KL_DELTA_CLAMP = 20.0


@dataclass(frozen=True)
class RLConfig:
    """Configuration for chunked KL=0 RLVR loss & gradients (GRPO / DAPO / GSPO / CISPO + TIS + k3 KL).

    Notes on algorithms:
      - ``"grpo"``: DeepSeekMath/DeepSeek-R1 token-level clipped surrogate (symmetric clip by default).
      - ``"dapo"``: Tsinghua/ByteDance Clip-Higher asymmetric bounds (default ``clip_low=0.2, clip_high=0.28``)
        and token-level normalization (``loss_norm="token_mean"``).
      - ``"gspo"``: Group Sequence Policy Optimization — sequence-level geometric-mean importance ratio
        ``s_q = exp(mean_{t in q}(logp_t - old_logp_t))`` with exact analytical chain-rule gradient.
      - ``"cispo"``: MiniMax-M1 Clipped Importance Sampling Policy Optimization — uses the exact C1-smooth
        antiderivative ``Phi(delta; 1-eps_low, 1+eps_high)`` whose analytical derivative is bit-for-bit
        identical to ``-w_tis * clip(r_t, 1-eps_low, 1+eps_high) * A_t`` everywhere (passing exact float64
        finite-difference gradcheck across all three clipping regimes).
    """

    algorithm: str = "grpo"
    clip_low: float = 0.2
    clip_high: float | None = None
    kl_coef: float = 0.04
    entropy_coef: float = 0.0
    tis_cap: float = 0.0
    temperature: float = 1.0
    softcap: float = 0.0
    ignore_index: int = -100
    loss_norm: str | None = None
    chunk_size: int | str = "auto"

    def __post_init__(self) -> None:
        alg = str(self.algorithm).strip().lower()
        if alg not in ALG_TO_ID:
            raise ValueError(f"Unsupported RL algorithm {self.algorithm!r}; expected one of {ALGORITHMS}")
        object.__setattr__(self, "algorithm", alg)

        cl = float(self.clip_low)
        if not (0.0 <= cl < 1.0):
            raise ValueError(f"clip_low must be in [0, 1), got {cl}")
        if self.clip_high is None:
            ch = 0.28 if alg == "dapo" else cl
        else:
            ch = float(self.clip_high)
        if ch < 0.0 or not math.isfinite(ch):
            raise ValueError(f"clip_high must be finite and >= 0, got {ch}")
        object.__setattr__(self, "clip_low", cl)
        object.__setattr__(self, "clip_high", ch)

        if self.loss_norm is None:
            ln = "seq_mean" if alg == "gspo" else "token_mean"
        else:
            ln = str(self.loss_norm).strip().lower()
        if ln not in NORM_TO_ID:
            raise ValueError(f"Unsupported loss_norm {self.loss_norm!r}; expected one of {LOSS_NORMS}")
        object.__setattr__(self, "loss_norm", ln)

        if float(self.kl_coef) < 0.0 or not math.isfinite(float(self.kl_coef)):
            raise ValueError(f"kl_coef must be finite and >= 0, got {self.kl_coef}")
        if not math.isfinite(float(self.entropy_coef)):
            raise ValueError(f"entropy_coef must be finite, got {self.entropy_coef}")
        if float(self.tis_cap) < 0.0 or not math.isfinite(float(self.tis_cap)):
            raise ValueError(f"tis_cap must be finite and >= 0, got {self.tis_cap}")
        if float(self.temperature) <= 0.0 or not math.isfinite(float(self.temperature)):
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature}")
        if float(self.softcap) < 0.0 or not math.isfinite(float(self.softcap)):
            raise ValueError(f"softcap must be finite and >= 0, got {self.softcap}")

    @property
    def alg_id(self) -> int:
        return ALG_TO_ID[self.algorithm]

    @property
    def norm_id(self) -> int:
        return NORM_TO_ID[str(self.loss_norm)]

    @property
    def ratio_low(self) -> float:
        return max(1e-6, 1.0 - float(self.clip_low))

    @property
    def ratio_high(self) -> float:
        assert self.clip_high is not None
        return 1.0 + float(self.clip_high)

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "clip_low": float(self.clip_low),
            "clip_high": float(self.clip_high if self.clip_high is not None else self.clip_low),
            "kl_coef": float(self.kl_coef),
            "entropy_coef": float(self.entropy_coef),
            "tis_cap": float(self.tis_cap),
            "temperature": float(self.temperature),
            "softcap": float(self.softcap),
            "ignore_index": int(self.ignore_index),
            "loss_norm": str(self.loss_norm),
            "chunk_size": self.chunk_size,
        }


@dataclass(frozen=True)
class RLLossOracleResult:
    """Exact float64 forward outputs and per-token diagnostics for chunked RLVR loss."""

    loss: float
    pg_loss: float
    kl_loss: float
    mean_entropy: float
    clip_frac: float
    mean_tis: float
    rollout_train_kl: float
    valid_tokens: int
    logp: np.ndarray
    lse: np.ndarray
    entropy: np.ndarray
    valid: np.ndarray
    d_logp: np.ndarray
    d_entropy: np.ndarray


def choose_rl_chunk_size(
    m: int,
    v: int,
    chunk_size: int | str = "auto",
    *,
    scratch_budget_bytes: int = _DEFAULT_RL_SCRATCH_BYTES,
) -> int:
    """Choose static token chunk size ``B_c`` keeping ``[B_c, V]`` BF16 scratch within budget & tile-aligned."""
    m_i = int(m)
    v_i = int(v)
    if m_i <= 0 or v_i <= 0:
        raise ValueError(f"choose_rl_chunk_size requires M > 0 and V > 0, got M={m_i}, V={v_i}")
    if isinstance(chunk_size, str):
        if chunk_size != "auto":
            raise ValueError(f"chunk_size must be a positive int or 'auto', got {chunk_size!r}")
        raw = max(1, int(scratch_budget_bytes) // max(1, v_i * 2))
        if raw >= m_i:
            return m_i
        for align in (128, 64, 32, 16):
            if raw >= align:
                return min(m_i, max(align, (raw // align) * align))
        return min(m_i, max(1, raw))
    bc = int(chunk_size)
    if bc <= 0:
        raise ValueError(f"chunk_size must be > 0, got {bc}")
    return min(m_i, bc)


def chunk_spans(m: int, bc: int) -> list[tuple[int, int]]:
    """Return contiguous ``[(start, end), ...]`` token chunk spans partitioning ``[0, m)``."""
    return [(s, min(int(m), s + int(bc))) for s in range(0, int(m), int(bc))]


def _normalize_seq_ids(seq_ids: np.ndarray | None, m: int) -> tuple[np.ndarray, int]:
    """Normalize sequence IDs to contiguous ``0..num_seqs-1`` int32 array."""
    if seq_ids is None:
        return np.zeros((m,), dtype=np.int32), 1
    s = np.asarray(seq_ids, dtype=np.int32).reshape(-1)
    if s.shape[0] != m:
        raise ValueError(f"seq_ids length {s.shape[0]} != token count {m}")
    if m == 0:
        return s, 0
    if int(np.min(s)) < 0:
        raise ValueError(f"seq_ids must be non-negative, got min={int(np.min(s))}")
    num_seqs = int(np.max(s)) + 1
    return s, num_seqs


def schulman_k3_kl_f64(logp_ref: np.ndarray, logp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Schulman ``k3`` non-negative KL estimator ``exp(r - l) - (r - l) - 1`` and ``d/d(logp)``."""
    delta = np.clip(np.asarray(logp_ref, dtype=np.float64) - np.asarray(logp, dtype=np.float64), -_KL_DELTA_CLAMP, _KL_DELTA_CLAMP)
    exp_d = np.exp(delta)
    kl = exp_d - delta - 1.0
    d_kl_d_logp = 1.0 - exp_d
    return kl, d_kl_d_logp


def _apply_logit_transform_f64(
    raw: np.ndarray,
    *,
    temperature: float = 1.0,
    softcap: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply optional Gemma/Grok softcap and temperature scaling; return ``(z, dz_draw)``."""
    inv_t = 1.0 / float(temperature)
    if softcap > 0.0:
        c = float(softcap)
        t_val = np.tanh(raw / c)
        z = (c * t_val) * inv_t
        dz_draw = (1.0 - t_val * t_val) * inv_t
    else:
        z = raw * inv_t
        dz_draw = np.full_like(raw, inv_t)
    return z, dz_draw


def extract_logprobs_and_entropy_f64(
    hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    *,
    temperature: float = 1.0,
    softcap: float = 0.0,
    ignore_index: int = -100,
    chunk_size: int | str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chunked exact float64 forward computing ``(logp, lse, entropy, valid)`` without full ``[M, V]``."""
    h = np.asarray(hidden, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    tg = np.asarray(targets, dtype=np.int64).reshape(-1)
    if h.ndim != 2 or w.ndim != 2 or h.shape[1] != w.shape[1] or tg.shape[0] != h.shape[0]:
        raise ValueError(f"Shape mismatch: hidden={h.shape}, weight={w.shape}, targets={tg.shape}")
    m, v = h.shape[0], w.shape[0]
    bc = choose_rl_chunk_size(m, v, chunk_size)

    logp = np.zeros((m,), dtype=np.float64)
    lse = np.zeros((m,), dtype=np.float64)
    entropy = np.zeros((m,), dtype=np.float64)
    valid = (tg != int(ignore_index)).astype(np.float64)

    for s, e in chunk_spans(m, bc):
        raw_c = h[s:e] @ w.T
        z_c, _ = _apply_logit_transform_f64(raw_c, temperature=temperature, softcap=softcap)
        mx = np.max(z_c, axis=-1, keepdims=True)
        shifted = z_c - mx
        ex = np.exp(shifted)
        sum_ex = np.sum(ex, axis=-1)
        lse_c = mx[:, 0] + np.log(sum_ex)
        # Shift-invariant entropy: H = log(S) - sum((z - m) * exp(z - m)) / S
        e_tilde = np.sum(shifted * ex, axis=-1)
        ent_c = np.maximum(0.0, np.log(sum_ex) - e_tilde / sum_ex)

        tg_c = tg[s:e]
        val_c = tg_c != int(ignore_index)
        safe_tg = np.where(val_c, tg_c, 0)
        z_tgt = z_c[np.arange(e - s), safe_tg]
        logp_c = np.where(val_c, z_tgt - lse_c, 0.0)

        lse[s:e] = lse_c
        entropy[s:e] = np.where(val_c, ent_c, 0.0)
        logp[s:e] = logp_c

    return logp, lse, entropy, valid


def rl_policy_grad_f64(
    logp: np.ndarray,
    old_logp: np.ndarray,
    advantages: np.ndarray,
    entropy: np.ndarray,
    valid: np.ndarray,
    *,
    cfg: RLConfig,
    ref_logp: np.ndarray | None = None,
    rollout_logp: np.ndarray | None = None,
    seq_ids: np.ndarray | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Exact float64 policy loss, KL, entropy, diagnostics, and ``(d_logp, d_entropy)``."""
    lp = np.asarray(logp, dtype=np.float64).reshape(-1)
    old_lp = np.asarray(old_logp, dtype=np.float64).reshape(-1)
    adv = np.asarray(advantages, dtype=np.float64).reshape(-1)
    ent = np.asarray(entropy, dtype=np.float64).reshape(-1)
    val = (np.asarray(valid, dtype=np.float64).reshape(-1) > 0.5).astype(np.float64)
    m = lp.shape[0]
    if old_lp.shape != (m,) or adv.shape != (m,) or ent.shape != (m,) or val.shape != (m,):
        raise ValueError("All per-token RL vectors must share shape [M]")

    ref_lp = old_lp if ref_logp is None else np.asarray(ref_logp, dtype=np.float64).reshape(-1)
    roll_lp = old_lp if rollout_logp is None else np.asarray(rollout_logp, dtype=np.float64).reshape(-1)
    if ref_lp.shape != (m,) or roll_lp.shape != (m,):
        raise ValueError("ref_logp and rollout_logp must have shape [M]")

    s_ids, num_seqs = _normalize_seq_ids(seq_ids, m)

    # Sequence lengths and normalization weights W_t
    seq_lens = np.zeros((num_seqs,), dtype=np.float64)
    np.add.at(seq_lens, s_ids, val)
    n_valid_tok = float(np.sum(val))
    n_valid_seq = float(np.sum(seq_lens > 0.0))

    if cfg.loss_norm == "token_mean":
        w_tok = np.where(val > 0.5, 1.0 / n_valid_tok, 0.0) if n_valid_tok > 0.0 else np.zeros((m,), dtype=np.float64)
    else:
        if n_valid_seq > 0.0:
            denom = np.maximum(seq_lens[s_ids], 1.0) * n_valid_seq
            w_tok = np.where(val > 0.5, 1.0 / denom, 0.0)
        else:
            w_tok = np.zeros((m,), dtype=np.float64)

    r_lo = cfg.ratio_low
    r_hi = cfg.ratio_high
    ln_r_lo = math.log(r_lo)
    ln_r_hi = math.log(r_hi)
    tis_cap = float(cfg.tis_cap)

    # TIS importance correction weight (stop-gradient): min(exp(old_logp - rollout_logp), C_tis)
    if tis_cap > 0.0 and rollout_logp is not None:
        tis_delta = np.clip(old_lp - roll_lp, -_RATIO_LOG_CLAMP, _RATIO_LOG_CLAMP)
        w_tis_tok = np.minimum(np.exp(tis_delta), tis_cap)
    else:
        w_tis_tok = np.ones((m,), dtype=np.float64)

    pg_loss_tok = np.zeros((m,), dtype=np.float64)
    d_pg_d_logp = np.zeros((m,), dtype=np.float64)
    clipped_tok = np.zeros((m,), dtype=np.float64)
    eff_tis_tok = w_tis_tok.copy()

    if cfg.algorithm in ("grpo", "dapo"):
        delta = np.clip(lp - old_lp, -_RATIO_LOG_CLAMP, _RATIO_LOG_CLAMP)
        ratio = np.exp(delta)
        ratio_clipped = np.clip(ratio, r_lo, r_hi)
        surr_unclipped = ratio * adv
        surr_clipped = ratio_clipped * adv
        is_clipped = ((adv > 0.0) & (ratio > r_hi)) | ((adv < 0.0) & (ratio < r_lo))
        surr = np.where(is_clipped, surr_clipped, surr_unclipped)
        pg_loss_tok = -w_tis_tok * surr
        d_pg_d_logp = np.where(is_clipped, 0.0, -w_tis_tok * ratio * adv) * w_tok
        clipped_tok = is_clipped.astype(np.float64)
    elif cfg.algorithm == "cispo":
        # Exact C1-smooth CISPO antiderivative Phi(delta; r_lo, r_hi):
        #   d/d(delta) Phi == clip(exp(delta), r_lo, r_hi) identically at every point!
        delta = np.clip(lp - old_lp, -_RATIO_LOG_CLAMP, _RATIO_LOG_CLAMP)
        ratio = np.exp(delta)
        below = ratio < r_lo
        above = ratio > r_hi
        phi = np.where(
            below,
            r_lo * (delta - ln_r_lo + 1.0),
            np.where(above, r_hi * (delta - ln_r_hi + 1.0), ratio),
        )
        r_clip = np.clip(ratio, r_lo, r_hi)
        pg_loss_tok = -w_tis_tok * adv * phi
        d_pg_d_logp = -w_tis_tok * r_clip * adv * w_tok
        clipped_tok = (below | above).astype(np.float64)
    elif cfg.algorithm == "gspo":
        # Sequence-level geometric mean ratio s_q = exp(mean_{t in q}(logp_t - old_logp_t))
        seq_sum_delta = np.zeros((num_seqs,), dtype=np.float64)
        seq_sum_adv = np.zeros((num_seqs,), dtype=np.float64)
        seq_sum_tis = np.zeros((num_seqs,), dtype=np.float64)
        np.add.at(seq_sum_delta, s_ids, val * (lp - old_lp))
        np.add.at(seq_sum_adv, s_ids, val * adv)
        np.add.at(seq_sum_tis, s_ids, val * (old_lp - roll_lp))

        safe_lens = np.maximum(seq_lens, 1.0)
        mean_delta_q = np.clip(seq_sum_delta / safe_lens, -_RATIO_LOG_CLAMP, _RATIO_LOG_CLAMP)
        mean_adv_q = seq_sum_adv / safe_lens
        s_q = np.exp(mean_delta_q)
        s_q_clip = np.clip(s_q, r_lo, r_hi)
        if tis_cap > 0.0 and rollout_logp is not None:
            mean_tis_q = np.clip(seq_sum_tis / safe_lens, -_RATIO_LOG_CLAMP, _RATIO_LOG_CLAMP)
            w_tis_q = np.minimum(np.exp(mean_tis_q), tis_cap)
        else:
            w_tis_q = np.ones((num_seqs,), dtype=np.float64)

        is_clip_q = ((mean_adv_q > 0.0) & (s_q > r_hi)) | ((mean_adv_q < 0.0) & (s_q < r_lo))
        surr_q = np.where(is_clip_q, s_q_clip * mean_adv_q, s_q * mean_adv_q)

        # Map back to tokens: exact derivative is -W_t * w_tis_q * s_q * mean_adv_q (for BOTH token_mean & seq_mean!)
        pg_loss_tok = -w_tis_q[s_ids] * surr_q[s_ids]
        d_pg_d_logp = np.where(is_clip_q[s_ids], 0.0, -w_tis_q[s_ids] * s_q[s_ids] * mean_adv_q[s_ids]) * w_tok
        clipped_tok = is_clip_q[s_ids].astype(np.float64)
        eff_tis_tok = w_tis_q[s_ids]
    else:
        raise ValueError(f"Unsupported algorithm {cfg.algorithm!r}")

    # Schulman k3 KL penalty against ref_logp
    kl_tok, d_kl_d_logp_tok = schulman_k3_kl_f64(ref_lp, lp)
    kl_coef = float(cfg.kl_coef)
    ent_coef = float(cfg.entropy_coef)

    d_logp = np.where(val > 0.5, d_pg_d_logp + w_tok * kl_coef * d_kl_d_logp_tok, 0.0)
    d_entropy = np.where(val > 0.5, -w_tok * ent_coef, 0.0)

    pg_loss = float(np.sum(w_tok * pg_loss_tok))
    kl_loss = float(np.sum(w_tok * kl_tok))
    mean_ent = float(np.sum(w_tok * ent))
    total_loss = pg_loss + kl_coef * kl_loss - ent_coef * mean_ent

    # Diagnostics (token-averaged over valid tokens)
    inv_tok = (1.0 / n_valid_tok) if n_valid_tok > 0.0 else 0.0
    clip_frac = float(np.sum(val * clipped_tok) * inv_tok)
    mean_tis = float(np.sum(val * eff_tis_tok) * inv_tok)
    roll_kl_tok, _ = schulman_k3_kl_f64(roll_lp, lp)
    rollout_train_kl = float(np.sum(val * roll_kl_tok) * inv_tok)

    metrics = {
        "loss": total_loss,
        "pg_loss": pg_loss,
        "kl_loss": kl_loss,
        "mean_entropy": mean_ent,
        "clip_frac": clip_frac,
        "mean_tis": mean_tis,
        "rollout_train_kl": rollout_train_kl,
        "valid_tokens": float(int(n_valid_tok)),
    }
    return metrics, d_logp, d_entropy


def linear_rl_loss_fwd_f64(
    hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    old_logp: np.ndarray,
    advantages: np.ndarray,
    *,
    cfg: RLConfig,
    ref_logp: np.ndarray | None = None,
    rollout_logp: np.ndarray | None = None,
    seq_ids: np.ndarray | None = None,
) -> RLLossOracleResult:
    """Exact float64 chunked forward for GRPO / DAPO / GSPO / CISPO + Schulman k3 KL + TIS."""
    logp, lse, entropy, valid = extract_logprobs_and_entropy_f64(
        hidden,
        weight,
        targets,
        temperature=cfg.temperature,
        softcap=cfg.softcap,
        ignore_index=cfg.ignore_index,
        chunk_size=cfg.chunk_size,
    )
    metrics, d_logp, d_entropy = rl_policy_grad_f64(
        logp,
        old_logp,
        advantages,
        entropy,
        valid,
        cfg=cfg,
        ref_logp=ref_logp,
        rollout_logp=rollout_logp,
        seq_ids=seq_ids,
    )
    return RLLossOracleResult(
        loss=metrics["loss"],
        pg_loss=metrics["pg_loss"],
        kl_loss=metrics["kl_loss"],
        mean_entropy=metrics["mean_entropy"],
        clip_frac=metrics["clip_frac"],
        mean_tis=metrics["mean_tis"],
        rollout_train_kl=metrics["rollout_train_kl"],
        valid_tokens=int(metrics["valid_tokens"]),
        logp=logp,
        lse=lse,
        entropy=entropy,
        valid=valid,
        d_logp=d_logp,
        d_entropy=d_entropy,
    )


def linear_rl_loss_bwd_f64(
    hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    old_logp: np.ndarray,
    advantages: np.ndarray,
    d_loss: float = 1.0,
    *,
    cfg: RLConfig,
    ref_logp: np.ndarray | None = None,
    rollout_logp: np.ndarray | None = None,
    seq_ids: np.ndarray | None = None,
    need_dh: bool = True,
    need_dw: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Exact float64 chunked analytical backward returning ``(d_hidden, d_weight)`` without ``[M, V]``."""
    h = np.asarray(hidden, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    tg = np.asarray(targets, dtype=np.int64).reshape(-1)
    m, d = h.shape
    v = w.shape[0]
    bc = choose_rl_chunk_size(m, v, cfg.chunk_size)

    fwd = linear_rl_loss_fwd_f64(
        h,
        w,
        tg,
        old_logp,
        advantages,
        cfg=cfg,
        ref_logp=ref_logp,
        rollout_logp=rollout_logp,
        seq_ids=seq_ids,
    )
    dl = float(d_loss)
    dh = np.zeros((m, d), dtype=np.float64) if need_dh else None
    dw = np.zeros((v, d), dtype=np.float64) if need_dw else None

    for s, e in chunk_spans(m, bc):
        h_c = h[s:e]
        tg_c = tg[s:e]
        val_c = tg_c != int(cfg.ignore_index)
        raw_c = h_c @ w.T
        z_c, dz_draw = _apply_logit_transform_f64(raw_c, temperature=cfg.temperature, softcap=cfg.softcap)

        lse_c = fwd.lse[s:e, None]
        ent_c = fwd.entropy[s:e, None]
        d_lp_c = (fwd.d_logp[s:e] * dl)[:, None]
        d_ent_c = (fwd.d_entropy[s:e] * dl)[:, None]

        p_c = np.exp(z_c - lse_c)
        # dL/dz_{t,v} = d_logp_t * (1_{v == y_t} - p_{t,v}) - d_entropy_t * p_{t,v} * ((z_{t,v} - lse_t) + H_t)
        dl_dz = -d_lp_c * p_c - d_ent_c * p_c * ((z_c - lse_c) + ent_c)
        valid_rows = np.nonzero(val_c)[0]
        if valid_rows.size > 0:
            dl_dz[valid_rows, tg_c[valid_rows]] += d_lp_c[valid_rows, 0]
        dl_draw = np.where(val_c[:, None], dl_dz * dz_draw, 0.0)

        if dh is not None:
            dh[s:e] = dl_draw @ w
        if dw is not None:
            dw += dl_draw.T @ h_c

    return dh, dw


def compute_group_advantages_f64(
    rewards: np.ndarray,
    *,
    group_size: int,
    normalize_std: bool = True,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute GRPO / Dr.GRPO group-relative advantages from scalar completion rewards."""
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    g = int(group_size)
    if g <= 0 or (r.size % g) != 0:
        raise ValueError(f"rewards length {r.size} must be divisible by group_size={g}")
    rg = r.reshape(-1, g)
    mean = np.mean(rg, axis=-1, keepdims=True)
    diff = rg - mean
    if normalize_std:
        std = np.std(rg, axis=-1, keepdims=True)
        adv = diff / (std + float(eps))
    else:
        adv = diff
    return adv.reshape(-1)


# ---------------------------------------------------------------------------
# Batch-Invariant Exact-BF16 CPU Emulation Primitives (Row-Independent Reductions)
# ---------------------------------------------------------------------------


def _bf16_round_f32(x: np.ndarray) -> np.ndarray:
    """Round float32 array to exact IEEE BF16 RNE and unpack back to float32."""
    return bf16_u16_to_f32(f32_to_bf16_u16(np.ascontiguousarray(x, dtype=np.float32)))


def batch_invariant_bf16_linear_np(
    x_f32: np.ndarray,
    w_f32: np.ndarray,
    *,
    bk: int = 16,
) -> np.ndarray:
    """Row-independent fixed-BK BF16 GEMM ``out[M, N] = x[M, K] @ w[N, K].T``.

    Every row ``i`` executes the EXACT same sequential ``BK``-tiled FP32 accumulation tree
    independent of batch size ``M``, guaranteeing 0-bit batch invariance across ``M=1, 3, 7, 16``
    (matching ``sleek.splitk.splitk_bf16_gemm(..., split_k=1, tile_m=16)`` on Blackwell GPUs).
    """
    x_bf = _bf16_round_f32(x_f32)
    w_bf = _bf16_round_f32(w_f32)
    m, k = x_bf.shape
    n, kw = w_bf.shape
    if k != kw:
        raise ValueError(f"Linear K mismatch: x={x_bf.shape}, w={w_bf.shape}")
    acc = np.zeros((m, n), dtype=np.float32)
    step = int(bk)
    for k0 in range(0, k, step):
        k1 = min(k, k0 + step)
        # Explicit per-element FP32 FMA tree over BK block so BLAS SGEMM blocking never varies with M!
        xb = x_bf[:, k0:k1]  # [M, bk]
        wb = w_bf[:, k0:k1]  # [N, bk]
        for j in range(k1 - k0):
            acc = acc + xb[:, j : j + 1] * wb[None, :, j]
    return _bf16_round_f32(acc)


def batch_invariant_bf16_rms_norm_np(
    x_f32: np.ndarray,
    weight_f32: np.ndarray,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Row-independent BF16 RMSNorm with fixed column accumulation order (0-bit batch-invariant)."""
    x_bf = _bf16_round_f32(x_f32)
    w_bf = _bf16_round_f32(weight_f32)
    d = x_bf.shape[-1]
    sq_sum = np.zeros(x_bf.shape[:-1], dtype=np.float32)
    for c in range(d):
        v = x_bf[..., c]
        sq_sum = sq_sum + v * v
    inv_rms = (np.float32(1.0) / np.sqrt(sq_sum / np.float32(d) + np.float32(eps))).astype(np.float32)
    out = x_bf * inv_rms[..., None] * w_bf
    return _bf16_round_f32(out)


def batch_invariant_bf16_rope_np(
    x_f32: np.ndarray,
    cos_f32: np.ndarray,
    sin_f32: np.ndarray,
) -> np.ndarray:
    """Per-token interleaved RoPE ``x: [B, S, H, D]``, ``cos/sin: [S, D//2]`` -> BF16."""
    x_bf = _bf16_round_f32(x_f32)
    b, s, h, d = x_bf.shape
    half = d // 2
    xe = x_bf[..., 0::2]
    xo = x_bf[..., 1::2]
    c = cos_f32[:s, :half].astype(np.float32)[None, :, None, :]
    sn = sin_f32[:s, :half].astype(np.float32)[None, :, None, :]
    out = np.empty_like(x_bf)
    out[..., 0::2] = c * xe - sn * xo
    out[..., 1::2] = sn * xe + c * xo
    return _bf16_round_f32(out)


def batch_invariant_bf16_swiglu_np(gate_f32: np.ndarray, up_f32: np.ndarray) -> np.ndarray:
    """Elementwise BF16 SwiGLU ``silu(gate) * up`` (0-bit batch-invariant)."""
    g = _bf16_round_f32(gate_f32)
    u = _bf16_round_f32(up_f32)
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(g, np.float32(-88.0), np.float32(88.0))))
    return _bf16_round_f32((g * sig) * u)


def batch_invariant_bf16_causal_attn_np(
    q_f32: np.ndarray,
    k_f32: np.ndarray,
    v_f32: np.ndarray,
) -> np.ndarray:
    """Batch-invariant causal online-softmax attention ``[B, S, H, D]`` (GQA supported, 0-bit batch-invariant).

    Uses a strictly sequential causal KV order ``t_k = 0..t_q`` per query position ``(b, h, t_q)`` so
    changing batch size ``B`` never alters a single floating-point operation for any sequence.
    """
    q = _bf16_round_f32(q_f32)
    k = _bf16_round_f32(k_f32)
    v = _bf16_round_f32(v_f32)
    b, s, hq, d = q.shape
    hkv = k.shape[2]
    gqa = hq // hkv
    scale = np.float32(1.0 / math.sqrt(float(d)))
    out = np.zeros((b, s, hq, d), dtype=np.float32)

    for bi in range(b):
        for hi in range(hq):
            kvi = hi // gqa
            for tq in range(s):
                m_cur = np.float32(-1e30)
                s_cur = np.float32(0.0)
                acc = np.zeros((d,), dtype=np.float32)
                qv = q[bi, tq, hi]
                for tk in range(tq + 1):
                    kv = k[bi, tk, kvi]
                    dot = np.float32(0.0)
                    for di in range(d):
                        dot = np.float32(dot + qv[di] * kv[di])
                    sc = np.float32(dot * scale)
                    m_new = np.maximum(m_cur, sc)
                    if s_cur == np.float32(0.0):
                        acc = v[bi, tk, kvi].copy()
                        s_cur = np.float32(1.0)
                        m_cur = sc
                    else:
                        e_a = np.exp(np.maximum(np.float32(m_cur - m_new), np.float32(-88.0)))
                        e_b = np.exp(np.maximum(np.float32(sc - m_new), np.float32(-88.0)))
                        acc = acc * e_a + v[bi, tk, kvi] * e_b
                        s_cur = np.float32(s_cur * e_a + e_b)
                        m_cur = m_new
                out[bi, tq, hi] = acc / s_cur
    return _bf16_round_f32(out)


def extract_logprobs_chunked_bf16_np(
    hidden_f32: np.ndarray,
    lm_head_f32: np.ndarray,
    targets: np.ndarray,
    *,
    temperature: float = 1.0,
    softcap: float = 0.0,
    ignore_index: int = -100,
    chunk_size: int | str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact BF16-logit, FP32-online-LSE chunked logprob + entropy extractor (0-bit batch-invariant).

    Used identically by BOTH the CPU rollout generator AND the CPU trainer forward so
    ``logp_rollout`` and ``logp_train`` match bit-for-bit across ``B=1, 3, 7, 16``.
    """
    h = np.asarray(hidden_f32, dtype=np.float32)
    w = np.asarray(lm_head_f32, dtype=np.float32)
    tg = np.asarray(targets, dtype=np.int64).reshape(-1)
    m, v = h.shape[0], w.shape[0]
    bc = choose_rl_chunk_size(m, v, chunk_size)

    logp = np.zeros((m,), dtype=np.float32)
    lse = np.zeros((m,), dtype=np.float32)
    entropy = np.zeros((m,), dtype=np.float32)
    inv_t = np.float32(1.0 / float(temperature))

    for s, e in chunk_spans(m, bc):
        logits_bf16 = batch_invariant_bf16_linear_np(h[s:e], w)
        for ri in range(e - s):
            row = logits_bf16[ri].astype(np.float32)
            if softcap > 0.0:
                c = np.float32(softcap)
                z = c * np.tanh(row / c) * inv_t
            else:
                z = row * inv_t
            # Fixed sequential online-LSE + shift-invariant entropy (identical regardless of B!)
            m_cur = np.float32(z[0])
            s_cur = np.float32(1.0)
            e_cur = np.float32(0.0)
            for vi in range(1, v):
                zv = z[vi]
                m_new = np.maximum(m_cur, zv)
                da = np.maximum(np.float32(m_cur - m_new), np.float32(-88.0))
                db = np.maximum(np.float32(zv - m_new), np.float32(-88.0))
                ea = np.exp(da)
                eb = np.exp(db)
                e_cur = np.float32(ea * (e_cur + da * s_cur) + eb * db)
                s_cur = np.float32(ea * s_cur + eb)
                m_cur = m_new
            log_s = np.log(s_cur)
            lse_val = np.float32(m_cur + log_s)
            ent_val = np.maximum(np.float32(0.0), np.float32(log_s - e_cur / s_cur))
            lse[s + ri] = lse_val
            t_id = int(tg[s + ri])
            if t_id != int(ignore_index):
                logp[s + ri] = np.float32(z[t_id] - lse_val)
                entropy[s + ri] = ent_val
            else:
                logp[s + ri] = np.float32(0.0)
                entropy[s + ri] = np.float32(0.0)

    return logp, lse, entropy


# ---------------------------------------------------------------------------
# Peak VRAM Budget Math: Naive [B, S, V] Materialized vs Sleek Chunked [B_c, V]
# ---------------------------------------------------------------------------


def estimate_rl_vram_comparison(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 128_256,
    *,
    chunk_size: int | str = "auto",
    scratch_budget_bytes: int = _DEFAULT_RL_SCRATCH_BYTES,
) -> dict[str, Any]:
    """Exact VRAM comparison between naive ``[B, S, V]`` logit materialization and Sleek chunked ``[B_c, V]``."""
    b = int(batch_size)
    s = int(seq_len)
    v = int(vocab_size)
    if b <= 0 or s <= 0 or v <= 0:
        raise ValueError(f"batch_size, seq_len, vocab_size must be > 0, got {(b, s, v)}")
    m = b * s
    bc = choose_rl_chunk_size(m, v, chunk_size, scratch_budget_bytes=scratch_budget_bytes)

    # Naive BF16: logits [M, V] BF16 + d_logits [M, V] BF16 (2 * 2 * M * V)
    naive_bf16_bytes = 2 * m * v * 2
    # Naive FP32 (standard PyTorch F.cross_entropy / RL log_softmax in FP32): logits + log_probs + d_logits = 2 * 4 * M * V
    naive_fp32_bytes = 2 * m * v * 4

    # Sleek chunked static scratch:
    #   - ONE [B_c, V] BF16 scratch buffer (reused in-place for forward logits & backward d_logits)
    #   - Per-token FP32 scalars: logp, lse, entropy, valid, d_logp, d_entropy, row_loss, row_pg (8 * M * 4)
    #   - Per-sequence FP32 stats: 4 * B * 4 + 16 scalars
    chunk_logit_bytes = bc * v * 2
    per_token_scalar_bytes = (8 * m + 4 * b + 16) * 4
    sleek_chunked_bytes = chunk_logit_bytes + per_token_scalar_bytes

    gib = float(1 << 30)
    mib = float(1 << 20)
    return {
        "batch_size": b,
        "seq_len": s,
        "tokens": m,
        "vocab_size": v,
        "chunk_size": bc,
        "num_chunks": (m + bc - 1) // bc,
        "naive_bf16_bytes": naive_bf16_bytes,
        "naive_fp32_bytes": naive_fp32_bytes,
        "sleek_chunk_logit_bytes": chunk_logit_bytes,
        "sleek_scalar_bytes": per_token_scalar_bytes,
        "sleek_chunked_bytes": sleek_chunked_bytes,
        "naive_bf16_gib": round(naive_bf16_bytes / gib, 4),
        "naive_fp32_gib": round(naive_fp32_bytes / gib, 4),
        "sleek_chunked_mib": round(sleek_chunked_bytes / mib, 4),
        "bytes_saved_vs_bf16": max(0, naive_bf16_bytes - sleek_chunked_bytes),
        "bytes_saved_vs_fp32": max(0, naive_fp32_bytes - sleek_chunked_bytes),
        "reduction_factor_vs_bf16": round(float(naive_bf16_bytes) / float(sleek_chunked_bytes), 2),
        "reduction_factor_vs_fp32": round(float(naive_fp32_bytes) / float(sleek_chunked_bytes), 2),
        "naive_bf16_fits_80g": naive_bf16_bytes < int(80 * gib),
        "naive_bf16_fits_b200_180g": naive_bf16_bytes < int(180 * gib),
        "sleek_fits_32g": sleek_chunked_bytes < int(32 * gib),
    }
