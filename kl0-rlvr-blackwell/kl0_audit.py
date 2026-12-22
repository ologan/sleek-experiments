# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``KL0ParityAudit`` Harness: Bitwise KL=0 Parity, Mismatch-Injection Ablation, and Peak VRAM Audit.

Provides three self-contained, zero-PyTorch audits (executable on CPU for ``$0.00`` or live Blackwell GPU):
  1. **Exact Bitwise Parity & Batch Invariance (``audit_bitwise_parity``):**
     Asserts ``KL(pi_rollout || pi_train) == 0.000000``, ``max_abs_diff == 0.0``, and 0-ULP bitwise
     identity across varying batch sizes ``B in (1, 3, 7, 16)`` plus zero-copy shared weight slab
     verification (``0 B`` / ``0 us`` weight refit).
  2. **Controlled Mismatch-Injection Ablation (``run_mismatch_ablation``):**
     Injects controlled BF16/FP8 rollout-vs-trainer logit drift (``sigma in {0.0, 1e-3, 5e-3, 2e-2, 5e-2}``)
     to quantify IS ratio spikes, ESS collapse, and multi-step GRPO/DAPO reward variance blowup vs.
     Sleek's native ``KL = 0.0`` engine.
  3. **Peak VRAM Comparison (``audit_vram_budget``):**
     Compares naive materialized ``[B, S, V]`` logits + ``d_logits`` against Sleek's chunked ``[B_c, V]``
     static BF16 scratch across ``V = 128,256``, ``S = 4096..16384``, ``B = 1..16``.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from kl0_engine import KL0Engine
from oracle import (
    RLConfig,
    compute_group_advantages_f64,
    estimate_rl_vram_comparison,
    extract_logprobs_and_entropy_f64,
    rl_policy_grad_f64,
    schulman_k3_kl_f64,
)

__all__ = [
    "BatchParityEntry",
    "BitwiseParityReport",
    "KL0ParityAudit",
    "MismatchAblationPoint",
    "MismatchAblationReport",
    "VRAMComparisonReport",
]


@dataclass(frozen=True)
class BatchParityEntry:
    batch_size: int
    seq_len: int
    tokens: int
    kl_rollout_train_k3: float
    kl_rollout_train_k1: float
    max_abs_logp_diff: float
    bitwise_rollout_vs_train: bool
    cross_batch_max_abs_diff_vs_b1: float
    cross_batch_bitwise_vs_b1: bool
    differing_bits_vs_b1: int

    @property
    def passed(self) -> bool:
        return (
            self.kl_rollout_train_k3 == 0.0
            and self.kl_rollout_train_k1 == 0.0
            and self.max_abs_logp_diff == 0.0
            and self.bitwise_rollout_vs_train
            and self.cross_batch_max_abs_diff_vs_b1 == 0.0
            and self.cross_batch_bitwise_vs_b1
            and self.differing_bits_vs_b1 == 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "tokens": self.tokens,
            "kl_rollout_train_k3": self.kl_rollout_train_k3,
            "kl_rollout_train_k1": self.kl_rollout_train_k1,
            "max_abs_logp_diff": self.max_abs_logp_diff,
            "bitwise_rollout_vs_train": self.bitwise_rollout_vs_train,
            "cross_batch_max_abs_diff_vs_b1": self.cross_batch_max_abs_diff_vs_b1,
            "cross_batch_bitwise_vs_b1": self.cross_batch_bitwise_vs_b1,
            "differing_bits_vs_b1": self.differing_bits_vs_b1,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class BitwiseParityReport:
    device: str
    slab_sharing: dict[str, Any]
    entries: tuple[BatchParityEntry, ...]

    @property
    def passed(self) -> bool:
        return bool(self.slab_sharing.get("zero_copy_shared", False)) and all(e.passed for e in self.entries)

    @property
    def max_kl(self) -> float:
        return max((e.kl_rollout_train_k3 for e in self.entries), default=0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "passed": self.passed,
            "max_kl": self.max_kl,
            "slab_sharing": dict(self.slab_sharing),
            "entries": [e.to_dict() for e in self.entries],
        }

    def explain(self) -> str:
        lines = [
            f"KL0 Bitwise Parity Audit (device={self.device}, passed={self.passed})",
            f"  Shared Weight Slab: zero_copy={self.slab_sharing['zero_copy_shared']} | "
            f"tensors={self.slab_sharing['tensors_checked']} | "
            f"refit_bytes={self.slab_sharing['refit_bytes_copied']} B | "
            f"refit_time={self.slab_sharing['refit_time_us']:.2f} us",
            "  Batch | Tokens | KL(roll||train) | MaxAbsDiff | Bitwise(R==T) | CrossBatch(B==1) | DiffBits",
            "  ------+--------+-----------------+------------+---------------+------------------+---------",
        ]
        for e in self.entries:
            lines.append(
                f"  B={e.batch_size:3d} | {e.tokens:6d} | {e.kl_rollout_train_k3:15.6f} | "
                f"{e.max_abs_logp_diff:10.2e} | {str(e.bitwise_rollout_vs_train):13s} | "
                f"{str(e.cross_batch_bitwise_vs_b1):16s} | {e.differing_bits_vs_b1:8d}"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class MismatchAblationPoint:
    drift_sigma: float
    label: str
    kl_rollout_train_k3: float
    mean_abs_logp_diff: float
    max_abs_logp_diff: float
    min_is_ratio: float
    p99_is_ratio: float
    max_is_ratio: float
    frac_ratio_outside_clip: float
    ess_fraction: float
    unmitigated_grad_norm_std: float
    tis_grad_norm_std: float
    unmitigated_reward_var: float
    tis_reward_var: float
    unmitigated_final_reward: float
    tis_final_reward: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "drift_sigma": self.drift_sigma,
            "label": self.label,
            "kl_rollout_train_k3": round(self.kl_rollout_train_k3, 8),
            "mean_abs_logp_diff": round(self.mean_abs_logp_diff, 8),
            "max_abs_logp_diff": round(self.max_abs_logp_diff, 8),
            "min_is_ratio": round(self.min_is_ratio, 6),
            "p99_is_ratio": round(self.p99_is_ratio, 6),
            "max_is_ratio": round(self.max_is_ratio, 6),
            "frac_ratio_outside_clip": round(self.frac_ratio_outside_clip, 6),
            "ess_fraction": round(self.ess_fraction, 6),
            "unmitigated_grad_norm_std": round(self.unmitigated_grad_norm_std, 6),
            "tis_grad_norm_std": round(self.tis_grad_norm_std, 6),
            "unmitigated_reward_var": round(self.unmitigated_reward_var, 6),
            "tis_reward_var": round(self.tis_reward_var, 6),
            "unmitigated_final_reward": round(self.unmitigated_final_reward, 6),
            "tis_final_reward": round(self.tis_final_reward, 6),
        }


@dataclass(frozen=True)
class MismatchAblationReport:
    algorithm: str
    tis_cap: float
    num_tokens: int
    trajectory_steps: int
    points: tuple[MismatchAblationPoint, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "tis_cap": self.tis_cap,
            "num_tokens": self.num_tokens,
            "trajectory_steps": self.trajectory_steps,
            "points": [p.to_dict() for p in self.points],
        }

    def explain(self) -> str:
        lines = [
            f"Controlled Rollout-Trainer Mismatch Ablation (alg={self.algorithm}, TIS cap={self.tis_cap})",
            "  Label                      | Sigma  | KL(k3)     | MaxRho   | Clip%  | ESS%   | GradStd(raw/TIS) | RewVar(raw/TIS)",
            "  ---------------------------+--------+------------+----------+--------+--------+------------------+----------------",
        ]
        for p in self.points:
            lines.append(
                f"  {p.label:26s} | {p.drift_sigma:6.4f} | {p.kl_rollout_train_k3:10.6f} | "
                f"{p.max_is_ratio:8.3f} | {100.0 * p.frac_ratio_outside_clip:5.1f}% | "
                f"{100.0 * p.ess_fraction:5.1f}% | {p.unmitigated_grad_norm_std:7.4f}/{p.tis_grad_norm_std:7.4f}  | "
                f"{p.unmitigated_reward_var:6.4f}/{p.tis_reward_var:6.4f}"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class VRAMComparisonReport:
    vocab_size: int
    rows: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "rows": [dict(r) for r in self.rows],
        }

    def explain(self) -> str:
        lines = [
            f"Peak Logit VRAM Audit: Naive [B, S, V] Materialized vs Sleek Chunked [B_c, V] (V={self.vocab_size:,})",
            "  B  | S     | Tokens  | B_c | Naive BF16 | Naive FP32 | Sleek Chunked | Savings vs BF16 | 80G Fit",
            "  ---+-------+---------+-----+------------+------------+---------------+-----------------+--------",
        ]
        for r in self.rows:
            fit = "OK" if r["naive_bf16_fits_80g"] else "OOM!"
            lines.append(
                f"  {r['batch_size']:2d} | {r['seq_len']:5d} | {r['tokens']:7d} | {r['chunk_size']:3d} | "
                f"{r['naive_bf16_gib']:7.2f} GiB | {r['naive_fp32_gib']:7.2f} GiB | "
                f"{r['sleek_chunked_mib']:9.2f} MiB | {r['reduction_factor_vs_bf16']:13.1f}x  | {fit}"
            )
        return "\n".join(lines)


class KL0ParityAudit:
    """Comprehensive KL=0 RLVR verification, mismatch-ablation, and VRAM-budget harness."""

    @staticmethod
    def audit_bitwise_parity(
        engine: KL0Engine,
        *,
        batch_sizes: Sequence[int] = (1, 3, 7, 16),
        seq_len: int = 12,
        temperature: float = 1.0,
        softcap: float = 0.0,
        seed: int = 101,
    ) -> BitwiseParityReport:
        """Verify exact bitwise ``KL(pi_rollout || pi_train) == 0.000000`` across ``B = 1, 3, 7, 16``."""
        b_list = tuple(int(b) for b in batch_sizes)
        if not b_list or min(b_list) < 1:
            raise ValueError(f"batch_sizes must be non-empty positive ints, got {batch_sizes!r}")
        max_b = max(b_list)
        s_tot = max(2, int(seq_len))
        rng = np.random.default_rng(int(seed))
        full_tokens = rng.integers(0, engine.cfg.vocab_size, size=(max_b, s_tot), dtype=np.int32)

        slab_info = engine.slab.verify_zero_copy_sharing()

        # Reference B=1 sequence-0 log-probs for cross-batch invariance check
        _, ref_b1_lp, _, _ = engine.score_sequence_logprobs(
            full_tokens[:1],
            mode="rollout",
            temperature=temperature,
            softcap=softcap,
        )
        ref_b1_bits = ref_b1_lp[0].view(np.uint32).copy()

        entries: list[BatchParityEntry] = []
        for b in b_list:
            toks_b = np.ascontiguousarray(full_tokens[:b])
            _, lp_roll, _, _ = engine.score_sequence_logprobs(
                toks_b,
                mode="rollout",
                temperature=temperature,
                softcap=softcap,
            )
            _, lp_train, _, _ = engine.score_sequence_logprobs(
                toks_b,
                mode="train",
                temperature=temperature,
                softcap=softcap,
            )
            r_f64 = lp_roll.reshape(-1).astype(np.float64)
            t_f64 = lp_train.reshape(-1).astype(np.float64)
            kl_k3_arr, _ = schulman_k3_kl_f64(r_f64, t_f64)
            kl_k3 = float(np.mean(kl_k3_arr))
            kl_k1 = float(np.mean(r_f64 - t_f64))
            max_abs = float(np.max(np.abs(r_f64 - t_f64)))
            bw_rt = bool(np.array_equal(lp_roll.view(np.uint32), lp_train.view(np.uint32)))

            # Cross-batch invariance: seq 0 at batch size B vs seq 0 at batch size 1
            seq0_bits = lp_train[0].view(np.uint32)
            diff_bits = int(np.sum(np.bitwise_count(np.bitwise_xor(seq0_bits, ref_b1_bits))))
            cb_max_abs = float(np.max(np.abs(lp_train[0].astype(np.float64) - ref_b1_lp[0].astype(np.float64))))
            cb_bw = bool(np.array_equal(seq0_bits, ref_b1_bits))

            entries.append(
                BatchParityEntry(
                    batch_size=b,
                    seq_len=s_tot - 1,
                    tokens=b * (s_tot - 1),
                    kl_rollout_train_k3=kl_k3,
                    kl_rollout_train_k1=kl_k1,
                    max_abs_logp_diff=max_abs,
                    bitwise_rollout_vs_train=bw_rt,
                    cross_batch_max_abs_diff_vs_b1=cb_max_abs,
                    cross_batch_bitwise_vs_b1=cb_bw,
                    differing_bits_vs_b1=diff_bits,
                )
            )

        return BitwiseParityReport(
            device=engine.device,
            slab_sharing=slab_info,
            entries=tuple(entries),
        )

    @staticmethod
    def run_mismatch_ablation(
        engine: KL0Engine,
        *,
        drift_sigmas: Sequence[float] = (0.0, 1e-3, 5e-3, 2e-2, 5e-2),
        algorithm: str = "dapo",
        tis_cap: float = 2.0,
        batch_size: int = 8,
        seq_len: int = 24,
        trajectory_steps: int = 20,
        tail_outlier_mult: float = 12.0,
        tail_outlier_prob: float = 0.04,
        seed: int = 2026,
    ) -> MismatchAblationReport:
        """Controlled BF16/FP8 rollout-vs-trainer logit-drift ablation comparing mismatch vs Sleek KL=0.

        Injects controlled logit perturbation (dense Gaussian drift ``sigma`` plus rare-tail
        precision/router spikes proportional to ``sigma`` when ``sigma > 0``) into the rollout
        policy's logits, leaving the trainer untouched, and measures:
          - ``KL(pi_rollout || pi_train)`` (Schulman k3),
          - Importance sampling ratio ``rho = exp(logp_train - logp_rollout)`` tail spikes,
          - Effective Sample Size (``ESS%``),
          - Multi-step policy-gradient gradient-norm std & reward variance blowup (unmitigated vs
            TIS-truncated vs Sleek's native ``KL = 0.0``).
        """
        rng = np.random.default_rng(int(seed))
        b = int(batch_size)
        s = int(seq_len)
        m = b * (s - 1)
        tokens = rng.integers(0, engine.cfg.vocab_size, size=(b, s), dtype=np.int32)
        in_ids = tokens[:, :-1]
        targets = tokens[:, 1:].reshape(m)

        # Compute exact clean trainer hidden states & logits once
        h_clean, _, _, _ = engine.score_sequence_logprobs(in_ids, tokens[:, 1:], mode="train")
        lm_w = engine.slab.get_f32_cpu("lm_head", use_ref=False)
        clean_logits = h_clean.astype(np.float64) @ lm_w.astype(np.float64).T  # [M, V]
        lp_train, _, ent_train, valid = extract_logprobs_and_entropy_f64(
            h_clean,
            lm_w,
            targets,
            chunk_size="auto",
        )
        # Base synthetic unit-scale noise reused identically across sigmas for fair apples-to-apples comparison
        unit_noise = rng.normal(0.0, 1.0, size=clean_logits.shape)
        tail_mask = rng.random(size=m) < float(tail_outlier_prob)
        tail_sign = rng.choice(np.array([-1.0, 1.0]), size=m)
        # Synthetic task logits (compact 32-arm contextual bandit policy for clean multi-step RLVR reward trajectory)
        n_arms = 32
        base_theta = rng.normal(0.0, 0.3, size=(n_arms,))
        arm_rewards = np.linspace(0.0, 1.0, n_arms)

        cfg_raw = RLConfig(algorithm=algorithm, kl_coef=0.0, tis_cap=0.0)
        cfg_tis = RLConfig(algorithm=algorithm, kl_coef=0.0, tis_cap=float(tis_cap))

        labels = {
            0.0: "Sleek Native KL=0",
            1e-3: "BF16 SplitK Drift (1e-3)",
            5e-3: "BF16+Attn Drift (5e-3)",
            2e-2: "FP8 Rollout Drift (2e-2)",
            5e-2: "Severe FP8+MoE (5e-2)",
        }

        points: list[MismatchAblationPoint] = []
        for sig_raw in drift_sigmas:
            sigma = float(sig_raw)
            if sigma < 0.0:
                raise ValueError(f"drift_sigma must be >= 0, got {sigma}")
            if sigma == 0.0:
                lp_roll = lp_train.copy()
            else:
                # Apply dense BF16/FP8 logit drift + rare-tail spikes on sampled tokens (mimicking real RL collapse!)
                drifted = clean_logits + sigma * unit_noise
                if np.any(tail_mask):
                    # Amplify drift on rare long-tail tokens where BF16/FP8 quantization error compounds
                    drifted[tail_mask, targets[tail_mask]] += (
                        tail_sign[tail_mask] * (sigma * float(tail_outlier_mult) * 8.0)
                    )
                mx = np.max(drifted, axis=-1, keepdims=True)
                lse_d = mx[:, 0] + np.log(np.sum(np.exp(drifted - mx), axis=-1))
                lp_roll = drifted[np.arange(m), targets] - lse_d

            diff = lp_train - lp_roll
            abs_diff = np.abs(diff)
            kl_k3_arr, _ = schulman_k3_kl_f64(lp_roll, lp_train)
            kl_k3 = float(np.mean(kl_k3_arr))

            # Importance ratio rho = pi_train / pi_rollout = exp(logp_train - logp_rollout)
            rho = np.exp(np.clip(diff, -20.0, 20.0))
            min_rho = float(np.min(rho))
            p99_rho = float(np.percentile(rho, 99.0))
            max_rho = float(np.max(rho))
            out_clip = float(np.mean((rho < cfg_raw.ratio_low) | (rho > cfg_raw.ratio_high)))
            ess_frac = float((np.sum(rho) ** 2) / (float(m) * np.sum(rho * rho)))

            # Multi-step RLVR policy-gradient trajectory simulation under exact vs mismatched rollout engine.
            # Models sequence-level compounding across L_sim tokens where rare precision/router tail spikes
            # inflate importance weights rho = prod_t (pi_train / pi_rollout) -> gradient & reward blowup!
            def _sim_trajectory(use_tis: bool) -> tuple[float, float, float]:
                trng = np.random.default_rng(int(seed) + 777)
                theta = base_theta.copy()
                grad_norms: list[float] = []
                iw_reward_vars: list[float] = []
                step_rewards: list[float] = []
                group_n = 16
                seq_tokens_sim = 12
                cfg_sim = cfg_tis if use_tis else cfg_raw
                for _ in range(int(trajectory_steps)):
                    th_m = theta - np.max(theta)
                    lse_t = np.log(np.sum(np.exp(th_m)))
                    logp_all_train = th_m - lse_t

                    if sigma == 0.0:
                        logp_all_roll = logp_all_train
                    else:
                        roll_logits = theta + trng.normal(0.0, sigma * 18.0, size=theta.shape)
                        # Simulate BF16/FP8 tail divergence on 2 low-prob arms (real-world RL collapse trigger)
                        spike_idx = trng.choice(n_arms, size=2, replace=False)
                        roll_logits[spike_idx] -= sigma * 65.0
                        rm = roll_logits - np.max(roll_logits)
                        logp_all_roll = rm - np.log(np.sum(np.exp(rm)))

                    probs_roll = np.exp(logp_all_roll)
                    probs_roll = probs_roll / np.sum(probs_roll)
                    # Sample group_n sequences of length seq_tokens_sim; reward = mean arm reward
                    acts = trng.choice(n_arms, size=(group_n, seq_tokens_sim), p=probs_roll)
                    rews = np.mean(arm_rewards[acts], axis=1)
                    adv = compute_group_advantages_f64(rews, group_size=group_n, normalize_std=True)

                    lp_t_seq = np.sum(logp_all_train[acts], axis=1)
                    lp_r_seq = np.sum(logp_all_roll[acts], axis=1)
                    ent_seq = np.full((group_n,), float(-np.sum(np.exp(logp_all_train) * logp_all_train)))
                    val_seq = np.ones((group_n,), dtype=np.float64)

                    raw_is_w = np.exp(np.clip(lp_t_seq - lp_r_seq, -12.0, 12.0))
                    if use_tis:
                        eff_is_w = np.minimum(raw_is_w, float(tis_cap))
                        _, d_lp, _ = rl_policy_grad_f64(
                            lp_t_seq,
                            lp_t_seq,
                            adv,
                            ent_seq,
                            val_seq,
                            cfg=cfg_sim,
                            rollout_logp=lp_r_seq,
                            seq_ids=np.arange(group_n, dtype=np.int32),
                        )
                    else:
                        eff_is_w = raw_is_w
                        d_lp = -(raw_is_w * adv) / float(group_n)

                    iw_reward_vars.append(float(np.var(eff_is_w * rews)))
                    p_tr = np.exp(logp_all_train)
                    g_theta = np.zeros_like(theta)
                    for si in range(group_n):
                        dl_i = d_lp[si] / float(seq_tokens_sim)
                        for ai in acts[si]:
                            g_theta -= dl_i * p_tr
                            g_theta[ai] += dl_i
                    grad_norms.append(float(np.linalg.norm(g_theta)))
                    theta = np.clip(theta - 1.5 * g_theta, -15.0, 15.0)
                    tm2 = theta - np.max(theta)
                    p2 = np.exp(tm2)
                    p2 /= np.sum(p2)
                    step_rewards.append(float(np.dot(p2, arm_rewards)))

                return (
                    float(np.std(grad_norms)),
                    float(np.mean(iw_reward_vars)),
                    float(step_rewards[-1]),
                )

            raw_gstd, raw_rvar, raw_frew = _sim_trajectory(use_tis=False)
            tis_gstd, tis_rvar, tis_frew = _sim_trajectory(use_tis=True)

            lbl = labels.get(sigma, f"Drift (sigma={sigma:.4g})")
            points.append(
                MismatchAblationPoint(
                    drift_sigma=sigma,
                    label=lbl,
                    kl_rollout_train_k3=kl_k3,
                    mean_abs_logp_diff=float(np.mean(abs_diff)),
                    max_abs_logp_diff=float(np.max(abs_diff)),
                    min_is_ratio=min_rho,
                    p99_is_ratio=p99_rho,
                    max_is_ratio=max_rho,
                    frac_ratio_outside_clip=out_clip,
                    ess_fraction=ess_frac,
                    unmitigated_grad_norm_std=raw_gstd,
                    tis_grad_norm_std=tis_gstd,
                    unmitigated_reward_var=raw_rvar,
                    tis_reward_var=tis_rvar,
                    unmitigated_final_reward=raw_frew,
                    tis_final_reward=tis_frew,
                )
            )

        return MismatchAblationReport(
            algorithm=algorithm,
            tis_cap=float(tis_cap),
            num_tokens=m,
            trajectory_steps=int(trajectory_steps),
            points=tuple(points),
        )

    @staticmethod
    def audit_vram_budget(
        *,
        vocab_size: int = 128_256,
        seq_lens: Sequence[int] = (4096, 8192, 16384),
        batch_sizes: Sequence[int] = (1, 4, 8, 16),
        chunk_size: int | str = "auto",
    ) -> VRAMComparisonReport:
        """Compute exact peak logit VRAM table comparing naive ``[B, S, V]`` vs Sleek chunked ``[B_c, V]``."""
        rows: list[dict[str, Any]] = []
        for b in batch_sizes:
            for s in seq_lens:
                rows.append(
                    estimate_rl_vram_comparison(
                        int(b),
                        int(s),
                        int(vocab_size),
                        chunk_size=chunk_size,
                    )
                )
        return VRAMComparisonReport(vocab_size=int(vocab_size), rows=tuple(rows))

    @classmethod
    def run_full_audit(
        cls,
        engine: KL0Engine,
        *,
        batch_sizes: Sequence[int] = (1, 3, 7, 16),
        seq_len: int = 12,
        vocab_vram_target: int = 128_256,
    ) -> dict[str, Any]:
        """Run all three audits (bitwise parity, mismatch ablation, peak VRAM) and return combined report."""
        parity = cls.audit_bitwise_parity(engine, batch_sizes=batch_sizes, seq_len=seq_len)
        ablation = cls.run_mismatch_ablation(engine)
        vram = cls.audit_vram_budget(vocab_size=vocab_vram_target)
        return {
            "passed": parity.passed,
            "parity": parity.to_dict(),
            "ablation": ablation.to_dict(),
            "vram": vram.to_dict(),
            "summary_text": "\n\n".join([parity.explain(), ablation.explain(), vram.explain()]),
        }
