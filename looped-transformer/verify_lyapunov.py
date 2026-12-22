# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""64-Step Cross-Blackwell Lyapunov Determinism & Batch-Invariance Verifier.

Recurrent-depth transformers iterate ``h_{t+1} = Core(h_t, x_prelude)`` up to ``K = 64`` times.
In chaotic or near-critical regimes, a tiny 1-ULP batch-size-dependent reduction difference
amplifies across deep loops, flipping early-exit halting decisions and output tokens.

This module provides:
  1. **CPU Lyapunov amplification study (``measure_lyapunov_amplification_cpu``)**: quantifies
     how a 1-ULP BF16 / ``1e-4`` perturbation compounds across ``K = 1..64`` steps vs.
     exact 0-bit deterministic replay.
  2. **Live GPU 64-step bit-exact parity (``run_lyapunov_parity_gpu``)**: executes ``K = 64``
     recurrent steps on ``B = 1`` vs ``B = 16`` (row 0 identical) in BOTH ``shared_terminal``
     GQA and ``looped_mla`` modes, asserting ``0``-bit batch invariance (``row0_b1 == row0_b16``)
     and emitting SHA-256 digests for 3-way ``RTX 5070 Ti == B200 == B300`` cross-card parity!
  3. **Cross-card digest comparator (``compare_cross_card_digests``)**.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from core_block import (
    LoopedKVState,
    LoopedModel,
    LoopedModelConfig,
    build_rope_table_f32,
    looped_model_forward_ref_f64,
    make_random_model_weights,
)
from ptx_helpers import bf16_sha256_np, to_cuda_bf16

__all__ = [
    "CHECKPOINT_STEPS",
    "compare_cross_card_digests",
    "measure_lyapunov_amplification_cpu",
    "run_lyapunov_parity_gpu",
]

CHECKPOINT_STEPS: tuple[int, ...] = (1, 8, 16, 32, 64)


def _make_prefix_kv_np(
    cfg: LoopedModelConfig,
    batch_size: int,
    kv_len_init: int,
    *,
    max_blocks_per_row: int = 4,
    seed: int = 101,
) -> tuple[dict[str, list[tuple[np.ndarray, np.ndarray]]], np.ndarray, np.ndarray]:
    """Create deterministic prefix KV caches & page tables whose row-0 is batch-size-independent!"""
    bs = cfg.block_size
    num_blocks = batch_size * max_blocks_per_row + 4
    page_table = np.zeros((batch_size, max_blocks_per_row), dtype=np.int32)
    for b in range(batch_size):
        for lb in range(max_blocks_per_row):
            page_table[b, lb] = b * max_blocks_per_row + lb
    kv_lens = np.full((batch_size,), int(kv_len_init), dtype=np.int32)

    def _alloc_pair(layer_seed: int) -> tuple[np.ndarray, np.ndarray]:
        if cfg.kv_mode == "looped_mla":
            a = np.zeros((num_blocks, bs, cfg.kv_lora_rank), dtype=np.float32)
            b_arr = np.zeros((num_blocks, bs, cfg.qk_rope_head_dim), dtype=np.float32)
        else:
            a = np.zeros((num_blocks, bs, cfg.num_kv_heads, cfg.head_dim), dtype=np.float32)
            b_arr = np.zeros((num_blocks, bs, cfg.num_kv_heads, cfg.head_dim), dtype=np.float32)
        n_prefix = max(0, kv_len_init - 1)
        for row in range(batch_size):
            # Seed strictly per (layer_seed, row) so row 0 is BIT-IDENTICAL for B=1 and B=16!
            row_rng = np.random.default_rng((seed, layer_seed, row))
            for t in range(n_prefix):
                pblk = int(page_table[row, t // bs])
                off = t % bs
                a[pblk, off] = row_rng.normal(0.0, 0.2, size=a.shape[2:]).astype(np.float32)
                b_arr[pblk, off] = row_rng.normal(0.0, 0.2, size=b_arr.shape[2:]).astype(np.float32)
        return a, b_arr

    caches: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
        "prelude": [_alloc_pair(1000 + i) for i in range(cfg.num_prelude_layers)],
        "core": [_alloc_pair(2000 + i) for i in range(cfg.num_core_layers)],
        "coda": [_alloc_pair(3000 + i) for i in range(cfg.num_coda_layers)],
    }
    return caches, page_table, kv_lens


def _row_seeded_inputs(batch_size: int, hidden_size: int, *, seed: int = 55) -> np.ndarray:
    """Generate ``[B, D]`` inputs where row ``b`` depends ONLY on ``(seed, b)`` (so ``B=1`` == ``B=16[0]``)."""
    x = np.empty((batch_size, hidden_size), dtype=np.float32)
    for b in range(batch_size):
        x[b] = np.random.default_rng((seed, b)).normal(0.0, 0.6, size=(hidden_size,)).astype(np.float32)
    return x


def measure_lyapunov_amplification_cpu(
    *,
    steps: int = 64,
    perturb_eps: float = 1e-4,
    kv_mode: str = "shared_terminal",
    seed: int = 2026,
) -> dict[str, Any]:
    """Pure-CPU 64-step Lyapunov sensitivity & deterministic repeatability measurement ($0.00)."""
    cfg = LoopedModelConfig(
        hidden_size=64,
        num_heads=1,
        num_kv_heads=1,
        head_dim=64,
        intermediate_size=128,
        num_prelude_layers=1,
        num_core_layers=1,
        num_coda_layers=1,
        default_steps=steps,
        kv_mode=kv_mode,
        kv_lora_rank=128,
        qk_rope_head_dim=32,
        block_size=16,
        residual_scale=0.65,
    )
    w_np = make_random_model_weights(cfg, seed=seed, scale_mult=0.55)
    cos_sin = build_rope_table_f32(64, cfg.head_dim, theta=cfg.rope_theta)

    # B=1 vs B=16 exact batch-invariance check in float64 reference
    caches_1, pt_1, lens_1 = _make_prefix_kv_np(cfg, 1, 12, seed=seed + 3)
    caches_16, pt_16, lens_16 = _make_prefix_kv_np(cfg, 16, 12, seed=seed + 3)
    x1 = _row_seeded_inputs(1, cfg.hidden_size, seed=seed + 9)
    x16 = _row_seeded_inputs(16, cfg.hidden_size, seed=seed + 9)

    ref_b1 = looped_model_forward_ref_f64(
        x1, w_np, kv_caches=caches_1, page_table=pt_1, kv_lens=lens_1, cos_sin=cos_sin, max_steps=steps, bf16_round=True
    )
    ref_b16 = looped_model_forward_ref_f64(
        x16, w_np, kv_caches=caches_16, page_table=pt_16, kv_lens=lens_16, cos_sin=cos_sin, max_steps=steps, bf16_round=True
    )
    row0_b1_sha = bf16_sha256_np(ref_b1["out"][0:1])
    row0_b16_sha = bf16_sha256_np(ref_b16["out"][0:1])

    # Perturbed trajectory (simulating 1-ULP / small batch-variance reduction drift)
    x1_pert = x1.astype(np.float64).copy()
    x1_pert[0, 0] += float(perturb_eps)
    ref_base = looped_model_forward_ref_f64(
        x1.astype(np.float64), w_np, kv_caches=caches_1, page_table=pt_1, kv_lens=lens_1, cos_sin=cos_sin, max_steps=steps
    )
    ref_pert = looped_model_forward_ref_f64(
        x1_pert, w_np, kv_caches=caches_1, page_table=pt_1, kv_lens=lens_1, cos_sin=cos_sin, max_steps=steps
    )
    l2_by_step = [
        float(np.linalg.norm(ref_pert["trajectory"][s] - ref_base["trajectory"][s]))
        for s in range(steps)
    ]
    init_err = max(l2_by_step[0], 1e-18)
    final_err = l2_by_step[-1]
    return {
        "steps": steps,
        "kv_mode": kv_mode,
        "batch_invariant_0bit_ref": row0_b1_sha == row0_b16_sha,
        "row0_b1_sha256": row0_b1_sha,
        "row0_b16_sha256": row0_b16_sha,
        "perturb_eps": float(perturb_eps),
        "step1_l2_drift": round(init_err, 8),
        "step64_l2_drift": round(final_err, 8),
        "amplification_ratio": round(final_err / init_err, 4),
        "checkpoint_drifts": {str(k): round(l2_by_step[k - 1], 8) for k in CHECKPOINT_STEPS if k <= steps},
    }


def _sha256_cuda_bf16(t: Any) -> str:
    import sleek

    raw_u16 = np.ascontiguousarray(t.view(sleek.uint16).cpu().numpy(), dtype="<u2")
    return hashlib.sha256(raw_u16.tobytes()).hexdigest()


def run_lyapunov_parity_gpu(
    *,
    steps: int = 64,
    kv_modes: tuple[str, ...] = ("shared_terminal", "looped_mla"),
    target: str | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run live 64-step ``B=1`` vs ``B=16`` bit-exact SHA-256 verification on Blackwell GPU."""
    import sleek
    from sleek import cuda

    props = cuda.get_device_properties()
    drv = cuda.driver_version()
    mode_results: dict[str, Any] = {}
    digests: dict[str, str] = {}

    for kv_mode in kv_modes:
        cfg = LoopedModelConfig.mini(kv_mode=kv_mode, default_steps=steps)
        w_np = make_random_model_weights(cfg, seed=seed, scale_mult=0.25)
        model = LoopedModel.from_numpy(w_np, max_seq_len=128, pack_core_arena=True, target=target)

        per_batch_sha: dict[int, str] = {}
        full_b16_sha = ""
        for B in (1, 16):
            caches_np, pt_np, lens_np = _make_prefix_kv_np(cfg, B, 20, seed=seed + 3)
            num_blocks = caches_np["core"][0][0].shape[0]
            kv_state = LoopedKVState.allocate(cfg, num_blocks=num_blocks, max_steps=steps, target=target)
            for section, pools in (
                ("prelude", kv_state.prelude_pools),
                ("core", kv_state.core_pools),
                ("coda", kv_state.coda_pools),
            ):
                for idx, pool in enumerate(pools):
                    a_np, b_np = caches_np[section][idx]
                    if cfg.kv_mode == "looped_mla":
                        pool.ckv_cache.copy_(to_cuda_bf16(a_np))
                        pool.kpe_cache.copy_(to_cuda_bf16(b_np))
                    else:
                        pool.k_cache.copy_(to_cuda_bf16(a_np))
                        pool.v_cache.copy_(to_cuda_bf16(b_np))

            pt_g = sleek.from_numpy(pt_np).to("cuda")
            lens_g = sleek.from_numpy(lens_np).to("cuda")
            x_g = to_cuda_bf16(_row_seeded_inputs(B, cfg.hidden_size, seed=seed + 9))
            out_g = model.forward_decode_eager(x_g, kv_state, pt_g, lens_g, num_steps=steps, split_k=1, target=target)
            cuda.synchronize()
            row0_bits = np.ascontiguousarray(out_g.view(sleek.uint16).cpu().numpy()[0:1], dtype="<u2")
            per_batch_sha[B] = hashlib.sha256(row0_bits.tobytes()).hexdigest()
            if B == 16:
                full_b16_sha = _sha256_cuda_bf16(out_g)

        batch_match = per_batch_sha[1] == per_batch_sha[16]
        assert batch_match, f"64-step B=1 vs B=16 mismatch in {kv_mode}: {per_batch_sha}"
        mode_results[kv_mode] = {
            "steps": steps,
            "row0_b1_sha256": per_batch_sha[1],
            "row0_b16_sha256": per_batch_sha[16],
            "full_b16_sha256": full_b16_sha,
            "batch_invariant_0bit": batch_match,
        }
        digests[f"{kv_mode}_k{steps}_row0"] = per_batch_sha[1]
        digests[f"{kv_mode}_k{steps}_b16"] = full_b16_sha

    combined_sha = hashlib.sha256(json.dumps(digests, sort_keys=True).encode("utf-8")).hexdigest()
    digests["combined_sha256"] = combined_sha
    return {
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "driver": f"{drv[0]}.{drv[1]}",
        "steps": steps,
        "modes": mode_results,
        "digests": digests,
    }


def compare_cross_card_digests(reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare 64-step Lyapunov SHA-256 digests across Blackwell cards (e.g., 5070 Ti, B200, B300)."""
    cards = sorted(reports.keys())
    if len(cards) < 2:
        raise ValueError("compare_cross_card_digests requires at least 2 card reports")
    ref_card = cards[0]
    ref_digests = reports[ref_card]["digests"]
    mismatches: dict[str, dict[str, str]] = {}
    for card in cards[1:]:
        cand = reports[card]["digests"]
        if cand != ref_digests:
            mismatches[card] = {
                k: f"{ref_digests.get(k)} != {cand.get(k)}"
                for k in sorted(set(ref_digests) | set(cand))
                if ref_digests.get(k) != cand.get(k)
            }
    return {
        "cards": cards,
        "all_match": len(mismatches) == 0,
        "combined_sha256": ref_digests.get("combined_sha256", ""),
        "mismatches": mismatches,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="64-step Cross-Blackwell Lyapunov parity verifier")
    ap.add_argument("--cpu-demo", action="store_true", help="Run pure-CPU 64-step Lyapunov amplification check ($0.00)")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    res = measure_lyapunov_amplification_cpu(steps=args.steps) if args.cpu_demo else run_lyapunov_parity_gpu(steps=args.steps)
    text = json.dumps(res, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
