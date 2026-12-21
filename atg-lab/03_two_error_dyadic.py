#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Lesson 3: The Arithmetic Turn — Two-Error Playground (Euclidean + 2^k divisibility) & Dyadic Grids.

Part 1 (Exact Arithmetic Playground):
  Applies simultaneous Euclidean perturbation (||E_euclid||_F = eps) and 2^k-divisible integer
  perturbation (2^k * E_arith) to a canonical integer tensor, comparing real SVD spectra against
  exact Smith Normal Form invariant factors and mod-2 / mod-2^k rank survival.

Part 2 (Dyadic Quantization Bridge on SwiGLU):
  Measures how real GPU dyadic grids (BF16 RTNE, BF16 unbiased stochastic rounding, block-scaled
  MXFP4 E2M1 with E8M0 power-of-two scales, and NF4) preserve the exact 3-tensor mode spectra and
  output fidelity of a SwiGLU block.

Run (CPU default, NumPy only; optional `--backend sleek` uses public sleek.quant + sleek.ptx on Blackwell GPU):
    python3 03_two_error_dyadic.py
    python3 03_two_error_dyadic.py --backend sleek
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from atg_lab.arithmetic import (
    quantize_bf16_rtne,
    quantize_mxfp4_e2m1_block,
    quantize_nf4_block,
    two_error_experiment,
)
from atg_lab.backends import quantize_bf16_sr_dispatch
from atg_lab.nn_probes import khatri_rao_mode_spectra
from atg_lab.tensors import matmul_tensor, unit_tensor


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Two-error arithmetic playground and dyadic quantization probe")
    ap.add_argument("--backend", choices=("cpu", "sleek"), default="cpu", help="Backend for BF16 stochastic rounding")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--d-ff", type=int, default=384)
    args = ap.parse_args()

    print("=" * 72)
    print("Lesson 3: Two-Error Rigidities (Real + 2^k) and Dyadic Precision Grids")
    print("=" * 72)

    print("\n1. Exact Two-Error Toy Playground: T' = T_int + E_euclid + 2^k * E_arith")
    for label, ten in [("Unit tensor <4> (4x4x4)", unit_tensor(4).astype(np.int64)), ("MatMul <2,2,2> (4x4x4)", matmul_tensor(2, 2, 2).astype(np.int64))]:
        res = two_error_experiment(ten, eps_euclid=0.05, power_k=4, seed=3)
        print(f"\n   Tensor: {label}  (eps={res['eps_euclid']}, modulus=2^4={res['modulus']})")
        print(f"     Exact real singular values (mode 0):       {res['sv_mode0_orig']}")
        print(f"     After + E_euclid only:                     {res['sv_mode0_euclid']}")
        print(f"     After + E_euclid + 2^4 * E_arith (real):   {res['sv_mode0_both']}")
        print(f"     SNF invariant factors (orig vs +2^4 E):    {res['snf_orig']}  vs  {res['snf_arith']}")
        print(
            f"     Mod-2 rank: {res['rank_mod2_orig']} -> {res['rank_mod2_arith']}  |  "
            f"Surviving mod-2^4 factors: {res['surviving_mod_2k_orig']} -> {res['surviving_mod_2k_arith']}"
        )
        assert res["rank_mod2_orig"] == res["rank_mod2_arith"]
        assert res["surviving_mod_2k_orig"] == res["surviving_mod_2k_arith"]

    print("\n   Notice: Adding 2^4 * E_arith completely scrambles the real singular values, yet")
    print("   the mod-2 and mod-2^4 invariant structure is strictly preserved (and small E_euclid")
    print("   cannot collapse the real singular values either).")

    print(f"\n2. Dyadic GPU precision grids on a SwiGLU 3-tensor (d={args.d_model}, d_ff={args.d_ff}):")
    rng = np.random.default_rng(19)
    d, d_ff = args.d_model, args.d_ff
    wg = (rng.standard_normal((d_ff, d)) / math.sqrt(d)).astype(np.float32)
    wu = (rng.standard_normal((d_ff, d)) / math.sqrt(d)).astype(np.float32)
    wd = (rng.standard_normal((d, d_ff)) / math.sqrt(d_ff)).astype(np.float32)
    x = (rng.standard_normal((256, d)) / math.sqrt(d)).astype(np.float32)

    def _fwd(g: np.ndarray, u: np.ndarray, dn: np.ndarray) -> np.ndarray:
        return (_silu(x @ g.T) * (x @ u.T)) @ dn.T

    ref_spec = khatri_rao_mode_spectra(wg, wu, wd)
    y_ref = _fwd(wg, wu, wd)
    y_norm = float(np.linalg.norm(y_ref))

    wg_sr, sr_backend = quantize_bf16_sr_dispatch(wg, seed=101, backend=args.backend)
    wu_sr, _ = quantize_bf16_sr_dispatch(wu, seed=102, backend=args.backend)
    wd_sr, _ = quantize_bf16_sr_dispatch(wd, seed=103, backend=args.backend)

    # Also test mean-of-8 stochastic roundings to show unbiased expectation recovery
    wg_sr_avg = np.mean([quantize_bf16_sr_dispatch(wg, seed=200 + i, backend=args.backend)[0] for i in range(8)], axis=0)
    wu_sr_avg = np.mean([quantize_bf16_sr_dispatch(wu, seed=300 + i, backend=args.backend)[0] for i in range(8)], axis=0)
    wd_sr_avg = np.mean([quantize_bf16_sr_dispatch(wd, seed=400 + i, backend=args.backend)[0] for i in range(8)], axis=0)

    grids = [
        ("FP32 reference", wg, wu, wd),
        ("BF16 RTNE (nearest-even)", quantize_bf16_rtne(wg), quantize_bf16_rtne(wu), quantize_bf16_rtne(wd)),
        (f"BF16 SR (1 draw, {sr_backend})", wg_sr, wu_sr, wd_sr),
        ("BF16 SR (avg of 8 unbiased draws)", wg_sr_avg, wu_sr_avg, wd_sr_avg),
        ("MXFP4 E2M1 (E8M0 power-of-2 blk32)", quantize_mxfp4_e2m1_block(wg), quantize_mxfp4_e2m1_block(wu), quantize_mxfp4_e2m1_block(wd)),
        ("NF4 (float32 absmax blk32)", quantize_nf4_block(wg), quantize_nf4_block(wu), quantize_nf4_block(wd)),
    ]

    print(f"   {'Precision grid':<38} {'Output RelL2':>13} {'Mode-0 EffRank':>15} {'||Delta sv||/||sv||':>20}")
    print("   " + "-" * 90)
    sv_ref = ref_spec["sv_gate"]
    sv_ref_norm = float(np.linalg.norm(sv_ref))
    for name, gq, uq, dq in grids:
        y_q = _fwd(gq, uq, dq)
        rel_l2 = float(np.linalg.norm(y_q - y_ref) / y_norm)
        sp = khatri_rao_mode_spectra(gq, uq, dq)
        sv_err = float(np.linalg.norm(sp["sv_gate"] - sv_ref) / sv_ref_norm)
        print(f"   {name:<38} {rel_l2:13.6f} {sp['eff_rank_gate']:15.2f} {sv_err:20.6f}")


if __name__ == "__main__":
    main()
