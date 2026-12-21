#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Lesson 2: SwiGLU / Bilinear GLU as a local linear restriction of the unit 3-tensor <d_ff>.

Demonstrates:
  1. Exact Khatri-Rao Gram identity computing ALL THREE 3-tensor mode-flattening spectra at real
     Transformer widths WITHOUT ever materializing the O(d^3) 3-tensor.
  2. Comparing 2-way independent matrix SVD compression vs. 3-way hidden-unit wire pruning across
     low-rank/structured vs. isotropic SwiGLU layers.
  3. Optional inspection of real pretrained safetensors weights (`--weights path/to/model.safetensors`).

Run (CPU only, NumPy):
    python3 02_swiglu_as_3tensor.py
    python3 02_swiglu_as_3tensor.py --weights /path/to/model.safetensors
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from atg_lab.nn_probes import (
    bilinear_glu_tensor,
    khatri_rao_mode_spectra,
    load_safetensors_swiglu_triples,
    swiglu_compression_sweep,
)
from atg_lab.tensors import flattening_spectra


def _verify_khatri_rao_identity() -> None:
    rng = np.random.default_rng(7)
    d, d_ff = 12, 20
    wg = rng.standard_normal((d_ff, d)) / math.sqrt(d)
    wu = rng.standard_normal((d_ff, d)) / math.sqrt(d)
    wd = rng.standard_normal((d, d_ff)) / math.sqrt(d_ff)

    explicit = bilinear_glu_tensor(wg, wu, wd)
    sv_direct = flattening_spectra(explicit)
    kr = khatri_rao_mode_spectra(wg, wu, wd)

    err0 = float(np.max(np.abs(sv_direct[0] - kr["sv_gate"])))
    err1 = float(np.max(np.abs(sv_direct[1] - kr["sv_up"])))
    err2 = float(np.max(np.abs(sv_direct[2] - kr["sv_down"])))
    assert max(err0, err1, err2) < 1e-11
    print(f"   Khatri-Rao Gram identity verified vs explicit O(d^3) tensor: max |delta sigma| = {max(err0, err1, err2):.2e}")


def _make_structured_swiglu(d: int, d_ff: int, *, wire_decay: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    scales = np.exp(-wire_decay * np.arange(d_ff, dtype=np.float64) / d_ff)
    wg = (rng.standard_normal((d_ff, d)) / math.sqrt(d)) * scales[:, None] ** (1.0 / 3.0)
    wu = (rng.standard_normal((d_ff, d)) / math.sqrt(d)) * scales[:, None] ** (1.0 / 3.0)
    wd = (rng.standard_normal((d, d_ff)) / math.sqrt(d_ff)) * scales[None, :] ** (1.0 / 3.0)
    return wg, wu, wd


def main() -> None:
    ap = argparse.ArgumentParser(description="Probe SwiGLU blocks as restricted diagonal unit 3-tensors")
    ap.add_argument("--weights", type=Path, default=None, help="Optional safetensors file with Llama/SmolLM2/Qwen MLP weights")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--d-ff", type=int, default=384)
    args = ap.parse_args()

    print("=" * 72)
    print("Lesson 2: SwiGLU as Local Restriction (W_gate, W_up, W_down) of <d_ff>")
    print("=" * 72)
    print("\n1. Exact mode-flattening spectra without forming O(d^3) tensor:")
    _verify_khatri_rao_identity()

    cases: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    if args.weights is not None:
        triples = load_safetensors_swiglu_triples(args.weights, max_layers=4)
        if not triples:
            raise SystemExit(f"No gate_proj/up_proj/down_proj triples found in {args.weights}")
        for tr in triples:
            cases.append((f"safetensors:{tr['name']}", tr["w_gate"], tr["w_up"], tr["w_down"]))
    else:
        cases = [
            ("Synthetic isotropic SwiGLU (flat wire spectrum)", *_make_structured_swiglu(args.d_model, args.d_ff, wire_decay=0.0, seed=1)),
            ("Synthetic heavy-tail SwiGLU (wire decay = 4.0)", *_make_structured_swiglu(args.d_model, args.d_ff, wire_decay=4.0, seed=2)),
        ]

    for label, wg, wu, wd in cases:
        d_ff, d = wg.shape
        spec = khatri_rao_mode_spectra(wg, wu, wd)
        print(f"\n2. Case: {label}  (d={d}, d_ff={d_ff})")
        print(
            f"   Exact 3-tensor mode effective ranks (max={d}): "
            f"gate={spec['eff_rank_gate']:.1f}, up={spec['eff_rank_up']:.1f}, down={spec['eff_rank_down']:.1f}  "
            f"| ||T||_F={spec['frob_norm']:.3f}"
        )
        ranks = sorted({max(4, d // 8), max(8, d // 4), max(16, d // 2), d, min(d_ff, int(d * 1.5)), d_ff})
        rows = swiglu_compression_sweep(wg, wu, wd, ranks=ranks, n_samples=192, seed=11, nonlinear=True)
        print(f"   {'Budget r':>8}  {'3-way wire (bits)':>17}  {'2-way SVD err':>14}  {'3-way wire prune err':>21}")
        print("   " + "-" * 68)
        for r in rows:
            print(
                f"   {r['rank']:>8d}  {r['wire_cost_3way_bits']:>17.3f}  "
                f"{r['rel_err_2way_svd']:>14.5f}  {r['rel_err_3way_wire_prune']:>21.5f}"
            )

    print("\n   Observation: When hidden-unit wires are isotropic, 3-way pruning suffers a steep")
    print("   capacity floor even when r = d_model, because d_ff > d_model wires carry independent")
    print("   3-way interactions that 2-way matrix projections (rank d) can still route.")


if __name__ == "__main__":
    main()
