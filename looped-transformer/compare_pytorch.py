# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Optional side-by-side PyTorch comparison script (host-sync sawtooth & 64-step batch-invariance drift).

This is the ONLY file in ``looped-transformer/`` that optionally imports ``torch`` (guarded
strictly inside functions so importing this module under ``SLEEK_DSL_BLOCK=torch`` still succeeds).
Core inference, training, MoR compaction, Ouro loading, and Modal verification remain 100% PyTorch-free.
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np


def compare_pytorch_batch_invariance_64step(*, hidden_size: int = 512, steps: int = 64, seed: int = 2026) -> dict[str, Any]:
    """Compare PyTorch BF16 ``B=1`` vs ``B=16`` 64-step recurrent drift (requires optional ``torch`` + CUDA)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("compare_pytorch_batch_invariance_64step requires CUDA + PyTorch")

    rng = np.random.default_rng(seed)
    w1_np = rng.normal(0.0, 0.35 / np.sqrt(hidden_size), size=(hidden_size, hidden_size)).astype(np.float32)
    w2_np = rng.normal(0.0, 0.35 / np.sqrt(hidden_size), size=(hidden_size, hidden_size)).astype(np.float32)
    x16_np = rng.normal(0.0, 0.7, size=(16, hidden_size)).astype(np.float32)

    w1 = torch.from_numpy(w1_np).to("cuda", dtype=torch.bfloat16)
    w2 = torch.from_numpy(w2_np).to("cuda", dtype=torch.bfloat16)
    x1 = torch.from_numpy(x16_np[:1]).to("cuda", dtype=torch.bfloat16)
    x16 = torch.from_numpy(x16_np).to("cuda", dtype=torch.bfloat16)

    def _run(x_init: Any) -> tuple[Any, float]:
        h = x_init.clone()
        t0 = time.perf_counter()
        host_syncs = 0
        for _ in range(steps):
            h_prev = h
            h = h + 0.5 * torch.nn.functional.silu(h @ w1.T) @ w2.T
            # Typical PyTorch halting check forces a GPU->CPU sync every single loop iteration!
            diff = ((h - h_prev).float().pow(2).sum() / (h.float().pow(2).sum() + 1e-8)).item()
            host_syncs += 1
            if diff < 1e-12:
                break
        torch.cuda.synchronize()
        return h, (time.perf_counter() - t0) * 1e6

    h1, us1 = _run(x1)
    h16, us16 = _run(x16)
    row0_b1 = h1[0].float().cpu().numpy()
    row0_b16 = h16[0].float().cpu().numpy()
    max_abs = float(np.max(np.abs(row0_b1 - row0_b16)))
    rel_l2 = float(np.linalg.norm(row0_b1 - row0_b16) / max(float(np.linalg.norm(row0_b1)), 1e-12))
    bit_exact = bool(torch.equal(h1[0].view(torch.uint16), h16[0].view(torch.uint16)))
    return {
        "framework": "pytorch_eager",
        "steps": steps,
        "hidden_size": hidden_size,
        "b1_wall_us": round(us1, 2),
        "b16_wall_us": round(us16, 2),
        "host_syncs_per_call": steps,
        "b1_vs_b16_bit_exact": bit_exact,
        "b1_vs_b16_max_abs": max_abs,
        "b1_vs_b16_rel_l2": rel_l2,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Optional side-by-side PyTorch comparison for Looped Transformers")
    ap.add_argument("--hidden-size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=64)
    args = ap.parse_args()
    print(json.dumps(compare_pytorch_batch_invariance_64step(hidden_size=args.hidden_size, steps=args.steps), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
