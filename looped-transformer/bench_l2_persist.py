# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Blackwell L2 Cache Persistence Cliff Sweep for Weight-Tied Looped Transformer Cores.

When a weight-tied Recurrent Core (24–128 MiB) is touched ``K = 8..64`` times per decode step,
packing all core weights into ONE contiguous ``sleek.arena.Arena`` and pinning that address span
in Blackwell's L2 cache (64 MiB RTX 5070 Ti / 126 MiB B200 / up to 192 MiB B300) converts
HBM-bandwidth-bound decode loops into L2-resident execution.

Feature-detects core ``sleek.cuda.set_persisting_l2_cache_size`` and ``miss_prop="streaming"``
when present (via ``hasattr`` / ``inspect.signature``), and includes a pure-CPU ``--dry-run``
layout & cliff planner for ``$0.00`` preflight verification.
"""
from __future__ import annotations

import argparse
import contextlib
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "BLACKWELL_L2_CAPACITY_MIB",
    "DEFAULT_FOOTPRINTS_MIB",
    "DEFAULT_LOOP_STEPS",
    "plan_l2_sweep",
    "run_l2_persist_sweep_gpu",
]

BLACKWELL_L2_CAPACITY_MIB: dict[str, int] = {
    "rtx5070ti": 64,
    "b200": 126,
    "b300": 192,
}

DEFAULT_FOOTPRINTS_MIB: tuple[int, ...] = (16, 32, 48, 64, 96, 128)
DEFAULT_LOOP_STEPS: tuple[int, ...] = (1, 4, 8, 16, 32, 64)


def _matrix_shape_for_mib(target_mib: int, k_dim: int = 2048) -> tuple[int, int]:
    """Choose ``(N, K)`` BF16 weight matrix shape (``N % 64 == 0, K % 64 == 0``) matching ``target_mib``."""
    target_bytes = int(target_mib) * (1 << 20)
    elems = target_bytes // 2  # BF16 = 2 bytes
    n_raw = max(64, elems // int(k_dim))
    n_aligned = max(64, (n_raw // 64) * 64)
    return n_aligned, int(k_dim)


def plan_l2_sweep(
    footprints_mib: tuple[int, ...] = DEFAULT_FOOTPRINTS_MIB,
    loop_steps: tuple[int, ...] = DEFAULT_LOOP_STEPS,
    *,
    k_dim: int = 2048,
    device_key: str = "rtx5070ti",
) -> dict[str, Any]:
    """Pure-CPU ``$0.00`` contiguous ``sleek.arena.Layout`` plan and hardware L2 residency prediction."""
    import sleek
    from sleek.arena import Arena, Layout

    l2_cap = BLACKWELL_L2_CAPACITY_MIB.get(device_key.lower(), 64)
    entries: list[dict[str, Any]] = []
    for mib in footprints_mib:
        n_dim, k_d = _matrix_shape_for_mib(mib, k_dim=k_dim)
        # Split into 4 equal recurrent core matrices inside ONE contiguous Arena group
        n_per = max(64, ((n_dim // 4) // 64) * 64)
        layout = Layout([("core", [(f"w{i}", (n_per, k_d)) for i in range(4)])], align=64)
        meta_arena = Arena(layout, {"bf16": sleek.bfloat16}, device="meta")
        st = meta_arena.storage("bf16")
        actual_bytes = int(st.numel()) * int(st.element_size())
        actual_mib = actual_bytes / float(1 << 20)
        fits_l2 = actual_mib <= (0.85 * float(l2_cap))
        entries.append(
            {
                "requested_mib": int(mib),
                "actual_bytes": actual_bytes,
                "actual_mib": round(actual_mib, 2),
                "matrix_shape_each": [n_per, k_d],
                "num_matrices": 4,
                "fits_l2_knee": fits_l2,
                "effective_hbm_bytes_unpinned": {str(k): actual_bytes * int(k) for k in loop_steps},
                "effective_hbm_bytes_l2_pinned": {
                    str(k): (actual_bytes if fits_l2 else actual_bytes * int(k)) for k in loop_steps
                },
            }
        )
    return {
        "device_key": device_key,
        "l2_capacity_mib": l2_cap,
        "loop_steps": list(loop_steps),
        "footprints": entries,
    }


@contextlib.contextmanager
def _maybe_l2_persist_window(ptr: int, nbytes: int, *, enabled: bool, stream: Any = None):
    """Apply ``sleek.cuda.l2_persist_window`` (and ``set_persisting_l2_cache_size`` when available)."""
    from sleek import cuda

    if not enabled or nbytes <= 0:
        yield {"persisting_limit_set": False, "miss_prop_streaming": False}
        return

    prev_limit = None
    limit_set = False
    if hasattr(cuda, "set_persisting_l2_cache_size"):
        if hasattr(cuda, "get_persisting_l2_cache_size"):
            prev_limit = int(cuda.get_persisting_l2_cache_size())
        props = cuda.get_device_properties()
        max_pers = int(getattr(props, "persisting_l2_cache_max_size", nbytes))
        req = min(int(nbytes), max_pers) if max_pers > 0 else int(nbytes)
        cuda.set_persisting_l2_cache_size(req)
        limit_set = True

    sig = inspect.signature(cuda.l2_persist_window)
    kw: dict[str, Any] = {"hit_ratio": 1.0, "stream": stream}
    has_miss = "miss_prop" in sig.parameters
    if has_miss:
        kw["miss_prop"] = "streaming"

    try:
        with cuda.l2_persist_window(ptr, nbytes, **kw):
            yield {"persisting_limit_set": limit_set, "miss_prop_streaming": has_miss}
    finally:
        if prev_limit is not None and hasattr(cuda, "set_persisting_l2_cache_size"):
            cuda.set_persisting_l2_cache_size(prev_limit)


def run_l2_persist_sweep_gpu(
    footprints_mib: tuple[int, ...] = DEFAULT_FOOTPRINTS_MIB,
    loop_steps: tuple[int, ...] = (1, 8, 32),
    *,
    batch_size: int = 8,
    k_dim: int = 2048,
    flush_l2_mb: int = 64,
    reps: int = 20,
    target: str | None = None,
) -> dict[str, Any]:
    """Run live Blackwell L2 persistence sweep with cold L2 flush + ``K``-step looped GEMMs."""
    import sleek
    from ptx_helpers import to_cuda_bf16
    from sleek import cuda
    from sleek.arena import Arena, Layout
    from sleek.splitk import splitk_bf16_gemm

    props = cuda.get_device_properties()
    st = cuda.Stream()
    rng = np.random.default_rng(7)
    x_in = to_cuda_bf16(rng.normal(0.0, 0.25, size=(batch_size, k_dim)).astype(np.float32))
    rows_results: list[dict[str, Any]] = []

    for mib in footprints_mib:
        n_dim, k_d = _matrix_shape_for_mib(mib, k_dim=k_dim)
        n_per = max(64, ((n_dim // 4) // 64) * 64)
        layout = Layout([("core", [(f"w{i}", (n_per, k_d)) for i in range(4)])], align=64)
        arena = Arena(layout, {"bf16": sleek.bfloat16}, device="cuda")
        storage = arena.storage("bf16")
        arena_ptr = int(storage.data_ptr())
        arena_bytes = int(storage.numel()) * int(storage.element_size())
        weights = [arena.view("bf16", f"w{i}") for i in range(4)]
        out_buf = sleek.empty((batch_size, n_per), dtype=sleek.bfloat16, device="cuda")

        per_k: dict[str, Any] = {}
        for k_steps in loop_steps:
            def _run_k(_k: int = k_steps, _weights: list[Any] = weights, _out: Any = out_buf) -> None:
                for _ in range(_k):
                    for w_mat in _weights:
                        splitk_bf16_gemm(
                            x_in, w_mat, split_k=1, mode="deterministic", out=_out, target=target, stream=st
                        )

            with _maybe_l2_persist_window(arena_ptr, arena_bytes, enabled=False, stream=st):
                rep_off = cuda.time_graph(
                    _run_k, warmup=4, reps=reps, graph_iters=1, flush_l2_mb=flush_l2_mb, stream=st
                )
            with _maybe_l2_persist_window(arena_ptr, arena_bytes, enabled=True, stream=st) as l2_info:
                rep_on = cuda.time_graph(
                    _run_k, warmup=4, reps=reps, graph_iters=1, flush_l2_mb=flush_l2_mb, stream=st
                )

            total_weight_bytes_touched = arena_bytes * int(k_steps)
            bw_off_tbs = (total_weight_bytes_touched / (rep_off.median_us * 1e-6)) / 1e12
            bw_on_tbs = (total_weight_bytes_touched / (rep_on.median_us * 1e-6)) / 1e12
            per_k[str(k_steps)] = {
                "off_median_us": round(float(rep_off.median_us), 2),
                "on_median_us": round(float(rep_on.median_us), 2),
                "speedup": round(float(rep_off.median_us) / max(1e-6, float(rep_on.median_us)), 4),
                "eff_bw_off_tb_s": round(bw_off_tbs, 3),
                "eff_bw_on_tb_s": round(bw_on_tbs, 3),
                "l2_api": l2_info,
            }

        rows_results.append(
            {
                "requested_mib": int(mib),
                "actual_mib": round(arena_bytes / float(1 << 20), 2),
                "per_k": per_k,
            }
        )
        del arena, weights, out_buf
        cuda.empty_cache()

    return {
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "flush_l2_mb": int(flush_l2_mb),
        "batch_size": int(batch_size),
        "results": rows_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Blackwell L2 persistence sweep for Looped Transformer cores")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only Arena layout & L2 knee plan ($0.00)")
    ap.add_argument("--device-key", default="rtx5070ti", choices=list(BLACKWELL_L2_CAPACITY_MIB))
    ap.add_argument("--flush-l2-mb", type=int, default=64)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.dry_run:
        res = plan_l2_sweep(device_key=args.device_key)
    else:
        res = run_l2_persist_sweep_gpu(flush_l2_mb=args.flush_l2_mb)

    text = json.dumps(res, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
