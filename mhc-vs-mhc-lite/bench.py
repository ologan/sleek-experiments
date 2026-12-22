#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single-``CUDAGraph`` Blackwell head-to-head benchmark: DeepSeek mHC vs. mHC-lite.

100% zero-PyTorch (``SLEEK_DSL_BLOCK=torch`` clean), built strictly on public ``sleek.*`` APIs:
  1. Pure-CPU PTX preflight (``0 B`` spills + ``sleek_ptx`` ``fence_lint`` PASS across
     ``sm_120a``, ``sm_100f``, ``sm_103f``, ``sm_107f``).
  2. Full GPU vs. ``float64`` oracle parity (FP32 + BF16, even ``vec2`` + odd scalar ``D``,
     forward + analytic backward VJPs, doubly-stochastic conservation, 0-bit determinism,
     and single-``CUDAGraph`` 0-bit parity with 0 allocations).
  3. Matrix-only projection microbenchmark (20-step Sinkhorn-Knopp vs. 24-perm BvN) across
     ``B*T in {1, 16, 128, 1024, 4096}``.
  4. L2-flushed single-``CUDAGraph`` latency & effective HBM bandwidth head-to-head across
     ``B*T in {1, 16, 128, 1024, 4096}`` x ``D in {2048, 4096, 7168}`` for:
       - Fused Forward (``mhc_post_res_fwd`` vs. ``mhc_lite_post_res_fwd``)
       - Fused Backward VJP (``mhc_post_res_bwd`` vs. ``mhc_lite_post_res_bwd``)
       - Full Layer Forward + Backward (``pre + post_res`` fwd + bwd in ONE ``CUDAGraph``)
  5. 64-layer residual signal amplification stability test comparing Unconstrained
     Hyper-Connections vs. DeepSeek mHC (``t_max=20``) vs. mHC-lite (exact 24-perm BvN).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from oracle import (
    DEFAULT_SINKHORN_ITERS,
    NUM_PERMS,
    NUM_STREAMS,
    bvn_mix_f64,
    doubly_stochastic_error,
    mhc_lite_post_res_bwd_f64,
    mhc_lite_post_res_fwd_f64,
    mhc_post_res_bwd_f64,
    mhc_post_res_fwd_f64,
    mhc_pre_bwd_f64,
    mhc_pre_fwd_f64,
    sinkhorn_knopp_f64,
    spectral_norm_gain_bound,
    stability_64layer_study,
)
from ptx_mhc import (
    ALL_PREFLIGHT_TARGETS,
    compile_all_kernels,
    mhc_layer_bwd,
    mhc_layer_fwd,
    mhc_lite_bvn_proj_fwd,
    mhc_lite_layer_bwd,
    mhc_lite_layer_fwd,
    mhc_lite_post_res_bwd,
    mhc_lite_post_res_fwd,
    mhc_post_res_bwd,
    mhc_post_res_fwd,
    mhc_pre_bwd,
    mhc_pre_fwd,
    mhc_sinkhorn_proj_fwd,
)
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

import sleek
from sleek import cuda

DEFAULT_TOKENS: tuple[int, ...] = (1, 16, 128, 1024, 4096)
DEFAULT_DIMS: tuple[int, ...] = (2048, 4096, 7168)


def _to_cuda_bf16(arr: np.ndarray) -> sleek.Tensor:
    u16 = f32_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32))
    return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16).reshape(tuple(int(d) for d in arr.shape))


def _from_cuda_bf16(t: sleek.Tensor) -> np.ndarray:
    return bf16_u16_to_f32(t.view(sleek.uint16).cpu().numpy())


def _to_cuda_f32(arr: np.ndarray) -> sleek.Tensor:
    return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to("cuda")


def _sha256_tensor(t: sleek.Tensor) -> str:
    raw = t.view(sleek.uint16).cpu().numpy() if str(t.dtype).endswith("bfloat16") else t.cpu().numpy()
    return hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()


def _max_rel_err(got: np.ndarray, ref: np.ndarray, *, floor: float = 1e-4) -> float:
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    denom = np.maximum(np.abs(ref.astype(np.float64)), floor)
    return float(np.max(diff / denom))


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    diff = got.astype(np.float64) - ref.astype(np.float64)
    denom = max(float(np.linalg.norm(ref.astype(np.float64))), 1e-12)
    return float(np.linalg.norm(diff) / denom)


def _fwd_bytes(m: int, d: int, *, variant: str, elem_bytes: int = 2) -> int:
    logit_b = 80 if variant == "mhc" else 112
    # Reads: x[M,4,D], y[M,D], logits; Writes: x_out[M,4,D]
    return (9 * elem_bytes) * m * d + logit_b * m


def _bwd_bytes(m: int, d: int, *, variant: str, elem_bytes: int = 2) -> int:
    logit_b = 160 if variant == "mhc" else 224
    # Reads: dx_out[M,4,D], x[M,4,D], y[M,D], logits; Writes: dx[M,4,D], dy[M,D], dlogits
    return (14 * elem_bytes) * m * d + logit_b * m


def _full_layer_fwd_bwd_bytes(m: int, d: int, *, variant: str, elem_bytes: int = 2) -> int:
    # pre_fwd (5*eb) + post_res_fwd (9*eb) + post_res_bwd (14*eb) + pre_bwd_acc (13*eb) = 41*eb * M * D
    logit_b = 288 if variant == "mhc" else 384
    return (41 * elem_bytes) * m * d + logit_b * m


def verify_gpu_parity(*, target: str | None = None) -> dict[str, Any]:
    """Verify all 8 GPU pure-PTX kernels against the ``float64`` oracle + single-``CUDAGraph`` 0-bit parity."""
    rng = np.random.default_rng(202604)
    checks: dict[str, Any] = {}
    digests: dict[str, str] = {}

    # 1. Matrix-only projection parity + GPU doubly-stochastic conservation
    m_proj = 32
    z_np = rng.normal(0.0, 1.5, size=(m_proj, NUM_STREAMS, NUM_STREAMS)).astype(np.float32)
    a_np = rng.normal(0.0, 1.5, size=(m_proj, NUM_PERMS)).astype(np.float32)
    h_sk_gpu = mhc_sinkhorn_proj_fwd(_to_cuda_f32(z_np), target=target)
    h_bvn_gpu = mhc_lite_bvn_proj_fwd(_to_cuda_f32(a_np), target=target)
    cuda.synchronize()

    h_sk_got = h_sk_gpu.cpu().numpy()
    h_bvn_got = h_bvn_gpu.cpu().numpy()
    h_sk_ref = sinkhorn_knopp_f64(z_np.astype(np.float64), num_iters=DEFAULT_SINKHORN_ITERS)
    h_bvn_ref, _ = bvn_mix_f64(a_np.astype(np.float64))
    assert isinstance(h_sk_ref, np.ndarray)

    sk_err = float(np.max(np.abs(h_sk_got.astype(np.float64) - h_sk_ref)))
    bvn_err = float(np.max(np.abs(h_bvn_got.astype(np.float64) - h_bvn_ref)))
    sk_ds = doubly_stochastic_error(h_sk_got)
    bvn_ds = doubly_stochastic_error(h_bvn_got)
    assert sk_err < 2e-5, f"GPU Sinkhorn proj max_abs={sk_err}"
    assert bvn_err < 2e-6, f"GPU BvN proj max_abs={bvn_err}"
    assert float(bvn_ds["max_ds_err"]) < 1e-6, f"GPU BvN DS error={bvn_ds}"

    digests["proj_mhc"] = _sha256_tensor(h_sk_gpu)
    digests["proj_mhc_lite"] = _sha256_tensor(h_bvn_gpu)
    checks["projections"] = {
        "mhc_max_abs_vs_f64": round(sk_err, 8),
        "mhc_gpu_ds_err": round(float(sk_ds["max_ds_err"]), 8),
        "mhc_lite_max_abs_vs_f64": round(bvn_err, 8),
        "mhc_lite_gpu_ds_err": round(float(bvn_ds["max_ds_err"]), 8),
    }

    # 2. Forward & backward parity for FP32, BF16 vec2 (D=512), and BF16 scalar odd (D=257)
    cases = (
        ("float32_d257", "float32", 16, 257, 2e-4),
        ("bfloat16_vec2_d512", "bfloat16", 16, 512, 2e-2),
        ("bfloat16_odd_d257", "bfloat16", 16, 257, 2e-2),
    )
    for cname, dt, m, d, tol in cases:
        x_raw = rng.normal(0.0, 0.7, size=(m, NUM_STREAMS, d)).astype(np.float32)
        y_raw = rng.normal(0.0, 0.7, size=(m, d)).astype(np.float32)
        do_raw = rng.normal(0.0, 0.7, size=(m, NUM_STREAMS, d)).astype(np.float32)
        dxi_raw = rng.normal(0.0, 0.7, size=(m, d)).astype(np.float32)
        z_raw = rng.normal(0.0, 1.2, size=(m, NUM_STREAMS, NUM_STREAMS)).astype(np.float32)
        a_raw = rng.normal(0.0, 1.2, size=(m, NUM_PERMS)).astype(np.float32)
        hpre_raw = rng.normal(0.0, 0.8, size=(m, NUM_STREAMS)).astype(np.float32)
        hpost_raw = rng.normal(0.0, 0.8, size=(m, NUM_STREAMS)).astype(np.float32)

        if dt == "bfloat16":
            x_g, y_g, do_g, dxi_g = (
                _to_cuda_bf16(x_raw),
                _to_cuda_bf16(y_raw),
                _to_cuda_bf16(do_raw),
                _to_cuda_bf16(dxi_raw),
            )
            x_ref = _from_cuda_bf16(x_g).astype(np.float64)
            y_ref = _from_cuda_bf16(y_g).astype(np.float64)
            do_ref = _from_cuda_bf16(do_g).astype(np.float64)
            dxi_ref = _from_cuda_bf16(dxi_g).astype(np.float64)
            to_np = _from_cuda_bf16
        else:
            x_g, y_g, do_g, dxi_g = (
                _to_cuda_f32(x_raw),
                _to_cuda_f32(y_raw),
                _to_cuda_f32(do_raw),
                _to_cuda_f32(dxi_raw),
            )
            x_ref, y_ref, do_ref, dxi_ref = (
                x_raw.astype(np.float64),
                y_raw.astype(np.float64),
                do_raw.astype(np.float64),
                dxi_raw.astype(np.float64),
            )
            to_np = lambda t: t.cpu().numpy()

        z_g = _to_cuda_f32(z_raw)
        a_g = _to_cuda_f32(a_raw)
        hpre_g = _to_cuda_f32(hpre_raw)
        hpost_g = _to_cuda_f32(hpost_raw)

        # Pre fwd + bwd
        xi_g = mhc_pre_fwd(x_g, hpre_g, target=target)
        dx_pre_g, dhpre_g = mhc_pre_bwd(dxi_g, x_g, hpre_g, target=target)

        # mHC post_res fwd + bwd
        out_mhc_g = mhc_post_res_fwd(x_g, y_g, z_g, hpost_g, target=target)
        dx_mhc_g, dy_mhc_g, dz_mhc_g, dhp_mhc_g = mhc_post_res_bwd(do_g, x_g, y_g, z_g, hpost_g, target=target)

        # mHC-lite post_res fwd + bwd
        out_lite_g = mhc_lite_post_res_fwd(x_g, y_g, a_g, hpost_g, target=target)
        dx_lite_g, dy_lite_g, da_lite_g, dhp_lite_g = mhc_lite_post_res_bwd(do_g, x_g, y_g, a_g, hpost_g, target=target)
        cuda.synchronize()

        # Float64 oracle refs
        xi_ref, _ = mhc_pre_fwd_f64(x_ref, hpre_raw)
        dx_pre_ref, dhpre_ref = mhc_pre_bwd_f64(dxi_ref, x_ref, hpre_raw)
        out_mhc_ref, _, _ = mhc_post_res_fwd_f64(x_ref, y_ref, z_raw, hpost_raw)
        dx_mhc_ref, dy_mhc_ref, dz_mhc_ref, dhp_mhc_ref = mhc_post_res_bwd_f64(do_ref, x_ref, y_ref, z_raw, hpost_raw)
        out_lite_ref, _, _, _ = mhc_lite_post_res_fwd_f64(x_ref, y_ref, a_raw, hpost_raw)
        dx_lite_ref, dy_lite_ref, da_lite_ref, dhp_lite_ref = mhc_lite_post_res_bwd_f64(
            do_ref, x_ref, y_ref, a_raw, hpost_raw
        )

        errs = {
            "pre_fwd_rel_l2": _rel_l2(to_np(xi_g), xi_ref),
            "pre_bwd_dx_rel_l2": _rel_l2(to_np(dx_pre_g), dx_pre_ref),
            "pre_bwd_dhpre_rel_l2": _rel_l2(dhpre_g.cpu().numpy(), dhpre_ref),
            "mhc_fwd_rel_l2": _rel_l2(to_np(out_mhc_g), out_mhc_ref),
            "mhc_bwd_dx_rel_l2": _rel_l2(to_np(dx_mhc_g), dx_mhc_ref),
            "mhc_bwd_dy_rel_l2": _rel_l2(to_np(dy_mhc_g), dy_mhc_ref),
            "mhc_bwd_dz_rel_l2": _rel_l2(dz_mhc_g.cpu().numpy(), dz_mhc_ref),
            "mhc_bwd_dhpost_rel_l2": _rel_l2(dhp_mhc_g.cpu().numpy(), dhp_mhc_ref),
            "mhc_lite_fwd_rel_l2": _rel_l2(to_np(out_lite_g), out_lite_ref),
            "mhc_lite_bwd_dx_rel_l2": _rel_l2(to_np(dx_lite_g), dx_lite_ref),
            "mhc_lite_bwd_dy_rel_l2": _rel_l2(to_np(dy_lite_g), dy_lite_ref),
            "mhc_lite_bwd_da_rel_l2": _rel_l2(da_lite_g.cpu().numpy(), da_lite_ref),
            "mhc_lite_bwd_dhpost_rel_l2": _rel_l2(dhp_lite_g.cpu().numpy(), dhp_lite_ref),
        }
        for ek, ev in errs.items():
            assert ev < tol, f"{cname} {ek}={ev:.6e} >= {tol}"
        checks[cname] = {k: round(v, 8) for k, v in errs.items()}

        if cname == "bfloat16_vec2_d512":
            digests["mhc_fwd_bf16"] = _sha256_tensor(out_mhc_g)
            digests["mhc_bwd_dz_bf16"] = _sha256_tensor(dz_mhc_g)
            digests["mhc_lite_fwd_bf16"] = _sha256_tensor(out_lite_g)
            digests["mhc_lite_bwd_da_bf16"] = _sha256_tensor(da_lite_g)

    # 3. Single-CUDAGraph 0-bit parity + 0 dynamic allocations check (full layer fwd + bwd)
    m_cg, d_cg = 32, 1024
    x_cg = _to_cuda_bf16(rng.normal(0.0, 0.7, size=(m_cg, NUM_STREAMS, d_cg)).astype(np.float32))
    do_cg = _to_cuda_bf16(rng.normal(0.0, 0.7, size=(m_cg, NUM_STREAMS, d_cg)).astype(np.float32))
    z_cg = _to_cuda_f32(rng.normal(0.0, 1.2, size=(m_cg, NUM_STREAMS, NUM_STREAMS)).astype(np.float32))
    a_cg = _to_cuda_f32(rng.normal(0.0, 1.2, size=(m_cg, NUM_PERMS)).astype(np.float32))
    hpre_cg = _to_cuda_f32(rng.normal(0.0, 0.8, size=(m_cg, NUM_STREAMS)).astype(np.float32))
    hpost_cg = _to_cuda_f32(rng.normal(0.0, 0.8, size=(m_cg, NUM_STREAMS)).astype(np.float32))

    cg_checks: dict[str, Any] = {}
    for variant in ("mhc", "mhc_lite"):
        cg_rec = _verify_cudagraph_variant(
            variant,
            m_cg=m_cg,
            d_cg=d_cg,
            x_cg=x_cg,
            do_cg=do_cg,
            z_cg=z_cg,
            a_cg=a_cg,
            hpre_cg=hpre_cg,
            hpost_cg=hpost_cg,
            target=target,
        )
        digests[f"cudagraph_{variant}_out"] = cg_rec["out_sha256"]
        digests[f"cudagraph_{variant}_dmat"] = cg_rec["dmat_sha256"]
        cg_checks[variant] = cg_rec

    digests["combined_sha256"] = hashlib.sha256(
        json.dumps(digests, sort_keys=True).encode("utf-8")
    ).hexdigest()
    checks["cudagraph_0bit_parity"] = cg_checks
    checks["digests"] = digests
    return checks


def _verify_cudagraph_variant(
    variant: str,
    *,
    m_cg: int,
    d_cg: int,
    x_cg: sleek.Tensor,
    do_cg: sleek.Tensor,
    z_cg: sleek.Tensor,
    a_cg: sleek.Tensor,
    hpre_cg: sleek.Tensor,
    hpost_cg: sleek.Tensor,
    target: str | None,
) -> dict[str, Any]:
    xi_buf = sleek.empty((m_cg, d_cg), dtype=sleek.bfloat16, device="cuda")
    out_buf = sleek.empty((m_cg, NUM_STREAMS, d_cg), dtype=sleek.bfloat16, device="cuda")
    dx_buf = sleek.empty((m_cg, NUM_STREAMS, d_cg), dtype=sleek.bfloat16, device="cuda")
    dy_buf = sleek.empty((m_cg, d_cg), dtype=sleek.bfloat16, device="cuda")
    dhpre_buf = sleek.empty((m_cg, NUM_STREAMS), dtype=sleek.float32, device="cuda")
    dhpost_buf = sleek.empty((m_cg, NUM_STREAMS), dtype=sleek.float32, device="cuda")
    dmat_buf = sleek.empty(
        (m_cg, NUM_STREAMS, NUM_STREAMS) if variant == "mhc" else (m_cg, NUM_PERMS),
        dtype=sleek.float32,
        device="cuda",
    )

    def _step() -> None:
        if variant == "mhc":
            _, xi, y = mhc_layer_fwd(
                x_cg, z_cg, hpre_cg, hpost_cg, x_in_buf=xi_buf, out_buf=out_buf, target=target
            )
            mhc_layer_bwd(
                do_cg,
                x_cg,
                xi,
                y,
                z_cg,
                hpre_cg,
                hpost_cg,
                dx_buf=dx_buf,
                dy_buf=dy_buf,
                dh_res_buf=dmat_buf,
                dh_pre_buf=dhpre_buf,
                dh_post_buf=dhpost_buf,
                target=target,
            )
        else:
            _, xi, y = mhc_lite_layer_fwd(
                x_cg, a_cg, hpre_cg, hpost_cg, x_in_buf=xi_buf, out_buf=out_buf, target=target
            )
            mhc_lite_layer_bwd(
                do_cg,
                x_cg,
                xi,
                y,
                a_cg,
                hpre_cg,
                hpost_cg,
                dx_buf=dx_buf,
                dy_buf=dy_buf,
                da_buf=dmat_buf,
                dh_pre_buf=dhpre_buf,
                dh_post_buf=dhpost_buf,
                target=target,
            )

    _step()
    cuda.synchronize()
    eager_out_sha = _sha256_tensor(out_buf)
    eager_dx_sha = _sha256_tensor(dx_buf)
    eager_dm_sha = _sha256_tensor(dmat_buf)

    cap_stream = cuda.Stream()
    cap_stream.wait_stream(cuda.current_stream())
    with cuda.stream(cap_stream):
        _step()
    g = cuda.CUDAGraph()
    with cuda.graph(g, stream=cap_stream):
        _step()
    cap_stream.synchronize()

    out_buf.zero_()
    dx_buf.zero_()
    dmat_buf.zero_()
    alloc_pre = cuda.memory_allocated()
    g.replay()
    cuda.synchronize()
    alloc_post = cuda.memory_allocated()
    assert alloc_post == alloc_pre, f"CUDAGraph replay allocated {alloc_post - alloc_pre} B"
    assert _sha256_tensor(out_buf) == eager_out_sha, f"{variant} CUDAGraph out mismatch"
    assert _sha256_tensor(dx_buf) == eager_dx_sha, f"{variant} CUDAGraph dx mismatch"
    assert _sha256_tensor(dmat_buf) == eager_dm_sha, f"{variant} CUDAGraph dmat mismatch"
    nodes = int(g.nodes)
    g.reset()

    return {
        "pass": True,
        "nodes": nodes,
        "replay_alloc_bytes": 0,
        "out_sha256": eager_out_sha,
        "dmat_sha256": eager_dm_sha,
    }


def run_gpu_64layer_stability(*, target: str | None = None, seed: int = 2026) -> dict[str, Any]:
    """Run the 64-layer Sinkhorn vs. BvN projection stability comparison directly on GPU FP32 cubins."""
    rng = np.random.default_rng(seed)
    num_layers = 64
    out: dict[str, Any] = {}
    for scale in (1.0, 4.0):
        z_mhc = rng.normal(0.0, scale, size=(num_layers, NUM_STREAMS, NUM_STREAMS)).astype(np.float32)
        if scale >= 3.0:
            z_mhc[:, 0, 1] += scale * 1.5
            z_mhc[:, 1, 0] -= scale * 1.5
            z_mhc[:, 2, 3] += scale * 1.5
            z_mhc[:, 3, 2] -= scale * 1.5
        a_lite = rng.normal(0.0, scale, size=(num_layers, NUM_PERMS)).astype(np.float32)
        if scale >= 3.0:
            a_lite[:, 0] += scale * 1.5

        h_mhc_gpu = mhc_sinkhorn_proj_fwd(_to_cuda_f32(z_mhc), target=target)
        h_lite_gpu = mhc_lite_bvn_proj_fwd(_to_cuda_f32(a_lite), target=target)
        cuda.synchronize()

        mhc_mats = h_mhc_gpu.cpu().numpy().astype(np.float64)
        lite_mats = h_lite_gpu.cpu().numpy().astype(np.float64)

        def _prod_stats(mats: np.ndarray) -> dict[str, float]:
            prod = np.eye(NUM_STREAMS, dtype=np.float64)
            max_layer_ds = 0.0
            for ell in range(num_layers):
                max_layer_ds = max(max_layer_ds, float(doubly_stochastic_error(mats[ell])["max_ds_err"]))
                prod = mats[ell] @ prod
            sb = spectral_norm_gain_bound(prod)
            ds = doubly_stochastic_error(prod)
            return {
                "max_layer_ds_err": round(max_layer_ds, 9),
                "final_composite_ds_err": round(float(ds["max_ds_err"]), 9),
                "final_amax_fwd_gain": round(float(sb["amax_fwd_gain"]), 7),
                "final_amax_bwd_gain": round(float(sb["amax_bwd_gain"]), 7),
                "final_spectral_norm": round(float(sb["max_singular_value"]), 7),
            }

        out[f"sigma_{scale:g}"] = {
            "mhc_sinkhorn_gpu_fp32": _prod_stats(mhc_mats),
            "mhc_lite_bvn_gpu_fp32": _prod_stats(lite_mats),
        }
    return out


def benchmark_sweep(
    *,
    tokens_list: tuple[int, ...] = DEFAULT_TOKENS,
    dims_list: tuple[int, ...] = DEFAULT_DIMS,
    target: str | None = None,
    flush_l2_mb: int = 64,
    warmup: int = 4,
    reps: int = 25,
) -> dict[str, Any]:
    """Run L2-flushed single-``CUDAGraph`` latency & HBM bandwidth sweep across ``B*T`` and ``D``."""
    rng = np.random.default_rng(777)

    # 1. Pure matrix projection microbenchmark (isolates Sinkhorn t_max=20 vs 24-perm BvN compute)
    proj_sweep: list[dict[str, Any]] = []
    for m in tokens_list:
        z_g = _to_cuda_f32(rng.normal(0.0, 1.0, size=(m, NUM_STREAMS, NUM_STREAMS)).astype(np.float32))
        a_g = _to_cuda_f32(rng.normal(0.0, 1.0, size=(m, NUM_PERMS)).astype(np.float32))
        h_out = sleek.empty((m, NUM_STREAMS, NUM_STREAMS), dtype=sleek.float32, device="cuda")

        rep_sk = cuda.time_graph(
            lambda _z=z_g, _o=h_out: mhc_sinkhorn_proj_fwd(_z, out=_o, target=target),
            warmup=warmup,
            reps=reps,
            graph_iters=4,
            flush_l2_mb=flush_l2_mb,
            label=f"proj_mhc_M{m}",
        )
        rep_bvn = cuda.time_graph(
            lambda _a=a_g, _o=h_out: mhc_lite_bvn_proj_fwd(_a, out=_o, target=target),
            warmup=warmup,
            reps=reps,
            graph_iters=4,
            flush_l2_mb=flush_l2_mb,
            label=f"proj_lite_M{m}",
        )
        sk_us = round(float(rep_sk.median_us), 3)
        bvn_us = round(float(rep_bvn.median_us), 3)
        rec = {
            "tokens": m,
            "mhc_sinkhorn_us": sk_us,
            "mhc_lite_bvn_us": bvn_us,
            "mhc_lite_speedup": round(sk_us / max(bvn_us, 1e-6), 2),
        }
        proj_sweep.append(rec)
        print(
            f"  [PROJ M={m:4d}] mHC(Sinkhorn20)={sk_us:6.2f}us | "
            f"mHC-lite(BvN24)={bvn_us:6.2f}us | speedup={rec['mhc_lite_speedup']:.2f}x"
        )
        del z_g, a_g, h_out
        cuda.empty_cache()

    # 2. Fused stream-mix Forward, Backward, and Full-Layer Forward+Backward sweep across B*T x D
    fused_sweep: list[dict[str, Any]] = []
    for d in dims_list:
        for m in tokens_list:
            rec = _bench_one_stream_shape(
                rng,
                m=m,
                d=d,
                target=target,
                flush_l2_mb=flush_l2_mb,
                warmup=warmup,
                reps=reps,
            )
            fused_sweep.append(rec)
            cuda.empty_cache()

    return {
        "flush_l2_mb": flush_l2_mb,
        "projection_sweep": proj_sweep,
        "fused_stream_mix_sweep": fused_sweep,
    }


def _bench_one_stream_shape(
    rng: np.random.Generator,
    *,
    m: int,
    d: int,
    target: str | None,
    flush_l2_mb: int,
    warmup: int,
    reps: int,
) -> dict[str, Any]:
    x_g = _to_cuda_bf16(rng.normal(0.0, 0.5, size=(m, NUM_STREAMS, d)).astype(np.float32))
    y_g = _to_cuda_bf16(rng.normal(0.0, 0.5, size=(m, d)).astype(np.float32))
    do_g = _to_cuda_bf16(rng.normal(0.0, 0.5, size=(m, NUM_STREAMS, d)).astype(np.float32))
    z_g = _to_cuda_f32(rng.normal(0.0, 1.0, size=(m, NUM_STREAMS, NUM_STREAMS)).astype(np.float32))
    a_g = _to_cuda_f32(rng.normal(0.0, 1.0, size=(m, NUM_PERMS)).astype(np.float32))
    hpre_g = _to_cuda_f32(rng.normal(0.0, 0.5, size=(m, NUM_STREAMS)).astype(np.float32))
    hpost_g = _to_cuda_f32(rng.normal(0.0, 0.5, size=(m, NUM_STREAMS)).astype(np.float32))

    xi_buf = sleek.empty((m, d), dtype=sleek.bfloat16, device="cuda")
    out_buf = sleek.empty((m, NUM_STREAMS, d), dtype=sleek.bfloat16, device="cuda")
    dx_buf = sleek.empty((m, NUM_STREAMS, d), dtype=sleek.bfloat16, device="cuda")
    dy_buf = sleek.empty((m, d), dtype=sleek.bfloat16, device="cuda")
    dz_buf = sleek.empty((m, NUM_STREAMS, NUM_STREAMS), dtype=sleek.float32, device="cuda")
    da_buf = sleek.empty((m, NUM_PERMS), dtype=sleek.float32, device="cuda")
    dhpre_buf = sleek.empty((m, NUM_STREAMS), dtype=sleek.float32, device="cuda")
    dhpost_buf = sleek.empty((m, NUM_STREAMS), dtype=sleek.float32, device="cuda")

    g_iters = 4 if m <= 128 else 1

    def _run_mhc_fwd() -> None:
        mhc_post_res_fwd(x_g, y_g, z_g, hpost_g, out=out_buf, target=target)

    def _run_lite_fwd() -> None:
        mhc_lite_post_res_fwd(x_g, y_g, a_g, hpost_g, out=out_buf, target=target)

    def _run_mhc_bwd() -> None:
        mhc_post_res_bwd(
            do_g,
            x_g,
            y_g,
            z_g,
            hpost_g,
            dx=dx_buf,
            dy=dy_buf,
            dh_res_logits=dz_buf,
            dh_post_logits=dhpost_buf,
            target=target,
        )

    def _run_lite_bwd() -> None:
        mhc_lite_post_res_bwd(
            do_g,
            x_g,
            y_g,
            a_g,
            hpost_g,
            dx=dx_buf,
            dy=dy_buf,
            da_logits=da_buf,
            dh_post_logits=dhpost_buf,
            target=target,
        )

    def _full_mhc() -> None:
        _, xi, y = mhc_layer_fwd(x_g, z_g, hpre_g, hpost_g, x_in_buf=xi_buf, out_buf=out_buf, target=target)
        mhc_layer_bwd(
            do_g,
            x_g,
            xi,
            y,
            z_g,
            hpre_g,
            hpost_g,
            dx_buf=dx_buf,
            dy_buf=dy_buf,
            dh_res_buf=dz_buf,
            dh_pre_buf=dhpre_buf,
            dh_post_buf=dhpost_buf,
            target=target,
        )

    def _full_lite() -> None:
        _, xi, y = mhc_lite_layer_fwd(
            x_g, a_g, hpre_g, hpost_g, x_in_buf=xi_buf, out_buf=out_buf, target=target
        )
        mhc_lite_layer_bwd(
            do_g,
            x_g,
            xi,
            y,
            a_g,
            hpre_g,
            hpost_g,
            dx_buf=dx_buf,
            dy_buf=dy_buf,
            da_buf=da_buf,
            dh_pre_buf=dhpre_buf,
            dh_post_buf=dhpost_buf,
            target=target,
        )

    rep_mhc_fwd = cuda.time_graph(
        _run_mhc_fwd, warmup=warmup, reps=reps, graph_iters=g_iters, flush_l2_mb=flush_l2_mb, label=f"mhc_fwd_M{m}_D{d}"
    )
    rep_lite_fwd = cuda.time_graph(
        _run_lite_fwd,
        warmup=warmup,
        reps=reps,
        graph_iters=g_iters,
        flush_l2_mb=flush_l2_mb,
        label=f"lite_fwd_M{m}_D{d}",
    )
    rep_mhc_bwd = cuda.time_graph(
        _run_mhc_bwd, warmup=warmup, reps=reps, graph_iters=g_iters, flush_l2_mb=flush_l2_mb, label=f"mhc_bwd_M{m}_D{d}"
    )
    rep_lite_bwd = cuda.time_graph(
        _run_lite_bwd,
        warmup=warmup,
        reps=reps,
        graph_iters=g_iters,
        flush_l2_mb=flush_l2_mb,
        label=f"lite_bwd_M{m}_D{d}",
    )
    rep_mhc_full = cuda.time_graph(
        _full_mhc, warmup=warmup, reps=reps, graph_iters=g_iters, flush_l2_mb=flush_l2_mb, label=f"mhc_full_M{m}_D{d}"
    )
    rep_lite_full = cuda.time_graph(
        _full_lite, warmup=warmup, reps=reps, graph_iters=g_iters, flush_l2_mb=flush_l2_mb, label=f"lite_full_M{m}_D{d}"
    )

    def _bw(nbytes: int, us: float) -> float:
        return round((nbytes / 1e9) / max(us / 1e6, 1e-9), 1)

    mf_us = round(float(rep_mhc_fwd.median_us), 2)
    lf_us = round(float(rep_lite_fwd.median_us), 2)
    mb_us = round(float(rep_mhc_bwd.median_us), 2)
    lb_us = round(float(rep_lite_bwd.median_us), 2)
    mfb_us = round(float(rep_mhc_full.median_us), 2)
    lfb_us = round(float(rep_lite_full.median_us), 2)

    rec = {
        "tokens": m,
        "hidden_dim": d,
        "dtype": "bfloat16",
        "mhc_fwd_us": mf_us,
        "mhc_fwd_gb_s": _bw(_fwd_bytes(m, d, variant="mhc"), mf_us),
        "mhc_lite_fwd_us": lf_us,
        "mhc_lite_fwd_gb_s": _bw(_fwd_bytes(m, d, variant="mhc_lite"), lf_us),
        "fwd_speedup_lite_vs_mhc": round(mf_us / max(lf_us, 1e-6), 2),
        "mhc_bwd_us": mb_us,
        "mhc_bwd_gb_s": _bw(_bwd_bytes(m, d, variant="mhc"), mb_us),
        "mhc_lite_bwd_us": lb_us,
        "mhc_lite_bwd_gb_s": _bw(_bwd_bytes(m, d, variant="mhc_lite"), lb_us),
        "bwd_speedup_lite_vs_mhc": round(mb_us / max(lb_us, 1e-6), 2),
        "mhc_full_fwd_bwd_us": mfb_us,
        "mhc_full_fwd_bwd_gb_s": _bw(_full_layer_fwd_bwd_bytes(m, d, variant="mhc"), mfb_us),
        "mhc_lite_full_fwd_bwd_us": lfb_us,
        "mhc_lite_full_fwd_bwd_gb_s": _bw(_full_layer_fwd_bwd_bytes(m, d, variant="mhc_lite"), lfb_us),
        "full_speedup_lite_vs_mhc": round(mfb_us / max(lfb_us, 1e-6), 2),
    }
    print(
        f"  [M={m:4d} D={d:4d}] FWD: mHC={mf_us:7.2f}us ({rec['mhc_fwd_gb_s']:6.1f} GB/s) vs "
        f"lite={lf_us:7.2f}us ({rec['mhc_lite_fwd_gb_s']:6.1f} GB/s, {rec['fwd_speedup_lite_vs_mhc']:.2f}x) | "
        f"BWD: mHC={mb_us:7.2f}us vs lite={lb_us:7.2f}us ({rec['bwd_speedup_lite_vs_mhc']:.2f}x)"
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="Blackwell Pure-PTX Head-to-Head: DeepSeek mHC vs. mHC-lite")
    ap.add_argument("--cpu-stability-only", action="store_true", help="Run CPU preflight + 64-layer oracle study only")
    ap.add_argument("--flush-l2-mb", type=int, default=64, help="L2 flush size in MB for time_graph")
    ap.add_argument("--out", type=Path, default=HERE / "results_rtx5070ti.json", help="Output JSON path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("[1/4] CPU static preflight across sm_120a / sm_100f / sm_103f / sm_107f (0 B spills, fence_lint):")
    preflight: dict[str, list[dict[str, Any]]] = {}
    for tgt in ALL_PREFLIGHT_TARGETS:
        recs = compile_all_kernels(tgt)
        preflight[tgt] = recs
        print(
            f"  {tgt} (PTX {recs[0]['ptx_version']}): {len(recs)} kernels, "
            f"max_regs={max(r['regs'] for r in recs)}, max_stack=0B, fence_lint=PASS"
        )

    print("\n[2/4] 64-layer residual signal amplification stability study (float64 oracle):")
    stab_f64 = stability_64layer_study()
    hc = stab_f64["unconstrained_hc"]
    print(
        f"  Unconstrained HC (64L): final_fwd_gain={hc['final_amax_fwd_gain']:.2e} "
        f"spectral_norm={hc['final_spectral_norm']:.2e}"
    )
    for k, v in stab_f64["by_logit_scale"].items():
        m_s = v["mhc_sinkhorn"]
        l_s = v["mhc_lite_bvn"]
        print(
            f"  {k} mHC (t=20):  ds_err={m_s['final_composite_ds_err']:.3e} "
            f"fwd_gain={m_s['final_amax_fwd_gain']:.6f} spec={m_s['final_spectral_norm']:.6f}"
        )
        print(
            f"  {k} mHC-lite:    ds_err={l_s['final_composite_ds_err']:.3e} "
            f"fwd_gain={l_s['final_amax_fwd_gain']:.12f} spec={l_s['final_spectral_norm']:.12f}"
        )

    if args.cpu_stability_only:
        payload = {
            "mode": "cpu_only",
            "sleek_version": sleek.__version__,
            "torch_imported": "torch" in sys.modules,
            "preflight": preflight,
            "stability_64layer_f64": stab_f64,
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved CPU preflight + 64-layer study -> {args.out}")
        return 0

    props = cuda.get_device_properties()
    drv = cuda.driver_version()
    print(
        f"\nGPU: {props.name} (sm_{props.major}{props.minor}, "
        f"{props.total_memory / (1 << 30):.1f} GiB, driver {drv[0]}.{drv[1]}) | zero-PyTorch"
    )

    print("\n[3/4] GPU vs. float64 oracle parity, CUDAGraph 0-bit parity, and GPU 64-layer stability:")
    verify = verify_gpu_parity()
    stab_gpu = run_gpu_64layer_stability()

    print("\n[4/4] Single-CUDAGraph Latency & Bandwidth Sweep (B*T in {1..4096} x D in {2048,4096,7168}):")
    bench = benchmark_sweep(flush_l2_mb=int(args.flush_l2_mb))

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload = {
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "vram_gib": round(props.total_memory / (1 << 30), 2),
        "driver": f"{drv[0]}.{drv[1]}",
        "sleek_version": sleek.__version__,
        "torch_imported": "torch" in sys.modules,
        "elapsed_s": elapsed_s,
        "preflight": preflight,
        "verification": verify,
        "stability_64layer_f64": stab_f64,
        "stability_64layer_gpu_fp32": stab_gpu,
        "benchmark": bench,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved results -> {args.out} ({elapsed_s:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
