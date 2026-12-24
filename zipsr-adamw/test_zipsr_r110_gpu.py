# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""RTX 5070 Ti / Blackwell GPU verification suite for ZipSR-AdamW v4 Round 110 upgrades.

Verifies on real CUDA hardware:
  1. Vectorized ``fp32_master_adamw_mt_ptx`` (``v4.f32`` + ``.f32x2``):
     - Exact FP64 NumPy AdamW parity (``< 1e-6`` on FP32 master/m/v and exact BF16 live writeback)
       across BF16+FP32 params, BF16+FP32 grads, odd/unaligned tails, cautious modes, per-param scales,
       and global gradient clipping.
     - Cold-L2 bandwidth benchmark on 38.6M+ FP32-state params (``wte[50304, 768] + wpe[1024, 768] + norms``).
  2. Dynamic Tail Kahan (``_kh0 -> _kh1``):
     - ``opt.activate_tail_kahan()`` in-place bound kernel swap preserving ``(m_q, v_q, s_m, s_v)``
       100% bit-identically and matching a pure ``bf16_int8_kahan`` GPU oracle bit-for-bit.
     - ``opt.build_parameterized_apply_graph(grads)`` with ``ParameterizedGraph`` ``local_dispatch``
       switching ``_kh0 -> _kh1`` with ``pg.num_variants == 1`` (zero CUDA Graph recapture!).
  3. 0-GPU-Byte ``HostPolyakEMA`` on CUDA:
     - ``sleek.cuda.memcpy_batch`` async DtoH overlap + anti-WAR ``wait_dtoh_on_stream()``.
     - Exact FP64 parity across ``polyak``, ``polyak_window``, ``ema``, and ``edm2_power`` (``update_every=2``).
     - Exact ``restore_row_rms=True`` row-L2-norm restoration on 2D non-embedding params and
       ``load_into_gpu_params()`` round-trip with strictly ``0 B`` GPU VRAM allocation.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sleek
from host_polyak_ema import HostPolyakEMA, edm2_std_to_exp
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16
from zipsr_adamw import ZipSRAdamW
from zipsr_v4_ext_ptx import CAUTIOUS_BLOCKWISE_SCALE_CAP


def _has_cuda() -> bool:
    try:
        return bool(sleek.cuda.is_available())
    except (OSError, RuntimeError, sleek.CudaError):
        return False


pytestmark = pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")


def _to_gpu_bf16(arr_f32: np.ndarray) -> sleek.Tensor:
    u16 = f32_to_bf16_u16(np.asarray(arr_f32, dtype=np.float32))
    return sleek.from_numpy(u16).view(sleek.bfloat16).to("cuda")


def _to_gpu_f32(arr_f32: np.ndarray) -> sleek.Tensor:
    return sleek.from_numpy(np.asarray(arr_f32, dtype=np.float32)).to("cuda")


def _gpu_to_np_f32(t: sleek.Tensor) -> np.ndarray:
    arr = t.cpu().numpy()
    if str(t.dtype.name) == "bfloat16":
        return bf16_u16_to_f32(arr.view(np.uint16))
    return arr.astype(np.float32, copy=False)


def _gpu_bf16_u16(t: sleek.Tensor) -> np.ndarray:
    return t.cpu().numpy().view(np.uint16).copy()


def _fp64_adamw_step(
    *,
    masters: dict[str, np.ndarray],
    ms: dict[str, np.ndarray],
    vs: dict[str, np.ndarray],
    grads_f64: dict[str, np.ndarray],
    step_1based: int,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    lr_scales: dict[str, float],
    wd_scales: dict[str, float],
    max_grad_norm: float | None,
    use_cautious_map: dict[str, bool],
    cautious_mode: str,
) -> dict[str, np.ndarray]:
    """Independent FP64 NumPy reference matching vectorized fp32_master_adamw_mt_ptx."""
    b1, b2 = float(betas[0]), float(betas[1])
    inv_bc1 = 1.0 / (1.0 - b1**step_1based)
    inv_bc2 = 1.0 / (1.0 - b2**step_1based)

    clip_scale = 1.0
    if max_grad_norm is not None:
        sq_sum = sum(float(np.sum(g * g)) for g in grads_f64.values())
        gn = math.sqrt(sq_sum)
        if gn > float(max_grad_norm):
            clip_scale = float(max_grad_norm) / (gn + 1e-6)

    out_live: dict[str, np.ndarray] = {}
    for nm, w in masters.items():
        g_raw = grads_f64[nm]
        g = g_raw * clip_scale
        m = b1 * ms[nm] + (1.0 - b1) * g
        v = b2 * vs[nm] + (1.0 - b2) * (g * g)
        ms[nm] = m
        vs[nm] = v

        u = (m * inv_bc1) / (np.sqrt(v * inv_bc2) + eps)
        if use_cautious_map.get(nm, False):
            # Active mask uses (m_new * g_raw > 0) — note clip_scale > 0 preserves sign identically.
            flat_m = m.reshape(-1)
            flat_g = g.reshape(-1)
            flat_u = u.reshape(-1).copy()
            if cautious_mode == "per_tensor":
                mask = (flat_m * flat_g) > 0.0
                cnt = int(np.sum(mask))
                if cnt > 0:
                    scale = float(flat_u.size) / float(cnt)
                    flat_u = np.where(mask, flat_u * scale, 0.0)
                else:
                    flat_u.fill(0.0)
            else:
                n = flat_u.size
                for start in range(0, n, 128):
                    end = min(n, start + 128)
                    blk_n = end - start
                    mask = (flat_m[start:end] * flat_g[start:end]) > 0.0
                    cnt = int(np.sum(mask))
                    if cnt > 0:
                        scale = min(float(CAUTIOUS_BLOCKWISE_SCALE_CAP), float(blk_n) / float(cnt))
                        flat_u[start:end] = np.where(mask, flat_u[start:end] * scale, 0.0)
                    else:
                        flat_u[start:end] = 0.0
            u = flat_u.reshape(w.shape)

        lr_eff = lr * lr_scales.get(nm, 1.0)
        wd_eff = weight_decay * wd_scales.get(nm, 1.0)
        w_new = w * (1.0 - lr_eff * wd_eff) - lr_eff * u
        masters[nm] = w_new
        out_live[nm] = w_new
    return out_live


@pytest.mark.parametrize(
    ("use_cautious", "cautious_mode"),
    [
        (False, "per_tensor"),
        (True, "per_tensor"),
        (True, "blockwise_clamped"),
    ],
)
def test_gpu_vectorized_fp32_master_adamw_mt_parity_and_tails(
    use_cautious: bool,
    cautious_mode: str,
) -> None:
    """Vectorized fp32_master_adamw_mt_ptx matches FP64 NumPy <1e-6 across BF16/FP32 params, grads, & tails."""
    rng = np.random.default_rng(1100 + int(use_cautious) * 17 + (3 if cautious_mode == "blockwise_clamped" else 0))

    # Mix aligned (v4.f32 fast path) and odd/unaligned tails (TAIL_PATH), BF16 & FP32 params, BF16 & FP32 grads
    shapes_dtypes: list[tuple[str, tuple[int, ...], str, str]] = [
        ("wte_bf16_tail", (513,), "bfloat16", "bfloat16"),
        ("wpe_bf16_aligned", (32, 128), "bfloat16", "float32"),
        ("emb_bf16_127", (127,), "bfloat16", "bfloat16"),
        ("emb_bf16_129", (129,), "bfloat16", "float32"),
        ("ln_f32_17", (17,), "float32", "float32"),
        ("ln_f32_768", (768,), "float32", "float32"),
        ("bias_f32_bf16g", (771,), "float32", "bfloat16"),
        ("mat_f32_2d", (24, 64), "float32", "float32"),
    ]

    gpu_params: dict[str, sleek.Tensor] = {}
    masters_64: dict[str, np.ndarray] = {}
    ms_64: dict[str, np.ndarray] = {}
    vs_64: dict[str, np.ndarray] = {}
    lr_scales: dict[str, float] = {}
    wd_scales: dict[str, float] = {}

    for i, (nm, shape, p_dt, _g_dt) in enumerate(shapes_dtypes):
        raw = (rng.standard_normal(shape) * 0.25).astype(np.float32)
        if p_dt == "bfloat16":
            gpu_params[nm] = _to_gpu_bf16(raw)
            masters_64[nm] = bf16_u16_to_f32(f32_to_bf16_u16(raw)).astype(np.float64)
        else:
            gpu_params[nm] = _to_gpu_f32(raw)
            masters_64[nm] = raw.astype(np.float64)
        ms_64[nm] = np.zeros(shape, dtype=np.float64)
        vs_64[nm] = np.zeros(shape, dtype=np.float64)
        lr_scales[nm] = 1.0 if (i % 2 == 0) else 0.5
        wd_scales[nm] = 1.0 if len(shape) >= 2 else 0.0

    lr = 2.0e-3
    betas = (0.9, 0.95)
    eps = 1.0e-8
    wd = 0.1
    max_gn = 1.0

    opt = ZipSRAdamW(
        gpu_params,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=wd,
        param_lr_scales=lr_scales,
        param_wd_scales=wd_scales,
        max_grad_norm=max_gn,
        fp32_param_names=set(gpu_params.keys()),
        use_cautious=use_cautious,
        cautious_mode=cautious_mode,
        cautious_2d_only=False,
        use_pdl=True,
        seed=42,
    )
    assert len(opt._zipsr_names) == 0
    assert len(opt._fp32_names) == len(shapes_dtypes)

    use_caut_map = {nm: use_cautious for nm, _, _, _ in shapes_dtypes}
    for step_idx in range(1, 6):
        gpu_grads: dict[str, sleek.Tensor] = {}
        grads_64: dict[str, np.ndarray] = {}
        for nm, shape, _p_dt, g_dt in shapes_dtypes:
            g_raw = (rng.standard_normal(shape) * 0.4).astype(np.float32)
            # Ensure nonzero sign alignment mix without near-zero tie flips for cautious masks
            g_raw = np.where(np.abs(g_raw) < 0.05, np.where(g_raw >= 0, 0.08, -0.08), g_raw).astype(np.float32)
            if g_dt == "bfloat16":
                gpu_grads[nm] = _to_gpu_bf16(g_raw)
                grads_64[nm] = bf16_u16_to_f32(f32_to_bf16_u16(g_raw)).astype(np.float64)
            else:
                gpu_grads[nm] = _to_gpu_f32(g_raw)
                grads_64[nm] = g_raw.astype(np.float64)

        opt.step(gpu_grads)
        sleek.cuda.synchronize()
        _fp64_adamw_step(
            masters=masters_64,
            ms=ms_64,
            vs=vs_64,
            grads_f64=grads_64,
            step_1based=step_idx,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=wd,
            lr_scales=lr_scales,
            wd_scales=wd_scales,
            max_grad_norm=max_gn,
            use_cautious_map=use_caut_map,
            cautious_mode=cautious_mode,
        )

    st = opt.state_dict()
    max_master_err = 0.0
    max_m_err = 0.0
    max_v_err = 0.0
    for nm, _shape, p_dt, _g_dt in shapes_dtypes:
        got_m = st[f"fp32_m.{nm}"].astype(np.float64)
        got_v = st[f"fp32_v.{nm}"].astype(np.float64)
        max_m_err = max(max_m_err, float(np.max(np.abs(got_m - ms_64[nm]))))
        max_v_err = max(max_v_err, float(np.max(np.abs(got_v - vs_64[nm]))))
        if p_dt == "bfloat16":
            got_master = st[f"fp32_master.{nm}"].astype(np.float64)
            max_master_err = max(max_master_err, float(np.max(np.abs(got_master - masters_64[nm]))))
            got_live_u16 = _gpu_bf16_u16(gpu_params[nm])
            ref_live_u16 = f32_to_bf16_u16(got_master.astype(np.float32))
            np.testing.assert_array_equal(got_live_u16, ref_live_u16)
        else:
            got_w = _gpu_to_np_f32(gpu_params[nm]).astype(np.float64)
            max_master_err = max(max_master_err, float(np.max(np.abs(got_w - masters_64[nm]))))

    assert max_master_err < 1e-6, f"master max_err={max_master_err:.3e}"
    assert max_m_err < 1e-6, f"m max_err={max_m_err:.3e}"
    assert max_v_err < 1e-6, f"v max_err={max_v_err:.3e}"


def test_gpu_fp32_master_adamw_mt_cold_l2_bandwidth_38m() -> None:
    """Cold-L2 CUDA-graphed bandwidth benchmark on GPT-2 124M FP32-state bucket (~39.5M params: wte+wpe+norms)."""
    rng = np.random.default_rng(1101)
    # Exact GPT-2 124M FP32-state parameter set: wte[50304, 768] + wpe[1024, 768] + 25x(ln_w, ln_b) + 48 linear biases
    params: dict[str, sleek.Tensor] = {}
    grads: dict[str, sleek.Tensor] = {}

    wte_np = (rng.standard_normal((50304, 768)) * 0.02).astype(np.float32)
    wpe_np = (rng.standard_normal((1024, 768)) * 0.02).astype(np.float32)
    params["wte.weight"] = _to_gpu_bf16(wte_np)
    params["wpe.weight"] = _to_gpu_bf16(wpe_np)
    grads["wte.weight"] = _to_gpu_f32((rng.standard_normal((50304, 768)) * 1e-3).astype(np.float32))
    grads["wpe.weight"] = _to_gpu_f32((rng.standard_normal((1024, 768)) * 1e-3).astype(np.float32))

    for i in range(12):
        for ln_tag in ("ln_1", "ln_2"):
            params[f"blocks.{i}.{ln_tag}.weight"] = _to_gpu_f32(np.ones((768,), dtype=np.float32))
            params[f"blocks.{i}.{ln_tag}.bias"] = _to_gpu_f32(np.zeros((768,), dtype=np.float32))
            grads[f"blocks.{i}.{ln_tag}.weight"] = _to_gpu_f32(np.full((768,), 1e-3, dtype=np.float32))
            grads[f"blocks.{i}.{ln_tag}.bias"] = _to_gpu_f32(np.full((768,), 1e-3, dtype=np.float32))
    params["ln_f.weight"] = _to_gpu_f32(np.ones((768,), dtype=np.float32))
    params["ln_f.bias"] = _to_gpu_f32(np.zeros((768,), dtype=np.float32))
    grads["ln_f.weight"] = _to_gpu_f32(np.full((768,), 1e-3, dtype=np.float32))
    grads["ln_f.bias"] = _to_gpu_f32(np.full((768,), 1e-3, dtype=np.float32))

    total_elems = sum(int(p.numel()) for p in params.values())
    assert total_elems == 50304 * 768 + 1024 * 768 + 50 * 768  # 39,458,304 params (~39.46M; wte alone = 38.63M)

    wd_scales = {nm: (1.0 if p.ndim >= 2 else 0.0) for nm, p in params.items()}
    opt = ZipSRAdamW(
        params,
        lr=6e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
        param_wd_scales=wd_scales,
        max_grad_norm=None,
        fp32_param_names=set(params.keys()),
        use_cautious=False,
        use_pdl=True,
        seed=42,
    )
    opt.prepare(grads)

    # Exact HBM traffic bytes per step:
    # BF16 param with FP32 master + FP32 grad: g(4) + master(4+4) + m(4+4) + v(4+4) + p_bf16(2) = 30 B/elem
    # Native FP32 param + FP32 grad:           g(4) + p(4+4) + m(4+4) + v(4+4)                 = 28 B/elem
    bf16_elems = sum(int(p.numel()) for p in params.values() if str(p.dtype.name) == "bfloat16")
    f32_elems = total_elems - bf16_elems
    traffic_bytes = bf16_elems * 30 + f32_elems * 28

    report = sleek.cuda.time_graph(
        lambda: opt.step(grads),
        warmup=5,
        reps=30,
        flush_l2_mb=64,
    )
    med_ms = float(report.median_ms)
    bw_gbs = (traffic_bytes / 1e9) / (med_ms / 1e3)
    print(
        f"\n[R110 fp32_master_mt 39.46M cold-L2] elems={total_elems:,} "
        f"traffic={traffic_bytes / 1e9:.3f} GB median={med_ms:.3f} ms "
        f"min={report.min_us / 1e3:.3f} ms achieved_bw={bw_gbs:.1f} GB/s",
        flush=True,
    )
    assert med_ms > 0.0 and bw_gbs > 400.0, f"unexpectedly low bandwidth {bw_gbs:.1f} GB/s ({med_ms:.3f} ms)"


def test_gpu_dynamic_tail_kahan_activate_and_parameterized_graph() -> None:
    """Dynamic Tail Kahan (_kh0 -> _kh1) works via both activate_tail_kahan() and ParameterizedGraph local_dispatch."""
    rng = np.random.default_rng(1102)
    n_core = 8192
    w_init = (np.full((64, 128), 1.0, dtype=np.float32) + rng.standard_normal((64, 128)).astype(np.float32) * 0.05)
    r_init = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)

    def _make_pair() -> tuple[dict[str, sleek.Tensor], dict[str, sleek.Tensor]]:
        p = {"core_w": _to_gpu_bf16(w_init), "router_w": _to_gpu_bf16(r_init)}
        g = {
            "core_w": _to_gpu_f32(np.zeros((64, 128), dtype=np.float32)),
            "router_w": _to_gpu_f32(np.zeros((64, 64), dtype=np.float32)),
        }
        return p, g

    p_act, g_act = _make_pair()
    p_pg, g_pg = _make_pair()

    common_kw: dict[str, Any] = {
        "lr": 1.5e-2,
        "betas": (0.9, 0.99),
        "eps": 1e-6,
        "weight_decay": 0.0,
        "weight_mode": "bf16_sr_tail_kahan",
        "use_cautious": True,
        "cautious_mode": "per_tensor",
        "cautious_2d_only": True,
        "cautious_exempt_tokens": ("router_",),
        "fp32_param_tokens": ("router_",),
        "max_grad_norm": 1.0,
        "use_pdl": True,
        "seed": 42,
    }
    opt_act = ZipSRAdamW(p_act, **common_kw)
    opt_pg = ZipSRAdamW(p_pg, **common_kw)
    pg = opt_pg.build_parameterized_apply_graph(g_pg)

    # Phase 1: 10 SR steps (_kh0)
    for _ in range(10):
        gc_np = (np.full((64, 128), 0.4, dtype=np.float32) + rng.standard_normal((64, 128)).astype(np.float32) * 0.05)
        gr_np = (rng.standard_normal((64, 64)) * 0.05).astype(np.float32)
        g_act["core_w"].copy_(sleek.from_numpy(gc_np))
        g_act["router_w"].copy_(sleek.from_numpy(gr_np))
        g_pg["core_w"].copy_(sleek.from_numpy(gc_np))
        g_pg["router_w"].copy_(sleek.from_numpy(gr_np))

        opt_act.step(g_act)
        pg(opt_pg._step_buf, 0)
    sleek.cuda.synchronize()

    assert pg.num_variants == 1, f"expected 1 ParameterizedGraph variant in SR phase, got {pg.num_variants}"

    st_before_act = opt_act.state_dict()
    st_before_pg = opt_pg.state_dict()
    # Path A and Path B must be 100% bit-identical after SR phase
    np.testing.assert_array_equal(_gpu_bf16_u16(p_act["core_w"]), _gpu_bf16_u16(p_pg["core_w"]))
    for key in ("m_q.core_w", "v_q.core_w", "s_m.core_w", "s_v.core_w", "fp32_master.router_w", "fp32_m.router_w", "fp32_v.router_w"):
        np.testing.assert_array_equal(st_before_act[key], st_before_pg[key])
    assert int(st_before_act["kahan_active"][0]) == 0
    assert np.all(st_before_act["c_q.core_w"] == 0)

    # Switch dynamically: _kh0 -> _kh1!
    assert opt_act.activate_tail_kahan() is True
    assert opt_pg.activate_tail_kahan() is True
    sleek.cuda.synchronize()

    st_after_act = opt_act.state_dict()
    assert int(st_after_act["kahan_active"][0]) == 1
    assert int(st_after_act["step_count"][0]) == int(st_before_act["step_count"][0])
    for key in ("m_q.core_w", "v_q.core_w", "s_m.core_w", "s_v.core_w", "fp32_master.router_w", "fp32_m.router_w", "fp32_v.router_w"):
        np.testing.assert_array_equal(st_after_act[key], st_before_act[key])
    assert np.all(st_after_act["c_q.core_w"] == 0)

    # Pure bf16_int8_kahan oracle initialized from the exact post-SR checkpoint
    p_ref, g_ref = _make_pair()
    p_ref["core_w"].copy_(p_act["core_w"])
    p_ref["router_w"].copy_(p_act["router_w"])
    ref_kw = dict(common_kw)
    ref_kw["weight_mode"] = "bf16_int8_kahan"
    opt_ref = ZipSRAdamW(p_ref, **ref_kw)
    opt_ref.load_state_dict(st_after_act)

    # Deterministic RTN control (freezes at sub-ULP lr=2e-4)
    p_rtn, g_rtn = _make_pair()
    p_rtn["core_w"].copy_(p_act["core_w"])
    p_rtn["router_w"].copy_(p_act["router_w"])
    rtn_kw = dict(common_kw)
    rtn_kw["weight_mode"] = "bf16_sr_noeco"
    rtn_kw["stochastic_rounding"] = False
    opt_rtn = ZipSRAdamW(p_rtn, **rtn_kw)
    opt_rtn.load_state_dict(st_before_act)

    # Phase 2: 40 sub-ULP WSD decay steps (lr=2e-4 << 0.5 ULP(1.0)=3.9e-3)
    w_decay_start = _gpu_to_np_f32(p_act["core_w"]).copy()
    gc_dec = np.full((64, 128), 1.0, dtype=np.float32)
    gr_dec = np.full((64, 64), 0.1, dtype=np.float32)
    for g_dict in (g_act, g_pg, g_ref, g_rtn):
        g_dict["core_w"].copy_(sleek.from_numpy(gc_dec))
        g_dict["router_w"].copy_(sleek.from_numpy(gr_dec))

    opt_act.set_lr(2e-4)
    opt_pg.set_lr(2e-4)
    opt_ref.set_lr(2e-4)
    opt_rtn.set_lr(2e-4)

    for s in range(40):
        opt_act.step(g_act)
        pg(opt_pg._step_buf, 1)
        opt_ref.step(g_ref)
        opt_rtn.step(g_rtn)
        if s == 10:
            sleek.cuda.synchronize()
            cq_mid = opt_act.state_dict()["c_q.core_w"].copy()
            assert np.any(cq_mid != 0), "expected non-zero int8 Kahan residuals after 11 decay steps"
            # Idempotent re-activation MUST NOT zero accumulated c_q
            assert opt_act.activate_tail_kahan() is False
            np.testing.assert_array_equal(opt_act.state_dict()["c_q.core_w"], cq_mid)
    sleek.cuda.synchronize()

    # ZERO CUDA Graph recapture across _kh0 -> _kh1 switch!
    assert pg.num_variants == 1, f"expected zero recapture (num_variants==1), got {pg.num_variants}"

    # Bit-exact parity across Path A (activate_tail_kahan), Path B (ParameterizedGraph), and pure bf16_int8_kahan!
    np.testing.assert_array_equal(_gpu_bf16_u16(p_act["core_w"]), _gpu_bf16_u16(p_ref["core_w"]))
    np.testing.assert_array_equal(_gpu_bf16_u16(p_pg["core_w"]), _gpu_bf16_u16(p_ref["core_w"]))
    np.testing.assert_array_equal(_gpu_bf16_u16(p_act["router_w"]), _gpu_bf16_u16(p_ref["router_w"]))
    np.testing.assert_array_equal(_gpu_bf16_u16(p_pg["router_w"]), _gpu_bf16_u16(p_ref["router_w"]))

    st_end_act = opt_act.state_dict()
    st_end_pg = opt_pg.state_dict()
    st_end_ref = opt_ref.state_dict()
    for key in ("m_q.core_w", "v_q.core_w", "s_m.core_w", "s_v.core_w", "c_q.core_w"):
        np.testing.assert_array_equal(st_end_act[key], st_end_ref[key])
        np.testing.assert_array_equal(st_end_pg[key], st_end_ref[key])

    # Sub-ULP progress check: RTN froze (delta == 0), while tail Kahan progressed > 0.005 (~0.008)
    delta_rtn = float(np.mean(w_decay_start - _gpu_to_np_f32(p_rtn["core_w"])))
    delta_tk = float(np.mean(w_decay_start - _gpu_to_np_f32(p_act["core_w"])))
    assert abs(delta_rtn) == 0.0, f"expected RTN freeze, got {delta_rtn}"
    assert delta_tk > 0.005, f"expected tail Kahan sub-ULP progress > 0.005, got {delta_tk:.5f}"
    print(
        f"\n[R110 tail_kahan GPU] pg.num_variants={pg.num_variants} "
        f"delta_rtn={delta_rtn:.6f} delta_tk={delta_tk:.6f} "
        f"nonzero_cq={int(np.count_nonzero(st_end_act['c_q.core_w']))}/{n_core}",
        flush=True,
    )


def test_gpu_host_polyak_ema_async_memcpy_batch_modes_and_restore_row_rms() -> None:
    """0-GPU-byte HostPolyakEMA GPU memcpy_batch overlap, Polyak/window/EDM2/EMA parity, & restore_row_rms."""
    rng = np.random.default_rng(1103)

    gpu_params: dict[str, sleek.Tensor] = {
        "wte.weight": _to_gpu_bf16((rng.standard_normal((256, 64)) * 0.2).astype(np.float32)),
        "blocks.0.attn.c_proj.weight": _to_gpu_bf16((rng.standard_normal((128, 64)) * 0.3).astype(np.float32)),
        "blocks.0.ln_1.weight": _to_gpu_f32(np.ones((64,), dtype=np.float32)),
        "blocks.0.attn.c_proj.bias": _to_gpu_f32(np.zeros((128,), dtype=np.float32)),
    }
    sleek.cuda.synchronize()

    ema_polyak = HostPolyakEMA(
        gpu_params,
        mode="polyak",
        start_step=1,
        update_every=1,
        restore_row_rms=False,
        use_background_thread=True,
    )
    ema_win = HostPolyakEMA(
        gpu_params,
        mode="polyak_window",
        window_size=6,
        start_step=1,
        update_every=2,
        restore_row_rms=True,
        use_background_thread=True,
    )
    ema_edm2 = HostPolyakEMA(
        gpu_params,
        mode="edm2_power",
        sigma_rel=0.10,
        start_step=1,
        update_every=2,
        restore_row_rms=True,
        use_background_thread=True,
    )
    ema_exp = HostPolyakEMA(
        gpu_params,
        mode="ema",
        beta=0.85,
        start_step=1,
        update_every=2,
        restore_row_rms=False,
        use_background_thread=True,
    )
    try:
        for obj in (ema_polyak, ema_win, ema_edm2, ema_exp):
            assert obj.is_gpu is True
            assert obj.gpu_vram_bytes == 0

        all_snaps: dict[str, list[np.ndarray]] = {k: [] for k in gpu_params}
        even_snaps: dict[str, list[np.ndarray]] = {k: [] for k in gpu_params}
        ref_edm2: dict[str, np.ndarray] = {}
        ref_exp: dict[str, np.ndarray] = {}
        gamma = edm2_std_to_exp(0.10)
        k_even = 0

        # Run 20 steps with rotating directions on 2D weights so averaged row norms shrink (< live row norm),
        # exercising restore_row_rms=True cleanly!
        for step in range(1, 21):
            # Anti-WAR stream fence before mutating live GPU weights
            for obj in (ema_polyak, ema_win, ema_edm2, ema_exp):
                obj.wait_dtoh_on_stream()

            theta = 0.22 * step
            wte_cur = (rng.standard_normal((256, 64)) * 0.2 + 0.02 * step).astype(np.float32)
            # Rotating 2D vectors with growing live radius so mean norm << live norm
            base_a = np.cos(theta) * np.ones((128, 32), dtype=np.float32)
            base_b = np.sin(theta) * np.ones((128, 32), dtype=np.float32)
            cproj_cur = (1.0 + 0.05 * step) * np.concatenate([base_a, base_b], axis=-1) + (
                rng.standard_normal((128, 64)) * 0.03
            ).astype(np.float32)
            ln_cur = (1.0 + 0.01 * step + rng.standard_normal((64,)) * 0.02).astype(np.float32)
            bias_cur = (rng.standard_normal((128,)) * 0.05 - 0.005 * step).astype(np.float32)

            gpu_params["wte.weight"].copy_(sleek.from_numpy(f32_to_bf16_u16(wte_cur)).view(sleek.bfloat16))
            gpu_params["blocks.0.attn.c_proj.weight"].copy_(
                sleek.from_numpy(f32_to_bf16_u16(cproj_cur)).view(sleek.bfloat16)
            )
            gpu_params["blocks.0.ln_1.weight"].copy_(sleek.from_numpy(ln_cur))
            gpu_params["blocks.0.attn.c_proj.bias"].copy_(sleek.from_numpy(bias_cur))

            cur_f64 = {
                "wte.weight": bf16_u16_to_f32(f32_to_bf16_u16(wte_cur)).astype(np.float64),
                "blocks.0.attn.c_proj.weight": bf16_u16_to_f32(f32_to_bf16_u16(cproj_cur)).astype(np.float64),
                "blocks.0.ln_1.weight": ln_cur.astype(np.float64),
                "blocks.0.attn.c_proj.bias": bias_cur.astype(np.float64),
            }
            for nm in gpu_params:
                all_snaps[nm].append(cur_f64[nm])

            assert ema_polyak.update(step=step) is True
            did_even = ((step - 1) % 2) == 0
            assert ema_win.update(step=step) is did_even
            assert ema_edm2.update(step=step) is did_even
            assert ema_exp.update(step=step) is did_even
            if did_even:
                k_even += 1
                d_edm2 = 0.0 if k_even <= 1 else (1.0 - 1.0 / float(k_even)) ** (gamma + 1.0)
                for nm, arr in cur_f64.items():
                    even_snaps[nm].append(arr)
                    if k_even == 1:
                        ref_edm2[nm] = arr.copy()
                        ref_exp[nm] = arr.copy()
                    else:
                        ref_edm2[nm] = d_edm2 * ref_edm2[nm] + (1.0 - d_edm2) * arr
                        ref_exp[nm] = 0.85 * ref_exp[nm] + 0.15 * arr

        assert ema_polyak.sample_count == 20
        assert ema_win.sample_count == 10
        assert ema_edm2.sample_count == 10
        assert ema_exp.sample_count == 10

        live_final = {nm: _gpu_to_np_f32(t).astype(np.float64) for nm, t in gpu_params.items()}

        # 1. Plain Polyak exact parity
        got_polyak = ema_polyak.get_ema_params_f32()
        for nm in gpu_params:
            ref = np.mean(np.stack(all_snaps[nm], axis=0), axis=0)
            np.testing.assert_allclose(got_polyak[nm].astype(np.float64), ref, rtol=1e-5, atol=1e-5)

        # 2. Rolling polyak_window (window_size=6) raw vs restore_row_rms=True
        got_win_raw = ema_win.get_ema_params_f32(restore_row_rms=False)
        got_win_rms = ema_win.get_ema_params_f32(restore_row_rms=True)
        for nm in gpu_params:
            ref_w = np.mean(np.stack(even_snaps[nm][-6:], axis=0), axis=0)
            np.testing.assert_allclose(got_win_raw[nm].astype(np.float64), ref_w, rtol=1e-5, atol=1e-5)
            if nm == "blocks.0.attn.c_proj.weight":
                live_n = np.linalg.norm(live_final[nm], axis=-1, keepdims=True)
                avg_n = np.linalg.norm(ref_w, axis=-1, keepdims=True)
                assert float(np.mean(live_n / avg_n)) > 1.05, "expected shrunk average norm before RMS restore"
                ref_restored = ref_w * (live_n / np.maximum(avg_n, 1e-12))
                np.testing.assert_allclose(got_win_rms[nm].astype(np.float64), ref_restored, rtol=1e-5, atol=1e-5)
                got_n = np.linalg.norm(got_win_rms[nm].astype(np.float64), axis=-1, keepdims=True)
                np.testing.assert_allclose(got_n, live_n, rtol=1e-5, atol=1e-5)
            else:
                # Embedding (wte) and 1D params (ln_1, bias) must NOT be rescaled!
                np.testing.assert_array_equal(got_win_rms[nm], got_win_raw[nm])

        # 3. EDM2 power EMA (sigma_rel=0.10, update_every=2, restore_row_rms=True)
        got_edm2_raw = ema_edm2.get_ema_params_f32(restore_row_rms=False)
        got_edm2_rms = ema_edm2.get_ema_params_f32(restore_row_rms=True)
        for nm in gpu_params:
            np.testing.assert_allclose(got_edm2_raw[nm].astype(np.float64), ref_edm2[nm], rtol=1e-5, atol=1e-5)
            if nm == "blocks.0.attn.c_proj.weight":
                live_n = np.linalg.norm(live_final[nm], axis=-1, keepdims=True)
                got_n = np.linalg.norm(got_edm2_rms[nm].astype(np.float64), axis=-1, keepdims=True)
                np.testing.assert_allclose(got_n, live_n, rtol=1e-5, atol=1e-5)
            else:
                np.testing.assert_array_equal(got_edm2_rms[nm], got_edm2_raw[nm])

        # 4. Exponential EMA (beta=0.85, update_every=2)
        got_exp = ema_exp.get_ema_params_f32()
        for nm in gpu_params:
            np.testing.assert_allclose(got_exp[nm].astype(np.float64), ref_exp[nm], rtol=1e-5, atol=1e-5)

        # 5. load_into_gpu_params round-trip with restore_row_rms=True via memcpy_batch
        dst_gpu = {
            nm: sleek.empty(tuple(t.shape), dtype=t.dtype, device="cuda")
            for nm, t in gpu_params.items()
        }
        ema_win.load_into_gpu_params(dst_gpu)
        for nm, t in dst_gpu.items():
            if str(t.dtype.name) == "bfloat16":
                np.testing.assert_array_equal(_gpu_bf16_u16(t), f32_to_bf16_u16(got_win_rms[nm]))
            else:
                np.testing.assert_array_equal(_gpu_to_np_f32(t), got_win_rms[nm])
    finally:
        for obj in (ema_polyak, ema_win, ema_edm2, ema_exp):
            obj.close()
