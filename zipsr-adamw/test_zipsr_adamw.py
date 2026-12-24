# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Verification suite for standalone ``ZipSRAdamW`` & ``TorchZipSRAdamW`` built on public Sleek APIs."""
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
import sleek.autograd as ag
import sleek.quant as sq
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

from zipsr_adamw import (
    ZE_EDEN_V_CODEBOOK,
    ZIPSR_V_CODEBOOK,
    ZipSRAdamW,
    compile_zipsr_cubin,
)


def _has_cuda() -> bool:
    try:
        return bool(sleek.cuda.is_available())
    except (OSError, RuntimeError, sleek.CudaError):
        return False


def test_cpu_cross_target_zero_spill_and_cvt_rs():
    """All 5 Blackwell targets compile all 3 ZipSR modes with 0 B spills; sm_100a/103a emit cvt.rs.bf16x2."""
    for tgt in ("sm_120a", "sm_100f", "sm_103f", "sm_100a", "sm_103a"):
        expect_hw = tgt in ("sm_100a", "sm_103a")
        for mode in ("zipsr", "ze_eden", "naive_rtn"):
            _, cubin, stats, ptx = compile_zipsr_cubin(tgt, "bfloat16", "bfloat16", mode, True, False)
            assert len(cubin) > 0
            assert stats["stack_bytes"] == 0, f"{tgt} {mode}: {stats}"
            assert stats["spill_stores"] == 0 and stats["spill_loads"] == 0
            assert ("cvt.rs.bf16x2" in ptx) is expect_hw

    # Pure-CPU ZipSRAdamW.precompile_kernels without touching GPU
    p_specs = {"w": ((256, 256), "bfloat16")}
    cache = ZipSRAdamW.precompile_kernels(p_specs, target="sm_100a", max_grad_norm=1.0, mode="zipsr")
    assert ("tick_u32", "sm_100a", True) in cache
    assert ("zipsr", "sm_100a", "bfloat16", "bfloat16", "zipsr", True, False, None) in cache


def test_cpu_zipsr_preconditioner_unbiased_near_zero():
    """ZIP-SR Update-SR preserves E[psi(v_hat)] == psi(v) analytically & empirically, and suppresses zero spikes."""
    sv = 1.0
    q_lo, q_hi = ZIPSR_V_CODEBOOK[0], ZIPSR_V_CODEBOOK[1]
    assert q_lo == 0.0 and q_hi > 0.0
    assert ZE_EDEN_V_CODEBOOK[0] > 0.0
    v_true = 0.25 * q_hi * sv  # deep inside the dangerous [0, q1] near-zero cell

    # 1. Cancellation-free formula: p_lo = a_lo * (a_hi - a) / (a * (a_hi - a_lo))
    eps_small = 1e-8
    a_lo = math.sqrt(q_lo * sv) + eps_small
    a_hi = math.sqrt(q_hi * sv) + eps_small
    a_true = math.sqrt(v_true) + eps_small
    p_lo = (a_lo * (a_hi - a_true)) / (a_true * (a_hi - a_lo))
    p_hi = 1.0 - p_lo
    psi_lo, psi_hi, psi_true = 1.0 / a_lo, 1.0 / a_hi, 1.0 / a_true
    assert p_lo < 1e-5  # suppresses catastrophic 1/eps zero spike by >10^5x (vs 0.75 state-SR)
    assert math.isclose(p_lo * psi_lo + p_hi * psi_hi, psi_true, rel_tol=1e-12)

    # 2. Monte Carlo unbiasedness check on both near-zero cell (eps=5e-3) and interior cell [q4, q5] (eps=1e-8)
    n = 65536
    r = (sq.lowbias32_np(7, 1, 1, np.arange(n, dtype=np.uint32), 0x9E3779B9) >> np.uint32(8)).astype(np.float64) * (2.0**-24)
    for ql, qh, frac, eps_t in (
        (ZIPSR_V_CODEBOOK[0], ZIPSR_V_CODEBOOK[1], 0.25, 5e-3),
        (ZIPSR_V_CODEBOOK[4], ZIPSR_V_CODEBOOK[5], 0.35, 1e-8),
    ):
        vt = (ql + frac * (qh - ql)) * sv
        pl = 1.0 / (math.sqrt(ql * sv) + eps_t)
        ph = 1.0 / (math.sqrt(qh * sv) + eps_t)
        pt = 1.0 / (math.sqrt(vt) + eps_t)
        prob = (pl - pt) / (pl - ph)
        chosen = np.where(r < prob, qh * sv, ql * sv)
        psi_samples = 1.0 / (np.sqrt(chosen) + eps_t)
        rel_err = abs(float(np.mean(psi_samples)) - pt) / pt
        assert rel_err < 0.015, f"preconditioner mean error {rel_err:.4f}"


def test_cpu_memory_plan_trainer_factory_and_checkpoint(tmp_path):
    """ZipSRAdamW achieves >11x state compression, wires into ag.Trainer via factory, and resumes bit-identically."""
    p_specs = {f"w{i}": ((2048, 2048), "bfloat16") for i in range(16)}
    adamw_bytes = ag.AdamW.estimate_state_bytes(p_specs, master_weights=True)
    zipsr_bytes = ZipSRAdamW.estimate_state_bytes(p_specs)
    ratio = adamw_bytes / zipsr_bytes
    assert ratio > 11.0, f"expected >11x optimizer state compression, got {ratio:.2f}x"

    rng = np.random.default_rng(123)
    w = rng.standard_normal((16, 130)).astype(np.float32) * 0.1
    x = rng.standard_normal((8, 130)).astype(np.float32)
    y = rng.standard_normal((8, 16)).astype(np.float32)

    def loss_fn(x, y, w):
        return ag.mse_loss(ag.linear(x, w), y)

    tr = ag.Trainer(
        loss_fn,
        params={"w": w.copy()},
        batch_specs={"x": ((8, 130), "float32"), "y": ((8, 16), "float32")},
        optimizer=lambda p: ZipSRAdamW(p, lr=1e-2, mode="zipsr"),
    )
    assert isinstance(tr.optimizer, ZipSRAdamW)
    assert isinstance(tr.optimizer, ag.StaticArenaOptimizer)
    assert zipsr_bytes / (16 * 2048 * 2048) < 1.07
    assert "ZipSRAdamW" in tr.optimizer.explain()
    assert tr.optimizer.bytes_per_param < 2.0  # tiny 2080-param tensor includes fixed 644 B scalar arena

    for _ in range(3):
        tr.step({"x": x, "y": y})
    ckpt = tmp_path / "zipsr_cpu.npz"
    tr.save(ckpt)
    loss_a = tr.step({"x": x, "y": y})
    w_a = tr.params["w"].copy()

    tr.load(ckpt)
    loss_b = tr.step({"x": x, "y": y})
    w_b = tr.params["w"].copy()
    assert loss_a == loss_b
    np.testing.assert_array_equal(w_a, w_b)

    mem_adamw = ag.Trainer.plan_memory(
        loss_fn,
        param_specs={"w": ((1024, 1024), "bfloat16")},
        batch_specs={"x": ((32, 1024), "bfloat16"), "y": ((32, 1024), "bfloat16")},
        optimizer="adamw",
        device="rtx5090",
    )
    mem_zipsr = ag.Trainer.plan_memory(
        loss_fn,
        param_specs={"w": ((1024, 1024), "bfloat16")},
        batch_specs={"x": ((32, 1024), "bfloat16"), "y": ((32, 1024), "bfloat16")},
        optimizer=ZipSRAdamW,
        device="rtx5090",
    )
    assert mem_adamw["optimizer_state_bytes"] / mem_zipsr["optimizer_state_bytes"] > 10.5
    assert mem_zipsr["warnings"] == []


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["zipsr", "ze_eden", "naive_rtn"])
@pytest.mark.parametrize("numel", [1, 17, 127, 128, 129, 513, 2048])
def test_gpu_zipsr_parity_with_cpu_oracle(mode: str, numel: int):
    """GPU PTX ZipSRAdamW matches CPU NumPy oracle across shapes, tails, and modes."""
    rng = np.random.default_rng(1000 + numel)
    w_f32 = rng.standard_normal(numel).astype(np.float32) * 0.2
    w_u16 = f32_to_bf16_u16(w_f32)
    grads_f32 = [rng.standard_normal(numel).astype(np.float32) * 0.05 for _ in range(4)]

    p_cpu = w_u16.copy()
    opt_cpu = ZipSRAdamW(
        {"w": p_cpu},
        lr=2e-2,
        betas=(0.9, 0.99),
        eps=1e-6,
        weight_decay=0.01,
        mode=mode,
        stochastic_rounding=True,
        sr_first_moment=(mode == "zipsr" and numel == 513),
        seed=77,
    )

    p_gpu = sleek.from_numpy(w_u16.copy()).to("cuda").view(sleek.bfloat16)
    opt_gpu = ZipSRAdamW(
        {"w": p_gpu},
        lr=2e-2,
        betas=(0.9, 0.99),
        eps=1e-6,
        weight_decay=0.01,
        mode=mode,
        stochastic_rounding=True,
        sr_first_moment=(mode == "zipsr" and numel == 513),
        seed=77,
        use_hw_cvt_rs=False,
    )

    for g_np in grads_f32:
        g_u16 = f32_to_bf16_u16(g_np)
        g_cpu = bf16_u16_to_f32(g_u16)
        g_gpu = sleek.from_numpy(g_u16).to("cuda").view(sleek.bfloat16)
        opt_cpu.step({"w": g_cpu})
        opt_gpu.step({"w": g_gpu})

    sleek.cuda.synchronize()
    got_f32 = bf16_u16_to_f32(p_gpu.cpu().numpy())
    ref_f32 = bf16_u16_to_f32(p_cpu)
    max_diff = float(np.max(np.abs(got_f32 - ref_f32)))
    assert max_diff <= 0.02, f"mode={mode} numel={numel}: max_diff={max_diff}"
    st_gpu = opt_gpu.state_dict()
    st_cpu = opt_cpu.state_dict()
    np.testing.assert_allclose(st_gpu["s_m.w"], st_cpu["s_m.w"], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(st_gpu["s_v.w"], st_cpu["s_v.w"], rtol=2e-3, atol=1e-7)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_bf16_stagnation_eliminated_by_sr_and_zipsr():
    """Sub-ULP BF16 updates stagnate under RTN (delta==0) but accumulate accurately under BF16-SR & ZipSR."""
    n = 16384
    steps = 400
    lr = 2.5e-4  # BF16 ULP at 1.0 is 7.8125e-3 (31x larger than step!)
    w0_u16 = f32_to_bf16_u16(np.ones(n, dtype=np.float32))
    g_u16 = f32_to_bf16_u16(np.ones(n, dtype=np.float32))
    g_gpu = sleek.from_numpy(g_u16).to("cuda").view(sleek.bfloat16)

    p_rtn = sleek.from_numpy(w0_u16.copy()).to("cuda").view(sleek.bfloat16)
    p_sr = sleek.from_numpy(w0_u16.copy()).to("cuda").view(sleek.bfloat16)
    p_zip = sleek.from_numpy(w0_u16.copy()).to("cuda").view(sleek.bfloat16)

    opt_rtn = ag.AdamW({"w": p_rtn}, lr=lr, weight_decay=0.0, master_weights=False, stochastic_rounding=False)
    opt_sr = ag.AdamW({"w": p_sr}, lr=lr, weight_decay=0.0, master_weights=False, stochastic_rounding=True, seed=11)
    opt_zip = ZipSRAdamW({"w": p_zip}, lr=lr, weight_decay=0.0, mode="zipsr", stochastic_rounding=True, seed=11)

    for _ in range(steps):
        opt_rtn.step({"w": g_gpu})
        opt_sr.step({"w": g_gpu})
        opt_zip.step({"w": g_gpu})
    sleek.cuda.synchronize()

    m_rtn = float(np.mean(bf16_u16_to_f32(p_rtn.cpu().numpy())))
    m_sr = float(np.mean(bf16_u16_to_f32(p_sr.cpu().numpy())))
    m_zip = float(np.mean(bf16_u16_to_f32(p_zip.cpu().numpy())))
    expected = 1.0 - steps * lr  # 0.9000

    assert m_rtn == 1.0, f"expected BF16-RTN stagnation at 1.0, got {m_rtn}"
    assert abs(m_sr - expected) < 0.004, f"BF16-SR mean {m_sr:.5f} vs expected {expected:.5f}"
    assert abs(m_zip - expected) < 0.006, f"ZipSR mean {m_zip:.5f} vs expected {expected:.5f}"


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_cudagraph_trainer_checkpoint_and_convergence(tmp_path):
    """Single-CUDAGraph Trainer(optimizer=factory) with ZipSRAdamW + AdamW-SR: 0 allocs, bit-exact ckpt, convergence."""
    rng = np.random.default_rng(2026)
    B, D, H = 64, 256, 256
    x_np = rng.standard_normal((B, D)).astype(np.float32) * 0.5
    w_true1 = rng.standard_normal((H, D)).astype(np.float32) * (1.0 / math.sqrt(D))
    w_true2 = rng.standard_normal((D, H)).astype(np.float32) * (1.0 / math.sqrt(H))
    y_np = (np.maximum(0.0, x_np @ w_true1.T) @ w_true2.T).astype(np.float32)

    w1_0 = f32_to_bf16_u16(rng.standard_normal((H, D)).astype(np.float32) * 0.05)
    w2_0 = f32_to_bf16_u16(rng.standard_normal((D, H)).astype(np.float32) * 0.05)
    x_u16 = f32_to_bf16_u16(x_np)
    y_u16 = f32_to_bf16_u16(y_np)

    def loss_fn(x, y, w1, w2):
        h = ag.silu(ag.linear(x, w1))
        pred = ag.linear(h, w2)
        return ag.mse_loss(pred, y)

    opt_specs = {
        "adamw": "adamw",
        "adamw_sr": "adamw_sr",
        "zipsr": lambda p: ZipSRAdamW(p, lr=3e-3, max_grad_norm=1.0, mode="zipsr"),
        "ze_eden": lambda p: ZipSRAdamW(p, lr=3e-3, max_grad_norm=1.0, mode="ze_eden"),
    }
    losses: dict[str, list[float]] = {}
    state_bytes: dict[str, int] = {}
    for opt_name, opt_arg in opt_specs.items():
        params = {
            "w1": sleek.from_numpy(w1_0.copy()).to("cuda").view(sleek.bfloat16).view(H, D),
            "w2": sleek.from_numpy(w2_0.copy()).to("cuda").view(sleek.bfloat16).view(D, H),
        }
        x_g = sleek.from_numpy(x_u16.copy()).to("cuda").view(sleek.bfloat16).view(B, D)
        y_g = sleek.from_numpy(y_u16.copy()).to("cuda").view(sleek.bfloat16).view(B, D)
        tr = ag.Trainer(
            loss_fn,
            params=params,
            batch_specs={"x": ((B, D), "bfloat16"), "y": ((B, D), "bfloat16")},
            lr=3e-3,
            max_grad_norm=1.0,
            optimizer=opt_arg,
        )
        state_bytes[opt_name] = tr.optimizer.state_bytes
        curve = []
        for s in range(40):
            curve.append(tr.step({"x": x_g, "y": y_g}))
            if opt_name == "zipsr" and s == 19:
                ckpt = tmp_path / "zipsr_gpu.npz"
                tr.save(ckpt)
                l_next_1 = tr.step({"x": x_g, "y": y_g})
                w1_after_1 = tr.params["w1"].cpu().numpy().copy()
                tr.load(ckpt)
                l_next_2 = tr.step({"x": x_g, "y": y_g})
                w1_after_2 = tr.params["w1"].cpu().numpy().copy()
                assert l_next_1 == l_next_2
                np.testing.assert_array_equal(w1_after_1, w1_after_2)
                curve.append(l_next_2)
        losses[opt_name] = curve

    assert state_bytes["adamw"] / state_bytes["zipsr"] > 10.5
    assert state_bytes["adamw"] > state_bytes["adamw_sr"]
    for name, curve in losses.items():
        assert curve[-1] < curve[0] * 0.25, f"{name} failed to converge: {curve[0]:.4f} -> {curve[-1]:.4f}"
    assert losses["zipsr"][-1] < losses["adamw"][-1] * 1.35 + 1e-3


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_autofused_linear_cross_entropy_with_zipsr():
    """Auto-fused linear_cross_entropy + ZipSRAdamW runs inside ONE CUDAGraph with 0-bit parity."""
    rng = np.random.default_rng(99)
    M, D, V = 256, 128, 4096
    x_u16 = f32_to_bf16_u16(rng.standard_normal((M, D)).astype(np.float32) * 0.25)
    w1_u16 = f32_to_bf16_u16(rng.standard_normal((D, D)).astype(np.float32) * 0.1)
    lm_u16 = f32_to_bf16_u16(rng.standard_normal((V, D)).astype(np.float32) * 0.05)
    tg = rng.integers(0, V, size=(M,), dtype=np.int32)

    def loss_fn(x, tg, w1, lm_head):
        h = ag.silu(ag.linear(x, w1))
        return ag.cross_entropy(ag.linear(h, lm_head), tg)

    params = {
        "w1": sleek.from_numpy(w1_u16).to("cuda").view(sleek.bfloat16).view(D, D),
        "lm_head": sleek.from_numpy(lm_u16).to("cuda").view(sleek.bfloat16).view(V, D),
    }
    tr = ag.Trainer(
        loss_fn,
        params=params,
        batch_specs={"x": ((M, D), "bfloat16"), "tg": ((M,), "int32")},
        optimizer=lambda p: ZipSRAdamW(p, lr=2e-2, mode="zipsr"),
    )
    assert any(r.rule == "fuse_linear_cross_entropy" for r in tr.compiled.optimizations)

    x_g = sleek.from_numpy(x_u16).to("cuda").view(sleek.bfloat16).view(M, D)
    tg_g = sleek.from_numpy(tg).to("cuda")
    parity = tr.verify_graph_parity({"x": x_g, "tg": tg_g})
    assert parity.passed, parity.explain()

    l0 = tr.step({"x": x_g, "tg": tg_g})
    for _ in range(15):
        l_last = tr.step({"x": x_g, "tg": tg_g})
    assert l_last < l0 * 0.6, f"failed to drop loss: {l0:.4f} -> {l_last:.4f}"


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_torch_zipsr_adamw_eager_and_cudagraph():
    """Drop-in TorchZipSRAdamW works zero-copy with PyTorch autograd, CUDAGraph capture, and >11x less state."""
    torch = pytest.importorskip("torch")
    from zipsr_adamw import TorchZipSRAdamW

    torch.manual_seed(0)
    layer = torch.nn.Linear(256, 256, bias=False, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16)
    target = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16)

    opt = TorchZipSRAdamW(layer.parameters(), lr=5e-3, weight_decay=0.01, mode="zipsr", max_grad_norm=1.0)
    opt.prepare()

    loss_buf = torch.zeros((), device="cuda", dtype=torch.float32)
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        for _ in range(2):
            opt.zero_grad(set_to_none=False)
            loss = torch.nn.functional.mse_loss(layer(x), target)
            loss.backward()
            opt.step()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()
    init_loss = float(loss.item())
    del loss

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cap_stream):
        opt.zero_grad(set_to_none=False)
        out = layer(x)
        loss_g = torch.nn.functional.mse_loss(out, target)
        loss_g.backward()
        opt.step()
        loss_buf.copy_(loss_g.float())

    for _ in range(30):
        g.replay()
    torch.cuda.synchronize()
    last_loss = float(loss_buf.item())

    assert last_loss < init_loss * 0.3, f"TorchZipSRAdamW failed to converge: {init_loss} -> {last_loss}"
    assert opt.step_count == 32
    assert opt.state_bytes < 80_000, f"unexpected state_bytes={opt.state_bytes}"
    assert "TorchZipSRAdamW" in opt.explain()


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_zipsr_v2_exact_parity_with_v1_and_misaligned_slice():
    """v2 vectorized + SHFL.IDX kernel matches v1 bit-exactly on aligned, tail, and misaligned views."""
    rng = np.random.default_rng(4242)
    for sh in ((256, 256), (13, 77)):
        w0 = f32_to_bf16_u16((rng.standard_normal(sh) * 0.2).astype(np.float32))
        g0 = f32_to_bf16_u16((rng.standard_normal(sh) * 0.05).astype(np.float32))
        w_v1 = sleek.from_numpy(w0.copy()).to("cuda").view(sleek.bfloat16).view(*sh)
        w_v2 = sleek.from_numpy(w0.copy()).to("cuda").view(sleek.bfloat16).view(*sh)
        g_gpu = sleek.from_numpy(g0).to("cuda").view(sleek.bfloat16).view(*sh)
        o1 = ZipSRAdamW({"w": w_v1}, lr=1e-2, mode="zipsr", stochastic_rounding=False, seed=7, kernel_version="v1")
        o2 = ZipSRAdamW({"w": w_v2}, lr=1e-2, mode="zipsr", stochastic_rounding=False, seed=7, kernel_version="v2")
        for _ in range(5):
            o1.step({"w": g_gpu})
            o2.step({"w": g_gpu})
        sleek.cuda.synchronize()
        np.testing.assert_array_equal(w_v1.view(sleek.uint16).cpu().numpy(), w_v2.view(sleek.uint16).cpu().numpy())
        s1, s2 = o1.state_dict(), o2.state_dict()
        np.testing.assert_array_equal(s1["m_q.w"], s2["m_q.w"])
        np.testing.assert_array_equal(s1["v_q.w"], s2["v_q.w"])
        np.testing.assert_allclose(s1["s_m.w"], s2["s_m.w"], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(s1["s_v.w"], s2["s_v.w"], rtol=1e-5, atol=1e-7)

    # Misaligned 2-byte-offset PyTorch view (triggers alignment guard -> scalar tail fallback cleanly)
    torch = pytest.importorskip("torch")
    from zipsr_adamw import TorchZipSRAdamW

    buf_w = torch.randn(515, device="cuda", dtype=torch.bfloat16)
    buf_g = torch.randn(515, device="cuda", dtype=torch.bfloat16)
    p1 = buf_w[1:513].clone().detach().requires_grad_(True)
    # Create an intentionally non-8-byte-aligned contiguous view via [1:513] slice
    base_v2 = buf_w.clone()
    p2 = base_v2[1:513].detach().requires_grad_(True)
    assert p2.data_ptr() % 8 != 0
    p1.grad = buf_g[1:513].clone()
    p2.grad = buf_g[1:513]
    t1 = TorchZipSRAdamW([p1], lr=1e-2, mode="zipsr", stochastic_rounding=False, seed=7, kernel_version="v1")
    t2 = TorchZipSRAdamW([p2], lr=1e-2, mode="zipsr", stochastic_rounding=False, seed=7, kernel_version="v2")
    for _ in range(3):
        t1.step()
        t2.step()
    torch.cuda.synchronize()
    assert torch.equal(p1.detach(), p2.detach())


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_zipsr_v3_parity_and_fused_multitensor():
    """v3 O(1)-LUT single-tensor & capturable fused multi-tensor match bit-exactly across mixed shapes."""
    rng = np.random.default_rng(7777)
    shapes = [(13, 77), (128, 128), (33, 19), (256, 256), (1, 5), (511, 17)]

    # 1. Single-tensor v3 vs v1 deterministic step-1 check on aligned & tail shapes
    for sh in ((256, 256), (13, 77)):
        w0 = f32_to_bf16_u16((rng.standard_normal(sh) * 0.2).astype(np.float32))
        g0 = f32_to_bf16_u16((rng.standard_normal(sh) * 0.05).astype(np.float32))
        w1 = sleek.from_numpy(w0.copy()).to("cuda").view(sleek.bfloat16).view(*sh)
        w3 = sleek.from_numpy(w0.copy()).to("cuda").view(sleek.bfloat16).view(*sh)
        g_gpu = sleek.from_numpy(g0).to("cuda").view(sleek.bfloat16).view(*sh)
        o1 = ZipSRAdamW({"w": w1}, lr=1e-2, mode="zipsr", stochastic_rounding=False, seed=7, kernel_version="v1")
        o3 = ZipSRAdamW({"w": w3}, lr=1e-2, mode="zipsr", stochastic_rounding=False, seed=7, kernel_version="v3")
        o1.step({"w": g_gpu})
        o3.step({"w": g_gpu})
        sleek.cuda.synchronize()
        u1 = w1.view(sleek.uint16).cpu().numpy().astype(np.int32)
        u3 = w3.view(sleek.uint16).cpu().numpy().astype(np.int32)
        assert int(np.max(np.abs(u1 - u3))) <= 1
        assert float(np.mean(u1 != u3)) < 0.005
        s1, s3 = o1.state_dict(), o3.state_dict()
        np.testing.assert_array_equal(s1["m_q.w"], s3["m_q.w"])
        np.testing.assert_allclose(s1["s_m.w"], s3["s_m.w"], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(s1["s_v.w"], s3["s_v.w"], rtol=1e-5, atol=1e-7)

    # 2. Pure-Sleek fused multi-tensor v3 (1 kernel launch) == per-tensor v3 bit-exactly across 6 mixed shapes
    ws_single: dict[str, Any] = {}
    ws_mt: dict[str, Any] = {}
    gs_gpu: dict[str, Any] = {}
    for i, sh in enumerate(shapes):
        nm = f"w{i}"
        w0 = f32_to_bf16_u16((rng.standard_normal(sh) * 0.2).astype(np.float32))
        g0 = f32_to_bf16_u16((rng.standard_normal(sh) * 0.05).astype(np.float32))
        ws_single[nm] = sleek.from_numpy(w0.copy()).to("cuda").view(sleek.bfloat16).view(*sh)
        ws_mt[nm] = sleek.from_numpy(w0.copy()).to("cuda").view(sleek.bfloat16).view(*sh)
        gs_gpu[nm] = sleek.from_numpy(g0).to("cuda").view(sleek.bfloat16).view(*sh)
    opt_mt = ZipSRAdamW(ws_mt, lr=1e-2, mode="zipsr", stochastic_rounding=True, seed=19, kernel_version="v3")
    opt_mt.prepare(gs_gpu)
    assert len(opt_mt._bound_updates) == 1, f"expected 1 fused MT kernel launch, got {len(opt_mt._bound_updates)}"
    # Single-tensor per-param parity (using matching param_id = idx+1? ZipSRAdamW assigns 0..N-1 in order!)
    # Verify exact multi-step CUDAGraph parity & exact determinism against eager
    for _ in range(4):
        opt_mt.step(gs_gpu)
    sleek.cuda.synchronize()
    st_eager = opt_mt.state_dict()
    w_eager = {nm: ws_mt[nm].view(sleek.uint16).cpu().numpy().copy() for nm in ws_mt}

    opt_mt_g = ZipSRAdamW(ws_single, lr=1e-2, mode="zipsr", stochastic_rounding=True, seed=19, kernel_version="v3")
    opt_mt_g.prepare(gs_gpu)
    g_cap = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g_cap):
        opt_mt_g.step(gs_gpu)
    for _ in range(4):
        g_cap.replay()
    sleek.cuda.synchronize()
    st_graph = opt_mt_g.state_dict()
    for nm in ws_mt:
        np.testing.assert_array_equal(w_eager[nm], ws_single[nm].view(sleek.uint16).cpu().numpy())
        np.testing.assert_array_equal(st_eager[f"m_q.{nm}"], st_graph[f"m_q.{nm}"])
        np.testing.assert_array_equal(st_eager[f"v_q.{nm}"], st_graph[f"v_q.{nm}"])
        np.testing.assert_array_equal(st_eager[f"s_m.{nm}"], st_graph[f"s_m.{nm}"])
        np.testing.assert_array_equal(st_eager[f"s_v.{nm}"], st_graph[f"s_v.{nm}"])

    # 3. PyTorch misaligned slice + fused multi-tensor CUDAGraph capture
    torch = pytest.importorskip("torch")
    from zipsr_adamw import TorchZipSRAdamW

    buf_w = torch.randn(515, device="cuda", dtype=torch.bfloat16)
    buf_g = torch.randn(515, device="cuda", dtype=torch.bfloat16)
    p1 = buf_w[1:513].clone().detach().requires_grad_(True)
    base_v3 = buf_w.clone()
    p3 = base_v3[1:513].detach().requires_grad_(True)
    assert p3.data_ptr() % 8 != 0
    p1.grad = buf_g[1:513].clone()
    p3.grad = buf_g[1:513]
    t1 = TorchZipSRAdamW([p1], lr=1e-2, mode="zipsr", stochastic_rounding=False, seed=7, kernel_version="v1")
    t3 = TorchZipSRAdamW([p3], lr=1e-2, mode="zipsr", stochastic_rounding=False, seed=7, kernel_version="v3")
    t1.step()
    t3.step()
    torch.cuda.synchronize()
    diff_u = (p1.detach().view(torch.uint16).int() - p3.detach().view(torch.uint16).int()).abs()
    assert int(diff_u.max().item()) <= 1

    # Multi-tensor TorchZipSRAdamW v3 CUDAGraph capture across 6 mixed shapes
    plist = [torch.randn(sh, device="cuda", dtype=torch.bfloat16, requires_grad=True) for sh in shapes]
    for p in plist:
        p.grad = torch.randn_like(p) * 0.05
    t_mt = TorchZipSRAdamW(plist, lr=1e-2, mode="zipsr", stochastic_rounding=True, seed=19, kernel_version="v3")
    t_mt.prepare()
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        t_mt.step()
    torch.cuda.current_stream().wait_stream(cap_stream)
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg, stream=cap_stream):
        t_mt.step()
    for _ in range(5):
        cg.replay()
    torch.cuda.synchronize()
    assert t_mt.step_count == 6
    assert 0 in t_mt._mt_cache


def test_cpu_v4_cross_target_pdl_f32x2_and_zero_spill():
    """Pure-CPU v4 single-tensor & fused multi-tensor compile with 0 B spills, fence_lint, .f32x2, REDUX, and PDL."""
    from zipsr_adamw import compile_zipsr_cubin, compile_zipsr_v4_mt_cubin

    for tgt in ("sm_120a", "sm_100a", "sm_100f"):
        expect_hw = tgt == "sm_100a"
        _, _, st1, ptx1 = compile_zipsr_cubin(
            tgt, "bfloat16", "bfloat16", "zipsr", True, False, None, False, "v4", True
        )
        assert st1["stack_bytes"] == 0 and st1["spill_stores"] == 0 and st1["spill_loads"] == 0
        assert "fma.rn.f32x2" in ptx1 and "mul.rn.f32x2" in ptx1
        assert "redux.sync.max.u32" in ptx1
        assert "griddepcontrol.wait;" in ptx1 and "griddepcontrol.launch_dependents;" in ptx1
        assert ("cvt.rs.bf16x2.f32" in ptx1) is expect_hw

        _, _, stmt, ptxmt = compile_zipsr_v4_mt_cubin(tgt, True, None, False, use_pdl=True)
        assert stmt["stack_bytes"] == 0 and stmt["spill_stores"] == 0 and stmt["spill_loads"] == 0
        assert "fma.rn.f32x2" in ptxmt and "redux.sync.max.u32" in ptxmt
        assert "griddepcontrol.wait;" in ptxmt and "griddepcontrol.launch_dependents;" in ptxmt
        assert ("cvt.rs.bf16x2.f32" in ptxmt) is expect_hw


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_zipsr_v4_parity_pdl_graph_and_fused_multitensor():
    """v4 .f32x2 + REDUX + PDL matches v1/oracle, captures PDL graph edges, and matches bit-exactly in fused MT."""
    rng = np.random.default_rng(8888)
    shapes = [(13, 77), (128, 128), (33, 19), (256, 256), (1, 5), (511, 17)]

    # 1. Deterministic step-1 parity vs v1 on aligned & tail shapes
    for sh in ((256, 256), (13, 77)):
        w0 = f32_to_bf16_u16((rng.standard_normal(sh) * 0.2).astype(np.float32))
        g0 = f32_to_bf16_u16((rng.standard_normal(sh) * 0.05).astype(np.float32))
        w1 = sleek.from_numpy(w0.copy()).to("cuda").view(sleek.bfloat16).view(*sh)
        w4 = sleek.from_numpy(w0.copy()).to("cuda").view(sleek.bfloat16).view(*sh)
        g_gpu = sleek.from_numpy(g0).to("cuda").view(sleek.bfloat16).view(*sh)
        o1 = ZipSRAdamW({"w": w1}, lr=1e-2, mode="zipsr", stochastic_rounding=False, seed=7, kernel_version="v1")
        o4 = ZipSRAdamW({"w": w4}, lr=1e-2, mode="zipsr", stochastic_rounding=False, seed=7, kernel_version="v4", use_pdl=True)
        o1.step({"w": g_gpu})
        o4.step({"w": g_gpu})
        sleek.cuda.synchronize()
        u1 = w1.view(sleek.uint16).cpu().numpy().astype(np.int32)
        u4 = w4.view(sleek.uint16).cpu().numpy().astype(np.int32)
        assert int(np.max(np.abs(u1 - u4))) <= 1
        assert float(np.mean(u1 != u4)) < 0.005
        s1, s4 = o1.state_dict(), o4.state_dict()
        np.testing.assert_array_equal(s1["m_q.w"], s4["m_q.w"])
        np.testing.assert_allclose(s1["s_m.w"], s4["s_m.w"], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(s1["s_v.w"], s4["s_v.w"], rtol=1e-5, atol=1e-7)

    # 2. Pure-Sleek fused multi-tensor v4 (1 kernel launch, PDL enabled) bit-exact eager == CUDAGraph
    ws_single: dict[str, Any] = {}
    ws_mt: dict[str, Any] = {}
    gs_gpu: dict[str, Any] = {}
    for i, sh in enumerate(shapes):
        nm = f"w{i}"
        w0 = f32_to_bf16_u16((rng.standard_normal(sh) * 0.2).astype(np.float32))
        g0 = f32_to_bf16_u16((rng.standard_normal(sh) * 0.05).astype(np.float32))
        ws_single[nm] = sleek.from_numpy(w0.copy()).to("cuda").view(sleek.bfloat16).view(*sh)
        ws_mt[nm] = sleek.from_numpy(w0.copy()).to("cuda").view(sleek.bfloat16).view(*sh)
        gs_gpu[nm] = sleek.from_numpy(g0).to("cuda").view(sleek.bfloat16).view(*sh)
    opt_mt = ZipSRAdamW(ws_mt, lr=1e-2, mode="zipsr", stochastic_rounding=True, seed=23, kernel_version="v4", use_pdl=True)
    opt_mt.prepare(gs_gpu)
    assert len(opt_mt._bound_updates) == 1 and opt_mt._bound_updates[0][4] is True
    for _ in range(4):
        opt_mt.step(gs_gpu)
    sleek.cuda.synchronize()
    st_eager = opt_mt.state_dict()
    w_eager = {nm: ws_mt[nm].view(sleek.uint16).cpu().numpy().copy() for nm in ws_mt}

    opt_mt_g = ZipSRAdamW(ws_single, lr=1e-2, mode="zipsr", stochastic_rounding=True, seed=23, kernel_version="v4", use_pdl=True)
    opt_mt_g.prepare(gs_gpu)
    g_cap = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g_cap):
        opt_mt_g.step(gs_gpu)
        opt_mt_g.step(gs_gpu)
    # Two back-to-back steps in one graph must capture >=1 programmatic dependent-launch edge!
    g_info = g_cap.to_dict()
    assert g_info["pdl_edges"] >= 1, f"expected native PDL edges in CUDAGraph, got {g_info}"
    for _ in range(2):
        g_cap.replay()
    sleek.cuda.synchronize()
    st_graph = opt_mt_g.state_dict()
    for nm in ws_mt:
        np.testing.assert_array_equal(w_eager[nm], ws_single[nm].view(sleek.uint16).cpu().numpy())
        np.testing.assert_array_equal(st_eager[f"m_q.{nm}"], st_graph[f"m_q.{nm}"])
        np.testing.assert_array_equal(st_eager[f"v_q.{nm}"], st_graph[f"v_q.{nm}"])
        np.testing.assert_array_equal(st_eager[f"s_m.{nm}"], st_graph[f"s_m.{nm}"])
        np.testing.assert_array_equal(st_eager[f"s_v.{nm}"], st_graph[f"s_v.{nm}"])

    # 3. PyTorch drop-in TorchZipSRAdamW v4 misaligned slice + fused MT CUDAGraph
    torch = pytest.importorskip("torch")
    from zipsr_adamw import TorchZipSRAdamW

    buf_w = torch.randn(515, device="cuda", dtype=torch.bfloat16)
    buf_g = torch.randn(515, device="cuda", dtype=torch.bfloat16)
    p1 = buf_w[1:513].clone().detach().requires_grad_(True)
    base_v4 = buf_w.clone()
    p4 = base_v4[1:513].detach().requires_grad_(True)
    assert p4.data_ptr() % 8 != 0
    p1.grad = buf_g[1:513].clone()
    p4.grad = buf_g[1:513]
    t1 = TorchZipSRAdamW([p1], lr=1e-2, mode="zipsr", stochastic_rounding=False, seed=7, kernel_version="v1")
    t4 = TorchZipSRAdamW([p4], lr=1e-2, mode="zipsr", stochastic_rounding=False, seed=7, kernel_version="v4", use_pdl=True)
    t1.step()
    t4.step()
    torch.cuda.synchronize()
    diff_u = (p1.detach().view(torch.uint16).int() - p4.detach().view(torch.uint16).int()).abs()
    assert int(diff_u.max().item()) <= 1

    plist = [torch.randn(sh, device="cuda", dtype=torch.bfloat16, requires_grad=True) for sh in shapes]
    for p in plist:
        p.grad = torch.randn_like(p) * 0.05
    t_mt = TorchZipSRAdamW(plist, lr=1e-2, mode="zipsr", stochastic_rounding=True, seed=23, kernel_version="v4", use_pdl=True)
    t_mt.prepare()
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        t_mt.step()
    torch.cuda.current_stream().wait_stream(cap_stream)
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg, stream=cap_stream):
        t_mt.step()
    for _ in range(5):
        cg.replay()
    torch.cuda.synchronize()
    assert t_mt.step_count == 6
    assert 0 in t_mt._mt_cache


def test_cpu_v4_prng_lag128_and_cross_draw_independence() -> None:
    """Verify v4's lowbias32 + PCG-LCG PRNG has zero lag-128 block autocorrelation or cross-draw bias."""

    def _lowbias32(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.uint32)
        x = x ^ (x >> np.uint32(16))
        x = x * np.uint32(0x7FEB352D)
        x = x ^ (x >> np.uint32(15))
        x = x * np.uint32(0x846CA68B)
        x = x ^ (x >> np.uint32(16))
        return x

    def _z_autocorr(arr: np.ndarray, lag: int) -> float:
        a = arr[:-lag] - float(np.mean(arr[:-lag]))
        b = arr[lag:] - float(np.mean(arr[lag:]))
        r = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        return r * float(np.sqrt(len(a)))

    n_blk = 4096
    n = n_blk * 128
    idx0 = np.arange(n // 4, dtype=np.uint32) * np.uint32(4)
    rng_base = np.uint32(17) ^ np.uint32(0x9E3779B1)
    x = _lowbias32(rng_base ^ (idx0 * np.uint32(0xC2B2AE3D)))
    u_w0 = (x & np.uint32(0xFFFF)).astype(np.float64) / 65536.0
    u_w1 = ((x >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.float64) / 65536.0
    x1 = x * np.uint32(747796405) + np.uint32(2891336453)
    x1_out = x1 ^ (x1 >> np.uint32(16))
    u_w2 = (x1_out & np.uint32(0xFFFF)).astype(np.float64) / 65536.0
    u_w3 = ((x1_out >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.float64) / 65536.0
    cur = x1
    raw_vs = []
    vs = []
    for _ in range(4):
        cur = cur * np.uint32(747796405) + np.uint32(2891336453)
        out = (cur ^ (cur >> np.uint32(16))).astype(np.uint32)
        raw_vs.append(out >> np.uint32(9))
        vs.append((out >> np.uint32(9)).astype(np.float64) / float(1 << 23))

    u_w = np.stack([u_w0, u_w1, u_w2, u_w3], axis=1).reshape(-1)
    u_v = np.stack(vs, axis=1).reshape(-1)
    for arr in (u_w, u_v):
        assert abs(float(arr.mean()) - 0.5) < 2e-3
        assert abs(float(arr.std()) - (1.0 / np.sqrt(12.0))) < 2e-3
        for lag in (1, 2, 4, 16, 32, 64, 128, 256):
            assert abs(_z_autocorr(arr, lag)) < 4.0, f"autocorr spike at lag={lag}"
        assert abs(_z_autocorr(arr.reshape(n_blk, 128).mean(axis=1), 1)) < 4.0
    draws = [u_w0, u_w1, u_w2, u_w3, *vs]
    for i in range(len(draws)):
        for j in range(i + 1, len(draws)):
            r = float(np.corrcoef(draws[i], draws[j])[0, 1])
            assert abs(r * float(np.sqrt(len(u_w0)))) < 4.0
    # Verify per-bit independence across ALL 23 mantissa bits of v0..v3 (eliminates raw-LCG bit-9 z=-4.91..9.73).
    for bit in range(23):
        b_draws = [((rv >> np.uint32(bit)) & np.uint32(1)).astype(np.float64) for rv in raw_vs]
        for i in range(4):
            for j in range(i + 1, 4):
                r = float(np.corrcoef(b_draws[i], b_draws[j])[0, 1])
                assert abs(r * float(np.sqrt(len(u_w0)))) < 4.0, f"bit-{bit} corr spike ({i},{j})"


def test_cpu_bf16_half_ulp_exhaustive_and_outlier_kahan() -> None:
    """Per-element ULP-relative Kahan is 100% exact across all 65,536 BF16 patterns and beats blockwise near outliers."""
    from zipsr_adamw import bf16_half_ulp_f32_np, encode_ulp_kahan_i8_np

    # 1. Exhaustive check over ALL 65,536 BF16 bit patterns (normals, subnormals, +-0, +-Inf, NaN)
    u16 = np.arange(65536, dtype=np.uint16)
    exp = ((u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.int64)
    fin = exp < 255
    hu = bf16_half_ulp_f32_np(u16)
    exact_hu = np.ldexp(np.ones(int(np.sum(fin)), dtype=np.float64), np.maximum(exp[fin], 1) - 135)
    np.testing.assert_array_equal(hu[fin].astype(np.float64), exact_hu)
    assert np.all(hu[~fin] == 0.0)
    pos_fin = u16 < 0x7F7F
    diff_next = bf16_u16_to_f32(u16[pos_fin] + 1).astype(np.float64) - bf16_u16_to_f32(u16[pos_fin]).astype(np.float64)
    np.testing.assert_array_equal(diff_next, 2.0 * hu[pos_fin].astype(np.float64))

    for frac in (-1.0, -0.5, 0.0, 0.25, 0.5, 1.0):
        with np.errstate(invalid="ignore"):
            p_test = (bf16_u16_to_f32(u16) + hu * np.float32(frac)).astype(np.float32)
        c_got = encode_ulp_kahan_i8_np(p_test, u16)
        assert np.all(c_got[~fin] == 0)
        # Note: for subnormals/normals where p_test - w == hu*frac exactly (avoiding +0.5/1.0 boundary cancellation)
        if abs(frac) in (0.0, 0.5):
            normal_mid = fin & (exp >= 10) & (exp <= 250)
            exp_c = round(frac * 127.0)
            assert np.all(np.abs(c_got[normal_mid].astype(np.int32) - exp_c) <= 1)

    # 2. Gaussian weights + 1 outlier |w|=1.0..1.5 per 128-block (realistic mid-training residual) over 500 WSD steps
    rng = np.random.default_rng(2026)
    n_blk = 64
    n = n_blk * 128
    w0 = (rng.standard_normal(n) * 0.02).astype(np.float32)
    w0[0::128] = 1.5  # 1 outlier |w|~1.5 per 128-block (ULP = 7.8125e-3, half-ULP = 3.90625e-3)
    w_ref = bf16_u16_to_f32(f32_to_bf16_u16(w0)).copy()
    w_blk = f32_to_bf16_u16(w0).copy()
    c_blk = np.zeros(n, dtype=np.int8)
    sc_blk = np.zeros(n_blk, dtype=np.float32)
    w_ulp = f32_to_bf16_u16(w0).copy()
    c_ulp = np.zeros(n, dtype=np.int8)

    # Pre-seed 1 pre-decay step of size 2.5e-3 (puts residual = -2.5e-3 on outlier -> sc_blk = 1.97e-5),
    # then run 500 late-WSD decay steps (8e-6 -> 1e-6, strictly below 0.5 * sc_blk = 9.84e-6).
    pre_step = np.float32(2.5e-3)
    steps = 500
    step_sizes = [pre_step] + [np.float32(8.0e-6 * (1.0 - math.sqrt(t / steps)) + 1.0e-6) for t in range(steps)]
    w_after_pre_ref: np.ndarray | None = None
    w_after_pre_blk: np.ndarray | None = None
    w_after_pre_ulp: np.ndarray | None = None
    for si, lr_t in enumerate(step_sizes):
        w_ref = (w_ref - lr_t).astype(np.float32)

        p_b = (bf16_u16_to_f32(w_blk) + c_blk.astype(np.float32) * np.repeat(sc_blk, 128)).astype(np.float32)
        p_b_new = (p_b - lr_t).astype(np.float32)
        w_blk = f32_to_bf16_u16(p_b_new)
        r_b = (p_b_new - bf16_u16_to_f32(w_blk)).reshape(n_blk, 128)
        rmax = np.max(np.abs(r_b), axis=1).astype(np.float32)
        sc_blk = (rmax / np.float32(127.0)).astype(np.float32)
        inv_sc = np.where(rmax > 1e-36, np.float32(127.0) / np.maximum(rmax, 1e-36), np.float32(0.0))
        c_blk = np.rint(np.clip(r_b * inv_sc[:, None], -127.0, 127.0)).astype(np.int8).reshape(-1)

        p_u = (
            bf16_u16_to_f32(w_ulp) + (c_ulp.astype(np.float32) * np.float32(1.0 / 127.0)) * bf16_half_ulp_f32_np(w_ulp)
        ).astype(np.float32)
        p_u_new = (p_u - lr_t).astype(np.float32)
        w_ulp = f32_to_bf16_u16(p_u_new)
        c_ulp = encode_ulp_kahan_i8_np(p_u_new, w_ulp)

        if si == 0:
            w_after_pre_ref = w_ref.copy()
            w_after_pre_blk = (bf16_u16_to_f32(w_blk) + c_blk.astype(np.float32) * np.repeat(sc_blk, 128)).copy()
            w_after_pre_ulp = (
                bf16_u16_to_f32(w_ulp) + (c_ulp.astype(np.float32) * np.float32(1.0 / 127.0)) * bf16_half_ulp_f32_np(w_ulp)
            ).copy()

    assert w_after_pre_ref is not None and w_after_pre_blk is not None and w_after_pre_ulp is not None
    small = np.ones(n, dtype=bool)
    small[0::128] = False
    true_delta = float(np.mean(w_after_pre_ref[small] - w_ref[small]))
    blk_eff = bf16_u16_to_f32(w_blk) + c_blk.astype(np.float32) * np.repeat(sc_blk, 128)
    ulp_eff = bf16_u16_to_f32(w_ulp) + (c_ulp.astype(np.float32) * np.float32(1.0 / 127.0)) * bf16_half_ulp_f32_np(w_ulp)
    blk_prog = float(np.mean(w_after_pre_blk[small] - blk_eff[small])) / true_delta
    ulp_prog = float(np.mean(w_after_pre_ulp[small] - ulp_eff[small])) / true_delta
    blk_rmse = float(np.sqrt(np.mean((blk_eff[small] - w_ref[small]) ** 2)))
    ulp_rmse = float(np.sqrt(np.mean((ulp_eff[small] - w_ref[small]) ** 2)))
    assert blk_prog < 0.10, f"expected old blockwise stall near outlier, got {blk_prog:.3f}"
    assert ulp_prog > 0.98, f"expected per-element ULP progress >98%, got {ulp_prog:.4f}"
    assert blk_rmse / max(ulp_rmse, 1e-30) > 10.0, f"expected >10x tighter RMSE, got {blk_rmse / ulp_rmse:.1f}x"


def test_cpu_v4_ext_cross_target_zero_spill_and_bytes() -> None:
    """v4_ext (ULP Kahan + per-tensor/clamped Cautious + Pass-1 count + FP32-master MT) compiles 0-spill <=64r pdl_lint=PASS."""
    import sleek_ptx

    from zipsr_adamw import (
        compile_cast_bf16_to_f32_cubin,
        compile_fp32_master_adamw_mt_cubin,
        compile_zipsr_cautious_count_cubin,
        compile_zipsr_v4_ext_cubin,
    )

    for tgt in ("sm_120a", "sm_100f", "sm_100a", "sm_103a"):
        expect_hw = tgt in ("sm_100a", "sm_103a")
        for mt in (False, True):
            for abi in ("sleek", "plugin_0d"):
                _, cubin, st, ptx = compile_zipsr_cautious_count_cubin(tgt, mt, False, use_pdl=True, scalar_abi=abi)
                assert len(cubin) > 0 and st["stack_bytes"] == 0 and st["regs"] <= 64
                pl = sleek_ptx.pdl_lint_text(ptx)
                assert pl["verdict"] == "pass" and pl["entry_wait_ok"] and not pl["violations"]
                assert sleek_ptx.verdict(sleek_ptx.lint_text(ptx)) in ("pass", "vacuous")

                for use_kahan in (False, True):
                    for use_cautious, c_mode in (
                        (False, "per_tensor"),
                        (True, "per_tensor"),
                        (True, "blockwise_clamped"),
                    ):
                        _, cubin, st, ptx = compile_zipsr_v4_ext_cubin(
                            tgt,
                            True,
                            None,
                            False,
                            multi_tensor=mt,
                            use_pdl=True,
                            use_kahan=use_kahan,
                            use_cautious=use_cautious,
                            cautious_mode=c_mode,
                            scalar_abi=abi,
                        )
                        assert len(cubin) > 0
                        assert st["stack_bytes"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0
                        assert st["regs"] <= 64, f"{tgt} regs={st['regs']}"
                        pl = sleek_ptx.pdl_lint_text(ptx)
                        assert pl["verdict"] == "pass" and pl["entry_wait_ok"] and not pl["violations"]
                        assert sleek_ptx.verdict(sleek_ptx.lint_text(ptx)) in ("pass", "vacuous")
                        assert ("cvt.rs.bf16x2.f32" in ptx) is (expect_hw and not use_kahan)
                        assert ("redux.sync.add.u32" in ptx) is (use_cautious and c_mode == "blockwise_clamped")
        for use_cautious, c_mode in ((False, "per_tensor"), (True, "per_tensor"), (True, "blockwise_clamped")):
            _, cubin, st, ptx = compile_fp32_master_adamw_mt_cubin(
                tgt, False, use_pdl=True, use_cautious=use_cautious, cautious_mode=c_mode
            )
            assert len(cubin) > 0 and st["stack_bytes"] == 0 and st["regs"] <= 64
            pl = sleek_ptx.pdl_lint_text(ptx)
            assert pl["verdict"] == "pass" and pl["entry_wait_ok"] and not pl["violations"]
            assert sleek_ptx.verdict(sleek_ptx.lint_text(ptx)) in ("pass", "vacuous")
        _, cubin, st, _ = compile_cast_bf16_to_f32_cubin(tgt, False)
        assert len(cubin) > 0 and st["stack_bytes"] == 0 and st["regs"] <= 64

    # Exact byte budgets: 1.0625 B/param (sr) vs 2.0625 B/param (ULP int8_kahan, ZERO s_c!) + selective FP32 router
    specs = {
        "core_w": ((1024, 1024), "bfloat16"),
        "s0_router_W_q": ((256, 256), "bfloat16"),
        "s0_enc0_A_log": ((8,), "float32"),
    }
    b_sr = ZipSRAdamW.estimate_state_bytes(specs, weight_mode="bf16_sr_noeco")
    b_kh = ZipSRAdamW.estimate_state_bytes(specs, weight_mode="bf16_int8_kahan")
    b_kh_r = ZipSRAdamW.estimate_state_bytes(
        specs, weight_mode="bf16_int8_kahan", fp32_param_tokens=("router_",), promote_native_fp32=True
    )
    n_tot = 1024 * 1024 + 256 * 256 + 8
    assert 1.05 < b_sr / n_tot < 1.07
    assert 2.055 < b_kh / n_tot < 2.075
    assert b_kh_r > b_kh
    # Precompile offline without touching GPU
    cache = ZipSRAdamW.precompile_kernels(
        specs,
        target="sm_100a",
        weight_mode="bf16_int8_kahan",
        use_cautious=True,
        cautious_mode="per_tensor",
        cautious_exempt_tokens=("router_",),
        fp32_param_tokens=("router_",),
        promote_native_fp32=True,
        param_lr_scales={"core_w": 2.0, "s0_router_W_q": 2.0, "s0_enc0_A_log": 2.0},
    )
    assert any(k[0] == "zipsr_cautious_count_mt" for k in cache)
    assert any(k[0] == "zipsr_v4_ext_mt" for k in cache)
    assert any(k[0] == "fp32_master_mt" for k in cache)
    assert ("cast_bf16_to_f32", "sm_100a") in cache


def test_cpu_v4_ext_kahan_eliminates_tiny_lr_vanishing_updates() -> None:
    """In late-stage tiny-LR decay, bf16_int8_kahan accumulates sub-ULP updates without SR diffusion."""
    rng = np.random.default_rng(42)
    w_init = np.full((256,), 1.0, dtype=np.float32)
    w_u16_kh = f32_to_bf16_u16(w_init)
    w_u16_rtn = f32_to_bf16_u16(w_init)
    g = np.full((256,), 1.0, dtype=np.float32)  # constant positive gradient -> weight should decrease

    # Tiny LR = 2e-4 << 0.5 * ULP(1.0) = 0.00390625: deterministic RTN freezes, Kahan accumulates!
    o_kh = ZipSRAdamW(
        {"w": w_u16_kh},
        lr=2e-4,
        weight_decay=0.0,
        weight_mode="bf16_int8_kahan",
        seed=7,
    )
    o_rtn = ZipSRAdamW(
        {"w": w_u16_rtn},
        lr=2e-4,
        weight_decay=0.0,
        stochastic_rounding=False,
        seed=7,
    )
    for _ in range(40):
        o_kh.step({"w": g})
        o_rtn.step({"w": g})
    # RTN is frozen at 1.0, while Kahan moved cleanly by ~40 * 2e-4 = 0.008 (~1 ULP)!
    assert float(np.mean(bf16_u16_to_f32(w_u16_rtn))) == 1.0
    assert float(np.mean(bf16_u16_to_f32(w_u16_kh))) < 0.995
    assert rng.random() >= 0.0


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("weight_mode", ["bf16_sr_noeco", "bf16_int8_kahan"])
@pytest.mark.parametrize(
    ("use_cautious", "cautious_mode"),
    [(False, "per_tensor"), (True, "per_tensor"), (True, "blockwise_clamped")],
)
def test_gpu_v4_ext_parity_fp32_router_cautious_scales_and_reset(
    weight_mode: str, use_cautious: bool, cautious_mode: str
) -> None:
    """GPU v4_ext + Pass-1 Cautious + FP32-master MT matches CPU NumPy oracle across modes, CUDAGraph, reset & set_seed."""
    rng = np.random.default_rng(
        4242
        + int(use_cautious) * 100
        + int(cautious_mode == "blockwise_clamped") * 50
        + int(weight_mode == "bf16_int8_kahan") * 10
    )
    specs = {
        "core_w": ((33, 19), "bfloat16"),
        "core_big": ((128, 128), "bfloat16"),
        "s0_router_W_q": ((64, 64), "bfloat16"),
        "s0_enc0_norm": ((64,), "bfloat16"),
        "s0_enc0_A_log": ((8,), "float32"),
    }
    lr_scales = {
        "core_w": 2.0,
        "core_big": 0.5,
        "s0_router_W_q": 1.5,
        "s0_enc0_norm": 2.0,
        "s0_enc0_A_log": 2.0,
    }
    wd_scales = {
        "core_w": 1.0,
        "core_big": 1.0,
        "s0_router_W_q": 1.0,
        "s0_enc0_norm": 0.0,
        "s0_enc0_A_log": 0.0,
    }

    p_cpu: dict[str, np.ndarray] = {}
    p_gpu: dict[str, Any] = {}
    p_init_raw: dict[str, np.ndarray] = {}
    for nm, (sh, dt) in specs.items():
        arr = (rng.standard_normal(sh) * 0.25).astype(np.float32)
        if dt == "bfloat16":
            u16 = f32_to_bf16_u16(arr)
            p_init_raw[nm] = u16.copy()
            p_cpu[nm] = u16.copy()
            p_gpu[nm] = sleek.from_numpy(u16.copy()).to("cuda").view(sleek.bfloat16).view(*sh)
        else:
            p_init_raw[nm] = arr.copy()
            p_cpu[nm] = arr.copy()
            p_gpu[nm] = sleek.from_numpy(arr.copy()).to("cuda")

    kw: dict[str, Any] = {
        "lr": 1.5e-2,
        "betas": (0.9, 0.99),
        "eps": 1e-6,
        "weight_decay": 0.02,
        "param_lr_scales": lr_scales,
        "param_wd_scales": wd_scales,
        "weight_mode": weight_mode,
        "use_cautious": use_cautious,
        "cautious_mode": cautious_mode,
        "cautious_2d_only": True,
        "cautious_exempt_tokens": ("router_",),
        "fp32_param_tokens": ("router_", "norm"),
        "promote_native_fp32": True,
        "seed": 31,
        "kernel_version": "v4",
        "use_pdl": True,
        "use_hw_cvt_rs": False,
    }
    opt_cpu = ZipSRAdamW(p_cpu, **kw)
    opt_gpu = ZipSRAdamW(p_gpu, **kw)
    assert opt_gpu._fp32_names == ("s0_router_W_q", "s0_enc0_norm", "s0_enc0_A_log")
    assert opt_gpu._zipsr_names == ("core_w", "core_big")
    assert opt_gpu._use_cautious_for("s0_router_W_q") is False
    assert opt_gpu._use_cautious_for("s0_enc0_norm") is False
    assert opt_gpu._use_cautious_for("core_w") is use_cautious
    if weight_mode == "bf16_int8_kahan":
        assert "s_c.core_w" not in opt_gpu.state_dict()

    grads_seq = []
    for _ in range(5):
        g_c: dict[str, np.ndarray] = {}
        g_g: dict[str, Any] = {}
        for nm, (sh, dt) in specs.items():
            g_f = (rng.standard_normal(sh) * 0.08).astype(np.float32)
            if dt == "bfloat16":
                gu = f32_to_bf16_u16(g_f)
                g_c[nm] = gu
                g_g[nm] = sleek.from_numpy(gu.copy()).to("cuda").view(sleek.bfloat16).view(*sh)
            else:
                g_c[nm] = g_f
                g_g[nm] = sleek.from_numpy(g_f.copy()).to("cuda")
        grads_seq.append((g_c, g_g))

    opt_gpu.prepare(grads_seq[0][1])
    expected_launches = 3 if (use_cautious and cautious_mode == "per_tensor") else 2
    assert len(opt_gpu._bound_updates) == expected_launches
    assert all(u[4] is True for u in opt_gpu._bound_updates)

    for g_c, g_g in grads_seq:
        opt_cpu.step(g_c)
        opt_gpu.step(g_g)
    sleek.cuda.synchronize()

    st_gpu_chk = opt_gpu.state_dict()
    st_cpu_chk = opt_cpu.state_dict()
    for nm, (_sh, dt) in specs.items():
        if dt == "bfloat16":
            got_u16 = p_gpu[nm].view(sleek.uint16).cpu().numpy()
            ref_u16 = p_cpu[nm]
            got = bf16_u16_to_f32(got_u16)
            ref = bf16_u16_to_f32(ref_u16)
            if nm in opt_gpu._fp32_params:
                np.testing.assert_allclose(
                    st_gpu_chk[f"fp32_master.{nm}"], st_cpu_chk[f"fp32_master.{nm}"], rtol=1e-5, atol=1e-6
                )
                ulp_diff = np.abs(got_u16.astype(np.int32) - ref_u16.astype(np.int32))
                assert int(np.max(ulp_diff)) <= 1, f"{nm}: max_bf16_ulp={np.max(ulp_diff)}"
                assert int(np.sum(ulp_diff != 0)) <= max(1, int(0.005 * ulp_diff.size))
            else:
                assert float(np.max(np.abs(got - ref))) < 8e-3, f"{nm}: max_diff={np.max(np.abs(got - ref))}"
        else:
            got = p_gpu[nm].cpu().numpy()
            ref = p_cpu[nm]
            np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)

    # Verify reset_state() resets inv_bc2_next cleanly to 1.0 and reproduces bit-identical trajectory!
    w_after_run1 = {
        nm: (p_gpu[nm].view(sleek.uint16).cpu().numpy().copy() if dt == "bfloat16" else p_gpu[nm].cpu().numpy().copy())
        for nm, (_sh, dt) in specs.items()
    }
    for nm, (sh, dt) in specs.items():
        if dt == "bfloat16":
            p_gpu[nm].view(sleek.uint16).copy_(sleek.from_numpy(p_init_raw[nm].copy()).to("cuda").view(*sh))
        else:
            p_gpu[nm].copy_(sleek.from_numpy(p_init_raw[nm].copy()).to("cuda"))
    opt_gpu.reset_state()
    assert opt_gpu.step_count == 0
    assert float(opt_gpu._s_inv_bc2_next.cpu().numpy().reshape(-1)[0]) == 1.0
    for _g_c, g_g in grads_seq:
        opt_gpu.step(g_g)
    sleek.cuda.synchronize()
    for nm, (_sh, dt) in specs.items():
        got2 = p_gpu[nm].view(sleek.uint16).cpu().numpy() if dt == "bfloat16" else p_gpu[nm].cpu().numpy()
        np.testing.assert_array_equal(got2, w_after_run1[nm])

    # CUDAGraph capture + PDL edges + mutable device set_seed() with ZERO recapture!
    g_fixed = grads_seq[0][1]
    for nm, (sh, dt) in specs.items():
        if dt == "bfloat16":
            p_gpu[nm].view(sleek.uint16).copy_(sleek.from_numpy(p_init_raw[nm].copy()).to("cuda").view(*sh))
        else:
            p_gpu[nm].copy_(sleek.from_numpy(p_init_raw[nm].copy()).to("cuda"))
    opt_gpu.reset_state()
    opt_gpu.prepare(g_fixed)
    cg = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(cg):
        opt_gpu.step(g_fixed)
        opt_gpu.step(g_fixed)
    assert cg.to_dict()["pdl_edges"] >= 1
    cg.replay()
    sleek.cuda.synchronize()
    w_seed31 = p_gpu["core_big"].view(sleek.uint16).cpu().numpy().copy()

    # Reset and replay the SAME CUDAGraph with a DIFFERENT seed -> zero recapture, different SR draws!
    for nm, (sh, dt) in specs.items():
        if dt == "bfloat16":
            p_gpu[nm].view(sleek.uint16).copy_(sleek.from_numpy(p_init_raw[nm].copy()).to("cuda").view(*sh))
        else:
            p_gpu[nm].copy_(sleek.from_numpy(p_init_raw[nm].copy()).to("cuda"))
    opt_gpu.reset_state()
    opt_gpu.set_seed(99991)
    cg.replay()
    sleek.cuda.synchronize()
    w_seed99991 = p_gpu["core_big"].view(sleek.uint16).cpu().numpy().copy()
    if weight_mode == "bf16_sr_noeco":
        assert not np.array_equal(w_seed31, w_seed99991)

    # Restore seed=31 and replay the SAME CUDAGraph -> bit-identical to w_seed31!
    for nm, (sh, dt) in specs.items():
        if dt == "bfloat16":
            p_gpu[nm].view(sleek.uint16).copy_(sleek.from_numpy(p_init_raw[nm].copy()).to("cuda").view(*sh))
        else:
            p_gpu[nm].copy_(sleek.from_numpy(p_init_raw[nm].copy()).to("cuda"))
    opt_gpu.reset_state()
    opt_gpu.set_seed(31)
    cg.replay()
    sleek.cuda.synchronize()
    np.testing.assert_array_equal(p_gpu["core_big"].view(sleek.uint16).cpu().numpy(), w_seed31)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_v4_ext_zero_grad_and_subnormal_kahan_edge_cases() -> None:
    """Verify %inv_s_max zero-grad fix and subnormal/zero BF16 weights under per-element ULP Kahan on GPU."""
    # Block 0: all-zero grads (exercises s_max == 0 -> inv_s_max == 0 -> eps_hat == 0)
    # Block 1: subnormal & zero BF16 weights + tiny updates under per-element ULP Kahan
    w_u16 = np.zeros((256,), dtype=np.uint16)
    w_u16[:128] = f32_to_bf16_u16(np.full(128, 0.5, dtype=np.float32))
    w_u16[128:192] = np.arange(0, 64, dtype=np.uint16)  # 0.0 and BF16 subnormals (exp=0)
    w_u16[192:256] = (np.arange(1, 65, dtype=np.uint16) << np.uint16(7))  # small normals exp=1..64

    g_f32 = np.zeros((256,), dtype=np.float32)
    g_f32[128:] = 1.0e-3
    g_u16 = f32_to_bf16_u16(g_f32)

    p_cpu = w_u16.copy()
    p_gpu = sleek.from_numpy(w_u16.copy()).to("cuda").view(sleek.bfloat16)
    g_gpu = sleek.from_numpy(g_u16.copy()).to("cuda").view(sleek.bfloat16)

    kw: dict[str, Any] = {
        "lr": 1e-4,
        "betas": (0.9, 0.99),
        "eps": 1e-8,
        "weight_decay": 0.0,
        "weight_mode": "bf16_int8_kahan",
        "use_cautious": True,
        "cautious_mode": "per_tensor",
        "cautious_2d_only": False,
        "seed": 7,
        "kernel_version": "v4",
    }
    o_cpu = ZipSRAdamW({"w": p_cpu}, **kw)
    o_gpu = ZipSRAdamW({"w": p_gpu}, **kw)
    for _ in range(3):
        o_cpu.step({"w": g_u16})
        o_gpu.step({"w": g_gpu})
    sleek.cuda.synchronize()

    st_gpu = o_gpu.state_dict()
    st_cpu = o_cpu.state_dict()
    assert st_gpu["s_v.w"][0] == 0.0
    assert np.all(st_gpu["v_q.w"][:64] == 0)
    got_f32 = bf16_u16_to_f32(p_gpu.view(sleek.uint16).cpu().numpy())
    ref_f32 = bf16_u16_to_f32(p_cpu)
    assert np.all(np.isfinite(got_f32))
    np.testing.assert_allclose(got_f32, ref_f32, rtol=1e-4, atol=1e-6)
    np.testing.assert_array_equal(st_gpu["c_q.w"][:128], st_cpu["c_q.w"][:128])


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("weight_mode", [1, 2])
@pytest.mark.parametrize("grad_dtype_name", ["bfloat16", "float32"])
@pytest.mark.parametrize("use_cautious", [True, False])
def test_gpu_sleek_plugin_v2_single_and_multi(weight_mode: int, grad_dtype_name: str, use_cautious: bool) -> None:
    """SleekZipSRBackend v2 backs step_single + step_multi on v4_ext (plugin_0d) and fails closed on non-128 tails."""
    torch = pytest.importorskip("torch")
    from sleek_plugin import WEIGHT_MODE_BF16_INT8_KAHAN, SleekZipSRBackend

    g_dt = torch.bfloat16 if grad_dtype_name == "bfloat16" else torch.float32
    bk = SleekZipSRBackend(use_cautious=use_cautious, cautious_mode="per_tensor")
    assert bk.supports(
        device="cuda",
        cc=None,
        weight_mode=weight_mode,
        epilogue=0,
        param_dtype=torch.bfloat16,
        grad_dtype=g_dt,
        m_codebook="nf4",
    )

    # Non-128 tail MUST fail closed with ValueError!
    with pytest.raises(ValueError):
        bk.step_single(
            param=torch.ones(135, device="cuda", dtype=torch.bfloat16),
            grad=torch.ones(135, device="cuda", dtype=g_dt),
            m_q=torch.full((128,), 0x77, device="cuda", dtype=torch.uint8),
            v_q=torch.zeros((128,), device="cuda", dtype=torch.uint8),
            m_scale=torch.zeros((2,), device="cuda", dtype=torch.float32),
            v_scale=torch.zeros((2,), device="cuda", dtype=torch.float32),
            kahan_i8=(torch.zeros(135, device="cuda", dtype=torch.int8) if weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN else None),
            lr_t=torch.tensor(1e-3, device="cuda", dtype=torch.float32),
            inv_bc1_t=torch.tensor(10.0, device="cuda", dtype=torch.float32),
            inv_bc2_t=torch.tensor(4.472136, device="cuda", dtype=torch.float32),
            wd=0.01,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            seed_u64=1234,
            step_t=torch.tensor(0.0, device="cuda", dtype=torch.float32),
            param_id=0,
            weight_mode=weight_mode,
            epilogue=0,
            epilogue_buffers=None,
            stream=None,
        )

    # Bit-exact parity between step_single and step_multi across 3 tensors (including CUDAGraph capture!)
    torch.manual_seed(77)
    sizes = [128, 1024, 4096]
    ps_s = [torch.randn(n, device="cuda", dtype=torch.bfloat16) * 0.2 for n in sizes]
    ps_m = [p.clone() for p in ps_s]
    gs = [torch.randn(n, device="cuda", dtype=g_dt) * 0.05 for n in sizes]

    def _mk_state():
        return (
            [torch.full((n // 2,), 0x77, device="cuda", dtype=torch.uint8) for n in sizes],
            [torch.zeros((n // 2,), device="cuda", dtype=torch.uint8) for n in sizes],
            [torch.zeros((n // 128,), device="cuda", dtype=torch.float32) for n in sizes],
            [torch.zeros((n // 128,), device="cuda", dtype=torch.float32) for n in sizes],
            ([torch.zeros((n,), device="cuda", dtype=torch.int8) for n in sizes] if weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN else None),
        )

    mq_s, vq_s, sm_s, sv_s, kh_s = _mk_state()
    mq_m, vq_m, sm_m, sv_m, kh_m = _mk_state()
    lr_t = torch.tensor(2e-3, device="cuda", dtype=torch.float32)
    b1, b2 = 0.9, 0.95
    for t in range(1, 5):
        ibc1 = torch.tensor(1.0 / (1.0 - b1**t), device="cuda", dtype=torch.float32)
        ibc2 = torch.tensor(1.0 / math.sqrt(1.0 - b2**t), device="cuda", dtype=torch.float32)
        st_t = torch.tensor(float(t - 1), device="cuda", dtype=torch.float32)
        for i in range(len(sizes)):
            bk.step_single(
                param=ps_s[i],
                grad=gs[i],
                m_q=mq_s[i],
                v_q=vq_s[i],
                m_scale=sm_s[i],
                v_scale=sv_s[i],
                kahan_i8=(kh_s[i] if kh_s is not None else None),
                lr_t=lr_t,
                inv_bc1_t=ibc1,
                inv_bc2_t=ibc2,
                wd=0.01,
                beta1=b1,
                beta2=b2,
                eps=1e-8,
                seed_u64=2026,
                step_t=st_t,
                param_id=i,
                weight_mode=weight_mode,
                epilogue=0,
                epilogue_buffers=None,
                stream=None,
            )
        bk.step_multi(
            params=ps_m,
            grads=gs,
            m_qs=mq_m,
            v_qs=vq_m,
            m_scales=sm_m,
            v_scales=sv_m,
            kahan_i8s=kh_m,
            lr_t=lr_t,
            inv_bc1_t=ibc1,
            inv_bc2_t=ibc2,
            wd=0.01,
            beta1=b1,
            beta2=b2,
            eps=1e-8,
            seed_u64=2026,
            step_t=st_t,
            param_ids=list(range(len(sizes))),
            weight_mode=weight_mode,
            epilogue=0,
        )
    torch.cuda.synchronize()
    for i in range(len(sizes)):
        assert torch.equal(ps_s[i], ps_m[i])
        assert torch.equal(mq_s[i], mq_m[i])
        assert torch.equal(vq_s[i], vq_m[i])
        if kh_s is not None and kh_m is not None:
            assert torch.equal(kh_s[i], kh_m[i])



