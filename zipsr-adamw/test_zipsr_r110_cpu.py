# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only unit tests & offline PTX audit for ZipSR-AdamW v4 Round 110 upgrades."""
from __future__ import annotations

import ast
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sleek
import sleek_ptx
from sleek.graph import SymInt
from sleek.graph.sym import GUARD_NE, SymExprCompiler
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from host_polyak_ema import HostPolyakEMA
from zipsr_adamw import (
    ZipSRAdamW,
    compile_fp32_master_adamw_mt_cubin,
    compile_zero_u32_cubin,
    compile_zipsr_v4_ext_mt_cubin,
)

TARGETS_4: tuple[str, ...] = ("sm_120a", "sm_100a", "sm_100f", "sm_103a")


def _find_sleek_ptx_cli() -> list[str]:
    for cand in (
        Path(sys.executable).with_name("sleek-ptx"),
        Path(sys.prefix) / "bin" / "sleek-ptx",
    ):
        if cand.exists():
            return [str(cand)]
    found = shutil.which("sleek-ptx")
    if found:
        return [found]
    return [sys.executable, "-m", "sleek_ptx"]


def test_cpu_vectorized_fp32_master_ptx_audit_all_targets(tmp_path: Path) -> None:
    """Vectorized fp32_master_adamw_mt_ptx compiles <=64r, 0 B stack/spills, pdl_lint=PASS across all 4 targets."""
    caut_configs = (
        (False, "per_tensor"),
        (True, "per_tensor"),
        (True, "blockwise_clamped"),
    )
    required_ptx_tokens = (
        "ld.global.v4.f32",
        "ld.global.v2.u32",
        "st.global.v4.f32",
        "st.global.v2.u32",
        "mul.rn.f32x2",
        "fma.rn.f32x2",
        "cvt.rn.bf16x2.f32",
        "sqrt.rn.f32",
        "div.rn.f32",
        "TAIL_PATH:",
        "griddepcontrol.wait;",
        "griddepcontrol.launch_dependents;",
    )
    ptx_paths: list[str] = []
    for tgt in TARGETS_4:
        for use_caut, c_mode in caut_configs:
            kname, cubin, st, ptx = compile_fp32_master_adamw_mt_cubin(
                tgt,
                allow_spill=False,
                use_pdl=True,
                use_cautious=use_caut,
                cautious_mode=c_mode,
            )
            assert len(cubin) > 0
            assert st["stack_bytes"] == 0, f"{tgt} {kname}: {st}"
            assert st["spill_stores"] == 0 and st["spill_loads"] == 0, f"{tgt} {kname}: {st}"
            assert st["regs"] <= 64, f"{tgt} {kname}: regs={st['regs']}"
            for tok in required_ptx_tokens:
                assert tok in ptx, f"{tgt} {kname}: missing required vectorized PTX instruction {tok!r}"
            pl = sleek_ptx.pdl_lint_text(ptx)
            assert pl["verdict"] == "pass" and pl["entry_wait_ok"] and not pl["violations"], (
                f"{tgt} {kname}: pdl_lint={pl}"
            )
            assert sleek_ptx.verdict(sleek_ptx.lint_text(ptx)) in ("pass", "vacuous")
            ptx_file = tmp_path / f"{tgt}_{kname}.ptx"
            ptx_file.write_text(ptx, encoding="utf-8")
            ptx_paths.append(str(ptx_file))

        zkname, zcubin, zst, zptx = compile_zero_u32_cubin(tgt, use_pdl=True, allow_spill=False)
        assert len(zcubin) > 0 and zst["stack_bytes"] == 0 and zst["regs"] <= 64
        zpl = sleek_ptx.pdl_lint_text(zptx)
        assert zpl["verdict"] == "pass" and zpl["entry_wait_ok"] and not zpl["violations"]
        zfile = tmp_path / f"{tgt}_{zkname}.ptx"
        zfile.write_text(zptx, encoding="utf-8")
        ptx_paths.append(str(zfile))

    res = subprocess.run(
        [
            *_find_sleek_ptx_cli(),
            "check",
            "--max-stack",
            "0",
            "--pdl-entry-wait",
            "--pdl-expected",
            "--strict",
            *ptx_paths,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"sleek-ptx check failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_cpu_explicit_sm100a_hw_rs_overrides_sleek_target_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit target='sm_100a' ignores SLEEK_TARGET=sm_100f and guarantees cvt.rs.bf16x2.f32 (hw_rs=1)."""
    monkeypatch.setenv("SLEEK_TARGET", "sm_100f")

    w_u16 = f32_to_bf16_u16(np.ones((256,), dtype=np.float32))
    opt_a = ZipSRAdamW({"w": w_u16.copy()}, lr=1e-3, target="sm_100a", weight_mode="bf16_sr_noeco")
    assert opt_a.target == "sm_100a"
    assert opt_a.uses_hw_bf16_sr is True

    opt_f = ZipSRAdamW({"w": w_u16.copy()}, lr=1e-3, target="sm_100f", weight_mode="bf16_sr_noeco")
    assert opt_f.target == "sm_100f"
    assert opt_f.uses_hw_bf16_sr is False

    opt_120 = ZipSRAdamW({"w": w_u16.copy()}, lr=1e-3, target="sm_120a", weight_mode="bf16_sr_noeco")
    assert opt_120.uses_hw_bf16_sr is False

    opt_nohw = ZipSRAdamW(
        {"w": w_u16.copy()}, lr=1e-3, target="sm_100a", weight_mode="bf16_sr_noeco", use_hw_cvt_rs=False
    )
    assert opt_nohw.uses_hw_bf16_sr is False

    opt_kh = ZipSRAdamW({"w": w_u16.copy()}, lr=1e-3, target="sm_100a", weight_mode="bf16_int8_kahan")
    assert opt_kh.uses_hw_bf16_sr is False

    # Precompile under SLEEK_TARGET=sm_100f with explicit target="sm_100a" (including tail Kahan!)
    specs = {
        "core_w": ((256, 256), "bfloat16"),
        "s0_router_W_q": ((64, 64), "bfloat16"),
    }
    cache = ZipSRAdamW.precompile_kernels(
        specs,
        target="sm_100a",
        weight_mode="bf16_sr_tail_kahan",
        use_cautious=True,
        cautious_mode="per_tensor",
        cautious_exempt_tokens=("router_",),
        fp32_param_tokens=("router_",),
        max_grad_norm=1.0,
    )
    kh0_key = ("zipsr_v4_ext_mt", "sm_100a", True, None, True, False, True, "per_tensor")
    kh1_key = ("zipsr_v4_ext_mt", "sm_100a", False, None, True, True, True, "per_tensor")
    assert kh0_key in cache, f"missing _kh0 key; got {list(cache)}"
    assert kh1_key in cache, f"missing _kh1 key; got {list(cache)}"
    assert ("zero_u32", "sm_100a", True) in cache

    kname0, cubin0, st0, ptx0 = cache[kh0_key]
    kname1, cubin1, st1, ptx1 = cache[kh1_key]
    assert len(cubin0) > 0 and len(cubin1) > 0
    assert "_hw1" in kname0 and "cvt.rs.bf16x2.f32" in ptx0
    assert "_kh0" in kname0 and "_kh1" in kname1
    assert "cvt.rs.bf16x2.f32" not in ptx1
    assert st0["stack_bytes"] == 0 and st0["regs"] <= 64
    assert st1["stack_bytes"] == 0 and st1["regs"] <= 64

    # Direct compile under SLEEK_TARGET=sm_100f also honors explicit target="sm_100a"
    _, _, st_d, ptx_d = compile_zipsr_v4_ext_mt_cubin("sm_100a", True, None, False, use_pdl=True, use_kahan=False)
    assert "cvt.rs.bf16x2.f32" in ptx_d
    assert st_d["stack_bytes"] == 0 and st_d["regs"] <= 64


@pytest.mark.parametrize(
    ("weight_mode", "allow_tail_kahan"),
    [
        ("bf16_sr_tail_kahan", False),
        ("bf16_sr_noeco", True),
    ],
)
def test_cpu_dynamic_tail_kahan_continuity_and_decay_accumulation(
    weight_mode: str,
    allow_tail_kahan: bool,
) -> None:
    """SR (_kh0) -> activate_tail_kahan() -> Kahan (_kh1) preserves (m_q,v_q,s_m,s_v) 100% and eliminates decay stall."""
    rng = np.random.default_rng(2026)
    n = 512
    w_init = np.full((n,), 1.0, dtype=np.float32) + (rng.standard_normal(n) * 0.05).astype(np.float32)
    r_init = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)

    p_tail = {"core_w": f32_to_bf16_u16(w_init), "s0_router_W_q": f32_to_bf16_u16(r_init)}
    opt = ZipSRAdamW(
        p_tail,
        lr=1.5e-2,
        betas=(0.9, 0.99),
        eps=1e-6,
        weight_decay=0.0,
        weight_mode=weight_mode,
        allow_tail_kahan=allow_tail_kahan,
        use_cautious=True,
        cautious_mode="per_tensor",
        cautious_2d_only=False,
        cautious_exempt_tokens=("router_",),
        fp32_param_tokens=("router_",),
        target="sm_100a",
        seed=42,
    )
    assert opt.allow_tail_kahan is True
    assert opt.kahan_active is False
    assert opt.use_kahan is False
    assert opt.stochastic_rounding is True
    assert opt.uses_hw_bf16_sr is True

    # Byte budget matches pre-allocated +1 B/p kahan_q_arena
    specs = {"core_w": ((n,), "bfloat16"), "s0_router_W_q": ((64, 64), "bfloat16")}
    b_kh = ZipSRAdamW.estimate_state_bytes(specs, weight_mode="bf16_int8_kahan", fp32_param_tokens=("router_",))
    b_tk = ZipSRAdamW.estimate_state_bytes(
        specs, weight_mode=weight_mode, allow_tail_kahan=allow_tail_kahan, fp32_param_tokens=("router_",)
    )
    assert opt.state_bytes == b_kh == b_tk

    # Phase 1: 12 constant-LR SR steps
    for _ in range(12):
        g_core = (np.full((n,), 0.4, dtype=np.float32) + rng.standard_normal(n).astype(np.float32) * 0.05)
        g_router = (rng.standard_normal((64, 64)) * 0.05).astype(np.float32)
        opt.step({"core_w": f32_to_bf16_u16(g_core), "s0_router_W_q": f32_to_bf16_u16(g_router)})

    st_before = opt.state_dict()
    assert int(st_before["kahan_active"][0]) == 0
    assert np.all(st_before["c_q.core_w"] == 0)
    assert float(np.max(st_before["s_m.core_w"])) > 0.0
    assert float(np.max(st_before["s_v.core_w"])) > 0.0

    # Transition at arbitrary step -> activate_tail_kahan()
    changed_first = opt.activate_tail_kahan()
    assert changed_first is True
    assert opt.kahan_active is True
    assert opt.use_kahan is True
    assert opt.stochastic_rounding is False
    assert opt.uses_hw_bf16_sr is False

    st_after_act = opt.state_dict()
    assert int(st_after_act["kahan_active"][0]) == 1
    assert int(st_after_act["step_count"][0]) == int(st_before["step_count"][0])
    # Exact 100% preservation of (m_q, v_q, s_m, s_v) and FP32 router state!
    for key in (
        "m_q.core_w",
        "v_q.core_w",
        "s_m.core_w",
        "s_v.core_w",
        "fp32_m.s0_router_W_q",
        "fp32_v.s0_router_W_q",
        "fp32_master.s0_router_W_q",
    ):
        np.testing.assert_array_equal(st_after_act[key], st_before[key])
    assert np.all(st_after_act["c_q.core_w"] == 0)

    # Clone a pure bf16_int8_kahan oracle initialized from the exact post-SR checkpoint
    p_ref_kh = {"core_w": p_tail["core_w"].copy(), "s0_router_W_q": p_tail["s0_router_W_q"].copy()}
    opt_ref_kh = ZipSRAdamW(
        p_ref_kh,
        lr=1.5e-2,
        betas=(0.9, 0.99),
        eps=1e-6,
        weight_decay=0.0,
        weight_mode="bf16_int8_kahan",
        use_cautious=True,
        cautious_mode="per_tensor",
        cautious_2d_only=False,
        cautious_exempt_tokens=("router_",),
        fp32_param_tokens=("router_",),
        seed=42,
    )
    opt_ref_kh.load_state_dict(st_after_act)

    # Clone a deterministic RTN control from the same checkpoint (will freeze under tiny decay LR!)
    p_rtn = {"core_w": p_tail["core_w"].copy(), "s0_router_W_q": p_tail["s0_router_W_q"].copy()}
    opt_rtn = ZipSRAdamW(
        p_rtn,
        lr=1.5e-2,
        betas=(0.9, 0.99),
        eps=1e-6,
        weight_decay=0.0,
        weight_mode="bf16_sr_noeco",
        stochastic_rounding=False,
        use_cautious=True,
        cautious_mode="per_tensor",
        cautious_2d_only=False,
        cautious_exempt_tokens=("router_",),
        fp32_param_tokens=("router_",),
        seed=42,
    )
    opt_rtn.load_state_dict(st_before)

    # Phase 2: 50 sub-ULP WSD decay steps (lr=2e-4 << 0.5 * ULP(1.0) = 3.9e-3)
    w_start_decay = bf16_u16_to_f32(p_tail["core_w"]).copy()
    g_decay = {
        "core_w": f32_to_bf16_u16(np.full((n,), 1.0, dtype=np.float32)),
        "s0_router_W_q": f32_to_bf16_u16(np.full((64, 64), 0.1, dtype=np.float32)),
    }
    for s in range(50):
        opt.step(g_decay, lr=2e-4)
        opt_ref_kh.step(g_decay, lr=2e-4)
        opt_rtn.step(g_decay, lr=2e-4)
        if s == 10:
            # Idempotent re-activation MUST NOT zero accumulated c_q!
            cq_mid = opt.state_dict()["c_q.core_w"].copy()
            assert np.any(cq_mid != 0)
            assert opt.activate_tail_kahan() is False
            np.testing.assert_array_equal(opt.state_dict()["c_q.core_w"], cq_mid)

    # Bit-exact parity with pure bf16_int8_kahan oracle!
    np.testing.assert_array_equal(p_tail["core_w"], p_ref_kh["core_w"])
    np.testing.assert_array_equal(p_tail["s0_router_W_q"], p_ref_kh["s0_router_W_q"])
    np.testing.assert_array_equal(opt.state_dict()["c_q.core_w"], opt_ref_kh.state_dict()["c_q.core_w"])

    # Sub-ULP progress: RTN froze (delta == 0), while tail Kahan accumulated ~50 * 2e-4 = 0.01 (~1.3 ULP)!
    delta_rtn = float(np.mean(w_start_decay - bf16_u16_to_f32(p_rtn["core_w"])))
    delta_tk = float(np.mean(w_start_decay - bf16_u16_to_f32(p_tail["core_w"])))
    assert abs(delta_rtn) == 0.0, f"expected RTN freeze, got {delta_rtn}"
    assert delta_tk > 0.006, f"expected sub-ULP tail Kahan progress > 0.006, got {delta_tk:.5f}"

    # Checkpoint save/load restores kahan_active & c_q bit-identically
    st_mid = opt.state_dict()
    p_tail_snap = p_tail["core_w"].copy()
    opt.step(g_decay, lr=2e-4)
    w_next_a = p_tail["core_w"].copy()

    p_tail["core_w"][:] = p_tail_snap
    opt.reset_state()
    assert opt.kahan_active is False and opt.uses_hw_bf16_sr is True
    opt.load_state_dict(st_mid)
    assert opt.kahan_active is True and opt.uses_hw_bf16_sr is False
    opt.step(g_decay, lr=2e-4)
    np.testing.assert_array_equal(p_tail["core_w"], w_next_a)

    # ParameterizedGraph local_dispatch hook builds compilable SymGuard (kahan_flag != 0) on CPU
    sym_flag = SymInt.input_scalar(0, 0, name="kahan_active")
    sentinel_kernel = object()
    ld = opt.tail_kahan_local_dispatch(sym_flag, kh1_kernel=sentinel_kernel)
    assert len(ld) == 1
    guards, alt_k = ld[0]
    assert alt_k is sentinel_kernel
    assert len(guards) == 1
    assert guards[0].kind == GUARD_NE
    assert guards[0].scope == "local:zipsr_tail_kahan"
    comp = SymExprCompiler()
    compiled_g = comp.compile_guard(guards[0])
    assert compiled_g is not None

    # Disallowed when allow_tail_kahan=False
    opt_plain = ZipSRAdamW({"w": f32_to_bf16_u16(w_init)}, lr=1e-3, weight_mode="bf16_sr_noeco")
    with pytest.raises(RuntimeError, match="allow_tail_kahan"):
        opt_plain.activate_tail_kahan()


def test_cpu_host_polyak_ema_exact_mean_ema_threads_and_lifecycle() -> None:
    """HostPolyakEMA matches float64 Polyak (1/k) and exponential EMA, is thread-safe, 0 B VRAM, and closes cleanly."""
    rng = np.random.default_rng(110)

    # 1. Exact Polyak arithmetic tail average over simulated WSD decay steps 3401..3460 (with pre-decay steps skipped)
    p_bf16 = f32_to_bf16_u16((rng.standard_normal((128, 64)) * 0.25).astype(np.float32))
    p_f32 = (rng.standard_normal((64,)) * 0.5).astype(np.float32)
    p_f16 = (rng.standard_normal((32, 16)) * 0.2).astype(np.float16)
    p_sleek_bf16 = sleek.empty((64, 32), dtype=sleek.bfloat16, device="cpu")
    p_sleek_bf16.numpy()[:] = f32_to_bf16_u16((rng.standard_normal((64, 32)) * 0.3).astype(np.float32))
    params: dict[str, Any] = {
        "w_bf16": p_bf16,
        "w_f32": p_f32,
        "w_f16": p_f16,
        "w_sleek": p_sleek_bf16,
    }

    with HostPolyakEMA(params, mode="polyak", start_step=3401, use_background_thread=True) as polyak:
        assert polyak.gpu_vram_bytes == 0
        assert polyak.is_gpu is False
        assert polyak.host_ram_bytes > 0
        with pytest.raises(RuntimeError, match="no samples"):
            polyak.load_into_gpu_params()

        # Pre-decay steps 3395..3400 must be skipped
        for s in range(3395, 3401):
            assert polyak.update(step=s) is False
        assert polyak.sample_count == 0

        # Decay steps 3401..3460 (60 snapshots, immediately mutating params in-place after each update!)
        snaps: dict[str, list[np.ndarray]] = {k: [] for k in params}
        for s in range(3401, 3461):
            p_bf16[:] = f32_to_bf16_u16((rng.standard_normal((128, 64)) * 0.25 + 0.01 * (s - 3400)).astype(np.float32))
            p_f32[:] = (rng.standard_normal((64,)) * 0.5 - 0.005 * (s - 3400)).astype(np.float32)
            p_f16[:] = (rng.standard_normal((32, 16)) * 0.2).astype(np.float16)
            p_sleek_bf16.numpy()[:] = f32_to_bf16_u16((rng.standard_normal((64, 32)) * 0.3).astype(np.float32))

            snaps["w_bf16"].append(bf16_u16_to_f32(p_bf16).astype(np.float64))
            snaps["w_f32"].append(p_f32.astype(np.float64).copy())
            snaps["w_f16"].append(p_f16.astype(np.float64).copy())
            snaps["w_sleek"].append(bf16_u16_to_f32(p_sleek_bf16.numpy()).astype(np.float64))

            assert polyak.update(step=s) is True
            # Immediately overwrite params in-place to verify double-buffered staging snapshot isolation!
            p_bf16.fill(0x7F80)  # +Inf poison if staging wasn't copied synchronously before returning
            p_f32.fill(9999.0)

        assert polyak.sample_count == 60
        polyak.wait_idle()
        assert polyak.applied_count == 60
        got = polyak.get_ema_params_f32()
        for nm in params:
            ref_mean = np.mean(np.stack(snaps[nm], axis=0), axis=0)
            np.testing.assert_allclose(got[nm].astype(np.float64), ref_mean, rtol=1e-5, atol=1e-5)

        # load_into_gpu_params (CPU mode) writes exact converted EMA weights into destination dict
        dst: dict[str, Any] = {
            "w_bf16": np.zeros_like(p_bf16),
            "w_f32": np.zeros_like(p_f32),
            "w_f16": np.zeros_like(p_f16),
            "w_sleek": sleek.empty((64, 32), dtype=sleek.bfloat16, device="cpu"),
        }
        polyak.load_into_gpu_params(dst)
        np.testing.assert_array_equal(dst["w_bf16"], f32_to_bf16_u16(got["w_bf16"]))
        np.testing.assert_array_equal(dst["w_f32"], got["w_f32"])
        np.testing.assert_array_equal(dst["w_f16"], got["w_f16"].astype(np.float16))
        np.testing.assert_array_equal(dst["w_sleek"].numpy(), f32_to_bf16_u16(got["w_sleek"]))

    # Context exit closed cleanly; close() is idempotent and post-close update() fails closed
    polyak.close()
    with pytest.raises(RuntimeError, match="closed"):
        polyak.update(step=3461)

    # 2. Exponential EMA (beta=0.92, update_every=2) exact parity vs float64 NumPy + reset()
    w_e = f32_to_bf16_u16(np.zeros((256,), dtype=np.float32))
    ema = HostPolyakEMA({"w": w_e}, mode="ema", beta=0.92, start_step=10, update_every=2, use_background_thread=True)
    ref_ema: np.ndarray | None = None
    for s in range(10, 90):
        w_e[:] = f32_to_bf16_u16((rng.standard_normal((256,)) * 0.4 + 0.2).astype(np.float32))
        applied = ema.update(step=s)
        if (s - 10) % 2 == 0:
            assert applied is True
            x64 = bf16_u16_to_f32(w_e).astype(np.float64)
            ref_ema = x64.copy() if ref_ema is None else (0.92 * ref_ema + 0.08 * x64)
        else:
            assert applied is False
    assert ref_ema is not None
    got_ema = ema.get_ema_params_f32()["w"]
    np.testing.assert_allclose(got_ema.astype(np.float64), ref_ema, rtol=1e-5, atol=1e-5)

    ema.reset()
    assert ema.sample_count == 0 and ema.applied_count == 0
    assert np.all(ema.get_ema_params_f32()["w"] == 0.0)
    ema.close()

    # 3. Multi-threaded producer concurrency check
    w_c = np.zeros((128,), dtype=np.float32)
    conc = HostPolyakEMA({"w": w_c}, mode="polyak", use_background_thread=True)
    errs: list[BaseException] = []

    def _producer(tid: int) -> None:
        try:
            arr = np.full((128,), float(tid + 1), dtype=np.float32)
            for _ in range(25):
                conc.update({"w": arr})
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    threads = [threading.Thread(target=_producer, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    conc.wait_idle()
    assert not errs, f"concurrent producer error: {errs}"
    assert conc.sample_count == 100 and conc.applied_count == 100
    # 25 each of 1.0, 2.0, 3.0, 4.0 -> exact mean = 2.5
    np.testing.assert_allclose(conc.get_ema_params_f32()["w"], np.full((128,), 2.5, dtype=np.float32), rtol=1e-5)
    conc.close()


def test_cpu_zero_top_level_torch_and_zero_private_sleek_imports() -> None:
    """All touched ZipSR v4 modules have zero top-level torch imports and zero private sleek._* imports."""
    for fname in ("zipsr_v4_ext_ptx.py", "zipsr_adamw.py", "host_polyak_ema.py"):
        src = (HERE / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        # Top-level nodes only for torch check (TorchZipSRAdamW lazy import inside function is allowed)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"{fname}: top-level torch import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("torch"), f"{fname}: top-level torch import {node.module}"
        # Entire AST for private sleek._* check
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("sleek._"), f"{fname}: private import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("sleek._"), f"{fname}: private import {node.module}"


def test_cpu_host_polyak_ema_max_host_gib_guard() -> None:
    """HostPolyakEMA fails fast with MemoryError before allocating if projected peak host RAM > max_host_gib."""
    # ~1 MiB BF16 param: window_size=300 projects ~304 MiB (~0.30 GiB) -> exceeds max_host_gib=0.05 GiB!
    big_u16 = f32_to_bf16_u16(np.zeros((512, 1024), dtype=np.float32))
    with pytest.raises(MemoryError, match="max_host_gib"):
        HostPolyakEMA(
            {"w": big_u16},
            mode="polyak_window",
            window_size=300,
            use_background_thread=False,
            max_host_gib=0.05,
        )

    # Same tensor under online mode="polyak" or "edm2_power" uses ~4 MiB (<< 0.05 GiB) and succeeds!
    with HostPolyakEMA(
        {"w": big_u16},
        mode="polyak",
        window_size=300,
        use_background_thread=False,
        max_host_gib=0.05,
    ) as ema_p:
        assert ema_p.projected_peak_host_ram_bytes >= ema_p.host_ram_bytes
        assert ema_p.projected_peak_host_ram_bytes < int(0.05 * (1024**3))

    with HostPolyakEMA(
        {"w": big_u16},
        mode="edm2_power",
        use_background_thread=False,
        max_host_gib=0.05,
    ) as ema_e:
        assert ema_e.projected_peak_host_ram_bytes >= ema_e.host_ram_bytes

    # max_host_gib=None explicitly disables the guard; invalid <= 0 raises ValueError
    with HostPolyakEMA(
        {"w": big_u16},
        mode="polyak_window",
        window_size=4,
        use_background_thread=False,
        max_host_gib=None,
    ) as ema_unbounded:
        assert ema_unbounded.max_host_gib is None

    with pytest.raises(ValueError, match="max_host_gib"):
        HostPolyakEMA({"w": big_u16}, mode="polyak", use_background_thread=False, max_host_gib=0.0)


def test_cpu_fp32_emb_params_view_and_wte_pad_check() -> None:
    """_make_fp32_emb_params_view exposes FP32 masters for wte/wpe (0 B extra VRAM) for eval & HostPolyakEMA."""
    import run_modal_gpt2_124m_wsd_4k as rm

    rng = np.random.default_rng(77)
    vocab_valid = 96
    vocab_pad = 128
    d = 32
    wte_f32 = np.zeros((vocab_pad, d), dtype=np.float32)
    wte_f32[:vocab_valid] = (rng.standard_normal((vocab_valid, d)) * 0.5).astype(np.float32)
    wpe_f32 = (rng.standard_normal((16, d)) * 0.5).astype(np.float32)
    trunk_f32 = (rng.standard_normal((64, d)) * 0.2).astype(np.float32)
    ln_f32 = np.ones((d,), dtype=np.float32)

    params = {
        "wte.weight": f32_to_bf16_u16(wte_f32),
        "wpe.weight": f32_to_bf16_u16(wpe_f32),
        "blocks.0.attn.c_attn.weight": f32_to_bf16_u16(trunk_f32),
        "ln_f.weight": ln_f32.copy(),
    }
    opt = ZipSRAdamW(
        params,
        lr=1.0e-4,  # tiny sub-ULP step for magnitude ~0.5 -> FP32 master moves while BF16 rounds!
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
        fp32_param_names=frozenset({"wte.weight", "wpe.weight", "ln_f.weight"}),
        promote_native_fp32=True,
        weight_mode="bf16_sr_noeco",
        seed=42,
    )
    assert set(opt._fp32_bf16_names) == {"wte.weight", "wpe.weight"}

    # Zero grad on padded rows [96:] so padded rows stay identically 0.0
    g_wte = np.zeros((vocab_pad, d), dtype=np.float32)
    g_wte[:vocab_valid] = 1.0
    grads = {
        "wte.weight": g_wte,
        "wpe.weight": np.ones((16, d), dtype=np.float32),
        "blocks.0.attn.c_attn.weight": np.ones((64, d), dtype=np.float32),
        "ln_f.weight": np.ones((d,), dtype=np.float32),
    }
    opt.step(grads)

    class _DummyTrainer:
        def __init__(self, p: dict[str, Any], o: Any) -> None:
            self.params = p
            self.optimizer = o

    tr = _DummyTrainer(params, opt)
    view = rm._make_fp32_emb_params_view(tr)

    # Embeddings point directly to FP32 masters (NOT BF16 u16); trunk stays BF16 u16!
    assert view["wte.weight"].dtype == np.float32
    assert view["wpe.weight"].dtype == np.float32
    assert view["wte.weight"] is opt._np_fp32_master["wte.weight"]
    assert view["wpe.weight"] is opt._np_fp32_master["wpe.weight"]
    assert view["blocks.0.attn.c_attn.weight"].dtype == np.uint16
    assert view["ln_f.weight"].dtype == np.float32

    # Verify sub-ULP FP32 master preserves precision lost in BF16 live tensor
    bf16_wte = bf16_u16_to_f32(params["wte.weight"])
    assert float(np.max(np.abs(view["wte.weight"][:vocab_valid] - bf16_wte[:vocab_valid]))) > 1e-5

    # HostPolyakEMA on fp32_emb_params averages full FP32 wte/wpe master weights bit-faithfully!
    with HostPolyakEMA(view, mode="polyak", use_background_thread=False) as ema:
        ema.update(step=1)
        ema_sd = ema.get_ema_params_f32()
    np.testing.assert_array_equal(ema_sd["wte.weight"], view["wte.weight"])
    np.testing.assert_array_equal(ema_sd["wpe.weight"], view["wpe.weight"])

    # Mock GPU fp32_master_arena.view("master", nm) path as well
    sentinel_wte = np.full((vocab_pad, d), 0.25, dtype=np.float32)
    sentinel_wpe = np.full((16, d), -0.25, dtype=np.float32)

    class _MockArena:
        def view(self, buf: str, nm: str) -> np.ndarray:
            assert buf == "master"
            return sentinel_wte if nm == "wte.weight" else sentinel_wpe

    class _MockGpuOpt:
        _fp32_bf16_names = ("wte.weight", "wpe.weight")
        fp32_master_arena = _MockArena()

    gpu_view = rm._make_fp32_emb_params_view(_DummyTrainer(params, _MockGpuOpt()))
    assert gpu_view["wte.weight"] is sentinel_wte
    assert gpu_view["wpe.weight"] is sentinel_wpe

    # Padding assertion checks BOTH live BF16 wte AND FP32 master wte!
    chk = rm._assert_wte_pad_zero(tr, view, vocab_size=vocab_valid, stage="cpu_unit")
    assert chk["wte_live_bf16_pad_max_abs"] == 0.0
    assert chk["wte_fp32_master_pad_max_abs"] == 0.0

    # Mutating ONLY fp32_master[vocab_valid:] MUST trigger AssertionError!
    opt._np_fp32_master["wte.weight"][vocab_valid, 0] = 1e-6
    with pytest.raises(AssertionError, match="fp32_master"):
        rm._assert_wte_pad_zero(tr, view, vocab_size=vocab_valid, stage="cpu_drift_master")
    opt._np_fp32_master["wte.weight"][vocab_valid, 0] = 0.0

    # Mutating live BF16 wte[vocab_valid:] MUST also trigger AssertionError!
    params["wte.weight"][vocab_valid, 0] = int(f32_to_bf16_u16(np.array([0.5], dtype=np.float32))[0])
    with pytest.raises(AssertionError, match="live trainer.params"):
        rm._assert_wte_pad_zero(tr, view, vocab_size=vocab_valid, stage="cpu_drift_live")


def test_cpu_atomic_ckpt_idempotent_resume_and_calibration_helpers(tmp_path: Path) -> None:
    """Verify atomic zero-pickle .npz saves, idempotent resume planner, WT103 ref preference, and cost projection."""
    import inspect

    import run_modal_gpt2_124m_wsd_4k as rm

    # 1. _discover_data_paths prefers wikitext103_raw_val_ref_gpt2.npy and falls back to legacy
    data_dir = tmp_path / "data"
    rm._create_synthetic_dryrun_dataset(data_dir)
    _, _, _, wt_path = rm._discover_data_paths(data_dir)
    assert wt_path.name == "wikitext103_raw_val_ref_gpt2.npy"
    wt_path.unlink()
    _, _, _, wt_fallback = rm._discover_data_paths(data_dir)
    assert wt_fallback.name == "wikitext103_raw_val_gpt2.npy"

    # 2. Atomic trainer & EMA weights-only .npz saves (zero leftover .tmp files, zero-pickle allow_pickle=False)
    out_dir = tmp_path / "run_tag_test"
    out_dir.mkdir(parents=True)

    class _FakeTrainer:
        def save(self, p: Path, *, meta: dict[str, Any] | None = None) -> Path:
            return rm._atomic_save_weights_npz(
                p,
                {"wte.weight": np.zeros((8, 4), dtype=np.float32)},
                meta=meta,
            )

    ft = _FakeTrainer()
    # Plan 0: fresh dir
    p0 = rm._plan_arm_resume(out_dir, "bf16", stable_end_step=3400, max_steps=4000, run_kahan_branch=True)
    assert not p0["arm_done"] and not p0["trunk_done"] and p0["trunk_resume_step"] == 0

    # Plan 1: periodic checkpoints s1000 & s2000 + corrupt s3000 -> picks s2000!
    rm._atomic_save_trainer(ft, out_dir / "ckpt_bf16_trunk_s1000.npz", meta={"step": 1000, "reader_state": {"shard_idx": 0, "token_offset": 100, "epoch": 0}})
    rm._atomic_save_trainer(ft, out_dir / "ckpt_bf16_trunk_s2000.npz", meta={"step": 2000, "reader_state": {"shard_idx": 0, "token_offset": 200, "epoch": 0}})
    (out_dir / "ckpt_bf16_trunk_s3000.npz").write_bytes(b"corrupt truncated npz")
    assert not list(out_dir.glob("*.tmp.*"))
    p1 = rm._plan_arm_resume(out_dir, "bf16", stable_end_step=3400, max_steps=4000, run_kahan_branch=True)
    assert not p1["trunk_done"] and p1["trunk_resume_step"] == 2000
    assert Path(p1["trunk_ckpt_path"]).name == "ckpt_bf16_trunk_s2000.npz"

    # Plan 2: completed trunk s3400 -> skips trunk, runs C0_C1 & C2_C3
    rm._atomic_save_trainer(ft, out_dir / "ckpt_bf16_trunk_s3400.npz", meta={"step": 3400, "reader_state": {"shard_idx": 1, "token_offset": 0, "epoch": 0}})
    p2 = rm._plan_arm_resume(out_dir, "bf16", stable_end_step=3400, max_steps=4000, run_kahan_branch=True)
    assert p2["trunk_done"] and p2["trunk_resume_step"] == 3400
    assert not p2["c0_c1_done"] and not p2["c2_c3_done"]

    # Plan 3: completed C0_C1 s4000 -> skips Trunk + C0_C1, runs only C2_C3!
    rm._atomic_save_trainer(ft, out_dir / "ckpt_bf16_c0_raw_s4000.npz", meta={"step": 4000, "branch": "C0_C1_sr"})
    p3 = rm._plan_arm_resume(out_dir, "bf16", stable_end_step=3400, max_steps=4000, run_kahan_branch=True)
    assert p3["trunk_done"] and p3["c0_c1_done"] and not p3["c2_c3_done"]

    # Plan 4: completed C2_C3 s4000
    rm._atomic_save_trainer(ft, out_dir / "ckpt_bf16_c2_kahan_s4000.npz", meta={"step": 4000, "branch": "C2_C3_kahan"})
    p4 = rm._plan_arm_resume(out_dir, "bf16", stable_end_step=3400, max_steps=4000, run_kahan_branch=True)
    assert p4["trunk_done"] and p4["c0_c1_done"] and p4["c2_c3_done"]

    # Plan 5: completed arm result JSON -> skips entire arm
    rm._atomic_write_json(
        out_dir / "arm_bf16" / "result_bf16.json",
        {"stable_end_step": 3400, "max_steps": 4000, "branches": {"Trunk": {}, "C0_C1_sr": {}, "C2_C3_kahan": {}}},
    )
    p5 = rm._plan_arm_resume(out_dir, "bf16", stable_end_step=3400, max_steps=4000, run_kahan_branch=True)
    assert p5["arm_done"]

    # 3. Calibration shape parsing, B200 USD projection ($0.002081/s), and dispatch_modal signature forwarding
    assert rm._parse_calibrate_shapes(["64x8", "128x4", "256x2"], default_shapes=()) == ((64, 8), (128, 4), (256, 2))
    proj = rm._project_full_arm_cost(
        step_ms=100.0,
        eval_wall_s=10.0,
        fineweb_eval_wall_s=2.0,
        lambada_eval_wall_s=5.0,
        wt103_eval_wall_s=3.0,
        usd_per_s=0.002081,
    )
    assert proj["total_steps"] == 4600
    assert proj["proj_train_s"] == 460.0
    assert proj["proj_usd"] > 0.0 and proj["proj_usd_conservative"] >= proj["proj_usd"]

    sig = inspect.signature(rm.dispatch_modal)
    for req_param in ("lambada_bs", "wt103_bs", "lm_head_chunk_tokens", "trunk_ckpt_every", "run_tag", "enable_kahan_edm2"):
        assert req_param in sig.parameters, f"dispatch_modal missing forwarded parameter {req_param!r}"

    # Verify separated libcute_dsl_runtime.so layer in _build_modal_image source
    img_src = inspect.getsource(rm._build_modal_image)
    assert 'add_local_dir(str(bundle_dir / "lib")' in img_src
    assert img_src.index('"lib"') < img_src.index('"pkg"')
    assert '"lib/**"' in img_src
