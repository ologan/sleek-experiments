# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Comprehensive Pure-CPU Preflight Test Suite for ``sleek-experiments/looped-transformer/``.

Runs strictly under ``SLEEK_DSL_BLOCK=torch`` ($0.00, zero GPU required), verifying:
  1. Strict zero-PyTorch core & zero private ``sleek._*`` imports across all modules.
  2. Pure-PTX 8.8 ``0 B`` stack spills + clean ``sleek_ptx.lint_text`` across ``sm_120a``,
     ``sm_100f``, and ``sm_103f`` for all 13 custom helper kernels and core Sleek kernels.
  3. Exact ``float64`` NumPy reference oracles for every helper kernel and full ``K``-step
     Prelude -> Core -> Coda execution across all 3 KV modes (``per_step``, ``shared_terminal``,
     ``looped_mla``) and all 3 halting rules (``fixed``, ``convergence``, ``ouro_gate``).
  4. Single-launch ``WHILE`` runner early-exit semantics (``k = 0, 1, 2, 3, 7, 16, 64``),
     ``unroll_k=2`` zero-copy ping-pong dispatch halving, and legacy ``MEMCPY`` guard.
  5. Mixture-of-Recursions (MoR) bit-exact equivalence between compacted ragged execution
     (``select_flagged -> gather -> step -> scatter``) and dense masked execution.
  6. ``ByteDance/Ouro-1.4B`` & ``Ouro-2.6B`` config validation + ``sleek.io`` safetensors
     offline round-trip & 4-step exit-gate execution.
  7. Static-slab Truncated BPTT (``r`` loops, last-``k`` grad) ``verify_no_overlap()``,
     ``ag.Trainer.plan_memory(...)``, and exact ``float64`` central finite-difference ``gradcheck``.
  8. Blackwell L2 Arena plan, 64-step Lyapunov amplification & digest comparator, and
     portable ``sm_100f`` air-gapped Modal bundle build (``$0.00``).
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import numpy as np
import pytest

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from bench_l2_persist import plan_l2_sweep  # noqa: E402
from core_block import (  # noqa: E402
    KV_MODES,
    LoopedModelConfig,
    build_core_arena_layout,
    build_rope_table_f32,
    looped_model_forward_ref_f64,
    make_random_model_weights,
)
from mor_compaction import (  # noqa: E402
    mor_compacted_reference_f64,
    mor_compute_savings_report,
    mor_dense_masked_reference_f64,
)
from ouro_loader import (  # noqa: E402
    OuroConfig,
    expected_ouro_tensor_names,
    generate_synthetic_ouro_weights,
    load_ouro_safetensors_cpu,
    save_ouro_safetensors,
)
from ptx_helpers import (  # noqa: E402
    BLACKWELL_TARGETS,
    compile_all_ptx_helpers,
    compute_paged_slots_ref,
    convergence_halt_ref_f64,
    gather_rows_bounded_ref_f64,
    huginn_input_inject_ref_f64,
    ouro_exit_gate_ref_f64,
    scatter_rows_bounded_ref_f64,
)
from run_modal import build_bundle  # noqa: E402
from train_tbptt import TBPTTConfig, plan_tbptt_vram, run_tbptt_gradcheck  # noqa: E402
from verify_lyapunov import compare_cross_card_digests, measure_lyapunov_amplification_cpu  # noqa: E402
from while_runner import assert_no_legacy_memcpy, simulate_while_loop_f64  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Zero-PyTorch & Zero Private sleek._* Import Invariants
# ---------------------------------------------------------------------------


def test_torch_free_and_public_sleek_apis_only() -> None:
    """Enforce zero torch imports in core modules and zero private sleek._* imports anywhere."""
    assert "torch" not in sys.modules
    if os.environ.get("SLEEK_DSL_BLOCK") == "torch":
        with pytest.raises(ImportError):
            import torch  # noqa: F401

    py_files = sorted(EXP_DIR.glob("*.py")) + sorted((EXP_DIR / "tests").glob("*.py"))
    assert len(py_files) >= 10
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("sleek._"), f"Private import {alias.name} in {path.name}"
                    if path.name not in ("compare_pytorch.py", "test_looped_transformer_cpu.py"):
                        assert alias.name != "torch" and not alias.name.startswith("torch."), (
                            f"Forbidden torch import in {path.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("sleek._"), f"Private from-import {mod} in {path.name}"
                if mod == "sleek":
                    for alias in node.names:
                        assert not alias.name.startswith("_"), f"Private import sleek.{alias.name} in {path.name}"
                if path.name not in ("compare_pytorch.py", "test_looped_transformer_cpu.py"):
                    assert mod != "torch" and not mod.startswith("torch."), f"Forbidden torch import in {path.name}"


# ---------------------------------------------------------------------------
# 2. Pure-PTX 8.8 0 B-Spill & fence_lint Preflight Across Blackwell Targets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", BLACKWELL_TARGETS)
def test_all_custom_ptx_helpers_zero_spill_and_fence_lint(target: str) -> None:
    """All 13 custom pure-PTX 8.8 kernels compile with 0 B spills and 0 lint diagnostics."""
    recs = compile_all_ptx_helpers(target)
    assert len(recs) == 13
    for rec in recs:
        assert rec["stack_bytes"] == 0, rec
        assert rec["spill_stores"] == 0, rec
        assert rec["spill_loads"] == 0, rec
        assert rec["regs"] > 0, rec
        assert rec["cubin_bytes"] > 0, rec
        assert rec["fence_lint_verdict"] in ("pass", "vacuous"), rec
        assert rec["fence_lint_diagnostics"] == 0, rec


@pytest.mark.parametrize("target", BLACKWELL_TARGETS)
def test_core_sleek_async_and_kv_kernels_zero_spill_and_verdict_pass(target: str) -> None:
    """Core Sleek Split-K BF16 GEMM passes verdict == 'pass' and Paged-KV/MLA compile with 0 B spills."""
    import sleek_ptx
    from sleek.mla import mla_paged_decode_ptx, mla_write_latent_ptx
    from sleek.paged_kv import paged_kv_decode_ptx, rope_and_write_paged_kv_ptx
    from sleek.ptx import compile_ptx_to_cubin
    from sleek.splitk import splitk_bf16_gemm_ptx

    # Async cp.async Tensor Core Split-K BF16 GEMM must return verdict == "pass"
    for tile_m in (16, 64):
        ptx_gemm = splitk_bf16_gemm_ptx(target, tile_m=tile_m, epilogue="direct_bf16", include_fence=True)
        rep = sleek_ptx.lint_text(ptx_gemm)
        assert sleek_ptx.verdict(rep) == "pass", (target, tile_m, sleek_ptx.reasons(rep))
        _, st = compile_ptx_to_cubin(ptx_gemm, target=target, allow_spill=False, lint=True)
        assert st["stack_bytes"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0

    # Paged-KV (D=64, 128) & MLA (dl=128/512) compile with 0 B spills
    for ptx in (
        paged_kv_decode_ptx(target, head_dim=64, block_size=16),
        paged_kv_decode_ptx(target, head_dim=128, block_size=16),
        rope_and_write_paged_kv_ptx(target, head_dim=128, block_size=16, interleaved=False),
        mla_paged_decode_ptx(target, d_latent=128, d_rope=32, block_size=16),
        mla_write_latent_ptx(target, d_latent=512, d_rope=64, block_size=16),
    ):
        rep = sleek_ptx.lint_text(ptx)
        assert sleek_ptx.verdict(rep) in ("pass", "vacuous")
        _, st = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        assert st["stack_bytes"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0


# ---------------------------------------------------------------------------
# 3. PTX Helper Float64 Reference Oracles
# ---------------------------------------------------------------------------


def test_ptx_helper_oracles_edge_cases() -> None:
    """Verify exact float64 mathematical invariants of convergence, Ouro gate, Huginn inject, gather/scatter."""
    rng = np.random.default_rng(7)

    # convergence_halt_ref_f64: identical -> halt (0); distant -> continue (1); NaN -> safe halt (0)
    h = rng.normal(0.0, 1.0, size=(4, 32))
    cont0, r0 = convergence_halt_ref_f64(h, h, tol_sq=1e-6)
    assert cont0 == 0 and r0 == 0.0
    cont1, r1 = convergence_halt_ref_f64(h + 0.1, h, tol_sq=1e-6)
    assert cont1 == 1 and r1 > 1e-4
    h_nan = h.copy()
    h_nan[0, 0] = np.nan
    cont_nan, _ = convergence_halt_ref_f64(h_nan, h, tol_sq=1e-6)
    assert cont_nan == 0

    # ouro_exit_gate_ref_f64: monotone survival CDF in [0, 1], stops once all cross threshold
    wg = rng.normal(0.0, 0.2, size=(32,))
    cdf = np.zeros((4,), dtype=np.float64)
    for _ in range(10):
        cdf_next, active, cont = ouro_exit_gate_ref_f64(h, wg, cdf, b_gate=1.5, threshold=0.95)
        assert np.all(cdf_next >= cdf) and np.all(cdf_next <= 1.0)
        cdf = cdf_next
        if cont == 0:
            assert np.all(active == 0)
            break
    assert np.all(cdf >= 0.95)

    # huginn_input_inject_ref_f64: unit-scale RMSNorm(alpha*h + beta*x)
    x_pre = rng.normal(0.0, 1.0, size=(4, 32))
    w_ad = np.ones((32,), dtype=np.float64)
    inj = huginn_input_inject_ref_f64(h, x_pre, w_ad, alpha=0.7, beta=0.3, eps=1e-6)
    assert np.allclose(np.mean(inj * inj, axis=-1), 1.0, atol=1e-5)

    # gather_rows_bounded & scatter_rows_bounded across count = 0, 1, partial, full + accumulate
    src = rng.normal(0.0, 1.0, size=(8, 16))
    idx = np.array([5, 1, 7, 3, 0, 0, 0, 0], dtype=np.int32)
    for cnt in (0, 1, 4):
        g = gather_rows_bounded_ref_f64(src, idx, cnt)
        for r in range(cnt):
            assert np.array_equal(g[r], src[idx[r]])
        dst = np.zeros_like(src)
        s_ow = scatter_rows_bounded_ref_f64(dst, g, idx, cnt, accumulate=False)
        for r in range(cnt):
            assert np.array_equal(s_ow[idx[r]], src[idx[r]])
        s_acc = scatter_rows_bounded_ref_f64(s_ow, g, idx, cnt, accumulate=True)
        for r in range(cnt):
            assert np.allclose(s_acc[idx[r]], 2.0 * src[idx[r]])

    # compute_paged_slots_ref: positive & zero/negative lens
    pt = np.array([[3, 1], [0, 2]], dtype=np.int32)
    pos, slots = compute_paged_slots_ref(pt, np.array([17, 0], dtype=np.int32), block_size=16)
    assert pos.tolist() == [16, -1]
    assert slots.tolist() == [1 * 16 + 0, -1]


# ---------------------------------------------------------------------------
# 4. Unified LoopedModel Float64 Oracles Across All 3 KV Modes & Arena Packing
# ---------------------------------------------------------------------------


def _make_empty_kv_caches_for_cfg(cfg: LoopedModelConfig, *, num_blocks: int, num_steps: int):
    bs = cfg.block_size

    def _pair():
        if cfg.kv_mode == "looped_mla":
            return (
                np.zeros((num_blocks, bs, cfg.kv_lora_rank), dtype=np.float64),
                np.zeros((num_blocks, bs, cfg.qk_rope_head_dim), dtype=np.float64),
            )
        return (
            np.zeros((num_blocks, bs, cfg.num_kv_heads, cfg.head_dim), dtype=np.float64),
            np.zeros((num_blocks, bs, cfg.num_kv_heads, cfg.head_dim), dtype=np.float64),
        )

    n_core = (num_steps * cfg.num_core_layers) if cfg.kv_mode == "per_step" else cfg.num_core_layers
    return {
        "prelude": [_pair() for _ in range(cfg.num_prelude_layers)],
        "core": [_pair() for _ in range(n_core)],
        "coda": [_pair() for _ in range(cfg.num_coda_layers)],
    }


@pytest.mark.parametrize("kv_mode", KV_MODES)
def test_unified_looped_model_all_3_kv_modes_and_arena_layout(kv_mode: str) -> None:
    """All 3 KV modes run deterministically through the unified oracle and pack into one Arena."""
    import sleek
    from sleek.arena import Arena

    cfg = LoopedModelConfig.mini(kv_mode=kv_mode, default_steps=4)
    w_np = make_random_model_weights(cfg, seed=19, scale_mult=0.25)

    # Validate contiguous Arena layout on meta device ($0.00, 16-byte aligned)
    layout = build_core_arena_layout(cfg)
    meta_arena = Arena(layout, {"bf16": sleek.bfloat16}, device="meta")
    st = meta_arena.storage("bf16")
    assert int(st.numel()) * int(st.element_size()) >= cfg.core_weight_bytes_bf16()

    B = 3
    pt = np.arange(B * 2, dtype=np.int32).reshape(B, 2)
    kv_lens = np.array([5, 11, 18], dtype=np.int32)
    cos_sin = build_rope_table_f32(64, cfg.head_dim, theta=cfg.rope_theta) if kv_mode != "looped_mla" else None
    caches = _make_empty_kv_caches_for_cfg(cfg, num_blocks=B * 2 + 2, num_steps=4)
    x = np.random.default_rng(3).normal(0.0, 0.5, size=(B, cfg.hidden_size))

    r1 = looped_model_forward_ref_f64(
        x, w_np, kv_caches=caches, page_table=pt, kv_lens=kv_lens, cos_sin=cos_sin, max_steps=4, halt_mode="fixed"
    )
    r2 = looped_model_forward_ref_f64(
        x, w_np, kv_caches=caches, page_table=pt, kv_lens=kv_lens, cos_sin=cos_sin, max_steps=4, halt_mode="fixed"
    )
    assert r1["steps_executed"] == 4
    assert np.all(np.isfinite(r1["out"]))
    assert np.array_equal(r1["out"], r2["out"])

    # Verify early halting via convergence (high tol_sq -> stops after step 1) & ouro_gate
    r_conv = looped_model_forward_ref_f64(
        x, w_np, kv_caches=caches, page_table=pt, kv_lens=kv_lens, cos_sin=cos_sin,
        max_steps=4, halt_mode="convergence", tol_sq=100.0,
    )
    assert r_conv["steps_executed"] == 1

    r_gate = looped_model_forward_ref_f64(
        x, w_np, kv_caches=caches, page_table=pt, kv_lens=kv_lens, cos_sin=cos_sin,
        max_steps=4, halt_mode="ouro_gate", exit_threshold=0.25,
    )
    assert 1 <= r_gate["steps_executed"] <= 4


def test_looped_mla_kx21x_kv_collapse_exact_ratios() -> None:
    """Verify exact K x 21.33x KV-cache collapse on the Looped-MLA flagship preset."""
    cfg = LoopedModelConfig.looped_mla_showcase(default_steps=32)
    stats = cfg.kv_memory_comparison(batch_size=32, seq_len=2048, num_steps=32, reference_mha_head_dim=192)
    assert abs(stats["mla_per_layer_ratio_vs_mha_ref"] - (12288.0 / 576.0)) < 1e-3  # 21.3333x
    assert abs(stats["shared_vs_per_step_ratio"] - 32.0) < 1e-6
    assert abs(stats["looped_mla_vs_per_step_mha_ref_ratio"] - (32.0 * 12288.0 / 576.0)) < 1e-2  # 682.6667x
    assert stats["looped_mla_mib"] == 288.0


# ---------------------------------------------------------------------------
# 5. WHILE Runner (unroll_k=1 vs unroll_k=2 Ping-Pong) & MEMCPY Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_k", [0, 1, 2, 3, 7, 16, 64])
def test_while_runner_pingpong_matches_sequential_all_exit_counts(target_k: int) -> None:
    """unroll_k=1 and unroll_k=2 produce bit-exact identical outputs and exact step counts at k=0..64."""
    rng = np.random.default_rng(100 + target_k)
    h0 = rng.normal(0.0, 1.0, size=(2, 16))
    mat = rng.normal(0.0, 0.15, size=(16, 16))

    def _step(h: np.ndarray, idx: int) -> np.ndarray:
        return 0.85 * h + 0.15 * np.tanh(h @ mat + 0.01 * idx)

    def _halt(_curr: np.ndarray, _prev: np.ndarray, idx: int) -> tuple[int, float]:
        return (1 if (idx + 1) < target_k else 0), 1.0 / (idx + 1)

    res1 = simulate_while_loop_f64(
        h0, _step, max_steps=64, unroll_k=1, init_continue=(1 if target_k > 0 else 0), halt_fn=_halt
    )
    res2 = simulate_while_loop_f64(
        h0, _step, max_steps=64, unroll_k=2, init_continue=(1 if target_k > 0 else 0), halt_fn=_halt
    )
    assert res1.iters_executed == target_k
    assert res2.iters_executed == target_k
    assert res1.while_dispatches == target_k
    assert res2.while_dispatches == (target_k + 1) // 2
    assert res2.mem_copies == 0
    assert res2.final_buffer == ("h0" if target_k % 2 == 0 else "h1")
    assert np.array_equal(res1.final_state, res2.final_state)


def test_while_runner_rejects_legacy_memcpy_nodes() -> None:
    """Guard loudly refuses CUDA 13.5 legacy MEMCPY nodes in WHILE child graphs."""

    class _FakeGraph:
        def __init__(self, n_memcpy: int) -> None:
            self._n = n_memcpy

        def node_summary(self) -> dict[str, int]:
            return {"kernel": 12, "memcpy": self._n}

    assert_no_legacy_memcpy(_FakeGraph(0))
    with pytest.raises(RuntimeError, match="CU_GRAPH_NODE_TYPE_MEMCPY"):
        assert_no_legacy_memcpy(_FakeGraph(1))


# ---------------------------------------------------------------------------
# 6. Mixture-of-Recursions (MoR) Bit-Exact Compacted == Dense Equivalence
# ---------------------------------------------------------------------------


def test_mor_compacted_bit_exact_equivalence_to_dense_masked() -> None:
    """Compacted select_flagged + gather/scatter execution matches dense masked execution bit-for-bit."""
    rng = np.random.default_rng(77)
    B, D, R = 64, 32, 4
    h0 = rng.normal(0.0, 1.0, size=(B, D))
    w1 = rng.normal(0.0, 0.2, size=(D, D))
    w2 = rng.normal(0.0, 0.2, size=(D, D))

    def _row_step_batch_invariant(h_rows: np.ndarray, step_idx: int) -> np.ndarray:
        # Row-independent dot products (eliminating OpenBLAS batch-size-dependent micro-kernel ULP drift)
        out = np.empty_like(h_rows)
        for r_i in range(h_rows.shape[0]):
            mid = np.tanh(h_rows[r_i] @ w1 + 0.05 * step_idx)
            out[r_i] = h_rows[r_i] + 0.25 * (mid @ w2)
        return out

    # Case A: Realistic survival schedule 100% -> 65% -> 35% -> 15%
    perm = rng.permutation(B)
    counts = [B, int(round(0.65 * B)), int(round(0.35 * B)), int(round(0.15 * B))]
    sched = []
    for c in counts:
        fl = np.zeros((B,), dtype=np.int32)
        fl[perm[:c]] = 1
        sched.append(fl)

    comp = mor_compacted_reference_f64(h0, _row_step_batch_invariant, num_recursions=R, schedule_flags=sched)
    dense = mor_dense_masked_reference_f64(h0, _row_step_batch_invariant, num_recursions=R, schedule_flags=sched)
    assert np.array_equal(comp.final_hidden, dense.final_hidden)
    assert np.array_equal(comp.exit_depths, dense.exit_depths)
    assert comp.survival_counts == tuple(counts)
    assert comp.compute_reduction_ratio > 1.7

    # Case B: Learned per-token routers (bit-exact with batch-invariant step!)
    routers = [(rng.normal(0.0, 0.4, size=(D,)), -0.1 * r, 0.45) for r in range(R)]
    comp_r = mor_compacted_reference_f64(h0, _row_step_batch_invariant, num_recursions=R, router_weights=routers)
    dense_r = mor_dense_masked_reference_f64(h0, _row_step_batch_invariant, num_recursions=R, router_weights=routers)
    assert np.array_equal(comp_r.final_hidden, dense_r.final_hidden)
    assert np.array_equal(comp_r.exit_depths, dense_r.exit_depths)

    # Case C: Edge cases — 0 active tokens & 1 active token
    zeros_sched = [np.zeros((B,), dtype=np.int32) for _ in range(R)]
    c0 = mor_compacted_reference_f64(h0, _row_step_batch_invariant, num_recursions=R, schedule_flags=zeros_sched)
    d0 = mor_dense_masked_reference_f64(h0, _row_step_batch_invariant, num_recursions=R, schedule_flags=zeros_sched)
    assert np.array_equal(c0.final_hidden, h0) and np.array_equal(c0.final_hidden, d0.final_hidden)
    assert c0.survival_counts == (0,)

    one_fl = np.zeros((B,), dtype=np.int32)
    one_fl[13] = 1
    c1 = mor_compacted_reference_f64(h0, _row_step_batch_invariant, num_recursions=R, schedule_flags=[one_fl] * R)
    d1 = mor_dense_masked_reference_f64(h0, _row_step_batch_invariant, num_recursions=R, schedule_flags=[one_fl] * R)
    assert np.array_equal(c1.final_hidden, d1.final_hidden)
    assert c1.exit_depths[13] == R and np.sum(c1.exit_depths) == R

    rep = mor_compute_savings_report((1.0, 0.65, 0.35, 0.15), batch_size=256)
    assert rep["active_counts"] == [256, 166, 90, 38]
    assert rep["flop_speedup_upper_bound"] > 1.8


# ---------------------------------------------------------------------------
# 7. ByteDance/Ouro-1.4B & Ouro-2.6B Config + sleek.io Safetensors Round-Trip
# ---------------------------------------------------------------------------


def test_ouro_1_4b_2_6b_configs_and_safetensors_roundtrip(tmp_path: Path) -> None:
    """Validate Ouro-1.4B/2.6B geometry and zero-PyTorch sleek.io safetensors save/load + forward."""
    c14 = OuroConfig.ouro_1_4b()
    assert c14.head_dim == 128 and c14.hidden_size == 2048 and c14.intermediate_size == 5632
    assert c14.total_ut_steps == 4 and c14.effective_layers == 96 and c14.native_sleek_head_dim_compatible
    assert len(expected_ouro_tensor_names(c14)) == 1 + 24 * 9 + 3

    c26 = OuroConfig.ouro_2_6b()
    assert c26.head_dim == 128 and c26.num_hidden_layers == 48 and c26.effective_layers == 192
    assert "lm_head.weight" in expected_ouro_tensor_names(c26)

    # Round-trip synthetic mini Ouro checkpoint (head_dim=128) through sleek.io.save / sleek.io.read
    c_mini = OuroConfig.mini(num_hidden_layers=2, total_ut_steps=4)
    w_orig, hf_map = generate_synthetic_ouro_weights(c_mini, seed=314)
    st_path = save_ouro_safetensors(tmp_path / "ouro-mini", c_mini, hf_map)
    assert st_path.is_file()

    cfg_loaded, w_loaded, meta = load_ouro_safetensors_cpu(tmp_path / "ouro-mini")
    assert cfg_loaded == c_mini
    assert meta["model_type"] == "ouro" and meta["total_ut_steps"] == "4"
    assert len(w_loaded.core) == 2
    assert w_loaded.w_exit_gate is not None and w_orig.w_exit_gate is not None
    # Exit gate is stored in FP32 -> bit-exact round-trip
    assert np.array_equal(w_loaded.w_exit_gate, w_orig.w_exit_gate)
    assert w_loaded.b_exit_gate == pytest.approx(w_orig.b_exit_gate, abs=1e-7)
    # Linear weights stored in BF16 -> exact within BF16 rounding
    assert np.allclose(w_loaded.core[0].w_q, w_orig.core[0].w_q, rtol=1e-2, atol=1e-2)

    # Run 4-step Ouro forward pass using loaded weights
    lcfg = cfg_loaded.to_looped_model_config(kv_mode="shared_terminal")
    caches = _make_empty_kv_caches_for_cfg(lcfg, num_blocks=6, num_steps=4)
    pt = np.array([[0, 1], [2, 3]], dtype=np.int32)
    lens = np.array([8, 12], dtype=np.int32)
    cs = build_rope_table_f32(32, lcfg.head_dim, theta=lcfg.rope_theta)
    x = np.random.default_rng(5).normal(0.0, 0.4, size=(2, lcfg.hidden_size))
    res = looped_model_forward_ref_f64(
        x, w_loaded, kv_caches=caches, page_table=pt, kv_lens=lens, cos_sin=cs,
        max_steps=4, halt_mode="ouro_gate", exit_threshold=0.85,
    )
    assert 1 <= res["steps_executed"] <= 4
    assert res["logits"] is not None and res["logits"].shape == (2, c_mini.vocab_size)
    assert np.all(np.isfinite(res["logits"]))


# ---------------------------------------------------------------------------
# 8. Truncated BPTT Static-Slab VRAM Plan & Float64 Finite-Difference Gradcheck
# ---------------------------------------------------------------------------


def test_tbptt_gradcheck_full_and_truncated_and_static_slab_plan() -> None:
    """Verify full BPTT + truncated BPTT float64 finite-diff gradcheck and static-slab VRAM reuse."""
    # 1. Full BPTT (r=3, k=3): exact central finite-difference gradcheck on ALL weights
    cfg_full = TBPTTConfig(batch_tokens=4, hidden_size=16, intermediate_size=32, total_steps=3, bptt_steps=3)
    res_full = run_tbptt_gradcheck(cfg_full, eps=1e-4, rtol=1e-2, atol=1e-4, max_samples_per_param=12, seed=11)
    assert res_full["passed"], res_full["report"].explain()

    # 2. Truncated BPTT (r=5, k=2): d_w_prelude == 0 and shared core/coda match frozen-prefix FD gradcheck
    cfg_trunc = TBPTTConfig(
        batch_tokens=4, hidden_size=16, intermediate_size=32, total_steps=5, bptt_steps=2, detach_prelude=True
    )
    res_trunc = run_tbptt_gradcheck(cfg_trunc, eps=1e-4, rtol=1e-2, atol=1e-4, max_samples_per_param=12, seed=12)
    assert res_trunc["passed"], res_trunc
    assert res_trunc["prelude_grad_norm"] == 0.0
    assert res_trunc["max_tbptt_vs_suffix_diff"] < 1e-4

    # 3. Static-slab VRAM planner: verify_no_overlap + slab reuse + checkpointing activation savings
    p_no_ckpt = plan_tbptt_vram(
        TBPTTConfig(batch_tokens=16, hidden_size=32, intermediate_size=64, total_steps=6, bptt_steps=4, checkpoint_core=False),
        device="b200",
    )
    p_ckpt = plan_tbptt_vram(
        TBPTTConfig(batch_tokens=16, hidden_size=32, intermediate_size=64, total_steps=6, bptt_steps=4, checkpoint_core=True),
        device="b200",
    )
    assert p_no_ckpt["slab_reuse_ratio"] > 1.0
    assert p_ckpt["slab_reuse_ratio"] > 1.0
    assert p_ckpt["planned_transient_bytes"] <= p_no_ckpt["planned_transient_bytes"]
    assert p_no_ckpt["trainer_plan_fits"] and p_ckpt["trainer_plan_fits"]


# ---------------------------------------------------------------------------
# 9. L2 Persistence Plan, 64-Step Lyapunov CPU Demo & Portable Modal Bundle Build
# ---------------------------------------------------------------------------


def test_l2_plan_lyapunov_cpu_and_modal_bundle_build(tmp_path: Path) -> None:
    """Verify CPU L2 Arena plan, 64-step Lyapunov parity/amplification, and sm_100f bundle precompile."""
    l2_plan = plan_l2_sweep(footprints_mib=(16, 48, 96, 128), device_key="rtx5070ti")
    assert l2_plan["l2_capacity_mib"] == 64
    fits = {row["requested_mib"]: row["fits_l2_knee"] for row in l2_plan["footprints"]}
    assert fits[16] is True and fits[48] is True and fits[96] is False and fits[128] is False

    lyap = measure_lyapunov_amplification_cpu(steps=64, perturb_eps=1e-4)
    assert lyap["batch_invariant_0bit_ref"] is True
    assert lyap["row0_b1_sha256"] == lyap["row0_b16_sha256"]
    assert lyap["step64_l2_drift"] > 0.0

    # Cross-card digest comparator detects match and mismatch cleanly
    d_ok = compare_cross_card_digests(
        {
            "5070ti": {"digests": {"a": "111", "combined_sha256": "abc"}},
            "b200": {"digests": {"a": "111", "combined_sha256": "abc"}},
            "b300": {"digests": {"a": "111", "combined_sha256": "abc"}},
        }
    )
    assert d_ok["all_match"] is True
    d_bad = compare_cross_card_digests(
        {
            "5070ti": {"digests": {"a": "111", "combined_sha256": "abc"}},
            "b200": {"digests": {"a": "222", "combined_sha256": "def"}},
        }
    )
    assert d_bad["all_match"] is False and "b200" in d_bad["mismatches"]

    # Build portable sm_100f Modal bundle strictly on CPU ($0.00, 0 B spills, zero private imports)
    bundle_dir = tmp_path / "modal_bundle_sm100f"
    meta = build_bundle(bundle_dir, target="sm_100f")
    assert meta["target"] == "sm_100f"
    assert meta["cubin_files"] >= 19
    assert (bundle_dir / "bundle_meta.json").is_file()
    assert (bundle_dir / "pkg" / "sleek" / "__init__.py").is_file()
    assert (bundle_dir / "pkg" / "sleek_ptx" / "__init__.py").is_file()
    assert all(rec["stack_bytes"] == 0 for rec in meta["compiled"])
