# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU & live Blackwell GPU test suite for the standalone zero-PyTorch DeepSeek-V3/R1 Transformer Block."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from deepseek_v3_block import (
    DeepSeekV3Block,
    DeepSeekV3BlockConfig,
    _from_cuda_bf16,
    _to_cuda_bf16,
    compile_helper_kernels,
    deepseek_v3_block_reference_f64,
    gather_rows_bf16,
    make_fp8_prefill_inputs,
    mla_append_kv,
    moe_route_and_csr_reference_f64,
    moe_scatter_combine_bf16,
    moe_topk_route_and_csr,
    residual_add_bf16,
    rms_norm_bf16,
    swiglu_bf16,
)


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    diff = got.astype(np.float64) - ref.astype(np.float64)
    denom = max(float(np.linalg.norm(ref.astype(np.float64))), 1e-12)
    return float(np.linalg.norm(diff) / denom)


def _setup_paged_mla_cache(
    cfg: DeepSeekV3BlockConfig,
    batch_size: int,
    kv_len_init: int,
    max_seq_len: int,
    *,
    seed: int = 7,
):
    """Allocate a pre-populated paged ``MLACache`` + ``page_table`` + ``kv_lens`` on CUDA and NumPy mirror."""
    from sleek.mla import MLACache

    import sleek

    bs = cfg.block_size
    max_blocks = (max_seq_len + bs - 1) // bs
    num_blocks = batch_size * max_blocks + 4

    cache = MLACache.allocate(
        num_blocks=num_blocks,
        block_size=bs,
        d_latent=cfg.kv_lora_rank,
        d_rope=cfg.qk_rope_head_dim,
    )

    rng = np.random.default_rng(seed)
    # Non-trivial shuffled physical block assignment to exercise paged indirection
    perm = rng.permutation(num_blocks).astype(np.int32)
    page_table_np = perm[: batch_size * max_blocks].reshape(batch_size, max_blocks)
    kv_lens_np = np.full((batch_size,), kv_len_init, dtype=np.int32)

    # Pre-populate prefix tokens [0 .. kv_len_init - 2] (current step appends at kv_len_init - 1)
    ckv_np = np.zeros((num_blocks, bs, cfg.kv_lora_rank), dtype=np.float32)
    kpe_np = np.zeros((num_blocks, bs, cfg.qk_rope_head_dim), dtype=np.float32)
    n_prefix = max(0, kv_len_init - 1)
    if n_prefix > 0:
        for b in range(batch_size):
            for t in range(n_prefix):
                pblk = int(page_table_np[b, t // bs])
                off = t % bs
                ckv_np[pblk, off] = rng.normal(0.0, 0.35, size=(cfg.kv_lora_rank,)).astype(np.float32)
                kpe_np[pblk, off] = rng.normal(0.0, 0.35, size=(cfg.qk_rope_head_dim,)).astype(np.float32)

    # Round-trip through BF16 so GPU cache and float64 reference start from identical prefix tokens
    ckv_gpu = _to_cuda_bf16(ckv_np)
    kpe_gpu = _to_cuda_bf16(kpe_np)
    cache.ckv_cache.copy_(ckv_gpu)
    cache.kpe_cache.copy_(kpe_gpu)

    ckv_exact_f64 = _from_cuda_bf16(cache.ckv_cache).astype(np.float64)
    kpe_exact_f64 = _from_cuda_bf16(cache.kpe_cache).astype(np.float64)

    page_table_gpu = sleek.from_numpy(np.ascontiguousarray(page_table_np)).to("cuda")
    kv_lens_gpu = sleek.from_numpy(np.ascontiguousarray(kv_lens_np)).to("cuda")
    sleek.cuda.synchronize()
    return cache, page_table_gpu, kv_lens_gpu, ckv_exact_f64, kpe_exact_f64, page_table_np, kv_lens_np


# ===========================================================================
# Pure-CPU Tests (-m "not gpu")
# ===========================================================================


@pytest.mark.parametrize("target", ["sm_120a", "sm_100f", "sm_103f"])
def test_helper_ptx_kernels_zero_spill_and_fence_lint(target: str) -> None:
    """All pure-PTX 8.8 helper kernels compile with 0 B spills and clean fence_lint across Blackwell targets."""
    recs = compile_helper_kernels(target)
    assert len(recs) == 8  # 6 core helpers + 2 mla_append_kv shapes (mini & v3_layer)
    for rec in recs:
        assert rec["stack_bytes"] == 0, rec
        assert rec["spill_stores"] == 0, rec
        assert rec["spill_loads"] == 0, rec
        assert rec["regs"] > 0, rec
        assert rec["cubin_bytes"] > 0, rec
        assert rec["fence_lint_verdict"] in ("pass", "vacuous"), rec
        assert rec["fence_lint_diagnostics"] == 0, rec


def test_core_sleek_tcgen05_async_kernels_fence_lint_pass() -> None:
    """Core Sleek sm_100f/sm_103f async kernels (blockwise FP8 + FA4 FP8 kv_stages=2) return fence_lint='pass'."""
    import sleek_ptx
    from sleek._attn_fp8 import fp8_attn_tcgen05_ptx
    from sleek.blockwise_fp8 import fp8_blockwise_tcgen05_ptx
    from sleek.ptx import compile_ptx_to_cubin

    for tgt in ("sm_100f", "sm_103f"):
        ptx_moe = fp8_blockwise_tcgen05_ptx(tgt, out_dtype="bfloat16", grouped=True, stages=6, acc_stages=4)
        rep_moe = sleek_ptx.lint_text(ptx_moe)
        assert sleek_ptx.verdict(rep_moe) == "pass", sleek_ptx.reasons(rep_moe)
        _, st_moe = compile_ptx_to_cubin(ptx_moe, target=tgt, allow_spill=False, lint=True)
        assert st_moe["stack_bytes"] == 0 and st_moe["spill_stores"] == 0 and st_moe["spill_loads"] == 0

        ptx_fa4 = fp8_attn_tcgen05_ptx(
            tgt,
            head_dim=128,
            causal=True,
            batched=True,
            kv_stages=2,
            v_scale_granularity="per_block",
            bf16_diagonal_band=True,
        )
        rep_fa4 = sleek_ptx.lint_text(ptx_fa4)
        assert sleek_ptx.verdict(rep_fa4) == "pass", sleek_ptx.reasons(rep_fa4)
        _, st_fa4 = compile_ptx_to_cubin(ptx_fa4, target=tgt, allow_spill=False, lint=True)
        assert st_fa4["stack_bytes"] == 0 and st_fa4["spill_stores"] == 0 and st_fa4["spill_loads"] == 0


def test_kv_compression_stats_and_torch_free() -> None:
    """Verify exact MLA vs MHA compression ratios and 100% PyTorch-free execution."""
    assert "torch" not in sys.modules
    if os.environ.get("SLEEK_DSL_BLOCK") == "torch":
        with pytest.raises(ImportError):
            import torch  # noqa: F401

    cfg_v3 = DeepSeekV3BlockConfig.v3_layer()
    st = cfg_v3.kv_compression_stats(seq_len=2048, batch_size=32)
    assert st["mla_elems_per_token"] == 576
    assert st["mha_elems_per_token"] == 12288
    assert abs(st["compression_ratio"] - (12288.0 / 576.0)) < 1e-3  # 21.3333x
    assert abs(st["full_deepseek_v3_h128_ratio_vs_dqk192"] - (49152.0 / 576.0)) < 1e-3  # 85.3333x
    assert abs(st["full_deepseek_v3_h128_ratio_vs_d128"] - (32768.0 / 576.0)) < 1e-3  # 56.8889x
    assert st["mla_kv_bytes"] == 32 * 2048 * 576 * 2
    assert st["mha_kv_bytes"] == 32 * 2048 * 12288 * 2

    cfg_mini = DeepSeekV3BlockConfig.mini()
    st_mini = cfg_mini.kv_compression_stats(seq_len=64, batch_size=4)
    assert st_mini["mla_elems_per_token"] == 160
    assert st_mini["compression_ratio"] > 9.0


def test_reference_oracle_invariants_cpu() -> None:
    """Float64 oracle invariants: routing weights sum to 1, deterministic, finite, tie-breaking, empty experts."""
    cfg = DeepSeekV3BlockConfig.mini()
    rng = np.random.default_rng(11)
    B, D, H = 4, cfg.hidden_size, cfg.num_heads
    Dl, Dr, E, Im, Is = (
        cfg.kv_lora_rank,
        cfg.qk_rope_head_dim,
        cfg.num_experts,
        cfg.moe_intermediate_size,
        cfg.shared_intermediate_size,
    )

    # Tie-breaking invariant: identical router weights -> lowest expert indices [0, 1] win
    x_tie = rng.normal(0.0, 1.0, size=(6, D))
    w_tie = np.zeros((E, D), dtype=np.float64)
    r_tie = moe_route_and_csr_reference_f64(x_tie, w_tie, top_k=2)
    assert np.all(r_tie["topk_experts"] == np.array([0, 1], dtype=np.int32))
    assert np.allclose(np.sum(r_tie["topk_weights"], axis=-1), 1.0, atol=1e-12)
    # Experts 2..7 are completely empty
    assert r_tie["expert_offsets"].tolist() == [0, 6, 12, 12, 12, 12, 12, 12, 12]

    # Full block float64 reference determinism & finiteness
    kw = {
        "x": rng.normal(0.0, 0.5, size=(B, D)),
        "ckv_cache": rng.normal(0.0, 0.3, size=(16, cfg.block_size, Dl)),
        "kpe_cache": rng.normal(0.0, 0.3, size=(16, cfg.block_size, Dr)),
        "page_table": np.arange(16, dtype=np.int32).reshape(B, 4),
        "kv_lens": np.array([12, 20, 31, 40], dtype=np.int32),
        "config": cfg,
        "w_norm1": np.ones((D,)),
        "w_norm2": np.ones((D,)),
        "w_router": rng.normal(0.0, 1.0 / np.sqrt(D), size=(E, D)),
        "w_q_nope": rng.normal(0.0, 1.0 / np.sqrt(D), size=(H * Dl, D)),
        "w_q_pe": rng.normal(0.0, 1.0 / np.sqrt(D), size=(H * Dr, D)),
        "w_kv_lat": rng.normal(0.0, 1.0 / np.sqrt(D), size=(Dl, D)),
        "w_k_pe": rng.normal(0.0, 1.0 / np.sqrt(D), size=(Dr, D)),
        "w_o": rng.normal(0.0, 1.0 / np.sqrt(H * Dl), size=(D, H * Dl)),
        "w_gate_experts": rng.normal(0.0, 1.0 / np.sqrt(D), size=(E, Im, D)),
        "w_up_experts": rng.normal(0.0, 1.0 / np.sqrt(D), size=(E, Im, D)),
        "w_down_experts": rng.normal(0.0, 1.0 / np.sqrt(Im), size=(E, D, Im)),
        "w_shared_gate": rng.normal(0.0, 1.0 / np.sqrt(D), size=(Is, D)),
        "w_shared_up": rng.normal(0.0, 1.0 / np.sqrt(D), size=(Is, D)),
        "w_shared_down": rng.normal(0.0, 1.0 / np.sqrt(Is), size=(D, Is)),
    }
    ref1 = deepseek_v3_block_reference_f64(**kw)
    ref2 = deepseek_v3_block_reference_f64(**kw)
    assert np.all(np.isfinite(ref1["out"]))
    assert np.array_equal(ref1["out"], ref2["out"])
    assert np.allclose(np.sum(ref1["topk_weights"], axis=-1), 1.0, atol=1e-12)

    # Audit regressions (CPU): NaN preservation in f32_to_e4m3fn_u8, non-finite rms_norm_eps, -inf/NaN router reference
    from deepseek_v3_block import f32_to_e4m3fn_u8

    nan_codes = f32_to_e4m3fn_u8(np.array([np.nan, -np.nan, 0.0, 448.0], dtype=np.float32))
    assert (int(nan_codes[0]) & 0x7F) == 0x7F and (int(nan_codes[1]) & 0x7F) == 0x7F
    with pytest.raises(ValueError):
        DeepSeekV3BlockConfig(
            hidden_size=512, num_heads=8, kv_lora_rank=128, qk_rope_head_dim=32,
            num_experts=8, top_k=2, moe_intermediate_size=512, shared_intermediate_size=512,
            rms_norm_eps=float("nan"),
        )
    x_inf = np.ones((2, 16), dtype=np.float64)
    w_inf = np.full((6, 16), float("-inf"), dtype=np.float64)
    r_inf = moe_route_and_csr_reference_f64(x_inf, w_inf, top_k=3)
    assert np.all(r_inf["topk_experts"] == np.array([0, 1, 2], dtype=np.int32))


# ===========================================================================
# Live GPU Tests (-m gpu)
# ===========================================================================


@pytest.mark.gpu
def test_gpu_router_and_csr_exact_including_empty_experts_and_ties() -> None:
    """GPU Top-K router + deterministic CSR matches float64 NumPy identically (random, empty experts, ties)."""
    import sleek

    rng = np.random.default_rng(101)

    # Case 1: Random tokens & router (M=32, D=512, E=16, top_k=4)
    x_np = rng.normal(0.0, 1.0, size=(32, 512)).astype(np.float32)
    wr_np = rng.normal(0.0, 0.5, size=(16, 512)).astype(np.float32)
    x_gpu = _to_cuda_bf16(x_np)
    x_bf16_f64 = _from_cuda_bf16(x_gpu).astype(np.float64)
    wr_gpu = sleek.from_numpy(wr_np).to("cuda")

    eo, sti, sw, t2s = moe_topk_route_and_csr(x_gpu, wr_gpu, top_k=4)
    sleek.cuda.synchronize()
    ref = moe_route_and_csr_reference_f64(x_bf16_f64, wr_np.astype(np.float64), top_k=4)

    assert np.array_equal(eo.cpu().numpy(), ref["expert_offsets"])
    assert np.array_equal(sti.cpu().numpy(), ref["sorted_token_idx"])
    assert np.array_equal(t2s.cpu().numpy(), ref["tok_to_sorted"])
    assert np.allclose(sw.cpu().numpy(), ref["sorted_weights"], atol=1e-5, rtol=1e-5)

    # Case 2: Forced empty experts (experts 0, 2, 5, 7 get strongly negative logits -> 0 tokens)
    wr_empty = rng.normal(0.0, 0.2, size=(8, 128)).astype(np.float32)
    x_pos = np.abs(rng.normal(1.0, 0.2, size=(12, 128))).astype(np.float32)
    for bad_e in (0, 2, 5, 7):
        wr_empty[bad_e, :] = -1.0
    x_pos_gpu = _to_cuda_bf16(x_pos)
    wr_empty_gpu = sleek.from_numpy(wr_empty).to("cuda")
    eo2, sti2, sw2, t2s2 = moe_topk_route_and_csr(x_pos_gpu, wr_empty_gpu, top_k=2)
    sleek.cuda.synchronize()
    ref2 = moe_route_and_csr_reference_f64(_from_cuda_bf16(x_pos_gpu), wr_empty, top_k=2)
    eo2_np = eo2.cpu().numpy()
    assert np.array_equal(eo2_np, ref2["expert_offsets"])
    assert np.array_equal(sti2.cpu().numpy(), ref2["sorted_token_idx"])
    assert np.array_equal(t2s2.cpu().numpy(), ref2["tok_to_sorted"])
    assert np.allclose(sw2.cpu().numpy(), ref2["sorted_weights"], atol=1e-5)
    for bad_e in (0, 2, 5, 7):
        assert eo2_np[bad_e + 1] - eo2_np[bad_e] == 0

    # Case 3: Exact ties across experts (all rows identical -> lowest indices [0, 1, 2] win)
    wr_tie = np.tile(rng.normal(0.0, 0.5, size=(1, 256)).astype(np.float32), (8, 1))
    x_tie_gpu = _to_cuda_bf16(rng.normal(0.0, 1.0, size=(7, 256)).astype(np.float32))
    eo3, sti3, sw3, t2s3 = moe_topk_route_and_csr(x_tie_gpu, sleek.from_numpy(wr_tie).to("cuda"), top_k=3)
    sleek.cuda.synchronize()
    ref3 = moe_route_and_csr_reference_f64(_from_cuda_bf16(x_tie_gpu), wr_tie, top_k=3)
    assert np.array_equal(eo3.cpu().numpy(), ref3["expert_offsets"])
    assert eo3.cpu().numpy().tolist() == [0, 7, 14, 21, 21, 21, 21, 21, 21]
    assert np.array_equal(sti3.cpu().numpy(), ref3["sorted_token_idx"])
    assert np.array_equal(t2s3.cpu().numpy(), ref3["tok_to_sorted"])
    assert np.allclose(sw3.cpu().numpy(), 1.0 / 3.0, atol=1e-5)


@pytest.mark.gpu
def test_gpu_helper_kernels_match_f64_reference() -> None:
    """RMSNorm, SwiGLU, residual add, gather_rows, mla_append_kv, and scatter-combine match float64."""
    import sleek

    rng = np.random.default_rng(202)
    M, D, I, K = 16, 512, 512, 2

    # 1. RMSNorm
    x_gpu = _to_cuda_bf16(rng.normal(0.0, 1.2, size=(M, D)).astype(np.float32))
    w_gpu = _to_cuda_bf16((1.0 + rng.normal(0.0, 0.1, size=(D,))).astype(np.float32))
    y_rms = rms_norm_bf16(x_gpu, w_gpu, eps=1e-6)
    sleek.cuda.synchronize()
    x64 = _from_cuda_bf16(x_gpu).astype(np.float64)
    w64 = _from_cuda_bf16(w_gpu).astype(np.float64)
    ref_rms = (x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + 1e-6)) * w64[None, :]
    assert _rel_l2(_from_cuda_bf16(y_rms), ref_rms) < 0.005

    # 2. SwiGLU
    g_gpu = _to_cuda_bf16(rng.normal(0.0, 2.0, size=(M, I)).astype(np.float32))
    u_gpu = _to_cuda_bf16(rng.normal(0.0, 1.0, size=(M, I)).astype(np.float32))
    y_sw = swiglu_bf16(g_gpu, u_gpu)
    sleek.cuda.synchronize()
    g64 = _from_cuda_bf16(g_gpu).astype(np.float64)
    u64 = _from_cuda_bf16(u_gpu).astype(np.float64)
    ref_sw = (g64 / (1.0 + np.exp(-g64))) * u64
    assert _rel_l2(_from_cuda_bf16(y_sw), ref_sw) < 0.005

    # 3. Residual add
    a_gpu = _to_cuda_bf16(rng.normal(0.0, 1.0, size=(M, D)).astype(np.float32))
    b_gpu = _to_cuda_bf16(rng.normal(0.0, 1.0, size=(M, D)).astype(np.float32))
    y_add = residual_add_bf16(a_gpu, b_gpu)
    sleek.cuda.synchronize()
    ref_add = _from_cuda_bf16(a_gpu).astype(np.float64) + _from_cuda_bf16(b_gpu).astype(np.float64)
    assert _rel_l2(_from_cuda_bf16(y_add), ref_add) < 0.005

    # 4. Gather rows + scatter-combine (0-bit deterministic across 2 runs)
    wr_gpu = sleek.from_numpy(rng.normal(0.0, 0.5, size=(8, D)).astype(np.float32)).to("cuda")
    _, sti, sw, t2s = moe_topk_route_and_csr(x_gpu, wr_gpu, top_k=K)
    x_gath = gather_rows_bf16(x_gpu, sti)
    moe_out_gpu = _to_cuda_bf16(rng.normal(0.0, 0.5, size=(M * K, D)).astype(np.float32))
    sh_out_gpu = _to_cuda_bf16(rng.normal(0.0, 0.5, size=(M, D)).astype(np.float32))
    comb1 = moe_scatter_combine_bf16(moe_out_gpu, t2s, sw, sh_out_gpu, a_gpu, top_k=K)
    comb2 = moe_scatter_combine_bf16(moe_out_gpu, t2s, sw, sh_out_gpu, a_gpu, top_k=K)
    sleek.cuda.synchronize()
    assert np.array_equal(comb1.view(sleek.uint16).cpu().numpy(), comb2.view(sleek.uint16).cpu().numpy())

    sti_np = sti.cpu().numpy()
    assert np.array_equal(_from_cuda_bf16(x_gath), _from_cuda_bf16(x_gpu)[sti_np])

    moe64 = _from_cuda_bf16(moe_out_gpu).astype(np.float64)
    sh64 = _from_cuda_bf16(sh_out_gpu).astype(np.float64)
    res64 = _from_cuda_bf16(a_gpu).astype(np.float64)
    t2s_np = t2s.cpu().numpy()
    sw_np = sw.cpu().numpy().astype(np.float64)
    ref_comb = sh64 + res64
    for m in range(M):
        for k in range(K):
            pos = int(t2s_np[m * K + k])
            ref_comb[m] += sw_np[pos] * moe64[pos]
    assert _rel_l2(_from_cuda_bf16(comb1), ref_comb) < 0.005

    # 5. mla_append_kv with padded k_pe stride=128
    cfg = DeepSeekV3BlockConfig.mini()
    cache, pt_gpu, kv_lens_gpu, _, _, pt_np, kv_lens_np = _setup_paged_mla_cache(cfg, 4, 21, 64, seed=55)
    c_kv_gpu = _to_cuda_bf16(rng.normal(0.0, 1.0, size=(4, cfg.kv_lora_rank)).astype(np.float32))
    k_pe_pad_gpu = _to_cuda_bf16(rng.normal(0.0, 1.0, size=(4, 128)).astype(np.float32))
    mla_append_kv(c_kv_gpu, k_pe_pad_gpu, cache, pt_gpu, kv_lens_gpu)
    sleek.cuda.synchronize()
    ckv_after = _from_cuda_bf16(cache.ckv_cache)
    kpe_after = _from_cuda_bf16(cache.kpe_cache)
    ckv_src = _from_cuda_bf16(c_kv_gpu)
    kpe_src = _from_cuda_bf16(k_pe_pad_gpu)[:, : cfg.qk_rope_head_dim]
    for b in range(4):
        pos = int(kv_lens_np[b]) - 1
        pblk = int(pt_np[b, pos // cfg.block_size])
        off = pos % cfg.block_size
        assert np.array_equal(ckv_after[pblk, off], ckv_src[b])
        assert np.array_equal(kpe_after[pblk, off], kpe_src[b])

    # 6. Audit regression: odd D=129 gather_rows_bf16 (odd rows 2B-aligned; must NOT fault with misaligned address!)
    x_odd_gpu = _to_cuda_bf16(rng.normal(0.0, 1.0, size=(7, 129)).astype(np.float32))
    idx_odd = sleek.from_numpy(np.array([0, 1, 3, 2, 5, 4, 6, 1], dtype=np.int32)).to("cuda")
    g_odd = gather_rows_bf16(x_odd_gpu, idx_odd)
    sleek.cuda.synchronize()
    assert np.array_equal(_from_cuda_bf16(g_odd), _from_cuda_bf16(x_odd_gpu)[idx_odd.cpu().numpy()])

    # 7. Audit regression: router -inf / NaN handling produces distinct experts & propagates NaN
    x_one = _to_cuda_bf16(np.ones((2, 32), dtype=np.float32))
    w_neginf = sleek.from_numpy(np.full((6, 32), -np.inf, dtype=np.float32)).to("cuda")
    eo_ni, _sti_ni, sw_ni, _ = moe_topk_route_and_csr(x_one, w_neginf, top_k=3)
    sleek.cuda.synchronize()
    assert eo_ni.cpu().numpy().tolist() == [0, 2, 4, 6, 6, 6, 6]
    assert np.all(np.isfinite(sw_ni.cpu().numpy()))

    w_nan = sleek.from_numpy(np.full((4, 32), np.nan, dtype=np.float32)).to("cuda")
    eo_na, _, sw_na, _ = moe_topk_route_and_csr(x_one, w_nan, top_k=2)
    sleek.cuda.synchronize()
    assert eo_na.cpu().numpy().tolist() == [0, 2, 4, 4, 4]
    assert np.all(np.isnan(sw_na.cpu().numpy()))

    # 8. Audit regression: mla_append_kv guard paths (kv_lens<=0, lblk>=max_blocks, pblk<0, pblk>=num_blocks) & odd stride
    cache_g = sleek.mla.MLACache.allocate(num_blocks=4, block_size=16, d_latent=512, d_rope=64)
    cache_g.ckv_cache.zero_()
    cache_g.kpe_cache.zero_()
    pt_bad = sleek.from_numpy(np.array([[0, -1], [0, 99], [1, 2], [2, 3]], dtype=np.int32)).to("cuda")
    lens_bad = sleek.from_numpy(np.array([0, 20, 40, 17], dtype=np.int32)).to("cuda")
    ckv_b = _to_cuda_bf16(rng.normal(0.0, 1.0, size=(4, 512)).astype(np.float32))
    kpe_odd = _to_cuda_bf16(rng.normal(0.0, 1.0, size=(4, 65)).astype(np.float32))
    mla_append_kv(ckv_b, kpe_odd, cache_g, pt_bad, lens_bad)
    sleek.cuda.synchronize()
    ckv_g_np = _from_cuda_bf16(cache_g.ckv_cache)
    kpe_g_np = _from_cuda_bf16(cache_g.kpe_cache)
    # Only seq 3 (len=17 -> pos=16 -> lblk=1 -> pblk=3, off=0) is in-bounds and written!
    assert np.array_equal(ckv_g_np[3, 0], _from_cuda_bf16(ckv_b)[3])
    assert np.array_equal(kpe_g_np[3, 0], _from_cuda_bf16(kpe_odd)[3, :64])
    assert np.all(ckv_g_np[0] == 0.0) and np.all(ckv_g_np[1] == 0.0) and np.all(ckv_g_np[2] == 0.0)

    # 9. Audit regression: optional buffer & top_k validation
    with pytest.raises(ValueError):
        moe_topk_route_and_csr(x_one, w_neginf, top_k=2, expert_offsets=sleek.empty((2,), dtype=sleek.int32, device="cuda"))
    with pytest.raises(ValueError):
        moe_scatter_combine_bf16(moe_out_gpu, t2s, sw, sh_out_gpu, a_gpu, top_k=0)
    with pytest.raises(ValueError):
        moe_scatter_combine_bf16(
            moe_out_gpu,
            sleek.empty((1,), dtype=sleek.int32, device="cuda"),
            sw, sh_out_gpu, a_gpu, top_k=K,
        )


@pytest.mark.gpu
@pytest.mark.parametrize("batch_size", [4, 16])
def test_gpu_full_deepseek_v3_block_matches_f64_oracle_and_deterministic(batch_size: int) -> None:
    """Full mini DeepSeekV3Block decode matches float64 oracle (< 0.03 rel_l2), finite, 0-bit deterministic."""
    import sleek

    cfg = DeepSeekV3BlockConfig.mini()
    block = DeepSeekV3Block.from_random(cfg, seed=42)
    cache, pt_gpu, kv_lens_gpu, ckv_f64, kpe_f64, pt_np, kv_lens_np = _setup_paged_mla_cache(
        cfg, batch_size=batch_size, kv_len_init=64, max_seq_len=96, seed=13 + batch_size
    )

    rng = np.random.default_rng(77 + batch_size)
    x_gpu = _to_cuda_bf16(rng.normal(0.0, 0.8, size=(batch_size, cfg.hidden_size)).astype(np.float32))
    x_f64 = _from_cuda_bf16(x_gpu).astype(np.float64)

    out1 = block.forward_decode(x_gpu, cache, pt_gpu, kv_lens_gpu)
    sleek.cuda.synchronize()
    bits1 = out1.view(sleek.uint16).cpu().numpy().copy()

    out2 = block.forward_decode(x_gpu, cache, pt_gpu, kv_lens_gpu)
    sleek.cuda.synchronize()
    bits2 = out2.view(sleek.uint16).cpu().numpy().copy()

    # 0-bit determinism across repeated runs
    assert np.array_equal(bits1, bits2), "DeepSeekV3Block decode must be 0-bit deterministic"

    got = _from_cuda_bf16(out1)
    assert np.all(np.isfinite(got))

    ref = block.reference_decode_f64(x_f64, ckv_f64, kpe_f64, pt_np, kv_lens_np)
    rel_l2 = _rel_l2(got, ref["out"])
    assert rel_l2 < 0.03, f"Full block rel_l2={rel_l2:.5f} >= 0.03 (batch_size={batch_size})"


@pytest.mark.gpu
def test_gpu_single_cudagraph_decode_0bit_parity_inplace_kv_lens_and_zero_allocs() -> None:
    """Single-CUDAGraph capture matches eager 0-bit, replays 5x with in-place kv_lens mutation, 0 allocs."""
    import sleek

    cfg = DeepSeekV3BlockConfig.mini()
    block = DeepSeekV3Block.from_random(cfg, seed=99)
    B = 4
    cache_g, pt_gpu, kv_lens_gpu, _ckv_f64, _kpe_f64, _pt_np, kv_lens_np = _setup_paged_mla_cache(
        cfg, batch_size=B, kv_len_init=32, max_seq_len=64, seed=31
    )
    # Mirror cache for independent eager verification across mutated kv_lens steps
    cache_e = sleek.mla.MLACache.allocate(
        num_blocks=cache_g.num_blocks,
        block_size=cfg.block_size,
        d_latent=cfg.kv_lora_rank,
        d_rope=cfg.qk_rope_head_dim,
    )
    cache_e.ckv_cache.copy_(cache_g.ckv_cache)
    cache_e.kpe_cache.copy_(cache_g.kpe_cache)
    kv_lens_e = sleek.from_numpy(kv_lens_np.copy()).to("cuda")

    rng = np.random.default_rng(123)
    x_gpu = _to_cuda_bf16(rng.normal(0.0, 0.8, size=(B, cfg.hidden_size)).astype(np.float32))

    # Capture ONE single CUDAGraph for the entire 27-kernel DeepSeek-V3 block
    g, out_buf, replay = block.capture_decode_graph(x_gpu, cache_g, pt_gpu, kv_lens_gpu)
    assert g.nodes >= 20, f"Expected full block captured in graph, got {g.nodes} nodes"

    # Step 0: exact 0-bit parity between CUDAGraph replay and eager forward_decode
    eager0 = block.forward_decode(x_gpu, cache_e, pt_gpu, kv_lens_e)
    sleek.cuda.synchronize()
    eager0_bits = eager0.view(sleek.uint16).cpu().numpy().copy()

    alloc_before = sleek.cuda.memory_allocated()
    out_buf.zero_()
    replay()
    sleek.cuda.synchronize()
    alloc_after = sleek.cuda.memory_allocated()
    assert alloc_after == alloc_before, f"CUDAGraph replay allocated {alloc_after - alloc_before} bytes"
    graph0_bits = out_buf.view(sleek.uint16).cpu().numpy().copy()
    assert np.array_equal(graph0_bits, eager0_bits), "CUDAGraph replay must match eager decode 0-bit!"

    # Steps 1..5: mutate x_gpu and kv_lens_gpu IN-PLACE on GPU without re-capturing!
    for step in range(1, 6):
        new_x_np = rng.normal(0.0, 0.8, size=(B, cfg.hidden_size)).astype(np.float32)
        new_lens_np = kv_lens_np + step  # grows 33, 34, 35, 36, 37 across block boundary (32->33)!
        x_gpu.copy_(_to_cuda_bf16(new_x_np))
        kv_lens_gpu.copy_(sleek.from_numpy(new_lens_np.astype(np.int32)).to("cuda"))
        kv_lens_e.copy_(kv_lens_gpu)
        sleek.cuda.synchronize()

        alloc_pre = sleek.cuda.memory_allocated()
        replay()
        sleek.cuda.synchronize()
        alloc_post = sleek.cuda.memory_allocated()
        assert alloc_post == alloc_pre, f"Replay step {step} allocated {alloc_post - alloc_pre} bytes!"
        graph_bits = out_buf.view(sleek.uint16).cpu().numpy().copy()

        eager_out = block.forward_decode(x_gpu, cache_e, pt_gpu, kv_lens_e)
        sleek.cuda.synchronize()
        eager_bits = eager_out.view(sleek.uint16).cpu().numpy().copy()
        assert np.array_equal(graph_bits, eager_bits), f"0-bit parity mismatch at mutated step {step}"

    g.reset()


@pytest.mark.gpu
def test_gpu_fp8_fa4_prefill_bf16_diagonal_band_0bit_causal_isolation() -> None:
    """FP8 E4M3 FA4 prefill with bf16_diagonal_band=True enforces exact 0-bit causal isolation."""
    import sleek

    B, H, T, D = 2, 8, 256, 128
    inp = make_fp8_prefill_inputs(B, H, T, D, seed=303, fast_bench=False)

    out_base = DeepSeekV3Block.forward_prefill_fp8_attn(
        inp["q_fp8"],
        inp["k_fp8"],
        inp["v_fp8"],
        q_scale=inp["q_scale"],
        k_scale=inp["k_scale"],
        v_scale=inp["v_scale"],
        v_bf16=inp["v_bf16"],
        bf16_diagonal_band=True,
    )
    sleek.cuda.synchronize()
    base_bits = out_base.view(sleek.uint16).cpu().numpy().copy()
    assert np.all(np.isfinite(_from_cuda_bf16(out_base)))

    # Mutate future tokens t >= t_cut in BOTH v_bf16 AND future v_scale blocks (+ v_fp8)
    kv_block = inp["kv_block"]
    t_cut = kv_block  # First full KV block (64 on sm_120a, 128 on sm_100f)
    v_bf16_mut_np = _from_cuda_bf16(inp["v_bf16"]).copy()
    v_bf16_mut_np[:, :, t_cut:, :] = 50.0  # Huge future perturbation
    v_bf16_mut = _to_cuda_bf16(v_bf16_mut_np)

    v_sc_mut_np = inp["v_scale_np"].copy()
    v_sc_mut_np[:, :, 1:] = 9.0  # Huge future block scale perturbation
    v_sc_mut = sleek.from_numpy(np.ascontiguousarray(v_sc_mut_np)).to("cuda")

    v_fp8_mut_np = inp["v_fp8"].view(sleek.uint8).cpu().numpy().copy()
    v_fp8_mut_np[:, :, t_cut:, :] = 120  # Large E4M3FN code in future tokens
    v_fp8_mut = sleek.from_numpy(np.ascontiguousarray(v_fp8_mut_np)).to("cuda").view(sleek.float8_e4m3fn)

    out_mut = DeepSeekV3Block.forward_prefill_fp8_attn(
        inp["q_fp8"],
        inp["k_fp8"],
        v_fp8_mut,
        q_scale=inp["q_scale"],
        k_scale=inp["k_scale"],
        v_scale=v_sc_mut,
        v_bf16=v_bf16_mut,
        bf16_diagonal_band=True,
    )
    sleek.cuda.synchronize()
    mut_bits = out_mut.view(sleek.uint16).cpu().numpy().copy()

    # Every past query row [0 .. t_cut - 1] must be 0-bit identical!
    assert np.array_equal(base_bits[:, :, :t_cut, :], mut_bits[:, :, :t_cut, :]), (
        "Causal isolation violated: mutating future v_bf16/v_scale/v_fp8 changed past query outputs!"
    )
    # Sanity check that future rows DID actually change
    assert not np.array_equal(base_bits[:, :, t_cut:, :], mut_bits[:, :, t_cut:, :])


@pytest.mark.gpu
def test_gpu_v3_layer_preset_smoke_and_cudagraph_parity() -> None:
    """Realistic v3_layer preset (D=2048, H=32, Dl=512, Dr=64, E=16, top_k=4) passes 0-bit CUDAGraph parity."""
    import sleek

    cfg = DeepSeekV3BlockConfig.v3_layer()
    block = DeepSeekV3Block.from_random(cfg, seed=2026)
    B = 8
    cache_g, pt_gpu, kv_lens_gpu, _, _, _, kv_lens_np = _setup_paged_mla_cache(
        cfg, batch_size=B, kv_len_init=64, max_seq_len=128, seed=19
    )
    cache_e = sleek.mla.MLACache.allocate(
        num_blocks=cache_g.num_blocks,
        block_size=cfg.block_size,
        d_latent=cfg.kv_lora_rank,
        d_rope=cfg.qk_rope_head_dim,
    )
    cache_e.ckv_cache.copy_(cache_g.ckv_cache)
    cache_e.kpe_cache.copy_(cache_g.kpe_cache)
    kv_lens_e = sleek.from_numpy(kv_lens_np.copy()).to("cuda")

    rng = np.random.default_rng(505)
    x_gpu = _to_cuda_bf16(rng.normal(0.0, 0.8, size=(B, cfg.hidden_size)).astype(np.float32))

    eager = block.forward_decode(x_gpu, cache_e, pt_gpu, kv_lens_e)
    sleek.cuda.synchronize()
    eager_bits = eager.view(sleek.uint16).cpu().numpy().copy()
    assert np.all(np.isfinite(_from_cuda_bf16(eager)))

    g, out_buf, replay = block.capture_decode_graph(x_gpu, cache_g, pt_gpu, kv_lens_gpu)
    out_buf.zero_()
    replay()
    sleek.cuda.synchronize()
    graph_bits = out_buf.view(sleek.uint16).cpu().numpy().copy()
    assert np.array_equal(graph_bits, eager_bits)
    g.reset()

