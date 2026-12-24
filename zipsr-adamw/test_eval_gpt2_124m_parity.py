# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Verification, PyTorch exact FP32 parity, and full-scale wall-time tests for ``eval_gpt2_124m_exact.py``.

Run torch-free checks under ``sleek-dev`` and full PyTorch parity under ``sleek-ref`` (gated via gpu_gate):
  /data/agent/sleek/venvs/sleek-dev/bin/python -m pytest -s -v zipsr-adamw/test_eval_gpt2_124m_parity.py
  /data/agent/sleek/venvs/sleek-ref/bin/python -m pytest -s -v zipsr-adamw/test_eval_gpt2_124m_parity.py
"""
from __future__ import annotations

import ast
import contextlib
import gc
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sleek
from sleek import ptx

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import eval_gpt2_124m_exact as ev
from gpt2_124m_sleek import (
    EXPECTED_MAGIC,
    N_EMBD,
    N_HEAD,
    N_LAYER,
    SEQ_LEN,
    VOCAB_SIZE,
    BinShardReader,
    GPT2Config,
    init_gpt2_124m_params,
    to_gpt2_ref_numpy_dict,
)
from host_polyak_ema import HostPolyakEMA

REF_BENCH_PATH = Path(
    "/home/agent/.gemini/antigravity-cli/brain/81b4beea-0dc8-4b25-a5df-6612ed66ae26/scratch/ref_bench_gpt2_124m_wsd_4k.py"
)


def _has_cuda() -> bool:
    try:
        return bool(sleek.cuda.is_available())
    except (OSError, RuntimeError, sleek.CudaError):
        return False


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _load_ref_bench_module() -> Any:
    if not REF_BENCH_PATH.is_file():
        pytest.skip(f"Reference benchmark not found at {REF_BENCH_PATH}")
    if "zipsr_adamw" not in sys.modules:
        with contextlib.suppress(ImportError):
            import zipsr_adamw as _za  # noqa: F401
    spec = importlib.util.spec_from_file_location("_ref_bench_gpt2_124m_eval", REF_BENCH_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_shard(path: Path, tokens_u16: np.ndarray) -> None:
    hdr = np.zeros(256, dtype=np.int32)
    hdr[0] = EXPECTED_MAGIC
    hdr[1] = 1
    hdr[2] = int(tokens_u16.size)
    with path.open("wb") as fh:
        fh.write(hdr.tobytes())
        fh.write(np.ascontiguousarray(tokens_u16, dtype=np.uint16).tobytes())


def _make_realistic_fp32_sd(seed: int = 123) -> dict[str, np.ndarray]:
    """Create a rich FP32 GPT-2 124M state dict (non-zero biases & realistic weight scales to stress every op)."""
    rng = np.random.default_rng(seed)
    d = N_EMBD
    inter = 4 * d
    proj_std = 0.02 / math.sqrt(2.0 * float(N_LAYER))
    wte = (rng.standard_normal((VOCAB_SIZE, d)) * 0.04).astype(np.float32)
    sd: dict[str, np.ndarray] = {
        "wte.weight": wte,
        "lm_head.weight": wte,
        "wpe.weight": (rng.standard_normal((SEQ_LEN, d)) * 0.03).astype(np.float32),
        "ln_f.weight": (1.0 + rng.standard_normal((d,)) * 0.1).astype(np.float32),
        "ln_f.bias": (rng.standard_normal((d,)) * 0.05).astype(np.float32),
    }
    for i in range(N_LAYER):
        p = f"blocks.{i}"
        sd[f"{p}.ln_1.weight"] = (1.0 + rng.standard_normal((d,)) * 0.1).astype(np.float32)
        sd[f"{p}.ln_1.bias"] = (rng.standard_normal((d,)) * 0.05).astype(np.float32)
        sd[f"{p}.attn.c_attn.weight"] = (rng.standard_normal((3 * d, d)) * 0.04).astype(np.float32)
        sd[f"{p}.attn.c_attn.bias"] = (rng.standard_normal((3 * d,)) * 0.03).astype(np.float32)
        sd[f"{p}.attn.c_proj.weight"] = (rng.standard_normal((d, d)) * (proj_std * 2.0)).astype(np.float32)
        sd[f"{p}.attn.c_proj.bias"] = (rng.standard_normal((d,)) * 0.02).astype(np.float32)
        sd[f"{p}.ln_2.weight"] = (1.0 + rng.standard_normal((d,)) * 0.1).astype(np.float32)
        sd[f"{p}.ln_2.bias"] = (rng.standard_normal((d,)) * 0.05).astype(np.float32)
        sd[f"{p}.mlp.c_fc.weight"] = (rng.standard_normal((inter, d)) * 0.04).astype(np.float32)
        sd[f"{p}.mlp.c_fc.bias"] = (rng.standard_normal((inter,)) * 0.03).astype(np.float32)
        sd[f"{p}.mlp.c_proj.weight"] = (rng.standard_normal((d, inter)) * (proj_std * 2.0)).astype(np.float32)
        sd[f"{p}.mlp.c_proj.bias"] = (rng.standard_normal((d,)) * 0.02).astype(np.float32)
    return sd


def _make_synthetic_lambada_items(
    n_items: int,
    *,
    seed: int = 2026,
    include_long_truncation: bool = False,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    items: list[dict[str, Any]] = []
    for i in range(n_items):
        if include_long_truncation and i == n_items - 1:
            ctx_len = 1040
            tgt_len = 3
        else:
            # Matches LAMBADA OpenAI length distribution (~82 ctx tokens mean, max ~220, 1..3 target tokens)
            ctx_len = int(np.clip(rng.normal(82.0, 28.0), 8, 220))
            tgt_len = 1 if (rng.random() < 0.78) else (2 if (rng.random() < 0.85) else 3)
        ct = rng.integers(0, VOCAB_SIZE, size=ctx_len, dtype=np.int64).tolist()
        tt = rng.integers(0, VOCAB_SIZE, size=tgt_len, dtype=np.int64).tolist()
        items.append({"ctx_toks": ct, "tgt_toks": tt, "max_len": min(SEQ_LEN, len(ct) + len(tt))})
    return items


# ---------------------------------------------------------------------------
# 1. Static / CPU Checks (Zero-PyTorch, Zero-Private-Imports, 0 B Spills)
# ---------------------------------------------------------------------------


def test_cpu_zero_torch_and_zero_private_imports() -> None:
    """``eval_gpt2_124m_exact.py`` MUST have zero ``torch`` imports and zero ``sleek._*`` imports."""
    path = HERE / "eval_gpt2_124m_exact.py"
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=path.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("torch"), f"torch import found: {alias.name}"
                assert not alias.name.startswith("sleek._"), f"private import found: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("torch"), f"torch import found: {node.module}"
            assert not node.module.startswith("sleek._"), f"private import found: {node.module}"


def test_cpu_ptx_compile_zero_spills_and_lint_all_targets() -> None:
    """All 7 exact FP32 PTX kernels compile with ``allow_spill=False, lint=True`` across sm_120a/sm_100f/sm_103f."""
    rep = ev.verify_all_kernels_compile(ev.SUPPORTED_PTX_TARGETS)
    assert set(rep.keys()) == {"sm_120a", "sm_100f", "sm_103f"}
    for tgt, kernels in rep.items():
        assert len(kernels) == 7
        for kname, st in kernels.items():
            assert st["stack_bytes"] == 0, f"{tgt}/{kname}: non-zero stack {st}"
            assert st["spill_stores"] == 0, f"{tgt}/{kname}: spill stores {st}"
            assert st["spill_loads"] == 0, f"{tgt}/{kname}: spill loads {st}"
        # Verify xent_nll_argmax_f32 uses 128-bit vectorized ld.global.v4.f32 + clean tail peel with <=64 regs
        _, xent_ptx = ev.generate_xent_nll_argmax_f32_ptx(tgt)
        assert "ld.global.v4.f32" in xent_ptx, f"{tgt}: missing ld.global.v4.f32 in xent_nll_argmax_f32"
        assert "L_TAIL:" in xent_ptx, f"{tgt}: missing scalar tail peel in xent_nll_argmax_f32"
        assert kernels["xent_nll_argmax_f32"]["regs"] <= 64
    print("\n[PTX Compile/Lint Summary]", json.dumps(rep, indent=2), flush=True)


def test_cpu_fineweb_val_packing_and_zero_csr_forward_bit_identical(tmp_path: Path) -> None:
    """Packed val_batch_size=64 matches BS=16 consume_lookahead=True token-for-token, and forward ignores CSR."""
    import sleek.autograd as ag
    from gpt2_124m_sleek import (
        build_gpt2_124m_loss_fn,
        gpt2_124m_batch_specs,
        make_gpt2_124m_static_inputs,
        prepare_gpt2_microbatch,
    )

    rng = np.random.default_rng(202612)
    shard = tmp_path / "fineweb_val_000000.bin"
    _write_synthetic_shard(shard, rng.integers(0, VOCAB_SIZE, size=200_000, dtype=np.uint16))

    # 1. Exact ref_bench BS=16 consume_lookahead=True stream vs 4x packed BS=64 stream
    r_ref = BinShardReader([shard], batch_size=16, seq_len=SEQ_LEN, consume_lookahead=True)
    ref_xs: list[np.ndarray] = []
    ref_ys: list[np.ndarray] = []
    for _ in range(8):
        x, y = r_ref.next_microbatch()
        ref_xs.append(x)
        ref_ys.append(y)
    ref_x_all = np.concatenate(ref_xs, axis=0)
    ref_y_all = np.concatenate(ref_ys, axis=0)

    r_pack = BinShardReader([shard], batch_size=16, seq_len=SEQ_LEN, consume_lookahead=True)
    packed_chunks = list(
        ev.iter_packed_fineweb_val_batches(r_pack, val_batches=8, eval_batch_size=64, seq_len=SEQ_LEN)
    )
    assert len(packed_chunks) == 2  # 4x fewer launches (8 -> 2)!
    assert all(valid_subs == 4 and rbs == 16 for _, _, valid_subs, rbs in packed_chunks)
    pack_x_all = np.concatenate([c[0] for c in packed_chunks], axis=0)
    pack_y_all = np.concatenate([c[1] for c in packed_chunks], axis=0)
    np.testing.assert_array_equal(pack_x_all, ref_x_all)
    np.testing.assert_array_equal(pack_y_all, ref_y_all)

    # 2. Non-divisible val_batches=6 -> 1 full pack (4) + 1 partial pack (2 valid + 2 padded targets=-100)
    r_pack.reset()
    partial_chunks = list(
        ev.iter_packed_fineweb_val_batches(r_pack, val_batches=6, eval_batch_size=64, seq_len=SEQ_LEN)
    )
    assert len(partial_chunks) == 2
    assert partial_chunks[0][2] == 4 and partial_chunks[1][2] == 2
    np.testing.assert_array_equal(partial_chunks[1][0][:32], np.concatenate(ref_xs[4:6], axis=0))
    np.testing.assert_array_equal(partial_chunks[1][1][:32], np.concatenate(ref_ys[4:6], axis=0))
    assert np.all(partial_chunks[1][1][32:] == -100)

    # 3. Forward-only GPT-2 loss with real CSR vs dummy zero tok_offsets/tok_pos is 100% bit-identical!
    tiny_cfg = GPT2Config(
        vocab_size=61,
        vocab_padded=64,
        n_layer=1,
        n_head=2,
        n_embd=32,
        seq_len=16,
        chunk_size=16,
        recompute_logits=True,
    )
    bs = 2
    p_cpu = init_gpt2_124m_params(tiny_cfg, seed=7, device="cpu")
    s_cpu = make_gpt2_124m_static_inputs(tiny_cfg, bs, device="cpu")
    b_specs = gpt2_124m_batch_specs(tiny_cfg, bs)
    p_specs = {
        nm: (tuple(int(d) for d in arr.shape), "bfloat16" if arr.dtype == np.uint16 else str(arr.dtype.name))
        for nm, arr in p_cpu.items()
    }
    s_specs = {nm: (tuple(int(d) for d in arr.shape), str(arr.dtype.name)) for nm, arr in s_cpu.items()}
    all_specs = {**p_specs, **s_specs, **b_specs}
    loss_fn = build_gpt2_124m_loss_fn(tiny_cfg, bs)
    step = ag.value_and_grad(
        lambda *vs: loss_fn(**{v.name: v for v in vs}),
        specs=all_specs,
        argnums=(),
        optimize=True,
        act_grad_dtype="bfloat16",
    )

    x_t = rng.integers(0, tiny_cfg.vocab_size, size=(bs, tiny_cfg.seq_len), dtype=np.int32)
    y_t = rng.integers(0, tiny_cfg.vocab_size, size=(bs, tiny_cfg.seq_len), dtype=np.int32)
    mb_csr = prepare_gpt2_microbatch(x_t, y_t, vocab_padded=tiny_cfg.vocab_padded)
    mb_zero = {
        "input_ids": mb_csr["input_ids"],
        "tok_offsets": np.zeros_like(mb_csr["tok_offsets"]),
        "tok_pos": np.zeros_like(mb_csr["tok_pos"]),
        "targets": mb_csr["targets"],
    }
    loss_csr = float(step.run_forward_numpy({**p_cpu, **s_cpu, **mb_csr}))
    loss_zero = float(step.run_forward_numpy({**p_cpu, **s_cpu, **mb_zero}))
    assert loss_csr == loss_zero, f"Forward-only loss differed with vs without CSR: {loss_csr} != {loss_zero}"

    # Verify default lm_head_chunk_tokens helper on CPU
    assert ev._default_lm_head_chunk_tokens("cpu") == 2048


def test_cpu_state_dict_normalization_and_volume_loaders(tmp_path: Path) -> None:
    """Verify fused c_attn, split q/k/v_proj, padded 50304 wte, BF16 u16, HostPolyakEMA, and /data loaders."""
    cfg = GPT2Config(precision_mode="bf16")
    sleek_cpu = init_gpt2_124m_params(cfg, seed=7, device="cpu")
    ref_sd = to_gpt2_ref_numpy_dict(sleek_cpu, cfg)

    norm_from_ref = ev.normalize_gpt2_state_dict(ref_sd, cfg)
    norm_from_sleek = ev.normalize_gpt2_state_dict(sleek_cpu, cfg)
    assert norm_from_ref["wte.weight"].shape == (VOCAB_SIZE, N_EMBD)
    assert set(norm_from_ref.keys()) == set(norm_from_sleek.keys())
    for k in norm_from_ref:
        np.testing.assert_array_equal(norm_from_ref[k], norm_from_sleek[k])

    # Explicitly verify split q_proj/k_proj/v_proj state-dict layout ingestion too!
    split_sd: dict[str, np.ndarray] = {}
    for k, v in ref_sd.items():
        if k.endswith(".attn.c_attn.weight"):
            prefix = k[: -len(".attn.c_attn.weight")]
            split_sd[f"{prefix}.attn.q_proj.weight"] = v[0:N_EMBD].copy()
            split_sd[f"{prefix}.attn.k_proj.weight"] = v[N_EMBD : 2 * N_EMBD].copy()
            split_sd[f"{prefix}.attn.v_proj.weight"] = v[2 * N_EMBD : 3 * N_EMBD].copy()
        elif k.endswith(".attn.c_attn.bias"):
            prefix = k[: -len(".attn.c_attn.bias")]
            split_sd[f"{prefix}.attn.q_proj.bias"] = v[0:N_EMBD].copy()
            split_sd[f"{prefix}.attn.k_proj.bias"] = v[N_EMBD : 2 * N_EMBD].copy()
            split_sd[f"{prefix}.attn.v_proj.bias"] = v[2 * N_EMBD : 3 * N_EMBD].copy()
        else:
            split_sd[k] = v.copy()
    norm_from_split = ev.normalize_gpt2_state_dict(split_sd, cfg)
    for k in norm_from_ref:
        np.testing.assert_array_equal(norm_from_ref[k], norm_from_split[k])

    # Verify HostPolyakEMA FP32 shadow dict ingestion (split q/k/v + 50304 wte)
    with HostPolyakEMA(sleek_cpu, mode="polyak_window", window_size=4, use_background_thread=False) as ema:
        ema.update(step=1)
        ema_sd = ema.get_ema_params_f32()
    norm_from_ema = ev.normalize_gpt2_state_dict(ema_sd, cfg)
    for k in norm_from_ref:
        np.testing.assert_allclose(norm_from_ema[k], norm_from_ref[k], atol=0.0, rtol=0.0)

    # Verify Modal Volume /data JSON + NPY loader formats
    lam_json = tmp_path / "lambada_openai_gpt2.json"
    lam_json.write_text(
        json.dumps(
            {
                "dataset": "EleutherAI/lambada_openai",
                "num_items": 2,
                "items": [
                    {"index": 0, "context_tokens": [10, 20, 30], "target_tokens": [40], "full_tokens": [10, 20, 30, 40]},
                    {"index": 1, "context_tokens": [5, 6], "target_tokens": [7, 8], "full_tokens": [5, 6, 7, 8]},
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded_lam = ev.load_lambada_openai_json(lam_json)
    assert len(loaded_lam) == 2
    assert loaded_lam[0] == {"ctx_toks": [10, 20, 30], "tgt_toks": [40], "max_len": 4}
    assert loaded_lam[1] == {"ctx_toks": [5, 6], "tgt_toks": [7, 8], "max_len": 4}

    wt_npy = tmp_path / "wikitext103_raw_val_gpt2.npy"
    np.save(wt_npy, np.asarray([11, 22, 33, 50254], dtype=np.uint16))
    loaded_wt = ev.load_wikitext103_tokens_npy(wt_npy)
    assert loaded_wt.dtype == np.int32
    np.testing.assert_array_equal(loaded_wt, np.asarray([11, 22, 33, 50254], dtype=np.int32))


# ---------------------------------------------------------------------------
# 2. Torch-Free GPU Unit & Self-Consistency Tests (Runs in sleek-dev & sleek-ref)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_gpu_torch_free_kernels_and_self_consistency(tmp_path: Path) -> None:
    """Verify every PTX kernel vs NumPy FP64 oracle, batched-vs-unbatched parity, and CUDA-Graphed FineWeb val."""
    target = ptx.resolve_target()
    assert target is not None
    ks = ev._get_compiled_kernels(target)
    stream = sleek.cuda.current_stream()
    rng = np.random.default_rng(999)

    # 2a. sgemm_f32_nt_bias: test aligned (K=768, N=2304), unaligned vocab (N=50257), and non-mult-of-4 (K=73, N=131)
    for m, n, k, use_bias in [(37, 131, 73, True), (65, 257, 64, False), (19, VOCAB_SIZE, 64, False)]:
        a_np = rng.standard_normal((m, k)).astype(np.float32)
        b_np = rng.standard_normal((n, k)).astype(np.float32)
        bias_np = rng.standard_normal((n,)).astype(np.float32) if use_bias else None
        ref = a_np.astype(np.float64) @ b_np.astype(np.float64).T
        if bias_np is not None:
            ref = ref + bias_np.astype(np.float64)[None, :]

        a_g = sleek.from_numpy(a_np).to("cuda")
        b_g = sleek.from_numpy(b_np).to("cuda")
        bias_g = sleek.from_numpy(bias_np).to("cuda") if bias_np is not None else None
        c_g = ptx.alloc_empty((m, n), sleek.float32, device="cuda")
        ks["sgemm_f32_nt_bias"].launch(
            ((m + 63) // 64, (n + 127) // 128, 1) if n > m else ((n + 127) // 128, (m + 63) // 64, 1),
            (256, 1, 1),
            [
                ("u64", int(a_g.data_ptr())),
                ("u64", int(b_g.data_ptr())),
                ("u64", int(bias_g.data_ptr()) if bias_g is not None else 0),
                ("u64", int(c_g.data_ptr())),
                ("u32", m),
                ("u32", n),
                ("u32", k),
                ("u32", 1 if n > m else 0),
            ],
            stream=stream,
        )
        sleek.cuda.synchronize()
        c_np = c_g.cpu().numpy()
        max_err = float(np.max(np.abs(c_np.astype(np.float64) - ref)))
        assert max_err < 1e-4, f"sgemm ({m},{n},{k},bias={use_bias}) max_err={max_err}"

    # 2b. layernorm_f32
    x_ln = (rng.standard_normal((17, N_EMBD)) * 2.5 + 0.7).astype(np.float32)
    w_ln = (1.0 + rng.standard_normal((N_EMBD,)) * 0.2).astype(np.float32)
    b_ln = (rng.standard_normal((N_EMBD,)) * 0.2).astype(np.float32)
    x64 = x_ln.astype(np.float64)
    mean64 = x64.mean(axis=-1, keepdims=True)
    var64 = np.mean((x64 - mean64) ** 2, axis=-1, keepdims=True)
    ref_ln = ((x64 - mean64) / np.sqrt(var64 + 1e-5)) * w_ln.astype(np.float64) + b_ln.astype(np.float64)
    x_g = sleek.from_numpy(x_ln).to("cuda")
    w_g = sleek.from_numpy(w_ln).to("cuda")
    b_g = sleek.from_numpy(b_ln).to("cuda")
    y_g = ptx.alloc_empty(x_ln.shape, sleek.float32, device="cuda")
    ks["layernorm_f32"].launch(
        (17, 1, 1),
        (256, 1, 1),
        [
            ("u64", int(x_g.data_ptr())),
            ("u64", int(w_g.data_ptr())),
            ("u64", int(b_g.data_ptr())),
            ("u64", int(y_g.data_ptr())),
            ("u32", N_EMBD),
            ("f32", 1e-5),
        ],
        stream=stream,
    )
    sleek.cuda.synchronize()
    ln_err = float(np.max(np.abs(y_g.cpu().numpy().astype(np.float64) - ref_ln)))
    assert ln_err < 2e-6, f"layernorm_f32 max_err={ln_err}"

    # 2c. gelu_tanh_f32 (wide range including extreme negative/positive)
    x_gelu = np.concatenate(
        [np.linspace(-20.0, 20.0, 4096, dtype=np.float32), np.asarray([-100.0, -50.0, 0.0, 50.0, 100.0], dtype=np.float32)]
    )
    x_g64 = x_gelu.astype(np.float64)
    ref_gelu = 0.5 * x_g64 * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x_g64 + 0.044715 * (x_g64**3))))
    xg_g = sleek.from_numpy(x_gelu).to("cuda")
    yg_g = ptx.alloc_empty(x_gelu.shape, sleek.float32, device="cuda")
    ks["gelu_tanh_f32"].launch(
        ((x_gelu.size + 255) // 256, 1, 1),
        (256, 1, 1),
        [("u64", int(xg_g.data_ptr())), ("u64", int(yg_g.data_ptr())), ("u32", int(x_gelu.size))],
        stream=stream,
    )
    sleek.cuda.synchronize()
    gelu_out = yg_g.cpu().numpy()
    assert np.all(np.isfinite(gelu_out))
    gelu_err = float(np.max(np.abs(gelu_out.astype(np.float64) - ref_gelu)))
    assert gelu_err < 2e-6, f"gelu_tanh_f32 max_err={gelu_err}"

    # 2d. causal_math_sdpa_f32 vs FP64 NumPy reference (T=75 non-multiple-of-32, B=2, H=12)
    b_s, t_s, h_s, dh = 2, 75, N_HEAD, 64
    d_s = h_s * dh
    qkv_np = (rng.standard_normal((b_s, t_s, 3 * d_s)) * 0.5).astype(np.float32)
    q64 = qkv_np[:, :, 0:d_s].reshape(b_s, t_s, h_s, dh).transpose(0, 2, 1, 3).astype(np.float64)
    k64 = qkv_np[:, :, d_s : 2 * d_s].reshape(b_s, t_s, h_s, dh).transpose(0, 2, 1, 3).astype(np.float64)
    v64 = qkv_np[:, :, 2 * d_s : 3 * d_s].reshape(b_s, t_s, h_s, dh).transpose(0, 2, 1, 3).astype(np.float64)
    att = (q64 @ np.swapaxes(k64, -2, -1)) * (1.0 / math.sqrt(64.0))
    mask = np.triu(np.full((t_s, t_s), -np.inf, dtype=np.float64), k=1)
    att = att + mask
    att = att - np.max(att, axis=-1, keepdims=True)
    probs = np.exp(att)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    ref_sdpa = (probs @ v64).transpose(0, 2, 1, 3).reshape(b_s, t_s, d_s)

    qkv_g = sleek.from_numpy(qkv_np).to("cuda")
    out_g = ptx.alloc_empty((b_s, t_s, d_s), sleek.float32, device="cuda")
    ks["causal_math_sdpa_f32"].launch(
        ((t_s + 31) // 32, h_s, b_s),
        (256, 1, 1),
        [("u64", int(qkv_g.data_ptr())), ("u64", int(out_g.data_ptr())), ("u32", t_s), ("u32", h_s)],
        stream=stream,
    )
    sleek.cuda.synchronize()
    sdpa_err = float(np.max(np.abs(out_g.cpu().numpy().astype(np.float64) - ref_sdpa)))
    assert sdpa_err < 2e-6, f"causal_math_sdpa_f32 max_err={sdpa_err}"

    # 2e. xent_nll_argmax_f32: exact NLL, lowest-index argmax tie-break, -1 skip target, and nonfinite flag
    m_x, v_x = 9, VOCAB_SIZE
    logits_np = (rng.standard_normal((m_x, v_x)) * 3.0).astype(np.float32)
    # Create exact tie in row 0 at indices 123 and 40000 -> lowest index 123 must win!
    logits_np[0, :] = np.minimum(logits_np[0, :], 5.0)
    logits_np[0, 123] = 12.5
    logits_np[0, 40000] = 12.5
    tgts_np = rng.integers(0, v_x, size=(m_x,), dtype=np.int32)
    tgts_np[-1] = -1  # skipped target

    l64 = logits_np.astype(np.float64)
    mx64 = np.max(l64, axis=-1, keepdims=True)
    lse64 = mx64[:, 0] + np.log(np.sum(np.exp(l64 - mx64), axis=-1))
    ref_nll = np.array([0.0 if tgts_np[r] < 0 else lse64[r] - l64[r, tgts_np[r]] for r in range(m_x)], dtype=np.float64)
    ref_arg = np.argmax(logits_np, axis=-1).astype(np.int32)

    lg_g = sleek.from_numpy(logits_np).to("cuda")
    tg_g = sleek.from_numpy(tgts_np).to("cuda")
    nll_g = ptx.alloc_empty((m_x,), sleek.float32, device="cuda")
    arg_g = ptx.alloc_empty((m_x,), sleek.int32, device="cuda")
    nf_g = sleek.zeros((1,), dtype=sleek.uint32, device="cuda")
    ks["xent_nll_argmax_f32"].launch(
        (m_x, 1, 1),
        (256, 1, 1),
        [
            ("u64", int(lg_g.data_ptr())),
            ("u64", int(tg_g.data_ptr())),
            ("u64", int(nll_g.data_ptr())),
            ("u64", int(arg_g.data_ptr())),
            ("u64", int(nf_g.data_ptr())),
            ("u32", v_x),
        ],
        stream=stream,
    )
    sleek.cuda.synchronize()
    nll_err = float(np.max(np.abs(nll_g.cpu().numpy().astype(np.float64) - ref_nll)))
    assert nll_err < 2e-6, f"xent_nll_argmax_f32 max_err={nll_err}"
    np.testing.assert_array_equal(arg_g.cpu().numpy(), ref_arg)
    assert int(arg_g.cpu().numpy()[0]) == 123
    assert int(nf_g.cpu().numpy()[0]) == 0

    # Inject NaN into the target=-1 row to verify nonfinite detection covers ALL rows
    logits_nf = logits_np.copy()
    logits_nf[-1, v_x - 1] = np.float32("nan")
    lg_nf_g = sleek.from_numpy(logits_nf).to("cuda")
    nf_g.zero_()
    ks["xent_nll_argmax_f32"].launch(
        (m_x, 1, 1),
        (256, 1, 1),
        [
            ("u64", int(lg_nf_g.data_ptr())),
            ("u64", int(tg_g.data_ptr())),
            ("u64", int(nll_g.data_ptr())),
            ("u64", int(arg_g.data_ptr())),
            ("u64", int(nf_g.data_ptr())),
            ("u32", v_x),
        ],
        stream=stream,
    )
    sleek.cuda.synchronize()
    assert int(nf_g.cpu().numpy()[0]) == 1

    # 2f. End-to-end torch-free eval_state_dict (LAMBADA + WT103 + CUDA-Graphed FineWeb val + HostPolyakEMA)
    sd = _make_realistic_fp32_sd(seed=42)
    lam_items = _make_synthetic_lambada_items(20, seed=101, include_long_truncation=True)
    wt_toks = rng.integers(0, VOCAB_SIZE, size=4 * SEQ_LEN + 100, dtype=np.uint16)

    shard = tmp_path / "fineweb_val_000000.bin"
    _write_synthetic_shard(shard, rng.integers(0, VOCAB_SIZE, size=32768, dtype=np.uint16))
    val_reader = BinShardReader([shard], batch_size=2, seq_len=SEQ_LEN)

    res = ev.eval_state_dict(
        sd,
        val_reader=val_reader,
        val_batches=3,
        lambada_items=lam_items,
        wt103_tokens=wt_toks,
        lambada_bs=8,
        wt103_bs=2,
    )
    assert math.isfinite(res["fineweb_val_loss"])
    assert math.isfinite(res["lambada_ppl"])
    assert math.isfinite(res["wikitext103_val_ppl"])
    assert res["lambada_nonfinite_logits"] == 0
    assert res["lambada_max_batched_diff"] < 1e-5, f"batched diff too high: {res['lambada_max_batched_diff']}"

    # Verify FineWebValEvaluator in-place reload across two distinct weight dicts (live vs EMA, zero re-capture)
    cfg = GPT2Config(precision_mode="bf16")
    live_params = init_gpt2_124m_params(cfg, seed=11, device="cuda")
    with HostPolyakEMA(live_params, mode="edm2_power", sigma_rel=0.10, use_background_thread=False) as ema:
        ema.update(step=1)
        ema_sd = ema.get_ema_params_f32()

    with ev.FineWebValEvaluator(batch_size=2, cfg=cfg, device="cuda") as fw_ev:
        fw_ev.load_state_dict(live_params)
        r1 = fw_ev.eval_batches(val_reader, val_batches=2, use_csr=False)
        r1_csr = fw_ev.eval_batches(val_reader, val_batches=2, use_csr=True)
        # Forward-only FineWeb val loss MUST be bit-identical with vs without CSR!
        assert r1["fineweb_val_loss"] == r1_csr["fineweb_val_loss"]
        fw_ev.load_state_dict(ema_sd)
        r2 = fw_ev.eval_batches(val_reader, val_batches=2)
        # Single snapshot EMA equals live weights -> identical loss!
        assert abs(r1["fineweb_val_loss"] - r2["fineweb_val_loss"]) < 1e-6

    # Verify 2x batch packing (eval_batch_size=4 over reader_bs=2) matches BS=2 exact mean
    with ev.FineWebValEvaluator(batch_size=4, cfg=cfg, device="cuda") as fw_ev4:
        fw_ev4.load_state_dict(live_params)
        r_pack = fw_ev4.eval_batches(val_reader, val_batches=2, use_csr=False)
        assert r_pack["fineweb_val_graph_launches"] == 1
        assert r_pack["fineweb_val_pack_factor"] == 2
        assert abs(r_pack["fineweb_val_loss"] - r1["fineweb_val_loss"]) < 1e-4

    print(
        f"\n[Torch-Free Self-Consistency PASS] sgemm/ln/gelu/sdpa/xent max_errs: "
        f"ln={ln_err:.2e} gelu={gelu_err:.2e} sdpa={sdpa_err:.2e} xent={nll_err:.2e} "
        f"lambada_batched_diff={res['lambada_max_batched_diff']:.2e}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 3. Head-to-Head Parity vs PyTorch GPT2Small124M (use_math_sdpa=True, TF32 OFF)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (_has_cuda() and _has_torch()), reason="CUDA GPU + PyTorch (sleek-ref) required")
def test_gpu_head_to_head_parity_vs_pytorch_ref(tmp_path: Path) -> None:
    """Head-to-head parity against ``ref_bench_gpt2_124m_wsd_4k.py`` GPT2Small124M (FP32 MATH SDPA, allow_tf32=False)."""
    import torch
    import torch.nn.functional as F

    ref_mod = _load_ref_bench_module()
    device = torch.device("cuda:0")

    prev_mm_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cd_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        # 3a. Component check: gelu_tanh_f32 vs PyTorch F.gelu(..., approximate="tanh")
        target = ptx.resolve_target()
        assert target is not None
        ks = ev._get_compiled_kernels(target)
        x_gelu = np.linspace(-12.0, 12.0, 8192, dtype=np.float32)
        xg_pt = torch.from_numpy(x_gelu).to(device)
        yg_pt = F.gelu(xg_pt, approximate="tanh").cpu().numpy()
        xg_sl = sleek.from_numpy(x_gelu).to("cuda")
        yg_sl = ptx.alloc_empty(x_gelu.shape, sleek.float32, device="cuda")
        ks["gelu_tanh_f32"].launch(
            ((x_gelu.size + 255) // 256, 1, 1),
            (256, 1, 1),
            [("u64", int(xg_sl.data_ptr())), ("u64", int(yg_sl.data_ptr())), ("u32", int(x_gelu.size))],
            stream=sleek.cuda.current_stream(),
        )
        sleek.cuda.synchronize()
        gelu_pt_diff = float(np.max(np.abs(yg_sl.cpu().numpy() - yg_pt)))
        assert gelu_pt_diff < 1e-6, f"gelu_tanh_f32 vs PyTorch max_abs_diff={gelu_pt_diff}"

        # 3b. Component check: causal_math_sdpa_f32 vs PyTorch FP32 MATH SDPA (T=257, B=2, H=12)
        rng = np.random.default_rng(202604)
        b_a, t_a, h_a, dh = 2, 257, N_HEAD, 64
        d_a = h_a * dh
        qkv_np = (rng.standard_normal((b_a, t_a, 3 * d_a)) * 0.4).astype(np.float32)
        qkv_pt = torch.from_numpy(qkv_np).to(device)
        q_pt, k_pt, v_pt = qkv_pt.split(d_a, dim=2)
        q_pt = q_pt.view(b_a, t_a, h_a, dh).transpose(1, 2)
        k_pt = k_pt.view(b_a, t_a, h_a, dh).transpose(1, 2)
        v_pt = v_pt.view(b_a, t_a, h_a, dh).transpose(1, 2)
        att_pt = torch.matmul(q_pt, k_pt.transpose(-2, -1)) * (1.0 / math.sqrt(float(dh)))
        mask_pt = torch.triu(torch.full((t_a, t_a), float("-inf"), device=device, dtype=torch.float32), diagonal=1)
        y_sdpa_pt = torch.matmul(F.softmax(att_pt + mask_pt, dim=-1), v_pt).transpose(1, 2).contiguous().view(b_a, t_a, d_a).cpu().numpy()

        qkv_sl = sleek.from_numpy(qkv_np).to("cuda")
        out_sl = ptx.alloc_empty((b_a, t_a, d_a), sleek.float32, device="cuda")
        ks["causal_math_sdpa_f32"].launch(
            ((t_a + 31) // 32, h_a, b_a),
            (256, 1, 1),
            [("u64", int(qkv_sl.data_ptr())), ("u64", int(out_sl.data_ptr())), ("u32", t_a), ("u32", h_a)],
            stream=sleek.cuda.current_stream(),
        )
        sleek.cuda.synchronize()
        sdpa_pt_diff = float(np.max(np.abs(out_sl.cpu().numpy() - y_sdpa_pt)))
        assert sdpa_pt_diff < 1e-5, f"causal_math_sdpa_f32 vs PyTorch max_abs_diff={sdpa_pt_diff}"

        # 3c. Full 12L GPT-2 124M forward logits parity (both B=4,T=128 and B=2,T=1024)
        ref_sd_np = _make_realistic_fp32_sd(seed=31415)
        pt_sd = {k: torch.from_numpy(v.copy()) for k, v in ref_sd_np.items()}
        pt_model = ref_mod.GPT2Small124M(chunked_ce_tokens=0, use_math_sdpa=True)
        pt_model.mixed_emb32 = False
        pt_model.load_state_dict(pt_sd, strict=True)
        pt_model.eval().to(device)

        with ev.GPT2ExactFP32Engine(device="cuda") as eng:
            eng.load_state_dict(ref_sd_np)
            logit_metrics: list[tuple[tuple[int, int], float, float]] = []
            for shape in ((4, 128), (2, SEQ_LEN)):
                tok_np = rng.integers(0, VOCAB_SIZE, size=shape, dtype=np.int32)
                with torch.no_grad():
                    lg_pt, _ = pt_model(torch.from_numpy(tok_np.astype(np.int64)).to(device), targets=None)
                assert lg_pt is not None
                lg_pt_np = lg_pt.detach().float().cpu().numpy()
                del lg_pt
                torch.cuda.empty_cache()
                lg_sl_np = eng.forward_logits(tok_np)

                max_diff = float(np.max(np.abs(lg_sl_np - lg_pt_np)))
                a64 = lg_sl_np.ravel().astype(np.float64)
                b64 = lg_pt_np.ravel().astype(np.float64)
                cos = float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))
                logit_metrics.append((shape, max_diff, cos))
                assert max_diff < 2e-4, f"logits {shape} max_abs_diff={max_diff}"
                assert cos > 0.999999, f"logits {shape} cos={cos}"

            # 3d. Synthetic LAMBADA (96 items, max_len<=224 matching real LAMBADA) + WikiText-103 (16 chunks) + FineWeb val (4 batches)
            lam_items = _make_synthetic_lambada_items(96, seed=777, include_long_truncation=False)
            # Also force an exact-hit example by aligning target token to model's argmax!
            probe_toks = np.asarray(lam_items[0]["ctx_toks"] + lam_items[0]["tgt_toks"], dtype=np.int32).reshape(1, -1)
            probe_logits = eng.forward_logits(probe_toks)
            ctx_l0 = len(lam_items[0]["ctx_toks"])
            lam_items[0]["tgt_toks"] = [int(np.argmax(probe_logits[0, ctx_l0 - 1]))]
            lam_items[0]["max_len"] = min(SEQ_LEN, ctx_l0 + 1)

            # Separate >1024 truncation parity items (run with lambada_bs=4 so PyTorch doesn't OOM on [32,1024,50257])
            lam_trunc_items = _make_synthetic_lambada_items(4, seed=888, include_long_truncation=True)

            wt_toks = rng.integers(0, VOCAB_SIZE, size=16 * SEQ_LEN + 500, dtype=np.int64)

            shard = tmp_path / "fineweb_val_000000.bin"
            _write_synthetic_shard(shard, rng.integers(0, VOCAB_SIZE, size=65536, dtype=np.uint16))

        # Close Sleek engine while PyTorch ref_mod.eval_state_dict runs to keep peak VRAM low
        class _PtValReaderAdapter:
            def __init__(self, path: Path, bs: int) -> None:
                self._r = BinShardReader([path], batch_size=bs, seq_len=SEQ_LEN)

            def reset(self) -> None:
                self._r.reset()

            def next_microbatch(self, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
                x_np, y_np = self._r.next_microbatch()
                return (
                    torch.from_numpy(x_np.astype(np.int64)).to(dev),
                    torch.from_numpy(y_np.astype(np.int64)).to(dev),
                )

        pt_val_reader = _PtValReaderAdapter(shard, bs=4)
        # Compute exact unrounded PyTorch WT103 & FP32 FineWeb val on pt_model before deleting it
        with torch.no_grad():
            wt_nll_pt = 0.0
            wt_toks_pt = 0
            for c_start in range(0, 16, 8):
                xs = [wt_toks[ci * SEQ_LEN : (ci + 1) * SEQ_LEN] for ci in range(c_start, c_start + 8)]
                ys = [wt_toks[ci * SEQ_LEN + 1 : (ci + 1) * SEQ_LEN + 1] for ci in range(c_start, c_start + 8)]
                xt = torch.from_numpy(np.stack(xs)).to(device)
                yt = torch.from_numpy(np.stack(ys)).to(device)
                lg, _ = pt_model(xt, targets=None)
                assert lg is not None
                wt_nll_pt += float(F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), yt.reshape(-1), reduction="sum").item())
                wt_toks_pt += int(yt.numel())
            pt_wt_ppl_exact = math.exp(wt_nll_pt / float(wt_toks_pt))

            pt_val_reader.reset()
            fw_fp32_pt = 0.0
            for _ in range(4):
                vx, vy = pt_val_reader.next_microbatch(device)
                _, vloss = pt_model(vx, vy)
                assert vloss is not None
                fw_fp32_pt += float(vloss.item())
            fw_fp32_pt /= 4.0

        del pt_model
        gc.collect()
        torch.cuda.empty_cache()

        pt_res = ref_mod.eval_state_dict(
            pt_sd,
            val_reader=pt_val_reader,
            val_batches=4,
            lambada_items=lam_items,
            wt103_tokens=wt_toks,
            device=device,
            lambada_bs=32,
        )
        pt_trunc_res = ref_mod.eval_state_dict(
            pt_sd,
            val_reader=pt_val_reader,
            val_batches=1,
            lambada_items=lam_trunc_items,
            wt103_tokens=None,
            device=device,
            lambada_bs=4,
        )
        torch.cuda.empty_cache()

        with ev.GPT2ExactFP32Engine(device="cuda") as eng:
            eng.load_state_dict(ref_sd_np)
            sl_val_reader = BinShardReader([shard], batch_size=4, seq_len=SEQ_LEN)
            sl_lam = eng.eval_lambada_openai(lam_items, batch_size=32)
            sl_lam_trunc = eng.eval_lambada_openai(lam_trunc_items, batch_size=4)
            sl_wt = eng.eval_wikitext103(wt_toks, batch_size=8)
            sl_fw_fp32 = eng.eval_fineweb_val_fp32(sl_val_reader, val_batches=4)
        sl_fw_bf16 = ev.eval_fineweb_val_bf16(ref_sd_np, sl_val_reader, val_batches=4)

        lam_ppl_diff_rounded = abs(round(sl_lam["lambada_ppl"], 4) - pt_res["lambada_ppl"])
        lam_nll_diff = abs(sl_lam["lambada_mean_word_nll"] - pt_res["lambada_mean_word_nll"])
        lam_trunc_nll_diff = abs(sl_lam_trunc["lambada_mean_word_nll"] - pt_trunc_res["lambada_mean_word_nll"])
        wt_ppl_diff_exact = abs(sl_wt["wikitext103_val_ppl"] - pt_wt_ppl_exact)
        wt_ppl_diff_rounded = abs(round(sl_wt["wikitext103_val_ppl"], 4) - pt_res["wikitext103_val_ppl"])
        fw_bf16_diff = abs(sl_fw_bf16["fineweb_val_loss"] - pt_res["fineweb_val_loss"])
        fw_fp32_diff = abs(sl_fw_fp32["fineweb_val_loss"] - fw_fp32_pt)

        print(
            "\n[GPT-2 124M Exact FP32 Evaluator vs PyTorch GPT2Small124M(use_math_sdpa=True, TF32=OFF)]\n"
            f"  gelu_tanh_f32 max_abs_diff:        {gelu_pt_diff:.3e}\n"
            f"  causal_math_sdpa_f32 max_abs_diff: {sdpa_pt_diff:.3e}\n"
            + "".join(
                f"  logits {shp}: max_abs_diff={md:.3e}  cos={cs:.9f}\n"
                for shp, md, cs in logit_metrics
            )
            + f"  LAMBADA (96 items): sleek_ppl={sl_lam['lambada_ppl']:.6f}  pt_ppl={pt_res['lambada_ppl']:.4f}  "
            f"|diff_rounded|={lam_ppl_diff_rounded:.2e}  |nll_diff|={lam_nll_diff:.2e}  "
            f"hits={sl_lam['lambada_exact_hits']}/{pt_res['lambada_exact_hits']}  "
            f"batched_diff={sl_lam['lambada_max_batched_diff']:.2e}\n"
            f"  LAMBADA (>1024 trunc, 4 items): |nll_diff|={lam_trunc_nll_diff:.2e}  "
            f"hits={sl_lam_trunc['lambada_exact_hits']}/{pt_trunc_res['lambada_exact_hits']}\n"
            f"  WikiText-103 (16 chunks): sleek_ppl={sl_wt['wikitext103_val_ppl']:.6f}  "
            f"pt_ppl={pt_wt_ppl_exact:.6f}  |diff_exact|={wt_ppl_diff_exact:.2e}  "
            f"|diff_rounded|={wt_ppl_diff_rounded:.2e}\n"
            f"  FineWeb val (BF16 graphed): sleek={sl_fw_bf16['fineweb_val_loss']:.6f}  "
            f"pt_autocast={pt_res['fineweb_val_loss']:.6f}  |diff|={fw_bf16_diff:.3e}\n"
            f"  FineWeb val (FP32 exact):   sleek={sl_fw_fp32['fineweb_val_loss']:.6f}  "
            f"pt_fp32={fw_fp32_pt:.6f}  |diff|={fw_fp32_diff:.3e}",
            flush=True,
        )

        # Strict assertions
        assert sl_lam["lambada_nonfinite_logits"] == 0
        assert sl_lam["lambada_exact_hits"] == pt_res["lambada_exact_hits"]
        assert sl_lam["lambada_exact_hits"] >= 1, "expected at least 1 forced exact hit"
        assert sl_lam["lambada_max_batched_diff"] < 1e-5
        assert lam_nll_diff < 5e-6, f"LAMBADA mean NLL diff too large: {lam_nll_diff}"
        assert lam_trunc_nll_diff < 1e-5, f"LAMBADA truncation mean NLL diff too large: {lam_trunc_nll_diff}"
        assert sl_lam_trunc["lambada_exact_hits"] == pt_trunc_res["lambada_exact_hits"]
        assert abs(sl_wt["wikitext103_mean_nll"] - (wt_nll_pt / float(wt_toks_pt))) < 5e-6
        assert fw_fp32_diff < 2e-5, f"FineWeb FP32 val diff too large: {fw_fp32_diff}"
        assert fw_bf16_diff < 5e-3, f"FineWeb BF16 val diff too large: {fw_bf16_diff}"

        # 3e. Trained-regime PPL (~15-35) absolute PPL parity test (< 1e-4 PPL!)
        # Boost logits slightly along target tokens by scaling wte[target] direction or testing realistic NLL ~3.2
        sd_trained = _make_realistic_fp32_sd(seed=9876)
        # Scale down wte slightly so softmax entropy isn't 100k, or align a small realistic subset with NLL ~3.0
        # Using a realistic trained-like checkpoint with moderate logit scale: set ln_f.weight *= 1.5 and align
        # a controlled subset of tokens to produce PPL ~20-40 so we test exact |ppl_sleek - ppl_torch| < 1e-4!
        sd_trained["wte.weight"] = sd_trained["wte.weight"].copy()
        sd_trained["lm_head.weight"] = sd_trained["wte.weight"]
        # Give tokens 0..63 a structured subspace so predictions have PPL ~20-40 (exact trained GPT-2 124M regime!)
        rng_tr = np.random.default_rng(5555)
        sub_dir = rng_tr.standard_normal((N_EMBD,)).astype(np.float32)
        sub_dir /= np.linalg.norm(sub_dir)
        sd_trained["ln_f.bias"] = (sub_dir * 4.0).astype(np.float32)
        sd_trained["wte.weight"][:32] += (sub_dir[None, :] * 3.0).astype(np.float32)

        lam_tr = [
            {
                "ctx_toks": rng_tr.integers(0, VOCAB_SIZE, size=int(rng_tr.integers(16, 128))).tolist(),
                "tgt_toks": [int(rng_tr.integers(0, 32))],
                "max_len": 129,
            }
            for _ in range(64)
        ]
        for it in lam_tr:
            it["max_len"] = len(it["ctx_toks"]) + len(it["tgt_toks"])
        wt_tr = rng_tr.integers(0, 32, size=8 * SEQ_LEN + 10, dtype=np.int64)

        pt_sd_tr = {k: torch.from_numpy(v.copy()) for k, v in sd_trained.items()}
        pt_tr = ref_mod.GPT2Small124M(chunked_ce_tokens=0, use_math_sdpa=True)
        pt_tr.mixed_emb32 = False
        pt_tr.load_state_dict(pt_sd_tr, strict=True)
        pt_tr.eval().to(device)
        with torch.no_grad():
            # PyTorch trained-regime LAMBADA
            order = sorted(range(len(lam_tr)), key=lambda i: lam_tr[i]["max_len"])
            pt_tr_nll = 0.0
            pt_tr_hits = 0
            for bs_i in range(0, len(lam_tr), 32):
                idxs = order[bs_i : bs_i + 32]
                seqs = [lam_tr[ii]["ctx_toks"] + lam_tr[ii]["tgt_toks"] for ii in idxs]
                clens = [len(lam_tr[ii]["ctx_toks"]) for ii in idxs]
                tlens = [len(lam_tr[ii]["tgt_toks"]) for ii in idxs]
                ml = max(len(s) for s in seqs)
                tt = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
                for j, s in enumerate(seqs):
                    tt[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                lg, _ = pt_tr(tt, targets=None)
                assert lg is not None
                sl = lg[:, :-1, :].float()
                st = tt[:, 1:]
                fl = F.cross_entropy(sl.reshape(-1, sl.size(-1)), st.reshape(-1), reduction="none").view(len(seqs), ml - 1)
                pr = sl.argmax(dim=-1)
                for j in range(len(seqs)):
                    s_i = clens[j] - 1
                    e_i = s_i + tlens[j]
                    pt_tr_nll += float(fl[j, s_i:e_i].sum().item())
                    pt_tr_hits += int((pr[j, s_i:e_i] == st[j, s_i:e_i]).all().item())
            pt_tr_lam_ppl = math.exp(pt_tr_nll / float(len(lam_tr)))

            # PyTorch trained-regime WT103
            xs = [wt_tr[ci * SEQ_LEN : (ci + 1) * SEQ_LEN] for ci in range(8)]
            ys = [wt_tr[ci * SEQ_LEN + 1 : (ci + 1) * SEQ_LEN + 1] for ci in range(8)]
            lg_w, _ = pt_tr(torch.from_numpy(np.stack(xs)).to(device), targets=None)
            assert lg_w is not None
            yt_w = torch.from_numpy(np.stack(ys)).to(device)
            pt_tr_wt_ppl = math.exp(
                float(F.cross_entropy(lg_w.float().reshape(-1, lg_w.size(-1)), yt_w.reshape(-1), reduction="sum").item())
                / float(yt_w.numel())
            )
        del pt_tr
        torch.cuda.empty_cache()

        with ev.GPT2ExactFP32Engine(device="cuda") as eng_tr:
            eng_tr.load_state_dict(sd_trained)
            sl_tr_lam = eng_tr.eval_lambada_openai(lam_tr, batch_size=32)
            sl_tr_wt = eng_tr.eval_wikitext103(wt_tr, batch_size=8)

        tr_lam_ppl_diff = abs(sl_tr_lam["lambada_ppl"] - pt_tr_lam_ppl)
        tr_wt_ppl_diff = abs(sl_tr_wt["wikitext103_val_ppl"] - pt_tr_wt_ppl)
        print(
            f"  [Trained-PPL Regime] LAMBADA: sleek={sl_tr_lam['lambada_ppl']:.6f}  "
            f"pt={pt_tr_lam_ppl:.6f}  |diff|={tr_lam_ppl_diff:.2e}  hits={sl_tr_lam['lambada_exact_hits']}/{pt_tr_hits}\n"
            f"  [Trained-PPL Regime] WT103:   sleek={sl_tr_wt['wikitext103_val_ppl']:.6f}  "
            f"pt={pt_tr_wt_ppl:.6f}  |diff|={tr_wt_ppl_diff:.2e}",
            flush=True,
        )
        assert sl_tr_lam["lambada_exact_hits"] == pt_tr_hits
        assert tr_lam_ppl_diff < 1e-4, f"Trained-regime LAMBADA |ppl diff|={tr_lam_ppl_diff} >= 1e-4"
        assert tr_wt_ppl_diff < 1e-4, f"Trained-regime WT103 |ppl diff|={tr_wt_ppl_diff} >= 1e-4"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm_tf32
        torch.backends.cudnn.allow_tf32 = prev_cd_tf32


# ---------------------------------------------------------------------------
# 4. Full-Scale Synthetic Wall-Time Benchmark (5,153 LAMBADA + 240 WT103)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_cuda(), reason="CUDA GPU required")
def test_gpu_full_scale_synthetic_wall_time() -> None:
    """Measure RTX 5070 Ti wall time for full 5,153-item LAMBADA + 240-chunk WikiText-103 exact FP32 eval."""
    sd = _make_realistic_fp32_sd(seed=202612)
    lam_full = _make_synthetic_lambada_items(5153, seed=42)
    rng = np.random.default_rng(43)
    wt_full = rng.integers(0, VOCAB_SIZE, size=240 * SEQ_LEN + 1, dtype=np.uint16)

    with ev.GPT2ExactFP32Engine(device="cuda") as eng:
        eng.load_state_dict(sd)
        # Warmup 1 small call so driver/cubin loading is excluded from steady-state wall time
        _ = eng.eval_lambada_openai(lam_full[:32], batch_size=32)

        t0 = time.perf_counter()
        lam_res = eng.eval_lambada_openai(lam_full, batch_size=32)
        t_lam = time.perf_counter() - t0

        t1 = time.perf_counter()
        wt_res = eng.eval_wikitext103(wt_full, batch_size=8)
        t_wt = time.perf_counter() - t1

    total_s = t_lam + t_wt
    assert lam_res["lambada_examples"] == 5153
    assert lam_res["lambada_nonfinite_logits"] == 0
    assert lam_res["lambada_max_batched_diff"] < 1e-5
    assert wt_res["wikitext103_val_tokens"] == 240 * SEQ_LEN
    assert wt_res["wikitext103_nonfinite_logits"] == 0

    print(
        f"\n[Full-Scale Exact FP32 Eval Wall Time on Local GPU]\n"
        f"  LAMBADA OpenAI (5,153 items, BS=32): {t_lam:.3f} s  "
        f"(batched_diff={lam_res['lambada_max_batched_diff']:.2e})\n"
        f"  WikiText-103 (240 chunks = 245,760 tok, BS=8): {t_wt:.3f} s\n"
        f"  Combined exact FP32 eval wall time:  {total_s:.3f} s",
        flush=True,
    )
