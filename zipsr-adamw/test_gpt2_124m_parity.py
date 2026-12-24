# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Numeric parity & hygiene verification for ``gpt2_124m_sleek.py`` vs PyTorch ``GPT2Small124M``.

Run CPU/Sleek checks under ``sleek-dev``, and full PyTorch-vs-Sleek GPU parity under ``sleek-ref``:
  /data/agent/sleek/venvs/sleek-ref/bin/python -m pytest -s -v zipsr-adamw/test_gpt2_124m_parity.py
"""
from __future__ import annotations

import ast
import importlib.util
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
from gpt2_124m_sleek import (
    EXPECTED_MAGIC,
    SEQ_LEN,
    VOCAB_PADDED,
    VOCAB_SIZE,
    BinShardReader,
    GPT2Config,
    build_gpt2_124m_loss_fn,
    build_gpt2_124m_trainer,
    from_gpt2_ref_numpy_dict,
    gpt2_124m_batch_specs,
    gpt2_124m_hidden,
    gpt2_124m_param_groups,
    init_gpt2_124m_params,
    make_gpt2_124m_static_inputs,
    prepare_gpt2_microbatch,
    to_gpt2_ref_numpy_dict,
    wsd_1_sqrt_lr,
)
from sleek.quant import bf16_u16_to_f32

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
    """Load ``ref_bench_gpt2_124m_wsd_4k.py`` dynamically."""
    if not REF_BENCH_PATH.is_file():
        pytest.skip(f"Reference benchmark not found at {REF_BENCH_PATH}")
    if "zipsr_adamw" not in sys.modules:
        import contextlib

        with contextlib.suppress(ImportError):
            import zipsr_adamw as _za  # noqa: F401
    spec = importlib.util.spec_from_file_location("_ref_bench_gpt2_124m", REF_BENCH_PATH)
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


def test_cpu_gpt2_124m_zero_torch_and_zero_private_imports() -> None:
    """``gpt2_124m_sleek.py`` and ``host_polyak_ema.py`` have zero torch imports and zero private sleek._* imports."""
    for fname in ("gpt2_124m_sleek.py", "host_polyak_ema.py"):
        src = (HERE / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"{fname}: torch import {alias.name}"
                    assert not alias.name.startswith("sleek._"), f"{fname}: private import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("torch"), f"{fname}: torch import {node.module}"
                assert not node.module.startswith("sleek._"), f"{fname}: private import {node.module}"


def test_cpu_wsd_lr_bin_shard_reader_and_param_groups(tmp_path: Path) -> None:
    """Verify exact WSD 1-sqrt LR, BinShardReader (BS x ga) invariance, param counts, and 25 fused add_layer_norms."""
    # 1. WSD 1-sqrt LR schedule boundary checks matching ref_bench_gpt2_124m_wsd_4k.py
    assert math.isclose(wsd_1_sqrt_lr(1), 6.0e-4 / 200.0, rel_tol=1e-12)
    assert math.isclose(wsd_1_sqrt_lr(200), 6.0e-4, rel_tol=1e-12)
    assert math.isclose(wsd_1_sqrt_lr(201), 6.0e-4, rel_tol=1e-12)
    assert math.isclose(wsd_1_sqrt_lr(3400), 6.0e-4, rel_tol=1e-12)
    assert math.isclose(wsd_1_sqrt_lr(3550), 6.0e-4 * (1.0 - math.sqrt(150.0 / 600.0)), rel_tol=1e-12)
    assert math.isclose(wsd_1_sqrt_lr(4000), 0.0, abs_tol=1e-15)

    # 2. BinShardReader invariance across BS=4x4 vs BS=8x2 vs BS=2x8 (including shard wrap & epoch wrap!)
    rng = np.random.default_rng(77)
    s1 = tmp_path / "fineweb_train_000001.bin"
    s2 = tmp_path / "fineweb_train_000002.bin"
    _write_synthetic_shard(s1, rng.integers(0, VOCAB_SIZE, size=5000, dtype=np.uint16))
    _write_synthetic_shard(s2, rng.integers(0, VOCAB_SIZE, size=5000, dtype=np.uint16))

    seq_len = 64
    r_4x4 = BinShardReader([s1, s2], batch_size=4, seq_len=seq_len)
    r_8x2 = BinShardReader([s1, s2], batch_size=8, seq_len=seq_len)
    r_2x8 = BinShardReader([s1, s2], batch_size=2, seq_len=seq_len)

    for step in range(12):  # 12 * 16 * 64 = 12,288 tokens -> crosses s1->s2 AND epoch wrap!
        xs_4, ys_4 = zip(*(r_4x4.next_microbatch() for _ in range(4)))
        xs_8, ys_8 = zip(*(r_8x2.next_microbatch() for _ in range(2)))
        xs_2, ys_2 = zip(*(r_2x8.next_microbatch() for _ in range(8)))

        x4 = np.concatenate(xs_4, axis=0)
        y4 = np.concatenate(ys_4, axis=0)
        x8 = np.concatenate(xs_8, axis=0)
        y8 = np.concatenate(ys_8, axis=0)
        x2 = np.concatenate(xs_2, axis=0)
        y2 = np.concatenate(ys_2, axis=0)

        np.testing.assert_array_equal(x4, x8)
        np.testing.assert_array_equal(y4, y8)
        np.testing.assert_array_equal(x4, x2)
        np.testing.assert_array_equal(y4, y2)
        assert r_4x4.state_dict() == r_8x2.state_dict() == r_2x8.state_dict()

        if step == 5:
            saved = r_4x4.state_dict()
            r_resumed = BinShardReader([s1, s2], batch_size=4, seq_len=seq_len)
            r_resumed.load_state_dict(saved)
            nx_a, ny_a = r_4x4.next_microbatch()
            nx_b, ny_b = r_resumed.next_microbatch()
            np.testing.assert_array_equal(nx_a, nx_b)
            np.testing.assert_array_equal(ny_a, ny_b)
            # Rewind r_4x4 back to saved so step 6 stays aligned with r_8x2/r_2x8
            r_4x4.load_state_dict(saved)

    # 3. Exact parameter counts, init invariants, and grouping rules
    cfg = GPT2Config(precision_mode="bf16")
    params_cpu = init_gpt2_124m_params(cfg, seed=42, device="cpu")
    total_stored = sum(int(v.size) for v in params_cpu.values())
    active_params = total_stored - (VOCAB_PADDED - VOCAB_SIZE) * cfg.n_embd
    assert active_params == 124_439_808, f"expected 124,439,808 active params, got {active_params:,}"
    assert total_stored == 124_475_904
    wte_f32 = bf16_u16_to_f32(params_cpu["wte.weight"])
    assert np.all(wte_f32[VOCAB_SIZE:] == 0.0), "wte[50257:] must be initialized to exact 0.0"

    # Round-trip to/from ref dict preserves all weights bit-identically
    ref_d = to_gpt2_ref_numpy_dict(params_cpu, cfg)
    assert ref_d["wte.weight"].shape == (VOCAB_SIZE, cfg.n_embd)
    assert ref_d["lm_head.weight"] is ref_d["wte.weight"]
    rebuilt = from_gpt2_ref_numpy_dict(ref_d, cfg, device="cpu")
    for k in params_cpu:
        np.testing.assert_array_equal(rebuilt[k], params_cpu[k])

    assert len(params_cpu) == 148, f"expected exact 148 GPT-2 tensors (fat c_attn), got {len(params_cpu)}"
    pg = gpt2_124m_param_groups(params_cpu, emb_state_fp32=True, cautious_2d_only=True, weight_decay=0.1)
    fp32_set = pg["fp32_param_names"]
    assert "wte.weight" in fp32_set and "wpe.weight" in fp32_set
    assert pg["param_wd_scales"]["wte.weight"] == 1.0
    assert pg["param_wd_scales"]["wpe.weight"] == 1.0
    assert pg["param_wd_scales"]["ln_f.weight"] == 0.0
    assert pg["param_wd_scales"]["blocks.0.attn.c_attn.weight"] == 1.0
    assert pg["param_wd_scales"]["blocks.0.attn.c_attn.bias"] == 0.0
    assert "blocks.0.attn.c_attn.weight" not in fp32_set
    assert "blocks.0.attn.c_attn.bias" in fp32_set

    # 4. Verify Sleek e-graph optimizer auto-fuses ALL 25 LayerNorms into add_layer_norm!
    for pmode in ("bf16", "mxfp8_hybrid"):
        c_m = GPT2Config(precision_mode=pmode)
        specs = {
            **{k: (tuple(v.shape), "bfloat16" if v.dtype == np.uint16 else "float32") for k, v in params_cpu.items()},
            **{k: (tuple(v.shape), "int32") for k, v in make_gpt2_124m_static_inputs(c_m, 2, device="cpu").items()},
            **gpt2_124m_batch_specs(c_m, 2),
        }
        raw_loss_fn = build_gpt2_124m_loss_fn(c_m, 2)
        step_g = ag.value_and_grad(
            lambda *vs, _fn=raw_loss_fn: _fn(**{v.name: v for v in vs}),
            specs=specs,
            argnums=tuple(range(len(params_cpu))),
            optimize=True,
            act_grad_dtype="bfloat16",
        )
        fused_aln = [r for r in step_g.optimizations if r.rule == "fuse_add_layer_norm"]
        assert len(fused_aln) == 25, f"{pmode}: expected 25 fused add_layer_norm ops, got {len(fused_aln)}"


@pytest.mark.skipif(not (_has_cuda() and _has_torch()), reason="CUDA GPU + PyTorch (sleek-ref) required")
def test_gpu_gpt2_124m_exact_parity_vs_pytorch_ref() -> None:
    """Verify exact forward logits, loss, and step-1 gradient parity between gpt2_124m_sleek and GPT2Small124M."""
    import torch

    ref_mod = _load_ref_bench_module()

    # Check exact WSD LR parity against ref_mod.wsd_1_sqrt_lr
    for s in (1, 50, 200, 201, 1700, 3400, 3401, 3550, 3700, 3999, 4000):
        assert math.isclose(wsd_1_sqrt_lr(s), ref_mod.wsd_1_sqrt_lr(s), rel_tol=1e-12, abs_tol=1e-15)

    device = torch.device("cuda:0")
    batch_size = 2
    seq_len = SEQ_LEN
    cfg = GPT2Config(precision_mode="bf16", chunk_size=2048, recompute_logits=False)

    # 1. Build reference GPT2Small124M and align 2D weights to BF16 (matching mixed_emb32 live BF16 weights)
    pt_model = ref_mod.GPT2Small124M(chunked_ce_tokens=0, use_math_sdpa=False, init_seed=42)
    with torch.no_grad():
        for name, p in pt_model.named_parameters():
            if p.ndim >= 2:
                # Match Sleek's BF16 live 2D params (wte, wpe, block weights) exactly bit-for-bit
                p.copy_(p.to(torch.bfloat16).to(torch.float32))
    ref_sd_np = {k: v.detach().cpu().float().numpy().copy() for k, v in pt_model.state_dict().items()}
    pt_model = pt_model.to(device)
    pt_model.mixed_emb32 = True

    # Deterministic input batch (tokens in 0..50256)
    rng = np.random.default_rng(202612)
    x_np = rng.integers(0, VOCAB_SIZE, size=(batch_size, seq_len), dtype=np.int32)
    y_np = rng.integers(0, VOCAB_SIZE, size=(batch_size, seq_len), dtype=np.int32)

    x_pt = torch.from_numpy(x_np.astype(np.int64)).to(device)
    y_pt = torch.from_numpy(y_np.astype(np.int64)).to(device)

    # 2a. PyTorch forward logits (eval mode) + loss & step-1 backward (train mode)
    pt_model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_pt, loss_eval_pt = pt_model(x_pt, y_pt)
    assert logits_pt is not None and loss_eval_pt is not None
    logits_pt_np = logits_pt.detach().float().cpu().numpy().reshape(batch_size * seq_len, VOCAB_SIZE)

    pt_model.train()
    pt_model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, loss_pt = pt_model(x_pt, y_pt)
    assert loss_pt is not None
    loss_pt_val = float(loss_pt.item())
    loss_pt.backward()
    pt_grads: dict[str, np.ndarray] = {
        n: p.grad.detach().float().cpu().numpy().copy()
        for n, p in pt_model.named_parameters()
        if p.grad is not None
    }
    del pt_model
    torch.cuda.empty_cache()

    # 2b. Sleek forward logits + loss + step-1 gradients on exact same weights
    # (stop_gradient on aux logits guarantees gradients come 100% from fused linear_cross_entropy!)
    sleek_params = from_gpt2_ref_numpy_dict(ref_sd_np, cfg, device="cuda")
    static_in = make_gpt2_124m_static_inputs(cfg, batch_size, device="cuda")
    mb_np = prepare_gpt2_microbatch(x_np, y_np, vocab_padded=cfg.vocab_padded)
    mb_gpu = {k: sleek.from_numpy(v).to("cuda") for k, v in mb_np.items()}

    all_inputs = {**sleek_params, **static_in, **mb_gpu}
    specs = {
        k: (tuple(int(d) for d in v.shape), str(v.dtype.name))
        for k, v in all_inputs.items()
    }

    def _loss_and_aux_logits(*vs: ag.Var) -> tuple[ag.Var, dict[str, ag.Var]]:
        tensors = {v.name: v for v in vs}
        hidden = gpt2_124m_hidden(cfg, batch_size, tensors)
        loss_v = ag.linear_cross_entropy(
            hidden,
            tensors["wte.weight"],
            tensors["targets"],
            chunk_size=cfg.chunk_size,
            valid_vocab=cfg.vocab_size,
            recompute_logits=cfg.recompute_logits,
        )
        logits_v = ag.linear(ag.stop_gradient(hidden), ag.stop_gradient(tensors["wte.weight"]))
        return loss_v, {"logits": logits_v}

    loss_step = ag.value_and_grad(
        _loss_and_aux_logits,
        specs=specs,
        argnums=tuple(range(len(sleek_params))),
        optimize=True,
        act_grad_dtype="bfloat16",
    )
    loss_runner = loss_step.compile_gpu(all_inputs, enable_pdl=True)
    loss_runner.run_eager()
    sleek.cuda.synchronize()
    loss_sl_val = float(loss_runner.loss())
    logits_sl_full = bf16_u16_to_f32(loss_runner.aux_tensors()["logits"].cpu().numpy().view(np.uint16))
    logits_sl_np = logits_sl_full[:, :VOCAB_SIZE]

    l_diff = np.abs(logits_sl_np - logits_pt_np)
    logits_max_diff = float(np.max(l_diff))
    logits_mean_diff = float(np.mean(l_diff))
    logits_cos = float(
        np.dot(logits_sl_np.ravel().astype(np.float64), logits_pt_np.ravel().astype(np.float64))
        / (
            np.linalg.norm(logits_sl_np.ravel().astype(np.float64))
            * np.linalg.norm(logits_pt_np.ravel().astype(np.float64))
            + 1e-12
        )
    )
    gpu_grads = loss_runner.grads()
    sl_grads = {nm: gpu_grads[nm].cpu().numpy().astype(np.float32, copy=True) for nm in sleek_params}

    # Exact zero padded vocab gradient check!
    dwte_pad_max = float(np.max(np.abs(sl_grads["wte.weight"][VOCAB_SIZE:])))
    assert dwte_pad_max == 0.0, f"d_wte[50257:] MUST be identically 0.0, got max={dwte_pad_max}"

    # Reconstruct ref-layout gradient dict from Sleek gradients
    sl_grads_ref: dict[str, np.ndarray] = {
        "wte.weight": sl_grads["wte.weight"][:VOCAB_SIZE],
        "wpe.weight": sl_grads["wpe.weight"],
        "ln_f.weight": sl_grads["ln_f.weight"],
        "ln_f.bias": sl_grads["ln_f.bias"],
    }
    for i in range(cfg.n_layer):
        p = f"blocks.{i}"
        sl_grads_ref[f"{p}.ln_1.weight"] = sl_grads[f"{p}.ln_1.weight"]
        sl_grads_ref[f"{p}.ln_1.bias"] = sl_grads[f"{p}.ln_1.bias"]
        sl_grads_ref[f"{p}.attn.c_attn.weight"] = sl_grads[f"{p}.attn.c_attn.weight"]
        sl_grads_ref[f"{p}.attn.c_attn.bias"] = sl_grads[f"{p}.attn.c_attn.bias"]
        sl_grads_ref[f"{p}.attn.c_proj.weight"] = sl_grads[f"{p}.attn.c_proj.weight"]
        sl_grads_ref[f"{p}.attn.c_proj.bias"] = sl_grads[f"{p}.attn.c_proj.bias"]
        sl_grads_ref[f"{p}.ln_2.weight"] = sl_grads[f"{p}.ln_2.weight"]
        sl_grads_ref[f"{p}.ln_2.bias"] = sl_grads[f"{p}.ln_2.bias"]
        sl_grads_ref[f"{p}.mlp.c_fc.weight"] = sl_grads[f"{p}.mlp.c_fc.weight"]
        sl_grads_ref[f"{p}.mlp.c_fc.bias"] = sl_grads[f"{p}.mlp.c_fc.bias"]
        sl_grads_ref[f"{p}.mlp.c_proj.weight"] = sl_grads[f"{p}.mlp.c_proj.weight"]
        sl_grads_ref[f"{p}.mlp.c_proj.bias"] = sl_grads[f"{p}.mlp.c_proj.bias"]

    assert set(sl_grads_ref.keys()) == set(pt_grads.keys())

    cos_sims: list[tuple[str, float, float]] = []
    for k in sorted(pt_grads.keys()):
        g_s = sl_grads_ref[k].ravel().astype(np.float64)
        g_p = pt_grads[k].ravel().astype(np.float64)
        ns = float(np.linalg.norm(g_s))
        np_ = float(np.linalg.norm(g_p))
        cos = float(np.dot(g_s, g_p) / (ns * np_ + 1e-12))
        rel_l2 = float(np.linalg.norm(g_s - g_p) / (np_ + 1e-12))
        cos_sims.append((k, cos, rel_l2))

    worst_cos_name, worst_cos, worst_cos_rel = min(cos_sims, key=lambda x: x[1])
    worst_rel_name, _, worst_rel = max(cos_sims, key=lambda x: x[2])
    mean_cos = float(np.mean([x[1] for x in cos_sims]))
    loss_diff = abs(loss_sl_val - loss_pt_val)

    print(
        f"\n[GPT-2 124M PyTorch vs Sleek Parity (B={batch_size}, T={seq_len})]\n"
        f"  loss:   pt={loss_pt_val:.6f}  sleek={loss_sl_val:.6f}  |diff|={loss_diff:.6e}\n"
        f"  logits: cos={logits_cos:.8f}  mean_abs={logits_mean_diff:.5e}  max_abs={logits_max_diff:.5e}\n"
        f"  grads ({len(cos_sims)} params): mean_cos={mean_cos:.6f}  "
        f"min_cos={worst_cos:.6f} ({worst_cos_name}, rel_l2={worst_cos_rel:.5f})  "
        f"max_rel_l2={worst_rel:.5f} ({worst_rel_name})\n"
        f"  d_wte[50257:] max_abs={dwte_pad_max:.1e}",
        flush=True,
    )

    assert loss_diff < 5e-3, f"loss mismatch: pt={loss_pt_val} vs sleek={loss_sl_val}"
    assert logits_cos > 0.9999, f"logits cos too low: {logits_cos}"
    assert mean_cos > 0.999, f"mean grad cos too low: {mean_cos}"
    assert worst_cos > 0.99, f"worst grad cos too low: {worst_cos} ({worst_cos_name})"

    del loss_runner

    # 3. Also verify 1 full ag.Trainer step preserves wte[50257:] == 0.0 after ZipSRAdamW update!
    trainer = build_gpt2_124m_trainer(
        cfg,
        params=sleek_params,
        batch_size=batch_size,
        micro_steps=1,
        single_graph_micro_steps=False,
        allow_tail_kahan=True,
        act_grad_dtype="bfloat16",
        enable_pdl=True,
    )
    step1_loss = trainer.step(mb_np, return_loss=True)
    sleek.cuda.synchronize()
    assert step1_loss is not None and math.isfinite(step1_loss)
    wte_after = bf16_u16_to_f32(sleek_params["wte.weight"].cpu().numpy().view(np.uint16))
    assert np.all(wte_after[VOCAB_SIZE:] == 0.0), "wte[50257:] became non-zero after ZipSRAdamW step!"
    trainer.close()
