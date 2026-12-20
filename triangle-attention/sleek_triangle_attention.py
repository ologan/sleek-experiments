#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-copy 5-D Triangle Attention on Blackwell (GeForce sm_120a + B200/B300 sm_100f).

Implements NVIDIA ``cuequivariance_torch.triangle_attention`` semantics in ~25 lines
of Sleek with ZERO materialisation of the ``(B, N, H, S, S)`` bias/mask tensor:

  - ``q, k, v`` : ``(B, N, H, S, D)`` BF16 CUDA ``sleek.Tensor`` or ``torch.Tensor``
  - ``bias``    : ``(B, 1, H, S_q, S_kv)`` FP32 pair bias broadcast across ``N`` via
                  integer divisor ``sb_b_div = N`` (+0.0 MiB VRAM)
  - ``mask``    : optional ``(B, N, 1, 1, S_kv)`` boolean / ``uint8`` key mask folded
                  zero-copy to ``(B*N, S_kv)`` ``uint8`` (+0.0 MiB bias expansion)
  - ``return_aux=True`` returns ``(out, lse)``
  - All-masked rows return exact finite ``out = 0.0, lse = -inf`` (zero NaN)

Usage:
  # Local GPU OOM-boundary benchmark & accuracy check vs PyTorch SDPA (both bias + mask):
  python sleek_triangle_attention.py

  # Pure torch-free verification on local GPU (works with SLEEK_DSL_BLOCK=torch):
  SLEEK_DSL_BLOCK=torch python sleek_triangle_attention.py --torch-free

  # CPU-only algebraic explain + sm_100f / sm_120a contract inspection ($0.00):
  python sleek_triangle_attention.py --explain-only
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

import sleek
from sleek.dsl.attention import AttentionVariant

_COMPILED_CACHE: dict[tuple[int, bool, bool, str | None], Any] = {}


def get_triangle_attention_kernel(
    head_dim: int,
    *,
    key_mask: bool = False,
    score_bias_grad: bool = False,
    target: str | None = None,
):
    """Compile (or fetch cached) Sleek zero-copy Triangle Attention kernel."""
    key = (int(head_dim), bool(key_mask), bool(score_bias_grad), target)
    if key not in _COMPILED_CACHE:
        suffix = ("_km" if key_mask else "") + ("_dbias" if score_bias_grad else "")
        var = AttentionVariant(
            name=f"sleek_triangle_attention_d{head_dim}{suffix}",
            head_dim=int(head_dim),
            causal=False,
            batched=True,
            score_bias=True,
            score_bias_grad=bool(score_bias_grad),
            key_mask=bool(key_mask),
        )
        _COMPILED_CACHE[key] = sleek.compile(var, target=target)
    return _COMPILED_CACHE[key]


def triangle_attention(
    q: Any,
    k: Any,
    v: Any,
    bias: Any,
    mask: Any = None,
    scale: float | None = None,
    return_aux: bool = False,
    *,
    score_bias_grad: bool = False,
    target: str | None = None,
):
    """Zero-copy 5-D Triangle Attention (cuequivariance-compatible, zero PyTorch fallback)."""
    B, N, H, Sq, D = (int(x) for x in q.shape)
    Hkv, Skv = int(k.shape[2]), int(k.shape[3])
    fn = get_triangle_attention_kernel(
        D,
        key_mask=(mask is not None),
        score_bias_grad=score_bias_grad,
        target=target,
    )
    eff_scale = (1.0 / math.sqrt(float(D))) if scale is None else float(scale)
    q4 = q.reshape((B * N, H, Sq, D))
    k4 = k.reshape((B * N, Hkv, Skv, D))
    v4 = v.reshape((B * N, Hkv, Skv, D))
    kw: dict[str, Any] = {"score_bias": bias, "scale": eff_scale, "return_lse": return_aux}
    if mask is not None:
        kw["key_mask"] = mask
    res = fn(q4, k4, v4, **kw)
    if return_aux:
        o4, lse4 = res
        return o4.reshape((B, N, H, Sq, D)), lse4.reshape((B, N, H, Sq))
    return res.reshape((B, N, H, Sq, D))


def triangle_attention_backward(
    q: Any,
    k: Any,
    v: Any,
    bias: Any,
    o: Any,
    lse: Any,
    do: Any,
    mask: Any = None,
    *,
    scale: float | None = None,
    return_dbias: bool = True,
    nondet_dq: bool = False,
    target: str | None = None,
):
    """Zero-copy 3-kernel tcgen05 backward (dQ, dK, dV[, dBias]) on sm_100f / sm_103f."""
    B, N, H, S, D = (int(x) for x in q.shape)
    Hkv = int(k.shape[2])
    fn = get_triangle_attention_kernel(
        D,
        key_mask=(mask is not None),
        score_bias_grad=return_dbias,
        target=target,
    )
    eff_scale = (1.0 / math.sqrt(float(D))) if scale is None else float(scale)
    kw: dict[str, Any] = {
        "score_bias": bias,
        "scale": eff_scale,
        "nondet_dq": nondet_dq,
        "return_d_score_bias": return_dbias,
    }
    if mask is not None:
        kw["key_mask"] = mask
    res = fn.backward(
        q.reshape((B * N, H, S, D)),
        k.reshape((B * N, Hkv, S, D)),
        v.reshape((B * N, Hkv, S, D)),
        o.reshape((B * N, H, S, D)),
        lse.reshape((B * N, H, S)),
        do.reshape((B * N, H, S, D)),
        **kw,
    )
    if return_dbias:
        dq4, dk4, dv4, d_bias = res
        return (
            dq4.reshape((B, N, H, S, D)),
            dk4.reshape((B, N, Hkv, S, D)),
            dv4.reshape((B, N, Hkv, S, D)),
            d_bias.reshape(tuple(int(x) for x in bias.shape)),
        )
    dq4, dk4, dv4 = res
    return (
        dq4.reshape((B, N, H, S, D)),
        dk4.reshape((B, N, Hkv, S, D)),
        dv4.reshape((B, N, Hkv, S, D)),
    )


def run_explain_only() -> None:
    """Print CPU algebraic/schedule contracts for sm_100f and sm_120a ($0.00)."""
    var = AttentionVariant(
        name="sleek_triangle_attention_d64",
        head_dim=64,
        causal=False,
        batched=True,
        score_bias=True,
        score_bias_grad=True,
        key_mask=True,
    )
    for tgt in ("sm_100f", "sm_120a"):
        print(f"=== sleek.explain(target={tgt!r}) ===")
        print(sleek.explain(var, target=tgt))
        print()


def run_torch_free_check() -> None:
    """Verify pure sleek.Tensor forward + all-masked row + CPU float64 backward oracle (no PyTorch)."""
    import numpy as np

    rng = np.random.default_rng(76)
    B, N, H, S, D = 2, 8, 4, 256, 64
    q_np = (rng.standard_normal((B, N, H, S, D)) * 0.25).astype(np.float32)
    k_np = (rng.standard_normal((B, N, H, S, D)) * 0.25).astype(np.float32)
    v_np = (rng.standard_normal((B, N, H, S, D)) * 0.25).astype(np.float32)
    bias_np = (rng.standard_normal((B, 1, H, S, S)) * 0.2).astype(np.float32)
    mask_np = np.ones((B, N, 1, 1, S), dtype=np.uint8)
    for b_i in range(B):
        for n_i in range(N):
            mask_np[b_i, n_i, 0, 0, 128 + ((b_i * N + n_i) * 7) % 128 :] = 0
    mask_np[1, 3, 0, 0, :] = 0  # Fully masked row -> must output exact O=0, LSE=-inf, zero NaN

    q_d = sleek.from_numpy(q_np).to(dtype=sleek.bfloat16, device="cuda")
    k_d = sleek.from_numpy(k_np).to(dtype=sleek.bfloat16, device="cuda")
    v_d = sleek.from_numpy(v_np).to(dtype=sleek.bfloat16, device="cuda")
    b_d = sleek.from_numpy(bias_np).to(device="cuda")
    m_d = sleek.from_numpy(mask_np).to(device="cuda")

    fn = get_triangle_attention_kernel(D, key_mask=True)
    rep = fn.inspect()
    assert rep.preflight_ok and rep.stack_bytes == 0 and rep.fence_lint == "pass"

    o_d, lse_d = triangle_attention(q_d, k_d, v_d, b_d, mask=m_d, return_aux=True)
    o_got = o_d.cpu().to(dtype=sleek.float32).numpy()
    lse_got = lse_d.cpu().numpy()

    var = AttentionVariant(
        head_dim=D, causal=False, batched=True, score_bias=True, score_bias_grad=True, key_mask=True
    )
    q_bf16_np = q_d.cpu().to(dtype=sleek.float32).numpy().reshape(B * N, H, S, D)
    k_bf16_np = k_d.cpu().to(dtype=sleek.float32).numpy().reshape(B * N, H, S, D)
    v_bf16_np = v_d.cpu().to(dtype=sleek.float32).numpy().reshape(B * N, H, S, D)
    o_ref, lse_ref = var.oracle(q_bf16_np, k_bf16_np, v_bf16_np, score_bias=bias_np, key_mask=mask_np)
    o_ref = o_ref.reshape(B, N, H, S, D)
    lse_ref = lse_ref.reshape(B, N, H, S)

    assert np.all(np.isfinite(o_got)), "Non-finite output detected"
    assert np.all(o_got[1, 3] == 0.0), "All-masked row output must be exact 0.0"
    assert np.all(np.isneginf(lse_got[1, 3])), "All-masked row LSE must be exact -inf"

    rel_l2 = float(np.linalg.norm(o_got - o_ref) / max(1e-12, float(np.linalg.norm(o_ref))))
    assert rel_l2 < 5.0e-3, f"Torch-free rel_l2={rel_l2:.4e}"

    # Verify CPU float64 backward oracle (including fused dBias) on small slice
    do_np = (rng.standard_normal((B * N, H, S, D)) * 0.1).astype(np.float32)
    dq_r, dk_r, dv_r, _delta_r, dsb_r = var.backward_oracle(
        q_bf16_np[:4, :, :64, :],
        k_bf16_np[:4, :, :64, :],
        v_bf16_np[:4, :, :64, :],
        do_np[:4, :, :64, :],
        score_bias=bias_np[:1, :, :, :64, :64],
        key_mask=mask_np[:1, :4, :, :, :64],
        return_d_score_bias=True,
    )
    assert all(np.all(np.isfinite(x)) for x in (dq_r, dk_r, dv_r, dsb_r))
    assert dsb_r.shape == (1, 1, H, 64, 64)
    print(
        f"TORCH-FREE PASS ({fn.target}): regs={rep.regs}, stack={rep.stack_bytes}B, "
        f"fence_lint={rep.fence_lint}, rel_l2={rel_l2:.4e}, all_masked_row=OK, "
        f"cpu_f64_dbias_oracle={dsb_r.shape} OK"
    )


def run_local_benchmark() -> dict[str, Any]:
    """Verify correctness & benchmark 16 GB OOM-boundary VRAM + latency vs PyTorch SDPA."""
    import torch
    import torch.nn.functional as F

    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_mib = round(torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0), 1)
    print(f"=== Sleek Zero-Copy Triangle Attention (bias + key_mask) on {gpu_name} ({total_vram_mib:.0f} MiB) ===")

    fn64 = get_triangle_attention_kernel(64, key_mask=True)
    rep64 = fn64.inspect()
    print(fn64.explain())
    assert rep64.preflight_ok and rep64.stack_bytes == 0 and rep64.fence_lint == "pass"

    # Dedicated all-masked-row zero-NaN check via PyTorch interop
    torch.manual_seed(7600)
    q_chk = torch.randn(1, 4, 4, 128, 64, device=dev, dtype=torch.bfloat16) * 0.25
    k_chk = torch.randn(1, 4, 4, 128, 64, device=dev, dtype=torch.bfloat16) * 0.25
    v_chk = torch.randn(1, 4, 4, 128, 64, device=dev, dtype=torch.bfloat16) * 0.25
    b_chk = torch.randn(1, 1, 4, 128, 128, device=dev, dtype=torch.float32) * 0.2
    m_chk = torch.ones(1, 4, 1, 1, 128, device=dev, dtype=torch.bool)
    m_chk[0, 1, 0, 0, 90:] = False
    m_chk[0, 2, 0, 0, :] = False  # Fully masked row
    o_chk, lse_chk = triangle_attention(q_chk, k_chk, v_chk, b_chk, mask=m_chk, return_aux=True)
    torch.cuda.synchronize()
    assert torch.isfinite(o_chk).all().item(), "Non-finite output on all-masked row check"
    assert (o_chk[0, 2] == 0.0).all().item(), "All-masked row must produce exact 0.0"
    assert torch.isneginf(lse_chk[0, 2]).all().item(), "All-masked row LSE must be -inf"
    del q_chk, k_chk, v_chk, b_chk, m_chk, o_chk, lse_chk
    torch.cuda.empty_cache()

    rows = []
    # AlphaFold2/3 / Boltz / OpenFold shapes from small to 16 GB OOM boundary: (B, N, H, S, D)
    configs = [
        (1, 32, 4, 256, 64),
        (1, 64, 4, 512, 64),
        (1, 128, 4, 512, 64),
        (1, 256, 4, 512, 64),
        (1, 512, 4, 512, 64),
        (1, 64, 4, 1024, 64),
        (1, 256, 4, 1024, 64),
        (1, 512, 4, 1024, 64),
        (1, 256, 4, 2048, 64),
        (1, 512, 4, 2048, 64),
    ]

    for B, N, H, S, D in configs:
        torch.cuda.empty_cache()
        torch.manual_seed(76)
        q = torch.randn(B, N, H, S, D, device=dev, dtype=torch.bfloat16) * 0.25
        k = torch.randn(B, N, H, S, D, device=dev, dtype=torch.bfloat16) * 0.25
        v = torch.randn(B, N, H, S, D, device=dev, dtype=torch.bfloat16) * 0.25
        bias = torch.randn(B, 1, H, S, S, device=dev, dtype=torch.float32) * 0.2
        # Realistic ragged per-N MSA/pair padding mask (last ~12% masked per row)
        mask = torch.ones((B, N, 1, 1, S), device=dev, dtype=torch.bool)
        for n_i in range(N):
            valid_len = max(S // 2, S - ((n_i * 13) % (S // 4 + 1)))
            if valid_len < S:
                mask[0, n_i, 0, 0, valid_len:] = False

        # 1. Exact FP32 reference check on 4 representative rows (works even where full SDPA OOMs!)
        n_chk = min(N, 4)
        with torch.no_grad():
            got_full = triangle_attention(q, k, v, bias, mask=mask)
            ref_bias = bias.expand(B, n_chk, H, S, S).masked_fill(~mask[:, :n_chk], float("-inf"))
            ref_slice = F.scaled_dot_product_attention(
                q[:, :n_chk].reshape(B * n_chk, H, S, D).float(),
                k[:, :n_chk].reshape(B * n_chk, H, S, D).float(),
                v[:, :n_chk].reshape(B * n_chk, H, S, D).float(),
                attn_mask=ref_bias.reshape(B * n_chk, H, S, S),
            ).reshape(B, n_chk, H, S, D)
            got_slice = got_full[:, :n_chk].float()
        torch.cuda.synchronize()
        max_abs = float((got_slice - ref_slice).abs().max().item())
        rel_l2 = float((got_slice - ref_slice).norm().item() / max(1e-12, float(ref_slice.norm().item())))
        assert rel_l2 < 1.0e-2, f"Triangle attention rel_l2={rel_l2:.4e} on {(B, N, H, S, D)}"
        del got_full, ref_bias, ref_slice, got_slice
        torch.cuda.empty_cache()

        # 2. Measure peak extra VRAM & latency: Sleek (zero-copy 5-D bias + 5-D mask) vs PyTorch SDPA
        bias_unexpanded_mib = round(bias.numel() * 4 / (1024.0 * 1024.0), 2)
        mask_unexpanded_mib = round(mask.numel() / (1024.0 * 1024.0), 3)
        bias_bf16_expanded_mib = round((B * N * H * S * S * 2) / (1024.0 * 1024.0), 1)
        bias_fp32_expanded_mib = round((B * N * H * S * S * 4) / (1024.0 * 1024.0), 1)

        out_pre = torch.empty_like(q)
        lse_pre = torch.empty((B, N, H, S), device=dev, dtype=torch.float32)
        q4 = q.reshape(B * N, H, S, D)
        k4 = k.reshape(B * N, H, S, D)
        v4 = v.reshape(B * N, H, S, D)
        o4 = out_pre.reshape(B * N, H, S, D)
        l4 = lse_pre.reshape(B * N, H, S)

        n_warm = 3 if (N * S * S >= 256 * 2048 * 2048) else 6
        n_rep = 10 if (N * S * S >= 256 * 2048 * 2048) else 25
        for _ in range(n_warm):
            fn64(q4, k4, v4, score_bias=bias, key_mask=mask, out=o4, lse=l4)
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        fn64(q4, k4, v4, score_bias=bias, key_mask=mask, out=o4, lse=l4)
        torch.cuda.synchronize()
        sleek_extra_mib = round((torch.cuda.max_memory_allocated() - base_mem) / (1024.0 * 1024.0), 2)
        sleek_total_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)

        sl_times = []
        for _ in range(n_rep):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            fn64(q4, k4, v4, score_bias=bias, key_mask=mask, out=o4, lse=l4)
            e1.record()
            torch.cuda.synchronize()
            sl_times.append(e0.elapsed_time(e1) * 1000.0)
        sl_us = round(float(statistics.median(sl_times)), 1)

        # Free Sleek pre-allocated outputs before giving PyTorch the full 16 GB card
        del out_pre, lse_pre, o4, l4
        torch.cuda.empty_cache()

        # PyTorch SDPA minimum-memory BF16 path: combining 5-D (B,1,H,S,S) bias + 5-D (B,N,1,1,S) mask
        # unavoidably materialises a (B*N, H, S, S) attn_mask tensor.
        bias_bf16 = bias.to(torch.bfloat16)
        pt_us = None
        pt_extra_mib = None
        pt_status = "ok"
        try:
            for _ in range(min(3, n_warm)):
                b_mat = bias_bf16.expand(B, N, H, S, S).masked_fill(~mask, float("-inf")).reshape(B * N, H, S, S)
                _o_pt = F.scaled_dot_product_attention(q4, k4, v4, attn_mask=b_mat)
                del b_mat, _o_pt
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_mem_pt = torch.cuda.memory_allocated()
            b_mat = bias_bf16.expand(B, N, H, S, S).masked_fill(~mask, float("-inf")).reshape(B * N, H, S, S)
            _o_pt = F.scaled_dot_product_attention(q4, k4, v4, attn_mask=b_mat)
            torch.cuda.synchronize()
            pt_extra_mib = round((torch.cuda.max_memory_allocated() - base_mem_pt) / (1024.0 * 1024.0), 1)
            del b_mat, _o_pt

            pt_times = []
            for _ in range(min(15, n_rep)):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                b_mat = bias_bf16.expand(B, N, H, S, S).masked_fill(~mask, float("-inf")).reshape(B * N, H, S, S)
                _o_pt = F.scaled_dot_product_attention(q4, k4, v4, attn_mask=b_mat)
                del b_mat, _o_pt
                e1.record()
                torch.cuda.synchronize()
                pt_times.append(e0.elapsed_time(e1) * 1000.0)
            pt_us = round(float(statistics.median(pt_times)), 1)
        except torch.cuda.OutOfMemoryError:
            pt_status = "OOM"
            torch.cuda.empty_cache()

        del q, k, v, bias, bias_bf16, mask, q4, k4, v4
        torch.cuda.empty_cache()

        spd = round(pt_us / sl_us, 2) if pt_us else None
        eff_tflops = round((4.0 * B * N * H * S * S * D) / (sl_us * 1e-6) / 1e12, 1)
        row = {
            "shape": f"B={B}, N={N}, H={H}, S={S}, D={D}",
            "bias_unexpanded_mib": bias_unexpanded_mib,
            "mask_unexpanded_mib": mask_unexpanded_mib,
            "bias_materialized_bf16_mib": bias_bf16_expanded_mib,
            "bias_materialized_fp32_mib": bias_fp32_expanded_mib,
            "sleek_extra_vram_mib": sleek_extra_mib,
            "sleek_total_vram_mib": sleek_total_mib,
            "pytorch_sdpa_extra_vram_mib": pt_extra_mib,
            "sleek_us": sl_us,
            "sleek_tflops": eff_tflops,
            "pytorch_sdpa_us": pt_us,
            "pytorch_status": pt_status,
            "speedup_vs_sdpa": spd,
            "rel_l2": round(rel_l2, 6),
            "max_abs": round(max_abs, 6),
            "regs": rep64.regs,
            "stack_bytes": rep64.stack_bytes,
            "fence_lint": rep64.fence_lint,
        }
        rows.append(row)
        pt_s = f"{pt_us:9.1f}us (+{pt_extra_mib:7.1f} MiB)" if pt_us else f"{'OOM':>9s} (needs {bias_bf16_expanded_mib:7.1f} MiB BF16)"
        print(
            f"  {row['shape']:<31s} | Sleek={sl_us:8.1f}us ({eff_tflops:4.1f} TF/s, +{sleek_extra_mib:4.1f} MiB, tot={sleek_total_mib:6.1f} MiB) | "
            f"SDPA={pt_s} | rel_l2={rel_l2:.4e}"
        )

    out = {
        "gpu": gpu_name,
        "total_vram_mib": total_vram_mib,
        "target": "sm_120a",
        "key_mask": True,
        "all_masked_row_zero_nan": True,
        "rows": rows,
    }
    out_p = Path(__file__).resolve().parent / "results_rtx5070ti.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-copy Triangle Attention on Sleek")
    ap.add_argument("--explain-only", action="store_true", help="Print CPU explain() contracts and exit ($0.00)")
    ap.add_argument("--torch-free", action="store_true", help="Run pure sleek.Tensor GPU + CPU oracle verification")
    args = ap.parse_args()
    if args.explain_only:
        run_explain_only()
    elif args.torch_free:
        run_torch_free_check()
    else:
        run_local_benchmark()


if __name__ == "__main__":
    main()
