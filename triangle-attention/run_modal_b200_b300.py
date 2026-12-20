#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Compile ONE portable sm_100f bundle on CPU ($0.00) and verify on Modal B200 & B300.

Builds three complete forward + 3-kernel deterministic tcgen05 backward pipelines
offline on CPU, enforces 0 B local-memory stack spills and sleek-ptx fence_lint=pass,
then dispatches the exact same sm_100f binary to Modal B200 and Modal B300 under a
hard dollar cap (--max-usd, default $0.50):

  1. tri_attn_5d_km_dbias_d64   : 5-D score_bias + 5-D key_mask + fused FP32 dBias
  2. tri_attn_5d_km_nobgrad_d64 : exact A/B without dBias (measures fused dBias cost)
  3. flex_d128_bm_sb_dbias_2cta : D=128 2-CTA BlockMask + score_bias + fused dBias

Usage:
  # Step 1 (free, CPU-only): compile, statically preflight (0 B spills), and inspect bundle
  python run_modal_b200_b300.py --build-only

  # Step 2 (paid, ~$0.07 total for BOTH B200 & B300): dispatch with hard $0.50 cap
  python run_modal_b200_b300.py --gpus B200 B300 --max-usd 0.50
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np

from sleek.dsl.attention import AttentionVariant
from sleek.dsl.block_mask import causal_block_mask
from sleek.remote.aot_cache import build_bundle_from_artifacts, compile_program_aot
from sleek.remote.attn_bwd import (
    compile_attention_bwd_aot,
    preflight_attention_bwd,
    prepare_attention_fwd_bwd_bundle_item,
)
from sleek.remote.preflight import preflight_artifact

HERE = Path(__file__).resolve().parent


def _find_cutlass_runtime_lib() -> str | None:
    """Locate nvidia_cutlass_dsl's libcute_dsl_runtime.so if present in the active venv."""
    spec = importlib.util.find_spec("nvidia_cutlass_dsl")
    if spec is None or not spec.submodule_search_locations:
        return None
    root = Path(next(iter(spec.submodule_search_locations)))
    for cand in sorted(root.rglob("libcute_dsl_runtime.so")):
        return str(cand)
    return None


def build_bundle(bundle_path: Path) -> tuple[object, dict]:
    """Compile and CPU-preflight all 3 sm_100f fwd+bwd pipelines ($0.00)."""
    rng = np.random.default_rng(7610)
    target = "sm_100f"

    var_tri_dbias = AttentionVariant(
        head_dim=64,
        causal=False,
        batched=True,
        score_bias=True,
        score_bias_grad=True,
        key_mask=True,
        name="r76_tri_d64_km_dbias",
    )
    var_tri_nobgrad = AttentionVariant(
        head_dim=64,
        causal=False,
        batched=True,
        score_bias=True,
        score_bias_grad=False,
        key_mask=True,
        name="r76_tri_d64_km_nobgrad",
    )
    var_d128_bm_sb = AttentionVariant(
        head_dim=128,
        causal=True,
        batched=True,
        block_mask=True,
        score_bias=True,
        score_bias_grad=True,
        name="r76_d128_bm_sb_dbias",
    )

    # 5-D Triangle Attention inputs (sb_b_div=8 for oracle, sb_b_div=64 for bench)
    sb_tri_oracle = (rng.standard_normal((2, 1, 4, 256, 256)) * 0.2).astype(np.float32)
    km_tri_oracle = np.ones((2, 8, 1, 1, 256), dtype=np.uint8)
    for b_o in range(2):
        for n_i in range(8):
            valid_len = 140 + ((b_o * 8 + n_i) * 7) % 116
            km_tri_oracle[b_o, n_i, 0, 0, valid_len:] = 0
    sb_tri_bench = (rng.standard_normal((1, 1, 4, 512, 512)) * 0.2).astype(np.float32)
    km_tri_bench = np.ones((1, 64, 1, 1, 512), dtype=np.uint8)
    km_tri_bench[0, :, 0, 0, 448:] = 0

    # D=128 2-CTA BlockMask + score_bias + fused dBias inputs
    bm_d128_oracle = causal_block_mask(256, 256, q_block_size=128, kv_block_size=128)
    bm_d128_bench = causal_block_mask(1024, 1024, q_block_size=128, kv_block_size=128)
    sb_d128_oracle = (rng.standard_normal((1, 4, 256, 256)) * 0.2).astype(np.float32)
    sb_d128_bench = (rng.standard_normal((1, 8, 1024, 1024)) * 0.2).astype(np.float32)

    specs = [
        (
            "tri_attn_5d_km_dbias_d64",
            var_tri_dbias,
            1,
            {"B": 16, "Hq": 4, "Hkv": 4, "T": 256, "D": 64},
            {"B": 64, "Hq": 4, "Hkv": 4, "T": 512, "D": 64},
            dict(
                key_mask=km_tri_oracle,
                bench_key_mask=km_tri_bench,
                score_bias=sb_tri_oracle,
                bench_score_bias=sb_tri_bench,
            ),
        ),
        (
            "tri_attn_5d_km_nobgrad_d64",
            var_tri_nobgrad,
            1,
            {"B": 16, "Hq": 4, "Hkv": 4, "T": 256, "D": 64},
            {"B": 64, "Hq": 4, "Hkv": 4, "T": 512, "D": 64},
            dict(
                key_mask=km_tri_oracle,
                bench_key_mask=km_tri_bench,
                score_bias=sb_tri_oracle,
                bench_score_bias=sb_tri_bench,
            ),
        ),
        (
            "flex_d128_bm_sb_dbias_2cta",
            var_d128_bm_sb,
            2,
            {"B": 2, "Hq": 4, "Hkv": 4, "T": 256, "D": 128},
            {"B": 2, "Hq": 8, "Hkv": 2, "T": 1024, "D": 128},
            dict(
                block_mask=bm_d128_oracle,
                bench_block_mask=bm_d128_bench,
                score_bias=sb_d128_oracle,
                bench_score_bias=sb_d128_bench,
            ),
        ),
    ]

    items = []
    preflight_summary = {}
    for label, var, cg, dims, bench_dims, extra in specs:
        fwd_art = compile_program_aot(var, target=target)
        pf_fwd = preflight_artifact(fwd_art, allow_spill=False, raise_on_fail=True)
        bwd_art = compile_attention_bwd_aot(var, target=target, cta_group=cg, from_thd=False)
        pf_bwd = preflight_attention_bwd(bwd_art, allow_spill=False, raise_on_fail=True)
        preflight_summary[label] = {
            "fwd": {"regs": fwd_art.regs, "stack_bytes": pf_fwd.stack_bytes, "fence_lint": pf_fwd.fence_lint},
            "bwd": {
                "cta_group": cg,
                "regs": bwd_art.regs,
                "stack_bytes": bwd_art.stack_bytes,
                "fence_lint": pf_bwd.fence_lint,
            },
        }
        print(
            f"CPU PREFLIGHT PASS {label}: "
            f"fwd=({fwd_art.regs}r, {pf_fwd.stack_bytes}B, {pf_fwd.fence_lint}) "
            f"bwd=({bwd_art.regs}r, {bwd_art.stack_bytes}B, {pf_bwd.fence_lint})"
        )
        items.append(
            prepare_attention_fwd_bwd_bundle_item(
                fwd_art,
                bwd_art,
                var,
                label=label,
                dims=dims,
                bench_dims=bench_dims,
                reps=20,
                warmup=5,
                seed=7610,
                input_mode="oracle",
                cuda_graph=True,
                graph_iters=5,
                **extra,
            )
        )

    bundle = build_bundle_from_artifacts(items, target=target, input_mode="oracle", cuda_graph=True, graph_iters=5)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with open(bundle_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"Built bundle id={bundle.bundle_id} ({len(bundle.archive_bytes) / 1e6:.2f} MB) -> {bundle_path}")
    return bundle, preflight_summary


def dispatch_bundle(bundle: object, *, gpus: list[str], max_usd: float, runtime_lib: str | None) -> None:
    """Dispatch the compiled sm_100f bundle to Modal under a hard BudgetLedger cap."""
    from sleek.remote.budget import BudgetLedger
    from sleek.remote.modal_backend import ModalBackend

    ledger = BudgetLedger(HERE / ".modal_budget.jsonl", cap_usd=max_usd)
    for gpu in gpus:
        backend = ModalBackend(gpu=gpu, ledger=ledger, timeout_s=90, runtime_lib=runtime_lib)
        verdict = backend.run(bundle, job=f"tri-{gpu.lower()}", kernel_timeout_s=45.0, estimated_max_s=90.0)
        out_path = HERE / f"results_modal_{gpu.lower()}.json"
        out_path.write_text(json.dumps(verdict.to_dict(), indent=2) + "\n", encoding="utf-8")
        wall_s = float((verdict.stages_s or {}).get("client_wall_s", 0.0))
        remote_s = float((verdict.stages_s or {}).get("remote_wall_s", 0.0))
        print(
            f"[{gpu}] {verdict.hardware.device_name} (CC {verdict.hardware.cc_major}.{verdict.hardware.cc_minor}) "
            f"client_wall={wall_s:.2f}s remote_wall={remote_s:.2f}s ledger=${ledger.spent_usd():.4f}/${max_usd:.2f}"
        )
        for kv in verdict.kernels:
            if kv.status != "ok" or kv.oracle_pass is not True or kv.lmem_bytes != 0:
                raise SystemExit(f"Verification failed on {gpu} for {kv.name}: {kv.error}")
            ph = (kv.stage_metrics or {}).get("phases_us", {})
            print(
                f"  {kv.name}: fwd={ph.get('fwd')}us bwd={ph.get('bwd')}us total={kv.median_us}us "
                f"lmem={kv.lmem_bytes}B regs={kv.regs} rel_l2={kv.rel_l2_err}"
            )
    print(f"Done. Total Modal spend: ${ledger.spent_usd():.4f} / ${max_usd:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & dispatch Triangle Attention sm_100f bundle to Modal B200/B300")
    ap.add_argument("--build-only", action="store_true", help="Only compile & preflight on CPU ($0.00)")
    ap.add_argument("--gpus", nargs="+", default=["B200", "B300"], help="Modal GPUs to verify on")
    ap.add_argument("--max-usd", type=float, default=0.50, help="Hard USD budget cap for Modal dispatch")
    ap.add_argument("--runtime-lib", default=None, help="Path to libcute_dsl_runtime.so (auto-detected if omitted)")
    ap.add_argument("--bundle-cache", default=str(HERE / ".sm100f_bundle.pkl"), help="Local cache path for built bundle")
    args = ap.parse_args()

    bundle_path = Path(args.bundle_cache)
    bundle, _ = build_bundle(bundle_path)
    if args.build_only:
        return
    runtime_lib = args.runtime_lib or _find_cutlass_runtime_lib()
    dispatch_bundle(bundle, gpus=args.gpus, max_usd=args.max_usd, runtime_lib=runtime_lib)


if __name__ == "__main__":
    main()
