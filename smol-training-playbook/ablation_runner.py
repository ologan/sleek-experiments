#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Reproducible Smol Training Playbook 1-Variable-at-a-Time Ablation Harness.

Implements the Playbook's disciplined ablation methodology (§'Ablation Setup' & §'Rules of
Engagement': *"Change only one variable per ablation, while keeping everything else constant"*):

  - ``baseline_smollm3``: 3:1 RoPE:NoPE + ``doc_id`` intra-doc masking + WSD (``1-sqrt``) +
    tied embeddings + AdamW (``b1=0.9, b2=0.95, wd=0.1, clip=1.0``, no WD on embeddings)
  - ``full_rope``: full RoPE on every layer (``no_rope_layer_interval=0``)
  - ``naive_pack``: standard causal packing without intra-document isolation (``use_doc_masking=False``)
  - ``cosine_lr``: cosine decay instead of WSD (``lr_schedule="cosine"``)
  - ``untied_embeddings``: separate input & LM-head matrices (``tie_word_embeddings=False``)
  - ``z_loss_1e4``: PaLM Z-loss stability term (``z_loss_coeff=1e-4``)
  - ``qk_norm``: per-head RMSNorm on Q and K before RoPE (``qk_norm=True``)
  - ``adamw_sr_masterless``: masterless BF16 stochastic rounding (``optimizer_mode="adamw_sr"``)
  - ``looped_depth2`` / ``looped_depth4``: **Looped SmolLM3 preview** (repeating the 4-layer
    ``3:1 RoPE:NoPE`` core ``2x`` or ``4x`` with tied weights!)

Every run executes 100% PyTorch-free on ``sleek.autograd.Trainer`` with static-slab VRAM planning
(``$0.00`` CPU ``Trainer.plan_memory``), deterministic seeding, MFU/throughput instrumentation,
and structured JSON ledger output.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import sleek.autograd as ag
from config import SmolPlaybookConfig, get_preset
from model import (
    PlaybookAdamW,
    init_smol_params,
    make_smol_loss_fn,
    params_to_cuda,
    plan_smol_vram,
    smol_batch_specs,
    smol_forward_ref_f64,
)
from schedules import (
    PackedBatch,
    ThroughputTracker,
    make_lr_schedule,
    pack_documents,
)

__all__ = [
    "ABLATION_OVERRIDES",
    "DEFAULT_ABLATIONS",
    "make_boundary_matched_batches",
    "run_ablation",
    "run_ablation_suite",
]

# Controlled 1-variable-at-a-time ablation overrides relative to baseline SmolLM3
ABLATION_OVERRIDES: dict[str, dict[str, Any]] = {
    "baseline_smollm3": {},
    "full_rope": {"no_rope_layer_interval": 0},
    "naive_pack": {"use_doc_masking": False},
    "cosine_lr": {"lr_schedule": "cosine"},
    "untied_embeddings": {"tie_word_embeddings": False},
    "z_loss_1e4": {"z_loss_coeff": 1e-4},
    "qk_norm": {"qk_norm": True},
    "adamw_sr_masterless": {"optimizer_mode": "adamw_sr"},
    "looped_depth2": {"loop_depth": 2, "loop_core_layers": 4},
    "looped_depth4": {"loop_depth": 4, "loop_core_layers": 4},
}

DEFAULT_ABLATIONS: tuple[str, ...] = (
    "baseline_smollm3",
    "full_rope",
    "naive_pack",
    "cosine_lr",
    "untied_embeddings",
    "z_loss_1e4",
    "looped_depth2",
)


def make_boundary_matched_batches(
    cfg: SmolPlaybookConfig,
    *,
    batch_size: int,
    num_steps: int,
    seed: int = 0,
    docs_per_seq: int = 2,
) -> list[PackedBatch]:
    """Generate deterministic packed batches sharing a fixed document-boundary skeleton.

    Using a fixed document-boundary skeleton across steps lets ``sleek.autograd.Trainer`` capture
    **one** static ``CUDAGraph`` with a constant intra-document ``BlockMask`` while feeding fresh
    structured documents on every training step (zero cross-document attention leakage!).
    """
    b = int(batch_size)
    t = int(cfg.seq_len)
    n_docs_seq = max(1, min(int(docs_per_seq), t // 4))
    doc_span = t // n_docs_seq  # includes trailing EOS token inside each doc slot
    non_eos = np.array([i for i in range(cfg.vocab_size) if i != cfg.eos_token_id], dtype=np.int32)
    n_toks = int(non_eos.size)

    batches: list[PackedBatch] = []
    for step_idx in range(int(num_steps)):
        rng = np.random.default_rng((int(seed), step_idx))
        docs: list[np.ndarray] = []
        # Produce exactly b * n_docs_seq documents (+1 sentinel token for final shift)
        for seq_i in range(b):
            rem = t
            for d_i in range(n_docs_seq):
                slot = doc_span if d_i < (n_docs_seq - 1) else rem
                rem -= slot
                content_len = max(1, slot - 1)
                # Repeating motif with deterministic per-doc start and shared learnable transition rule
                start = int(rng.integers(0, min(8, n_toks)))
                stride = int(((seq_i + d_i) % 3) + 1)
                idx = (start + stride * np.arange(content_len, dtype=np.int64)) % n_toks
                docs.append(non_eos[idx].astype(np.int32))
        docs.append(np.array([non_eos[0]], dtype=np.int32))
        batches.append(
            pack_documents(
                docs,
                batch_size=b,
                seq_len=t,
                eos_token_id=cfg.eos_token_id,
                head_dim=cfg.head_dim,
                num_heads=cfg.num_attention_heads,
                rope_theta=cfg.rope_theta,
                use_doc_masking=cfg.use_doc_masking,
                mask_cross_doc_targets=True,
            )
        )
    return batches


def run_ablation(
    variant_name: str,
    baseline_cfg: SmolPlaybookConfig,
    *,
    overrides: dict[str, Any] | None = None,
    batch_size: int = 2,
    steps: int = 12,
    seed: int = 42,
    backend: str = "cpu",
    gpu_name: str = "B200",
    plan_device: str = "b200",
) -> dict[str, Any]:
    """Run one controlled playbook ablation using ``sleek.autograd.Trainer`` and return metrics."""
    if backend not in ("cpu", "cuda"):
        raise ValueError(f"backend must be 'cpu' or 'cuda', got {backend!r}")

    ov = dict(ABLATION_OVERRIDES.get(variant_name, {}))
    if overrides:
        ov.update(overrides)
    cfg = baseline_cfg.with_overrides(name=variant_name, **ov)
    diff = cfg.diff_from(baseline_cfg)
    diff.pop("name", None)

    # 1. $0.00 CPU static-slab VRAM plan (accounts for 100% of params, grads, slabs, and optimizer state)
    vram_plan = plan_smol_vram(
        cfg,
        batch_size=batch_size,
        device=plan_device,
        dtype="bfloat16",
        optimizer_mode=cfg.optimizer_mode,
    )

    # 2. Deterministic packed batches (shared doc-boundary layout for single static graph)
    batches = make_boundary_matched_batches(cfg, batch_size=batch_size, num_steps=steps, seed=seed)
    shared_bm = batches[0].block_mask if cfg.use_doc_masking else None
    use_seg = backend == "cuda"

    # 3. Deterministic weights + Trainer
    params_np = init_smol_params(cfg, seed=seed)
    params_live: dict[str, Any] = (
        params_to_cuda(params_np, dtype=cfg.dtype) if backend == "cuda" else params_np
    )
    b_specs = smol_batch_specs(cfg, batch_size=batch_size, use_embedding_segments=use_seg)
    loss_fn = make_smol_loss_fn(
        cfg,
        batch_size=batch_size,
        block_mask=shared_bm,
        use_embedding_segments=use_seg,
    )

    lr_sched = make_lr_schedule(
        cfg,
        total_steps=steps,
        warmup_steps=min(cfg.warmup_steps, max(1, steps // 5)),
    )

    if backend == "cpu" and cfg.no_weight_decay_on_embeddings:
        opt_obj: Any = lambda p: PlaybookAdamW(  # noqa: E731
            p,
            lr=cfg.peak_lr,
            betas=(cfg.adam_beta1, cfg.adam_beta2),
            eps=cfg.adam_eps,
            weight_decay=cfg.weight_decay,
            max_grad_norm=cfg.max_grad_norm,
            no_wd_embeddings=True,
            master_weights=(cfg.optimizer_mode != "adamw_sr"),
            stochastic_rounding=(cfg.optimizer_mode == "adamw_sr"),
        )
    else:
        opt_obj = cfg.optimizer_mode

    trainer = ag.Trainer(
        loss_fn,
        params=params_live,
        batch_specs=b_specs,
        lr=cfg.peak_lr,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        eps=cfg.adam_eps,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        master_weights=(cfg.optimizer_mode != "adamw_sr"),
        stochastic_rounding=(cfg.optimizer_mode == "adamw_sr"),
        optimizer=opt_obj,
        total_steps=None,  # driven explicitly via WSD or Cosine schedule below
        name=f"ablation_{variant_name}",
    )

    # Verify static slab zero-aliasing proof before training
    trainer.compiled.slab_plan.verify_no_overlap()

    tracker = ThroughputTracker(
        cfg,
        tokens_per_step=batch_size * cfg.seq_len,
        gpu_name=gpu_name,
        num_gpus=1,
    )
    loss_history: list[float] = []
    lr_history: list[float] = []
    has_rope = any(cfg.rope_schedule())

    try:
        for step_idx, batch in enumerate(batches):
            cur_lr = float(lr_sched(step_idx + 1))
            trainer.optimizer.set_lr(cur_lr)
            batch_dict = batch.as_autograd_inputs(
                include_segments_vocab=cfg.vocab_size if use_seg else None
            )
            if not has_rope:
                batch_dict.pop("rope_cos", None)
                batch_dict.pop("rope_sin", None)
            t0 = time.perf_counter()
            loss_val = float(trainer.step(batch_dict))
            dt = time.perf_counter() - t0
            tracker.record_step(dt)
            loss_history.append(loss_val)
            lr_history.append(cur_lr)
    finally:
        trainer.close()

    # Final stability diagnostics via float64 oracle on CPU
    stability: dict[str, float] = {}
    if backend == "cpu":
        last_b = batches[-1]
        oracle_out = smol_forward_ref_f64(
            cfg,
            params_np,
            last_b.input_ids,
            target_ids=last_b.target_ids,
            doc_ids=last_b.doc_ids if cfg.use_doc_masking else None,
            rope_cos=last_b.rope_cos if has_rope else None,
            rope_sin=last_b.rope_sin if has_rope else None,
        )
        stability = {
            "final_oracle_loss": float(oracle_out["loss"]),
            "final_ce_loss": float(oracle_out["ce_loss"]),
            "final_z_loss": float(oracle_out["z_loss"]),
            "lse_rms": float(oracle_out["lse_rms"]),
            "max_abs_lse": float(oracle_out["max_abs_lse"]),
            "max_logit": float(oracle_out["max_logit"]),
        }

    return {
        "variant": variant_name,
        "backend": backend,
        "seed": int(seed),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "seq_len": int(cfg.seq_len),
        "diff_from_baseline": diff,
        "config": cfg.to_dict(),
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
        "min_loss": float(min(loss_history)),
        "loss_delta": loss_history[-1] - loss_history[0],
        "loss_history": loss_history,
        "lr_history": lr_history,
        "stability": stability,
        "vram_plan": {
            "device": plan_device,
            "total_accounted_bytes": int(vram_plan["total_accounted_bytes"]),
            "params_bytes": int(vram_plan["params_bytes"]),
            "optimizer_state_bytes": int(vram_plan["optimizer_state_bytes"]),
            "slab_peak_bytes": int(vram_plan["slab_peak_bytes"]),
            "slab_naive_bytes": int(vram_plan["slab_naive_bytes"]),
            "slab_savings_pct": float(vram_plan["slab_savings_pct"]),
        },
        "throughput": tracker.summary(skip_warmup=min(2, max(0, steps // 4))),
    }


def run_ablation_suite(
    preset_name: str = "smol_tiny_ci",
    *,
    variants: Sequence[str] = DEFAULT_ABLATIONS,
    batch_size: int = 2,
    steps: int = 12,
    seed: int = 42,
    backend: str = "cpu",
    gpu_name: str = "B200",
    plan_device: str = "b200",
    ledger_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run a controlled multi-variant ablation matrix and optionally write a JSON ledger."""
    baseline_cfg = get_preset(preset_name)
    results: list[dict[str, Any]] = []
    for name in variants:
        if name not in ABLATION_OVERRIDES:
            raise KeyError(f"unknown ablation variant {name!r}; expected one of {sorted(ABLATION_OVERRIDES)}")
        res = run_ablation(
            name,
            baseline_cfg,
            batch_size=batch_size,
            steps=steps,
            seed=seed,
            backend=backend,
            gpu_name=gpu_name,
            plan_device=plan_device,
        )
        results.append(res)

    ledger = {
        "schema": "smol-training-playbook-ablation-v1",
        "preset": preset_name,
        "backend": backend,
        "seed": int(seed),
        "batch_size": int(batch_size),
        "steps": int(steps),
        "variants": results,
    }
    if ledger_path is not None:
        out_p = Path(ledger_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    return ledger


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smol Training Playbook Zero-PyTorch Ablation Runner")
    parser.add_argument("--preset", default="smol_tiny_ci", help="Config preset name")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(DEFAULT_ABLATIONS),
        choices=sorted(ABLATION_OVERRIDES.keys()),
        help="Controlled ablation variants to run",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gpu-name", default="B200")
    parser.add_argument("--ledger-out", type=Path, default=None)
    args = parser.parse_args(argv)

    ledger = run_ablation_suite(
        args.preset,
        variants=args.variants,
        batch_size=args.batch_size,
        steps=args.steps,
        seed=args.seed,
        backend=args.backend,
        gpu_name=args.gpu_name,
        ledger_path=args.ledger_out,
    )
    print(f"\nSmol Training Playbook Ablation Suite (preset={args.preset}, backend={args.backend}, steps={args.steps})")
    print("-" * 104)
    print(f"{'Variant':22s} {'Params':>10s} {'EffL':>4s} {'InitLoss':>9s} {'EndLoss':>9s} {'Delta':>9s} {'B200 VRAM':>10s} {'SlabSave':>9s}")
    print("-" * 104)
    for r in ledger["variants"]:
        vp = r["vram_plan"]
        c = r["config"]
        print(
            f"{r['variant']:22s} {c['parameter_count']:10,d} {c['effective_depth']:4d} "
            f"{r['initial_loss']:9.4f} {r['final_loss']:9.4f} {r['loss_delta']:+9.4f} "
            f"{vp['total_accounted_bytes'] / 1e6:8.1f}MB {vp['slab_savings_pct']:8.1f}%"
        )
    if args.ledger_out is not None:
        print(f"\nWrote JSON ablation ledger: {args.ledger_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
