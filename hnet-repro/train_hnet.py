# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Runnable zero-PyTorch UTF-8 byte-level H-Net training & boundary visualization script.

Trains 1-stage (``m4 - T - m4``) or 2-stage (``m4 - [m1 - T - m1] - m4``) H-Net directly on
raw UTF-8 bytes (zero BPE tokenizer, zero external downloads) over a compact deterministic
multi-domain corpus (English prose + Python code + DNA FASTA), reporting:
  - Bits-per-byte (BPB) loss drop (``CE / ln(2)``)
  - Per-stage empirical vs target compression ratio & ratio loss
  - ``|``-delimited learned byte boundaries per domain!

Usage:
  SLEEK_DSL_BLOCK=torch python train_hnet.py --cpu-demo --stages 1 --steps 25
  SLEEK_DSL_BLOCK=torch python train_hnet.py --cpu-demo --stages 2 --steps 20 --json-out run.json
  SLEEK_DSL_BLOCK=torch python train_hnet.py --gpu --stages 1 --steps 50
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sleek.autograd as ag

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from config import (
    HNetConfig,
    hnet1_gpu_smoke,
    hnet1_tiny_ci,
    hnet2_gpu_smoke,
    hnet2_tiny_ci,
)
from hnet_model import HNetModel, params_to_cuda, prepare_hnet_batch_numpy

__all__ = [
    "EMBEDDED_CORPUS",
    "format_byte_boundaries",
    "make_corpus_windows",
    "run_cpu_demo",
    "run_gpu_train",
]


# Compact deterministic multi-domain UTF-8 corpus (English prose + Python code + DNA FASTA)
EMBEDDED_CORPUS: dict[str, str] = {
    "english": (
        "Hierarchical networks learn dynamic byte boundaries directly from raw UTF-8 streams "
        "without any fixed subword tokenizer. Smooth exponential moving averages connect coarse "
        "representations back to every byte while preserving strict autoregressive causality. "
        "Adaptive chunking allocates main network compute where entropy is highest.\n"
    ),
    "python": (
        "def dynamic_chunk(hidden, prob, ratio=6.0):\n"
        "    boundary = [1 if (i == 0 or p >= 0.5) else 0 for i, p in enumerate(prob)]\n"
        "    chunks = [h for h, b in zip(hidden, boundary) if b == 1]\n"
        "    return chunks, sum(boundary) / max(1, len(boundary))\n"
    ),
    "dna_fasta": (
        ">chr1_promoter_tata_box\n"
        "GCTATAAAAGGCGCGTACGTACGTTATAAAAGGCGCGTACGTACGTCAGT\n"
        ">chr2_coding_exon_motif\n"
        "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAGATGGCCATTGT\n"
    ),
}


def make_corpus_windows(seq_len: int, *, batch_size: int = 1) -> tuple[list[np.ndarray], list[str]]:
    """Tile the embedded multi-domain UTF-8 corpus into exact ``[B, seq_len + 1]`` byte windows."""
    win = int(seq_len) + 1
    b = int(batch_size)
    combined = "".join(EMBEDDED_CORPUS.values()).encode("utf-8")
    # Repeat deterministically so we have multiple distinct windows even for longer seq_len
    raw = np.frombuffer(combined, dtype=np.uint8).astype(np.int32)
    while raw.size < win * max(4, b + 2):
        raw = np.concatenate([raw, raw])

    stride = max(1, win // 3)
    starts = list(range(0, raw.size - win + 1, stride))
    batches: list[np.ndarray] = []
    for i in range(0, len(starts) - b + 1, b):
        rows = [raw[starts[i + j] : starts[i + j] + win] for j in range(b)]
        batches.append(np.stack(rows, axis=0))

    samples = [
        EMBEDDED_CORPUS["english"][:seq_len],
        EMBEDDED_CORPUS["python"][:seq_len],
        EMBEDDED_CORPUS["dna_fasta"][:seq_len],
    ]
    return batches, samples


def format_byte_boundaries(byte_ids: np.ndarray, boundary_mask: np.ndarray, *, sep: str = "|") -> str:
    """Render a UTF-8 byte sequence with ``|`` markers placed at every learned boundary ``b_t == 1``."""
    ids = [int(x) for x in np.asarray(byte_ids).reshape(-1)]
    bmask = [int(x) for x in np.asarray(boundary_mask).reshape(-1)]
    parts: list[str] = []
    cur = bytearray()
    for idx, (bv, bm) in enumerate(zip(ids, bmask, strict=True)):
        if idx > 0 and bm != 0:
            parts.append(cur.decode("utf-8", errors="replace").replace("\n", "\\n"))
            cur = bytearray()
        cur.append(bv & 0xFF)
    if cur:
        parts.append(cur.decode("utf-8", errors="replace").replace("\n", "\\n"))
    return sep.join(parts)


def run_cpu_demo(
    *,
    stages: int = 1,
    steps: int = 20,
    seq_len: int = 32,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run a deterministic CPU byte-level H-Net training & boundary-visualization demo."""
    if stages == 1:
        cfg: HNetConfig = hnet1_tiny_ci(seq_len=seq_len, max_chunks=max(8, seq_len // 2), dtype="float32")
    elif stages == 2:
        cfg = hnet2_tiny_ci(
            seq_len=seq_len,
            max_chunks_0=max(10, (seq_len * 2) // 3),
            max_chunks_1=max(6, seq_len // 3),
            dtype="float32",
        )
    else:
        raise ValueError(f"stages must be 1 or 2, got {stages}")

    model = HNetModel(cfg)
    params = model.init_params(seed=seed)
    compiled = model.build_step(batch_size=1, dtype="float32")
    compiled.slab_plan.verify_no_overlap()

    opt = ag.AdamW(
        params,
        lr=float(lr),
        betas=(0.9, 0.95),
        weight_decay=float(weight_decay),
        param_lr_scales=model.param_lr_scales(),
        param_wd_scales=model.param_wd_scales(),
        max_grad_norm=1.0,
    )

    windows, domain_samples = make_corpus_windows(seq_len, batch_size=1)
    batches = [prepare_hnet_batch_numpy(cfg, w) for w in windows]

    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for step_idx in range(int(steps)):
        batch = batches[step_idx % len(batches)]
        cur_lr = ag.cosine_lr(
            step_idx,
            max_lr=float(lr),
            min_lr=float(lr) * 0.1,
            warmup_steps=max(1, int(steps) // 5),
            total_steps=int(steps),
        )
        opt.set_lr(cur_lr)
        loss_val, grads = compiled.run_numpy({**batch, **params})
        opt.step(grads)

        if step_idx == 0 or step_idx == int(steps) - 1 or ((step_idx + 1) % max(1, int(steps) // 4) == 0):
            diag = model.forward_ref_f64(
                params,
                batch["input_ids"],
                batch["doc_id"],
                batch["rope_cos"],
                batch["rope_sin"],
                target_ids=batch["target_ids"],
            )
            ratios = [round(float(s["empirical_compression"]), 2) for s in diag["stages"]]
            rec = {
                "step": step_idx,
                "lr": cur_lr,
                "total_loss": float(loss_val),
                "ce_loss": float(diag["ce_loss"]),
                "bpb": float(diag["bpb"]),
                "ratio_loss": float(diag["ratio_loss_total"]),
                "empirical_ratios": ratios,
                "target_ratios": list(cfg.target_ratios),
            }
            history.append(rec)
            if verbose:
                print(
                    f"[step {step_idx:03d}] lr={cur_lr:.2e} total={rec['total_loss']:.4f} "
                    f"bpb={rec['bpb']:.3f} ratio_loss={rec['ratio_loss']:.4f} "
                    f"compression={ratios} (target={list(cfg.target_ratios)})"
                )

    elapsed_s = time.perf_counter() - t_start

    # Visualize learned UTF-8 byte boundaries across all 3 embedded domains
    cos, sin = ag.rope_cos_sin(cfg.main_seq_len, int(cfg.main_net.head_dim), theta=cfg.main_net.rope_theta)
    boundary_viz: dict[str, dict[str, Any]] = {}
    for dom_name, sample_text in zip(("english", "python", "dna_fasta"), domain_samples, strict=True):
        raw_b = sample_text.encode("utf-8")[:seq_len]
        if len(raw_b) < seq_len:
            raw_b = raw_b + b" " * (seq_len - len(raw_b))
        ids = np.frombuffer(raw_b, dtype=np.uint8).astype(np.int32)
        doc = np.zeros((1, seq_len), dtype=np.int32)
        diag = model.forward_ref_f64(params, ids, doc, cos, sin)
        b0 = diag["stages"][0]["b_mask_i32"][0]
        viz = format_byte_boundaries(ids, b0)
        emp_r = float(diag["stages"][0]["empirical_compression"])
        boundary_viz[dom_name] = {
            "stage0_boundaries": viz,
            "stage0_chunks": int(diag["stages"][0]["chunk_counts"][0]),
            "stage0_compression": emp_r,
        }
        if verbose:
            print(f"  [{dom_name:9s}] ({emp_r:.2f}x): {viz}")

    return {
        "mode": "cpu_demo",
        "preset": cfg.name,
        "layout": cfg.arch_layout,
        "num_stages": cfg.num_stages,
        "param_count": cfg.parameter_count(),
        "seq_len": cfg.seq_len,
        "steps": int(steps),
        "elapsed_s": elapsed_s,
        "initial_bpb": history[0]["bpb"],
        "final_bpb": history[-1]["bpb"],
        "initial_loss": history[0]["total_loss"],
        "final_loss": history[-1]["total_loss"],
        "history": history,
        "boundaries": boundary_viz,
    }


def run_gpu_train(
    *,
    stages: int = 1,
    steps: int = 40,
    seq_len: int = 128,
    batch_size: int = 1,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run single-``CUDAGraph`` zero-PyTorch Blackwell GPU H-Net training via ``ag.Trainer``."""
    if stages == 1:
        cfg: HNetConfig = hnet1_gpu_smoke(seq_len=seq_len, max_chunks=max(32, seq_len // 2), dtype="bfloat16")
    elif stages == 2:
        cfg = hnet2_gpu_smoke(
            seq_len=seq_len,
            max_chunks_0=max(32, seq_len // 2),
            max_chunks_1=max(16, seq_len // 4),
            dtype="bfloat16",
        )
    else:
        raise ValueError(f"stages must be 1 or 2, got {stages}")

    model = HNetModel(cfg)
    p_specs = model.param_specs(dtype="bfloat16")
    cpu_params = model.init_params(seed=seed)
    cuda_params = params_to_cuda(cpu_params, p_specs, device="cuda")

    trainer = ag.Trainer(
        model.make_loss_fn(batch_size=batch_size, use_embedding_segments=True),
        params=cuda_params,
        batch_specs=model.batch_specs(batch_size=batch_size, use_embedding_segments=True),
        lr=float(lr),
        betas=(0.9, 0.95),
        weight_decay=float(weight_decay),
        param_lr_scales=model.param_lr_scales(),
        param_wd_scales=model.param_wd_scales(),
        max_grad_norm=1.0,
        warmup_steps=max(1, int(steps) // 5),
        total_steps=int(steps),
        min_lr=float(lr) * 0.1,
        name=f"gpu_{cfg.name}",
    )

    windows, _samples = make_corpus_windows(seq_len, batch_size=batch_size)
    batches = [prepare_hnet_batch_numpy(cfg, w, use_embedding_segments=True) for w in windows]

    losses: list[float] = []
    t0 = time.perf_counter()
    for step_idx in range(int(steps)):
        batch = batches[step_idx % len(batches)]
        loss_val = float(trainer.step(batch))
        losses.append(loss_val)
        if verbose and (step_idx == 0 or step_idx == int(steps) - 1 or ((step_idx + 1) % max(1, int(steps) // 4) == 0)):
            print(f"[gpu step {step_idx:03d}] loss={loss_val:.4f} (~bpb={loss_val / math.log(2.0):.3f})")
    elapsed_s = time.perf_counter() - t0
    summary = trainer.summary()
    return {
        "mode": "gpu",
        "preset": cfg.name,
        "layout": cfg.arch_layout,
        "num_stages": cfg.num_stages,
        "param_count": cfg.parameter_count(),
        "seq_len": cfg.seq_len,
        "steps": int(steps),
        "elapsed_s": elapsed_s,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "trainer_summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-PyTorch Blackwell H-Net Byte-Level Training & Boundary Viz")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--cpu-demo", action="store_true", help="Run deterministic CPU byte-level demo")
    mode.add_argument("--gpu", action="store_true", help="Run single-CUDAGraph GPU training via ag.Trainer")
    ap.add_argument("--stages", type=int, default=1, choices=(1, 2), help="H-Net hierarchy depth (1 or 2)")
    ap.add_argument("--steps", type=int, default=20, help="Number of optimization steps")
    ap.add_argument("--seq-len", type=int, default=None, help="Byte sequence length")
    ap.add_argument("--lr", type=float, default=3e-3, help="Base learning rate")
    ap.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    ap.add_argument("--json-out", type=str, default=None, help="Optional JSON report output path")
    args = ap.parse_args(argv)

    if args.gpu:
        seq_len = 128 if args.seq_len is None else int(args.seq_len)
        result = run_gpu_train(stages=args.stages, steps=args.steps, seq_len=seq_len, lr=args.lr, seed=args.seed)
    else:
        seq_len = 32 if args.seq_len is None else int(args.seq_len)
        result = run_cpu_demo(stages=args.stages, steps=args.steps, seq_len=seq_len, lr=args.lr, seed=args.seed)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote report to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
