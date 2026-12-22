# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Runnable 4-Way Controlled Playbook Benchmark for Zero-PyTorch Blackwell **H-Net Smol**.

Trains all 4 parameter-budget-matched baselines on the SAME deterministic multi-domain UTF-8
corpus (English prose + Python code + Multilingual UTF-8 + DNA FASTA) with ZERO PyTorch and
ZERO external tokenizer dependencies:
  1. ``bpe_smol``   — BPE-tokenized SmolLM3 (deterministic pure-Python ``ByteLevelBPE`` trained
                      on the exact same corpus)
  2. ``byte_smol``  — Isotropic byte-level SmolLM3 (``vocab=256``, zero Dynamic Chunking)
  3. ``hnet1_smol`` — 1-Stage H-Net Smol (``m4/m2`` Mamba-2 + DC ``N=6`` + ``3:1 RoPE:NoPE`` Smol)
  4. ``hnet2_smol`` — 2-Stage H-Net Smol (``m4/m2 - [m1 - Smol(3:1 RoPE:NoPE) - m1] - m4/m2``,
                      ``N=[3, 3] -> 9x``)

Computes **exact apples-to-apples Bits-Per-Byte (BPB)** (Cartesia *From Tokens to Bytes*):
  - Byte models: ``bpb = loss_nats / ln(2)``
  - BPE models:  ``bpb = (loss_nats * num_predicted_tokens) / (ln(2) * num_predicted_utf8_bytes)``

Usage:
  SLEEK_DSL_BLOCK=torch python benchmark_suite.py --cpu-demo --steps 20
  SLEEK_DSL_BLOCK=torch python benchmark_suite.py --cpu-demo --steps 25 --json-out bench_cpu.json
  SLEEK_DSL_BLOCK=torch python benchmark_suite.py --gpu --steps 40 --json-out bench_gpu.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import sleek.autograd as ag

_THIS_DIR = Path(__file__).resolve().parent


def _load_local_module(mod_name: str) -> ModuleType:
    path = _THIS_DIR / f"{mod_name}.py"
    ns_key = f"hnet_smol.{mod_name}"
    cached = sys.modules.get(ns_key)
    if cached is not None:
        return cached
    existing = sys.modules.get(mod_name)
    existing_file = getattr(existing, "__file__", None) if existing is not None else None
    if existing is not None and existing_file and Path(existing_file).resolve() == path:
        sys.modules[ns_key] = existing
        return existing
    spec = importlib.util.spec_from_file_location(ns_key, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate local module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[ns_key] = mod
    spec.loader.exec_module(mod)
    return mod


_cfg_mod = _load_local_module("config")
_mdl_mod = _load_local_module("model")

HNetSmolConfig = _cfg_mod.HNetSmolConfig
VARIANTS = _cfg_mod.VARIANTS
HNetSmolModel = _mdl_mod.HNetSmolModel
params_to_cuda = _mdl_mod.params_to_cuda

__all__ = [
    "MULTI_DOMAIN_CORPUS",
    "ByteLevelBPE",
    "compute_bpb",
    "evaluate_model_bpb_f64",
    "format_byte_boundaries",
    "make_byte_windows",
    "make_token_windows",
    "run_4way_benchmark",
    "wsd_lr",
]


# ---------------------------------------------------------------------------
# Deterministic 4-Domain UTF-8 Corpus (English + Python + Multilingual + DNA)
# ---------------------------------------------------------------------------

MULTI_DOMAIN_CORPUS: dict[str, str] = {
    "english": (
        "Hierarchical byte networks replace rigid subword tokenizers with end-to-end learned "
        "dynamic chunking directly over raw UTF-8 byte streams. Coarse attention blocks focus "
        "compute on high-entropy semantic boundaries while lightweight recurrent encoders absorb "
        "local orthographic structure. SmolLM3 combines grouped-query attention with a three-to-one "
        "rotary and non-positional rhythm for stable long-context generalization across domains.\n"
        "Reallocating hundreds of millions of subword embedding parameters into linear-time byte "
        "stages yields stronger compression, zero vocabulary fragility, and deterministic execution.\n"
    ),
    "python": (
        "def dynamic_chunk_smol(hidden, probs, target_ratio=6.0):\n"
        "    boundaries = [1 if (idx == 0 or p >= 0.5) else 0 for idx, p in enumerate(probs)]\n"
        "    selected = [h for h, flag in zip(hidden, boundaries) if flag == 1]\n"
        "    rate = sum(boundaries) / max(1, len(boundaries))\n"
        "    ratio_loss = (target_ratio / (target_ratio - 1.0)) * (\n"
        "        (target_ratio - 1.0) * rate * rate + (1.0 - rate) * (1.0 - rate)\n"
        "    )\n"
        "    return selected, rate, ratio_loss\n"
        "\n"
        "def bits_per_byte(loss_nats, num_units, num_bytes):\n"
        "    return (loss_nats * num_units) / (0.6931471805599453 * num_bytes)\n"
    ),
    "multilingual": (
        "Français: Les réseaux hiérarchiques apprennent des frontières d'octets UTF-8 sans erreur.\n"
        "Deutsch: Dynamische Segmentierung vermeidet brüchige Unterwort-Grenzen über Größen hinweg.\n"
        "Español: La compresión jerárquica preserva la estructura morfológica y acentuación rápida.\n"
        "日本語: 階層的動的チャンク化は生バイト列から境界を学習し圧縮率を最適化します。\n"
        "Math/Greek: α + β → γ, Σ_i p_i log₂(1/p_i) ≈ BPB, ΔL_ratio ≥ 0.\n"
    ),
    "dna": (
        ">chr1_promoter_tata_box\n"
        "GCTATAAAAGGCGCGTACGTACGTTATAAAAGGCGCGTACGTACGTCAGTGCTATAAAAGGCGCG\n"
        ">chr2_coding_exon_motif\n"
        "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAGATGGCCATTGTAATGGGCCGCTGAAA\n"
        ">chr3_splice_junction_repeat\n"
        "CAGGTACGTACGTACGTTTAGCAGGTACGTACGTACGTTTAGCAGGTACGTACGTACGTTTAGCA\n"
    ),
}


# ---------------------------------------------------------------------------
# Deterministic Pure-Python Byte-Level BPE Tokenizer (Zero External Deps!)
# ---------------------------------------------------------------------------


class ByteLevelBPE:
    """Lossless deterministic pure-Python byte-level BPE tokenizer (``[0..255]`` + learned merges)."""

    def __init__(self, merges: Sequence[tuple[int, int]] = ()) -> None:
        self.merges: tuple[tuple[int, int], ...] = tuple((int(a), int(b)) for a, b in merges)
        self._merge_rank: dict[tuple[int, int], int] = {pair: idx for idx, pair in enumerate(self.merges)}
        self._id_to_bytes: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self._id_to_bytes.append(self._id_to_bytes[a] + self._id_to_bytes[b])

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_bytes)

    @classmethod
    def train(
        cls,
        corpus: str | bytes | Sequence[str | bytes],
        *,
        vocab_size: int = 384,
        min_freq: int = 2,
    ) -> ByteLevelBPE:
        """Train deterministic byte-level BPE merges on ``corpus`` up to ``vocab_size``."""
        target_v = int(vocab_size)
        if target_v < 256:
            raise ValueError(f"ByteLevelBPE vocab_size must be >= 256, got {target_v}")
        if isinstance(corpus, (str, bytes)):
            chunks = [corpus]
        else:
            chunks = list(corpus)

        seqs: list[list[int]] = []
        for item in chunks:
            raw = item.encode("utf-8") if isinstance(item, str) else bytes(item)
            if raw:
                seqs.append(list(raw))

        merges: list[tuple[int, int]] = []
        next_id = 256
        while next_id < target_v:
            counts: Counter[tuple[int, int]] = Counter()
            for seq in seqs:
                for i in range(len(seq) - 1):
                    counts[(seq[i], seq[i + 1])] += 1
            if not counts:
                break
            # Deterministic selection: highest frequency, tie-broken by smallest (a, b) tuple
            best_pair, best_freq = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if best_freq < int(min_freq):
                break
            merges.append(best_pair)
            a_t, b_t = best_pair
            new_seqs: list[list[int]] = []
            for seq in seqs:
                merged: list[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == a_t and seq[i + 1] == b_t:
                        merged.append(next_id)
                        i += 2
                    else:
                        merged.append(seq[i])
                        i += 1
                new_seqs.append(merged)
            seqs = new_seqs
            next_id += 1
        return cls(merges)

    def encode(self, data: str | bytes) -> list[int]:
        """Encode ``str`` or ``bytes`` deterministically into BPE token IDs."""
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        ids = list(raw)
        if len(ids) < 2 or not self._merge_rank:
            return ids
        while len(ids) >= 2:
            best_rank = len(self.merges) + 1
            best_pair: tuple[int, int] | None = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rk = self._merge_rank.get(pair)
                if rk is not None and rk < best_rank:
                    best_rank = rk
                    best_pair = pair
            if best_pair is None:
                break
            new_id = 256 + best_rank
            a_t, b_t = best_pair
            out: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a_t and ids[i + 1] == b_t:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def decode(self, token_ids: Sequence[int]) -> bytes:
        """Exact lossless decode of BPE token IDs back to UTF-8 ``bytes``."""
        return b"".join(self._id_to_bytes[int(tid)] for tid in token_ids)

    def bytes_per_token(self, data: str | bytes) -> float:
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        toks = self.encode(raw)
        return float(len(raw)) / float(max(1, len(toks)))


# ---------------------------------------------------------------------------
# Exact Apples-to-Apples Bits-Per-Byte (BPB), WSD LR, Windows & Boundary Viz
# ---------------------------------------------------------------------------


def compute_bpb(
    loss_nats: float,
    *,
    num_predicted_units: int,
    num_predicted_utf8_bytes: int,
) -> float:
    """Exact Cartesia *From Tokens to Bytes* apples-to-apples Bits-Per-Byte (BPB).

    - Byte models (``num_predicted_units == num_predicted_utf8_bytes``):
      ``bpb = loss_nats / ln(2)``
    - BPE models:
      ``bpb = (loss_nats * num_predicted_tokens) / (ln(2) * num_predicted_utf8_bytes)``
    """
    if num_predicted_units <= 0 or num_predicted_utf8_bytes <= 0:
        raise ValueError(
            f"num_predicted_units ({num_predicted_units}) and num_predicted_utf8_bytes "
            f"({num_predicted_utf8_bytes}) must be positive"
        )
    return (float(loss_nats) * float(num_predicted_units)) / (math.log(2.0) * float(num_predicted_utf8_bytes))


def wsd_lr(
    step: int,
    *,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
    decay_fraction: float = 0.20,
) -> float:
    """Smol Playbook Warmup-Stable-Decay ``1-sqrt`` learning-rate schedule."""
    s = max(0, int(step))
    tot = max(1, int(total_steps))
    warm = min(max(0, int(warmup_steps)), max(0, tot - 1))
    decay = max(1, round(tot * float(decay_fraction)))
    decay = min(decay, max(1, tot - warm))
    stable_end = max(warm, tot - decay)
    if warm > 0 and s < warm:
        return float(peak_lr) * float(s + 1) / float(warm)
    if s < stable_end:
        return float(peak_lr)
    progress = min(1.0, float(s - stable_end + 1) / float(max(1, decay)))
    factor = 1.0 - math.sqrt(progress)
    return float(min_lr) + (float(peak_lr) - float(min_lr)) * factor


def format_byte_boundaries(byte_ids: np.ndarray, boundary_mask: np.ndarray, *, sep: str = "|") -> str:
    """Render a UTF-8 byte sequence with ``|`` placed at every learned boundary ``b_t == 1``."""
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


def make_byte_windows(
    corpus_bytes: bytes,
    seq_len: int,
    *,
    batch_size: int = 1,
) -> list[np.ndarray]:
    """Slice ``corpus_bytes`` into deterministic ``int32[B, seq_len + 1]`` training windows."""
    win = int(seq_len) + 1
    b = int(batch_size)
    raw = np.frombuffer(corpus_bytes, dtype=np.uint8).astype(np.int32)
    while raw.size < win * max(6, b + 2):
        raw = np.concatenate([raw, raw])
    stride = max(1, win // 3)
    starts = list(range(0, raw.size - win + 1, stride))
    batches: list[np.ndarray] = []
    for i in range(0, len(starts) - b + 1, b):
        rows = [raw[starts[i + j] : starts[i + j] + win] for j in range(b)]
        batches.append(np.stack(rows, axis=0))
    return batches


def make_token_windows(
    token_ids: Sequence[int],
    seq_len: int,
    *,
    batch_size: int = 1,
) -> list[np.ndarray]:
    """Slice BPE ``token_ids`` into deterministic ``int32[B, seq_len + 1]`` training windows."""
    win = int(seq_len) + 1
    b = int(batch_size)
    raw = np.asarray(token_ids, dtype=np.int32)
    while raw.size < win * max(6, b + 2):
        raw = np.concatenate([raw, raw])
    stride = max(1, win // 3)
    starts = list(range(0, raw.size - win + 1, stride))
    batches: list[np.ndarray] = []
    for i in range(0, len(starts) - b + 1, b):
        rows = [raw[starts[i + j] : starts[i + j] + win] for j in range(b)]
        batches.append(np.stack(rows, axis=0))
    return batches


def evaluate_model_bpb_f64(
    model: HNetSmolModel,
    params: dict[str, np.ndarray],
    data: str | bytes,
    *,
    bpe: ByteLevelBPE | None = None,
    max_windows: int | None = None,
) -> dict[str, Any]:
    """Evaluate exact apples-to-apples Bits-Per-Byte (BPB) over UTF-8 ``data`` in ``float64``.

    Handles both BPE models (normalizing total NLL nats by exact decoded UTF-8 byte count of
    every predicted target token!) and byte-level models (``byte_smol``, ``hnet1_smol``,
    ``hnet2_smol``), also returning per-stage empirical compression ratios and ``|``-delimited
    learned boundary samples on the first window.
    """
    raw_bytes = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    cfg = model.cfg
    seq_len = int(cfg.seq_len)
    ignore_index = -100

    if cfg.variant == "bpe_smol":
        if bpe is None:
            raise ValueError("evaluate_model_bpb_f64 requires bpe tokenizer for variant='bpe_smol'")
        stream = bpe.encode(raw_bytes)
    else:
        stream = list(raw_bytes)

    if len(stream) < 2:
        raise ValueError("evaluation stream must have at least 2 units")

    # Non-overlapping windows covering the sequence (padding final window with ignore_index=-100)
    win_inps: list[np.ndarray] = []
    win_tgts: list[np.ndarray] = []
    win_pred_units: list[int] = []
    win_pred_bytes: list[int] = []

    pos = 0
    n_stream = len(stream)
    while pos < n_stream - 1:
        end = min(pos + seq_len + 1, n_stream)
        chunk = stream[pos:end]
        n_pred = len(chunk) - 1
        inp = np.zeros((seq_len,), dtype=np.int32)
        tgt = np.full((seq_len,), ignore_index, dtype=np.int32)
        inp[:n_pred] = chunk[:-1]
        tgt[:n_pred] = chunk[1:]
        win_inps.append(inp)
        win_tgts.append(tgt)
        win_pred_units.append(n_pred)
        if cfg.variant == "bpe_smol":
            assert bpe is not None
            win_pred_bytes.append(len(bpe.decode(chunk[1:])))
        else:
            win_pred_bytes.append(n_pred)
        pos += seq_len
        if max_windows is not None and len(win_inps) >= int(max_windows):
            break

    cos, sin = ag.rope_cos_sin(int(cfg.main_seq_len), int(cfg.head_dim), theta=float(cfg.rope_theta))

    total_nll_nats = 0.0
    total_pred_units = 0
    total_pred_bytes = 0
    stage_ratios_acc: list[list[float]] = [[] for _ in range(cfg.num_stages)]
    first_boundary_viz: str | None = None

    for w_idx, (inp, tgt, n_u, n_b) in enumerate(
        zip(win_inps, win_tgts, win_pred_units, win_pred_bytes, strict=True)
    ):
        doc = np.zeros((1, seq_len), dtype=np.int32)
        # Mask padded tail slots in doc_id for byte models so router ignores tail padding
        if cfg.is_hierarchical and n_u < seq_len:
            doc[0, n_u:] = -1
        res = model.forward_ref_f64(
            params,
            inp,
            doc_id=doc,
            rope_cos=cos,
            rope_sin=sin,
            target_ids=tgt,
            ignore_index=ignore_index,
        )
        ce = float(res["ce_loss"])
        total_nll_nats += ce * float(n_u)
        total_pred_units += n_u
        total_pred_bytes += n_b

        for si, st_diag in enumerate(res.get("stages", [])):
            stage_ratios_acc[si].append(float(st_diag["empirical_compression"]))
        if w_idx == 0 and cfg.is_hierarchical and res.get("stages"):
            b0 = res["stages"][0]["b_mask_i32"][0][:n_u]
            first_boundary_viz = format_byte_boundaries(inp[:n_u], b0)

    mean_loss_nats = total_nll_nats / float(max(1, total_pred_units))
    bpb = compute_bpb(
        mean_loss_nats,
        num_predicted_units=total_pred_units,
        num_predicted_utf8_bytes=total_pred_bytes,
    )
    emp_stage_ratios = [
        round(float(np.mean(vals)), 3) for vals in stage_ratios_acc if vals
    ]
    if cfg.variant == "bpe_smol":
        effective_compression = float(total_pred_bytes) / float(max(1, total_pred_units))
    elif emp_stage_ratios:
        effective_compression = float(math.prod(emp_stage_ratios))
    else:
        effective_compression = 1.0

    return {
        "variant": cfg.variant,
        "mean_ce_nats": mean_loss_nats,
        "bpb": bpb,
        "num_predicted_units": total_pred_units,
        "num_predicted_utf8_bytes": total_pred_bytes,
        "stage_empirical_ratios": emp_stage_ratios,
        "effective_compression": round(effective_compression, 3),
        "target_ratios": list(cfg.target_ratios),
        "target_compression": round(cfg.total_target_compression, 3),
        "stage0_boundary_sample": first_boundary_viz,
    }


# ---------------------------------------------------------------------------
# 4-Way Controlled Benchmark Runner (CPU Demo & Blackwell GPU)
# ---------------------------------------------------------------------------


def _extract_gpu_params_numpy(cuda_params: dict[str, Any]) -> dict[str, np.ndarray]:
    import sleek
    from sleek.quant import bf16_u16_to_f32

    out: dict[str, np.ndarray] = {}
    for name, tensor in cuda_params.items():
        if str(tensor.dtype.name) == "bfloat16":
            u16 = tensor.view(sleek.uint16).to("cpu").numpy()
            out[name] = bf16_u16_to_f32(u16).reshape(tuple(int(d) for d in tensor.shape))
        else:
            out[name] = np.asarray(tensor.to("cpu").numpy(), dtype=np.float32)
    return out


def _train_single_variant_cpu(
    cfg: HNetSmolConfig,
    corpus_bytes: bytes,
    bpe: ByteLevelBPE,
    *,
    steps: int,
    seed: int,
    verbose: bool,
) -> tuple[dict[str, Any], HNetSmolModel, dict[str, np.ndarray]]:
    model = HNetSmolModel(cfg)
    params = model.init_params(seed=seed)
    step_fn = model.build_step(batch_size=1, dtype="float32")
    step_fn.slab_plan.verify_no_overlap()
    opt = model.make_optimizer(params, lr=cfg.peak_lr, weight_decay=cfg.weight_decay, seed=seed)

    if cfg.variant == "bpe_smol":
        tok_stream = bpe.encode(corpus_bytes)
        windows = make_token_windows(tok_stream, cfg.seq_len, batch_size=1)
        bytes_per_step = float(cfg.seq_len) * bpe.bytes_per_token(corpus_bytes)
    else:
        windows = make_byte_windows(corpus_bytes, cfg.seq_len, batch_size=1)
        bytes_per_step = float(cfg.seq_len)

    batches = [model.prepare_batch_numpy(w) for w in windows]
    init_eval = evaluate_model_bpb_f64(model, params, corpus_bytes, bpe=bpe, max_windows=6)

    loss_history: list[float] = []
    t0 = time.perf_counter()
    for step_idx in range(int(steps)):
        cur_lr = wsd_lr(
            step_idx,
            peak_lr=cfg.peak_lr,
            min_lr=cfg.min_lr,
            warmup_steps=min(cfg.warmup_steps, max(1, int(steps) // 5)),
            total_steps=int(steps),
            decay_fraction=0.25,
        )
        opt.set_lr(cur_lr)
        batch = batches[step_idx % len(batches)]
        loss_val, grads = step_fn.run_numpy({**batch, **params})
        opt.step(grads)
        loss_history.append(float(loss_val))
    elapsed_s = max(1e-9, time.perf_counter() - t0)

    final_eval = evaluate_model_bpb_f64(model, params, corpus_bytes, bpe=bpe, max_windows=6)
    vram_plan = model.plan_vram(batch_size=1, device="b200", dtype="float32", optimizer="adamw")

    domain_boundaries: dict[str, str] = {}
    if cfg.is_hierarchical:
        for dom_name, dom_text in MULTI_DOMAIN_CORPUS.items():
            dom_ev = evaluate_model_bpb_f64(model, params, dom_text, bpe=bpe, max_windows=1)
            if dom_ev["stage0_boundary_sample"] is not None:
                domain_boundaries[dom_name] = dom_ev["stage0_boundary_sample"]

    bytes_per_sec = (bytes_per_step * float(steps)) / elapsed_s
    record = {
        "variant": cfg.variant,
        "preset": cfg.name,
        "arch_layout": cfg.arch_layout,
        "param_count": cfg.parameter_count(),
        "seq_len": int(cfg.seq_len),
        "main_seq_len": int(cfg.main_seq_len),
        "steps": int(steps),
        "elapsed_s": round(elapsed_s, 4),
        "throughput_bytes_per_sec": round(bytes_per_sec, 1),
        "initial_loss": round(loss_history[0], 5),
        "final_loss": round(loss_history[-1], 5),
        "initial_bpb": round(float(init_eval["bpb"]), 4),
        "final_bpb": round(float(final_eval["bpb"]), 4),
        "bpb_drop": round(float(init_eval["bpb"]) - float(final_eval["bpb"]), 4),
        "empirical_stage_ratios": final_eval["stage_empirical_ratios"],
        "effective_compression": final_eval["effective_compression"],
        "target_compression": final_eval["target_compression"],
        "slab_peak_mib": round(int(vram_plan["slab_peak_bytes"]) / float(1 << 20), 3),
        "slab_savings_pct": round(float(vram_plan["slab_savings_pct"]), 2),
        "total_vram_mib": round(int(vram_plan["total_accounted_bytes"]) / float(1 << 20), 3),
        "domain_boundaries": domain_boundaries,
    }
    if verbose:
        print(
            f"  [{cfg.variant:10s}] params={cfg.parameter_count():7,d} | "
            f"BPB {record['initial_bpb']:.3f} -> {record['final_bpb']:.3f} "
            f"(Δ={-record['bpb_drop']:+.3f}) | comp={record['effective_compression']:.2f}x "
            f"(tgt={record['target_compression']:.1f}x) | {record['throughput_bytes_per_sec']:.0f} B/s"
        )
    return record, model, params


def _train_single_variant_gpu(
    cfg: HNetSmolConfig,
    corpus_bytes: bytes,
    bpe: ByteLevelBPE,
    *,
    steps: int,
    batch_size: int,
    seed: int,
    verbose: bool,
) -> tuple[dict[str, Any], HNetSmolModel, dict[str, np.ndarray]]:
    model = HNetSmolModel(cfg, use_dynamic_doc_mask=cfg.is_hierarchical)
    p_specs = model.param_specs(dtype=cfg.dtype)
    cpu_params = model.init_params(seed=seed)
    init_eval = evaluate_model_bpb_f64(model, cpu_params, corpus_bytes, bpe=bpe, max_windows=4)
    cuda_params = params_to_cuda(cpu_params, p_specs, device="cuda")

    trainer = ag.Trainer(
        model.make_loss_fn(batch_size=batch_size, use_embedding_segments=True),
        params=cuda_params,
        batch_specs=model.batch_specs(batch_size=batch_size, use_embedding_segments=True),
        lr=float(cfg.peak_lr),
        betas=(float(cfg.adam_beta1), float(cfg.adam_beta2)),
        weight_decay=float(cfg.weight_decay),
        param_lr_scales=model.param_lr_scales(),
        param_wd_scales=model.param_wd_scales(),
        max_grad_norm=float(cfg.max_grad_norm),
        warmup_steps=max(1, int(steps) // 5),
        total_steps=int(steps),
        min_lr=float(cfg.min_lr),
        name=f"gpu_{cfg.name}",
    )

    if cfg.variant == "bpe_smol":
        tok_stream = bpe.encode(corpus_bytes)
        windows = make_token_windows(tok_stream, cfg.seq_len, batch_size=batch_size)
        bytes_per_step = float(batch_size * cfg.seq_len) * bpe.bytes_per_token(corpus_bytes)
    else:
        windows = make_byte_windows(corpus_bytes, cfg.seq_len, batch_size=batch_size)
        bytes_per_step = float(batch_size * cfg.seq_len)

    batches = [model.prepare_batch_numpy(w, use_embedding_segments=True) for w in windows]
    losses: list[float] = []
    t0 = time.perf_counter()
    for step_idx in range(int(steps)):
        loss_val = float(trainer.step(batches[step_idx % len(batches)]))
        losses.append(loss_val)
    elapsed_s = max(1e-9, time.perf_counter() - t0)

    trained_np = _extract_gpu_params_numpy(cuda_params)
    final_eval = evaluate_model_bpb_f64(model, trained_np, corpus_bytes, bpe=bpe, max_windows=4)
    summary = trainer.summary()

    domain_boundaries: dict[str, str] = {}
    if cfg.is_hierarchical:
        for dom_name, dom_text in MULTI_DOMAIN_CORPUS.items():
            dom_ev = evaluate_model_bpb_f64(model, trained_np, dom_text, bpe=bpe, max_windows=1)
            if dom_ev["stage0_boundary_sample"] is not None:
                domain_boundaries[dom_name] = dom_ev["stage0_boundary_sample"]

    bytes_per_sec = (bytes_per_step * float(steps)) / elapsed_s
    record = {
        "variant": cfg.variant,
        "preset": cfg.name,
        "arch_layout": cfg.arch_layout,
        "param_count": cfg.parameter_count(),
        "seq_len": int(cfg.seq_len),
        "main_seq_len": int(cfg.main_seq_len),
        "steps": int(steps),
        "elapsed_s": round(elapsed_s, 4),
        "throughput_bytes_per_sec": round(bytes_per_sec, 1),
        "initial_loss": round(losses[0], 5),
        "final_loss": round(losses[-1], 5),
        "initial_bpb": round(float(init_eval["bpb"]), 4),
        "final_bpb": round(float(final_eval["bpb"]), 4),
        "bpb_drop": round(float(init_eval["bpb"]) - float(final_eval["bpb"]), 4),
        "empirical_stage_ratios": final_eval["stage_empirical_ratios"],
        "effective_compression": final_eval["effective_compression"],
        "target_compression": final_eval["target_compression"],
        "trainer_summary": summary,
        "domain_boundaries": domain_boundaries,
    }
    if verbose:
        print(
            f"  [GPU {cfg.variant:10s}] params={cfg.parameter_count():9,d} | "
            f"BPB {record['initial_bpb']:.3f} -> {record['final_bpb']:.3f} "
            f"(Δ={-record['bpb_drop']:+.3f}) | comp={record['effective_compression']:.2f}x | "
            f"{record['throughput_bytes_per_sec']:.0f} B/s"
        )
    return record, model, trained_np


def run_4way_benchmark(
    *,
    mode: str = "cpu_demo",
    steps: int = 20,
    batch_size: int = 1,
    seed: int = 0,
    verbose: bool = True,
    return_artifacts: bool = False,
) -> dict[str, Any]:
    """Run the 4-way controlled Playbook benchmark (``bpe_smol``, ``byte_smol``, ``hnet1_smol``, ``hnet2_smol``)."""
    corpus_text = "".join(MULTI_DOMAIN_CORPUS.values())
    corpus_bytes = corpus_text.encode("utf-8")

    if mode == "gpu":
        bpe_vocab = 1024
        bpe = ByteLevelBPE.train(list(MULTI_DOMAIN_CORPUS.values()), vocab_size=bpe_vocab, min_freq=2)
        bpe_vocab_aligned = ((bpe.vocab_size + 7) // 8) * 8
        cfgs = [
            _cfg_mod.bpe_smol_gpu_smoke(vocab_size=bpe_vocab_aligned),
            _cfg_mod.byte_smol_gpu_smoke(),
            _cfg_mod.hnet1_smol_gpu_smoke(),
            _cfg_mod.hnet2_smol_gpu_smoke(),
        ]
    elif mode == "cpu_demo":
        bpe_vocab = 384
        bpe = ByteLevelBPE.train(list(MULTI_DOMAIN_CORPUS.values()), vocab_size=bpe_vocab, min_freq=2)
        cfgs = [
            _cfg_mod.bpe_smol_tiny_ci(vocab_size=bpe.vocab_size),
            _cfg_mod.byte_smol_tiny_ci(),
            _cfg_mod.hnet1_smol_tiny_ci(),
            _cfg_mod.hnet2_smol_tiny_ci(),
        ]
    else:
        raise ValueError(f"mode must be 'cpu_demo' or 'gpu', got {mode!r}")

    if verbose:
        print(
            f"=== H-Net Smol 4-Way Benchmark ({mode}, steps={steps}, corpus={len(corpus_bytes)} UTF-8 bytes, "
            f"BPE vocab={bpe.vocab_size}, BPE={bpe.bytes_per_token(corpus_bytes):.2f} B/tok) ==="
        )

    results: dict[str, dict[str, Any]] = {}
    models_out: dict[str, HNetSmolModel] = {}
    params_out: dict[str, dict[str, np.ndarray]] = {}

    bpe_params = cfgs[0].parameter_count()
    for cfg in cfgs:
        if mode == "gpu":
            rec, mdl, prm = _train_single_variant_gpu(
                cfg, corpus_bytes, bpe, steps=steps, batch_size=batch_size, seed=seed, verbose=verbose
            )
        else:
            rec, mdl, prm = _train_single_variant_cpu(
                cfg, corpus_bytes, bpe, steps=steps, seed=seed, verbose=verbose
            )
        rec["param_ratio_vs_bpe"] = round(cfg.parameter_count() / float(max(1, bpe_params)), 4)
        results[cfg.variant] = rec
        models_out[cfg.variant] = mdl
        params_out[cfg.variant] = prm

    if verbose:
        for h_var in ("hnet1_smol", "hnet2_smol"):
            bnds = results[h_var].get("domain_boundaries", {})
            if bnds:
                print(f"\nLearned Stage-0 byte boundaries ({h_var}):")
                for dom_name, viz in bnds.items():
                    print(f"  [{dom_name:12s}] {viz}")

    report: dict[str, Any] = {
        "mode": mode,
        "steps": int(steps),
        "seed": int(seed),
        "corpus_utf8_bytes": len(corpus_bytes),
        "bpe_vocab_size": bpe.vocab_size,
        "bpe_corpus_bytes_per_token": round(bpe.bytes_per_token(corpus_bytes), 3),
        "variants": results,
    }
    if return_artifacts:
        report["_artifacts"] = {
            "bpe": bpe,
            "models": models_out,
            "params": params_out,
        }
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-PyTorch Blackwell H-Net Smol 4-Way Playbook Benchmark")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--cpu-demo", action="store_true", help="Run 4-way controlled CPU demo")
    mode.add_argument("--gpu", action="store_true", help="Run 4-way controlled Blackwell GPU training via ag.Trainer")
    ap.add_argument("--steps", type=int, default=20, help="Optimization steps per variant")
    ap.add_argument("--batch-size", type=int, default=1, help="Batch size (GPU mode)")
    ap.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    ap.add_argument("--json-out", type=str, default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)

    run_mode = "gpu" if args.gpu else "cpu_demo"
    report = run_4way_benchmark(
        mode=run_mode,
        steps=int(args.steps),
        batch_size=int(args.batch_size),
        seed=int(args.seed),
        verbose=True,
    )
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote 4-way benchmark report to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
