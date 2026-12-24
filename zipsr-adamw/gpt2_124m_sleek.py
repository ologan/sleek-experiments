# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Vanilla GPT-2 124M Parity Model & Data Pipeline built on public Sleek APIs.

Faithfully matches ``bench_gpt2_124m_wsd_4k.py`` (``GPT2Small124M``):
  - ``12L / 12H / 768D``, ``dh = 64``, ``inter = 3072``, ``seq_len = 1024``,
  - ``vocab_size = 50257`` stored in 128-aligned ``vocab_padded = 50304`` (``393 x 128``) with
    ``ag.linear_cross_entropy(..., valid_vocab=50257, chunk_size=chunk_size)`` so
    ``d_wte[50257:] == 0.0`` identically every step,
  - Pre-LN ``ag.layer_norm`` (auto-fuses ``ag.add_layer_norm`` across all 25 LayerNorms via
    Sleek's e-graph optimizer), ``ag.gelu(..., approximate="tanh")`` (auto-fuses ``gelu_tanh -> MX8``
    in MXFP8 blocks), fat ``c_attn`` ``[3*D, D]`` + fused ``ag.qkv_split_transpose`` matching
    ``GPT2Small124M``'s exact 124-tensor parameter layout, full linear biases, learned ``wpe`` via
    static ``ag.embedding`` CSR (``0`` CPU prep / ``0`` HtoD per step), tied ``lm_head = wte`` (``bias=False``),
  - Deterministic init (``std = 0.02``, ``0.02 / sqrt(24)`` on ``c_proj.weight``, ``1.0`` on
    ``ln_*.weight``, ``0.0`` on all biases and ``wte[50257:]``),
  - Both ``precision_mode="bf16"`` (strict optimizer parity) and ``precision_mode="mxfp8_hybrid"``
    (keeping ``wte``, ``wpe``, ``ln_*``, first 2 blocks ``0..1``, last 2 blocks ``10..11``,
    FA4 attention, and LM head in BF16/FP32 while middle 8 blocks ``2..9`` use ``ag.mxfp8_linear``
    with fused ``add_layer_norm -> MX8``).

100% PyTorch-free and uses public Sleek APIs only.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sleek
import sleek.autograd as ag
from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16
from zipsr_adamw import ZipSRAdamW

EXPECTED_MAGIC: int = 20240520
GLOBAL_BATCH_TOKENS: int = 524_288
SEQ_LEN: int = 1024
VOCAB_SIZE: int = 50257
VOCAB_PADDED: int = 50304  # 393 * 128
N_LAYER: int = 12
N_HEAD: int = 12
N_EMBD: int = 768
HEAD_DIM: int = N_EMBD // N_HEAD
MLP_INTER: int = 4 * N_EMBD
LN_EPS: float = 1.0e-5

SEED: int = 42
MAX_STEPS: int = 4000
WARMUP_STEPS: int = 200
STABLE_END_STEP: int = 3400
DECAY_STEPS: int = 600
MAX_LR: float = 6.0e-4
BETAS: tuple[float, float] = (0.9, 0.95)
EPS: float = 1.0e-8
WEIGHT_DECAY: float = 0.1
GRAD_CLIP: float = 1.0

EMB_PARAM_NAMES: frozenset[str] = frozenset({"wte.weight", "wpe.weight"})


@dataclass(frozen=True)
class GPT2Config:
    """Vanilla GPT-2 124M architecture & precision configuration."""

    vocab_size: int = VOCAB_SIZE
    vocab_padded: int = VOCAB_PADDED
    n_layer: int = N_LAYER
    n_head: int = N_HEAD
    n_embd: int = N_EMBD
    seq_len: int = SEQ_LEN
    ln_eps: float = LN_EPS
    precision_mode: str = "bf16"  # "bf16" or "mxfp8_hybrid"
    mxfp8_block_start: int = 2
    mxfp8_block_end: int = 10  # exclusive -> blocks 2..9 (middle 8 blocks)
    chunk_size: int = 8192
    recompute_logits: bool = False

    def __post_init__(self) -> None:
        if self.precision_mode not in ("bf16", "mxfp8_hybrid"):
            raise ValueError(
                f"GPT2Config.precision_mode must be 'bf16' or 'mxfp8_hybrid', got {self.precision_mode!r}"
            )
        if self.vocab_padded < self.vocab_size:
            raise ValueError(f"vocab_padded ({self.vocab_padded}) must be >= vocab_size ({self.vocab_size})")
        if (self.n_embd % self.n_head) != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def mlp_inter(self) -> int:
        return 4 * self.n_embd

    def block_uses_mxfp8(self, layer_idx: int) -> bool:
        return (
            self.precision_mode == "mxfp8_hybrid"
            and self.mxfp8_block_start <= int(layer_idx) < self.mxfp8_block_end
        )


def wsd_1_sqrt_lr(
    step_1based: int,
    *,
    max_lr: float = MAX_LR,
    warmup_steps: int = WARMUP_STEPS,
    stable_end_step: int = STABLE_END_STEP,
    decay_steps: int = DECAY_STEPS,
) -> float:
    """Exact WSD 1-sqrt -> 0.0 schedule for 1-based step in ``1..4000`` matching ``bench_gpt2_124m_wsd_4k.py``."""
    s = int(step_1based)
    if s <= warmup_steps:
        return float(max_lr) * (float(s) / float(warmup_steps))
    if s <= stable_end_step:
        return float(max_lr)
    prog = min(1.0, max(0.0, float(s - stable_end_step) / float(decay_steps)))
    return float(max_lr) * max(0.0, 1.0 - math.sqrt(prog))


class BinShardReader:
    """Deterministic uint16 FineWeb-10B shard reader with serializable cursor (zero PyTorch).

    By default (``consume_lookahead=False``), each ``next_microbatch()`` reads ``B*T + 1`` tokens
    for ``(x = buf[:-1], y = buf[1:])`` while advancing the stream cursor by exactly ``B*T`` tokens.
    This guarantees that any ``(batch_size, micro_steps)`` factorization of ``GLOBAL_BATCH_TOKENS``
    (e.g. ``BS=128 x 4`` vs ``BS=256 x 2`` vs ``BS=64 x 8``) sees the **exact identical** sequence
    of ``(x, y)`` token pairs. Pass ``consume_lookahead=True`` to advance by ``B*T + 1`` per
    microbatch for strict fixed-microbatch cursor parity with ``ref_bench_gpt2_124m_wsd_4k.py``.
    """

    def __init__(
        self,
        shards: Sequence[Path | str],
        batch_size: int,
        seq_len: int = SEQ_LEN,
        *,
        consume_lookahead: bool = False,
    ) -> None:
        self.shards: list[Path] = [Path(s) for s in shards]
        if not self.shards:
            raise ValueError("BinShardReader requires at least one shard path")
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.consume_lookahead = bool(consume_lookahead)
        self.shard_idx = 0
        self.token_offset = 0
        self.epoch = 0
        self._cache: dict[int, np.ndarray] = {}

    def _get_tokens(self, idx: int) -> np.ndarray:
        if idx not in self._cache:
            if len(self._cache) >= 2:
                self._cache.pop(next(iter(self._cache)))
            shard_path = self.shards[idx]
            hdr = np.fromfile(shard_path, dtype=np.int32, count=256)
            if int(hdr[0]) != EXPECTED_MAGIC:
                raise ValueError(f"Bad magic {int(hdr[0])} != {EXPECTED_MAGIC} in {shard_path}")
            n_tok = int(hdr[2])
            self._cache[idx] = np.fromfile(shard_path, dtype=np.uint16, offset=1024, count=n_tok)
        return self._cache[idx]

    def reset(self) -> None:
        self.shard_idx = 0
        self.token_offset = 0
        self.epoch = 0

    def state_dict(self) -> dict[str, int]:
        return {
            "shard_idx": int(self.shard_idx),
            "token_offset": int(self.token_offset),
            "epoch": int(self.epoch),
        }

    def load_state_dict(self, st: Mapping[str, int]) -> None:
        self.shard_idx = int(st["shard_idx"])
        self.token_offset = int(st["token_offset"])
        self.epoch = int(st["epoch"])

    def _read_span(self, count: int, *, advance: bool) -> np.ndarray:
        buf = np.empty(count, dtype=np.int32)
        filled = 0
        s_idx = self.shard_idx
        t_off = self.token_offset
        ep = self.epoch
        while filled < count:
            toks = self._get_tokens(s_idx)
            avail = len(toks) - t_off
            take = min(count - filled, avail)
            buf[filled : filled + take] = toks[t_off : t_off + take]
            filled += take
            t_off += take
            if t_off >= len(toks):
                t_off = 0
                s_idx += 1
                if s_idx >= len(self.shards):
                    s_idx = 0
                    ep += 1
        if advance:
            self.shard_idx = s_idx
            self.token_offset = t_off
            self.epoch = ep
        return buf

    def next_microbatch(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(x: int32[B, T], y: int32[B, T])``."""
        n_tok = self.batch_size * self.seq_len
        if self.consume_lookahead:
            buf = self._read_span(n_tok + 1, advance=True)
            x = buf[:-1].reshape(self.batch_size, self.seq_len).copy()
            y = buf[1:].reshape(self.batch_size, self.seq_len).copy()
            return x, y
        # Read B*T advancing cursor, then peek 1 lookahead token without advancing cursor.
        x_flat = self._read_span(n_tok, advance=True)
        next_tok = self._read_span(1, advance=False)
        y_flat = np.empty(n_tok, dtype=np.int32)
        if n_tok > 1:
            y_flat[:-1] = x_flat[1:]
        y_flat[-1] = next_tok[0]
        return (
            x_flat.reshape(self.batch_size, self.seq_len),
            y_flat.reshape(self.batch_size, self.seq_len),
        )

    def next_sleek_microbatch(self, vocab_padded: int = VOCAB_PADDED) -> dict[str, np.ndarray]:
        """Return one Sleek ``Trainer`` microbatch dict including CSR embedding segments."""
        x, y = self.next_microbatch()
        return prepare_gpt2_microbatch(x, y, vocab_padded=vocab_padded)

    def next_sleek_step_batches(
        self,
        micro_steps: int,
        *,
        vocab_padded: int = VOCAB_PADDED,
    ) -> list[dict[str, np.ndarray]]:
        """Return ``micro_steps`` Sleek microbatch dicts for one global optimizer step."""
        return [self.next_sleek_microbatch(vocab_padded=vocab_padded) for _ in range(int(micro_steps))]


def prepare_gpt2_microbatch(
    input_ids: np.ndarray,
    targets: np.ndarray,
    *,
    vocab_padded: int = VOCAB_PADDED,
) -> dict[str, np.ndarray]:
    """Pack ``(input_ids, targets)`` into a flat Sleek batch dict with deterministic CSR segments."""
    x_flat = np.ascontiguousarray(np.asarray(input_ids, dtype=np.int32).reshape(-1))
    y_flat = np.ascontiguousarray(np.asarray(targets, dtype=np.int32).reshape(-1))
    tok_offsets, tok_pos = ag.prepare_embedding_segments(x_flat, int(vocab_padded))
    return {
        "input_ids": x_flat,
        "tok_offsets": tok_offsets,
        "tok_pos": tok_pos,
        "targets": y_flat,
    }


def gpt2_124m_batch_specs(cfg: GPT2Config, batch_size: int) -> dict[str, tuple[tuple[int, ...], str]]:
    """Return ``batch_specs`` for ``ag.Trainer`` / ``ag.value_and_grad``."""
    m = int(batch_size) * int(cfg.seq_len)
    return {
        "input_ids": ((m,), "int32"),
        "tok_offsets": ((int(cfg.vocab_padded) + 1,), "int32"),
        "tok_pos": ((m,), "int32"),
        "targets": ((m,), "int32"),
    }


def make_gpt2_124m_static_inputs(
    cfg: GPT2Config,
    batch_size: int,
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    """Precompute static ``wpe`` position indices & CSR segments once (0 CPU prep / 0 HtoD per step)."""
    pos_ids = np.tile(np.arange(cfg.seq_len, dtype=np.int32), int(batch_size))
    pos_offsets, pos_pos = ag.prepare_embedding_segments(pos_ids, cfg.seq_len)
    raw = {
        "pos_ids": np.ascontiguousarray(pos_ids),
        "pos_offsets": np.ascontiguousarray(pos_offsets),
        "pos_pos": np.ascontiguousarray(pos_pos),
    }
    if device == "cpu":
        return raw
    return {k: sleek.from_numpy(v).to(device) for k, v in raw.items()}


def _to_device_param(arr_f32: np.ndarray, dtype_name: str, device: str) -> Any:
    if dtype_name == "bfloat16":
        u16 = f32_to_bf16_u16(np.asarray(arr_f32, dtype=np.float32))
        if device == "cpu":
            return u16
        return sleek.from_numpy(u16).view(sleek.bfloat16).to(device)
    if dtype_name == "float32":
        f32 = np.ascontiguousarray(arr_f32, dtype=np.float32)
        if device == "cpu":
            return f32
        return sleek.from_numpy(f32).to(device)
    raise ValueError(f"Unsupported param dtype {dtype_name!r}")


def init_gpt2_124m_params(
    cfg: GPT2Config | None = None,
    *,
    seed: int = SEED,
    device: str = "cuda",
) -> dict[str, Any]:
    """Deterministically initialize Vanilla GPT-2 124M parameters (zero PyTorch).

    Init rules match ``GPT2Small124M._deterministic_init``:
      - ``wte.weight``: ``N(0, 0.02^2)`` on ``[:vocab_size]``, exact ``0.0`` on ``[vocab_size:]``, BF16 live
      - ``wpe.weight``: ``N(0, 0.02^2)``, BF16 live
      - ``blocks.{i}.ln_{1,2}.weight``, ``ln_f.weight``: ``1.0``, FP32
      - ``blocks.{i}.ln_{1,2}.bias``, ``ln_f.bias``, all linear ``*.bias``: ``0.0``, FP32
      - ``blocks.{i}.attn.c_attn.weight``, ``blocks.{i}.mlp.c_fc.weight``: ``N(0, 0.02^2)``, BF16
      - ``blocks.{i}.attn.c_proj.weight``, ``blocks.{i}.mlp.c_proj.weight``:
        ``N(0, (0.02 / sqrt(2 * n_layer))^2)``, BF16
    """
    c = cfg if cfg is not None else GPT2Config()
    rng = np.random.default_rng(int(seed))
    proj_std = 0.02 / math.sqrt(2.0 * float(c.n_layer))
    d = int(c.n_embd)
    inter = int(c.mlp_inter)

    params: dict[str, Any] = {}
    wte = np.zeros((c.vocab_padded, d), dtype=np.float32)
    wte[: c.vocab_size] = (rng.standard_normal((c.vocab_size, d)) * 0.02).astype(np.float32)
    params["wte.weight"] = _to_device_param(wte, "bfloat16", device)

    wpe = (rng.standard_normal((c.seq_len, d)) * 0.02).astype(np.float32)
    params["wpe.weight"] = _to_device_param(wpe, "bfloat16", device)

    for i in range(c.n_layer):
        p = f"blocks.{i}"
        params[f"{p}.ln_1.weight"] = _to_device_param(np.ones((d,), dtype=np.float32), "float32", device)
        params[f"{p}.ln_1.bias"] = _to_device_param(np.zeros((d,), dtype=np.float32), "float32", device)

        c_attn_w = (rng.standard_normal((3 * d, d)) * 0.02).astype(np.float32)
        params[f"{p}.attn.c_attn.weight"] = _to_device_param(c_attn_w, "bfloat16", device)
        params[f"{p}.attn.c_attn.bias"] = _to_device_param(np.zeros((3 * d,), dtype=np.float32), "float32", device)

        params[f"{p}.attn.c_proj.weight"] = _to_device_param(
            (rng.standard_normal((d, d)) * proj_std).astype(np.float32), "bfloat16", device
        )
        params[f"{p}.attn.c_proj.bias"] = _to_device_param(np.zeros((d,), dtype=np.float32), "float32", device)

        params[f"{p}.ln_2.weight"] = _to_device_param(np.ones((d,), dtype=np.float32), "float32", device)
        params[f"{p}.ln_2.bias"] = _to_device_param(np.zeros((d,), dtype=np.float32), "float32", device)

        params[f"{p}.mlp.c_fc.weight"] = _to_device_param(
            (rng.standard_normal((inter, d)) * 0.02).astype(np.float32), "bfloat16", device
        )
        params[f"{p}.mlp.c_fc.bias"] = _to_device_param(np.zeros((inter,), dtype=np.float32), "float32", device)
        params[f"{p}.mlp.c_proj.weight"] = _to_device_param(
            (rng.standard_normal((d, inter)) * proj_std).astype(np.float32), "bfloat16", device
        )
        params[f"{p}.mlp.c_proj.bias"] = _to_device_param(np.zeros((d,), dtype=np.float32), "float32", device)

    params["ln_f.weight"] = _to_device_param(np.ones((d,), dtype=np.float32), "float32", device)
    params["ln_f.bias"] = _to_device_param(np.zeros((d,), dtype=np.float32), "float32", device)
    return params


def from_gpt2_ref_numpy_dict(
    ref_sd: Mapping[str, np.ndarray],
    cfg: GPT2Config | None = None,
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    """Convert a ``GPT2Small124M`` FP32 NumPy state dict into Sleek ``gpt2_124m_sleek`` params."""
    c = cfg if cfg is not None else GPT2Config()
    d = int(c.n_embd)
    out: dict[str, Any] = {}

    wte_src = np.asarray(ref_sd["wte.weight"], dtype=np.float32)
    if wte_src.shape[0] < c.vocab_size or wte_src.shape[1] != d:
        raise ValueError(f"Unexpected wte.weight shape {wte_src.shape}")
    wte_pad = np.zeros((c.vocab_padded, d), dtype=np.float32)
    wte_pad[: c.vocab_size] = wte_src[: c.vocab_size]
    out["wte.weight"] = _to_device_param(wte_pad, "bfloat16", device)
    out["wpe.weight"] = _to_device_param(np.asarray(ref_sd["wpe.weight"], dtype=np.float32), "bfloat16", device)

    for i in range(c.n_layer):
        p = f"blocks.{i}"
        out[f"{p}.ln_1.weight"] = _to_device_param(ref_sd[f"{p}.ln_1.weight"], "float32", device)
        out[f"{p}.ln_1.bias"] = _to_device_param(ref_sd[f"{p}.ln_1.bias"], "float32", device)

        c_attn_w = np.asarray(ref_sd[f"{p}.attn.c_attn.weight"], dtype=np.float32)
        c_attn_b = np.asarray(ref_sd[f"{p}.attn.c_attn.bias"], dtype=np.float32)
        out[f"{p}.attn.c_attn.weight"] = _to_device_param(c_attn_w, "bfloat16", device)
        out[f"{p}.attn.c_attn.bias"] = _to_device_param(c_attn_b, "float32", device)

        out[f"{p}.attn.c_proj.weight"] = _to_device_param(ref_sd[f"{p}.attn.c_proj.weight"], "bfloat16", device)
        out[f"{p}.attn.c_proj.bias"] = _to_device_param(ref_sd[f"{p}.attn.c_proj.bias"], "float32", device)
        out[f"{p}.ln_2.weight"] = _to_device_param(ref_sd[f"{p}.ln_2.weight"], "float32", device)
        out[f"{p}.ln_2.bias"] = _to_device_param(ref_sd[f"{p}.ln_2.bias"], "float32", device)
        out[f"{p}.mlp.c_fc.weight"] = _to_device_param(ref_sd[f"{p}.mlp.c_fc.weight"], "bfloat16", device)
        out[f"{p}.mlp.c_fc.bias"] = _to_device_param(ref_sd[f"{p}.mlp.c_fc.bias"], "float32", device)
        out[f"{p}.mlp.c_proj.weight"] = _to_device_param(ref_sd[f"{p}.mlp.c_proj.weight"], "bfloat16", device)
        out[f"{p}.mlp.c_proj.bias"] = _to_device_param(ref_sd[f"{p}.mlp.c_proj.bias"], "float32", device)

    out["ln_f.weight"] = _to_device_param(ref_sd["ln_f.weight"], "float32", device)
    out["ln_f.bias"] = _to_device_param(ref_sd["ln_f.bias"], "float32", device)
    return out


def _param_to_f32_np(val: Any) -> np.ndarray:
    if isinstance(val, np.ndarray):
        if val.dtype == np.uint16:
            return bf16_u16_to_f32(val)
        return val.astype(np.float32, copy=True)
    arr = val.cpu().numpy()
    if str(val.dtype.name) == "bfloat16":
        return bf16_u16_to_f32(arr.view(np.uint16))
    return arr.astype(np.float32, copy=True)


def to_gpt2_ref_numpy_dict(
    params: Mapping[str, Any],
    cfg: GPT2Config | None = None,
) -> dict[str, np.ndarray]:
    """Export Sleek ``gpt2_124m_sleek`` params (or FP32 HostPolyakEMA dict) to ``GPT2Small124M`` layout."""
    c = cfg if cfg is not None else GPT2Config()
    out: dict[str, np.ndarray] = {}
    wte = _param_to_f32_np(params["wte.weight"])[: c.vocab_size].copy()
    out["wte.weight"] = wte
    out["lm_head.weight"] = wte
    out["wpe.weight"] = _param_to_f32_np(params["wpe.weight"])

    for i in range(c.n_layer):
        p = f"blocks.{i}"
        out[f"{p}.ln_1.weight"] = _param_to_f32_np(params[f"{p}.ln_1.weight"])
        out[f"{p}.ln_1.bias"] = _param_to_f32_np(params[f"{p}.ln_1.bias"])
        out[f"{p}.attn.c_attn.weight"] = _param_to_f32_np(params[f"{p}.attn.c_attn.weight"])
        out[f"{p}.attn.c_attn.bias"] = _param_to_f32_np(params[f"{p}.attn.c_attn.bias"])
        out[f"{p}.attn.c_proj.weight"] = _param_to_f32_np(params[f"{p}.attn.c_proj.weight"])
        out[f"{p}.attn.c_proj.bias"] = _param_to_f32_np(params[f"{p}.attn.c_proj.bias"])
        out[f"{p}.ln_2.weight"] = _param_to_f32_np(params[f"{p}.ln_2.weight"])
        out[f"{p}.ln_2.bias"] = _param_to_f32_np(params[f"{p}.ln_2.bias"])
        out[f"{p}.mlp.c_fc.weight"] = _param_to_f32_np(params[f"{p}.mlp.c_fc.weight"])
        out[f"{p}.mlp.c_fc.bias"] = _param_to_f32_np(params[f"{p}.mlp.c_fc.bias"])
        out[f"{p}.mlp.c_proj.weight"] = _param_to_f32_np(params[f"{p}.mlp.c_proj.weight"])
        out[f"{p}.mlp.c_proj.bias"] = _param_to_f32_np(params[f"{p}.mlp.c_proj.bias"])

    out["ln_f.weight"] = _param_to_f32_np(params["ln_f.weight"])
    out["ln_f.bias"] = _param_to_f32_np(params["ln_f.bias"])
    return out


def gpt2_124m_hidden(
    cfg: GPT2Config,
    batch_size: int,
    t: Mapping[str, ag.Var],
) -> ag.Var:
    """Compute final pre-LM-head normalized hidden states ``[B*T, D]`` inside ``sleek.autograd``."""
    b = int(batch_size)
    seq = int(cfg.seq_len)
    m = b * seq
    h = int(cfg.n_head)
    d = int(cfg.n_embd)

    tok_emb = ag.embedding(
        t["wte.weight"],
        t["input_ids"],
        offsets=t["tok_offsets"],
        pos=t["tok_pos"],
    )
    pos_emb = ag.embedding(
        t["wpe.weight"],
        t["pos_ids"],
        offsets=t["pos_offsets"],
        pos=t["pos_pos"],
    )
    x = ag.add(tok_emb, pos_emb)

    for i in range(cfg.n_layer):
        p = f"blocks.{i}"
        lin = ag.mxfp8_linear if cfg.block_uses_mxfp8(i) else ag.linear

        # Pre-LN 1: auto-fuses with upstream residual add into add_layer_norm (+ fused MX8 in blocks 2..9)
        h1 = ag.layer_norm(x, t[f"{p}.ln_1.weight"], t[f"{p}.ln_1.bias"], eps=cfg.ln_eps)

        # Single fat c_attn [M, 3*D] projection + fused pure-PTX PDL qkv_split_transpose (0 fan-out adds!)
        qkv = lin(h1, t[f"{p}.attn.c_attn.weight"], t[f"{p}.attn.c_attn.bias"])
        q, k, v = ag.qkv_split_transpose(ag.reshape(qkv, (b, seq, 3 * d)), h)
        attn_y = ag.attention(q, k, v, causal=True)
        attn_flat = ag.reshape(ag.transpose(attn_y, 1, 2), (m, d))
        attn_out = lin(attn_flat, t[f"{p}.attn.c_proj.weight"], t[f"{p}.attn.c_proj.bias"])
        x = ag.add(x, attn_out)

        # Pre-LN 2: auto-fuses with x = x + attn_out into add_layer_norm (+ fused MX8 in blocks 2..9)
        h2 = ag.layer_norm(x, t[f"{p}.ln_2.weight"], t[f"{p}.ln_2.bias"], eps=cfg.ln_eps)
        ff = ag.gelu(
            lin(h2, t[f"{p}.mlp.c_fc.weight"], t[f"{p}.mlp.c_fc.bias"]),
            approximate="tanh",
        )
        mlp_out = lin(ff, t[f"{p}.mlp.c_proj.weight"], t[f"{p}.mlp.c_proj.bias"])
        x = ag.add(x, mlp_out)

    # Final LN: auto-fuses with last block's x = x + mlp_out into add_layer_norm
    return ag.layer_norm(x, t["ln_f.weight"], t["ln_f.bias"], eps=cfg.ln_eps)


def build_gpt2_124m_loss_fn(cfg: GPT2Config, batch_size: int) -> Callable[..., ag.Var]:
    """Return ``loss_fn(**tensors) -> scalar_loss`` using fused chunked ``ag.linear_cross_entropy``."""
    def _loss_fn(**tensors: ag.Var) -> ag.Var:
        hidden = gpt2_124m_hidden(cfg, batch_size, tensors)
        return ag.linear_cross_entropy(
            hidden,
            tensors["wte.weight"],
            tensors["targets"],
            chunk_size=cfg.chunk_size,
            valid_vocab=cfg.vocab_size,
            recompute_logits=cfg.recompute_logits,
        )

    return _loss_fn


def build_gpt2_124m_logits_fn(cfg: GPT2Config, batch_size: int) -> Callable[..., ag.Var]:
    """Return ``logits_fn(**tensors) -> logits[B*T, vocab_padded]`` (for exact forward-logit parity checks)."""
    def _logits_fn(**tensors: ag.Var) -> ag.Var:
        hidden = gpt2_124m_hidden(cfg, batch_size, tensors)
        return ag.linear(hidden, tensors["wte.weight"])

    return _logits_fn


def gpt2_124m_param_groups(
    params: Mapping[str, Any],
    *,
    emb_state_fp32: bool = True,
    cautious_2d_only: bool = True,
    weight_decay: float = WEIGHT_DECAY,
) -> dict[str, Any]:
    """Build exact ZipSR-AdamW parameter-grouping kwargs matching ``bench_gpt2_124m_wsd_4k.py``.

    Grouping rules:
      - ``ndim >= 2``: ``wd_scale = 1.0`` (effective WD ``0.1``); ``ndim < 2``: ``wd_scale = 0.0``
      - ``emb_state_fp32=True``: ``wte.weight`` & ``wpe.weight`` kept in FP32 master + FP32 m/v
      - All 1D params (``ln_*`` weights/biases + all linear biases) kept in FP32 (``promote_native_fp32=True``)
      - ``use_cautious=True``, ``cautious_mode="per_tensor"``, ``cautious_2d_only=cautious_2d_only``,
        and embeddings exempt from Cautious masking (matching reference Group 2 ``cautious_exempt=True``).
    """
    param_wd_scales: dict[str, float] = {}
    fp32_param_names: set[str] = set()
    for nm, p in params.items():
        ndim = int(p.ndim)
        param_wd_scales[nm] = 1.0 if ndim >= 2 else 0.0
        if ndim < 2 or (emb_state_fp32 and (nm in EMB_PARAM_NAMES)):
            fp32_param_names.add(nm)

    return {
        "weight_decay": float(weight_decay),
        "param_wd_scales": param_wd_scales,
        "fp32_param_names": frozenset(fp32_param_names),
        "promote_native_fp32": True,
        "use_cautious": True,
        "cautious_mode": "per_tensor",
        "cautious_2d_only": bool(cautious_2d_only),
        "cautious_exempt_tokens": ("wte", "wpe", "lm_head"),
    }


def build_gpt2_124m_trainer(
    cfg: GPT2Config | None = None,
    *,
    params: dict[str, Any] | None = None,
    batch_size: int = 8,
    micro_steps: int = 4,
    single_graph_micro_steps: bool = True,
    lr: float = MAX_LR,
    betas: tuple[float, float] = BETAS,
    eps: float = EPS,
    weight_decay: float = WEIGHT_DECAY,
    max_grad_norm: float | None = GRAD_CLIP,
    emb_state_fp32: bool = True,
    cautious_2d_only: bool = True,
    allow_tail_kahan: bool = True,
    weight_mode: str = "bf16_sr_noeco",
    act_grad_dtype: str = "bfloat16",
    enable_pdl: bool = True,
    use_wsd_schedule: bool = True,
    seed: int = SEED,
    device: str = "cuda",
    target: str | None = None,
    zipsr_target: str | None = None,
    locality_domain: int | None = None,
    attn_nondet_dq: bool = False,
    attn_fwd_cta_group: int | None = None,
    attn_bwd_persistent: bool | None = None,
    name: str | None = None,
) -> ag.Trainer:
    """Build a single-CUDAGraph zero-PyTorch ``ag.Trainer`` for Vanilla GPT-2 124M + ZipSR-AdamW v4."""
    c = cfg if cfg is not None else GPT2Config()
    p_dict = params if params is not None else init_gpt2_124m_params(c, seed=seed, device=device)
    static_inputs = make_gpt2_124m_static_inputs(c, batch_size, device=device)
    batch_specs = gpt2_124m_batch_specs(c, batch_size)
    loss_fn = build_gpt2_124m_loss_fn(c, batch_size)

    pg = gpt2_124m_param_groups(
        p_dict,
        emb_state_fp32=emb_state_fp32,
        cautious_2d_only=cautious_2d_only,
        weight_decay=weight_decay,
    )
    opt = ZipSRAdamW(
        p_dict,
        lr=float(lr),
        betas=betas,
        eps=float(eps),
        weight_decay=float(pg["weight_decay"]),
        param_wd_scales=pg["param_wd_scales"],
        max_grad_norm=max_grad_norm,
        fp32_param_names=pg["fp32_param_names"],
        promote_native_fp32=pg["promote_native_fp32"],
        use_cautious=pg["use_cautious"],
        cautious_mode=pg["cautious_mode"],
        cautious_2d_only=pg["cautious_2d_only"],
        cautious_exempt_tokens=pg["cautious_exempt_tokens"],
        weight_mode=str(weight_mode),
        allow_tail_kahan=bool(allow_tail_kahan),
        kernel_version="v4",
        use_pdl=bool(enable_pdl),
        seed=int(seed),
        target=(zipsr_target if zipsr_target is not None else target),
    )

    lr_sched: Callable[[int], float] | None = (
        (lambda step_0based: wsd_1_sqrt_lr(step_0based + 1, max_lr=lr))
        if use_wsd_schedule
        else None
    )

    return ag.Trainer(
        loss_fn,
        params=p_dict,
        batch_specs=batch_specs,
        static_inputs=static_inputs,
        lr=float(lr),
        betas=betas,
        eps=float(eps),
        weight_decay=float(pg["weight_decay"]),
        max_grad_norm=max_grad_norm,
        optimizer=opt,
        lr_schedule=lr_sched,
        micro_steps=int(micro_steps),
        single_graph_micro_steps=bool(single_graph_micro_steps),
        device=device,
        target=target,
        act_grad_dtype=act_grad_dtype,
        locality_domain=locality_domain,
        enable_pdl=bool(enable_pdl),
        attn_nondet_dq=bool(attn_nondet_dq),
        attn_fwd_cta_group=attn_fwd_cta_group,
        attn_bwd_persistent=attn_bwd_persistent,
        optimize=True,
        name=name or f"gpt2_124m_{c.precision_mode}",
    )


__all__ = [
    "BETAS",
    "DECAY_STEPS",
    "EMB_PARAM_NAMES",
    "EPS",
    "EXPECTED_MAGIC",
    "GLOBAL_BATCH_TOKENS",
    "GRAD_CLIP",
    "HEAD_DIM",
    "LN_EPS",
    "MAX_LR",
    "MAX_STEPS",
    "MLP_INTER",
    "N_EMBD",
    "N_HEAD",
    "N_LAYER",
    "SEED",
    "SEQ_LEN",
    "STABLE_END_STEP",
    "VOCAB_PADDED",
    "VOCAB_SIZE",
    "WARMUP_STEPS",
    "WEIGHT_DECAY",
    "BinShardReader",
    "GPT2Config",
    "build_gpt2_124m_logits_fn",
    "build_gpt2_124m_loss_fn",
    "build_gpt2_124m_trainer",
    "from_gpt2_ref_numpy_dict",
    "gpt2_124m_batch_specs",
    "gpt2_124m_hidden",
    "gpt2_124m_param_groups",
    "init_gpt2_124m_params",
    "make_gpt2_124m_static_inputs",
    "prepare_gpt2_microbatch",
    "to_gpt2_ref_numpy_dict",
    "wsd_1_sqrt_lr",
]
