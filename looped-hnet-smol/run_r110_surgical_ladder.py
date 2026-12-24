# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Round 110 Step 2: 8-Arm H-Net Surgical Fix Ladder (``BPE_ref`` + ``H0 -> H5b``).

Isolates each Cartesia v4 H-Net architectural fix one variable at a time on RTX 5070 Ti
(``rtx_20m``, ~20M params, ``seed=0``, ``BS=8``, ``target_train_bytes=24,576,000`` =
3,000 byte steps at ``L=1024``, WSD ``1-sqrt`` 15% decay, warmup 100, ``wd=0.1``,
``clip=1.0``, ``act_grad_dtype="bfloat16"``, ``enable_pdl=True``, ``split_dt_proj=True``,
``reset_ssd_on_doc=True``, NO looping on any arm):

  1. ``BPE_ref``                   — ``bpe_smol`` (``V=8192``, ``seq_len=320``, byte-matched)
  2. ``H0_r109_broken``            — exact R109 broken ``hnet1_smol`` config
  3. ``H1_no_dechunk_norm``        — ``H0`` + ``use_dechunk_norm=False``
  4. ``H2_plus_enc_mamba_norms``   — ``H1`` + ``add_encoder_final_norm=True`` + ``use_rmsnorm_gated=True``
  5. ``H3_plus_fp32_zero_res``     — ``H2`` + ``residual_proj_init="zero"`` + ``residual_proj_dtype="float32"``
  6. ``H4_full_cartesia_n6``       — ``H3`` + ``ratio_loss_weight=0.03`` + ``use_pad_dimension=True``
                                     + ``core_norm_after_slice=True`` + ``fix_core_final_norm_lr=True``
  7. ``H5a_cartesia_n4``           — ``H4`` + ``target_ratio=4.0``, ``max_chunks=384``
  8. ``H5b_cartesia_m2_d384_n4``   — ``H4`` + ``target_ratio=4.0``, ``max_chunks=384``,
                                     ``num_encoder_layers=2``, ``num_decoder_layers=2``,
                                     ``d_model=384``, ``d_state=32``, ``headdim=32`` (``nheads=24``)

Hard invariants:
  - 100% PyTorch-free (zero ``torch`` imports), zero private ``sleek._*`` imports.
  - Background thread batch prefetching (``BatchPrefetcher``) + process-wide kernel reuse.
  - Supports ``--arm <name>`` (single or comma-separated shard worker) and ``--parallel 2``
    (default orchestrator spawning 2 concurrent workers inside a single ``gpu-gate`` hold).
  - Atomic flocked JSON receipt flushing to ``results/r110_surgical_ladder.json``.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import math
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import sleek

# ---------------------------------------------------------------------------
# Hermetic Local Module Loader (Zero sys.modules Shadowing)
# ---------------------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent


def _load_local(mod_name: str) -> ModuleType:
    path = _THIS_DIR / f"{mod_name}.py"
    ns_key = f"looped_hnet_smol.{mod_name}"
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


_cfg = _load_local("config")
_mdl = _load_local("model")
_dp = _load_local("data_pipeline")
_probes = _load_local("probes")
_re = _load_local("run_experiments")

LoopedHNetConfig = _cfg.LoopedHNetConfig
StageSpec = _cfg.StageSpec
get_preset = _cfg.get_preset
LoopedHNetSmolModel = _mdl.LoopedHNetSmolModel

DEFAULT_CORPORA_300M_DIR: Path = _dp.DEFAULT_CORPORA_300M_DIR
ByteLevelBPE = _dp.ByteLevelBPE
PackedBatchSampler = _dp.PackedBatchSampler
build_corpus_eval_batches = _dp.build_corpus_eval_batches
compute_bpb = _dp.compute_bpb
load_bpe_tokenizer = _dp.load_bpe_tokenizer
load_corpus_split = _dp.load_corpus_split

compute_component_grad_norms = _probes.compute_component_grad_norms
compute_router_semantic_probe = _probes.compute_router_semantic_probe
run_core_ablation_probe = _probes.run_core_ablation_probe

BatchPrefetcher = _re.BatchPrefetcher
RouterHealthAccumulator = _re.RouterHealthAccumulator
assert_strictly_causal_v3_config = _re.assert_strictly_causal_v3_config
atomic_write_json = _re.atomic_write_json
config_to_init_dict = _re.config_to_init_dict
load_or_init_receipt = _re.load_or_init_receipt
locked_update_receipt = _re.locked_update_receipt
make_v3_trainer = _re.make_v3_trainer
params_to_f32_numpy = _re.params_to_f32_numpy
release_resource = _re.release_resource
save_params_npz = _re.save_params_npz

# ---------------------------------------------------------------------------
# Constants & Canonical Arm Ordering
# ---------------------------------------------------------------------------

DEFAULT_OUT_PATH: Path = _THIS_DIR / "results" / "r110_surgical_ladder.json"
DEFAULT_CKPT_DIR: Path = Path("/data/agent/sleek/dl/r110_checkpoints")

ARM_ORDER: tuple[str, ...] = (
    "BPE_ref",
    "H0_r109_broken",
    "H1_no_dechunk_norm",
    "H2_plus_enc_mamba_norms",
    "H3_plus_fp32_zero_res",
    "H4_full_cartesia_n6",
    "H5a_cartesia_n4",
    "H5b_cartesia_m2_d384_n4",
)

# Balanced 2-worker shard plan grouping kernel-compatible topologies together for max kernel reuse
DEFAULT_TWO_WORKER_SHARDS: tuple[tuple[str, ...], tuple[str, ...]] = (
    (
        "H0_r109_broken",
        "H1_no_dechunk_norm",
        "H2_plus_enc_mamba_norms",
        "H3_plus_fp32_zero_res",
    ),
    (
        "BPE_ref",
        "H4_full_cartesia_n6",
        "H5a_cartesia_n4",
        "H5b_cartesia_m2_d384_n4",
    ),
)

TARGET_TRAIN_BYTES: int = 24_576_000  # 3,000 byte steps * BS=8 * L=1024
BYTE_STEPS: int = 3000
BATCH_SIZE: int = 8
BYTE_SEQ_LEN: int = 1024
BPE_SEQ_LEN: int = 320
BPE_VOCAB_SIZE: int = 8192
BPE_V8192_MIXED_BPT: float = 3.2345  # measured on r109_corpora_300m/mixed_val (manifest.json)
SEED: int = 0
GRAD_NORM_STEPS: tuple[int, ...] = (0, 50, 200, 500, 1500, 2999)
EVAL_DOMAINS: tuple[str, ...] = ("mixed_val", "fineweb_val", "nemotron_code_val", "enwik8_val")
CORE_PROBE_DOMAINS: tuple[str, ...] = ("mixed_val", "nemotron_code_val")
DEFAULT_MAX_EVAL_BYTES: int = 1_048_576  # 1 MiB exact paired eval spans per split
DEFAULT_PROBE_TOKENS: int = 4096  # 4 full 1,024-byte sequences per split (~14s CPU each)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sampler_seed(seed: int) -> int:
    return 104 + int(seed) * 1009


# ---------------------------------------------------------------------------
# Exact Dynamic Step Matching for BPE_ref
# ---------------------------------------------------------------------------


def compute_exact_bpe_steps_for_target_bytes(
    train_corpus: Any,
    bpe_tok: Any,
    *,
    batch_size: int,
    seq_len_bpe: int,
    target_train_bytes: int,
    seed: int = SEED,
) -> tuple[int, int]:
    """Deterministically match ``BPE_ref`` step count to ``target_train_bytes`` within 1 batch.

    Replays the exact ``PackedBatchSampler`` stream (same seed & order as training) so the
    final ``total_train_bytes`` matches ``target_train_bytes`` to within ~0.04% (far tighter
    than the ±0.5% tolerance).
    """
    sampler = PackedBatchSampler(
        train_corpus,
        batch_size=int(batch_size),
        seq_len=int(seq_len_bpe),
        bpe=bpe_tok,
        seed=_sampler_seed(seed),
        shuffle_docs=True,
    )
    target = int(target_train_bytes)
    cum = 0
    steps = 0
    prev_cum = 0
    while cum < target:
        prev_cum = cum
        cum += int(sampler.next_batch().n_raw_bytes)
        steps += 1
        if steps > 100_000:
            raise RuntimeError("BPE step matcher exceeded safety limit (100,000 steps)")
    if steps > 1 and abs(prev_cum - target) < abs(cum - target):
        return steps - 1, prev_cum
    return steps, cum


# ---------------------------------------------------------------------------
# Exact 8-Arm Configuration Builder
# ---------------------------------------------------------------------------


def build_arm_config(
    arm_name: str,
    *,
    bpe_steps: int,
    byte_steps: int = BYTE_STEPS,
    bpe_bpt: float = BPE_V8192_MIXED_BPT,
    cpu_smoke: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Build exact ``LoopedHNetConfig`` + descriptive metadata for one of the 8 surgical arms."""
    if arm_name not in ARM_ORDER:
        raise ValueError(f"Unknown arm {arm_name!r}; expected one of {ARM_ORDER}")

    scale = "tiny_ci" if cpu_smoke else "rtx_20m"
    bs = 2 if cpu_smoke else BATCH_SIZE
    eff_dt = "float32" if cpu_smoke else "bfloat16"
    eff_byte_steps = 4 if cpu_smoke else int(byte_steps)
    eff_bpe_steps = 4 if cpu_smoke else int(bpe_steps)
    warmup = 1 if cpu_smoke else min(100, max(1, eff_byte_steps // 10))
    bpe_warmup = 1 if cpu_smoke else min(100, max(1, eff_bpe_steps // 10))

    common_train: dict[str, Any] = {
        "batch_size": bs,
        "micro_steps": 1,
        "dtype": eff_dt,
        "optimizer_mode": "adamw",
        "lr_schedule": "wsd",
        "peak_lr": 1e-3,
        "min_lr": 1e-4,
        "wsd_decay_fraction": 0.15,
        "wsd_decay_style": "1-sqrt",
        "weight_decay": 0.1,
        "max_grad_norm": 1.0,
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "adam_eps": 1e-8,
        "z_loss_coeff": 0.0,
        "loop_depth": 1,
        "depth_mode": "fixed",
        "keep_residual_2d": True,
    }

    if arm_name == "BPE_ref":
        base = get_preset("bpe_smol", scale, budget="iso_param")
        ov: dict[str, Any] = {
            **common_train,
            "name": "r110_BPE_ref",
            "total_steps": eff_bpe_steps,
            "warmup_steps": bpe_warmup,
            "vocab_size": (384 if cpu_smoke else BPE_VOCAB_SIZE),
            "seq_len": (16 if cpu_smoke else BPE_SEQ_LEN),
            "bpe_bytes_per_token": (2.0 if cpu_smoke else float(bpe_bpt)),
            "main_lr_multiplier": 1.0,
            "core_lr_scale": 1.0,
        }
        cfg = base.with_overrides(**ov)
        meta = {
            "arm_name": arm_name,
            "description": "Dense SmolLM3 BPE baseline (V=8192, seq_len=320, byte-matched)",
            "delta_from_prev": "BPE reference baseline",
            "alignment_note": None,
        }
        return cfg, meta

    # Base H0: exact R109 broken hnet1_smol config
    base_h = get_preset("hnet1_smol", scale, budget="iso_param")
    st0_base = base_h.stages[0]

    h0_stage_kw: dict[str, Any] = {
        "use_dechunk_norm": True,
        "use_rmsnorm_gated": False,
        "add_encoder_final_norm": False,
        "residual_proj_init": "small",
        "residual_proj_dtype": ("float32" if cpu_smoke else "bfloat16"),
        "ratio_loss_weight": 0.50,
        "use_pad_dimension": False,
        "lr_multiplier": 2.0,
        "target_ratio": 6.0,
        "max_chunks": (12 if cpu_smoke else 256),
    }
    h0_model_kw: dict[str, Any] = {
        **common_train,
        "name": f"r110_{arm_name}",
        "total_steps": eff_byte_steps,
        "warmup_steps": warmup,
        "seq_len": (32 if cpu_smoke else BYTE_SEQ_LEN),
        "main_lr_multiplier": 1.0,
        "core_lr_scale": 1.0,
        "split_dt_proj": True,
        "reset_ssd_on_doc": True,
        "core_norm_after_slice": False,
        "fix_core_final_norm_lr": False,
        "m_cap_ratio": 1.5,
    }

    stage_kw = dict(h0_stage_kw)
    model_kw = dict(h0_model_kw)
    alignment_note: str | None = None

    if arm_name == "H0_r109_broken":
        desc = "Exact R109 broken H-Net1 config"
        delta = "Baseline broken H-Net1"
    elif arm_name == "H1_no_dechunk_norm":
        stage_kw["use_dechunk_norm"] = False
        desc = "H0 + use_dechunk_norm=False (removes spurious post-residual RMSNorm)"
        delta = "use_dechunk_norm: True -> False"
    elif arm_name == "H2_plus_enc_mamba_norms":
        stage_kw["use_dechunk_norm"] = False
        stage_kw["add_encoder_final_norm"] = True
        stage_kw["use_rmsnorm_gated"] = True
        desc = "H1 + add_encoder_final_norm=True + use_rmsnorm_gated=True"
        delta = "+add_encoder_final_norm, +use_rmsnorm_gated"
    elif arm_name == "H3_plus_fp32_zero_res":
        stage_kw["use_dechunk_norm"] = False
        stage_kw["add_encoder_final_norm"] = True
        stage_kw["use_rmsnorm_gated"] = True
        stage_kw["residual_proj_init"] = "zero"
        stage_kw["residual_proj_dtype"] = "float32"
        desc = "H2 + residual_proj_init='zero' + residual_proj_dtype='float32'"
        delta = "+residual_proj_init='zero', +residual_proj_dtype='float32'"
    elif arm_name == "H4_full_cartesia_n6":
        stage_kw["use_dechunk_norm"] = False
        stage_kw["add_encoder_final_norm"] = True
        stage_kw["use_rmsnorm_gated"] = True
        stage_kw["residual_proj_init"] = "zero"
        stage_kw["residual_proj_dtype"] = "float32"
        stage_kw["ratio_loss_weight"] = 0.03
        stage_kw["use_pad_dimension"] = True
        model_kw["core_norm_after_slice"] = True
        model_kw["fix_core_final_norm_lr"] = True
        desc = "H3 + ratio_loss_weight=0.03 + use_pad_dimension=True + core_norm_after_slice=True + fix_core_final_norm_lr=True"
        delta = "+ratio_loss_weight=0.03, +use_pad_dimension, +core_norm_after_slice, +fix_core_final_norm_lr"
    elif arm_name == "H5a_cartesia_n4":
        stage_kw["use_dechunk_norm"] = False
        stage_kw["add_encoder_final_norm"] = True
        stage_kw["use_rmsnorm_gated"] = True
        stage_kw["residual_proj_init"] = "zero"
        stage_kw["residual_proj_dtype"] = "float32"
        stage_kw["ratio_loss_weight"] = 0.03
        stage_kw["use_pad_dimension"] = True
        stage_kw["target_ratio"] = 4.0
        stage_kw["max_chunks"] = 16 if cpu_smoke else 384
        model_kw["core_norm_after_slice"] = True
        model_kw["fix_core_final_norm_lr"] = True
        desc = "H4 + target_ratio=4.0, max_chunks=384 (matching BPE compression)"
        delta = "target_ratio: 6.0 -> 4.0, max_chunks: 256 -> 384"
    elif arm_name == "H5b_cartesia_m2_d384_n4":
        stage_kw["use_dechunk_norm"] = False
        stage_kw["add_encoder_final_norm"] = True
        stage_kw["use_rmsnorm_gated"] = True
        stage_kw["residual_proj_init"] = "zero"
        stage_kw["residual_proj_dtype"] = "float32"
        stage_kw["ratio_loss_weight"] = 0.03
        stage_kw["use_pad_dimension"] = True
        stage_kw["target_ratio"] = 4.0
        stage_kw["max_chunks"] = 16 if cpu_smoke else 384
        stage_kw["num_encoder_layers"] = 2
        stage_kw["num_decoder_layers"] = 2
        if cpu_smoke:
            stage_kw["d_model"] = 24
            stage_kw["d_state"] = 8
            stage_kw["headdim"] = 8
        else:
            # d_model=384, expand=2 -> d_inner=768.
            # headdim=64 gives nheads=12 (non-multiple-of-8 -> TMA 16B alignment ExtentError on dt_proj);
            # headdim=48 is rejected by GPU mamba2_ssd_chunk_scan (requires headdim in {32, 64, 128});
            # headdim=32 gives nheads=24 (exact multiple of 8, 100% Blackwell TMA aligned).
            stage_kw["d_model"] = 384
            stage_kw["d_state"] = 32
            stage_kw["headdim"] = 32
            alignment_note = (
                "Used headdim=32 (nheads=24) for d_model=384, d_inner=768 so nheads is a multiple of 8 "
                "(Blackwell TMA 16B alignment; headdim=64 gives nheads=12 which fails dt_proj TMA check, "
                "and GPU mamba2_ssd_chunk_scan requires headdim in {32, 64, 128})."
            )
        model_kw["core_norm_after_slice"] = True
        model_kw["fix_core_final_norm_lr"] = True
        desc = "H4 + N=4, M=384, 2+2 Mamba-2 layers at d_model=384 (384:512=1:1.33), d_state=32, headdim=32"
        delta = "enc/dec: 4/4 -> 2/2, d_model: 256 -> 384, d_state: 16 -> 32, headdim: 64 -> 32, N=4, M=384"
    else:
        raise ValueError(f"Unhandled arm {arm_name!r}")

    new_st0 = replace(st0_base, **stage_kw)
    cfg = base_h.with_overrides(**model_kw, stages=(new_st0,))
    ok_align, issues = cfg.check_blackwell_alignment()
    if not cpu_smoke and not ok_align:
        raise RuntimeError(f"Arm {arm_name} failed Blackwell alignment check: {issues}")

    meta = {
        "arm_name": arm_name,
        "description": desc,
        "delta_from_prev": delta,
        "alignment_note": alignment_note,
    }
    return cfg, meta


# ---------------------------------------------------------------------------
# Paired Evaluation + Router Semantic Probe Capture (Zero Extra GPU Forwards)
# ---------------------------------------------------------------------------


def evaluate_split_with_optional_router_capture(
    eval_fn: Any,
    model: Any,
    packed_batches: Sequence[Any],
    *,
    use_embedding_segments: bool,
    capture_router_arrays: bool = False,
    capture_sample0_snippet: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    """Evaluate exact Cartesia BPB on a split, optionally capturing full-split router probe data."""
    cfg = model.cfg
    target_ratios = [float(st.target_ratio) for st in cfg.stages] if cfg.stages else None

    total_nll = 0.0
    total_valid_tok = 0
    total_raw_bytes = 0
    batches_scored = 0
    acc = RouterHealthAccumulator(target_ratios=target_ratios)

    raw_rows_list: list[np.ndarray] = []
    p_eff_list: list[np.ndarray] = []
    b_mask_list: list[np.ndarray] = []
    doc_id_list: list[np.ndarray] = []
    sample0_snippet: str | None = None

    for b_idx, pb in enumerate(packed_batches):
        if int(pb.n_valid_tokens) <= 0 or int(pb.n_raw_bytes) <= 0:
            continue
        batch_np = model.prepare_batch_numpy(
            pb, use_embedding_segments=use_embedding_segments, training=False
        )
        _tot_loss, aux = eval_fn(batch_np)
        lm_key = "lm_loss_main" if "lm_loss_main" in aux else "lm_loss"
        lm_loss = float(np.asarray(aux[lm_key], dtype=np.float64).reshape(-1)[0])
        if not math.isfinite(lm_loss):
            continue

        n_tok = int(pb.n_valid_tokens)
        n_bytes = int(pb.n_raw_bytes)
        total_nll += lm_loss * float(n_tok)
        total_valid_tok += n_tok
        total_raw_bytes += n_bytes
        batches_scored += 1

        doc_arr = np.asarray(batch_np.get("doc_id", pb.doc_id), dtype=np.int32)
        acc.update(aux, doc_id=doc_arr, weight=float(n_tok))

        if cfg.is_hierarchical and "s0_p_eff" in aux and "s0_b_mask" in aux:
            p_b = np.asarray(aux["s0_p_eff"], dtype=np.float32)
            m_b = np.asarray(aux["s0_b_mask"], dtype=np.int32)
            if p_b.ndim == 1:
                p_b = p_b.reshape(pb.input_ids.shape)
            if m_b.ndim == 1:
                m_b = m_b.reshape(pb.input_ids.shape)
            if capture_router_arrays:
                raw_rows_list.append(np.asarray(pb.input_ids, dtype=np.int32))
                p_eff_list.append(p_b)
                b_mask_list.append(m_b)
                doc_id_list.append(doc_arr.reshape(pb.input_ids.shape))
            if capture_sample0_snippet and b_idx == 0:
                sp_probe = compute_router_semantic_probe(
                    pb.input_ids[:1],
                    p_b[:1],
                    m_b[:1],
                    doc_id=doc_arr.reshape(pb.input_ids.shape)[:1],
                    max_snippet_chars=160,
                )
                sample0_snippet = str(sp_probe["sample_segmented_text"])

    health = acc.finalize()
    if total_valid_tok <= 0 or total_raw_bytes <= 0:
        eval_dict: dict[str, Any] = {
            "bpb": None,
            "mean_nll_nats": None,
            "n_valid_tokens": 0,
            "n_raw_bytes": 0,
            "batches_scored": 0,
        }
        return eval_dict, None, sample0_snippet

    mean_nll = total_nll / float(total_valid_tok)
    bpb = compute_bpb(mean_nll, n_valid_tokens=total_valid_tok, n_raw_bytes=total_raw_bytes)
    eval_dict = {
        "bpb": float(bpb),
        "mean_nll_nats": float(mean_nll),
        "n_valid_tokens": int(total_valid_tok),
        "n_raw_bytes": int(total_raw_bytes),
        "batches_scored": int(batches_scored),
        "ratio_loss": float(health["ratio_loss"]) if health.get("ratio_loss") is not None else 0.0,
    }
    if "s0" in health["stages"]:
        st0 = health["stages"]["s0"]
        eval_dict["s0_router"] = {
            "boundary_rate_F": float(st0["boundary_rate_F"]),
            "mean_p_eff": float(st0["mean_p_eff"]),
            "p_eff_std": float(st0["p_eff_std"]),
            "overflow_frac_nonempty": float(st0["overflow_frac_nonempty"]),
            "overflow_frac_full_rows": st0["overflow_frac_full_rows"],
            "mean_chunk_count": float(st0["mean_chunk_count"]),
            "empirical_compression": float(st0["empirical_compression"]),
            "m_cap": int(st0["m_cap"]),
            "n_nonempty_rows": int(st0["n_nonempty_rows"]),
            "n_full_rows": int(st0["n_full_rows"]),
            "collapsed": bool(st0["collapsed"]),
        }

    router_probe: dict[str, Any] | None = None
    if capture_router_arrays and raw_rows_list:
        all_raw = np.concatenate(raw_rows_list, axis=0)
        all_p = np.concatenate(p_eff_list, axis=0)
        all_b = np.concatenate(b_mask_list, axis=0)
        all_doc = np.concatenate(doc_id_list, axis=0)
        router_probe = compute_router_semantic_probe(
            all_raw,
            all_p,
            all_b,
            doc_id=all_doc,
            max_snippet_chars=160,
        )
        s0_r = eval_dict.get("s0_router", {})
        router_probe["overflow_frac_nonempty"] = s0_r.get("overflow_frac_nonempty")
        router_probe["overflow_frac_full_rows"] = s0_r.get("overflow_frac_full_rows")
        router_probe["empirical_compression"] = s0_r.get("empirical_compression")
        router_probe["mean_chunk_count"] = s0_r.get("mean_chunk_count")
        router_probe["m_cap"] = s0_r.get("m_cap")

    return eval_dict, router_probe, sample0_snippet


# ---------------------------------------------------------------------------
# Single-Arm Execution
# ---------------------------------------------------------------------------


def _extract_grad_snapshot_for_step(
    trainer: Any,
    batch_np: Mapping[str, np.ndarray],
    *,
    step_idx: int,
    cpu_grads_before: Mapping[str, np.ndarray] | None,
) -> dict[str, Any]:
    if trainer.is_gpu:
        sleek.cuda.synchronize()
        g_raw = compute_component_grad_norms(trainer.runner.grads())
    else:
        g_raw = compute_component_grad_norms(cpu_grads_before or {})
    return {
        "step": int(step_idx),
        "core_pct": float(g_raw.get("core_pct", 0.0)),
        "s0_enc_pct": float(g_raw.get("s0_enc_pct", 0.0)),
        "s0_dec_pct": float(g_raw.get("s0_dec_pct", 0.0)),
        "s0_router_pct": float(g_raw.get("s0_router_pct", 0.0)),
        "s0_dechunk_pct": float(g_raw.get("s0_dechunk_pct", 0.0)),
        "embed_lm_pct": float(g_raw.get("embed_lm_pct", 0.0)),
        "total_l2": float(g_raw.get("total", 0.0)),
        "norms": {k: float(v) for k, v in g_raw["norms"].items()},
        "l2_ratio_pct": {k: float(v) for k, v in g_raw["l2_ratio_pct"].items()},
    }


def run_single_arm(
    arm_name: str,
    *,
    train_corpus: Any,
    bpe_tok: Any,
    paired_evals: Mapping[str, Mapping[str, Any]],
    bpe_steps: int,
    byte_steps: int,
    device: str,
    cpu_smoke: bool,
    probe_tokens: int,
    ckpt_dir: Path | None,
) -> dict[str, Any]:
    """Train, evaluate, and mechanistically probe one surgical ladder arm."""
    total_t0 = time.perf_counter()
    emp_bpt = float(paired_evals["mixed_val"]["stats"]["bytes_per_token"])
    cfg, arm_meta = build_arm_config(
        arm_name,
        bpe_steps=bpe_steps,
        byte_steps=byte_steps,
        bpe_bpt=emp_bpt,
        cpu_smoke=cpu_smoke,
    )
    assert_strictly_causal_v3_config(cfg, run_model_probe=False)

    n_steps = int(cfg.total_steps)
    use_emb_seg = device == "cuda"
    model = LoopedHNetSmolModel(cfg)
    unique_params = int(cfg.parameter_count())

    if cpu_smoke:
        grad_steps_set = {0, max(0, n_steps - 1)}
    else:
        grad_steps_set = {s for s in GRAD_NORM_STEPS if 0 <= s < n_steps}
        if cfg.is_hierarchical:
            grad_steps_set.add(n_steps - 1)

    print(
        f"[r110/{arm_name}] START | variant={cfg.variant} params={unique_params:,} "
        f"steps={n_steps} seq_len={cfg.seq_len} device={device}",
        flush=True,
    )

    build_t0 = time.perf_counter()
    trainer, _l2_arena, _l2_meta = make_v3_trainer(
        model,
        batch_size=int(cfg.batch_size),
        device=device,
        dtype=cfg.dtype,
        use_embedding_segments=use_emb_seg,
        return_aux=True,
        micro_steps=1,
        master_weights=True,
        seed=SEED,
        name=f"r110_{arm_name}",
        enable_pdl=(device == "cuda"),
        act_grad_dtype=("float32" if cpu_smoke else "bfloat16"),
        pin_core_l2=False,
    )
    build_s = time.perf_counter() - build_t0

    final_params_f32: dict[str, np.ndarray] | None = None
    eval_results: dict[str, Any] = {}
    router_semantic_probe: dict[str, Any] | None = None
    sample_segmented_code: str | None = None
    grad_norm_trajectory: list[dict[str, Any]] = []
    ckpt_saved: str | None = None

    try:
        tr_summary = trainer.summary()
        vram_mib = float(tr_summary["total_accounted_bytes"]) / float(1 << 20)
        slab_peak_mib = float(tr_summary["slab_peak_bytes"]) / float(1 << 20)
        graph_nodes = tr_summary.get("graph_nodes")
        pdl_edges = int(tr_summary.get("pdl_edges", 0))

        sampler = PackedBatchSampler(
            train_corpus,
            batch_size=int(cfg.batch_size),
            seq_len=int(cfg.seq_len),
            bpe=(None if cfg.is_byte_level else bpe_tok),
            seed=_sampler_seed(SEED),
            shuffle_docs=True,
        )

        prefetcher: BatchPrefetcher | None = (
            BatchPrefetcher(
                sampler,
                model,
                total_steps=n_steps,
                use_embedding_segments=use_emb_seg,
                maxsize=8,
            )
            if (device == "cuda" and n_steps >= 8)
            else None
        )

        train_wall_s = 0.0
        total_train_bytes = 0
        total_span_bytes = 0
        nan_count = 0
        prev_loss: float | None = None
        first_loss: float | None = None
        last_loss: float | None = None
        max_loss_jump = 0.0
        num_loss_spikes = 0

        if device == "cuda":
            sleek.cuda.synchronize()

        try:
            for step_idx in range(n_steps):
                if prefetcher is not None:
                    packed, batch_np = prefetcher.next_item()
                else:
                    packed = sampler.next_batch()
                    batch_np = model.prepare_batch_numpy(
                        packed, use_embedding_segments=use_emb_seg, training=True
                    )

                want_grad = cfg.is_hierarchical and (step_idx in grad_steps_set)
                cpu_grads_before: dict[str, np.ndarray] | None = None
                if want_grad and not trainer.is_gpu:
                    inputs = {**trainer.params, **trainer.static_inputs, **batch_np}
                    if trainer.compiled.aux_names:
                        _l, g_cpu, _a = trainer.compiled.run_numpy(inputs, return_aux=True)
                    else:
                        _l, g_cpu = trainer.compiled.run_numpy(inputs)
                    cpu_grads_before = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in g_cpu.items()}

                t_s0 = time.perf_counter()
                loss_val = float(trainer.step(batch_np))
                train_wall_s += time.perf_counter() - t_s0

                total_train_bytes += int(packed.n_raw_bytes)
                total_span_bytes += int(packed.n_span_bytes)

                if not math.isfinite(loss_val):
                    nan_count += 1
                else:
                    if first_loss is None:
                        first_loss = loss_val
                    last_loss = loss_val
                    if prev_loss is not None:
                        jump = loss_val - prev_loss
                        max_loss_jump = max(max_loss_jump, jump)
                        if jump > 0.5:
                            num_loss_spikes += 1
                    prev_loss = loss_val

                if want_grad:
                    snap = _extract_grad_snapshot_for_step(
                        trainer,
                        batch_np,
                        step_idx=step_idx,
                        cpu_grads_before=cpu_grads_before,
                    )
                    grad_norm_trajectory.append(snap)
                    print(
                        f"  [r110/{arm_name}] step={step_idx:4d}/{n_steps} loss={loss_val:.4f} "
                        f"core={snap['core_pct']:5.2f}% enc={snap['s0_enc_pct']:5.2f}% "
                        f"dec={snap['s0_dec_pct']:5.2f}% rtr={snap['s0_router_pct']:5.2f}% "
                        f"dchk={snap['s0_dechunk_pct']:5.2f}%",
                        flush=True,
                    )
                elif (not cpu_smoke) and (step_idx in (0, 500, 1500, n_steps - 1)):
                    print(
                        f"  [r110/{arm_name}] step={step_idx:4d}/{n_steps} loss={loss_val:.4f} "
                        f"bytes={total_train_bytes:,}",
                        flush=True,
                    )
        finally:
            if prefetcher is not None:
                prefetcher.close()

        if device == "cuda":
            t_sync = time.perf_counter()
            sleek.cuda.synchronize()
            train_wall_s += time.perf_counter() - t_sync

        # Paired validation BPB on all 4 splits (plus zero-extra-forward router semantic probe!)
        eval_t0 = time.perf_counter()

        def _eval_fn(b_np: dict[str, np.ndarray]) -> tuple[float, dict[str, np.ndarray]]:
            res = trainer.eval_step(b_np, return_aux=True)
            assert isinstance(res, tuple)
            return float(res[0]), res[1]

        b_key = "byte_batches" if cfg.is_byte_level else "bpe_batches"
        for dom in EVAL_DOMAINS:
            batches = paired_evals[dom][b_key]
            if cpu_smoke:
                batches = batches[:2]
            ev_d, r_probe, snip = evaluate_split_with_optional_router_capture(
                _eval_fn,
                model,
                batches,
                use_embedding_segments=use_emb_seg,
                capture_router_arrays=(cfg.is_hierarchical and dom == "mixed_val"),
                capture_sample0_snippet=(cfg.is_hierarchical and dom == "nemotron_code_val"),
            )
            eval_results[dom] = ev_d
            if dom == "mixed_val" and r_probe is not None:
                router_semantic_probe = r_probe
            if dom == "nemotron_code_val" and snip is not None:
                sample_segmented_code = snip

        if router_semantic_probe is not None and sample_segmented_code is not None:
            router_semantic_probe["sample_segmented_code"] = sample_segmented_code

        eval_s = time.perf_counter() - eval_t0

        # Snapshot params to CPU FP32 for checkpointing & CPU core ablation probes
        if cfg.is_hierarchical or ckpt_dir is not None:
            final_params_f32 = params_to_f32_numpy(trainer.params)

        if ckpt_dir is not None:
            ckpt_path = ckpt_dir / f"r110_{arm_name}.npz"
            save_params_npz(
                ckpt_path,
                trainer.params,
                meta={
                    "arm_name": arm_name,
                    "round": 110,
                    "seed": SEED,
                    "steps": n_steps,
                    "total_train_bytes": total_train_bytes,
                    "config_init": config_to_init_dict(cfg),
                },
            )
            ckpt_saved = str(ckpt_path)
    finally:
        # Release GPU trainer BEFORE CPU core ablation probes so sibling GPU worker gets full GPU!
        release_resource(trainer, device=device)

    # Core ablation probes on mixed_val & nemotron_code_val (H-Net arms only, exact float64 CPU)
    probe_t0 = time.perf_counter()
    core_ablation_probes: dict[str, Any] = {}
    if cfg.is_hierarchical:
        assert final_params_f32 is not None
        eff_probe_tokens = 64 if cpu_smoke else int(probe_tokens)
        eff_probe_batches = 1 if eff_probe_tokens <= int(cfg.batch_size) * int(cfg.seq_len) else 2
        for dom in CORE_PROBE_DOMAINS:
            dom_batches = paired_evals[dom]["byte_batches"]
            core_ablation_probes[dom] = run_core_ablation_probe(
                model,
                final_params_f32,
                dom_batches,
                max_batches=eff_probe_batches,
                max_tokens=eff_probe_tokens,
            )
    probe_s = time.perf_counter() - probe_t0

    del final_params_f32
    gc.collect()

    total_wall_s = time.perf_counter() - total_t0
    ms_per_step = (1000.0 * train_wall_s) / float(max(1, n_steps))

    val_bpb = {dom: eval_results[dom]["bpb"] for dom in EVAL_DOMAINS}
    record: dict[str, Any] = {
        "arm_name": arm_name,
        "description": arm_meta["description"],
        "delta_from_prev": arm_meta["delta_from_prev"],
        "alignment_note": arm_meta["alignment_note"],
        "variant": cfg.variant,
        "is_hierarchical": bool(cfg.is_hierarchical),
        "unique_params": unique_params,
        "param_breakdown": cfg.param_count_breakdown(),
        "total_train_bytes": int(total_train_bytes),
        "total_span_bytes": int(total_span_bytes),
        "target_train_bytes": int(TARGET_TRAIN_BYTES),
        "byte_match_ratio": round(float(total_train_bytes) / float(TARGET_TRAIN_BYTES), 5),
        "steps": int(n_steps),
        "ms_per_step": round(ms_per_step, 4),
        "train_wall_s": round(train_wall_s, 4),
        "build_wall_s": round(build_s, 4),
        "eval_wall_s": round(eval_s, 4),
        "probe_wall_s": round(probe_s, 4),
        "total_wall_s": round(total_wall_s, 4),
        "NaN_count": int(nan_count),
        "first_loss": (round(first_loss, 6) if first_loss is not None else None),
        "last_loss": (round(last_loss, 6) if last_loss is not None else None),
        "max_loss_jump": round(max_loss_jump, 6),
        "num_loss_spikes_gt_0p5": int(num_loss_spikes),
        "vram_mib": round(vram_mib, 3),
        "slab_peak_mib": round(slab_peak_mib, 3),
        "graph_nodes": graph_nodes,
        "pdl_edges": pdl_edges,
        "val_bpb": val_bpb,
        "eval": eval_results,
        "grad_norm_trajectory": grad_norm_trajectory,
        "core_ablation_probe": core_ablation_probes,
        "router_semantic_probe": router_semantic_probe,
        "checkpoint_path": ckpt_saved,
        "config_init": config_to_init_dict(cfg),
        "completed_utc": _utc_now(),
    }

    mv_bpb = val_bpb["mixed_val"]
    cd_bpb = val_bpb["nemotron_code_val"]
    dmc = (
        core_ablation_probes["mixed_val"]["delta_mean_core_bpb"]
        if "mixed_val" in core_ablation_probes
        else None
    )
    dmc_str = f"{dmc:+.4f}" if dmc is not None else "n/a"
    print(
        f"[r110/{arm_name}] DONE | params={unique_params:,} bytes={total_train_bytes:,} "
        f"mixed={mv_bpb:.4f} code={cd_bpb:.4f} dMEAN_CORE={dmc_str} "
        f"NaNs={nan_count} train={train_wall_s:.1f}s total={total_wall_s:.1f}s",
        flush=True,
    )
    return record


# ---------------------------------------------------------------------------
# Summary Table Builder & Pretty Printer
# ---------------------------------------------------------------------------


def build_summary_rows(arms_dict: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm_name in ARM_ORDER:
        rec = arms_dict.get(arm_name)
        if not isinstance(rec, Mapping):
            continue
        vb = rec.get("val_bpb", {})
        gtraj = rec.get("grad_norm_trajectory", [])
        g0 = gtraj[0]["core_pct"] if gtraj else None
        g_end = gtraj[-1]["core_pct"] if gtraj else None
        cap_m = rec.get("core_ablation_probe", {}).get("mixed_val", {})
        cap_c = rec.get("core_ablation_probe", {}).get("nemotron_code_val", {})
        rsp = rec.get("router_semantic_probe") or {}
        rows.append(
            {
                "arm": arm_name,
                "unique_params": rec.get("unique_params"),
                "steps": rec.get("steps"),
                "total_train_bytes": rec.get("total_train_bytes"),
                "mixed_val_bpb": vb.get("mixed_val"),
                "fineweb_val_bpb": vb.get("fineweb_val"),
                "nemotron_code_val_bpb": vb.get("nemotron_code_val"),
                "enwik8_val_bpb": vb.get("enwik8_val"),
                "delta_mean_core_mixed": cap_m.get("delta_mean_core_bpb"),
                "delta_mean_core_code": cap_c.get("delta_mean_core_bpb"),
                "res_to_core_std_ratio_mixed": cap_m.get("res_to_core_std_ratio"),
                "core_pct_step0": g0,
                "core_pct_final": g_end,
                "mean_p_eff": rsp.get("mean_p_eff"),
                "boundary_rate_F": rsp.get("boundary_rate_F"),
                "p_minus_f_gap": rsp.get("p_minus_f_gap"),
                "overflow_frac_nonempty": rsp.get("overflow_frac_nonempty"),
                "frac_bnd_on_ws": rsp.get("frac_boundaries_on_whitespace"),
                "frac_bnd_after_ws": rsp.get("frac_boundaries_after_whitespace"),
                "NaN_count": rec.get("NaN_count"),
                "ms_per_step": rec.get("ms_per_step"),
                "train_wall_s": rec.get("train_wall_s"),
                "total_wall_s": rec.get("total_wall_s"),
            }
        )
    return rows


def print_summary_table(doc: Mapping[str, Any]) -> None:
    rows = build_summary_rows(doc.get("arms", {}))
    if not rows:
        print("[r110] No completed arms yet.")
        return

    print("\n" + "=" * 140)
    print("ROUND 110 STEP 2 — 8-ARM H-NET SURGICAL FIX LADDER SUMMARY")
    print("=" * 140)
    hdr = (
        f"{'Arm':<25} {'Params':>9} {'Mixed':>7} {'FineWeb':>7} {'Code':>7} {'Enwik8':>7} "
        f"{'dMC_mix':>8} {'dMC_cd':>8} {'core%(0->end)':>14} {'p_eff/F':>13} "
        f"{'ws_on/aft':>11} {'Tr(s)':>6} {'NaN':>3}"
    )
    print(hdr)
    print("-" * 140)
    for r in rows:
        def _f(v: Any, fmt: str = ".4f") -> str:
            return format(float(v), fmt) if isinstance(v, (int, float)) else "-"

        c0 = f"{r['core_pct_step0']:.1f}" if r["core_pct_step0"] is not None else "-"
        ce = f"{r['core_pct_final']:.1f}" if r["core_pct_final"] is not None else "-"
        core_s = f"{c0}->{ce}" if c0 != "-" else "-"
        pf_s = (
            f"{r['mean_p_eff']:.3f}/{r['boundary_rate_F']:.3f}"
            if (r["mean_p_eff"] is not None and r["boundary_rate_F"] is not None)
            else "-"
        )
        ws_s = (
            f"{100.0 * r['frac_bnd_on_ws']:.1f}/{100.0 * r['frac_bnd_after_ws']:.1f}%"
            if (r["frac_bnd_on_ws"] is not None and r["frac_bnd_after_ws"] is not None)
            else "-"
        )
        print(
            f"{r['arm']:<25} {r['unique_params']:>9,} {_f(r['mixed_val_bpb']):>7} "
            f"{_f(r['fineweb_val_bpb']):>7} {_f(r['nemotron_code_val_bpb']):>7} "
            f"{_f(r['enwik8_val_bpb']):>7} {_f(r['delta_mean_core_mixed'], '+.4f'):>8} "
            f"{_f(r['delta_mean_core_code'], '+.4f'):>8} {core_s:>14} {pf_s:>13} "
            f"{ws_s:>11} {_f(r['train_wall_s'], '.1f'):>6} {r['NaN_count']:>3}"
        )
    print("=" * 140)
    for key in ("H0_r109_broken", "H4_full_cartesia_n6", "H5a_cartesia_n4", "H5b_cartesia_m2_d384_n4"):
        rec = doc.get("arms", {}).get(key)
        if not rec:
            continue
        rsp = rec.get("router_semantic_probe") or {}
        if rsp.get("sample_segmented_text"):
            print(f"  [{key}] mixed_val: {rsp['sample_segmented_text']}")
        if rsp.get("sample_segmented_code"):
            print(f"  [{key}] code_val : {rsp['sample_segmented_code']}")
    print()


# ---------------------------------------------------------------------------
# Parallel Orchestrator & CLI
# ---------------------------------------------------------------------------


def _build_default_doc(
    *,
    corpora_dir: Path,
    device: str,
    cpu_smoke: bool,
    max_eval_bytes: int,
    probe_tokens: int,
    bpe_steps: int,
    bpe_est_bytes: int,
    paired_stats: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": "r110_surgical_ladder",
        "title": "Round 110 Step 2 — 8-Arm H-Net Surgical Fix Ladder (BPE_ref + H0 -> H5b)",
        "created_utc": _utc_now(),
        "updated_utc": _utc_now(),
        "device": device,
        "cpu_smoke": bool(cpu_smoke),
        "corpora_dir": str(corpora_dir),
        "bpe_tokenizer": "bpe_mixed_v8192.json",
        "seed": SEED,
        "batch_size": 2 if cpu_smoke else BATCH_SIZE,
        "target_train_bytes": TARGET_TRAIN_BYTES,
        "byte_steps": 4 if cpu_smoke else BYTE_STEPS,
        "bpe_steps": int(bpe_steps),
        "bpe_planned_train_bytes": int(bpe_est_bytes),
        "grad_norm_steps": list(GRAD_NORM_STEPS),
        "max_eval_bytes_per_split": int(max_eval_bytes),
        "core_probe_tokens_per_split": int(probe_tokens),
        "paired_eval_stats": dict(paired_stats),
        "arm_order": list(ARM_ORDER),
        "arms": {},
        "summary": [],
    }


def _spawn_parallel_workers(
    *,
    pending_arms: Sequence[str],
    parallel: int,
    args: argparse.Namespace,
    bpe_steps: int,
) -> None:
    """Spawn up to ``parallel`` concurrent worker subprocesses sharing one outer gpu-gate hold."""
    pending_set = set(pending_arms)
    shards: list[list[str]] = []
    if parallel == 2 and pending_set.issubset(set(ARM_ORDER)):
        for grp in DEFAULT_TWO_WORKER_SHARDS:
            sub = [a for a in grp if a in pending_set]
            if sub:
                shards.append(sub)
    else:
        n_sh = min(max(1, int(parallel)), len(pending_arms))
        shards = [[] for _ in range(n_sh)]
        for i, arm in enumerate(pending_arms):
            shards[i % n_sh].append(arm)

    script_path = str(Path(__file__).resolve())
    procs: list[tuple[int, list[str], subprocess.Popen[str]]] = []
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("SLEEK_DSL_BLOCK", "torch")

    for sid, shard_arms in enumerate(shards):
        cmd = [
            sys.executable,
            script_path,
            "--arm",
            ",".join(shard_arms),
            "--parallel",
            "1",
            "--device",
            str(args.device),
            "--corpora-dir",
            str(args.corpora_dir),
            "--out",
            str(args.out),
            "--max-eval-bytes",
            str(args.max_eval_bytes),
            "--probe-tokens",
            str(args.probe_tokens),
            "--byte-steps",
            str(args.byte_steps),
            "--bpe-steps",
            str(bpe_steps),
        ]
        if args.ckpt_dir is not None:
            cmd.extend(["--ckpt-dir", str(args.ckpt_dir)])
        if args.no_save_ckpts:
            cmd.append("--no-save-ckpts")
        if args.cpu_smoke:
            cmd.append("--cpu-smoke")
        if args.resume:
            cmd.append("--resume")

        print(f"[r110/orchestrator] SPAWN worker {sid}/{len(shards)}: {shard_arms}", flush=True)
        procs.append((sid, shard_arms, subprocess.Popen(cmd, env=env)))

    failures: list[tuple[int, list[str], int]] = []
    for sid, shard_arms, proc in procs:
        rc = proc.wait()
        if rc != 0:
            failures.append((sid, shard_arms, rc))
    if failures:
        raise RuntimeError(f"Worker subprocess(es) failed: {failures}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Round 110 Step 2: 8-Arm H-Net Surgical Fix Ladder (BPE_ref + H0 -> H5b)."
    )
    p.add_argument(
        "--arm",
        type=str,
        default=None,
        help="Single arm name or comma-separated list of arms to run (omit to run all 8 arms).",
    )
    p.add_argument(
        "--parallel",
        type=int,
        default=2,
        help="Concurrent GPU worker processes when running multiple arms (default: 2).",
    )
    p.add_argument(
        "--device",
        type=str,
        choices=("cuda", "cpu"),
        default="cuda",
        help="Execution device (forced to 'cpu' under --cpu-smoke).",
    )
    p.add_argument(
        "--corpora-dir",
        type=Path,
        default=DEFAULT_CORPORA_300M_DIR,
        help="Path to r109_corpora_300m directory.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSON receipt path (default: results/r110_surgical_ladder.json).",
    )
    p.add_argument(
        "--ckpt-dir",
        type=Path,
        default=DEFAULT_CKPT_DIR,
        help="Directory for optional .npz checkpoints outside git.",
    )
    p.add_argument(
        "--no-save-ckpts",
        action="store_true",
        help="Disable saving .npz model checkpoints.",
    )
    p.add_argument(
        "--max-eval-bytes",
        type=int,
        default=DEFAULT_MAX_EVAL_BYTES,
        help="Paired validation bytes per split (default: 1,048,576 = 1 MiB).",
    )
    p.add_argument(
        "--probe-tokens",
        type=int,
        default=DEFAULT_PROBE_TOKENS,
        help="Tokens per split for CPU float64 core ablation probe (default: 4096 = 4 rows).",
    )
    p.add_argument(
        "--byte-steps",
        type=int,
        default=BYTE_STEPS,
        help="Training steps for byte/H-Net arms (default: 3000 -> 24,576,000 B).",
    )
    p.add_argument(
        "--bpe-steps",
        type=int,
        default=None,
        help="Precomputed BPE_ref steps (auto-matched to 24,576,000 B when omitted).",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip arms already recorded in the output JSON receipt.",
    )
    p.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="Fast CPU smoke test (tiny_ci, 4 steps, tiny evals) to verify all 8 arms end-to-end.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cpu_smoke = bool(args.cpu_smoke)
    device = "cpu" if cpu_smoke else str(args.device)
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir: Path | None = None if (args.no_save_ckpts or cpu_smoke) else Path(args.ckpt_dir).resolve()
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.arm is not None:
        requested_arms = [a.strip() for a in str(args.arm).split(",") if a.strip()]
        invalid = [a for a in requested_arms if a not in ARM_ORDER]
        if invalid:
            raise ValueError(f"Unknown --arm value(s) {invalid}; valid arms: {ARM_ORDER}")
    else:
        requested_arms = list(ARM_ORDER)

    # Load corpora & tokenizer
    corpora_dir = Path(args.corpora_dir)
    if cpu_smoke:
        train_corpus = load_corpus_split("tiny_ci", "train")
        tiny_docs = [train_corpus.get_doc_bytes(i) for i in range(train_corpus.num_docs)]
        bpe_tok = ByteLevelBPE.train(tiny_docs, vocab_size=384, min_freq=1, metadata={"source": "tiny_ci"})
        bpe_steps = 4
        bpe_est_bytes = 256
    else:
        train_corpus = load_corpus_split("mixed", "train", corpora_dir=corpora_dir)
        bpe_tok = load_bpe_tokenizer("mixed_v8192", corpora_dir=corpora_dir)
        if args.bpe_steps is not None:
            bpe_steps = int(args.bpe_steps)
            bpe_est_bytes = TARGET_TRAIN_BYTES
        else:
            t_m = time.perf_counter()
            bpe_steps, bpe_est_bytes = compute_exact_bpe_steps_for_target_bytes(
                train_corpus,
                bpe_tok,
                batch_size=BATCH_SIZE,
                seq_len_bpe=BPE_SEQ_LEN,
                target_train_bytes=TARGET_TRAIN_BYTES,
                seed=SEED,
            )
            print(
                f"[r110] Matched BPE_ref steps={bpe_steps} -> planned_bytes={bpe_est_bytes:,} "
                f"(target={TARGET_TRAIN_BYTES:,}, ratio={bpe_est_bytes / TARGET_TRAIN_BYTES:.5f}) "
                f"in {time.perf_counter() - t_m:.2f}s",
                flush=True,
            )

    # Check existing receipt for resume
    existing_doc = load_or_init_receipt(out_path, resume=bool(args.resume), default_doc={"arms": {}})
    done_arms = set(existing_doc.get("arms", {}).keys()) if args.resume else set()
    pending_arms = [a for a in requested_arms if a not in done_arms]

    eff_max_eval = 256 if cpu_smoke else int(args.max_eval_bytes)
    eff_bs = 2 if cpu_smoke else BATCH_SIZE
    eff_seq_byte = 32 if cpu_smoke else BYTE_SEQ_LEN
    eff_seq_bpe = 16 if cpu_smoke else BPE_SEQ_LEN

    # Orchestrator mode: spawn parallel workers without duplicating paired eval prep here
    parallel = max(1, int(args.parallel))
    if parallel > 1 and len(pending_arms) > 1 and args.arm is None:
        t_all = time.perf_counter()
        print(
            f"=== Round 110 Step 2 Orchestrator | pending={len(pending_arms)}/{len(requested_arms)} "
            f"| parallel={parallel} | device={device} | out={out_path} ===",
            flush=True,
        )
        # Initialize receipt skeleton cleanly if not resuming
        if not args.resume and out_path.exists():
            out_path.unlink()
        _spawn_parallel_workers(
            pending_arms=pending_arms,
            parallel=parallel,
            args=args,
            bpe_steps=bpe_steps,
        )
        final_doc = locked_update_receipt(
            out_path,
            default_doc=_build_default_doc(
                corpora_dir=corpora_dir,
                device=device,
                cpu_smoke=cpu_smoke,
                max_eval_bytes=eff_max_eval,
                probe_tokens=(64 if cpu_smoke else int(args.probe_tokens)),
                bpe_steps=bpe_steps,
                bpe_est_bytes=bpe_est_bytes,
                paired_stats={},
            ),
            updater=lambda d: (
                d.__setitem__("summary", build_summary_rows(d.get("arms", {}))),
                d.__setitem__("orchestrator_wall_s", round(time.perf_counter() - t_all, 3)),
            ),
        )
        print_summary_table(final_doc)
        print(f"=== Round 110 Step 2 COMPLETE in {time.perf_counter() - t_all:.2f}s | {out_path} ===", flush=True)
        return 0

    # Worker / single-process mode: build paired eval splits ONCE and run all assigned pending arms
    paired_evals: dict[str, dict[str, Any]] = {}
    paired_stats: dict[str, Any] = {}
    t_ev_prep = time.perf_counter()
    for dom in EVAL_DOMAINS:
        corpus_name = dom.removesuffix("_val")
        sp = load_corpus_split("tiny_ci", "val") if cpu_smoke else load_corpus_split(
            corpus_name, "val", corpora_dir=corpora_dir
        )
        paired = build_corpus_eval_batches(
            sp,
            bpe=bpe_tok,
            batch_size=eff_bs,
            seq_len_byte=eff_seq_byte,
            seq_len_bpe=eff_seq_bpe,
            max_eval_bytes=eff_max_eval,
        )
        paired_evals[dom] = paired
        paired_stats[dom] = dict(paired["stats"])
    print(
        f"[r110/worker] Prepared paired evals ({len(EVAL_DOMAINS)} splits, {eff_max_eval:,} B/split) "
        f"in {time.perf_counter() - t_ev_prep:.2f}s | arms={pending_arms}",
        flush=True,
    )

    default_doc = _build_default_doc(
        corpora_dir=corpora_dir,
        device=device,
        cpu_smoke=cpu_smoke,
        max_eval_bytes=eff_max_eval,
        probe_tokens=(64 if cpu_smoke else int(args.probe_tokens)),
        bpe_steps=bpe_steps,
        bpe_est_bytes=bpe_est_bytes,
        paired_stats=paired_stats,
    )

    for arm_name in pending_arms:
        rec = run_single_arm(
            arm_name,
            train_corpus=train_corpus,
            bpe_tok=bpe_tok,
            paired_evals=paired_evals,
            bpe_steps=bpe_steps,
            byte_steps=int(args.byte_steps),
            device=device,
            cpu_smoke=cpu_smoke,
            probe_tokens=int(args.probe_tokens),
            ckpt_dir=ckpt_dir,
        )

        def _update(doc: dict[str, Any], an: str = arm_name, r: dict[str, Any] = rec) -> None:
            doc.setdefault("arms", {})[an] = r
            if not doc.get("paired_eval_stats"):
                doc["paired_eval_stats"] = paired_stats
            doc["summary"] = build_summary_rows(doc["arms"])

        locked_update_receipt(out_path, default_doc=default_doc, updater=_update)

    if args.arm is None:
        final_doc = load_or_init_receipt(out_path, resume=True, default_doc=default_doc)
        print_summary_table(final_doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
