# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Round 110 Step 6: Clean 2x2 Factorized MXFP8-Hybrid Isolation Campaign.

Executes the unconfounded 2x2 factorized isolation campaign on local RTX 5070 Ti using
Sleek's first-class ``ag.mxfp8_linear`` with effective-depth first-k/last-k BF16 protection
(``precision_mode="mxfp8_hybrid"``, ``mxfp8_keep_first_k=2``, ``mxfp8_keep_last_k=2``):

  1. ``bpe_smol``            — Dense BPE (0 + 12x1 + 0)
  2. ``looped_bpe_smol``     — Looped-Only (0 + 4x3 + 0, random_depth, injection=none)
  3. ``hnet1_smol_v4``       — H-Net-Only Fixed Cartesia v4 (m4/m4, N=4, M=384, 0 + 12x1 + 0)
  4. ``looped_hnet1_smol_v4``— Combined Looped + Fixed Cartesia v4 (m4/m4, N=4, M=384, 0 + 4x3 + 0)

Campaign stages (saved incrementally & atomically to ``results/r110_clean_4arm_mxfp8.json``):
  - ``stage0a``: Exclusive BF16 vs MXFP8-Hybrid 500-step numeric & speed gate (``bpe_smol``, ``hnet1_smol_v4``).
  - ``stage0b``: Per-family optimal LR calibration (``peak_lr in {3e-4, 6e-4, 1e-3}``, 1,000 steps).
  - ``mixed50m``: Main 50M-byte (49,152,000 B = 6,000 byte steps) 2x2 matrix, 2 seeds x 4 arms = 8 runs,
                  10M..50M learning curves, 4-domain 1 MiB paired evals, full probes, and ``r_test in {1..12}``.
  - ``enwik8``: Canonical ``enwik8`` 5.0M val & 5.0M test (V=4,096, 24,576,000 B, matched ~1,010 B context,
                all 4 arms, seed 0 + ``r_test in {1..12}`` on looped arms).
  - ``algo``: Byte-matched algorithmic OOD (``exp1c_v3`` parity, 2,500 byte steps = 20,480,000 B, all 4 arms,
              seed 0 + ``r_test in {1..12}`` EM & answer BPB sweep on looped arms).

Hard invariants:
  - 100% PyTorch-free (zero ``torch`` imports), zero private ``sleek._*`` imports.
  - Background ``BatchPrefetcher``, process-wide kernel caching, ``Trainer.reset_weights`` reuse
    across seeds/LRs, and ``ForwardEvalRunner.load_params`` reuse across ``r_test`` sweeps.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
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
# Hermetic Local Module Loader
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
_ea = _load_local("eval_algorithmic")
_probes = _load_local("probes")
_re = _load_local("run_experiments")
_diag = _load_local("diagnostics")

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

ALGO_TASKS: tuple[str, ...] = _ea.ALGO_TASKS
build_algorithmic_eval_batches = _ea.build_algorithmic_eval_batches

compute_component_grad_norms = _probes.compute_component_grad_norms
compute_router_semantic_probe = _probes.compute_router_semantic_probe
run_core_ablation_probe = _probes.run_core_ablation_probe

BatchPrefetcher = _re.BatchPrefetcher
ForwardEvalRunner = _re.ForwardEvalRunner
RouterHealthAccumulator = _re.RouterHealthAccumulator
assert_strictly_causal_v3_config = _re.assert_strictly_causal_v3_config
atomic_write_json = _re.atomic_write_json
config_to_init_dict = _re.config_to_init_dict
evaluate_algorithmic_model = _re.evaluate_algorithmic_model
load_or_init_receipt = _re.load_or_init_receipt
locked_update_receipt = _re.locked_update_receipt
make_v3_trainer = _re.make_v3_trainer
params_to_f32_numpy = _re.params_to_f32_numpy
release_resource = _re.release_resource
save_params_npz = _re.save_params_npz

summarize_trajectory_contraction = _diag.summarize_trajectory_contraction

# ---------------------------------------------------------------------------
# Constants & Canonical Campaign Plan
# ---------------------------------------------------------------------------

DEFAULT_OUT_PATH: Path = _THIS_DIR / "results" / "r110_clean_4arm_mxfp8.json"
DEFAULT_CKPT_DIR: Path = Path("/data/agent/sleek/dl/r110_4arm_checkpoints")

ARM_ORDER: tuple[str, ...] = (
    "bpe_smol",
    "looped_bpe_smol",
    "hnet1_smol_v4",
    "looped_hnet1_smol_v4",
)
ARM_TO_VARIANT: dict[str, str] = {
    "bpe_smol": "bpe_smol",
    "looped_bpe_smol": "looped_bpe_smol",
    "hnet1_smol_v4": "hnet1_smol",
    "looped_hnet1_smol_v4": "looped_hnet1_smol",
}
ARM_FAMILY: dict[str, str] = {
    "bpe_smol": "bpe",
    "looped_bpe_smol": "bpe",
    "hnet1_smol_v4": "hnet",
    "looped_hnet1_smol_v4": "hnet",
}
LOOPED_ARMS: frozenset[str] = frozenset({"looped_bpe_smol", "looped_hnet1_smol_v4"})

BATCH_SIZE: int = 8
BYTE_SEQ_LEN: int = 1024
MIXED_BPE_SEQ_LEN: int = 320
MIXED_BPE_VOCAB: int = 8192
ENWIK8_BPE_SEQ_LEN: int = 352
ENWIK8_BPE_VOCAB: int = 4096
ALGO_BPE_SEQ_LEN: int = 320
ALGO_BPE_VOCAB: int = 8192

STAGE0A_STEPS: int = 500
STAGE0A_LR: float = 3e-4
STAGE0B_STEPS: int = 1000
STAGE0B_LRS: tuple[float, ...] = (3e-4, 6e-4, 1e-3)
STAGE0B_MAX_HEALTHY_CORE_L0_RMS: float = 30.0

MIXED50M_BYTE_STEPS: int = 6000
MIXED50M_TARGET_BYTES: int = MIXED50M_BYTE_STEPS * BATCH_SIZE * BYTE_SEQ_LEN  # 49,152,000 B
MIXED50M_SEEDS: tuple[int, ...] = (0, 1)
MIXED50M_CURVE_BYTES: tuple[int, ...] = (10_000_000, 20_000_000, 30_000_000, 40_000_000)
MIXED50M_GRAD_STEPS: tuple[int, ...] = (0, 200, 1000, 3000, 5999)

ENWIK8_BYTE_STEPS: int = 3000
ENWIK8_TARGET_BYTES: int = ENWIK8_BYTE_STEPS * BATCH_SIZE * BYTE_SEQ_LEN  # 24,576,000 B

ALGO_BYTE_STEPS: int = 2500
ALGO_TARGET_BYTES: int = ALGO_BYTE_STEPS * BATCH_SIZE * BYTE_SEQ_LEN  # 20,480,000 B

R_TEST_SWEEP: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12)
MIXED_EVAL_DOMAINS: tuple[str, ...] = ("mixed_val", "fineweb_val", "nemotron_code_val", "enwik8_val")
CORE_PROBE_DOMAINS: tuple[str, ...] = ("mixed_val", "nemotron_code_val")
DEFAULT_MAX_EVAL_BYTES: int = 1_048_576  # 1 MiB paired eval spans
DEFAULT_PROBE_TOKENS: int = 4096

# Balanced 2-worker pairing: dense pair on worker 0, looped pair on worker 1
TWO_WORKER_ARM_SHARDS: tuple[tuple[str, ...], tuple[str, ...]] = (
    ("bpe_smol", "hnet1_smol_v4"),
    ("looped_bpe_smol", "looped_hnet1_smol_v4"),
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sampler_seed(seed: int, *, salt: int = 0) -> int:
    return 104 + int(seed) * 1009 + int(salt) * 7919


def _lr_tag(lr: float) -> str:
    return f"{float(lr):.0e}".replace("e-0", "e-").replace("e+0", "e+")


# ---------------------------------------------------------------------------
# Exact Dynamic Step Matching for BPE Arms (±0.1% Byte Match)
# ---------------------------------------------------------------------------


def compute_exact_bpe_steps_for_target_bytes(
    train_corpus: Any,
    bpe_tok: Any,
    *,
    batch_size: int,
    seq_len_bpe: int,
    target_train_bytes: int,
    seed: int = 0,
    salt: int = 0,
) -> tuple[int, int]:
    """Deterministically match BPE step count to ``target_train_bytes`` within 1 batch."""
    sampler = PackedBatchSampler(
        train_corpus,
        batch_size=int(batch_size),
        seq_len=int(seq_len_bpe),
        bpe=bpe_tok,
        seed=_sampler_seed(seed, salt=salt),
        shuffle_docs=True,
    )
    target = int(target_train_bytes)
    cum = 0
    prev_cum = 0
    steps = 0
    while cum < target:
        prev_cum = cum
        cum += int(sampler.next_batch().n_raw_bytes)
        steps += 1
        if steps > 150_000:
            raise RuntimeError("BPE step matcher exceeded safety limit (150,000 steps)")
    if steps > 1 and abs(prev_cum - target) < abs(cum - target):
        return steps - 1, prev_cum
    return steps, cum


# ---------------------------------------------------------------------------
# Exact Matched 4-Arm Configuration Builder (12-Effective-Layer Iso-FLOP)
# ---------------------------------------------------------------------------


def build_4arm_config(
    arm_name: str,
    *,
    steps: int,
    peak_lr: float,
    precision_mode: str = "mxfp8_hybrid",
    vocab_size_bpe: int = MIXED_BPE_VOCAB,
    seq_len_bpe: int = MIXED_BPE_SEQ_LEN,
    bpe_bpt: float = 3.27,
    rope_pos_jitter: int = 0,
    name_prefix: str = "r110_4arm",
    cpu_smoke: bool = False,
) -> LoopedHNetConfig:
    """Build exact matched ``LoopedHNetConfig`` for one of the 4 clean isolation arms."""
    if arm_name not in ARM_TO_VARIANT:
        raise ValueError(f"Unknown arm {arm_name!r}; expected one of {ARM_ORDER}")

    variant = ARM_TO_VARIANT[arm_name]
    is_hier = variant in ("hnet1_smol", "looped_hnet1_smol")
    is_loop = arm_name in LOOPED_ARMS

    scale = "tiny_ci" if cpu_smoke else "rtx_20m"
    bs = 2 if cpu_smoke else BATCH_SIZE
    eff_steps = max(2, int(steps))
    warmup = 1 if cpu_smoke else min(150, max(1, eff_steps // 10))
    eff_dt = "float32" if cpu_smoke else "bfloat16"

    base = get_preset(variant, scale, budget="iso_flop")

    common: dict[str, Any] = {
        "name": f"{name_prefix}_{arm_name}",
        "batch_size": bs,
        "micro_steps": 1,
        "dtype": eff_dt,
        "precision_mode": str(precision_mode),
        "mxfp8_keep_first_k": 2,
        "mxfp8_keep_last_k": 2,
        "optimizer_mode": "adamw",
        "lr_schedule": "wsd",
        "peak_lr": float(peak_lr),
        "min_lr": 0.0,
        "warmup_steps": warmup,
        "total_steps": eff_steps,
        "wsd_decay_fraction": 0.15,
        "wsd_decay_style": "1-sqrt",
        "weight_decay": 0.1,
        "max_grad_norm": 1.0,
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "adam_eps": 1e-8,
        "z_loss_coeff": 0.0,
        "qk_norm": True,
        "no_rope_layer_interval": 4,
        "rms_norm_eps": 1e-6,
        "rope_theta": 50_000.0,
        "tie_word_embeddings": True,
        "num_prelude_layers": 0,
        "num_coda_layers": 0,
        "num_core_layers": (2 if (cpu_smoke and is_loop) else (4 if is_loop else (4 if cpu_smoke else 12))),
        "loop_depth": (2 if (cpu_smoke and is_loop) else (3 if is_loop else 1)),
        "depth_mode": ("random_depth" if is_loop else "fixed"),
        "random_depth_min": 1,
        "random_depth_max": (2 if (cpu_smoke and is_loop) else (3 if is_loop else None)),
        "injection_mode": "none",
        "keep_residual_2d": True,
        "main_lr_multiplier": 1.0,
        "core_lr_scale": 1.0,
        "rope_pos_jitter": int(0 if cpu_smoke else rope_pos_jitter),
    }

    if not cpu_smoke:
        common.update(
            {
                "hidden_size": 512,
                "intermediate_size": 1024,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "max_position_embeddings": 2048,
            }
        )

    if is_hier:
        st0_base = base.stages[0]
        if cpu_smoke:
            st0 = replace(
                st0_base,
                target_ratio=4.0,
                max_chunks=16,
                lr_multiplier=2.0,
                ratio_loss_weight=0.03,
                use_dechunk_norm=False,
                use_rmsnorm_gated=True,
                add_encoder_final_norm=True,
                residual_proj_init="zero",
                residual_proj_dtype="float32",
                use_pad_dimension=True,
            )
        else:
            st0 = replace(
                st0_base,
                d_model=256,
                d_next=512,
                num_encoder_layers=4,
                num_decoder_layers=4,
                d_state=16,
                d_conv=4,
                expand=2,
                headdim=64,
                ngroups=1,
                chunk_size=32,
                target_ratio=4.0,
                max_chunks=384,
                lr_multiplier=2.0,
                ratio_loss_weight=0.03,
                use_dechunk_norm=False,
                use_rmsnorm_gated=True,
                add_encoder_final_norm=True,
                residual_proj_init="zero",
                residual_proj_dtype="float32",
                use_pad_dimension=True,
            )
        cfg = base.with_overrides(
            **common,
            vocab_size=256,
            seq_len=(32 if cpu_smoke else BYTE_SEQ_LEN),
            split_dt_proj=True,
            reset_ssd_on_doc=True,
            core_norm_after_slice=True,
            fix_core_final_norm_lr=True,
            m_cap_ratio=1.5,
            stages=(st0,),
        )
    else:
        cfg = base.with_overrides(
            **common,
            vocab_size=(384 if cpu_smoke else int(vocab_size_bpe)),
            seq_len=(16 if cpu_smoke else int(seq_len_bpe)),
            bpe_bytes_per_token=(2.0 if cpu_smoke else float(bpe_bpt)),
        )

    if not cpu_smoke:
        ok_align, issues = cfg.check_blackwell_alignment()
        if not ok_align:
            raise RuntimeError(f"Arm {arm_name} failed Blackwell alignment: {issues}")
    return cfg


# ---------------------------------------------------------------------------
# Evaluation, Probe & r_test Extrapolation Helpers
# ---------------------------------------------------------------------------


def evaluate_split_full(
    eval_fn: Any,
    model: Any,
    packed_batches: Sequence[Any],
    *,
    use_embedding_segments: bool,
    capture_router_arrays: bool = False,
    capture_sample0_snippet: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    """Evaluate exact Cartesia BPB + contraction + optional router semantic probe."""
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
        return (
            {
                "bpb": None,
                "mean_nll_nats": None,
                "n_valid_tokens": 0,
                "n_raw_bytes": 0,
                "batches_scored": 0,
            },
            None,
            sample0_snippet,
        )

    mean_nll = total_nll / float(total_valid_tok)
    bpb = compute_bpb(mean_nll, n_valid_tokens=total_valid_tok, n_raw_bytes=total_raw_bytes)
    eval_dict: dict[str, Any] = {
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
    if health.get("contraction") is not None:
        eval_dict["contraction"] = health["contraction"]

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


def _extract_grad_snapshot(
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
    l2_pct = {k: float(v) for k, v in g_raw["l2_ratio_pct"].items()}
    return {
        "step": int(step_idx),
        "core_pct": float(g_raw.get("core_pct", 0.0)),
        "core_l2_pct": float(l2_pct.get("core", 0.0)),
        "s0_enc_pct": float(g_raw.get("s0_enc_pct", 0.0)),
        "s0_dec_pct": float(g_raw.get("s0_dec_pct", 0.0)),
        "s0_router_pct": float(g_raw.get("s0_router_pct", 0.0)),
        "s0_dechunk_pct": float(g_raw.get("s0_dechunk_pct", 0.0)),
        "embed_lm_pct": float(g_raw.get("embed_lm_pct", 0.0)),
        "total_l2": float(g_raw.get("total", 0.0)),
        "norms": {k: float(v) for k, v in g_raw["norms"].items()},
        "l2_ratio_pct": l2_pct,
    }


def run_r_test_bpb_sweep(
    base_model: Any,
    params_by_tag: Mapping[str, Mapping[str, np.ndarray]],
    eval_batches: Sequence[Any],
    *,
    r_values: Sequence[int],
    device: str,
    cpu_smoke: bool,
    extra_batches_by_name: Mapping[str, Sequence[Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run ``r_test`` extrapolation + contraction sweep reusing ONE ``ForwardEvalRunner`` per ``r_test``."""
    use_emb_seg = device == "cuda"
    out: dict[str, dict[str, Any]] = {tag: {} for tag in params_by_tag}
    eff_r_vals = (1, 2, 4) if cpu_smoke else tuple(int(r) for r in r_values)
    batches_primary = list(eval_batches[:2] if cpu_smoke else eval_batches)
    first_tag = next(iter(params_by_tag))

    for rv in eff_r_vals:
        eval_m = base_model.build_eval_model_with_depth(int(rv), include_z_loss=False)
        runner = ForwardEvalRunner(
            eval_m,
            params_by_tag[first_tag],
            batch_size=int(eval_m.cfg.batch_size),
            device=device,
            dtype=eval_m.cfg.dtype,
            return_h_final=False,
        )
        try:
            for idx, (tag, p_f32) in enumerate(params_by_tag.items()):
                if idx > 0:
                    runner.load_params(p_f32)
                ev, _, _ = evaluate_split_full(
                    runner.eval_step,
                    eval_m,
                    batches_primary,
                    use_embedding_segments=use_emb_seg,
                )
                entry: dict[str, Any] = {
                    "r_test": int(rv),
                    "bpb": ev["bpb"],
                    "mean_nll_nats": ev["mean_nll_nats"],
                    "n_raw_bytes": ev["n_raw_bytes"],
                    "contraction": ev.get("contraction"),
                }
                if "s0_router" in ev:
                    entry["s0_router"] = ev["s0_router"]
                if extra_batches_by_name:
                    extra_out: dict[str, Any] = {}
                    for ename, ebatches in extra_batches_by_name.items():
                        eb_eff = list(ebatches[:2] if cpu_smoke else ebatches)
                        eev, _, _ = evaluate_split_full(
                            runner.eval_step,
                            eval_m,
                            eb_eff,
                            use_embedding_segments=use_emb_seg,
                        )
                        extra_out[ename] = {
                            "bpb": eev["bpb"],
                            "n_raw_bytes": eev["n_raw_bytes"],
                            "contraction": eev.get("contraction"),
                        }
                    entry["extra"] = extra_out
                out[tag][f"r{rv}"] = entry
        finally:
            release_resource(runner, device=device)

    return out


# ---------------------------------------------------------------------------
# Reusable Core Training Loop (Trainer-Reuse + Prefetcher + Milestones)
# ---------------------------------------------------------------------------


def train_one_run(
    *,
    run_id: str,
    arm_name: str,
    cfg: LoopedHNetConfig,
    seed: int,
    train_corpus: Any,
    bpe_tok: Any | None,
    eval_splits: Mapping[str, Sequence[Any]],
    primary_val_key: str,
    device: str,
    cpu_smoke: bool,
    target_train_bytes: int | None = None,
    val_curve_bytes: Sequence[int] = (),
    grad_norm_steps: Sequence[int] = (),
    reuse_trainer: Any | None = None,
    keep_trainer_open: bool = False,
    ckpt_path: Path | None = None,
    verify_graph_parity_strict: bool = False,
    sampler_salt: int = 0,
    capture_router_on_primary: bool = False,
    capture_code_snippet_key: str | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], Any | None]:
    """Execute one controlled training run, returning ``(record, final_params_f32, trainer_or_None)``."""
    total_t0 = time.perf_counter()
    assert_strictly_causal_v3_config(cfg, run_model_probe=False)

    n_steps = int(cfg.total_steps)
    use_emb_seg = device == "cuda"
    model = LoopedHNetSmolModel(cfg)
    unique_params = int(cfg.parameter_count())

    if cpu_smoke:
        grad_steps_set = {0, max(0, n_steps - 1)} if grad_norm_steps else set()
    else:
        grad_steps_set = {s for s in grad_norm_steps if 0 <= s < n_steps}
        if grad_norm_steps:
            grad_steps_set.add(n_steps - 1)

    print(
        f"[r110-4arm/{run_id}] START | arm={arm_name} variant={cfg.variant} prec={cfg.precision_mode} "
        f"lr={cfg.peak_lr:.1e} params={unique_params:,} steps={n_steps} seq={cfg.seq_len} seed={seed}",
        flush=True,
    )

    build_t0 = time.perf_counter()
    if reuse_trainer is not None:
        trainer = reuse_trainer
        p_init = model.init_params(seed=int(seed))
        trainer.reset_weights(
            p_init,
            reset_optimizer=True,
            lr=float(cfg.peak_lr),
            lr_schedule=model.make_lr_schedule(),
            seed=int(seed),
        )
        reused_flag = True
    else:
        trainer, _l2_arena, _l2_meta = make_v3_trainer(
            model,
            batch_size=int(cfg.batch_size),
            device=device,
            dtype=cfg.dtype,
            use_embedding_segments=use_emb_seg,
            return_aux=True,
            micro_steps=1,
            master_weights=True,
            seed=int(seed),
            name=f"r110_4arm_{run_id}",
            enable_pdl=(device == "cuda"),
            act_grad_dtype=("float32" if cpu_smoke else "bfloat16"),
            pin_core_l2=False,
        )
        reused_flag = False
    build_s = time.perf_counter() - build_t0

    graph_parity_ok: bool | None = None
    eval_results: dict[str, Any] = {}
    router_semantic_probe: dict[str, Any] | None = None
    sample_segmented_code: str | None = None
    grad_norm_trajectory: list[dict[str, Any]] = []
    val_curve: list[dict[str, Any]] = []
    ckpt_saved: str | None = None
    final_params_f32: dict[str, np.ndarray] = {}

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
            seed=_sampler_seed(seed, salt=sampler_salt),
            shuffle_docs=True,
        )
        depth_rng = (
            np.random.default_rng(7001 + int(seed) * 97 + int(sampler_salt) * 31)
            if (cfg.depth_mode == "random_depth" and int(cfg.loop_depth) >= 2)
            else None
        )
        jitter_rng = (
            np.random.default_rng(9001 + int(seed) * 131 + int(sampler_salt) * 53)
            if int(cfg.rope_pos_jitter) > 0
            else None
        )

        if verify_graph_parity_strict and trainer.is_gpu:
            chk_sampler = PackedBatchSampler(
                train_corpus,
                batch_size=int(cfg.batch_size),
                seq_len=int(cfg.seq_len),
                bpe=(None if cfg.is_byte_level else bpe_tok),
                seed=_sampler_seed(seed, salt=sampler_salt) + 99991,
                shuffle_docs=True,
            )
            chk_b = model.prepare_batch_numpy(
                chk_sampler.next_batch(),
                use_embedding_segments=use_emb_seg,
                training=True,
            )
            gp = trainer.verify_graph_parity(chk_b, strict=True)
            graph_parity_ok = bool(gp.passed)
            if not gp.passed:
                raise RuntimeError(f"Strict graph parity failed on {run_id}: {gp}")

        prefetcher: BatchPrefetcher | None = (
            BatchPrefetcher(
                sampler,
                model,
                total_steps=n_steps,
                use_embedding_segments=use_emb_seg,
                jitter_rng=jitter_rng,
                depth_rng=depth_rng,
                maxsize=8,
            )
            if (device == "cuda" and n_steps >= 8)
            else None
        )

        def _eval_fn(b_np: dict[str, np.ndarray]) -> tuple[float, dict[str, np.ndarray]]:
            res = trainer.eval_step(b_np, return_aux=True)
            assert isinstance(res, tuple)
            return float(res[0]), res[1]

        primary_batches = list(eval_splits[primary_val_key])
        if cpu_smoke:
            primary_batches = primary_batches[:2]

        milestones = sorted(int(b) for b in val_curve_bytes if int(b) > 0)
        next_ms_idx = 0

        train_wall_s = 0.0
        steady_wall_s = 0.0
        steady_steps = 0
        steady_start = 10 if (not cpu_smoke and n_steps >= 30) else 0
        mid_eval_wall_s = 0.0
        total_train_bytes = 0
        total_span_bytes = 0
        nan_count = 0
        first_loss: float | None = None
        last_loss: float | None = None
        prev_loss: float | None = None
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
                        packed,
                        use_embedding_segments=use_emb_seg,
                        jitter_rng=jitter_rng,
                        depth_rng=depth_rng,
                        training=True,
                    )

                want_grad = step_idx in grad_steps_set
                cpu_grads_before: dict[str, np.ndarray] | None = None
                if want_grad and not trainer.is_gpu:
                    inputs = {**trainer.params, **trainer.static_inputs, **batch_np}
                    if trainer.compiled.aux_names:
                        _l, g_cpu, _a = trainer.compiled.run_numpy(inputs, return_aux=True)
                    else:
                        _l, g_cpu = trainer.compiled.run_numpy(inputs)
                    cpu_grads_before = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in g_cpu.items()}

                if device == "cuda" and step_idx == steady_start:
                    sleek.cuda.synchronize()
                    t_steady_0 = time.perf_counter()

                want_print = (not cpu_smoke) and (step_idx in (0, 250, 500, 1000, 2000, 3000, 4500, n_steps - 1))
                need_log = bool(
                    want_grad or want_print or cpu_smoke or step_idx in (0, n_steps - 1) or (step_idx % 50 == 0)
                )
                t_s0 = time.perf_counter()
                loss_opt = trainer.step(batch_np, return_loss=need_log)
                dt_step = time.perf_counter() - t_s0
                train_wall_s += dt_step

                total_train_bytes += int(packed.n_raw_bytes)
                total_span_bytes += int(packed.n_span_bytes)

                loss_val: float | None = float(loss_opt) if loss_opt is not None else None
                if loss_val is not None:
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
                    assert loss_val is not None
                    snap = _extract_grad_snapshot(
                        trainer,
                        batch_np,
                        step_idx=step_idx,
                        cpu_grads_before=cpu_grads_before,
                    )
                    grad_norm_trajectory.append(snap)
                    if cfg.is_hierarchical:
                        print(
                            f"  [{run_id}] step={step_idx:4d}/{n_steps} loss={loss_val:.4f} "
                            f"bytes={total_train_bytes:,} core_E={snap['core_pct']:5.2f}% "
                            f"core_L2={snap['core_l2_pct']:5.2f}% rtr={snap['s0_router_pct']:4.1f}%",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [{run_id}] step={step_idx:4d}/{n_steps} loss={loss_val:.4f} "
                            f"bytes={total_train_bytes:,} total_L2={snap['total_l2']:.4f}",
                            flush=True,
                        )
                elif want_print:
                    assert loss_val is not None
                    print(
                        f"  [{run_id}] step={step_idx:4d}/{n_steps} loss={loss_val:.4f} "
                        f"bytes={total_train_bytes:,}",
                        flush=True,
                    )

                # Intermediate byte-milestone validation curve (pause steady timer if mid-eval fires)
                if next_ms_idx < len(milestones) and total_train_bytes >= milestones[next_ms_idx] and step_idx < n_steps - 1:
                    target_ms = milestones[next_ms_idx]
                    while next_ms_idx < len(milestones) and total_train_bytes >= milestones[next_ms_idx]:
                        target_ms = milestones[next_ms_idx]
                        next_ms_idx += 1
                    t_me = time.perf_counter()
                    ev_m, _, _ = evaluate_split_full(
                        _eval_fn,
                        model,
                        primary_batches,
                        use_embedding_segments=use_emb_seg,
                    )
                    me_dt = time.perf_counter() - t_me
                    mid_eval_wall_s += me_dt
                    pt = {
                        "target_bytes": int(target_ms),
                        "bytes_seen": int(total_train_bytes),
                        "step": int(step_idx + 1),
                        "val_bpb": ev_m["bpb"],
                        "ratio_loss": ev_m.get("ratio_loss", 0.0),
                    }
                    if "s0_router" in ev_m:
                        pt["boundary_rate_F"] = ev_m["s0_router"]["boundary_rate_F"]
                        pt["mean_p_eff"] = ev_m["s0_router"]["mean_p_eff"]
                    val_curve.append(pt)
                    print(
                        f"  [{run_id}] CURVE @{total_train_bytes / 1e6:5.2f}MB (step {step_idx + 1}): "
                        f"{primary_val_key}={ev_m['bpb']:.4f} ({me_dt:.1f}s)",
                        flush=True,
                    )
        finally:
            if prefetcher is not None:
                prefetcher.close()

        if device == "cuda":
            t_sync = time.perf_counter()
            sleek.cuda.synchronize()
            sync_dt = time.perf_counter() - t_sync
            train_wall_s += sync_dt
            if n_steps > steady_start:
                steady_wall_s = (time.perf_counter() - t_steady_0) - mid_eval_wall_s
                steady_steps = n_steps - steady_start
        else:
            steady_wall_s = train_wall_s
            steady_steps = n_steps

        # Final paired validation across all requested splits
        eval_t0 = time.perf_counter()
        for dom, batches in eval_splits.items():
            b_list = list(batches[:2] if cpu_smoke else batches)
            ev_d, r_probe, snip = evaluate_split_full(
                _eval_fn,
                model,
                b_list,
                use_embedding_segments=use_emb_seg,
                capture_router_arrays=(cfg.is_hierarchical and capture_router_on_primary and dom == primary_val_key),
                capture_sample0_snippet=(
                    cfg.is_hierarchical and capture_code_snippet_key is not None and dom == capture_code_snippet_key
                ),
            )
            eval_results[dom] = ev_d
            if dom == primary_val_key and r_probe is not None:
                router_semantic_probe = r_probe
            if capture_code_snippet_key is not None and dom == capture_code_snippet_key and snip is not None:
                sample_segmented_code = snip

        if router_semantic_probe is not None and sample_segmented_code is not None:
            router_semantic_probe["sample_segmented_code"] = sample_segmented_code

        if val_curve_bytes or primary_val_key in eval_results:
            ev_fin = eval_results[primary_val_key]
            fin_pt: dict[str, Any] = {
                "target_bytes": int(target_train_bytes or total_train_bytes),
                "bytes_seen": int(total_train_bytes),
                "step": int(n_steps),
                "val_bpb": ev_fin["bpb"],
                "ratio_loss": ev_fin.get("ratio_loss", 0.0),
            }
            if "s0_router" in ev_fin:
                fin_pt["boundary_rate_F"] = ev_fin["s0_router"]["boundary_rate_F"]
                fin_pt["mean_p_eff"] = ev_fin["s0_router"]["mean_p_eff"]
            val_curve.append(fin_pt)

        eval_s = time.perf_counter() - eval_t0

        final_params_f32 = {
            k: np.array(v, dtype=np.float32, copy=True) for k, v in params_to_f32_numpy(trainer.params).items()
        }
        if ckpt_path is not None and not cpu_smoke:
            save_params_npz(
                ckpt_path,
                trainer.params,
                meta={
                    "run_id": run_id,
                    "arm_name": arm_name,
                    "round": 110,
                    "step": 6,
                    "seed": int(seed),
                    "steps": n_steps,
                    "peak_lr": float(cfg.peak_lr),
                    "precision_mode": str(cfg.precision_mode),
                    "total_train_bytes": int(total_train_bytes),
                    "config_init": config_to_init_dict(cfg),
                },
            )
            ckpt_saved = str(ckpt_path)
    finally:
        if not keep_trainer_open:
            release_resource(trainer, device=device)
            trainer_out = None
        else:
            trainer_out = trainer

    total_wall_s = time.perf_counter() - total_t0
    ms_per_step = (1000.0 * train_wall_s) / float(max(1, n_steps))
    steady_ms_per_step = (1000.0 * steady_wall_s) / float(max(1, steady_steps))
    val_bpb = {dom: eval_results[dom]["bpb"] for dom in eval_results}

    record: dict[str, Any] = {
        "run_id": run_id,
        "arm_name": arm_name,
        "variant": cfg.variant,
        "family": ARM_FAMILY[arm_name],
        "is_hierarchical": bool(cfg.is_hierarchical),
        "is_looped": bool(cfg.is_looped),
        "precision_mode": str(cfg.precision_mode),
        "mxfp8_keep_first_k": int(cfg.mxfp8_keep_first_k),
        "mxfp8_keep_last_k": int(cfg.mxfp8_keep_last_k),
        "peak_lr": float(cfg.peak_lr),
        "seed": int(seed),
        "unique_params": unique_params,
        "param_breakdown": cfg.param_count_breakdown(),
        "steps": int(n_steps),
        "total_train_bytes": int(total_train_bytes),
        "total_span_bytes": int(total_span_bytes),
        "target_train_bytes": int(target_train_bytes if target_train_bytes is not None else total_train_bytes),
        "byte_match_ratio": round(
            float(total_train_bytes) / float(max(1, target_train_bytes or total_train_bytes)), 5
        ),
        "ms_per_step": round(ms_per_step, 4),
        "steady_ms_per_step": round(steady_ms_per_step, 4),
        "train_wall_s": round(train_wall_s, 4),
        "build_wall_s": round(build_s, 4),
        "eval_wall_s": round(eval_s, 4),
        "mid_eval_wall_s": round(mid_eval_wall_s, 4),
        "total_wall_s": round(total_wall_s, 4),
        "reused_trainer": bool(reused_flag),
        "graph_parity_strict_ok": graph_parity_ok,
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
        "val_curve": val_curve,
        "eval": eval_results,
        "grad_norm_trajectory": grad_norm_trajectory,
        "router_semantic_probe": router_semantic_probe,
        "checkpoint_path": ckpt_saved,
        "config_init": config_to_init_dict(cfg),
        "completed_utc": _utc_now(),
    }

    pv = val_bpb.get(primary_val_key)
    pv_s = f"{pv:.4f}" if isinstance(pv, (int, float)) else "n/a"
    print(
        f"[r110-4arm/{run_id}] DONE | {primary_val_key}={pv_s} ms/step={steady_ms_per_step:.2f} "
        f"slab={slab_peak_mib:.1f}MiB NaNs={nan_count} train={train_wall_s:.1f}s total={total_wall_s:.1f}s",
        flush=True,
    )
    return record, final_params_f32, trainer_out


# ---------------------------------------------------------------------------
# Stage 0a: Exclusive BF16 vs MXFP8-Hybrid Speed & Numeric Gate
# ---------------------------------------------------------------------------


def run_stage0a(
    *,
    corpora_dir: Path,
    out_path: Path,
    device: str,
    cpu_smoke: bool,
    resume: bool,
) -> dict[str, Any]:
    """Exclusive single-worker BF16 vs MXFP8-Hybrid 500-step numeric & speed parity check."""
    default_doc = _default_receipt_doc(corpora_dir=corpora_dir, device=device, cpu_smoke=cpu_smoke)
    doc = load_or_init_receipt(out_path, resume=resume, default_doc=default_doc)
    existing_runs = dict(doc.get("stage0a", {}).get("runs", {})) if resume else {}

    train_corpus, bpe_tok, paired_evals = _load_mixed_bundle(
        corpora_dir=corpora_dir, cpu_smoke=cpu_smoke, domains=("mixed_val",)
    )
    emp_bpt = float(paired_evals["mixed_val"]["stats"]["bytes_per_token"])
    steps = 4 if cpu_smoke else STAGE0A_STEPS
    target_b = steps * (2 if cpu_smoke else BATCH_SIZE) * (32 if cpu_smoke else BYTE_SEQ_LEN)
    bpe_steps = (
        4
        if cpu_smoke
        else compute_exact_bpe_steps_for_target_bytes(
            train_corpus,
            bpe_tok,
            batch_size=BATCH_SIZE,
            seq_len_bpe=MIXED_BPE_SEQ_LEN,
            target_train_bytes=target_b,
            seed=0,
        )[0]
    )

    plan = (
        ("bpe_smol", "bf16", bpe_steps),
        ("bpe_smol", "mxfp8_hybrid", bpe_steps),
        ("hnet1_smol_v4", "bf16", steps),
        ("hnet1_smol_v4", "mxfp8_hybrid", steps),
    )

    for arm_name, prec, arm_steps in plan:
        key = f"{arm_name}_{prec}"
        if resume and key in existing_runs:
            print(f"[stage0a] RESUME skip {key}", flush=True)
            continue

        cfg = build_4arm_config(
            arm_name,
            steps=arm_steps,
            peak_lr=STAGE0A_LR,
            precision_mode=prec,
            vocab_size_bpe=MIXED_BPE_VOCAB,
            seq_len_bpe=MIXED_BPE_SEQ_LEN,
            bpe_bpt=emp_bpt,
            name_prefix=f"s0a_{prec}",
            cpu_smoke=cpu_smoke,
        )
        b_key = "byte_batches" if cfg.is_byte_level else "bpe_batches"
        rec, p_f32, _ = train_one_run(
            run_id=f"s0a_{key}",
            arm_name=arm_name,
            cfg=cfg,
            seed=0,
            train_corpus=train_corpus,
            bpe_tok=bpe_tok,
            eval_splits={"mixed_val": paired_evals["mixed_val"][b_key]},
            primary_val_key="mixed_val",
            device=device,
            cpu_smoke=cpu_smoke,
            target_train_bytes=target_b,
            verify_graph_parity_strict=(prec == "mxfp8_hybrid" and device == "cuda"),
            capture_router_on_primary=cfg.is_hierarchical,
        )
        del p_f32
        gc.collect()
        existing_runs[key] = rec

        def _upd(d: dict[str, Any], k: str = key, r: dict[str, Any] = rec) -> None:
            s0a = d.setdefault("stage0a", {"runs": {}, "comparison": {}})
            s0a.setdefault("runs", {})[k] = r
            s0a["comparison"] = _build_stage0a_comparison(s0a["runs"])

        doc = locked_update_receipt(out_path, default_doc=default_doc, updater=_upd)

    _print_stage0a_summary(doc.get("stage0a", {}))
    return doc.get("stage0a", {})


def _build_stage0a_comparison(runs: Mapping[str, Any]) -> dict[str, Any]:
    comp: dict[str, Any] = {}
    for arm in ("bpe_smol", "hnet1_smol_v4"):
        r_bf = runs.get(f"{arm}_bf16")
        r_mx = runs.get(f"{arm}_mxfp8_hybrid")
        if r_bf and r_mx:
            bf_ms = float(r_bf["steady_ms_per_step"])
            mx_ms = float(r_mx["steady_ms_per_step"])
            bf_bpb = float(r_bf["val_bpb"]["mixed_val"])
            mx_bpb = float(r_mx["val_bpb"]["mixed_val"])
            comp[arm] = {
                "bf16_ms_per_step": round(bf_ms, 4),
                "mxfp8_ms_per_step": round(mx_ms, 4),
                "speedup_x": round(bf_ms / max(mx_ms, 1e-9), 4),
                "bf16_slab_mib": r_bf["slab_peak_mib"],
                "mxfp8_slab_mib": r_mx["slab_peak_mib"],
                "bf16_val_bpb": round(bf_bpb, 6),
                "mxfp8_val_bpb": round(mx_bpb, 6),
                "delta_bpb": round(mx_bpb - bf_bpb, 6),
                "abs_delta_bpb": round(abs(mx_bpb - bf_bpb), 6),
                "bf16_nans": int(r_bf["NaN_count"]),
                "mxfp8_nans": int(r_mx["NaN_count"]),
                "mxfp8_graph_parity_strict_ok": r_mx.get("graph_parity_strict_ok"),
            }
    return comp


def _print_stage0a_summary(s0a: Mapping[str, Any]) -> None:
    comp = s0a.get("comparison", {})
    if not comp:
        return
    print("\n" + "=" * 105)
    print("STAGE 0a — EXCLUSIVE BF16 vs MXFP8-HYBRID PARITY & SPEED GATE (500 STEPS, LR=3e-4)")
    print("=" * 105)
    print(
        f"{'Arm':<16} {'BF16 ms':>9} {'MXFP8 ms':>9} {'Speedup':>8} "
        f"{'BF16 Slab':>10} {'MX8 Slab':>10} {'BF16 BPB':>9} {'MX8 BPB':>9} {'ΔBPB':>9} {'NaN':>4}"
    )
    print("-" * 105)
    for arm, c in comp.items():
        print(
            f"{arm:<16} {c['bf16_ms_per_step']:>9.2f} {c['mxfp8_ms_per_step']:>9.2f} "
            f"{c['speedup_x']:>7.3f}x {c['bf16_slab_mib']:>9.1f}M {c['mxfp8_slab_mib']:>9.1f}M "
            f"{c['bf16_val_bpb']:>9.4f} {c['mxfp8_val_bpb']:>9.4f} {c['delta_bpb']:>+9.4f} "
            f"{c['mxfp8_nans']:>4d}"
        )
    print("=" * 105 + "\n", flush=True)


# ---------------------------------------------------------------------------
# Stage 0b: Per-Family Optimal LR Calibration ({3e-4, 6e-4, 1e-3}, 1,000 steps)
# ---------------------------------------------------------------------------


def _select_healthy_lrs(runs: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fam, arm in (("bpe", "bpe_smol"), ("hnet", "hnet1_smol_v4")):
        cands: list[tuple[float, float, str, float]] = []
        for lr in STAGE0B_LRS:
            key = f"{arm}_lr{_lr_tag(lr)}"
            r = runs.get(key)
            if not r:
                continue
            bpb = r.get("val_bpb", {}).get("mixed_val")
            nans = int(r.get("NaN_count", 0))
            probe = r.get("core_probe_mixed") or {}
            l0_rms = float(probe.get("core_l0_rms", 0.0))
            healthy = (
                nans == 0
                and isinstance(bpb, (int, float))
                and math.isfinite(float(bpb))
                and l0_rms <= STAGE0B_MAX_HEALTHY_CORE_L0_RMS
            )
            if healthy:
                cands.append((float(bpb), float(lr), key, l0_rms))
        if cands:
            cands.sort(key=lambda t: t[0])
            best_bpb, best_lr, best_key, best_rms = cands[0]
            out[fam] = {
                "peak_lr": best_lr,
                "run_key": best_key,
                "mixed_val_bpb": best_bpb,
                "core_l0_rms": best_rms,
            }
    return out


def run_stage0b_worker(
    *,
    arms: Sequence[str],
    corpora_dir: Path,
    out_path: Path,
    device: str,
    cpu_smoke: bool,
    resume: bool,
) -> None:
    default_doc = _default_receipt_doc(corpora_dir=corpora_dir, device=device, cpu_smoke=cpu_smoke)
    existing = load_or_init_receipt(out_path, resume=resume, default_doc=default_doc).get("stage0b", {}).get("runs", {})

    train_corpus, bpe_tok, paired_evals = _load_mixed_bundle(
        corpora_dir=corpora_dir, cpu_smoke=cpu_smoke, domains=("mixed_val",)
    )
    emp_bpt = float(paired_evals["mixed_val"]["stats"]["bytes_per_token"])
    byte_steps = 4 if cpu_smoke else STAGE0B_STEPS
    target_b = byte_steps * (2 if cpu_smoke else BATCH_SIZE) * (32 if cpu_smoke else BYTE_SEQ_LEN)
    bpe_steps = (
        4
        if cpu_smoke
        else compute_exact_bpe_steps_for_target_bytes(
            train_corpus,
            bpe_tok,
            batch_size=BATCH_SIZE,
            seq_len_bpe=MIXED_BPE_SEQ_LEN,
            target_train_bytes=target_b,
            seed=0,
        )[0]
    )

    lrs_to_run = (3e-4, 6e-4) if cpu_smoke else STAGE0B_LRS

    for arm_name in arms:
        is_hier = ARM_FAMILY[arm_name] == "hnet"
        arm_steps = byte_steps if is_hier else bpe_steps
        pending_lrs = [lr for lr in lrs_to_run if not (resume and f"{arm_name}_lr{_lr_tag(lr)}" in existing)]
        if not pending_lrs:
            print(f"[stage0b] RESUME skip all LRs for {arm_name}", flush=True)
            continue

        # Run all pending LRs on GPU reusing ONE Trainer, then release GPU BEFORE CPU probes!
        staged: list[tuple[str, LoopedHNetConfig, dict[str, Any], dict[str, np.ndarray]]] = []
        trainer_cache: Any = None
        try:
            for idx, lr in enumerate(pending_lrs):
                key = f"{arm_name}_lr{_lr_tag(lr)}"
                cfg = build_4arm_config(
                    arm_name,
                    steps=arm_steps,
                    peak_lr=lr,
                    precision_mode="mxfp8_hybrid",
                    vocab_size_bpe=MIXED_BPE_VOCAB,
                    seq_len_bpe=MIXED_BPE_SEQ_LEN,
                    bpe_bpt=emp_bpt,
                    name_prefix=f"s0b_{_lr_tag(lr)}",
                    cpu_smoke=cpu_smoke,
                )
                b_key = "byte_batches" if cfg.is_byte_level else "bpe_batches"
                keep_open = idx + 1 < len(pending_lrs)
                rec, p_f32, trainer_cache = train_one_run(
                    run_id=f"s0b_{key}",
                    arm_name=arm_name,
                    cfg=cfg,
                    seed=0,
                    train_corpus=train_corpus,
                    bpe_tok=bpe_tok,
                    eval_splits={"mixed_val": paired_evals["mixed_val"][b_key]},
                    primary_val_key="mixed_val",
                    device=device,
                    cpu_smoke=cpu_smoke,
                    target_train_bytes=target_b,
                    reuse_trainer=trainer_cache,
                    keep_trainer_open=keep_open,
                    capture_router_on_primary=cfg.is_hierarchical,
                )
                staged.append((key, cfg, rec, p_f32))
        finally:
            if trainer_cache is not None:
                release_resource(trainer_cache, device=device)

        # Now GPU is free — run CPU probes (core_l0_rms, core_l_last_rms, ΔMEAN_CORE, W_res sv0)
        for key, cfg, rec, p_f32 in staged:
            mdl = LoopedHNetSmolModel(cfg)
            b_key = "byte_batches" if cfg.is_byte_level else "bpe_batches"
            probe_toks = 64 if cpu_smoke else (2048 if cfg.is_hierarchical else 1024)
            probe = run_core_ablation_probe(
                mdl,
                p_f32,
                paired_evals["mixed_val"][b_key],
                max_batches=1,
                max_tokens=probe_toks,
            )
            rec["core_probe_mixed"] = probe
            print(
                f"  [stage0b/{key}] val_bpb={rec['val_bpb']['mixed_val']:.4f} "
                f"core_l0_rms={probe['core_l0_rms']:.2f} core_l_last_rms={probe['core_l_last_rms']:.2f} "
                f"dMEAN_CORE={probe['delta_mean_core_bpb']:+.4f} W_res_sv0={probe['w_res_sv0']:.4f}",
                flush=True,
            )

            def _upd(d: dict[str, Any], k: str = key, r: dict[str, Any] = rec) -> None:
                s0b = d.setdefault("stage0b", {"runs": {}, "selected_lrs": {}})
                s0b.setdefault("runs", {})[k] = r
                s0b["selected_lrs"] = _select_healthy_lrs(s0b["runs"])

            locked_update_receipt(out_path, default_doc=default_doc, updater=_upd)
        staged.clear()
        gc.collect()


def _print_stage0b_summary(s0b: Mapping[str, Any]) -> None:
    runs = s0b.get("runs", {})
    if not runs:
        return
    print("\n" + "=" * 110)
    print("STAGE 0b — PER-FAMILY OPTIMAL LR CALIBRATION (1,000 STEPS, MXFP8-HYBRID)")
    print("=" * 110)
    print(
        f"{'Run':<26} {'LR':>8} {'Val BPB':>9} {'l0 RMS':>8} {'lLast RMS':>10} "
        f"{'dMEAN_CORE':>11} {'W_res sv0':>10} {'Healthy':>8} {'NaN':>4}"
    )
    print("-" * 110)
    for arm in ("bpe_smol", "hnet1_smol_v4"):
        for lr in STAGE0B_LRS:
            k = f"{arm}_lr{_lr_tag(lr)}"
            r = runs.get(k)
            if not r:
                continue
            pr = r.get("core_probe_mixed") or {}
            l0 = float(pr.get("core_l0_rms", 0.0))
            ll = float(pr.get("core_l_last_rms", 0.0))
            dmc = float(pr.get("delta_mean_core_bpb", 0.0))
            sv0 = float(pr.get("w_res_sv0", 0.0))
            healthy = (int(r["NaN_count"]) == 0) and (l0 <= STAGE0B_MAX_HEALTHY_CORE_L0_RMS)
            print(
                f"{k:<26} {lr:>8.1e} {r['val_bpb']['mixed_val']:>9.4f} {l0:>8.2f} {ll:>10.2f} "
                f"{dmc:>+11.4f} {sv0:>10.4f} {('YES' if healthy else 'NO'):>8} {r['NaN_count']:>4d}"
            )
    sel = s0b.get("selected_lrs", {})
    print("-" * 110)
    print(f"Selected healthy LRs: {json.dumps(sel)}")
    print("=" * 110 + "\n", flush=True)


# ---------------------------------------------------------------------------
# Stage 1-3A: Main 50M-Byte 2x2 Isolation Campaign (2 seeds x 4 arms = 8 runs)
# ---------------------------------------------------------------------------


def run_mixed50m_worker(
    *,
    arms: Sequence[str],
    bpe_lr: float,
    hnet_lr: float,
    corpora_dir: Path,
    out_path: Path,
    ckpt_dir: Path | None,
    device: str,
    cpu_smoke: bool,
    resume: bool,
    probe_tokens: int,
) -> None:
    default_doc = _default_receipt_doc(corpora_dir=corpora_dir, device=device, cpu_smoke=cpu_smoke)
    existing = load_or_init_receipt(out_path, resume=resume, default_doc=default_doc).get("mixed50m", {}).get("runs", {})

    train_corpus, bpe_tok, paired_evals = _load_mixed_bundle(
        corpora_dir=corpora_dir, cpu_smoke=cpu_smoke, domains=MIXED_EVAL_DOMAINS
    )
    emp_bpt = float(paired_evals["mixed_val"]["stats"]["bytes_per_token"])

    byte_steps = 4 if cpu_smoke else MIXED50M_BYTE_STEPS
    target_b = (
        byte_steps * 2 * 32
        if cpu_smoke
        else MIXED50M_TARGET_BYTES
    )
    seeds = (0,) if cpu_smoke else MIXED50M_SEEDS
    curve_bytes = (128,) if cpu_smoke else MIXED50M_CURVE_BYTES

    for arm_name in arms:
        is_hier = ARM_FAMILY[arm_name] == "hnet"
        lr = float(hnet_lr if is_hier else bpe_lr)

        # Match BPE steps per seed (all seeds have virtually identical step count; lock to seed 0 so
        # ONE Trainer graph & WSD schedule is reused across both seeds while keeping ±0.1% byte match!)
        if is_hier:
            arm_steps = byte_steps
        elif cpu_smoke:
            arm_steps = 4
        else:
            arm_steps, est_b = compute_exact_bpe_steps_for_target_bytes(
                train_corpus,
                bpe_tok,
                batch_size=BATCH_SIZE,
                seq_len_bpe=MIXED_BPE_SEQ_LEN,
                target_train_bytes=target_b,
                seed=0,
            )
            print(
                f"[mixed50m/{arm_name}] Matched BPE steps={arm_steps} -> est={est_b:,} B "
                f"(target={target_b:,} B, ratio={est_b / target_b:.5f})",
                flush=True,
            )

        pending_seeds = [s for s in seeds if not (resume and f"{arm_name}_s{s}" in existing)]
        if not pending_seeds:
            print(f"[mixed50m] RESUME skip all seeds for {arm_name}", flush=True)
            continue

        cfg = build_4arm_config(
            arm_name,
            steps=arm_steps,
            peak_lr=lr,
            precision_mode="mxfp8_hybrid",
            vocab_size_bpe=MIXED_BPE_VOCAB,
            seq_len_bpe=MIXED_BPE_SEQ_LEN,
            bpe_bpt=emp_bpt,
            name_prefix="m50m",
            cpu_smoke=cpu_smoke,
        )
        b_key = "byte_batches" if cfg.is_byte_level else "bpe_batches"
        eval_splits = {dom: paired_evals[dom][b_key] for dom in MIXED_EVAL_DOMAINS}
        grad_steps = (0, arm_steps - 1) if cpu_smoke else tuple(s for s in MIXED50M_GRAD_STEPS if s < arm_steps)

        staged: list[tuple[int, str, dict[str, Any], dict[str, np.ndarray]]] = []
        trainer_cache: Any = None
        try:
            for idx, seed in enumerate(pending_seeds):
                rkey = f"{arm_name}_s{seed}"
                save_p = (
                    (ckpt_dir / f"r110_4arm_mixed50m_{arm_name}_s{seed}.npz")
                    if (ckpt_dir is not None and seed == 0)
                    else None
                )
                keep_open = idx + 1 < len(pending_seeds)
                rec, p_f32, trainer_cache = train_one_run(
                    run_id=f"m50m_{rkey}",
                    arm_name=arm_name,
                    cfg=cfg,
                    seed=seed,
                    train_corpus=train_corpus,
                    bpe_tok=bpe_tok,
                    eval_splits=eval_splits,
                    primary_val_key="mixed_val",
                    device=device,
                    cpu_smoke=cpu_smoke,
                    target_train_bytes=target_b,
                    val_curve_bytes=curve_bytes,
                    grad_norm_steps=grad_steps,
                    reuse_trainer=trainer_cache,
                    keep_trainer_open=keep_open,
                    ckpt_path=save_p,
                    capture_router_on_primary=cfg.is_hierarchical,
                    capture_code_snippet_key=("nemotron_code_val" if cfg.is_hierarchical else None),
                )
                staged.append((seed, rkey, rec, p_f32))
        finally:
            if trainer_cache is not None:
                release_resource(trainer_cache, device=device)

        # Looped arms: r_test in {1, 2, 3, 4, 6, 8, 12} extrapolation + contraction ratio on mixed_val (GPU!)
        base_model = LoopedHNetSmolModel(cfg)
        if arm_name in LOOPED_ARMS and staged:
            t_r0 = time.perf_counter()
            params_by_tag = {rkey: p_f32 for _s, rkey, _rec, p_f32 in staged}
            r_sweeps = run_r_test_bpb_sweep(
                base_model,
                params_by_tag,
                paired_evals["mixed_val"][b_key],
                r_values=R_TEST_SWEEP,
                device=device,
                cpu_smoke=cpu_smoke,
            )
            r_wall = time.perf_counter() - t_r0
            for _s, rkey, rec, _p_f32 in staged:
                rec["r_test_sweep_mixed_val"] = r_sweeps[rkey]
                rec["r_test_wall_s"] = round(r_wall / float(len(staged)), 3)
            print(f"[mixed50m/{arm_name}] r_test sweep done in {r_wall:.1f}s", flush=True)

        # CPU probes AFTER GPU is 100% released
        for _s, rkey, rec, p_f32 in staged:
            t_pr = time.perf_counter()
            probes_out: dict[str, Any] = {}
            if cfg.is_hierarchical:
                eff_pt = 64 if cpu_smoke else int(probe_tokens)
                eff_pb = 1 if eff_pt <= int(cfg.batch_size) * int(cfg.seq_len) else 2
                for dom in CORE_PROBE_DOMAINS:
                    probes_out[dom] = run_core_ablation_probe(
                        base_model,
                        p_f32,
                        paired_evals[dom]["byte_batches"],
                        max_batches=eff_pb,
                        max_tokens=eff_pt,
                    )
            else:
                eff_pt = 64 if cpu_smoke else 1024
                probes_out["mixed_val"] = run_core_ablation_probe(
                    base_model,
                    p_f32,
                    paired_evals["mixed_val"]["bpe_batches"],
                    max_batches=1,
                    max_tokens=eff_pt,
                )
            rec["core_ablation_probe"] = probes_out
            rec["probe_wall_s"] = round(time.perf_counter() - t_pr, 3)

            def _upd(d: dict[str, Any], k: str = rkey, r: dict[str, Any] = rec) -> None:
                m50 = d.setdefault("mixed50m", {"runs": {}, "summary": []})
                m50["lrs"] = {"bpe": float(bpe_lr), "hnet": float(hnet_lr)}
                m50.setdefault("runs", {})[k] = r
                m50["summary"] = _build_mixed50m_summary(m50["runs"])

            locked_update_receipt(out_path, default_doc=default_doc, updater=_upd)
        staged.clear()
        gc.collect()


def _build_mixed50m_summary(runs: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm in ARM_ORDER:
        arm_runs = [runs[f"{arm}_s{s}"] for s in MIXED50M_SEEDS if f"{arm}_s{s}" in runs]
        if not arm_runs:
            continue

        def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
            if not vals:
                return None, None
            arr = np.asarray(vals, dtype=np.float64)
            return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0)

        row: dict[str, Any] = {
            "arm": arm,
            "n_seeds": len(arm_runs),
            "unique_params": arm_runs[0]["unique_params"],
            "peak_lr": arm_runs[0]["peak_lr"],
            "steps": arm_runs[0]["steps"],
            "mean_train_bytes": round(float(np.mean([r["total_train_bytes"] for r in arm_runs]))),
            "mean_ms_per_step": round(float(np.mean([r["steady_ms_per_step"] for r in arm_runs])), 3),
            "mean_train_wall_s": round(float(np.mean([r["train_wall_s"] for r in arm_runs])), 2),
            "total_nans": int(sum(int(r["NaN_count"]) for r in arm_runs)),
        }
        for dom in MIXED_EVAL_DOMAINS:
            vs = [float(r["val_bpb"][dom]) for r in arm_runs if r.get("val_bpb", {}).get(dom) is not None]
            m, sd = _mean_std(vs)
            row[f"{dom}_bpb_mean"] = m
            row[f"{dom}_bpb_std"] = sd

        dmc_m = [
            float(r["core_ablation_probe"]["mixed_val"]["delta_mean_core_bpb"])
            for r in arm_runs
            if "mixed_val" in (r.get("core_ablation_probe") or {})
        ]
        dzc_m = [
            float(r["core_ablation_probe"]["mixed_val"]["delta_zero_core_bpb"])
            for r in arm_runs
            if "mixed_val" in (r.get("core_ablation_probe") or {})
        ]
        l0_m = [
            float(r["core_ablation_probe"]["mixed_val"]["core_l0_rms"])
            for r in arm_runs
            if "mixed_val" in (r.get("core_ablation_probe") or {})
        ]
        ll_m = [
            float(r["core_ablation_probe"]["mixed_val"]["core_l_last_rms"])
            for r in arm_runs
            if "mixed_val" in (r.get("core_ablation_probe") or {})
        ]
        sv0_m = [
            float(r["core_ablation_probe"]["mixed_val"]["w_res_sv0"])
            for r in arm_runs
            if "mixed_val" in (r.get("core_ablation_probe") or {})
        ]
        row["delta_mean_core_mixed_mean"] = _mean_std(dmc_m)[0]
        row["delta_zero_core_mixed_mean"] = _mean_std(dzc_m)[0]
        row["core_l0_rms_mean"] = _mean_std(l0_m)[0]
        row["core_l_last_rms_mean"] = _mean_std(ll_m)[0]
        row["w_res_sv0_mean"] = _mean_std(sv0_m)[0]
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Stage 1-3B: Canonical enwik8 5.0M Test (All 4 Arms, Seed 0)
# ---------------------------------------------------------------------------


def run_enwik8_worker(
    *,
    arms: Sequence[str],
    bpe_lr: float,
    hnet_lr: float,
    corpora_dir: Path,
    out_path: Path,
    ckpt_dir: Path | None,
    device: str,
    cpu_smoke: bool,
    resume: bool,
    probe_tokens: int,
) -> None:
    default_doc = _default_receipt_doc(corpora_dir=corpora_dir, device=device, cpu_smoke=cpu_smoke)
    existing = load_or_init_receipt(out_path, resume=resume, default_doc=default_doc).get("enwik8", {}).get("runs", {})

    if cpu_smoke:
        train_corpus = load_corpus_split("tiny_ci", "train")
        val_sp = load_corpus_split("tiny_ci", "val")
        test_sp = load_corpus_split("tiny_ci", "val")
        tiny_docs = [train_corpus.get_doc_bytes(i) for i in range(train_corpus.num_docs)]
        bpe_tok = ByteLevelBPE.train(tiny_docs, vocab_size=384, min_freq=1, metadata={"source": "tiny_ci"})
        eff_bs, eff_seq_byte, eff_seq_bpe, cap = 2, 32, 16, 256
    else:
        train_corpus = load_corpus_split("enwik8", "train", corpora_dir=corpora_dir)
        val_sp = load_corpus_split("enwik8", "val", corpora_dir=corpora_dir)
        test_sp = load_corpus_split("enwik8", "test", corpora_dir=corpora_dir)
        bpe_tok = load_bpe_tokenizer("enwik8_v4096", corpora_dir=corpora_dir)
        eff_bs, eff_seq_byte, eff_seq_bpe, cap = BATCH_SIZE, BYTE_SEQ_LEN, ENWIK8_BPE_SEQ_LEN, None

    paired_val = build_corpus_eval_batches(
        val_sp, bpe=bpe_tok, batch_size=eff_bs, seq_len_byte=eff_seq_byte, seq_len_bpe=eff_seq_bpe, max_eval_bytes=cap
    )
    paired_test = build_corpus_eval_batches(
        test_sp, bpe=bpe_tok, batch_size=eff_bs, seq_len_byte=eff_seq_byte, seq_len_bpe=eff_seq_bpe, max_eval_bytes=cap
    )
    enwik8_bpt = float(paired_val["stats"]["bytes_per_token"])

    byte_steps = 4 if cpu_smoke else ENWIK8_BYTE_STEPS
    target_b = byte_steps * eff_bs * eff_seq_byte

    for arm_name in arms:
        rkey = f"{arm_name}_s0"
        if resume and rkey in existing:
            print(f"[enwik8] RESUME skip {rkey}", flush=True)
            continue

        is_hier = ARM_FAMILY[arm_name] == "hnet"
        lr = float(hnet_lr if is_hier else bpe_lr)
        if is_hier or cpu_smoke:
            arm_steps = byte_steps
        else:
            arm_steps, est_b = compute_exact_bpe_steps_for_target_bytes(
                train_corpus,
                bpe_tok,
                batch_size=BATCH_SIZE,
                seq_len_bpe=ENWIK8_BPE_SEQ_LEN,
                target_train_bytes=target_b,
                seed=0,
                salt=1,
            )
            print(
                f"[enwik8/{arm_name}] Matched BPE steps={arm_steps} -> est={est_b:,} B (target={target_b:,} B)",
                flush=True,
            )

        cfg = build_4arm_config(
            arm_name,
            steps=arm_steps,
            peak_lr=lr,
            precision_mode="mxfp8_hybrid",
            vocab_size_bpe=ENWIK8_BPE_VOCAB,
            seq_len_bpe=ENWIK8_BPE_SEQ_LEN,
            bpe_bpt=enwik8_bpt,
            name_prefix="enwik8",
            cpu_smoke=cpu_smoke,
        )
        b_key = "byte_batches" if cfg.is_byte_level else "bpe_batches"
        eval_splits = {
            "enwik8_val": paired_val[b_key],
            "enwik8_test": paired_test[b_key],
        }
        save_p = (ckpt_dir / f"r110_4arm_enwik8_{arm_name}_s0.npz") if ckpt_dir is not None else None
        rec, p_f32, _ = train_one_run(
            run_id=f"enwik8_{rkey}",
            arm_name=arm_name,
            cfg=cfg,
            seed=0,
            train_corpus=train_corpus,
            bpe_tok=bpe_tok,
            eval_splits=eval_splits,
            primary_val_key="enwik8_val",
            device=device,
            cpu_smoke=cpu_smoke,
            target_train_bytes=target_b,
            ckpt_path=save_p,
            sampler_salt=1,
            capture_router_on_primary=cfg.is_hierarchical,
        )

        base_model = LoopedHNetSmolModel(cfg)
        if arm_name in LOOPED_ARMS:
            r_sw = run_r_test_bpb_sweep(
                base_model,
                {rkey: p_f32},
                paired_val[b_key],
                r_values=R_TEST_SWEEP,
                device=device,
                cpu_smoke=cpu_smoke,
                extra_batches_by_name={"enwik8_test": paired_test[b_key]},
            )
            rec["r_test_sweep_enwik8"] = r_sw[rkey]

        if cfg.is_hierarchical:
            eff_pt = 64 if cpu_smoke else int(probe_tokens)
            rec["core_ablation_probe"] = {
                "enwik8_val": run_core_ablation_probe(
                    base_model,
                    p_f32,
                    paired_val["byte_batches"],
                    max_batches=1,
                    max_tokens=eff_pt,
                )
            }
        del p_f32
        gc.collect()

        def _upd(d: dict[str, Any], k: str = rkey, r: dict[str, Any] = rec) -> None:
            ew = d.setdefault("enwik8", {"runs": {}, "paired_stats": {}})
            ew["lrs"] = {"bpe": float(bpe_lr), "hnet": float(hnet_lr)}
            ew["paired_stats"] = {"enwik8_val": paired_val["stats"], "enwik8_test": paired_test["stats"]}
            ew.setdefault("runs", {})[k] = r

        locked_update_receipt(out_path, default_doc=default_doc, updater=_upd)


# ---------------------------------------------------------------------------
# Stage 1-3C: Byte-Matched Algorithmic OOD (exp1c_v3 parity, All 4 Arms)
# ---------------------------------------------------------------------------


def run_algo_worker(
    *,
    arms: Sequence[str],
    bpe_lr: float,
    hnet_lr: float,
    corpora_dir: Path,
    out_path: Path,
    ckpt_dir: Path | None,
    device: str,
    cpu_smoke: bool,
    resume: bool,
) -> None:
    default_doc = _default_receipt_doc(corpora_dir=corpora_dir, device=device, cpu_smoke=cpu_smoke)
    existing = load_or_init_receipt(out_path, resume=resume, default_doc=default_doc).get("algo", {}).get("runs", {})

    if cpu_smoke:
        train_corpus = load_corpus_split("algorithmic", "train", algo_bytes=20_000, algo_seed=104)
        tiny_sp = load_corpus_split("tiny_ci", "train")
        bpe_tok = ByteLevelBPE.train(
            [tiny_sp.get_doc_bytes(i) for i in range(tiny_sp.num_docs)], vocab_size=384, min_freq=1
        )
        eff_bs, eff_seq_byte, eff_seq_bpe, n_ex = 2, 32, 16, 8
    else:
        train_corpus = load_corpus_split("algorithmic", "train", algo_bytes=4_000_000, algo_seed=104)
        bpe_tok = load_bpe_tokenizer("mixed_v8192", corpora_dir=corpora_dir)
        eff_bs, eff_seq_byte, eff_seq_bpe, n_ex = BATCH_SIZE, BYTE_SEQ_LEN, ALGO_BPE_SEQ_LEN, 128

    algo_suite = build_algorithmic_eval_batches(
        bpe=bpe_tok,
        batch_size=eff_bs,
        seq_len_byte=eff_seq_byte,
        seq_len_bpe=eff_seq_bpe,
        n_examples_per_task=n_ex,
        seed=104,
    )

    byte_steps = 4 if cpu_smoke else ALGO_BYTE_STEPS
    target_b = byte_steps * eff_bs * eff_seq_byte

    for arm_name in arms:
        rkey = f"{arm_name}_s0"
        if resume and rkey in existing:
            print(f"[algo] RESUME skip {rkey}", flush=True)
            continue

        is_hier = ARM_FAMILY[arm_name] == "hnet"
        lr = float(hnet_lr if is_hier else bpe_lr)
        jitter = 128 if is_hier else 64

        if is_hier or cpu_smoke:
            arm_steps = byte_steps
            algo_bpt = 2.0
        else:
            arm_steps, est_b = compute_exact_bpe_steps_for_target_bytes(
                train_corpus,
                bpe_tok,
                batch_size=BATCH_SIZE,
                seq_len_bpe=ALGO_BPE_SEQ_LEN,
                target_train_bytes=target_b,
                seed=0,
                salt=2,
            )
            algo_bpt = float(est_b) / float(max(1, arm_steps * BATCH_SIZE * ALGO_BPE_SEQ_LEN))
            print(
                f"[algo/{arm_name}] Matched BPE steps={arm_steps} -> est={est_b:,} B "
                f"(target={target_b:,} B, bpt={algo_bpt:.3f})",
                flush=True,
            )

        cfg = build_4arm_config(
            arm_name,
            steps=arm_steps,
            peak_lr=lr,
            precision_mode="mxfp8_hybrid",
            vocab_size_bpe=ALGO_BPE_VOCAB,
            seq_len_bpe=ALGO_BPE_SEQ_LEN,
            bpe_bpt=algo_bpt,
            rope_pos_jitter=jitter,
            name_prefix="algo",
            cpu_smoke=cpu_smoke,
        )
        b_key = "byte_batches" if cfg.is_byte_level else "bpe_batches"
        id_all = algo_suite["splits"]["id"]["all"][b_key]
        ood_all = algo_suite["splits"]["ood"]["all"][b_key]
        save_p = (ckpt_dir / f"r110_4arm_algo_{arm_name}_s0.npz") if ckpt_dir is not None else None

        rec, p_f32, _ = train_one_run(
            run_id=f"algo_{rkey}",
            arm_name=arm_name,
            cfg=cfg,
            seed=0,
            train_corpus=train_corpus,
            bpe_tok=bpe_tok,
            eval_splits={"id_full_doc": id_all, "ood_full_doc": ood_all},
            primary_val_key="id_full_doc",
            device=device,
            cpu_smoke=cpu_smoke,
            target_train_bytes=target_b,
            ckpt_path=save_p,
            sampler_salt=2,
            capture_router_on_primary=cfg.is_hierarchical,
        )

        base_model = LoopedHNetSmolModel(cfg)
        algo_eval = evaluate_algorithmic_model(
            base_model,
            p_f32,
            algo_suite,
            device=device,
            dtype=cfg.dtype,
            batch_size=int(cfg.batch_size),
        )
        rec["algorithmic_eval"] = algo_eval

        if arm_name in LOOPED_ARMS:
            r_vals = (1, 2, 4) if cpu_smoke else R_TEST_SWEEP
            r_evals: dict[str, Any] = {}
            for rv in r_vals:
                if int(rv) == int(cfg.loop_depth):
                    r_evals[f"r{rv}"] = algo_eval
                    continue
                em = base_model.build_eval_model_with_depth(int(rv), include_z_loss=False)
                r_evals[f"r{rv}"] = evaluate_algorithmic_model(
                    em,
                    p_f32,
                    algo_suite,
                    device=device,
                    dtype=em.cfg.dtype,
                    batch_size=int(em.cfg.batch_size),
                )
            rec["r_test_sweep_algo"] = r_evals

        id_m = algo_eval["splits"]["id"]["all"]
        ood_m = algo_eval["splits"]["ood"]["all"]
        ca_ood = algo_eval["splits"]["ood"]["per_task"]["carry_add"]
        vb_ood = algo_eval["splits"]["ood"]["per_task"]["var_bind"]
        print(
            f"[algo/{rkey}] ID EM={id_m['teacher_forced_exact_match']:.3f} ansBPB={id_m['answer_bpb']:.4f} | "
            f"OOD ALL EM={ood_m['teacher_forced_exact_match']:.3f} ansBPB={ood_m['answer_bpb']:.4f} | "
            f"OOD carry_add EM={ca_ood['teacher_forced_exact_match']:.3f} "
            f"var_bind EM={vb_ood['teacher_forced_exact_match']:.3f}",
            flush=True,
        )
        del p_f32
        gc.collect()

        def _upd(d: dict[str, Any], k: str = rkey, r: dict[str, Any] = rec) -> None:
            al = d.setdefault("algo", {"runs": {}, "tasks": list(ALGO_TASKS)})
            al["lrs"] = {"bpe": float(bpe_lr), "hnet": float(hnet_lr)}
            al.setdefault("runs", {})[k] = r

        locked_update_receipt(out_path, default_doc=default_doc, updater=_upd)


# ---------------------------------------------------------------------------
# Corpus Loader & Receipt Helpers
# ---------------------------------------------------------------------------


def _load_mixed_bundle(
    *,
    corpora_dir: Path,
    cpu_smoke: bool,
    domains: Sequence[str],
) -> tuple[Any, Any, dict[str, dict[str, Any]]]:
    if cpu_smoke:
        train_corpus = load_corpus_split("tiny_ci", "train")
        tiny_docs = [train_corpus.get_doc_bytes(i) for i in range(train_corpus.num_docs)]
        bpe_tok = ByteLevelBPE.train(tiny_docs, vocab_size=384, min_freq=1, metadata={"source": "tiny_ci"})
        eff_bs, eff_seq_byte, eff_seq_bpe, cap = 2, 32, 16, 256
    else:
        train_corpus = load_corpus_split("mixed", "train", corpora_dir=corpora_dir)
        bpe_tok = load_bpe_tokenizer("mixed_v8192", corpora_dir=corpora_dir)
        eff_bs, eff_seq_byte, eff_seq_bpe, cap = BATCH_SIZE, BYTE_SEQ_LEN, MIXED_BPE_SEQ_LEN, DEFAULT_MAX_EVAL_BYTES

    paired_evals: dict[str, dict[str, Any]] = {}
    for dom in domains:
        corpus_name = dom.removesuffix("_val")
        sp = (
            load_corpus_split("tiny_ci", "val")
            if cpu_smoke
            else load_corpus_split(corpus_name, "val", corpora_dir=corpora_dir)
        )
        paired_evals[dom] = build_corpus_eval_batches(
            sp,
            bpe=bpe_tok,
            batch_size=eff_bs,
            seq_len_byte=eff_seq_byte,
            seq_len_bpe=eff_seq_bpe,
            max_eval_bytes=cap,
        )
    return train_corpus, bpe_tok, paired_evals


def _default_receipt_doc(*, corpora_dir: Path, device: str, cpu_smoke: bool) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": "r110_clean_4arm_mxfp8",
        "title": "Round 110 Step 6 — Clean 2x2 Factorized MXFP8-Hybrid Isolation Campaign",
        "created_utc": _utc_now(),
        "updated_utc": _utc_now(),
        "device": device,
        "cpu_smoke": bool(cpu_smoke),
        "corpora_dir": str(corpora_dir),
        "arm_order": list(ARM_ORDER),
        "stage0a": {"runs": {}, "comparison": {}},
        "stage0b": {"runs": {}, "selected_lrs": {}},
        "mixed50m": {"runs": {}, "summary": []},
        "enwik8": {"runs": {}},
        "algo": {"runs": {}, "tasks": list(ALGO_TASKS)},
    }


def _resolve_family_lrs(
    out_path: Path, *, bpe_lr_arg: float | None, hnet_lr_arg: float | None
) -> tuple[float, float]:
    doc = load_or_init_receipt(out_path, resume=True, default_doc={})
    sel = doc.get("stage0b", {}).get("selected_lrs", {})
    bpe_lr = (
        float(bpe_lr_arg)
        if bpe_lr_arg is not None
        else float(sel.get("bpe", {}).get("peak_lr", 6e-4))
    )
    hnet_lr = (
        float(hnet_lr_arg)
        if hnet_lr_arg is not None
        else float(sel.get("hnet", {}).get("peak_lr", 6e-4))
    )
    return bpe_lr, hnet_lr


# ---------------------------------------------------------------------------
# Parallel 2-Worker Subprocess Orchestrator (Shares ONE Outer gpu-gate Hold)
# ---------------------------------------------------------------------------


def _spawn_parallel_stage_workers(
    *,
    stage: str,
    shards: Sequence[Sequence[str]],
    args: argparse.Namespace,
    bpe_lr: float | None,
    hnet_lr: float | None,
) -> None:
    script_path = str(Path(__file__).resolve())
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("SLEEK_DSL_BLOCK", "torch")

    procs: list[tuple[int, list[str], subprocess.Popen[str]]] = []
    for sid, shard_arms in enumerate(shards):
        if not shard_arms:
            continue
        cmd = [
            sys.executable,
            script_path,
            "--stage",
            stage,
            "--arms",
            ",".join(shard_arms),
            "--parallel",
            "1",
            "--device",
            str(args.device),
            "--corpora-dir",
            str(args.corpora_dir),
            "--out",
            str(args.out),
            "--probe-tokens",
            str(args.probe_tokens),
        ]
        if args.ckpt_dir is not None:
            cmd.extend(["--ckpt-dir", str(args.ckpt_dir)])
        if args.no_save_ckpts:
            cmd.append("--no-save-ckpts")
        if bpe_lr is not None:
            cmd.extend(["--bpe-lr", str(bpe_lr)])
        if hnet_lr is not None:
            cmd.extend(["--hnet-lr", str(hnet_lr)])
        if args.cpu_smoke:
            cmd.append("--cpu-smoke")
        if args.resume:
            cmd.append("--resume")
        print(f"[r110-4arm/orch/{stage}] SPAWN worker {sid}: {list(shard_arms)}", flush=True)
        procs.append((sid, list(shard_arms), subprocess.Popen(cmd, env=env)))

    failures: list[tuple[int, list[str], int]] = []
    for sid, shard_arms, proc in procs:
        rc = proc.wait()
        if rc != 0:
            failures.append((sid, shard_arms, rc))
    if failures:
        raise RuntimeError(f"Stage {stage} worker failure(s): {failures}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Round 110 Step 6: Clean 2x2 Factorized MXFP8-Hybrid Isolation Campaign."
    )
    p.add_argument(
        "--stage",
        type=str,
        choices=("stage0a", "stage0b", "mixed50m", "enwik8", "algo", "all"),
        default="all",
        help="Campaign stage to run (default: all).",
    )
    p.add_argument(
        "--arms",
        type=str,
        default=None,
        help="Optional comma-separated arm filter (for worker sharding).",
    )
    p.add_argument(
        "--parallel",
        type=int,
        default=2,
        help="Concurrent GPU workers inside one gpu-gate hold (stage0a always runs single-worker).",
    )
    p.add_argument(
        "--device",
        type=str,
        choices=("cuda", "cpu"),
        default="cuda",
    )
    p.add_argument(
        "--corpora-dir",
        type=Path,
        default=DEFAULT_CORPORA_300M_DIR,
    )
    p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
    )
    p.add_argument(
        "--ckpt-dir",
        type=Path,
        default=DEFAULT_CKPT_DIR,
    )
    p.add_argument("--no-save-ckpts", action="store_true")
    p.add_argument("--probe-tokens", type=int, default=DEFAULT_PROBE_TOKENS)
    p.add_argument("--bpe-lr", type=float, default=None, help="Override BPE family peak LR.")
    p.add_argument("--hnet-lr", type=float, default=None, help="Override H-Net family peak LR.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cpu-smoke", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cpu_smoke = bool(args.cpu_smoke)
    device = "cpu" if cpu_smoke else str(args.device)
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir: Path | None = None if (args.no_save_ckpts or cpu_smoke) else Path(args.ckpt_dir).resolve()
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    stages = (
        ("stage0a", "stage0b", "mixed50m", "enwik8", "algo")
        if args.stage == "all"
        else (str(args.stage),)
    )
    parallel = 1 if cpu_smoke else max(1, int(args.parallel))

    t_campaign = time.perf_counter()
    for st in stages:
        t_st = time.perf_counter()
        if st == "stage0a":
            run_stage0a(
                corpora_dir=Path(args.corpora_dir),
                out_path=out_path,
                device=device,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
            )
        elif st == "stage0b":
            if args.arms is not None:
                arms = [a.strip() for a in str(args.arms).split(",") if a.strip()]
                run_stage0b_worker(
                    arms=arms,
                    corpora_dir=Path(args.corpora_dir),
                    out_path=out_path,
                    device=device,
                    cpu_smoke=cpu_smoke,
                    resume=bool(args.resume),
                )
            elif parallel >= 2:
                _spawn_parallel_stage_workers(
                    stage="stage0b",
                    shards=(("bpe_smol",), ("hnet1_smol_v4",)),
                    args=args,
                    bpe_lr=None,
                    hnet_lr=None,
                )
                doc = load_or_init_receipt(out_path, resume=True, default_doc={})
                _print_stage0b_summary(doc.get("stage0b", {}))
            else:
                run_stage0b_worker(
                    arms=("bpe_smol", "hnet1_smol_v4"),
                    corpora_dir=Path(args.corpora_dir),
                    out_path=out_path,
                    device=device,
                    cpu_smoke=cpu_smoke,
                    resume=bool(args.resume),
                )
                doc = load_or_init_receipt(out_path, resume=True, default_doc={})
                _print_stage0b_summary(doc.get("stage0b", {}))
        elif st in ("mixed50m", "enwik8", "algo"):
            bpe_lr, hnet_lr = _resolve_family_lrs(
                out_path, bpe_lr_arg=args.bpe_lr, hnet_lr_arg=args.hnet_lr
            )
            print(f"[{st}] Using calibrated family LRs: BPE={bpe_lr:.1e}, H-Net={hnet_lr:.1e}", flush=True)
            if args.arms is not None:
                arms = [a.strip() for a in str(args.arms).split(",") if a.strip()]
                if st == "mixed50m":
                    run_mixed50m_worker(
                        arms=arms,
                        bpe_lr=bpe_lr,
                        hnet_lr=hnet_lr,
                        corpora_dir=Path(args.corpora_dir),
                        out_path=out_path,
                        ckpt_dir=ckpt_dir,
                        device=device,
                        cpu_smoke=cpu_smoke,
                        resume=bool(args.resume),
                        probe_tokens=int(args.probe_tokens),
                    )
                elif st == "enwik8":
                    run_enwik8_worker(
                        arms=arms,
                        bpe_lr=bpe_lr,
                        hnet_lr=hnet_lr,
                        corpora_dir=Path(args.corpora_dir),
                        out_path=out_path,
                        ckpt_dir=ckpt_dir,
                        device=device,
                        cpu_smoke=cpu_smoke,
                        resume=bool(args.resume),
                        probe_tokens=int(args.probe_tokens),
                    )
                else:
                    run_algo_worker(
                        arms=arms,
                        bpe_lr=bpe_lr,
                        hnet_lr=hnet_lr,
                        corpora_dir=Path(args.corpora_dir),
                        out_path=out_path,
                        ckpt_dir=ckpt_dir,
                        device=device,
                        cpu_smoke=cpu_smoke,
                        resume=bool(args.resume),
                    )
            elif parallel >= 2:
                _spawn_parallel_stage_workers(
                    stage=st,
                    shards=TWO_WORKER_ARM_SHARDS,
                    args=args,
                    bpe_lr=bpe_lr,
                    hnet_lr=hnet_lr,
                )
            else:
                if st == "mixed50m":
                    run_mixed50m_worker(
                        arms=ARM_ORDER,
                        bpe_lr=bpe_lr,
                        hnet_lr=hnet_lr,
                        corpora_dir=Path(args.corpora_dir),
                        out_path=out_path,
                        ckpt_dir=ckpt_dir,
                        device=device,
                        cpu_smoke=cpu_smoke,
                        resume=bool(args.resume),
                        probe_tokens=int(args.probe_tokens),
                    )
                elif st == "enwik8":
                    run_enwik8_worker(
                        arms=ARM_ORDER,
                        bpe_lr=bpe_lr,
                        hnet_lr=hnet_lr,
                        corpora_dir=Path(args.corpora_dir),
                        out_path=out_path,
                        ckpt_dir=ckpt_dir,
                        device=device,
                        cpu_smoke=cpu_smoke,
                        resume=bool(args.resume),
                        probe_tokens=int(args.probe_tokens),
                    )
                else:
                    run_algo_worker(
                        arms=ARM_ORDER,
                        bpe_lr=bpe_lr,
                        hnet_lr=hnet_lr,
                        corpora_dir=Path(args.corpora_dir),
                        out_path=out_path,
                        ckpt_dir=ckpt_dir,
                        device=device,
                        cpu_smoke=cpu_smoke,
                        resume=bool(args.resume),
                    )
        print(f"=== Stage {st} COMPLETE in {time.perf_counter() - t_st:.1f}s ===", flush=True)

    print(f"=== Campaign stage(s) {stages} DONE in {time.perf_counter() - t_campaign:.1f}s | {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
