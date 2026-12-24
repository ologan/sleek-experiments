# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Round 110 Follow-Up: Can Stabilized 1-Stage / 2-Stage H-Net Beat BPE on mixed50m?

Directly investigates Step 6's mixed50m gap (``bpe_smol`` 1.6899 BPB at peak_lr=6e-4 vs
``hnet1_smol_v4`` 1.8426 BPB forced to peak_lr=3e-4 because lr=6e-4 exploded core_l0_rms
to 38.97 without GPT-2/Mamba-2 ``1 / sqrt(2 * total_depth)`` residual output-projection
init scaling, and before testing 2-stage fixed Cartesia ``hnet2_smol_v4`` or gentler
compression ``N=3.5``).

Stages (saved incrementally & atomically to ``results/r110_hnet_vs_bpe_followup.json``):
  1. ``preflight``: 300-step MXFP8-Hybrid stability & LR preflight testing:
       - ``hnet1_v4_resinit`` (N=4.0, lr_mult=2.0) at peak_lr in {6e-4, 9e-4}
       - ``hnet1_v4_resinit_lrm1`` (N=4.0, lr_mult=1.0) at peak_lr in {6e-4, 9e-4}
       - ``hnet1_v4_n35_resinit`` (N=3.5, M=448, lr_mult=2.0) at peak_lr=6e-4
       - ``hnet2_v4_n2x2_resinit`` (2-stage d=256->384->512, N=[2.0,2.0]=4.0) at peak_lr in {3e-4, 6e-4}
       - ``hnet2_v4_n25x25_resinit`` (2-stage d=256->384->512, N=[2.5,2.5]=6.25) at peak_lr in {3e-4, 6e-4}
       - ``hnet2_v4_m4m1_resinit`` (2-stage d=256->256->512, enc=4/1, N=[2.5,2.5]=6.25) at peak_lr=6e-4
     Reports ``val_bpb``, ``core_l0_rms``, ``core_l_last_rms``, ``rms_z_mod``, ``rms_res``,
     ``delta_mean_core_bpb``, ``W_res_sv0``, ``F``, ``ovf``, ``strict_graph_parity``.
  2. ``mixed50m``: Exact matched 50M-byte (6,000 byte steps = 49,152,000 B) runs on the exact
     Step 6 mixed corpus, sampler seed, paired 1 MiB eval splits (``mixed_val``, ``fineweb_val``,
     ``nemotron_code_val``, ``enwik8_val``) + zero-shot ``enwik8_test``, learning curves,
     grad-norm trajectories, router probes (s0 & s1), and core ablation probes.
  3. ``enwik8``: Optional dedicated canonical ``enwik8`` 24.5M-byte (3,000 byte steps) run on
     selected arm(s) matching Step 6's ``enwik8`` test protocol (``enwik8_val`` + 5 MiB ``enwik8_test``).

Hard invariants:
  - 100% PyTorch-free (zero ``torch`` imports), zero private ``sleek._*`` imports.
  - Background ``BatchPrefetcher``, ``Trainer.reset_weights`` reuse across LRs, 2 concurrent
    workers sharing ONE outer ``gpu_gate.py`` hold.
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
config_to_init_dict = _re.config_to_init_dict
load_or_init_receipt = _re.load_or_init_receipt
locked_update_receipt = _re.locked_update_receipt
make_v3_trainer = _re.make_v3_trainer
params_to_f32_numpy = _re.params_to_f32_numpy
release_resource = _re.release_resource
save_params_npz = _re.save_params_npz

# ---------------------------------------------------------------------------
# Constants (Exact Parity with run_r110_clean_4arm_mxfp8.py!)
# ---------------------------------------------------------------------------

DEFAULT_OUT_PATH: Path = _THIS_DIR / "results" / "r110_hnet_vs_bpe_followup.json"
DEFAULT_CKPT_DIR: Path = Path("/data/agent/sleek/dl/r110_followup_checkpoints")

BATCH_SIZE: int = 8
BYTE_SEQ_LEN: int = 1024
MIXED_BPE_SEQ_LEN: int = 320
ENWIK8_BPE_SEQ_LEN: int = 352

PREFLIGHT_STEPS: int = 300
MIXED50M_BYTE_STEPS: int = 6000
MIXED50M_TARGET_BYTES: int = MIXED50M_BYTE_STEPS * BATCH_SIZE * BYTE_SEQ_LEN  # 49,152,000 B
MIXED50M_CURVE_BYTES: tuple[int, ...] = (10_000_000, 20_000_000, 30_000_000, 40_000_000)
MIXED50M_GRAD_STEPS: tuple[int, ...] = (0, 200, 1000, 3000, 5999)

ENWIK8_BYTE_STEPS: int = 3000
ENWIK8_TARGET_BYTES: int = ENWIK8_BYTE_STEPS * BATCH_SIZE * BYTE_SEQ_LEN  # 24,576,000 B

MIXED_EVAL_DOMAINS: tuple[str, ...] = ("mixed_val", "fineweb_val", "nemotron_code_val", "enwik8_val")
CORE_PROBE_DOMAINS: tuple[str, ...] = ("mixed_val", "nemotron_code_val")
DEFAULT_MAX_EVAL_BYTES: int = 1_048_576  # 1 MiB paired eval spans (exact Step 6)
DEFAULT_PROBE_TOKENS: int = 4096

# Reference Step 6 results (from results/r110_clean_4arm_mxfp8.json) for instant delta tables
STEP6_REF: dict[str, dict[str, Any]] = {
    "bpe_smol_mixed50m_mean": {
        "peak_lr": 6e-4,
        "unique_params": 30_947_328,
        "mixed_val": 1.6899,
        "fineweb_val": 1.9243,
        "nemotron_code_val": 1.1588,
        "enwik8_val": 1.8528,
        "enwik8_test_dedicated": 1.9490,
    },
    "bpe_smol_mixed50m_s0": {
        "peak_lr": 6e-4,
        "unique_params": 30_947_328,
        "mixed_val": 1.6712,
        "fineweb_val": 1.9069,
        "nemotron_code_val": 1.1444,
        "enwik8_val": 1.8281,
    },
    "hnet1_smol_v4_mixed50m_mean": {
        "peak_lr": 3e-4,
        "unique_params": 30_271_424,
        "mixed_val": 1.8426,
        "fineweb_val": 2.0461,
        "nemotron_code_val": 1.3809,
        "enwik8_val": 1.9980,
        "enwik8_test_dedicated": 1.9285,
    },
    "hnet1_smol_v4_mixed50m_s0": {
        "peak_lr": 3e-4,
        "unique_params": 30_271_424,
        "mixed_val": 1.8378,
        "fineweb_val": 2.0427,
        "nemotron_code_val": 1.3712,
        "enwik8_val": 1.9909,
    },
}

_CARTESIA_STAGE_V4: dict[str, Any] = {
    "use_dechunk_norm": False,
    "use_rmsnorm_gated": True,
    "add_encoder_final_norm": True,
    "residual_proj_init": "zero",
    "residual_proj_dtype": "float32",
    "use_pad_dimension": True,
    "ratio_loss_weight": 0.03,
    "d_state": 16,
    "d_conv": 4,
    "expand": 2,
    "ngroups": 1,
    "chunk_size": 32,
}


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sampler_seed(seed: int, *, salt: int = 0) -> int:
    return 104 + int(seed) * 1009 + int(salt) * 7919


# ---------------------------------------------------------------------------
# Arm Registry (1-Stage & 2-Stage Fixed Cartesia v4 + Residual Init Scaling)
# ---------------------------------------------------------------------------


def build_followup_config(
    arm_id: str,
    *,
    steps: int,
    peak_lr: float,
    name_prefix: str = "r110_fu",
    cpu_smoke: bool = False,
) -> LoopedHNetConfig:
    """Build exact matched ``LoopedHNetConfig`` for a follow-up arm."""
    eff_steps = max(2, int(steps))
    warmup = 1 if cpu_smoke else min(150, max(1, eff_steps // 10))
    eff_dt = "float32" if cpu_smoke else "bfloat16"
    bs = 2 if cpu_smoke else BATCH_SIZE
    seq_len = 32 if cpu_smoke else BYTE_SEQ_LEN

    common: dict[str, Any] = {
        "name": f"{name_prefix}_{arm_id}",
        "batch_size": bs,
        "micro_steps": 1,
        "dtype": eff_dt,
        "precision_mode": ("bf16" if cpu_smoke else "mxfp8_hybrid"),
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
        "vocab_size": 256,
        "seq_len": seq_len,
        "num_prelude_layers": 0,
        "num_coda_layers": 0,
        "injection_mode": "none",
        "keep_residual_2d": True,
        "split_dt_proj": True,
        "reset_ssd_on_doc": True,
        "core_norm_after_slice": True,
        "fix_core_final_norm_lr": True,
        "main_lr_multiplier": 1.0,
        "core_lr_scale": 1.0,
        "m_cap_ratio": 1.5,
        "residual_init_scale": True,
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

    # Optional suffix flags parsed from right to left:
    #   '_cls15'  -> core_lr_scale=1.5
    #   '_bsd25'  -> byte_skip_dropout_prob=0.25
    #   '_rpls02' -> residual_proj_lr_scale=0.2
    #   '_sand'   -> use_sandwich_norm=True
    base_arm_id = arm_id
    cls_val = 1.0
    bsd_prob = 0.0
    rpls = 1.0
    use_sand = False
    if base_arm_id.endswith("_cls15"):
        cls_val = 1.5
        base_arm_id = base_arm_id[:-6]
    if base_arm_id.endswith("_bsd25"):
        bsd_prob = 0.25
        base_arm_id = base_arm_id[:-6]
    if base_arm_id.endswith("_rpls02"):
        rpls = 0.2
        base_arm_id = base_arm_id[:-7]
    if base_arm_id.endswith("_sand"):
        use_sand = True
        base_arm_id = base_arm_id[:-5]
    common["core_lr_scale"] = cls_val
    common["use_sandwich_norm"] = use_sand
    common["residual_proj_lr_scale"] = rpls
    common["byte_skip_dropout_prob"] = bsd_prob

    # ---- 1-Stage H-Net Arms (~30.27M params, matching Step 6 bpe_smol 30.95M & hnet1_v4 30.27M) ----
    if base_arm_id in (
        "hnet1_v4_n4_resinit",
        "hnet1_v4_n4_resinit_lrm1",
        "hnet1_v4_n4_resinit_lrm15",
        "hnet1_v4_n35_resinit",
        "hnet1_v4_n35_resinit_lrm1",
        "hnet1_v4_n30_resinit_lrm1",
        "hnet1_v4_n6_resinit",
        "hnet1_v4_n6_resinit_lrm1",
        "hnet1_v4_n4_noresinit",
    ):
        base = get_preset("hnet1_smol", "tiny_ci" if cpu_smoke else "rtx_20m", budget="iso_flop")
        if "_n35_" in base_arm_id:
            n_val, m_cap = 3.5, 448
        elif "_n30_" in base_arm_id:
            n_val, m_cap = 3.0, 512
        elif "_n6_" in base_arm_id:
            n_val, m_cap = 6.0, 256
        else:
            n_val, m_cap = 4.0, 384

        if base_arm_id.endswith("_lrm1"):
            lr_m = 1.0
        elif base_arm_id.endswith("_lrm15"):
            lr_m = 1.5
        else:
            lr_m = 2.0

        res_scale = not base_arm_id.endswith("_noresinit")

        if cpu_smoke:
            st0 = replace(
                base.stages[0],
                target_ratio=n_val,
                max_chunks=16,
                lr_multiplier=lr_m,
                use_dechunk_norm=False,
                use_rmsnorm_gated=True,
                add_encoder_final_norm=True,
                residual_proj_init="zero",
                residual_proj_dtype="float32",
                use_pad_dimension=True,
                ratio_loss_weight=0.03,
            )
        else:
            st0 = StageSpec(
                stage_idx=0,
                d_model=256,
                d_next=512,
                num_encoder_layers=4,
                num_decoder_layers=4,
                target_ratio=n_val,
                max_chunks=m_cap,
                lr_multiplier=lr_m,
                headdim=64,
                **_CARTESIA_STAGE_V4,
            )

        cfg = base.with_overrides(
            **{**common, "residual_init_scale": res_scale},
            num_core_layers=(4 if cpu_smoke else 12),
            loop_depth=1,
            depth_mode="fixed",
            stages=(st0,),
        )

    # ---- 2-Stage H-Net Arms (~30.91M params, iso-param & iso-FLOP vs Step 6 bpe_smol 30.95M) ----
    elif base_arm_id in (
        "hnet2_v4_n2x2_resinit",
        "hnet2_v4_n2x2_resinit_lrm1",
        "hnet2_v4_n25x25_resinit",
        "hnet2_v4_n25x25_resinit_lrm1",
        "hnet2_v4_m4m1_n2x2_resinit",
        "hnet2_v4_m4m1_n2x2_resinit_lrm1",
        "hnet2_v4_m4m1_n25x25_resinit",
        "hnet2_v4_m4m1_n25x25_resinit_lrm1",
        "looped_hnet2_v4_n2x2_resinit",
    ):
        is_loop = base_arm_id.startswith("looped_")
        variant = "looped_hnet2_smol" if is_loop else "hnet2_smol"
        base = get_preset(variant, "tiny_ci" if cpu_smoke else "rtx_20m", budget="iso_flop")

        is_m4m1 = "_m4m1_" in base_arm_id
        is_n25 = "_n25x25_" in base_arm_id
        is_lrm1 = base_arm_id.endswith("_lrm1")

        n0, m0, n1, m1 = (2.5, 576, 2.5, 256) if is_n25 else (2.0, 640, 2.0, 384)
        lrm0, lrm1 = (1.0, 1.0) if is_lrm1 else (2.0, 1.5)

        if cpu_smoke:
            st0 = replace(
                base.stages[0],
                target_ratio=n0,
                max_chunks=16,
                lr_multiplier=lrm0,
                use_dechunk_norm=False,
                use_rmsnorm_gated=True,
                add_encoder_final_norm=True,
                residual_proj_init="zero",
                residual_proj_dtype="float32",
                use_pad_dimension=True,
                ratio_loss_weight=0.03,
            )
            st1 = replace(
                base.stages[1],
                target_ratio=n1,
                max_chunks=8,
                lr_multiplier=lrm1,
                use_dechunk_norm=False,
                use_rmsnorm_gated=True,
                add_encoder_final_norm=True,
                residual_proj_init="zero",
                residual_proj_dtype="float32",
                use_pad_dimension=True,
                ratio_loss_weight=0.03,
            )
        elif is_m4m1:
            # Stage 0: m4/m4 d=256 -> Stage 1: m1/m1 d=256 -> Core d=512 (31.28M params)
            st0 = StageSpec(
                stage_idx=0,
                d_model=256,
                d_next=256,
                num_encoder_layers=4,
                num_decoder_layers=4,
                target_ratio=n0,
                max_chunks=m0,
                lr_multiplier=lrm0,
                headdim=64,
                **_CARTESIA_STAGE_V4,
            )
            st1 = StageSpec(
                stage_idx=1,
                d_model=256,
                d_next=512,
                num_encoder_layers=1,
                num_decoder_layers=1,
                target_ratio=n1,
                max_chunks=m1,
                lr_multiplier=lrm1,
                headdim=64,
                **_CARTESIA_STAGE_V4,
            )
        else:
            # Stage 0: m2/m2 d=256 -> Stage 1: m1/m1 d=384 (headdim=32 TMA %32!) -> Core d=512 (30.91M params!)
            st0 = StageSpec(
                stage_idx=0,
                d_model=256,
                d_next=384,
                num_encoder_layers=2,
                num_decoder_layers=2,
                target_ratio=n0,
                max_chunks=m0,
                lr_multiplier=lrm0,
                headdim=64,
                **_CARTESIA_STAGE_V4,
            )
            st1 = StageSpec(
                stage_idx=1,
                d_model=384,
                d_next=512,
                num_encoder_layers=1,
                num_decoder_layers=1,
                target_ratio=n1,
                max_chunks=m1,
                lr_multiplier=lrm1,
                headdim=32,
                **_CARTESIA_STAGE_V4,
            )

        cfg = base.with_overrides(
            **common,
            num_core_layers=(2 if (cpu_smoke and is_loop) else (4 if is_loop else (4 if cpu_smoke else 12))),
            loop_depth=(2 if (cpu_smoke and is_loop) else (3 if is_loop else 1)),
            depth_mode=("random_depth" if is_loop else "fixed"),
            random_depth_min=1,
            random_depth_max=(2 if (cpu_smoke and is_loop) else (3 if is_loop else None)),
            stages=(st0, st1),
        )
    else:
        raise ValueError(f"Unknown follow-up arm_id: {arm_id!r}")

    if not cpu_smoke:
        ok_align, issues = cfg.check_blackwell_alignment()
        if not ok_align:
            raise RuntimeError(f"Arm {arm_id} failed Blackwell alignment: {issues}")
    return cfg


# ---------------------------------------------------------------------------
# Evaluation Helper (Captures BOTH s0_router AND s1_router for 2-stage!)
# ---------------------------------------------------------------------------


def evaluate_split_multi_stage(
    eval_fn: Any,
    model: Any,
    packed_batches: Sequence[Any],
    *,
    use_embedding_segments: bool,
    capture_router_arrays: bool = False,
    capture_sample0_snippet: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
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
    for s_tag in ("s0", "s1"):
        if s_tag in health["stages"]:
            st = health["stages"][s_tag]
            eval_dict[f"{s_tag}_router"] = {
                "boundary_rate_F": float(st["boundary_rate_F"]),
                "mean_p_eff": float(st["mean_p_eff"]),
                "p_eff_std": float(st["p_eff_std"]),
                "overflow_frac_nonempty": float(st["overflow_frac_nonempty"]),
                "overflow_frac_full_rows": st["overflow_frac_full_rows"],
                "mean_chunk_count": float(st["mean_chunk_count"]),
                "empirical_compression": float(st["empirical_compression"]),
                "m_cap": int(st["m_cap"]),
                "n_nonempty_rows": int(st["n_nonempty_rows"]),
                "n_full_rows": int(st["n_full_rows"]),
                "collapsed": bool(st["collapsed"]),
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


def _extract_grad_snapshot(trainer: Any, step_idx: int) -> dict[str, Any]:
    if trainer.is_gpu:
        sleek.cuda.synchronize()
        g_raw = compute_component_grad_norms(trainer.runner.grads())
    else:
        g_raw = compute_component_grad_norms({})
    l2_pct = {k: float(v) for k, v in g_raw["l2_ratio_pct"].items()}
    out: dict[str, Any] = {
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
    if "s1_pct" in g_raw:
        out["s1_pct"] = float(g_raw["s1_pct"])
    return out


# ---------------------------------------------------------------------------
# Reusable Core Training Runner
# ---------------------------------------------------------------------------


def train_followup_run(
    *,
    run_id: str,
    arm_id: str,
    cfg: LoopedHNetConfig,
    seed: int,
    train_corpus: Any,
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
    total_t0 = time.perf_counter()
    assert_strictly_causal_v3_config(cfg, run_model_probe=False)

    n_steps = int(cfg.total_steps)
    use_emb_seg = device == "cuda"
    model = LoopedHNetSmolModel(cfg)
    unique_params = int(cfg.parameter_count())

    grad_steps_set = (
        {0, max(0, n_steps - 1)}
        if (cpu_smoke and grad_norm_steps)
        else ({s for s in grad_norm_steps if 0 <= s < n_steps} | ({n_steps - 1} if grad_norm_steps else set()))
    )

    print(
        f"[r110-fu/{run_id}] START | arm={arm_id} variant={cfg.variant} stages={cfg.num_stages} "
        f"resinit={cfg.residual_init_scale} (depth={cfg.total_residual_depth}, mult={cfg.residual_init_multiplier:.4f}) "
        f"lr={cfg.peak_lr:.1e} lrm={[st.lr_multiplier for st in cfg.stages]} "
        f"N={[st.target_ratio for st in cfg.stages]} params={unique_params:,} steps={n_steps}",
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
            name=f"r110_fu_{run_id}",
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
            bpe=None,
            seed=_sampler_seed(seed, salt=sampler_salt),
            shuffle_docs=True,
        )
        depth_rng = (
            np.random.default_rng(7001 + int(seed) * 97 + int(sampler_salt) * 31)
            if (cfg.depth_mode == "random_depth" and int(cfg.loop_depth) >= 2)
            else None
        )
        byte_skip_rng = (
            np.random.default_rng(13001 + int(seed) * 173 + int(sampler_salt) * 67)
            if float(cfg.byte_skip_dropout_prob) > 0.0
            else None
        )

        if verify_graph_parity_strict and trainer.is_gpu:
            chk_sampler = PackedBatchSampler(
                train_corpus,
                batch_size=int(cfg.batch_size),
                seq_len=int(cfg.seq_len),
                bpe=None,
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
                jitter_rng=None,
                depth_rng=depth_rng,
                byte_skip_rng=byte_skip_rng,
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
                        depth_rng=depth_rng,
                        byte_skip_rng=byte_skip_rng,
                        training=True,
                    )

                if device == "cuda" and step_idx == steady_start:
                    sleek.cuda.synchronize()
                    t_steady_0 = time.perf_counter()

                want_grad = (step_idx in grad_steps_set) and trainer.is_gpu
                want_print = (not cpu_smoke) and (step_idx in (0, 150, 299, 1000, 2000, 3000, 4500, n_steps - 1))
                need_log = bool(
                    want_grad or want_print or cpu_smoke or step_idx in (0, n_steps - 1) or (step_idx % 50 == 0)
                )
                t_s0 = time.perf_counter()
                loss_opt = trainer.step(batch_np, return_loss=need_log)
                train_wall_s += time.perf_counter() - t_s0
                total_train_bytes += int(packed.n_raw_bytes)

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
                    snap = _extract_grad_snapshot(trainer, step_idx)
                    grad_norm_trajectory.append(snap)
                    s1_s = f" s1={snap['s1_pct']:4.1f}%" if "s1_pct" in snap else ""
                    print(
                        f"  [{run_id}] step={step_idx:4d}/{n_steps} loss={loss_val:.4f} "
                        f"bytes={total_train_bytes:,} core_E={snap['core_pct']:5.2f}% "
                        f"enc={snap['s0_enc_pct']:4.1f}% dec={snap['s0_dec_pct']:4.1f}%{s1_s}",
                        flush=True,
                    )
                elif want_print:
                    assert loss_val is not None
                    print(
                        f"  [{run_id}] step={step_idx:4d}/{n_steps} loss={loss_val:.4f} bytes={total_train_bytes:,}",
                        flush=True,
                    )

                if next_ms_idx < len(milestones) and total_train_bytes >= milestones[next_ms_idx] and step_idx < n_steps - 1:
                    target_ms = milestones[next_ms_idx]
                    while next_ms_idx < len(milestones) and total_train_bytes >= milestones[next_ms_idx]:
                        target_ms = milestones[next_ms_idx]
                        next_ms_idx += 1
                    t_me = time.perf_counter()
                    ev_m, _, _ = evaluate_split_multi_stage(
                        _eval_fn,
                        model,
                        primary_batches,
                        use_embedding_segments=use_emb_seg,
                    )
                    me_dt = time.perf_counter() - t_me
                    mid_eval_wall_s += me_dt
                    pt: dict[str, Any] = {
                        "target_bytes": int(target_ms),
                        "bytes_seen": int(total_train_bytes),
                        "step": int(step_idx + 1),
                        "val_bpb": ev_m["bpb"],
                        "ratio_loss": ev_m.get("ratio_loss", 0.0),
                    }
                    for stag in ("s0", "s1"):
                        if f"{stag}_router" in ev_m:
                            pt[f"{stag}_F"] = ev_m[f"{stag}_router"]["boundary_rate_F"]
                            pt[f"{stag}_ovf"] = ev_m[f"{stag}_router"]["overflow_frac_nonempty"]
                    val_curve.append(pt)
                    bpb_s = f"{ev_m['bpb']:.4f}" if isinstance(ev_m["bpb"], (int, float)) else "nan"
                    print(
                        f"  [{run_id}] CURVE @{total_train_bytes / 1e6:5.2f}MB (step {step_idx + 1}): "
                        f"{primary_val_key}={bpb_s} ({me_dt:.1f}s)",
                        flush=True,
                    )
        finally:
            if prefetcher is not None:
                prefetcher.close()

        if device == "cuda":
            t_sync = time.perf_counter()
            sleek.cuda.synchronize()
            train_wall_s += time.perf_counter() - t_sync
            if n_steps > steady_start:
                steady_wall_s = (time.perf_counter() - t_steady_0) - mid_eval_wall_s
                steady_steps = n_steps - steady_start
        else:
            steady_wall_s = train_wall_s
            steady_steps = n_steps

        eval_t0 = time.perf_counter()
        for dom, batches in eval_splits.items():
            b_list = list(batches[:2] if cpu_smoke else batches)
            ev_d, r_probe, snip = evaluate_split_multi_stage(
                _eval_fn,
                model,
                b_list,
                use_embedding_segments=use_emb_seg,
                capture_router_arrays=(capture_router_on_primary and dom == primary_val_key),
                capture_sample0_snippet=(capture_code_snippet_key is not None and dom == capture_code_snippet_key),
            )
            eval_results[dom] = ev_d
            if dom == primary_val_key and r_probe is not None:
                router_semantic_probe = r_probe
            if capture_code_snippet_key is not None and dom == capture_code_snippet_key and snip is not None:
                sample_segmented_code = snip

        if router_semantic_probe is not None and sample_segmented_code is not None:
            router_semantic_probe["sample_segmented_code"] = sample_segmented_code

        if primary_val_key in eval_results:
            ev_fin = eval_results[primary_val_key]
            fin_pt: dict[str, Any] = {
                "target_bytes": int(target_train_bytes or total_train_bytes),
                "bytes_seen": int(total_train_bytes),
                "step": int(n_steps),
                "val_bpb": ev_fin["bpb"],
                "ratio_loss": ev_fin.get("ratio_loss", 0.0),
            }
            for stag in ("s0", "s1"):
                if f"{stag}_router" in ev_fin:
                    fin_pt[f"{stag}_F"] = ev_fin[f"{stag}_router"]["boundary_rate_F"]
                    fin_pt[f"{stag}_ovf"] = ev_fin[f"{stag}_router"]["overflow_frac_nonempty"]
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
                    "arm_id": arm_id,
                    "round": 110,
                    "stage": "hnet_vs_bpe_followup",
                    "seed": int(seed),
                    "steps": n_steps,
                    "peak_lr": float(cfg.peak_lr),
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
        "arm_id": arm_id,
        "variant": cfg.variant,
        "num_stages": int(cfg.num_stages),
        "residual_init_scale": bool(cfg.residual_init_scale),
        "total_residual_depth": int(cfg.total_residual_depth),
        "residual_init_multiplier": round(float(cfg.residual_init_multiplier), 6),
        "stage_target_ratios": [float(st.target_ratio) for st in cfg.stages],
        "stage_lr_multipliers": [float(st.lr_multiplier) for st in cfg.stages],
        "total_target_compression": round(float(cfg.total_target_compression), 4),
        "precision_mode": str(cfg.precision_mode),
        "peak_lr": float(cfg.peak_lr),
        "seed": int(seed),
        "unique_params": unique_params,
        "param_breakdown": cfg.param_count_breakdown(),
        "theo_mflops_per_byte": round(float(cfg.flops_per_byte()["mflops_per_byte"]), 3),
        "actual_mflops_per_byte": round(float(cfg.actual_gpu_flops_per_byte()["mflops_per_byte"]), 3),
        "steps": int(n_steps),
        "total_train_bytes": int(total_train_bytes),
        "target_train_bytes": int(target_train_bytes if target_train_bytes is not None else total_train_bytes),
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
        f"[r110-fu/{run_id}] DONE | {primary_val_key}={pv_s} ms/step={steady_ms_per_step:.2f} "
        f"slab={slab_peak_mib:.1f}MiB NaNs={nan_count} train={train_wall_s:.1f}s total={total_wall_s:.1f}s",
        flush=True,
    )
    return record, final_params_f32, trainer_out


# ---------------------------------------------------------------------------
# Corpus Loader & Default Receipt
# ---------------------------------------------------------------------------


def _load_mixed_eval_bundle(
    *,
    corpora_dir: Path,
    cpu_smoke: bool,
    domains: Sequence[str],
    include_enwik8_test: bool = False,
) -> tuple[Any, dict[str, Sequence[Any]]]:
    if cpu_smoke:
        train_corpus = load_corpus_split("tiny_ci", "train")
        tiny_docs = [train_corpus.get_doc_bytes(i) for i in range(train_corpus.num_docs)]
        bpe_tok = ByteLevelBPE.train(tiny_docs, vocab_size=384, min_freq=1, metadata={"source": "tiny_ci"})
        eff_bs, eff_seq_byte, eff_seq_bpe, cap = 2, 32, 16, 256
    else:
        train_corpus = load_corpus_split("mixed", "train", corpora_dir=corpora_dir)
        bpe_tok = load_bpe_tokenizer("mixed_v8192", corpora_dir=corpora_dir)
        eff_bs, eff_seq_byte, eff_seq_bpe, cap = BATCH_SIZE, BYTE_SEQ_LEN, MIXED_BPE_SEQ_LEN, DEFAULT_MAX_EVAL_BYTES

    eval_batches: dict[str, Sequence[Any]] = {}
    for dom in domains:
        corpus_name = dom.removesuffix("_val")
        sp = (
            load_corpus_split("tiny_ci", "val")
            if cpu_smoke
            else load_corpus_split(corpus_name, "val", corpora_dir=corpora_dir)
        )
        paired = build_corpus_eval_batches(
            sp,
            bpe=bpe_tok,
            batch_size=eff_bs,
            seq_len_byte=eff_seq_byte,
            seq_len_bpe=eff_seq_bpe,
            max_eval_bytes=cap,
        )
        eval_batches[dom] = paired["byte_batches"]

    if include_enwik8_test:
        if cpu_smoke:
            sp_t = load_corpus_split("tiny_ci", "val")
            ew_bpe = bpe_tok
            ew_seq_bpe = eff_seq_bpe
            ew_cap = cap
        else:
            sp_t = load_corpus_split("enwik8", "test", corpora_dir=corpora_dir)
            ew_bpe = load_bpe_tokenizer("enwik8_v4096", corpora_dir=corpora_dir)
            ew_seq_bpe = ENWIK8_BPE_SEQ_LEN
            ew_cap = None  # full canonical 5.0M test
        paired_t = build_corpus_eval_batches(
            sp_t,
            bpe=ew_bpe,
            batch_size=eff_bs,
            seq_len_byte=eff_seq_byte,
            seq_len_bpe=ew_seq_bpe,
            max_eval_bytes=ew_cap,
        )
        eval_batches["enwik8_test"] = paired_t["byte_batches"]

    return train_corpus, eval_batches


def _default_receipt(*, corpora_dir: Path, device: str, cpu_smoke: bool) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": "r110_hnet_vs_bpe_followup",
        "title": "Round 110 Follow-Up — Residual Init Scaling, Compression Ratio & 2-Stage H-Net vs BPE",
        "created_utc": _utc_now(),
        "updated_utc": _utc_now(),
        "device": device,
        "cpu_smoke": bool(cpu_smoke),
        "corpora_dir": str(corpora_dir),
        "step6_reference": STEP6_REF,
        "preflight": {"runs": {}},
        "mixed50m": {"runs": {}},
        "enwik8": {"runs": {}},
    }


def _lr_tag(lr: float) -> str:
    s = f"{float(lr):.1e}"
    mant, exp = s.split("e")
    if mant.endswith(".0"):
        mant = mant[:-2]
    else:
        mant = mant.replace(".", "p")
    exp_i = int(exp)
    return f"{mant}e{exp_i}"


def _parse_arm_spec(spec: str) -> tuple[str, float]:
    """Parse ``arm_id@lr`` (e.g., ``hnet1_v4_n4_resinit@6e-4``)."""
    if "@" not in spec:
        raise ValueError(f"Expected arm spec 'arm_id@lr', got {spec!r}")
    arm_id, lr_s = spec.split("@", 1)
    return arm_id.strip(), float(lr_s.strip())


# ---------------------------------------------------------------------------
# Stage 1: 300-Step Stability & LR Preflight
# ---------------------------------------------------------------------------

DEFAULT_PREFLIGHT_SHARDS: tuple[tuple[str, ...], tuple[str, ...]] = (
    # Worker 0: 1-stage H-Net (lr_mult=2.0 vs 1.0, lr=6e-4 vs 9e-4, N=4.0 vs N=3.5)
    (
        "hnet1_v4_n4_resinit@6e-4",
        "hnet1_v4_n4_resinit@9e-4",
        "hnet1_v4_n4_resinit_lrm1@6e-4",
        "hnet1_v4_n4_resinit_lrm1@9e-4",
        "hnet1_v4_n35_resinit@6e-4",
    ),
    # Worker 1: 2-stage H-Net (N=2x2 & N=2.5x2.5, d=256->384->512 & m4/m1, lr=3e-4 & 6e-4)
    (
        "hnet2_v4_n2x2_resinit@3e-4",
        "hnet2_v4_n2x2_resinit@6e-4",
        "hnet2_v4_n25x25_resinit@3e-4",
        "hnet2_v4_n25x25_resinit@6e-4",
        "hnet2_v4_n2x2_resinit_lrm1@6e-4",
    ),
)


def run_preflight_worker(
    *,
    specs: Sequence[str],
    steps: int,
    corpora_dir: Path,
    out_path: Path,
    device: str,
    cpu_smoke: bool,
    resume: bool,
) -> None:
    default_doc = _default_receipt(corpora_dir=corpora_dir, device=device, cpu_smoke=cpu_smoke)
    existing = load_or_init_receipt(out_path, resume=resume, default_doc=default_doc).get("preflight", {}).get("runs", {})

    train_corpus, eval_batches = _load_mixed_eval_bundle(
        corpora_dir=corpora_dir, cpu_smoke=cpu_smoke, domains=("mixed_val",), include_enwik8_test=False
    )
    eff_steps = 4 if cpu_smoke else int(steps)
    target_b = eff_steps * (2 if cpu_smoke else BATCH_SIZE) * (32 if cpu_smoke else BYTE_SEQ_LEN)

    # Group consecutive specs by arm_id to reuse ONE Trainer graph across LRs!
    parsed = [_parse_arm_spec(s) for s in specs]
    groups: list[tuple[str, list[float]]] = []
    for arm_id, lr in parsed:
        rkey = f"{arm_id}_lr{_lr_tag(lr)}"
        if resume and rkey in existing:
            print(f"[preflight] RESUME skip {rkey}", flush=True)
            continue
        if groups and groups[-1][0] == arm_id:
            groups[-1][1].append(lr)
        else:
            groups.append((arm_id, [lr]))

    for arm_id, lrs in groups:
        staged: list[tuple[str, LoopedHNetConfig, dict[str, Any], dict[str, np.ndarray]]] = []
        trainer_cache: Any = None
        try:
            for idx, lr in enumerate(lrs):
                rkey = f"{arm_id}_lr{_lr_tag(lr)}"
                cfg = build_followup_config(
                    arm_id,
                    steps=eff_steps,
                    peak_lr=lr,
                    name_prefix=f"pre_{_lr_tag(lr)}",
                    cpu_smoke=cpu_smoke,
                )
                keep_open = idx + 1 < len(lrs)
                # Verify strict CUDAGraph parity on the first LR of each 2-stage arm!
                do_parity = (idx == 0) and (cfg.num_stages >= 2) and (device == "cuda") and (not cpu_smoke)
                rec, p_f32, trainer_cache = train_followup_run(
                    run_id=f"pre_{rkey}",
                    arm_id=arm_id,
                    cfg=cfg,
                    seed=0,
                    train_corpus=train_corpus,
                    eval_splits={"mixed_val": eval_batches["mixed_val"]},
                    primary_val_key="mixed_val",
                    device=device,
                    cpu_smoke=cpu_smoke,
                    target_train_bytes=target_b,
                    reuse_trainer=trainer_cache,
                    keep_trainer_open=keep_open,
                    verify_graph_parity_strict=do_parity,
                    capture_router_on_primary=False,
                )
                staged.append((rkey, cfg, rec, p_f32))
        finally:
            if trainer_cache is not None:
                release_resource(trainer_cache, device=device)

        # CPU probes AFTER GPU is 100% released for this group
        for rkey, cfg, rec, p_f32 in staged:
            mdl = LoopedHNetSmolModel(cfg)
            probe_toks = 64 if cpu_smoke else 2048
            probe = run_core_ablation_probe(
                mdl,
                p_f32,
                eval_batches["mixed_val"],
                max_batches=1,
                max_tokens=probe_toks,
            )
            rec["core_probe_mixed"] = probe
            s0 = rec["eval"]["mixed_val"].get("s0_router") or {}
            s1 = rec["eval"]["mixed_val"].get("s1_router") or {}
            s1_txt = f" s1_F={s1['boundary_rate_F']:.3f} s1_ovf={s1['overflow_frac_nonempty']:.3f}" if s1 else ""
            print(
                f"  [preflight/{rkey}] val_bpb={rec['val_bpb']['mixed_val']:.4f} "
                f"l0_rms={probe['core_l0_rms']:.2f} lL_rms={probe['core_l_last_rms']:.2f} "
                f"rms_z={probe['rms_z_mod']:.2f} rms_res={probe['rms_res']:.2f} "
                f"dMC={probe['delta_mean_core_bpb']:+.4f} sv0={probe['w_res_sv0']:.3f} "
                f"s0_F={s0.get('boundary_rate_F', 0):.3f} s0_ovf={s0.get('overflow_frac_nonempty', 0):.3f}{s1_txt}",
                flush=True,
            )

            def _upd(d: dict[str, Any], k: str = rkey, r: dict[str, Any] = rec) -> None:
                d.setdefault("preflight", {"runs": {}}).setdefault("runs", {})[k] = r

            locked_update_receipt(out_path, default_doc=default_doc, updater=_upd)
        staged.clear()
        gc.collect()


def _print_preflight_table(doc: Mapping[str, Any]) -> None:
    runs = doc.get("preflight", {}).get("runs", {})
    if not runs:
        return
    print("\n" + "=" * 134)
    print("PREFLIGHT SUMMARY (300 STEPS, MXFP8-HYBRID, mixed_val)")
    print("=" * 134)
    print(
        f"{'Run Key':<36} {'Params':>9} {'LR':>7} {'BPB':>7} {'l0RMS':>7} {'lLRMS':>7} "
        f"{'rmsZ':>5} {'rmsR':>5} {'dMC':>8} {'sv0':>6} {'s0F':>6} {'s0Ovf':>6} {'s1F':>6} {'ms/st':>6}"
    )
    print("-" * 134)
    for k, r in runs.items():
        pr = r.get("core_probe_mixed") or {}
        ev = r.get("eval", {}).get("mixed_val", {})
        s0 = ev.get("s0_router") or {}
        s1 = ev.get("s1_router") or {}
        s1_f = f"{s1['boundary_rate_F']:.3f}" if s1 else "  -   "
        print(
            f"{k:<36} {r['unique_params']:>9,d} {r['peak_lr']:>7.1e} {r['val_bpb']['mixed_val']:>7.4f} "
            f"{pr.get('core_l0_rms', 0):>7.2f} {pr.get('core_l_last_rms', 0):>7.2f} "
            f"{pr.get('rms_z_mod', 0):>5.2f} {pr.get('rms_res', 0):>5.2f} "
            f"{pr.get('delta_mean_core_bpb', 0):>+8.4f} {pr.get('w_res_sv0', 0):>6.3f} "
            f"{s0.get('boundary_rate_F', 0):>6.3f} {s0.get('overflow_frac_nonempty', 0):>6.4f} "
            f"{s1_f:>6} {r['steady_ms_per_step']:>6.2f}"
        )
    print("=" * 134 + "\n", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Full Matched 50M-Byte mixed50m Run
# ---------------------------------------------------------------------------


def run_mixed50m_worker(
    *,
    specs: Sequence[str],
    steps: int,
    seed: int,
    corpora_dir: Path,
    out_path: Path,
    ckpt_dir: Path | None,
    device: str,
    cpu_smoke: bool,
    resume: bool,
    probe_tokens: int,
) -> None:
    default_doc = _default_receipt(corpora_dir=corpora_dir, device=device, cpu_smoke=cpu_smoke)
    existing = load_or_init_receipt(out_path, resume=resume, default_doc=default_doc).get("mixed50m", {}).get("runs", {})

    train_corpus, eval_batches = _load_mixed_eval_bundle(
        corpora_dir=corpora_dir,
        cpu_smoke=cpu_smoke,
        domains=MIXED_EVAL_DOMAINS,
        include_enwik8_test=True,
    )
    eff_steps = 4 if cpu_smoke else int(steps)
    target_b = eff_steps * (2 if cpu_smoke else BATCH_SIZE) * (32 if cpu_smoke else BYTE_SEQ_LEN)
    curve_bytes = (128,) if cpu_smoke else MIXED50M_CURVE_BYTES
    grad_steps = (0, eff_steps - 1) if cpu_smoke else tuple(s for s in MIXED50M_GRAD_STEPS if s < eff_steps)

    for raw_spec in specs:
        arm_id, lr = _parse_arm_spec(raw_spec)
        rkey = f"{arm_id}_lr{_lr_tag(lr)}_s{seed}"
        if resume and rkey in existing:
            print(f"[mixed50m] RESUME skip {rkey}", flush=True)
            continue

        cfg = build_followup_config(
            arm_id,
            steps=eff_steps,
            peak_lr=lr,
            name_prefix=f"m50m_{_lr_tag(lr)}",
            cpu_smoke=cpu_smoke,
        )
        save_p = (ckpt_dir / f"r110_fu_mixed50m_{rkey}.npz") if ckpt_dir is not None else None
        rec, p_f32, _ = train_followup_run(
            run_id=f"m50m_{rkey}",
            arm_id=arm_id,
            cfg=cfg,
            seed=seed,
            train_corpus=train_corpus,
            eval_splits=eval_batches,
            primary_val_key="mixed_val",
            device=device,
            cpu_smoke=cpu_smoke,
            target_train_bytes=target_b,
            val_curve_bytes=curve_bytes,
            grad_norm_steps=grad_steps,
            ckpt_path=save_p,
            capture_router_on_primary=True,
            capture_code_snippet_key="nemotron_code_val",
        )

        # CPU core ablation probes AFTER GPU is released
        t_pr = time.perf_counter()
        base_model = LoopedHNetSmolModel(cfg)
        probes_out: dict[str, Any] = {}
        eff_pt = 64 if cpu_smoke else int(probe_tokens)
        eff_pb = 1 if eff_pt <= int(cfg.batch_size) * int(cfg.seq_len) else 2
        for dom in CORE_PROBE_DOMAINS:
            probes_out[dom] = run_core_ablation_probe(
                base_model,
                p_f32,
                eval_batches[dom],
                max_batches=eff_pb,
                max_tokens=eff_pt,
            )
        rec["core_ablation_probe"] = probes_out
        rec["probe_wall_s"] = round(time.perf_counter() - t_pr, 3)

        del p_f32
        gc.collect()

        def _upd(d: dict[str, Any], k: str = rkey, r: dict[str, Any] = rec) -> None:
            d.setdefault("mixed50m", {"runs": {}}).setdefault("runs", {})[k] = r

        locked_update_receipt(out_path, default_doc=default_doc, updater=_upd)


def _print_mixed50m_table(doc: Mapping[str, Any]) -> None:
    runs = doc.get("mixed50m", {}).get("runs", {})
    if not runs:
        return
    print("\n" + "=" * 145)
    print("MIXED50M FOLLOW-UP RESULTS vs STEP 6 BASELINES (49,152,000 B = 6,000 BYTE STEPS, MXFP8-HYBRID)")
    print("=" * 145)
    print(
        f"{'Run Key':<38} {'Params':>9} {'LR':>7} {'Mix':>7} {'FW':>7} {'Code':>7} {'EW_v':>7} {'EW_t':>7} "
        f"{'dMC_m':>7} {'l0RMS':>6} {'lLRMS':>6} {'s0F':>6} {'s0Ovf':>6} {'ms/st':>6}"
    )
    print("-" * 145)
    for ref_lbl, ref in (
        ("REF: bpe_smol (Step6 2-seed mean)", STEP6_REF["bpe_smol_mixed50m_mean"]),
        ("REF: bpe_smol (Step6 s0)", STEP6_REF["bpe_smol_mixed50m_s0"]),
        ("REF: hnet1_smol_v4 (Step6 mean)", STEP6_REF["hnet1_smol_v4_mixed50m_mean"]),
        ("REF: hnet1_smol_v4 (Step6 s0)", STEP6_REF["hnet1_smol_v4_mixed50m_s0"]),
    ):
        print(
            f"{ref_lbl:<38} {ref['unique_params']:>9,d} {ref['peak_lr']:>7.1e} {ref['mixed_val']:>7.4f} "
            f"{ref['fineweb_val']:>7.4f} {ref['nemotron_code_val']:>7.4f} {ref['enwik8_val']:>7.4f} {'   -   ':>7} "
            f"{'   -   ':>7} {'  -   ':>6} {'  -   ':>6} {'  -   ':>6} {'  -   ':>6} {'  -   ':>6}"
        )
    print("-" * 145)
    for k, r in runs.items():
        vb = r["val_bpb"]
        pm = (r.get("core_ablation_probe") or {}).get("mixed_val") or {}
        s0 = (r.get("eval", {}).get("mixed_val") or {}).get("s0_router") or {}
        ewt = vb.get("enwik8_test")
        ewt_s = f"{ewt:7.4f}" if isinstance(ewt, (int, float)) else "   -   "
        print(
            f"{k:<38} {r['unique_params']:>9,d} {r['peak_lr']:>7.1e} {vb['mixed_val']:>7.4f} "
            f"{vb['fineweb_val']:>7.4f} {vb['nemotron_code_val']:>7.4f} {vb['enwik8_val']:>7.4f} {ewt_s:>7} "
            f"{pm.get('delta_mean_core_bpb', 0):>+7.4f} {pm.get('core_l0_rms', 0):>6.2f} "
            f"{pm.get('core_l_last_rms', 0):>6.2f} {s0.get('boundary_rate_F', 0):>6.3f} "
            f"{s0.get('overflow_frac_nonempty', 0):>6.4f} {r['steady_ms_per_step']:>6.2f}"
        )
    print("=" * 145 + "\n", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Dedicated Canonical enwik8 24.5M-Byte Run (Matches Step 6 enwik8!)
# ---------------------------------------------------------------------------


def run_enwik8_worker(
    *,
    specs: Sequence[str],
    steps: int,
    seed: int,
    corpora_dir: Path,
    out_path: Path,
    ckpt_dir: Path | None,
    device: str,
    cpu_smoke: bool,
    resume: bool,
    probe_tokens: int,
) -> None:
    default_doc = _default_receipt(corpora_dir=corpora_dir, device=device, cpu_smoke=cpu_smoke)
    existing = load_or_init_receipt(out_path, resume=resume, default_doc=default_doc).get("enwik8", {}).get("runs", {})

    if cpu_smoke:
        train_corpus = load_corpus_split("tiny_ci", "train")
        val_sp = load_corpus_split("tiny_ci", "val")
        test_sp = load_corpus_split("tiny_ci", "val")
        tiny_docs = [train_corpus.get_doc_bytes(i) for i in range(train_corpus.num_docs)]
        bpe_tok = ByteLevelBPE.train(tiny_docs, vocab_size=384, min_freq=1)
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
    eval_splits = {"enwik8_val": paired_val["byte_batches"], "enwik8_test": paired_test["byte_batches"]}
    eff_steps = 4 if cpu_smoke else int(steps)
    target_b = eff_steps * eff_bs * eff_seq_byte

    for raw_spec in specs:
        arm_id, lr = _parse_arm_spec(raw_spec)
        rkey = f"{arm_id}_lr{_lr_tag(lr)}_s{seed}"
        if resume and rkey in existing:
            print(f"[enwik8] RESUME skip {rkey}", flush=True)
            continue

        cfg = build_followup_config(
            arm_id,
            steps=eff_steps,
            peak_lr=lr,
            name_prefix=f"ew8_{_lr_tag(lr)}",
            cpu_smoke=cpu_smoke,
        )
        save_p = (ckpt_dir / f"r110_fu_enwik8_{rkey}.npz") if ckpt_dir is not None else None
        rec, p_f32, _ = train_followup_run(
            run_id=f"ew8_{rkey}",
            arm_id=arm_id,
            cfg=cfg,
            seed=seed,
            train_corpus=train_corpus,
            eval_splits=eval_splits,
            primary_val_key="enwik8_val",
            device=device,
            cpu_smoke=cpu_smoke,
            target_train_bytes=target_b,
            ckpt_path=save_p,
            sampler_salt=1,
            capture_router_on_primary=True,
        )
        base_model = LoopedHNetSmolModel(cfg)
        eff_pt = 64 if cpu_smoke else int(probe_tokens)
        rec["core_ablation_probe"] = {
            "enwik8_val": run_core_ablation_probe(
                base_model, p_f32, eval_splits["enwik8_val"], max_batches=1, max_tokens=eff_pt
            )
        }
        del p_f32
        gc.collect()

        def _upd(d: dict[str, Any], k: str = rkey, r: dict[str, Any] = rec) -> None:
            d.setdefault("enwik8", {"runs": {}}).setdefault("runs", {})[k] = r

        locked_update_receipt(out_path, default_doc=default_doc, updater=_upd)


# ---------------------------------------------------------------------------
# Parallel 2-Worker Subprocess Orchestrator (Shares ONE Outer gpu-gate Hold)
# ---------------------------------------------------------------------------


def _spawn_parallel_workers(
    *,
    stage: str,
    shards: Sequence[Sequence[str]],
    args: argparse.Namespace,
) -> None:
    script_path = str(Path(__file__).resolve())
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("SLEEK_DSL_BLOCK", "torch")

    procs: list[tuple[int, list[str], subprocess.Popen[str]]] = []
    for sid, shard_specs in enumerate(shards):
        if not shard_specs:
            continue
        cmd = [
            sys.executable,
            script_path,
            "--stage",
            stage,
            "--specs",
            ",".join(shard_specs),
            "--parallel",
            "1",
            "--device",
            str(args.device),
            "--seed",
            str(args.seed),
            "--corpora-dir",
            str(args.corpora_dir),
            "--out",
            str(args.out),
            "--probe-tokens",
            str(args.probe_tokens),
        ]
        if args.steps is not None:
            cmd.extend(["--steps", str(args.steps)])
        if args.ckpt_dir is not None:
            cmd.extend(["--ckpt-dir", str(args.ckpt_dir)])
        if args.no_save_ckpts:
            cmd.append("--no-save-ckpts")
        if args.cpu_smoke:
            cmd.append("--cpu-smoke")
        if args.resume:
            cmd.append("--resume")
        print(f"[r110-fu/orch/{stage}] SPAWN worker {sid}: {list(shard_specs)}", flush=True)
        procs.append((sid, list(shard_specs), subprocess.Popen(cmd, env=env)))

    failures: list[tuple[int, list[str], int]] = []
    for sid, shard_specs, proc in procs:
        rc = proc.wait()
        if rc != 0:
            failures.append((sid, shard_specs, rc))
    if failures:
        raise RuntimeError(f"Stage {stage} worker failure(s): {failures}")


def _split_into_shards(specs: Sequence[str], n_workers: int) -> list[list[str]]:
    k = max(1, min(int(n_workers), len(specs)))
    shards: list[list[str]] = [[] for _ in range(k)]
    for idx, sp in enumerate(specs):
        shards[idx % k].append(sp)
    return [sh for sh in shards if sh]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Round 110 Follow-Up: H-Net vs BPE on mixed50m & enwik8.")
    p.add_argument("--stage", type=str, choices=("preflight", "mixed50m", "enwik8"), required=True)
    p.add_argument(
        "--specs",
        type=str,
        default=None,
        help="Comma-separated 'arm_id@lr' specs (e.g. 'hnet1_v4_n4_resinit@6e-4,hnet2_v4_n2x2_resinit@6e-4').",
    )
    p.add_argument("--steps", type=int, default=None, help="Override step count for the stage.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--device", type=str, choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--corpora-dir", type=Path, default=DEFAULT_CORPORA_300M_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    p.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    p.add_argument("--no-save-ckpts", action="store_true")
    p.add_argument("--probe-tokens", type=int, default=DEFAULT_PROBE_TOKENS)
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

    parallel = 1 if cpu_smoke else max(1, int(args.parallel))
    t0 = time.perf_counter()

    if args.stage == "preflight":
        steps = int(args.steps) if args.steps is not None else PREFLIGHT_STEPS
        if args.specs is not None:
            specs = [s.strip() for s in str(args.specs).split(",") if s.strip()]
            if parallel >= 2 and len(specs) >= 2:
                _spawn_parallel_workers(stage="preflight", shards=_split_into_shards(specs, parallel), args=args)
            else:
                run_preflight_worker(
                    specs=specs,
                    steps=steps,
                    corpora_dir=Path(args.corpora_dir),
                    out_path=out_path,
                    device=device,
                    cpu_smoke=cpu_smoke,
                    resume=bool(args.resume),
                )
        elif parallel >= 2:
            _spawn_parallel_workers(stage="preflight", shards=DEFAULT_PREFLIGHT_SHARDS, args=args)
        else:
            all_specs = [s for sh in DEFAULT_PREFLIGHT_SHARDS for s in sh]
            run_preflight_worker(
                specs=all_specs,
                steps=steps,
                corpora_dir=Path(args.corpora_dir),
                out_path=out_path,
                device=device,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
            )
        doc = load_or_init_receipt(out_path, resume=True, default_doc={})
        _print_preflight_table(doc)

    elif args.stage == "mixed50m":
        steps = int(args.steps) if args.steps is not None else MIXED50M_BYTE_STEPS
        if args.specs is None:
            raise ValueError("--specs is required for --stage mixed50m")
        specs = [s.strip() for s in str(args.specs).split(",") if s.strip()]
        if parallel >= 2 and len(specs) >= 2:
            _spawn_parallel_workers(stage="mixed50m", shards=_split_into_shards(specs, parallel), args=args)
        else:
            run_mixed50m_worker(
                specs=specs,
                steps=steps,
                seed=int(args.seed),
                corpora_dir=Path(args.corpora_dir),
                out_path=out_path,
                ckpt_dir=ckpt_dir,
                device=device,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
                probe_tokens=int(args.probe_tokens),
            )
        doc = load_or_init_receipt(out_path, resume=True, default_doc={})
        _print_mixed50m_table(doc)

    elif args.stage == "enwik8":
        steps = int(args.steps) if args.steps is not None else ENWIK8_BYTE_STEPS
        if args.specs is None:
            raise ValueError("--specs is required for --stage enwik8")
        specs = [s.strip() for s in str(args.specs).split(",") if s.strip()]
        if parallel >= 2 and len(specs) >= 2:
            _spawn_parallel_workers(stage="enwik8", shards=_split_into_shards(specs, parallel), args=args)
        else:
            run_enwik8_worker(
                specs=specs,
                steps=steps,
                seed=int(args.seed),
                corpora_dir=Path(args.corpora_dir),
                out_path=out_path,
                ckpt_dir=ckpt_dir,
                device=device,
                cpu_smoke=cpu_smoke,
                resume=bool(args.resume),
                probe_tokens=int(args.probe_tokens),
            )

    print(f"=== Follow-up stage {args.stage} COMPLETE in {time.perf_counter() - t0:.1f}s | {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
