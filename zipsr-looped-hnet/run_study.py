#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Round 109 Research Harness (v2): ``ZipSR-AdamW v2`` x Strictly Causal ``Looped H-Net Smol v3``.

100% PyTorch-free core (``SLEEK_DSL_BLOCK=torch`` clean; optional Exp C black-box
``ArchProfile`` check runs in a separate ``sleek-ref`` subprocess).

Fixes all Round 108 audit defects:
  - Audit SEVERE-1: Migrates ``looped_hnet1_smol`` off non-causal ``entropy_coupled_v2`` onto
    strictly causal **Looped H-Net Smol v3** (default ``depth_mode="causal_pchunk_depth"``,
    ``split_dt_proj=True``, ``reset_ssd_on_doc=True``, ``keep_residual_2d=True``,
    ``enable_pdl=True``, ``act_grad_dtype="bfloat16"``) with ``--depth-mode`` and
    ``--v3-overrides`` CLI options.
  - Audit SEVERE-2 (VRAM): Computes ``total_static_vram_mib`` by summing ACTUAL
    ``params_bytes + actual_grads_bytes + opt_bytes + slab_bytes`` (never assuming
    ``grads_bytes == params_bytes``) and logs ``params_mib``, ``grads_mib``, ``opt_mib``,
    ``slab_mib``, ``total_static_vram_mib`` explicitly.
  - Audit SEVERE-2 (Router Health): Aggregates router health across ALL eval batches via
    ``RouterHealthAccumulator`` strictly masked by ``doc_id >= 0``, recording
    ``final_overflow_frac_full_rows``, ``peak_midrun_overflow_frac``, and full ``f_trajectory``.
  - Audit MODERATE-2: Exempts ``embed`` / ``byte_embed`` / ``lm_head`` alongside ``router_`` and
    ``exit_gate`` in ``HNET_ROUTER_CAUTIOUS_EXEMPT`` to match official ``ArchProfile``.
  - Audit MODERATE-3: Reports both FP32-grad and BF16-grad columns & RTX 5090 fit flags in
    ``exp_c_v2``, plus official ``ArchProfile`` check with ``bfloat16`` weights and
    ``emb_state_fp32=True``.
  - Audit MODERATE-4: Reads ``ginfo.get("nodes", ginfo.get("num_nodes", 0))`` so ``graph_nodes``
    and ``opt_graph_nodes`` report exact captured ``CUDAGraph`` node counts.

Experiments:
  - ``exp0_v2`` (exclusive ``--class perf``): RTX 5070 Ti cold-L2 hardware profile with fused
    2-launch PDL MT grad-clip, per-element ULP Kahan (``+1.00 B/p``), and both exact
    ``per_tensor`` & ``blockwise_clamped`` Cautious modes -> ``exp0_v2_hw_profile.json``.
  - ``exp_a_v2``: 3 seeds (``0, 1, 2``) x 3,000 steps on strictly causal ``looped_hnet1_smol_v3``
    + ``hnet1_smol``, adding ``adamw_fp32_2x_lr`` control and comparing exact ``per_tensor`` vs
    ``blockwise_clamped`` Cautious -> ``exp_a_v2_router_cautious.json``.
  - ``exp_b_v2``: 3 seeds (``0, 1, 2``) x 5,000 steps (WSD decay ``4k -> 5k``) on
    ``looped_bpe_smol`` (``V=4096`` or ``16384``) + ``looped_hnet1_smol_v3`` comparing FP32,
    2x-LR FP32, BF16-SR, per-element ULP Kahan, Cautious PT, and Cautious+Kahan PT
    -> ``exp_b_v2_diffusion_floor.json``.
  - ``exp_c_v2``: ``$0.00`` CPU 3B dual-grad (FP32 & BF16) VRAM matrix + black-box BF16
    ``ArchProfile(emb_state_fp32=True)`` verification -> ``exp_c_v2_vram_and_archprofile.json``.
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import gc
import importlib.util
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXP_ROOT = THIS_DIR.parent
LHNS_DIR = EXP_ROOT / "looped-hnet-smol"
ZIPSR_DIR = EXP_ROOT / "zipsr-adamw"

for _p in (str(LHNS_DIR), str(ZIPSR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_mod(ns_key: str, path: Path) -> Any:
    cached = sys.modules.get(ns_key)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(ns_key, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[ns_key] = mod
    spec.loader.exec_module(mod)
    return mod


_cfg = _load_mod("r109_lhns_config", LHNS_DIR / "config.py")
_mdl = _load_mod("r109_lhns_model", LHNS_DIR / "model.py")
_dp = _load_mod("r109_lhns_dp", LHNS_DIR / "data_pipeline.py")
_diag = _load_mod("r109_lhns_diag", LHNS_DIR / "diagnostics.py")
_re = _load_mod("r109_lhns_re", LHNS_DIR / "run_experiments.py")
_zipsr = _load_mod("r109_zipsr_adamw", ZIPSR_DIR / "zipsr_adamw.py")

import sleek
import sleek.autograd as ag

LoopedHNetConfig = _cfg.LoopedHNetConfig
CAUSAL_V3_DEPTH_MODES: tuple[str, ...] = tuple(_cfg.CAUSAL_V3_DEPTH_MODES)
NONCAUSAL_LEGACY_DEPTH_MODES: tuple[str, ...] = tuple(_cfg.NONCAUSAL_LEGACY_DEPTH_MODES)
get_preset = _cfg.get_preset
LoopedHNetSmolModel = _mdl.LoopedHNetSmolModel
params_to_cuda = _mdl.params_to_cuda
ForwardEvalRunner = _re.ForwardEvalRunner
RouterHealthAccumulator = _diag.RouterHealthAccumulator
sample_std = _diag.sample_std
ZipSRAdamW = _zipsr.ZipSRAdamW

DEFAULT_OUT_DIR = THIS_DIR / "results"
DEFAULT_CORPORA_300M_DIR: Path = _dp.DEFAULT_CORPORA_300M_DIR
DEFAULT_CORPORA_DIR: Path = (
    DEFAULT_CORPORA_300M_DIR if DEFAULT_CORPORA_300M_DIR.is_dir() else _dp.DEFAULT_CORPORA_DIR
)

RECEIPT_FILES: dict[str, str] = {
    "exp0_v2": "exp0_v2_hw_profile.json",
    "exp_a_v2": "exp_a_v2_router_cautious.json",
    "exp_b_v2": "exp_b_v2_diffusion_floor.json",
    "exp_c_v2": "exp_c_v2_vram_and_archprofile.json",
}
EXP_ALIASES: dict[str, str] = {
    "prof": "exp0_v2",
    "exp0": "exp0_v2",
    "exp0_v2": "exp0_v2",
    "a": "exp_a_v2",
    "exp_a": "exp_a_v2",
    "exp_a_v2": "exp_a_v2",
    "b": "exp_b_v2",
    "exp_b": "exp_b_v2",
    "exp_b_v2": "exp_b_v2",
    "c": "exp_c_v2",
    "exp_c": "exp_c_v2",
    "exp_c_v2": "exp_c_v2",
}

# Standard Emb32 / LN32 / SSM-bias FP32 tokens (native FP32 A_log, D, dt_bias, exit_gate via promote_native_fp32)
BASE_FP32_TOKENS: tuple[str, ...] = ("norm", "embed", "lm_head", "conv_b")
HNET_ROUTER_FP32_TOKENS: tuple[str, ...] = (*BASE_FP32_TOKENS, "router_")
# Audit MODERATE-2 fix: include embed/byte_embed/lm_head so embedding tables match official ArchProfile
EMBED_CAUTIOUS_EXEMPT: tuple[str, ...] = ("embed", "byte_embed", "lm_head")
HNET_ROUTER_CAUTIOUS_EXEMPT: tuple[str, ...] = ("router_", "exit_gate", "embed", "byte_embed", "lm_head")

EXP0_V2_ARMS: tuple[str, ...] = (
    "adamw_fp32_master",
    "zipsr_bf16_sr_noeco",
    "zipsr_bf16_int8_kahan",
    "zipsr_cautious_pt_router_exempt",
    "zipsr_cautious_bc_router_exempt",
    "zipsr_cautious_kahan_pt_router_exempt",
)

EXP_A_V2_ARMS: tuple[str, ...] = (
    "adamw_fp32_master",
    "adamw_fp32_2x_lr",
    "zipsr_bf16_sr_noeco",
    "zipsr_cautious_router_on",
    "zipsr_cautious_pt_router_exempt",
    "zipsr_cautious_bc_router_exempt",
)
EXP_A_V2_MODELS: tuple[str, ...] = (
    "looped_hnet1_smol_v3",
    "hnet1_smol",
)

EXP_B_V2_ARMS: tuple[str, ...] = (
    "adamw_fp32_master",
    "adamw_fp32_2x_lr",
    "zipsr_bf16_sr_noeco",
    "zipsr_bf16_int8_kahan",
    "zipsr_cautious_pt_router_exempt",
    "zipsr_cautious_kahan_pt_router_exempt",
)
EXP_B_V2_MODELS: tuple[str, ...] = (
    "looped_bpe_smol",
    "looped_hnet1_smol_v3",
)

# Compatibility aliases for callers expecting the previous constant names
EXP_A_ARMS = EXP_A_V2_ARMS
EXP_B_ARMS = EXP_B_V2_ARMS
EXP_B_MODELS = EXP_B_V2_MODELS

DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)
DEFAULT_DEPTH_MODE: str = "causal_pchunk_depth"
DEFAULT_ACT_GRAD_DTYPE: str = "bfloat16"


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_sanitize(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return str(obj)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(_json_sanitize(payload), indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def locked_update_receipt(path: Path, mutate_fn: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            updated = mutate_fn(cur)
            atomic_write_json(path, updated)
            return updated
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _cleanup_gpu(device: str, *objs: Any) -> None:
    for obj in objs:
        try:
            if hasattr(obj, "close") and callable(obj.close):
                obj.close()
        finally:
            del obj
    if device == "cuda":
        sleek.cuda.synchronize()
    gc.collect()


def _graph_nodes_from_dict(ginfo: Mapping[str, Any] | None) -> int:
    """Audit MODERATE-4 fix: read ``nodes`` (falling back to ``num_nodes``) from ``CUDAGraph.to_dict()``."""
    if not ginfo:
        return 0
    return int(ginfo.get("nodes", ginfo.get("num_nodes", 0)))


def _compute_static_vram_breakdown(trainer: ag.Trainer) -> dict[str, Any]:
    """Audit SEVERE-2 fix: exact static VRAM from ACTUAL params + grads + opt + slab bytes."""
    summary = trainer.summary()
    if trainer.is_gpu and trainer.runner is not None:
        params_b = sum(int(t.numel()) * int(t.dtype.itemsize) for t in trainer.params.values())
        grads_map = trainer.runner.grads() if callable(getattr(trainer.runner, "grads", None)) else {}
        if isinstance(grads_map, Mapping) and grads_map:
            grads_b = sum(int(g.numel()) * int(g.dtype.itemsize) for g in grads_map.values())
        else:
            grads_b = int(summary["grads_bytes"])
        slab_b = int(trainer.runner.slab_plan.planned_transient_bytes)
    else:
        params_b = int(summary["params_bytes"])
        grads_b = int(summary["grads_bytes"])
        slab_b = int(summary["slab_peak_bytes"])

    opt_b = int(trainer.optimizer.state_bytes)
    static_tot_b = params_b + grads_b + opt_b + slab_b
    mib = float(1 << 20)
    return {
        "params_bytes": int(params_b),
        "grads_bytes": int(grads_b),
        "opt_bytes": int(opt_b),
        "optimizer_state_bytes": int(opt_b),
        "slab_bytes": int(slab_b),
        "total_static_vram_bytes": int(static_tot_b),
        "total_accounted_bytes": int(summary["total_accounted_bytes"]),
        "params_mib": round(params_b / mib, 3),
        "grads_mib": round(grads_b / mib, 3),
        "opt_mib": round(opt_b / mib, 3),
        "optimizer_state_mib": round(opt_b / mib, 3),
        "optimizer_bytes_per_param": round(float(trainer.optimizer.bytes_per_param), 4),
        "slab_mib": round(slab_b / mib, 3),
        "slab_peak_mib": round(slab_b / mib, 3),
        "total_static_vram_mib": round(static_tot_b / mib, 3),
        "total_accounted_mib": round(int(summary["total_accounted_bytes"]) / mib, 3),
    }


def parse_v3_overrides(raw: str | Mapping[str, Any] | None) -> dict[str, Any]:
    """Parse ``--v3-overrides`` JSON dict or comma-separated ``k=v`` string into typed overrides."""
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    txt = str(raw).strip()
    if not txt:
        return {}
    if txt.startswith("{"):
        parsed = json.loads(txt)
        if not isinstance(parsed, dict):
            raise ValueError(f"--v3-overrides JSON must be an object, got {type(parsed).__name__}")
        return dict(parsed)
    out: dict[str, Any] = {}
    for item in txt.split(","):
        tok = item.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"Invalid --v3-overrides entry {tok!r}; expected 'key=value' or JSON object")
        k, v_str = tok.split("=", 1)
        k = k.strip()
        v_s = v_str.strip()
        low = v_s.lower()
        if low == "true":
            val: Any = True
        elif low == "false":
            val = False
        elif low in ("none", "null"):
            val = None
        else:
            try:
                val = int(v_s)
            except ValueError:
                try:
                    val = float(v_s)
                except ValueError:
                    val = v_s
        out[k] = val
    return out


def parse_seeds(raw: str | Sequence[int] | None, *, cpu_smoke: bool = False) -> tuple[int, ...]:
    if raw is None:
        return (0, 1) if cpu_smoke else DEFAULT_SEEDS
    if isinstance(raw, str):
        vals = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    else:
        vals = tuple(int(v) for v in raw)
    if not vals:
        raise ValueError("At least one seed must be specified")
    return vals


# ---------------------------------------------------------------------------
# Model Config & Optimizer Factory Helpers (Strictly Causal v3 + ZipSR v2)
# ---------------------------------------------------------------------------


def apply_v3_overrides(cfg: LoopedHNetConfig, overrides: Mapping[str, Any] | None) -> LoopedHNetConfig:
    """Apply flat config & stage-level v3 overrides while enforcing strict causality."""
    if not overrides:
        return cfg
    ov = dict(overrides)
    if "depth_mode" in ov and str(ov["depth_mode"]) in NONCAUSAL_LEGACY_DEPTH_MODES:
        raise ValueError(
            f"Non-causal legacy depth_mode {ov['depth_mode']!r} is forbidden in Round 109 v2/v3 studies; "
            f"expected one of {CAUSAL_V3_DEPTH_MODES}"
        )
    if "ratio_loss_weight" in ov and cfg.stages:
        rlw = float(ov.pop("ratio_loss_weight"))
        new_stages = tuple(dataclasses.replace(st, ratio_loss_weight=rlw) for st in cfg.stages)
        cfg = dataclasses.replace(cfg, stages=new_stages)
    if not ov:
        return cfg
    valid_fields = {f.name for f in dataclasses.fields(LoopedHNetConfig)}
    unknown = sorted(set(ov) - valid_fields)
    if unknown:
        raise ValueError(f"Unknown LoopedHNetConfig v3 override(s): {unknown}")
    return dataclasses.replace(cfg, **ov)


def build_model_config(
    model_key: str,
    *,
    scale: str = "rtx_20m",
    budget: str = "iso_param",
    total_steps: int = 3000,
    warmup_steps: int | None = None,
    wsd_decay_fraction: float = 0.20,
    depth_mode: str = DEFAULT_DEPTH_MODE,
    v3_overrides: Mapping[str, Any] | None = None,
    bpe_vocab: int | None = None,
    bpe_bytes_per_token: float | None = None,
    cpu_smoke: bool = False,
) -> LoopedHNetConfig:
    """Build strictly causal Round 109 Looped H-Net Smol v3 / H-Net / Looped BPE configs."""
    if depth_mode in NONCAUSAL_LEGACY_DEPTH_MODES:
        raise ValueError(
            f"Non-causal legacy depth_mode {depth_mode!r} is forbidden in Round 109; "
            f"choose from {CAUSAL_V3_DEPTH_MODES}"
        )
    if depth_mode not in CAUSAL_V3_DEPTH_MODES:
        raise ValueError(f"Unsupported depth_mode {depth_mode!r}; expected one of {CAUSAL_V3_DEPTH_MODES}")

    eff_scale = "tiny_ci" if cpu_smoke else scale
    eff_warmup = (1 if cpu_smoke else max(10, int(0.05 * total_steps))) if warmup_steps is None else int(warmup_steps)
    is_looped_hnet_v3 = model_key in ("looped_hnet1_smol_v3", "looped_hnet1_smol_v2", "looped_hnet1_smol")
    base_variant = "looped_hnet1_smol" if is_looped_hnet_v3 else model_key
    cfg = get_preset(base_variant, eff_scale, budget=budget)

    if is_looped_hnet_v3:
        new_stages = tuple(dataclasses.replace(st, ratio_loss_weight=0.50) for st in cfg.stages)
        cfg = dataclasses.replace(
            cfg,
            name=f"{cfg.name}_r109v3",
            stages=new_stages,
            num_prelude_layers=0,
            num_core_layers=(2 if cpu_smoke else 4),
            num_coda_layers=0,
            loop_depth=(2 if cpu_smoke else 4),
            depth_mode=str(depth_mode),
            injection_mode="none",
            bptt_steps=None,
            detach_prelude=False,
            checkpoint_core=(not cpu_smoke),
            core_lr_scale=2.0,
            residual_proj_lr_scale=0.25,
            split_dt_proj=True,
            reset_ssd_on_doc=True,
            keep_residual_2d=True,
            z_loss_coeff=0.0,
            lr_schedule="wsd",
            wsd_decay_fraction=float(wsd_decay_fraction),
            wsd_decay_style="1-sqrt",
            warmup_steps=eff_warmup,
            total_steps=int(total_steps),
        )
        return apply_v3_overrides(cfg, v3_overrides)

    if model_key == "looped_bpe_smol":
        extra: dict[str, Any] = {}
        if (not cpu_smoke) and bpe_vocab is not None and int(bpe_vocab) != int(cfg.vocab_size):
            extra["vocab_size"] = int(bpe_vocab)
            if bpe_bytes_per_token is not None:
                extra["bpe_bytes_per_token"] = float(bpe_bytes_per_token)
            elif int(bpe_vocab) in _cfg.BPE_BYTES_PER_TOKEN_BY_VOCAB:
                extra["bpe_bytes_per_token"] = float(_cfg.BPE_BYTES_PER_TOKEN_BY_VOCAB[int(bpe_vocab)])
            elif int(bpe_vocab) == 16384:
                extra["bpe_bytes_per_token"] = 3.5168
        cfg = dataclasses.replace(
            cfg,
            name=f"{cfg.name}_v{extra.get('vocab_size', cfg.vocab_size)}",
            num_prelude_layers=0,
            num_core_layers=(2 if cpu_smoke else 4),
            num_coda_layers=0,
            loop_depth=(2 if cpu_smoke else 4),
            depth_mode="fixed",
            injection_mode="none",
            bptt_steps=None,
            detach_prelude=False,
            checkpoint_core=(not cpu_smoke),
            core_lr_scale=2.0,
            z_loss_coeff=0.0,
            lr_schedule="wsd",
            wsd_decay_fraction=float(wsd_decay_fraction),
            wsd_decay_style="1-sqrt",
            warmup_steps=eff_warmup,
            total_steps=int(total_steps),
            **extra,
        )
        return cfg

    # Dense hnet1_smol (strictly causal doc-reset v3 Mamba-2 byte stages, non-looped control)
    new_stages = tuple(dataclasses.replace(st, ratio_loss_weight=0.50) for st in cfg.stages)
    cfg = dataclasses.replace(
        cfg,
        name=f"{cfg.name}_r109v3",
        stages=new_stages,
        split_dt_proj=True,
        reset_ssd_on_doc=True,
        keep_residual_2d=True,
        z_loss_coeff=0.0,
        lr_schedule="wsd",
        wsd_decay_fraction=float(wsd_decay_fraction),
        wsd_decay_style="1-sqrt",
        warmup_steps=eff_warmup,
        total_steps=int(total_steps),
    )
    return cfg


def optimizer_spec(arm: str) -> dict[str, Any]:
    """Return canonical optimizer parameters for every Round 109 v2 (and legacy) arm."""
    if arm == "adamw_fp32_master":
        return {"kind": "adamw", "master_weights": True, "stochastic_rounding": False, "lr_mult": 1.0}
    if arm == "adamw_fp32_2x_lr":
        return {"kind": "adamw", "master_weights": True, "stochastic_rounding": False, "lr_mult": 2.0}
    if arm == "adamw_bf16_sr":
        return {"kind": "adamw", "master_weights": False, "stochastic_rounding": True, "lr_mult": 1.0}
    if arm == "zipsr_all_bf16_sr":
        return {
            "kind": "zipsr",
            "weight_mode": "bf16_sr_noeco",
            "fp32_param_tokens": BASE_FP32_TOKENS,
            "promote_native_fp32": True,
            "use_cautious": False,
            "cautious_mode": "per_tensor",
            "cautious_exempt_tokens": (),
            "lr_mult": 1.0,
        }
    if arm in ("zipsr_bf16_sr_noeco", "zipsr_fp32_router"):
        return {
            "kind": "zipsr",
            "weight_mode": "bf16_sr_noeco",
            "fp32_param_tokens": HNET_ROUTER_FP32_TOKENS,
            "promote_native_fp32": True,
            "use_cautious": False,
            "cautious_mode": "per_tensor",
            "cautious_exempt_tokens": (),
            "lr_mult": 1.0,
        }
    if arm == "zipsr_bf16_int8_kahan":
        return {
            "kind": "zipsr",
            "weight_mode": "bf16_int8_kahan",
            "fp32_param_tokens": HNET_ROUTER_FP32_TOKENS,
            "promote_native_fp32": True,
            "use_cautious": False,
            "cautious_mode": "per_tensor",
            "cautious_exempt_tokens": (),
            "lr_mult": 1.0,
        }
    if arm == "zipsr_cautious_router_on":
        return {
            "kind": "zipsr",
            "weight_mode": "bf16_sr_noeco",
            "fp32_param_tokens": HNET_ROUTER_FP32_TOKENS,
            "promote_native_fp32": True,
            "use_cautious": True,
            "cautious_mode": "per_tensor",
            # Embeddings match ArchProfile; ONLY routers & exit_gate remain non-exempt (clean H1 control)
            "cautious_exempt_tokens": EMBED_CAUTIOUS_EXEMPT,
            "lr_mult": 1.0,
        }
    if arm in ("zipsr_cautious_pt_router_exempt", "zipsr_cautious_router_exempt"):
        return {
            "kind": "zipsr",
            "weight_mode": "bf16_sr_noeco",
            "fp32_param_tokens": HNET_ROUTER_FP32_TOKENS,
            "promote_native_fp32": True,
            "use_cautious": True,
            "cautious_mode": "per_tensor",
            "cautious_exempt_tokens": HNET_ROUTER_CAUTIOUS_EXEMPT,
            "lr_mult": 1.0,
        }
    if arm == "zipsr_cautious_bc_router_exempt":
        return {
            "kind": "zipsr",
            "weight_mode": "bf16_sr_noeco",
            "fp32_param_tokens": HNET_ROUTER_FP32_TOKENS,
            "promote_native_fp32": True,
            "use_cautious": True,
            "cautious_mode": "blockwise_clamped",
            "cautious_exempt_tokens": HNET_ROUTER_CAUTIOUS_EXEMPT,
            "lr_mult": 1.0,
        }
    if arm in ("zipsr_cautious_kahan_pt_router_exempt", "zipsr_cautious_kahan_router_exempt"):
        return {
            "kind": "zipsr",
            "weight_mode": "bf16_int8_kahan",
            "fp32_param_tokens": HNET_ROUTER_FP32_TOKENS,
            "promote_native_fp32": True,
            "use_cautious": True,
            "cautious_mode": "per_tensor",
            "cautious_exempt_tokens": HNET_ROUTER_CAUTIOUS_EXEMPT,
            "lr_mult": 1.0,
        }
    raise ValueError(f"Unknown Round 109 optimizer arm: {arm!r}")


def _make_scaled_lr_schedule(model: LoopedHNetSmolModel, lr_mult: float) -> Callable[[int], float]:
    base_sched = model.make_lr_schedule()
    mult = float(lr_mult)
    return lambda step, _s=base_sched, _m=mult: float(_s(step)) * _m


def make_trainer_for_arm(
    model: LoopedHNetSmolModel,
    arm: str,
    *,
    device: str,
    seed: int = 0,
    target: str | None = None,
    name: str | None = None,
    enable_pdl: bool = True,
    act_grad_dtype: str = DEFAULT_ACT_GRAD_DTYPE,
    allow_unused_params: bool | None = None,
) -> ag.Trainer:
    """Instantiate an ``ag.Trainer`` wired to ``ag.AdamW`` or ``ZipSRAdamW`` with PDL & BF16 act-grads."""
    spec = optimizer_spec(arm)
    c = model.cfg
    dt = "bfloat16" if device == "cuda" else "float32"
    use_emb_seg = device == "cuda"
    lr_mult = float(spec.get("lr_mult", 1.0))
    eff_lr = float(c.peak_lr) * lr_mult
    lr_sched = _make_scaled_lr_schedule(model, lr_mult)

    init_np = model.init_params(seed=int(seed))
    p_dict: dict[str, Any] = (
        params_to_cuda(init_np, model.param_specs(dtype=dt)) if device == "cuda" else init_np
    )
    loss_fn = model.make_loss_fn(
        batch_size=int(c.batch_size),
        dtype=dt,
        use_embedding_segments=use_emb_seg,
        return_aux=True,
    )
    b_specs = model.batch_specs(batch_size=int(c.batch_size), use_embedding_segments=use_emb_seg)
    auto_unused = bool(
        c.is_truncated_bptt or (c.train_loop_depth is not None and c.loop_depth != c.train_loop_depth)
    )
    eff_allow_unused = auto_unused if allow_unused_params is None else bool(allow_unused_params)
    eff_name = name or f"r109_{c.name}_{arm}"

    if spec["kind"] == "adamw":
        return ag.Trainer(
            loss_fn,
            params=p_dict,
            batch_specs=b_specs,
            lr=eff_lr,
            betas=(float(c.adam_beta1), float(c.adam_beta2)),
            eps=float(c.adam_eps),
            weight_decay=float(c.weight_decay),
            param_lr_scales=model.param_lr_scales(),
            param_wd_scales=model.param_wd_scales(),
            max_grad_norm=float(c.max_grad_norm),
            master_weights=bool(spec["master_weights"]),
            stochastic_rounding=bool(spec["stochastic_rounding"]),
            optimizer=("adamw_sr" if spec["stochastic_rounding"] else "adamw"),
            optimizer_kwargs={"seed": int(seed) + 17},
            lr_schedule=lr_sched,
            micro_steps=1,
            device=device,
            target=target,
            allow_unused_params=eff_allow_unused,
            act_grad_dtype=str(act_grad_dtype),
            enable_pdl=bool(enable_pdl),
            name=eff_name,
        )

    lr_scales = model.param_lr_scales()
    wd_scales = model.param_wd_scales()

    def _zipsr_factory(params_dict: dict[str, Any]) -> ZipSRAdamW:
        return ZipSRAdamW(
            params_dict,
            lr=eff_lr,
            betas=(float(c.adam_beta1), float(c.adam_beta2)),
            eps=float(c.adam_eps),
            weight_decay=float(c.weight_decay),
            param_lr_scales=lr_scales,
            param_wd_scales=wd_scales,
            max_grad_norm=float(c.max_grad_norm),
            mode="zipsr",
            weight_mode=str(spec["weight_mode"]),
            stochastic_rounding=(spec["weight_mode"] != "bf16_int8_kahan"),
            use_cautious=bool(spec["use_cautious"]),
            cautious_mode=str(spec.get("cautious_mode", "per_tensor")),
            cautious_2d_only=True,
            cautious_exempt_tokens=tuple(spec["cautious_exempt_tokens"]),
            fp32_param_tokens=tuple(spec["fp32_param_tokens"]),
            promote_native_fp32=(bool(spec["promote_native_fp32"]) and device == "cuda"),
            seed=int(seed) + 17,
            target=target,
            kernel_version="v4",
            use_pdl=bool(enable_pdl),
        )

    return ag.Trainer(
        loss_fn,
        params=p_dict,
        batch_specs=b_specs,
        lr=eff_lr,
        betas=(float(c.adam_beta1), float(c.adam_beta2)),
        eps=float(c.adam_eps),
        weight_decay=float(c.weight_decay),
        max_grad_norm=float(c.max_grad_norm),
        optimizer=_zipsr_factory,
        lr_schedule=lr_sched,
        micro_steps=1,
        device=device,
        allow_unused_params=eff_allow_unused,
        act_grad_dtype=str(act_grad_dtype),
        enable_pdl=bool(enable_pdl),
        name=eff_name,
    )


# ---------------------------------------------------------------------------
# Data Loading, V3 Prefetcher & All-Batch Masked Evaluation Helpers
# ---------------------------------------------------------------------------


class _V3BatchPrefetcher:
    """Single-thread background CPU prefetcher passing deterministic v3 RNGs for depth/dropout."""

    def __init__(
        self,
        sampler: Any,
        model: LoopedHNetSmolModel,
        *,
        total_steps: int,
        use_embedding_segments: bool,
        seed: int = 0,
        maxsize: int = 4,
    ) -> None:
        self._sampler = sampler
        self._model = model
        self._total = int(total_steps)
        self._use_emb = bool(use_embedding_segments)
        self._depth_rng = np.random.default_rng(int(seed) + 31337)
        self._skip_rng = np.random.default_rng(int(seed) + 65537)
        self._q: queue.Queue[Any] = queue.Queue(maxsize=max(2, int(maxsize)))
        self._stop = threading.Event()
        self._err: BaseException | None = None
        self._thread = threading.Thread(target=self._worker, name="r109_prefetch", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            for _ in range(self._total):
                if self._stop.is_set():
                    return
                packed = self._sampler.next_batch()
                batch_np = self._model.prepare_batch_numpy(
                    packed,
                    use_embedding_segments=self._use_emb,
                    depth_rng=self._depth_rng,
                    byte_skip_rng=self._skip_rng,
                    training=True,
                )
                while not self._stop.is_set():
                    try:
                        self._q.put((packed, batch_np), timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:  # noqa: BLE001
            self._err = exc
            try:
                self._q.put_nowait(None)
            except queue.Full:
                pass

    def next_item(self) -> tuple[Any, dict[str, np.ndarray]]:
        item = self._q.get()
        if item is None:
            if self._err is not None:
                raise self._err
            raise StopIteration("_V3BatchPrefetcher exhausted unexpectedly")
        return item

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class _StudyCorpusBundle:
    """Corpus & BPE bundle supporting ``r109_corpora_300m`` and ``V in {4096, 8192, 16384}``."""

    def __init__(
        self,
        *,
        corpora_dir: Path,
        scale: str,
        cpu_smoke: bool,
        batch_size: int,
        seq_len_byte: int,
        seq_len_bpe: int,
        eval_batches: int,
        bpe_vocab: int = 4096,
    ) -> None:
        self.corpora_dir = Path(corpora_dir)
        self.scale = str(scale)
        self.cpu_smoke = bool(cpu_smoke)
        self.batch_size = int(batch_size)
        self.seq_len_byte = int(seq_len_byte)
        self.seq_len_bpe = int(seq_len_bpe)
        self.eval_batches = int(eval_batches)
        self.bpe_vocab = int(bpe_vocab)
        self.max_eval_bytes = (
            min(512, self.eval_batches * self.batch_size * self.seq_len_byte)
            if self.cpu_smoke
            else self.eval_batches * self.batch_size * self.seq_len_byte
        )
        self._splits: dict[tuple[str, str], Any] = {}
        self._bpes: dict[str, Any] = {}
        self._paired_evals: dict[tuple[str, str, str], dict[str, Any]] = {}

    def get_bpe(self, key: str = "mixed") -> Any:
        if key in self._bpes:
            return self._bpes[key]
        if self.cpu_smoke:
            tiny = _dp.load_corpus_split("tiny_ci", "train")
            docs = [tiny.get_doc_bytes(i) for i in range(tiny.num_docs)]
            tok = _dp.ByteLevelBPE.train(docs, vocab_size=384, min_freq=1, metadata={"source": "tiny_ci"})
            self._bpes[key] = tok
            return tok
        if key == "enwik8":
            tok_name = "enwik8_v4096"
        else:
            tok_name = f"mixed_v{self.bpe_vocab}"
        tok = _dp.load_bpe_tokenizer(tok_name, corpora_dir=self.corpora_dir)
        self._bpes[key] = tok
        return tok

    def get_split(self, corpus: str, split: str) -> Any:
        cache_key = (corpus, split)
        if cache_key in self._splits:
            return self._splits[cache_key]
        if self.cpu_smoke:
            sp = _dp.load_corpus_split("tiny_ci", split)
        else:
            sp = _dp.load_corpus_split(corpus, split, corpora_dir=self.corpora_dir)
        self._splits[cache_key] = sp
        return sp

    def get_paired_eval(self, corpus: str, split: str, *, bpe_key: str = "mixed") -> dict[str, Any]:
        key = (corpus, split, bpe_key)
        if key in self._paired_evals:
            return self._paired_evals[key]
        sp = self.get_split(corpus, split)
        bpe = self.get_bpe(bpe_key)
        paired = _dp.build_corpus_eval_batches(
            sp,
            bpe=bpe,
            batch_size=self.batch_size,
            seq_len_byte=self.seq_len_byte,
            seq_len_bpe=self.seq_len_bpe,
            max_eval_bytes=self.max_eval_bytes,
        )
        self._paired_evals[key] = paired
        return paired


def _load_corpora_and_eval(
    *,
    corpora_dir: Path,
    cpu_smoke: bool,
    scale: str = "rtx_20m",
    bpe_vocab: int = 4096,
) -> _StudyCorpusBundle:
    cfg_byte = get_preset("looped_hnet1_smol", "tiny_ci" if cpu_smoke else scale)
    cfg_bpe = get_preset("bpe_smol", "tiny_ci" if cpu_smoke else scale)
    return _StudyCorpusBundle(
        corpora_dir=corpora_dir,
        scale=("tiny_ci" if cpu_smoke else scale),
        cpu_smoke=cpu_smoke,
        batch_size=int(cfg_byte.batch_size),
        seq_len_byte=int(cfg_byte.seq_len),
        seq_len_bpe=int(cfg_bpe.seq_len),
        eval_batches=(2 if cpu_smoke else 16),
        bpe_vocab=int(bpe_vocab),
    )


def _build_eval_batches(
    model: LoopedHNetSmolModel,
    bundle: Any,
    *,
    cpu_smoke: bool,
) -> dict[str, list[Any]]:
    key = "byte_batches" if model.cfg.is_byte_level else "bpe_batches"
    out: dict[str, list[Any]] = {
        "mixed_val": list(bundle.get_paired_eval("mixed", "val")[key]),
    }
    if not cpu_smoke:
        for dom in ("fineweb", "nemotron_code", "enwik8"):
            out[f"{dom}_val"] = list(bundle.get_paired_eval(dom, "val")[key])
    return out


def _eval_batches(
    eval_runner: Any,
    model: LoopedHNetSmolModel,
    batches: Sequence[Any],
    *,
    device: str,
) -> dict[str, Any]:
    """Evaluate ALL batches using ``RouterHealthAccumulator`` strictly masked by ``doc_id >= 0``."""
    use_emb_seg = device == "cuda"
    total_ce_nats = 0.0
    total_raw_bytes = 0
    total_valid_toks = 0
    target_ratios = tuple(float(st.target_ratio) for st in model.cfg.stages) if model.cfg.stages else None
    acc = RouterHealthAccumulator(target_ratios=target_ratios)

    for pb in batches:
        b_np = model.prepare_batch_numpy(pb, use_embedding_segments=use_emb_seg, training=False)
        _loss, aux = eval_runner.eval_step(b_np)
        lm_l = float(np.asarray(aux["lm_loss"]).reshape(-1)[0])
        n_tok = int(pb.n_valid_tokens)
        n_bytes = int(pb.n_raw_bytes)
        total_ce_nats += lm_l * max(1, n_tok)
        total_valid_toks += max(1, n_tok)
        total_raw_bytes += max(1, n_bytes)
        doc_arr = b_np.get("doc_id", getattr(pb, "doc_id", None))
        acc.update(aux, doc_id=doc_arr, weight=float(max(1, n_tok)))

    mean_nll = total_ce_nats / max(1, total_valid_toks)
    bpb = _dp.compute_bpb(mean_nll, n_valid_tokens=total_valid_toks, n_raw_bytes=total_raw_bytes)
    health = acc.finalize()
    out: dict[str, Any] = {
        "bpb": float(bpb),
        "ce_nats": float(mean_nll),
        "raw_bytes": int(total_raw_bytes),
        "num_batches": int(health["num_batches"]),
    }
    s0 = health.get("stages", {}).get("s0")
    if s0 is not None:
        out["F"] = float(s0["boundary_rate_F"])
        out["G"] = float(s0["mean_p_eff"])
        out["p_eff_std"] = float(s0["p_eff_std"])
        out["empirical_compression"] = float(s0["empirical_compression"])
        out["overflow_rate"] = float(s0["overflow_frac_nonempty"])
        out["overflow_frac_nonempty"] = float(s0["overflow_frac_nonempty"])
        out["overflow_frac_full_rows"] = s0["overflow_frac_full_rows"]
        out["max_raw_b_sum"] = float(s0["max_raw_b_sum"])
        out["n_valid_positions"] = int(s0["n_valid_positions"])
        out["n_nonempty_rows"] = int(s0["n_nonempty_rows"])
        out["n_full_rows"] = int(s0["n_full_rows"])
        out["collapsed"] = bool(s0["collapsed"])
        out["router_health"] = health
    depth_rep = health.get("depth")
    if depth_rep:
        out["E_r"] = float(depth_rep["mean_expected_depth"])
        out["depth_std"] = float(depth_rep["depth_std"])
        out["depth_entropy_nats"] = float(depth_rep["mean_entropy_nats"])
    return out


def _probe_router_snapshot(
    eval_runner: Any,
    model: LoopedHNetSmolModel,
    probe_batches_np: Sequence[dict[str, np.ndarray]],
) -> dict[str, Any]:
    """Extract deterministic masked router boundary masks & health across probe batches."""
    target_ratios = tuple(float(st.target_ratio) for st in model.cfg.stages) if model.cfg.stages else None
    acc = RouterHealthAccumulator(target_ratios=target_ratios)
    b_masks: list[np.ndarray] = []
    p_effs: list[np.ndarray] = []
    valids: list[np.ndarray] = []

    for b_np in probe_batches_np:
        _loss, aux = eval_runner.eval_step(b_np)
        doc_arr = b_np.get("doc_id")
        acc.update(aux, doc_id=doc_arr)
        bm = np.asarray(aux["s0_b_mask"], dtype=np.int32).copy()
        pe = np.asarray(aux["s0_p_eff"], dtype=np.float32).copy()
        vm = (
            (np.asarray(doc_arr).reshape(bm.shape) >= 0)
            if doc_arr is not None
            else np.ones(bm.shape, dtype=np.bool_)
        )
        b_masks.append(bm.reshape(-1))
        p_effs.append(pe.reshape(-1))
        valids.append(vm.reshape(-1))

    health = acc.finalize()
    s0 = health["stages"]["s0"]
    bm_all = np.concatenate(b_masks, axis=0)
    pe_all = np.concatenate(p_effs, axis=0)
    vm_all = np.concatenate(valids, axis=0)
    return {
        "b_mask": bm_all,
        "p_eff": pe_all,
        "valid_mask": vm_all,
        "F": float(s0["boundary_rate_F"]),
        "G": float(s0["mean_p_eff"]),
        "p_std": float(s0["p_eff_std"]),
        "overflow_rate": float(s0["overflow_frac_nonempty"]),
        "overflow_frac_nonempty": float(s0["overflow_frac_nonempty"]),
        "overflow_frac_full_rows": s0["overflow_frac_full_rows"],
        "n_full_rows": int(s0["n_full_rows"]),
    }


def _effective_overflow_frac(rec: Mapping[str, Any]) -> float:
    ovf_full = rec.get("overflow_frac_full_rows")
    if ovf_full is not None:
        return float(ovf_full)
    return float(rec.get("overflow_frac_nonempty", rec.get("overflow_rate", 0.0)))


def _extract_params_numpy(trainer: ag.Trainer) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    if trainer.is_gpu:
        sleek.cuda.synchronize()
        for nm, t in trainer.params.items():
            if str(t.dtype.name) == "bfloat16":
                out[nm] = sleek.quant.bf16_u16_to_f32(t.view(sleek.uint16).cpu().numpy()).astype(np.float32)
            else:
                out[nm] = np.ascontiguousarray(t.cpu().numpy(), dtype=np.float32)
    else:
        for nm, arr in trainer.params.items():
            out[nm] = np.ascontiguousarray(arr, dtype=np.float32).copy()
    return out


def _time_existing_graph_cold_l2(
    cg: Any,
    *,
    warmup: int = 3,
    reps: int = 20,
    flush_l2_mb: int = 64,
) -> float:
    """Measure median latency (ms) of an already-captured ``CUDAGraph`` with L2 flush + CUDA Events."""
    flush_buf = (
        sleek.empty((int(flush_l2_mb) * 1024 * 1024,), dtype=sleek.uint8, device="cuda")
        if int(flush_l2_mb) > 0
        else None
    )
    for _ in range(max(1, int(warmup))):
        cg.replay()
    sleek.cuda.synchronize()

    ev0 = sleek.cuda.Event(enable_timing=True)
    ev1 = sleek.cuda.Event(enable_timing=True)
    samples_ms: list[float] = []
    for _ in range(max(1, int(reps))):
        if flush_buf is not None:
            flush_buf.fill_(0)
        ev0.record()
        cg.replay()
        ev1.record()
        ev1.synchronize()
        samples_ms.append(float(ev0.elapsed_time(ev1)))
    samples_ms.sort()
    n = len(samples_ms)
    return samples_ms[n // 2] if (n % 2 == 1) else 0.5 * (samples_ms[n // 2 - 1] + samples_ms[n // 2])


# ---------------------------------------------------------------------------
# Exp 0 v2: Hardware Profiling (Exclusive --class perf)
# ---------------------------------------------------------------------------


def run_exp0_v2(
    *,
    out_dir: Path,
    device: str,
    cpu_smoke: bool,
    corpora_dir: Path = DEFAULT_CORPORA_DIR,
    depth_mode: str = DEFAULT_DEPTH_MODE,
    v3_overrides: Mapping[str, Any] | None = None,
    enable_pdl: bool = True,
    act_grad_dtype: str = DEFAULT_ACT_GRAD_DTYPE,
    profile_arm: str | None = None,
    profile_steps: int = 12,
    flush_l2_mb: int = 64,
) -> dict[str, Any]:
    """Exclusive RTX 5070 Ti cold-L2 benchmark across ZipSR v2 arms with fused 2-launch PDL clip."""
    arms = (profile_arm,) if profile_arm else EXP0_V2_ARMS
    cfg = build_model_config(
        "looped_hnet1_smol_v3",
        total_steps=200,
        depth_mode=depth_mode,
        v3_overrides=v3_overrides,
        cpu_smoke=cpu_smoke,
    )
    model = LoopedHNetSmolModel(cfg)
    bundle = _load_corpora_and_eval(corpora_dir=corpora_dir, cpu_smoke=cpu_smoke)
    sampler = _dp.PackedBatchSampler(
        bundle.get_split("mixed", "train"),
        batch_size=int(cfg.batch_size),
        seq_len=int(cfg.seq_len),
        bpe=None,
        seed=1090,
    )
    use_emb_seg = device == "cuda"
    warmup_n = 1 if cpu_smoke else 6
    timed_n = 2 if cpu_smoke else (int(profile_steps) if profile_arm else 20)
    depth_rng = np.random.default_rng(10901)
    batches_np = [
        model.prepare_batch_numpy(
            sampler.next_batch(),
            use_embedding_segments=use_emb_seg,
            depth_rng=depth_rng,
            training=True,
        )
        for _ in range(warmup_n + timed_n)
    ]

    rows: dict[str, Any] = {}
    for arm in arms:
        spec = optimizer_spec(arm)
        t0 = time.perf_counter()
        tr = make_trainer_for_arm(
            model,
            arm,
            device=device,
            seed=0,
            name=f"exp0_v2_{arm}",
            enable_pdl=enable_pdl,
            act_grad_dtype=act_grad_dtype,
        )
        build_s = time.perf_counter() - t0

        for b in batches_np[:warmup_n]:
            tr.step(b)
        if device == "cuda":
            sleek.cuda.synchronize()

        t_start = time.perf_counter()
        losses: list[float] = []
        for b in batches_np[warmup_n : warmup_n + timed_n]:
            losses.append(float(tr.step(b)))
        if device == "cuda":
            sleek.cuda.synchronize()
        wall_ms = (time.perf_counter() - t_start) * 1000.0 / max(1, timed_n)

        vram = _compute_static_vram_breakdown(tr)
        info: dict[str, Any] = {
            "arm": arm,
            "model": "looped_hnet1_smol_v3",
            "depth_mode": str(cfg.depth_mode),
            "split_dt_proj": bool(cfg.split_dt_proj),
            "reset_ssd_on_doc": bool(cfg.reset_ssd_on_doc),
            "keep_residual_2d": bool(cfg.keep_residual_2d),
            "enable_pdl": bool(enable_pdl),
            "act_grad_dtype": str(act_grad_dtype),
            "params": int(tr.optimizer.total_params),
            "num_param_tensors": len(tr.params),
            "build_s": round(build_s, 3),
            "step_ms": round(wall_ms, 3),
            "step_wall_ms": round(wall_ms, 3),
            "final_loss": round(float(losses[-1]), 4),
            "cautious_mode": (str(spec.get("cautious_mode", "per_tensor")) if spec.get("use_cautious") else None),
            **vram,
        }
        if isinstance(tr.optimizer, ZipSRAdamW):
            caut_active = [nm for nm in tr.optimizer.param_names if tr.optimizer._use_cautious_for(nm)]
            caut_exempt = [nm for nm in tr.optimizer.param_names if nm not in caut_active]
            info["zipsr_fp32_params"] = len(tr.optimizer._fp32_names)
            info["zipsr_4bit_params"] = len(tr.optimizer._zipsr_names)
            info["cautious_active_params"] = len(caut_active)
            info["cautious_exempt_params"] = len(caut_exempt)

        if device == "cuda" and tr.runner is not None:
            g_train = getattr(tr.runner, "train_graph", None)
            ginfo = g_train.to_dict() if g_train is not None else {}
            info["pdl_edges"] = int(ginfo.get("pdl_edges", 0))
            info["graph_nodes"] = _graph_nodes_from_dict(ginfo)
            if g_train is not None:
                pdl_step_ms = _time_existing_graph_cold_l2(
                    g_train,
                    warmup=3,
                    reps=20,
                    flush_l2_mb=flush_l2_mb,
                )
                info["step_graph_cold_l2_ms"] = round(float(pdl_step_ms), 3)
                info["step_ms"] = round(float(pdl_step_ms), 3)

            grads = tr.runner.grads() if callable(getattr(tr.runner, "grads", None)) else None
            if isinstance(grads, dict) and grads:
                opt = tr.optimizer
                opt.prepare(grads)
                info["optimizer_kernel_launches"] = len(getattr(opt, "_bound_updates", []))
                info["clip_uses_fused"] = bool(getattr(opt, "_clip_uses_fused", False))
                info["clip_launches"] = len(getattr(opt, "_bound_clip_ops", []))

                cg_opt = sleek.cuda.CUDAGraph()
                with sleek.cuda.graph(cg_opt):
                    opt.step(grads)
                if enable_pdl and sleek.cuda.graph_capabilities().get("pdl_edges", False):
                    cg_opt.upgrade_pdl_edges()
                opt_ginfo = cg_opt.to_dict()
                info["opt_graph_nodes"] = _graph_nodes_from_dict(opt_ginfo)
                info["opt_graph_pdl_edges"] = int(opt_ginfo.get("pdl_edges", 0))

                if getattr(opt, "_bound_clip_ops", None):
                    t_clip = sleek.cuda.time_graph(
                        lambda _o=opt: _o._launch_clip_ops(),
                        warmup=5,
                        reps=30,
                        flush_l2_mb=flush_l2_mb,
                    )
                    info["clip_only_us"] = round(float(t_clip.median_us), 2)
                else:
                    info["clip_only_us"] = 0.0

                t_cold = sleek.cuda.time_graph(
                    lambda _o=opt, _g=grads: _o.step(_g),
                    warmup=5,
                    reps=30,
                    flush_l2_mb=flush_l2_mb,
                )
                t_warm = sleek.cuda.time_graph(
                    lambda _o=opt, _g=grads: _o.step(_g),
                    warmup=5,
                    reps=30,
                    flush_l2_mb=0,
                )
                info["opt_only_cold_l2_us"] = round(float(t_cold.median_us), 2)
                info["opt_only_warm_l2_us"] = round(float(t_warm.median_us), 2)
                del cg_opt

        print(
            f"[exp0_v2] {arm:38s} step={info['step_ms']:6.2f} ms | "
            f"clip={info.get('clip_only_us', 0.0):6.1f} us | "
            f"opt_cold={info.get('opt_only_cold_l2_us', 0.0):7.1f} us | "
            f"vram={info['total_static_vram_mib']:6.1f} MiB "
            f"(p={info['params_mib']:.1f} g={info['grads_mib']:.1f} "
            f"o={info['opt_mib']:.1f} s={info['slab_mib']:.1f}) | "
            f"nodes={info.get('graph_nodes', 0)}/{info.get('opt_graph_nodes', 0)} "
            f"pdl={info.get('pdl_edges', 0)}/{info.get('opt_graph_pdl_edges', 0)}"
        )
        rows[arm] = info
        _cleanup_gpu(device, tr)

    receipt = {
        "schema_version": 2,
        "updated_utc": _utc_now(),
        "experiment": "exp0_v2_hw_profile",
        "device": device,
        "cpu_smoke": cpu_smoke,
        "depth_mode": str(cfg.depth_mode),
        "v3_overrides": dict(v3_overrides or {}),
        "enable_pdl": bool(enable_pdl),
        "act_grad_dtype": str(act_grad_dtype),
        "flush_l2_mb": int(flush_l2_mb),
        "arms": rows,
    }
    if profile_arm is None:
        atomic_write_json(out_dir / RECEIPT_FILES["exp0_v2"], receipt)
    return receipt


# ---------------------------------------------------------------------------
# Shared Multi-Seed Training Runner (Trainer.reset_weights + set_seed Reuse)
# ---------------------------------------------------------------------------


def _run_seed_on_reused_trainer(
    *,
    tr: ag.Trainer,
    eval_runner: Any,
    model: LoopedHNetSmolModel,
    run_id: str,
    model_key: str,
    arm: str,
    seed: int,
    reuse_reset: bool,
    total_steps: int,
    eval_steps: Sequence[int],
    probe_every: int,
    data: Any,
    eval_batches: dict[str, list[Any]],
    probe_batches_np: Sequence[dict[str, np.ndarray]],
    device: str,
    wsd_decay_fraction: float,
) -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    cfg = model.cfg
    spec = optimizer_spec(arm)
    lr_mult = float(spec.get("lr_mult", 1.0))
    tok = None if cfg.is_byte_level else data.get_bpe("mixed")
    use_emb_seg = device == "cuda"

    if reuse_reset:
        init_np = model.init_params(seed=int(seed))
        tr.reset_weights(
            init_np,
            reset_optimizer=True,
            lr=float(cfg.peak_lr) * lr_mult,
            lr_schedule=_make_scaled_lr_schedule(model, lr_mult),
            seed=int(seed) + 17,
        )
    elif hasattr(tr.optimizer, "set_seed"):
        tr.optimizer.set_seed(int(seed) + 17)

    eval_runner.load_params(_extract_params_numpy(tr))

    sampler = _dp.PackedBatchSampler(
        data.get_split("mixed", "train"),
        batch_size=int(cfg.batch_size),
        seq_len=int(cfg.seq_len),
        bpe=tok,
        seed=int(seed) + 10900,
    )
    eval_set = {int(s) for s in eval_steps}
    learning_curve: list[dict[str, Any]] = []

    if 0 in eval_set:
        ev0 = _eval_batches(eval_runner, model, eval_batches["mixed_val"], device=device)
        learning_curve.append({"step": 0, "lr": float(tr.optimizer.lr), **ev0})

    prev_bmask: np.ndarray | None = None
    prev_peff: np.ndarray | None = None
    router_flip_history: list[dict[str, Any]] = []
    f_trajectory: list[dict[str, Any]] = []
    peak_midrun_overflow_frac = 0.0
    peak_midrun_overflow_step = 0

    if cfg.is_hierarchical and probe_every > 0:
        snap0 = _probe_router_snapshot(eval_runner, model, probe_batches_np)
        prev_bmask = snap0["b_mask"]
        prev_peff = snap0["p_eff"]
        ovf0 = _effective_overflow_frac(snap0)
        router_flip_history.append(
            {
                "step": 0,
                "F": round(snap0["F"], 5),
                "G": round(snap0["G"], 5),
                "p_std": round(snap0["p_std"], 5),
                "overflow_rate": round(snap0["overflow_frac_nonempty"], 5),
                "overflow_frac_nonempty": round(snap0["overflow_frac_nonempty"], 5),
                "overflow_frac_full_rows": (
                    round(float(snap0["overflow_frac_full_rows"]), 5)
                    if snap0["overflow_frac_full_rows"] is not None
                    else None
                ),
                "boundary_flip_rate": 0.0,
                "p_eff_abs_delta": 0.0,
            }
        )
        f_trajectory.append(
            {
                "step": 0,
                "F": round(snap0["F"], 5),
                "G": round(snap0["G"], 5),
                "overflow_frac_full_rows": (
                    round(float(snap0["overflow_frac_full_rows"]), 5)
                    if snap0["overflow_frac_full_rows"] is not None
                    else None
                ),
                "overflow_frac_nonempty": round(snap0["overflow_frac_nonempty"], 5),
            }
        )
        if ovf0 > peak_midrun_overflow_frac:
            peak_midrun_overflow_frac = ovf0
            peak_midrun_overflow_step = 0

    nan_count = 0
    spike_count = 0
    ema_loss: float | None = None
    decay_start = round(total_steps * (1.0 - wsd_decay_fraction))
    decay_losses: list[float] = []
    last500_losses: list[float] = []
    train_step_wall = 0.0

    prefetcher = _V3BatchPrefetcher(
        sampler,
        model,
        use_embedding_segments=use_emb_seg,
        total_steps=int(total_steps),
        seed=int(seed) + 20900,
        maxsize=4,
    )
    try:
        for step in range(1, int(total_steps) + 1):
            _pb, b_np = prefetcher.next_item()
            ts0 = time.perf_counter()
            loss = float(tr.step(b_np))
            if device == "cuda":
                sleek.cuda.synchronize()
            train_step_wall += time.perf_counter() - ts0

            if not math.isfinite(loss):
                nan_count += 1
            else:
                if ema_loss is not None and step > 50 and loss > 1.5 * ema_loss:
                    spike_count += 1
                ema_loss = loss if ema_loss is None else (0.95 * ema_loss + 0.05 * loss)
                if step >= decay_start:
                    decay_losses.append(loss)
                if step > int(total_steps) - 500:
                    last500_losses.append(loss)

            need_probe = bool(
                cfg.is_hierarchical and probe_every > 0 and (step % probe_every == 0 or step == total_steps)
            )
            need_eval = step in eval_set
            if need_probe or need_eval:
                cur_p = _extract_params_numpy(tr)
                eval_runner.load_params(cur_p)

            if need_probe:
                snap = _probe_router_snapshot(eval_runner, model, probe_batches_np)
                vm = snap["valid_mask"]
                if prev_bmask is not None and np.any(vm):
                    flip_rate = float(np.mean(snap["b_mask"][vm] != prev_bmask[vm]))
                else:
                    flip_rate = 0.0
                if prev_peff is not None and np.any(vm):
                    p_delta = float(np.mean(np.abs(snap["p_eff"][vm] - prev_peff[vm])))
                else:
                    p_delta = 0.0
                prev_bmask = snap["b_mask"]
                prev_peff = snap["p_eff"]
                ovf_cur = _effective_overflow_frac(snap)
                if ovf_cur > peak_midrun_overflow_frac:
                    peak_midrun_overflow_frac = ovf_cur
                    peak_midrun_overflow_step = step
                router_flip_history.append(
                    {
                        "step": step,
                        "F": round(snap["F"], 5),
                        "G": round(snap["G"], 5),
                        "p_std": round(snap["p_std"], 5),
                        "overflow_rate": round(snap["overflow_frac_nonempty"], 5),
                        "overflow_frac_nonempty": round(snap["overflow_frac_nonempty"], 5),
                        "overflow_frac_full_rows": (
                            round(float(snap["overflow_frac_full_rows"]), 5)
                            if snap["overflow_frac_full_rows"] is not None
                            else None
                        ),
                        "boundary_flip_rate": round(flip_rate, 6),
                        "p_eff_abs_delta": round(p_delta, 6),
                    }
                )
                f_trajectory.append(
                    {
                        "step": step,
                        "F": round(snap["F"], 5),
                        "G": round(snap["G"], 5),
                        "overflow_frac_full_rows": (
                            round(float(snap["overflow_frac_full_rows"]), 5)
                            if snap["overflow_frac_full_rows"] is not None
                            else None
                        ),
                        "overflow_frac_nonempty": round(snap["overflow_frac_nonempty"], 5),
                    }
                )

            if need_eval:
                ev = _eval_batches(eval_runner, model, eval_batches["mixed_val"], device=device)
                if cfg.is_hierarchical:
                    ovf_ev = _effective_overflow_frac(ev)
                    if ovf_ev > peak_midrun_overflow_frac:
                        peak_midrun_overflow_frac = ovf_ev
                        peak_midrun_overflow_step = step
                learning_curve.append(
                    {
                        "step": step,
                        "lr": float(tr.optimizer.lr),
                        "train_ema_loss": round(float(ema_loss or 0.0), 5),
                        **ev,
                    }
                )
    finally:
        prefetcher.close()

    # Final full multi-domain all-batch masked eval
    final_p = _extract_params_numpy(tr)
    eval_runner.load_params(final_p)
    eval_domains: dict[str, Any] = {}
    for dk, b_list in eval_batches.items():
        eval_domains[dk] = _eval_batches(eval_runner, model, b_list, device=device)

    total_wall = time.perf_counter() - t_wall0
    ms_per_step = (train_step_wall * 1000.0) / max(1, int(total_steps))

    flips_post = [r["boundary_flip_rate"] for r in router_flip_history if r["step"] > 0]
    flips_late = [r["boundary_flip_rate"] for r in router_flip_history if r["step"] >= int(total_steps * 0.5)]
    p_deltas_late = [r["p_eff_abs_delta"] for r in router_flip_history if r["step"] >= int(total_steps * 0.5)]

    vram_info = _compute_static_vram_breakdown(tr)
    graph_nodes = 0
    pdl_edges = 0
    if device == "cuda" and tr.runner is not None:
        g_train = getattr(tr.runner, "train_graph", None)
        if g_train is not None:
            ginfo = g_train.to_dict()
            graph_nodes = _graph_nodes_from_dict(ginfo)
            pdl_edges = int(ginfo.get("pdl_edges", 0))

    mv = eval_domains["mixed_val"]
    final_ovf_full = mv.get("overflow_frac_full_rows") if cfg.is_hierarchical else None
    final_ovf_nonempty = mv.get("overflow_frac_nonempty") if cfg.is_hierarchical else None
    if cfg.is_hierarchical:
        ovf_fin = _effective_overflow_frac(mv)
        if ovf_fin > peak_midrun_overflow_frac:
            peak_midrun_overflow_frac = ovf_fin
            peak_midrun_overflow_step = int(total_steps)

    rec: dict[str, Any] = {
        "run_id": run_id,
        "model": model_key,
        "depth_mode": str(cfg.depth_mode),
        "arm": arm,
        "seed": int(seed),
        "optimizer_seed": int(getattr(tr.optimizer, "seed", int(seed) + 17)),
        "reused_trainer_graph": bool(reuse_reset),
        "params": int(tr.optimizer.total_params),
        "num_param_tensors": len(tr.params),
        "steps": int(total_steps),
        "ms_per_step": round(ms_per_step, 3),
        "train_wall_s": round(train_step_wall, 2),
        "total_wall_s": round(total_wall, 2),
        "graph_nodes": int(graph_nodes),
        "pdl_edges": int(pdl_edges),
        "nan_count": int(nan_count),
        "spike_count": int(spike_count),
        "final_train_ema_loss": round(float(ema_loss or 0.0), 5),
        "decay_window_train_mean": round(float(np.mean(decay_losses)), 5) if decay_losses else None,
        "decay_window_train_std": round(float(sample_std(decay_losses)), 5) if decay_losses else None,
        "last500_train_mean": round(float(np.mean(last500_losses)), 5) if last500_losses else None,
        "last500_train_std": round(float(sample_std(last500_losses)), 5) if last500_losses else None,
        "vram": vram_info,
        "params_mib": vram_info["params_mib"],
        "grads_mib": vram_info["grads_mib"],
        "opt_mib": vram_info["opt_mib"],
        "slab_mib": vram_info["slab_mib"],
        "total_static_vram_mib": vram_info["total_static_vram_mib"],
        "eval": eval_domains,
        "learning_curve": learning_curve,
        "final_overflow_frac_full_rows": (
            round(float(final_ovf_full), 6) if final_ovf_full is not None else None
        ),
        "final_overflow_frac_nonempty": (
            round(float(final_ovf_nonempty), 6) if final_ovf_nonempty is not None else None
        ),
        "peak_midrun_overflow_frac": (
            round(float(peak_midrun_overflow_frac), 6) if cfg.is_hierarchical else None
        ),
        "peak_midrun_overflow_step": (int(peak_midrun_overflow_step) if cfg.is_hierarchical else None),
        "f_trajectory": f_trajectory if cfg.is_hierarchical else [],
        "router_flip_summary": (
            {
                "mean_flip_rate_all": round(float(np.mean(flips_post)), 6) if flips_post else 0.0,
                "mean_flip_rate_second_half": round(float(np.mean(flips_late)), 6) if flips_late else 0.0,
                "max_flip_rate": round(float(np.max(flips_post)), 6) if flips_post else 0.0,
                "mean_p_eff_delta_second_half": round(float(np.mean(p_deltas_late)), 6) if p_deltas_late else 0.0,
            }
            if cfg.is_hierarchical
            else None
        ),
        "router_flip_history": router_flip_history if cfg.is_hierarchical else [],
    }

    flip_s = (
        f" flip2h={rec['router_flip_summary']['mean_flip_rate_second_half']:.4f}"
        if rec["router_flip_summary"]
        else ""
    )
    ovf_s = ""
    if cfg.is_hierarchical and "F" in mv:
        ovf_show = _effective_overflow_frac(mv)
        ovf_s = f" F={mv['F']:.3f} ovf_fin={100*ovf_show:.1f}% ovf_pk={100*peak_midrun_overflow_frac:.1f}%"
    print(
        f"[{run_id}] DONE bpb={mv['bpb']:.4f} "
        f"(fw={eval_domains.get('fineweb_val', {}).get('bpb', 0.0):.4f} "
        f"code={eval_domains.get('nemotron_code_val', {}).get('bpb', 0.0):.4f} "
        f"wiki={eval_domains.get('enwik8_val', {}).get('bpb', 0.0):.4f}){ovf_s}{flip_s} "
        f"vram={vram_info['total_static_vram_mib']:.1f}MiB opt={vram_info['optimizer_bytes_per_param']:.2f}B/p "
        f"{ms_per_step:.1f}ms/st wall={total_wall:.1f}s"
    )
    return rec


def _aggregate_seed_summary(runs: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for rec in runs.values():
        key = f"{rec['model']}__{rec['arm']}"
        grouped.setdefault(key, []).append(rec)
    out: dict[str, dict[str, Any]] = {}
    for key, items in sorted(grouped.items()):
        items_sorted = sorted(items, key=lambda r: int(r.get("seed", 0)))
        bpbs = [float(r["eval"]["mixed_val"]["bpb"]) for r in items_sorted if "eval" in r and "mixed_val" in r["eval"]]
        entry: dict[str, Any] = {
            "model": items_sorted[0]["model"],
            "arm": items_sorted[0]["arm"],
            "seeds": [int(r["seed"]) for r in items_sorted],
            "num_seeds": len(items_sorted),
            "mixed_val_bpb_mean": round(float(np.mean(bpbs)), 5) if bpbs else None,
            "mixed_val_bpb_std": round(float(sample_std(bpbs)), 5) if bpbs else None,
        }
        ovfs = [
            float(r["final_overflow_frac_full_rows"])
            for r in items_sorted
            if r.get("final_overflow_frac_full_rows") is not None
        ]
        pks = [
            float(r["peak_midrun_overflow_frac"])
            for r in items_sorted
            if r.get("peak_midrun_overflow_frac") is not None
        ]
        if ovfs:
            entry["final_overflow_frac_full_rows_mean"] = round(float(np.mean(ovfs)), 5)
            entry["final_overflow_frac_full_rows_max"] = round(float(np.max(ovfs)), 5)
        if pks:
            entry["peak_midrun_overflow_frac_mean"] = round(float(np.mean(pks)), 5)
            entry["peak_midrun_overflow_frac_max"] = round(float(np.max(pks)), 5)
        out[key] = entry
    return out


def _execute_multiseed_sweep(
    *,
    tag: str,
    experiment_name: str,
    receipt_path: Path,
    jobs: list[tuple[str, str, str, int]],
    total_steps: int,
    eval_steps: Sequence[int],
    probe_every: int,
    data: Any,
    device: str,
    cpu_smoke: bool,
    resume: bool,
    worker_id: int,
    num_workers: int,
    depth_mode: str,
    v3_overrides: Mapping[str, Any] | None,
    enable_pdl: bool,
    act_grad_dtype: str,
    bpe_vocab: int,
    wsd_decay_fraction: float,
) -> dict[str, Any]:
    """Group multi-seed jobs by ``(model, arm)`` and reuse one ``Trainer`` via ``reset_weights``."""
    existing = (
        json.loads(receipt_path.read_text(encoding="utf-8")).get("runs", {})
        if (resume and receipt_path.exists())
        else {}
    )
    # Group by (model_key, arm) preserving canonical order
    groups: list[tuple[tuple[str, str], list[tuple[str, int]]]] = []
    group_map: dict[tuple[str, str], list[tuple[str, int]]] = {}
    for rid, m_key, arm, seed in jobs:
        gk = (m_key, arm)
        if gk not in group_map:
            group_map[gk] = []
            groups.append((gk, group_map[gk]))
        group_map[gk].append((rid, seed))

    # Shard by (model, arm) group when possible so every worker reuses Trainer across seeds
    if len(groups) >= max(1, num_workers):
        my_groups = [g for idx, g in enumerate(groups) if idx % max(1, num_workers) == worker_id]
    else:
        my_groups = []
        flat_idx = 0
        for gk, seed_items in groups:
            kept: list[tuple[str, int]] = []
            for item in seed_items:
                if flat_idx % max(1, num_workers) == worker_id:
                    kept.append(item)
                flat_idx += 1
            if kept:
                my_groups.append((gk, kept))

    for (m_key, arm), seed_items in my_groups:
        pending = [(rid, sd) for rid, sd in seed_items if not (resume and rid in existing)]
        if not pending:
            for rid, _sd in seed_items:
                print(f"[{tag}] SKIP {rid} (cached)")
            continue

        cfg = build_model_config(
            m_key,
            total_steps=total_steps,
            wsd_decay_fraction=wsd_decay_fraction,
            depth_mode=depth_mode,
            v3_overrides=v3_overrides,
            bpe_vocab=bpe_vocab,
            cpu_smoke=cpu_smoke,
        )
        model = LoopedHNetSmolModel(cfg)
        use_emb_seg = device == "cuda"
        eval_batches = _build_eval_batches(model, data, cpu_smoke=cpu_smoke)
        probe_batches = eval_batches["mixed_val"][: (1 if cpu_smoke else 2)]
        probe_batches_np = [
            model.prepare_batch_numpy(pb, use_embedding_segments=use_emb_seg, training=False)
            for pb in probe_batches
        ]

        _first_rid, first_seed = pending[0]
        tr = make_trainer_for_arm(
            model,
            arm,
            device=device,
            seed=first_seed,
            name=f"{tag}_{m_key}_{arm}",
            enable_pdl=enable_pdl,
            act_grad_dtype=act_grad_dtype,
        )
        eval_runner = ForwardEvalRunner(
            model,
            _extract_params_numpy(tr),
            batch_size=int(cfg.batch_size),
            device=device,
            dtype=("bfloat16" if device == "cuda" else "float32"),
        )
        try:
            for s_idx, (rid, seed) in enumerate(pending):
                print(
                    f"[{tag}] RUN {rid} (model={m_key}, arm={arm}, seed={seed}, steps={total_steps}, "
                    f"reuse_graph={s_idx > 0}, worker={worker_id}/{num_workers})"
                )
                rec = _run_seed_on_reused_trainer(
                    tr=tr,
                    eval_runner=eval_runner,
                    model=model,
                    run_id=rid,
                    model_key=m_key,
                    arm=arm,
                    seed=seed,
                    reuse_reset=(s_idx > 0),
                    total_steps=total_steps,
                    eval_steps=eval_steps,
                    probe_every=probe_every,
                    data=data,
                    eval_batches=eval_batches,
                    probe_batches_np=probe_batches_np,
                    device=device,
                    wsd_decay_fraction=wsd_decay_fraction,
                )

                def _mutate(doc: dict[str, Any], _rid: str = rid, _rec: dict[str, Any] = rec) -> dict[str, Any]:
                    doc.setdefault("schema_version", 2)
                    doc["updated_utc"] = _utc_now()
                    doc["experiment"] = experiment_name
                    doc["device"] = device
                    doc["steps"] = int(total_steps)
                    doc["wsd_decay_fraction"] = float(wsd_decay_fraction)
                    doc["depth_mode"] = str(depth_mode)
                    doc["v3_overrides"] = dict(v3_overrides or {})
                    doc["enable_pdl"] = bool(enable_pdl)
                    doc["act_grad_dtype"] = str(act_grad_dtype)
                    runs_map = doc.setdefault("runs", {})
                    runs_map[_rid] = _rec
                    doc["seed_summary"] = _aggregate_seed_summary(runs_map)
                    return doc

                locked_update_receipt(receipt_path, _mutate)
        finally:
            _cleanup_gpu(device, eval_runner, tr)

    return json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}


# ---------------------------------------------------------------------------
# Exp A v2: H-Net Router Precision & Cautious-Masking Exemption (3 Seeds)
# ---------------------------------------------------------------------------


def run_exp_a_v2(
    *,
    out_dir: Path,
    device: str,
    cpu_smoke: bool,
    corpora_dir: Path = DEFAULT_CORPORA_DIR,
    steps_override: int | None = None,
    seeds: Sequence[int] | None = None,
    depth_mode: str = DEFAULT_DEPTH_MODE,
    v3_overrides: Mapping[str, Any] | None = None,
    enable_pdl: bool = True,
    act_grad_dtype: str = DEFAULT_ACT_GRAD_DTYPE,
    resume: bool = False,
    worker_id: int = 0,
    num_workers: int = 1,
    only_runs: set[str] | None = None,
) -> dict[str, Any]:
    receipt_path = out_dir / RECEIPT_FILES["exp_a_v2"]
    total_steps = 4 if cpu_smoke else (int(steps_override) if steps_override else 3000)
    eval_steps = (0, 2, 4) if cpu_smoke else (0, 500, 1000, 1500, 2000, 2500, total_steps)
    probe_every = 2 if cpu_smoke else 100
    eff_seeds = parse_seeds(seeds, cpu_smoke=cpu_smoke)
    data = _load_corpora_and_eval(corpora_dir=corpora_dir, cpu_smoke=cpu_smoke)

    models = ("looped_hnet1_smol_v3",) if cpu_smoke else EXP_A_V2_MODELS
    arms = (
        ("adamw_fp32_master", "adamw_fp32_2x_lr", "zipsr_cautious_pt_router_exempt", "zipsr_cautious_bc_router_exempt")
        if cpu_smoke
        else EXP_A_V2_ARMS
    )
    jobs = [(f"expa_v2_{m}_{a}_s{s}", m, a, s) for m in models for a in arms for s in eff_seeds]
    if only_runs:
        jobs = [j for j in jobs if j[0] in only_runs]

    return _execute_multiseed_sweep(
        tag="exp_a_v2",
        experiment_name="exp_a_v2_router_cautious",
        receipt_path=receipt_path,
        jobs=jobs,
        total_steps=total_steps,
        eval_steps=eval_steps,
        probe_every=probe_every,
        data=data,
        device=device,
        cpu_smoke=cpu_smoke,
        resume=resume,
        worker_id=worker_id,
        num_workers=num_workers,
        depth_mode=depth_mode,
        v3_overrides=v3_overrides,
        enable_pdl=enable_pdl,
        act_grad_dtype=act_grad_dtype,
        bpe_vocab=4096,
        wsd_decay_fraction=0.20,
    )


# ---------------------------------------------------------------------------
# Exp B v2: Looped Shared-Weight Late-Stage Diffusion Floor (3 Seeds, 5k)
# ---------------------------------------------------------------------------


def run_exp_b_v2(
    *,
    out_dir: Path,
    device: str,
    cpu_smoke: bool,
    corpora_dir: Path = DEFAULT_CORPORA_DIR,
    steps_override: int | None = None,
    seeds: Sequence[int] | None = None,
    bpe_vocab: int = 4096,
    depth_mode: str = DEFAULT_DEPTH_MODE,
    v3_overrides: Mapping[str, Any] | None = None,
    enable_pdl: bool = True,
    act_grad_dtype: str = DEFAULT_ACT_GRAD_DTYPE,
    resume: bool = False,
    worker_id: int = 0,
    num_workers: int = 1,
    only_runs: set[str] | None = None,
) -> dict[str, Any]:
    receipt_path = out_dir / RECEIPT_FILES["exp_b_v2"]
    total_steps = 4 if cpu_smoke else (int(steps_override) if steps_override else 5000)
    if cpu_smoke:
        eval_steps: tuple[int, ...] = (0, 2, 4)
    elif total_steps == 5000:
        eval_steps = (0, 500, 1000, 2000, 3000, 3500, 4000, 4250, 4500, 4750, 5000)
    else:
        d0 = round(total_steps * 0.8)
        eval_steps = tuple(sorted({0, d0 // 2, d0, d0 + (total_steps - d0) // 2, total_steps}))
    probe_every = 2 if cpu_smoke else 250
    eff_seeds = parse_seeds(seeds, cpu_smoke=cpu_smoke)
    data = _load_corpora_and_eval(corpora_dir=corpora_dir, cpu_smoke=cpu_smoke, bpe_vocab=int(bpe_vocab))

    models = ("looped_hnet1_smol_v3",) if cpu_smoke else EXP_B_V2_MODELS
    arms = (
        ("adamw_fp32_master", "zipsr_bf16_int8_kahan", "zipsr_cautious_kahan_pt_router_exempt")
        if cpu_smoke
        else EXP_B_V2_ARMS
    )
    jobs = [(f"expb_v2_{m}_{a}_s{s}", m, a, s) for m in models for a in arms for s in eff_seeds]
    if only_runs:
        jobs = [j for j in jobs if j[0] in only_runs]

    return _execute_multiseed_sweep(
        tag="exp_b_v2",
        experiment_name="exp_b_v2_diffusion_floor",
        receipt_path=receipt_path,
        jobs=jobs,
        total_steps=total_steps,
        eval_steps=eval_steps,
        probe_every=probe_every,
        data=data,
        device=device,
        cpu_smoke=cpu_smoke,
        resume=resume,
        worker_id=worker_id,
        num_workers=num_workers,
        depth_mode=depth_mode,
        v3_overrides=v3_overrides,
        enable_pdl=enable_pdl,
        act_grad_dtype=act_grad_dtype,
        bpe_vocab=int(bpe_vocab),
        wsd_decay_fraction=0.20,
    )


# ---------------------------------------------------------------------------
# Exp C v2: $0.00 CPU 3B Dual-Grad VRAM Matrix + Official BF16 ArchProfile Check
# ---------------------------------------------------------------------------


def _run_blackbox_archprofile_check() -> dict[str, Any]:
    """Run black-box official ``ArchProfile`` check in ``sleek-ref`` with BF16 weights & ``emb_state_fp32=True``."""
    ref_py = Path("/data/agent/sleek/venvs/sleek-ref/bin/python")
    overlay = Path("/data/agent/sleek/venvs/zipsr-main-overlay")
    if not ref_py.is_file() or not overlay.is_dir():
        return {"available": False, "reason": "sleek-ref or zipsr-main-overlay missing"}

    probe_code = """
import inspect, json, torch
import torch.nn as nn
import zipsr_adamw

class HNetRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_q = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
        self.W_k = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)

class MiniHNetBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.byte_embed = nn.Embedding(256, 256, dtype=torch.bfloat16)
        self.s0_enc0_norm = nn.RMSNorm(256, dtype=torch.bfloat16)
        self.s0_enc0_in_proj = nn.Linear(256, 512, bias=False, dtype=torch.bfloat16)
        self.s0_enc0_A_log = nn.Parameter(torch.zeros(8, dtype=torch.float32))
        self.s0_enc0_D = nn.Parameter(torch.ones(8, dtype=torch.float32))
        self.s0_enc0_dt_bias = nn.Parameter(torch.zeros(8, dtype=torch.float32))
        self.s0_router = HNetRouter()
        self.core_l0_wq = nn.Linear(512, 512, bias=False, dtype=torch.bfloat16)
        self.core_l0_wup = nn.Linear(512, 1024, bias=False, dtype=torch.bfloat16)
        self.core_l0_norm1 = nn.RMSNorm(512, dtype=torch.bfloat16)
        self.final_norm = nn.RMSNorm(256, dtype=torch.bfloat16)
        self.lm_head = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)

profile = zipsr_adamw.ArchProfile(
    name="hnet_smol",
    embed_module_tokens=("byte_embed", "lm_head"),
    ssm_fp32_tokens=("A_log", "dt_bias", "D"),
    modality_fp32_tokens=("router", "s0_router", "s1_router"),
    cautious_exempt_tokens=("router", "s0_router", "s1_router"),
)
zipsr_adamw.register_arch_profile(profile, overwrite=True)

model = MiniHNetBlock()
zipsr_groups, aux_groups, _, _ = zipsr_adamw.split_zipsr_param_groups(
    model, lr=1e-3, profile=profile, emb_state_fp32=True,
)
all_groups = list(zipsr_groups) + list(aux_groups)
opt = zipsr_adamw.ZipSRAdamW(all_groups, lr=1e-3, use_cautious=True, use_triton=False)

groups_out = []
for gi, grp in enumerate(opt.param_groups):
    names = list(grp.get("param_names", []))
    dtypes = sorted({str(p.dtype) for p in grp["params"]})
    groups_out.append({
        "group_idx": gi,
        "fp32_state": bool(grp.get("fp32_state", False)),
        "cautious_exempt": bool(grp.get("cautious_exempt", False)),
        "weight_decay": float(grp.get("weight_decay", 0.0)),
        "dtypes": dtypes,
        "params": names,
    })
router_groups = [g for g in groups_out if any("router" in nm for nm in g["params"])]
embed_groups = [g for g in groups_out if any(t in nm for nm in g["params"] for t in ("byte_embed", "lm_head"))]
core_groups = [g for g in groups_out if any("core_l0_w" in nm for nm in g["params"])]
build_sig = inspect.signature(zipsr_adamw.build_zipsr_adamw)
print(json.dumps({
    "available": True,
    "zipsr_version": getattr(zipsr_adamw, "__version__", "?"),
    "arch_profile_registered": "hnet_smol",
    "weights_bfloat16": True,
    "emb_state_fp32": True,
    "build_zipsr_adamw_accepts_profile_kwarg": ("profile" in build_sig.parameters),
    "num_groups": len(groups_out),
    "groups": groups_out,
    "router_fp32_protected": all(
        g["fp32_state"] and g["cautious_exempt"] for g in router_groups
    ) and len(router_groups) > 0,
    "embed_fp32_and_cautious_exempt": all(
        g["fp32_state"] and g["cautious_exempt"] for g in embed_groups
    ) and len(embed_groups) > 0,
    "core_4bit_cautious": any(
        (not g["fp32_state"]) and (not g["cautious_exempt"]) and ("torch.bfloat16" in g["dtypes"])
        for g in core_groups
    ),
}))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{overlay}:{env.get('PYTHONPATH', '')}" if env.get("PYTHONPATH") else str(overlay)
    env.pop("SLEEK_DSL_BLOCK", None)
    proc = subprocess.run([str(ref_py), "-c", probe_code], capture_output=True, text=True, env=env, check=False)
    if proc.returncode != 0:
        return {"available": False, "returncode": proc.returncode, "stderr": proc.stderr[-1200:]}
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def run_exp_c_v2(
    *,
    out_dir: Path,
    cpu_smoke: bool,
    act_grad_dtype: str = DEFAULT_ACT_GRAD_DTYPE,
) -> dict[str, Any]:
    """Run ``$0.00`` CPU 3B dual-grad (FP32 & BF16) VRAM matrix + official BF16 ``ArchProfile`` check."""
    variants = (
        ("bpe_smol", "looped_hnet1_smol")
        if cpu_smoke
        else ("bpe_smol", "hnet1_smol", "looped_hnet1_smol", "looped_hnet2_smol")
    )
    opt_modes = ("adamw_fp32_master", "adamw_bf16_sr", "zipsr_bf16_int8_kahan", "zipsr_bf16_sr_noeco")

    cap_5090 = int(sleek.memory_plan.device_preset("rtx5090")["total_memory"])
    cap_b200 = int(sleek.memory_plan.device_preset("b200")["total_memory"])
    cap_5070ti = int(sleek.memory_plan.device_preset("rtx5070ti")["total_memory"])
    reserve_b = 512 << 20

    rows: list[dict[str, Any]] = []
    for var in variants:
        cfg = get_preset(var, "tiny_ci" if cpu_smoke else "smollm3_3b_plan")
        model = LoopedHNetSmolModel(cfg)
        p_specs = model.param_specs(dtype="bfloat16")
        b_specs = model.batch_specs(batch_size=1, use_embedding_segments=True)
        loss_fn = model.make_loss_fn(batch_size=1, dtype="bfloat16", use_embedding_segments=True, return_aux=False)
        pb = cfg.param_count_breakdown()

        # Trace ONCE per variant via ag.Trainer.plan_memory
        base_plan = ag.Trainer.plan_memory(
            loss_fn,
            param_specs=p_specs,
            batch_specs=b_specs,
            device="rtx5090",
            optimizer="adamw",
            master_weights=True,
            stochastic_rounding=False,
            max_grad_norm=1.0,
            act_grad_dtype=str(act_grad_dtype),
            reserve_bytes=reserve_b,
            name=f"r109_3b_{var}",
        )
        params_b = int(base_plan["params_bytes"])
        grads_fp32_b = int(base_plan["grads_bytes"])
        # BF16 gradients match param storage (2 B/p for BF16 weights, 4 B/p for native FP32 scalars)
        grads_bf16_b = sum(
            int(math.prod(sh)) * (4 if str(dt) == "float32" else 2) for sh, dt in p_specs.values()
        )
        slab_b = int(base_plan["slab_peak_bytes"])
        other_pers_b = (
            int(base_plan["total_accounted_bytes"])
            - int(base_plan["optimizer_state_bytes"])
            - params_b
            - grads_fp32_b
            - slab_b
        )

        for om in opt_modes:
            if om == "adamw_fp32_master":
                opt_b = ag.AdamW.estimate_state_bytes(p_specs, master_weights=True, max_grad_norm=1.0)
            elif om == "adamw_bf16_sr":
                opt_b = ag.AdamW.estimate_state_bytes(p_specs, master_weights=False, max_grad_norm=1.0)
            elif om == "zipsr_bf16_int8_kahan":
                opt_b = ZipSRAdamW.estimate_state_bytes(
                    p_specs,
                    max_grad_norm=1.0,
                    weight_mode="bf16_int8_kahan",
                    fp32_param_tokens=HNET_ROUTER_FP32_TOKENS,
                    promote_native_fp32=True,
                )
            else:
                opt_b = ZipSRAdamW.estimate_state_bytes(
                    p_specs,
                    max_grad_norm=1.0,
                    weight_mode="bf16_sr_noeco",
                    fp32_param_tokens=HNET_ROUTER_FP32_TOKENS,
                    promote_native_fp32=True,
                )

            tot_fp32_b = params_b + grads_fp32_b + opt_b + slab_b + other_pers_b
            tot_bf16_b = params_b + grads_bf16_b + opt_b + slab_b + other_pers_b

            row = {
                "variant": var,
                "optimizer": om,
                "unique_params": int(pb["total"]),
                "params_gb": round(params_b / 1e9, 3),
                "grads_fp32_gb": round(grads_fp32_b / 1e9, 3),
                "grads_bf16_gb": round(grads_bf16_b / 1e9, 3),
                "opt_gb": round(opt_b / 1e9, 3),
                "optimizer_gb": round(opt_b / 1e9, 3),
                "optimizer_bytes_per_param": round(opt_b / max(1, int(pb["total"])), 4),
                "slab_gb": round(slab_b / 1e9, 3),
                "slab_peak_gb": round(slab_b / 1e9, 3),
                "other_persistent_gb": round(other_pers_b / 1e9, 4),
                "total_fp32_grads_gb": round(tot_fp32_b / 1e9, 3),
                "total_bf16_grads_gb": round(tot_bf16_b / 1e9, 3),
                "fits_5090_fp32_grads": bool(tot_fp32_b + reserve_b <= cap_5090),
                "fits_5090_bf16_grads": bool(tot_bf16_b + reserve_b <= cap_5090),
                "fits_b200_fp32_grads": bool(tot_fp32_b + reserve_b <= cap_b200),
                "fits_b200_bf16_grads": bool(tot_bf16_b + reserve_b <= cap_b200),
                "fits_5070ti_fp32_grads": bool(tot_fp32_b + reserve_b <= cap_5070ti),
                "fits_5070ti_bf16_grads": bool(tot_bf16_b + reserve_b <= cap_5070ti),
            }
            rows.append(row)
            print(
                f"[exp_c_v2] {var:18s} {om:22s} | "
                f"p={row['params_gb']:5.2f} g32={row['grads_fp32_gb']:5.2f} g16={row['grads_bf16_gb']:5.2f} "
                f"opt={row['opt_gb']:6.3f} ({row['optimizer_bytes_per_param']:5.2f}B/p) slab={row['slab_gb']:5.2f} | "
                f"tot32={row['total_fp32_grads_gb']:6.2f}GB (5090={row['fits_5090_fp32_grads']}) "
                f"tot16={row['total_bf16_grads_gb']:6.2f}GB (5090={row['fits_5090_bf16_grads']})"
            )

    arch_check = _run_blackbox_archprofile_check()
    print(
        f"[exp_c_v2] Official ArchProfile (BF16 + emb_state_fp32=True): "
        f"available={arch_check.get('available')} "
        f"router_fp32={arch_check.get('router_fp32_protected')} "
        f"embed_fp32_exempt={arch_check.get('embed_fp32_and_cautious_exempt')} "
        f"core_4bit_cautious={arch_check.get('core_4bit_cautious')}"
    )
    receipt = {
        "schema_version": 2,
        "updated_utc": _utc_now(),
        "experiment": "exp_c_v2_vram_and_archprofile",
        "cpu_smoke": cpu_smoke,
        "act_grad_dtype": str(act_grad_dtype),
        "device_caps_gb": {
            "rtx5090_total_gb": round(cap_5090 / 1e9, 3),
            "rtx5090_usable_gb": round((cap_5090 - reserve_b) / 1e9, 3),
            "b200_total_gb": round(cap_b200 / 1e9, 3),
            "b200_usable_gb": round((cap_b200 - reserve_b) / 1e9, 3),
            "rtx5070ti_total_gb": round(cap_5070ti / 1e9, 3),
            "rtx5070ti_usable_gb": round((cap_5070ti - reserve_b) / 1e9, 3),
            "reserve_gb": round(reserve_b / 1e9, 3),
        },
        "vram_3b_matrix": rows,
        "official_archprofile_check": arch_check,
    }
    atomic_write_json(out_dir / RECEIPT_FILES["exp_c_v2"], receipt)
    return receipt


# Compatibility wrappers
run_exp_prof = run_exp0_v2
run_exp_a = run_exp_a_v2
run_exp_b = run_exp_b_v2
run_exp_c = run_exp_c_v2


# ---------------------------------------------------------------------------
# CLI Entrypoint + Multi-Worker Sharding
# ---------------------------------------------------------------------------


def _spawn_workers(argv_base: list[str], num_workers: int) -> int:
    procs: list[subprocess.Popen[Any]] = []
    for wid in range(num_workers):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            *argv_base,
            "--workers",
            str(num_workers),
            "--worker-id",
            str(wid),
            "--no-spawn",
        ]
        procs.append(subprocess.Popen(cmd))
    rc_max = 0
    for p in procs:
        rc = p.wait()
        if rc != 0:
            rc_max = rc
    return rc_max


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Round 109 v2: ZipSR-AdamW v2 x Strictly Causal Looped H-Net Smol v3")
    ap.add_argument(
        "--exp",
        default="all",
        help="Comma-separated: exp0_v2,exp_a_v2,exp_b_v2,exp_c_v2 (or aliases prof,a,b,c) or all",
    )
    ap.add_argument("--device", default=None, choices=("cpu", "cuda"))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--corpora-dir", type=Path, default=DEFAULT_CORPORA_DIR)
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--steps-override", type=int, default=None)
    ap.add_argument("--seeds", default=None, help="Comma-separated seeds (default 0,1,2; 0,1 in --cpu-smoke)")
    ap.add_argument("--bpe-vocab", type=int, default=4096, choices=(4096, 8192, 16384))
    ap.add_argument("--depth-mode", default=DEFAULT_DEPTH_MODE, choices=CAUSAL_V3_DEPTH_MODES)
    ap.add_argument("--v3-overrides", default=None, help="JSON object or k=v,... overrides for LoopedHNetSmol v3")
    ap.add_argument("--act-grad-dtype", default=DEFAULT_ACT_GRAD_DTYPE, choices=("bfloat16", "float32"))
    ap.add_argument("--disable-pdl", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--no-spawn", action="store_true")
    ap.add_argument("--only-runs", default=None)
    ap.add_argument("--profile-arm", default=None, help="Run single arm for nsys/ncu capture")
    ap.add_argument("--profile-steps", type=int, default=12)
    args = ap.parse_args(argv)

    raw_exps = (
        ["exp0_v2", "exp_a_v2", "exp_b_v2", "exp_c_v2"]
        if args.exp in ("all", "all_v2")
        else [e.strip() for e in args.exp.split(",") if e.strip()]
    )
    exps: list[str] = []
    for e in raw_exps:
        if e not in EXP_ALIASES:
            raise ValueError(f"Unknown experiment target: {e!r}; valid: {sorted(EXP_ALIASES)}")
        exps.append(EXP_ALIASES[e])

    device = (
        ("cpu" if args.cpu_smoke else ("cuda" if sleek.cuda.is_available() else "cpu"))
        if args.device is None
        else args.device
    )
    only_runs = {r.strip() for r in args.only_runs.split(",") if r.strip()} if args.only_runs else None
    v3_ov = parse_v3_overrides(args.v3_overrides)
    enable_pdl = not bool(args.disable_pdl)

    if args.workers > 1 and not args.no_spawn:
        if any(e in ("exp0_v2", "exp_c_v2") for e in exps):
            raise ValueError(
                "--workers > 1 is only allowed for training sweeps ('exp_a_v2', 'exp_b_v2'), "
                "not exclusive perf 'exp0_v2' or CPU 'exp_c_v2'"
            )
        fwd: list[str] = [
            "--exp",
            ",".join(exps),
            "--device",
            device,
            "--out-dir",
            str(args.out_dir),
            "--corpora-dir",
            str(args.corpora_dir),
            "--bpe-vocab",
            str(args.bpe_vocab),
            "--depth-mode",
            str(args.depth_mode),
            "--act-grad-dtype",
            str(args.act_grad_dtype),
        ]
        if args.cpu_smoke:
            fwd.append("--cpu-smoke")
        if args.steps_override is not None:
            fwd.extend(["--steps-override", str(args.steps_override)])
        if args.seeds is not None:
            fwd.extend(["--seeds", str(args.seeds)])
        if args.v3_overrides:
            fwd.extend(["--v3-overrides", str(args.v3_overrides)])
        if args.disable_pdl:
            fwd.append("--disable-pdl")
        if args.resume:
            fwd.append("--resume")
        if args.only_runs:
            fwd.extend(["--only-runs", args.only_runs])
        return _spawn_workers(fwd, int(args.workers))

    for e in exps:
        if e == "exp0_v2":
            run_exp0_v2(
                out_dir=args.out_dir,
                device=device,
                cpu_smoke=args.cpu_smoke,
                corpora_dir=args.corpora_dir,
                depth_mode=args.depth_mode,
                v3_overrides=v3_ov,
                enable_pdl=enable_pdl,
                act_grad_dtype=args.act_grad_dtype,
                profile_arm=args.profile_arm,
                profile_steps=args.profile_steps,
            )
        elif e == "exp_a_v2":
            run_exp_a_v2(
                out_dir=args.out_dir,
                device=device,
                cpu_smoke=args.cpu_smoke,
                corpora_dir=args.corpora_dir,
                steps_override=args.steps_override,
                seeds=parse_seeds(args.seeds, cpu_smoke=args.cpu_smoke),
                depth_mode=args.depth_mode,
                v3_overrides=v3_ov,
                enable_pdl=enable_pdl,
                act_grad_dtype=args.act_grad_dtype,
                resume=args.resume,
                worker_id=args.worker_id,
                num_workers=args.workers,
                only_runs=only_runs,
            )
        elif e == "exp_b_v2":
            run_exp_b_v2(
                out_dir=args.out_dir,
                device=device,
                cpu_smoke=args.cpu_smoke,
                corpora_dir=args.corpora_dir,
                steps_override=args.steps_override,
                seeds=parse_seeds(args.seeds, cpu_smoke=args.cpu_smoke),
                bpe_vocab=args.bpe_vocab,
                depth_mode=args.depth_mode,
                v3_overrides=v3_ov,
                enable_pdl=enable_pdl,
                act_grad_dtype=args.act_grad_dtype,
                resume=args.resume,
                worker_id=args.worker_id,
                num_workers=args.workers,
                only_runs=only_runs,
            )
        elif e == "exp_c_v2":
            run_exp_c_v2(
                out_dir=args.out_dir,
                cpu_smoke=args.cpu_smoke,
                act_grad_dtype=args.act_grad_dtype,
            )
        else:
            raise ValueError(f"Unknown experiment target: {e!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
