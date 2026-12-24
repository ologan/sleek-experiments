#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Round 108 Research Harness: ``ZipSR-AdamW`` x Looped / H-Net Smol.

100% PyTorch-free core (``SLEEK_DSL_BLOCK=torch`` clean; optional Exp C black-box
``ArchProfile`` check runs in a separate ``sleek-ref`` subprocess).

Experiments:
  - ``prof`` (exclusive ``--class perf``): Hardware profiling of ``ZipSR v4_ext`` PDL
    (``bf16_sr_noeco``, ``cautious``, ``bf16_int8_kahan``) vs ``ag.AdamW`` inside
    ``LoopedHNetSmol`` single-``CUDAGraph``, plus pure optimizer micro-timing and
    ``--profile-arm <arm>`` entrypoint for ``nsys`` / ``ncu``.
  - ``a`` (Hypothesis 1 — H-Net Router Precision & Cautious-Masking Exemption):
    6 optimizer arms x 2 models (``hnet1_smol``, ``looped_hnet1_smol_v2``), 3,000 steps,
    measuring multi-domain BPB, router ``F``/``G``/overflow, step-to-step boundary-flip
    rate on a fixed probe batch, spikes, VRAM, and ``ms/step``.
  - ``b`` (Hypothesis 2 — Looped Shared-Weight Late-Stage Diffusion Floor):
    3 optimizers (``adamw_fp32_master``, ``zipsr_bf16_sr_noeco``, ``zipsr_bf16_int8_kahan``)
    x 3 models (``looped_bpe_smol``, ``hnet1_smol``, ``looped_hnet1_smol_v2``), 5,000 steps
    with WSD 20% ``1-sqrt`` decay (steps ``4,000 -> 5,000``) and dense late-stage val snapshots.
  - ``c`` (Systems & Interop):
    ``$0.00`` CPU ``plan_memory`` 3B VRAM matrix across all 4 optimizer modes (B200 + RTX 5090)
    + black-box PyTorch ``ArchProfile`` verification in ``sleek-ref`` + ``zipsr-main-overlay``.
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
import subprocess
import sys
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


_cfg = _load_mod("r108_lhns_config", LHNS_DIR / "config.py")
_mdl = _load_mod("r108_lhns_model", LHNS_DIR / "model.py")
_dp = _load_mod("r108_lhns_dp", LHNS_DIR / "data_pipeline.py")
_diag = _load_mod("r108_lhns_diag", LHNS_DIR / "diagnostics.py")
_re = _load_mod("r108_lhns_re", LHNS_DIR / "run_experiments.py")
_zipsr = _load_mod("r108_zipsr_adamw", ZIPSR_DIR / "zipsr_adamw.py")

import sleek
import sleek.autograd as ag

LoopedHNetConfig = _cfg.LoopedHNetConfig
get_preset = _cfg.get_preset
LoopedHNetSmolModel = _mdl.LoopedHNetSmolModel
params_to_cuda = _mdl.params_to_cuda
ForwardEvalRunner = _re.ForwardEvalRunner
BatchPrefetcher = _re.BatchPrefetcher
ZipSRAdamW = _zipsr.ZipSRAdamW

DEFAULT_OUT_DIR = THIS_DIR / "results"
DEFAULT_CORPORA_DIR = _dp.DEFAULT_CORPORA_DIR
RECEIPT_FILES: dict[str, str] = {
    "prof": "exp0_hw_profile.json",
    "a": "exp_a_router_cautious.json",
    "b": "exp_b_diffusion_floor.json",
    "c": "exp_c_vram_and_archprofile.json",
}

# Standard Emb32 / LN32 / SSM-bias FP32 tokens (native FP32 A_log, D, dt_bias, exit_gate handled via promote_native_fp32)
BASE_FP32_TOKENS: tuple[str, ...] = ("norm", "embed", "lm_head", "conv_b")
HNET_ROUTER_FP32_TOKENS: tuple[str, ...] = (*BASE_FP32_TOKENS, "router_")
HNET_ROUTER_CAUTIOUS_EXEMPT: tuple[str, ...] = ("router_", "exit_gate")

EXP_A_ARMS: tuple[str, ...] = (
    "adamw_fp32_master",
    "adamw_bf16_sr",
    "zipsr_all_bf16_sr",
    "zipsr_fp32_router",
    "zipsr_cautious_router_on",
    "zipsr_cautious_router_exempt",
)

EXP_B_ARMS: tuple[str, ...] = (
    "adamw_fp32_master",
    "zipsr_bf16_sr_noeco",
    "zipsr_bf16_int8_kahan",
)

EXP_B_MODELS: tuple[str, ...] = (
    "looped_bpe_smol",
    "hnet1_smol",
    "looped_hnet1_smol_v2",
)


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


# ---------------------------------------------------------------------------
# Model Config & Optimizer Factory Helpers
# ---------------------------------------------------------------------------


def build_model_config(
    model_key: str,
    *,
    scale: str = "rtx_20m",
    total_steps: int = 3000,
    warmup_steps: int | None = None,
    wsd_decay_fraction: float = 0.20,
    cpu_smoke: bool = False,
) -> LoopedHNetConfig:
    """Build exact Round 107 winning v2 configs for H-Net / Looped models."""
    eff_scale = "tiny_ci" if cpu_smoke else scale
    eff_warmup = (1 if cpu_smoke else max(10, int(0.05 * total_steps))) if warmup_steps is None else int(warmup_steps)
    base_variant = "looped_hnet1_smol" if model_key == "looped_hnet1_smol_v2" else model_key
    cfg = get_preset(base_variant, eff_scale)

    if model_key == "looped_hnet1_smol_v2":
        # Exact Round 107 winning v2 recipe: entropy_coupled_v2 + residual_proj_lr=0.25 + ratio_w=0.50 + full BPTT
        new_stages = tuple(dataclasses.replace(st, ratio_loss_weight=0.50) for st in cfg.stages)
        return dataclasses.replace(
            cfg,
            name=f"{cfg.name}_r107v2",
            stages=new_stages,
            num_prelude_layers=0,
            num_core_layers=(2 if cpu_smoke else 4),
            num_coda_layers=0,
            loop_depth=(2 if cpu_smoke else 4),
            depth_mode="entropy_coupled_v2",
            entropy_temp=0.25,
            entropy_z_scale=0.5,
            injection_mode="none",
            bptt_steps=None,
            detach_prelude=False,
            checkpoint_core=(not cpu_smoke),
            core_lr_scale=2.0,
            residual_proj_lr_scale=0.25,
            lr_schedule="wsd",
            wsd_decay_fraction=float(wsd_decay_fraction),
            wsd_decay_style="1-sqrt",
            warmup_steps=eff_warmup,
            total_steps=int(total_steps),
        )
    if model_key == "looped_bpe_smol":
        return dataclasses.replace(
            cfg,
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
            lr_schedule="wsd",
            wsd_decay_fraction=float(wsd_decay_fraction),
            wsd_decay_style="1-sqrt",
            warmup_steps=eff_warmup,
            total_steps=int(total_steps),
        )
    # Dense hnet1_smol (non-looped control)
    new_stages = tuple(dataclasses.replace(st, ratio_loss_weight=0.50) for st in cfg.stages)
    return dataclasses.replace(
        cfg,
        stages=new_stages,
        lr_schedule="wsd",
        wsd_decay_fraction=float(wsd_decay_fraction),
        wsd_decay_style="1-sqrt",
        warmup_steps=eff_warmup,
        total_steps=int(total_steps),
    )


def optimizer_spec(arm: str) -> dict[str, Any]:
    """Return canonical optimizer parameters for any Round 108 arm."""
    if arm == "adamw_fp32_master":
        return {"kind": "adamw", "master_weights": True, "stochastic_rounding": False}
    if arm == "adamw_bf16_sr":
        return {"kind": "adamw", "master_weights": False, "stochastic_rounding": True}
    if arm == "zipsr_all_bf16_sr":
        return {
            "kind": "zipsr",
            "weight_mode": "bf16_sr_noeco",
            "fp32_param_tokens": BASE_FP32_TOKENS,
            "promote_native_fp32": True,
            "use_cautious": False,
            "cautious_exempt_tokens": (),
        }
    if arm in ("zipsr_fp32_router", "zipsr_bf16_sr_noeco"):
        return {
            "kind": "zipsr",
            "weight_mode": "bf16_sr_noeco",
            "fp32_param_tokens": HNET_ROUTER_FP32_TOKENS,
            "promote_native_fp32": True,
            "use_cautious": False,
            "cautious_exempt_tokens": (),
        }
    if arm == "zipsr_cautious_router_on":
        return {
            "kind": "zipsr",
            "weight_mode": "bf16_sr_noeco",
            "fp32_param_tokens": HNET_ROUTER_FP32_TOKENS,
            "promote_native_fp32": True,
            "use_cautious": True,
            "cautious_exempt_tokens": (),
        }
    if arm == "zipsr_cautious_router_exempt":
        return {
            "kind": "zipsr",
            "weight_mode": "bf16_sr_noeco",
            "fp32_param_tokens": HNET_ROUTER_FP32_TOKENS,
            "promote_native_fp32": True,
            "use_cautious": True,
            "cautious_exempt_tokens": HNET_ROUTER_CAUTIOUS_EXEMPT,
        }
    if arm == "zipsr_bf16_int8_kahan":
        return {
            "kind": "zipsr",
            "weight_mode": "bf16_int8_kahan",
            "fp32_param_tokens": HNET_ROUTER_FP32_TOKENS,
            "promote_native_fp32": True,
            "use_cautious": False,
            "cautious_exempt_tokens": (),
        }
    if arm == "zipsr_cautious_kahan_router_exempt":
        return {
            "kind": "zipsr",
            "weight_mode": "bf16_int8_kahan",
            "fp32_param_tokens": HNET_ROUTER_FP32_TOKENS,
            "promote_native_fp32": True,
            "use_cautious": True,
            "cautious_exempt_tokens": HNET_ROUTER_CAUTIOUS_EXEMPT,
        }
    raise ValueError(f"Unknown Round 108 optimizer arm: {arm!r}")


def make_trainer_for_arm(
    model: LoopedHNetSmolModel,
    arm: str,
    *,
    device: str,
    seed: int = 0,
    target: str | None = None,
    name: str | None = None,
) -> ag.Trainer:
    """Instantiate an ``ag.Trainer`` wired to either ``ag.AdamW`` or ``ZipSRAdamW`` with exact model scales."""
    spec = optimizer_spec(arm)
    c = model.cfg
    dt = "bfloat16" if device == "cuda" else "float32"
    if spec["kind"] == "adamw":
        return model.make_trainer(
            device=device,
            dtype=dt,
            micro_steps=1,
            optimizer=("adamw_sr" if spec["stochastic_rounding"] else "adamw"),
            master_weights=bool(spec["master_weights"]),
            stochastic_rounding=bool(spec["stochastic_rounding"]),
            seed=seed,
            name=name or f"r108_{c.name}_{arm}",
        )

    lr_scales = model.param_lr_scales()
    wd_scales = model.param_wd_scales()

    def _zipsr_factory(params_dict: dict[str, Any]) -> ZipSRAdamW:
        return ZipSRAdamW(
            params_dict,
            lr=float(c.peak_lr),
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
            cautious_2d_only=True,
            cautious_exempt_tokens=tuple(spec["cautious_exempt_tokens"]),
            fp32_param_tokens=tuple(spec["fp32_param_tokens"]),
            promote_native_fp32=bool(spec["promote_native_fp32"]),
            seed=int(seed) + 17,
            target=target,
            kernel_version="v4",
            use_pdl=True,
        )

    return model.make_trainer(
        device=device,
        dtype=dt,
        micro_steps=1,
        optimizer=_zipsr_factory,
        seed=seed,
        name=name or f"r108_{c.name}_{arm}",
    )


# ---------------------------------------------------------------------------
# Data Loading & Evaluation Helpers
# ---------------------------------------------------------------------------


def _load_corpora_and_eval(
    *,
    corpora_dir: Path,
    cpu_smoke: bool,
    scale: str = "rtx_20m",
) -> Any:
    cfg_byte = get_preset("looped_hnet1_smol", "tiny_ci" if cpu_smoke else scale)
    cfg_bpe = get_preset("bpe_smol", "tiny_ci" if cpu_smoke else scale)
    return _re.CorpusBundle(
        corpora_dir=corpora_dir,
        scale=("tiny_ci" if cpu_smoke else scale),
        cpu_smoke=cpu_smoke,
        batch_size=int(cfg_byte.batch_size),
        seq_len_byte=int(cfg_byte.seq_len),
        seq_len_bpe=int(cfg_bpe.seq_len),
        eval_batches=(2 if cpu_smoke else 12),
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
    use_emb_seg = device == "cuda"
    total_ce_nats = 0.0
    total_raw_bytes = 0
    total_valid_toks = 0
    f_vals: list[float] = []
    g_vals: list[float] = []
    ovf_vals: list[float] = []
    er_vals: list[float] = []
    for pb in batches:
        b_np = model.prepare_batch_numpy(pb, use_embedding_segments=use_emb_seg)
        _loss, aux = eval_runner.eval_step(b_np)
        lm_l = float(np.asarray(aux["lm_loss"]).reshape(-1)[0])
        n_tok = int(pb.n_valid_tokens)
        n_bytes = int(pb.n_raw_bytes)
        total_ce_nats += lm_l * max(1, n_tok)
        total_valid_toks += max(1, n_tok)
        total_raw_bytes += max(1, n_bytes)
        if model.cfg.is_hierarchical and "s0_b_mask" in aux:
            bm = np.asarray(aux["s0_b_mask"])
            pe = np.asarray(aux["s0_p_eff"])
            rbs = np.asarray(aux["s0_raw_b_sum"])
            f_vals.append(float(np.mean(bm)))
            g_vals.append(float(np.mean(pe)))
            ovf_vals.append(float(np.mean(rbs > float(model.cfg.stages[0].max_chunks))))
        if model.cfg.is_looped and "exit_probs" in aux:
            ep = np.asarray(aux["exit_probs"], dtype=np.float64)
            depths = np.arange(1, ep.shape[-1] + 1, dtype=np.float64)
            er_vals.append(float(np.mean(np.sum(ep * depths[None, None, :], axis=-1))))
    mean_nll = total_ce_nats / max(1, total_valid_toks)
    bpb = _dp.compute_bpb(mean_nll, n_valid_tokens=total_valid_toks, n_raw_bytes=total_raw_bytes)
    out: dict[str, Any] = {
        "bpb": float(bpb),
        "ce_nats": float(mean_nll),
        "raw_bytes": int(total_raw_bytes),
    }
    if f_vals:
        out["F"] = float(np.mean(f_vals))
        out["G"] = float(np.mean(g_vals))
        out["overflow_rate"] = float(np.mean(ovf_vals))
    if er_vals:
        out["E_r"] = float(np.mean(er_vals))
    return out


def _probe_router_snapshot(
    eval_runner: Any,
    model: LoopedHNetSmolModel,
    probe_batch_np: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Extract deterministic router boundary mask & probabilities on a fixed probe batch."""
    _loss, aux = eval_runner.eval_step(probe_batch_np)
    bm = np.asarray(aux["s0_b_mask"], dtype=np.int32).copy()
    pe = np.asarray(aux["s0_p_eff"], dtype=np.float32).copy()
    rbs = np.asarray(aux["s0_raw_b_sum"], dtype=np.float32).copy()
    return {
        "b_mask": bm,
        "p_eff": pe,
        "F": float(np.mean(bm)),
        "G": float(np.mean(pe)),
        "p_std": float(np.std(pe)),
        "overflow_rate": float(np.mean(rbs > float(model.cfg.stages[0].max_chunks))),
    }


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


# ---------------------------------------------------------------------------
# Exp 0: Hardware Profiling (Exclusive --class perf)
# ---------------------------------------------------------------------------


def run_exp_prof(
    *,
    out_dir: Path,
    device: str,
    cpu_smoke: bool,
    profile_arm: str | None = None,
    profile_steps: int = 12,
) -> dict[str, Any]:
    """Exclusive RTX 5070 Ti profiling: full-step CUDAGraph timing + pure optimizer micro-timing."""
    arms = (
        (profile_arm,)
        if profile_arm
        else (
            "adamw_fp32_master",
            "adamw_bf16_sr",
            "zipsr_fp32_router",
            "zipsr_cautious_router_exempt",
            "zipsr_bf16_int8_kahan",
        )
    )
    cfg = build_model_config("looped_hnet1_smol_v2", total_steps=200, cpu_smoke=cpu_smoke)
    model = LoopedHNetSmolModel(cfg)
    bundle = _load_corpora_and_eval(corpora_dir=DEFAULT_CORPORA_DIR, cpu_smoke=cpu_smoke)
    sampler = _dp.PackedBatchSampler(
        bundle.get_split("mixed", "train"),
        batch_size=int(cfg.batch_size),
        seq_len=int(cfg.seq_len),
        bpe=None,
        seed=1080,
    )
    use_emb_seg = device == "cuda"
    warmup_n = 1 if cpu_smoke else 8
    timed_n = 2 if cpu_smoke else (int(profile_steps) if profile_arm else 30)
    batches_np = [model.prepare_batch_numpy(sampler.next_batch(), use_embedding_segments=use_emb_seg) for _ in range(warmup_n + timed_n)]

    rows: dict[str, Any] = {}
    for arm in arms:
        t0 = time.perf_counter()
        tr = make_trainer_for_arm(model, arm, device=device, seed=0, name=f"prof_{arm}")
        build_s = time.perf_counter() - t0

        # Warmup + graph capture
        for b in batches_np[:warmup_n]:
            tr.step(b)
        if device == "cuda":
            sleek.cuda.synchronize()

        # Timed steps
        t_start = time.perf_counter()
        losses: list[float] = []
        for b in batches_np[warmup_n : warmup_n + timed_n]:
            losses.append(float(tr.step(b)))
        if device == "cuda":
            sleek.cuda.synchronize()
        wall_ms = (time.perf_counter() - t_start) * 1000.0 / max(1, timed_n)

        info: dict[str, Any] = {
            "arm": arm,
            "model": "looped_hnet1_smol_v2",
            "params": int(tr.optimizer.total_params),
            "build_s": round(build_s, 3),
            "step_ms": round(wall_ms, 3),
            "optimizer_state_bytes": int(tr.optimizer.state_bytes),
            "optimizer_state_mib": round(int(tr.optimizer.state_bytes) / (1 << 20), 3),
            "optimizer_bytes_per_param": round(float(tr.optimizer.bytes_per_param), 4),
            "final_loss": round(float(losses[-1]), 4),
        }
        if device == "cuda" and tr.runner is not None:
            g_train = getattr(tr.runner, "train_graph", None)
            ginfo = g_train.to_dict() if g_train is not None else {}
            info["pdl_edges"] = int(ginfo.get("pdl_edges", 0))
            info["graph_nodes"] = int(ginfo.get("num_nodes", 0))
            slab_b = int(tr.runner.slab_plan.planned_transient_bytes)
            info["slab_peak_mib"] = round(slab_b / (1 << 20), 3)
            # Measure pure optimizer step latency in an isolated CUDAGraph with cold L2 flush!
            grads = tr.runner.grads() if callable(getattr(tr.runner, "grads", None)) else None
            if isinstance(grads, dict) and grads:
                opt = tr.optimizer
                opt.prepare(grads)
                info["optimizer_kernel_launches"] = len(getattr(opt, "_bound_updates", []))
                cg_opt = sleek.cuda.CUDAGraph()
                with sleek.cuda.graph(cg_opt):
                    opt.step(grads)
                opt_ginfo = cg_opt.to_dict()
                info["opt_graph_nodes"] = int(opt_ginfo.get("num_nodes", 0))
                info["opt_graph_pdl_edges"] = int(opt_ginfo.get("pdl_edges", 0))
                t_cold = sleek.cuda.time_graph(lambda _o=opt, _g=grads: _o.step(_g), warmup=5, reps=30, flush_l2_mb=64)
                t_warm = sleek.cuda.time_graph(lambda _o=opt, _g=grads: _o.step(_g), warmup=5, reps=30, flush_l2_mb=0)
                info["opt_only_cold_l2_us"] = round(float(t_cold.median_ms) * 1000.0, 2)
                info["opt_only_warm_l2_us"] = round(float(t_warm.median_ms) * 1000.0, 2)
                del cg_opt
            if isinstance(tr.optimizer, ZipSRAdamW):
                info["zipsr_fp32_params"] = len(tr.optimizer._fp32_names)
                info["zipsr_4bit_params"] = len(tr.optimizer._zipsr_names)
            # Estimate total static VRAM
            p_b = sum(int(t.numel()) * int(t.dtype.itemsize) for t in tr.params.values())
            info["total_static_vram_mib"] = round((p_b * 2 + int(tr.optimizer.state_bytes) + slab_b) / (1 << 20), 2)

        print(
            f"[prof] {arm:30s} step={info['step_ms']:6.2f} ms | "
            f"opt_cold={info.get('opt_only_cold_l2_us', 0.0):7.1f} us | "
            f"opt_state={info['optimizer_state_mib']:6.2f} MiB ({info['optimizer_bytes_per_param']:.3f} B/p) | "
            f"launches={info.get('optimizer_kernel_launches', '?')} | pdl_opt={info.get('opt_graph_pdl_edges', 0)}"
        )
        rows[arm] = info
        _cleanup_gpu(device, tr)

    receipt = {
        "schema_version": 1,
        "updated_utc": _utc_now(),
        "experiment": "exp0_hw_profile",
        "device": device,
        "cpu_smoke": cpu_smoke,
        "arms": rows,
    }
    if profile_arm is None:
        atomic_write_json(out_dir / RECEIPT_FILES["prof"], receipt)
    return receipt


# ---------------------------------------------------------------------------
# Shared Training Runner for Exp A & Exp B
# ---------------------------------------------------------------------------


def _run_training_arm(
    *,
    run_id: str,
    model_key: str,
    arm: str,
    total_steps: int,
    eval_steps: Sequence[int],
    probe_every: int,
    data: dict[str, Any],
    device: str,
    seed: int,
    cpu_smoke: bool,
    wsd_decay_fraction: float = 0.20,
) -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    cfg = build_model_config(
        model_key,
        total_steps=total_steps,
        wsd_decay_fraction=wsd_decay_fraction,
        cpu_smoke=cpu_smoke,
    )
    model = LoopedHNetSmolModel(cfg)
    tok = None if cfg.is_byte_level else data.get_bpe("mixed")
    use_emb_seg = device == "cuda"

    tr = make_trainer_for_arm(model, arm, device=device, seed=seed, name=run_id)
    eval_batches = _build_eval_batches(model, data, cpu_smoke=cpu_smoke)
    probe_batches = eval_batches["mixed_val"][: (1 if cpu_smoke else 2)]
    probe_batch_np = model.prepare_batch_numpy(probe_batches[0], use_embedding_segments=use_emb_seg)

    # Single reused ForwardEvalRunner for both router-flip probing and validation snapshots
    p_init_np = _extract_params_numpy(tr)
    eval_runner = ForwardEvalRunner(
        model,
        p_init_np,
        batch_size=int(cfg.batch_size),
        device=device,
        dtype=("bfloat16" if device == "cuda" else "float32"),
    )

    sampler = _dp.PackedBatchSampler(
        data.get_split("mixed", "train"),
        batch_size=int(cfg.batch_size),
        seq_len=int(cfg.seq_len),
        bpe=tok,
        seed=int(seed) + 10800,
    )
    eval_set = {int(s) for s in eval_steps}
    learning_curve: list[dict[str, Any]] = []

    if 0 in eval_set:
        ev0 = _eval_batches(eval_runner, model, eval_batches["mixed_val"], device=device)
        learning_curve.append({"step": 0, "lr": float(tr.optimizer.lr), **ev0})

    prev_bmask: np.ndarray | None = None
    prev_peff: np.ndarray | None = None
    router_flip_history: list[dict[str, Any]] = []
    if cfg.is_hierarchical and probe_every > 0:
        snap0 = _probe_router_snapshot(eval_runner, model, probe_batch_np)
        prev_bmask = snap0["b_mask"]
        prev_peff = snap0["p_eff"]
        router_flip_history.append(
            {
                "step": 0,
                "F": snap0["F"],
                "G": snap0["G"],
                "p_std": snap0["p_std"],
                "overflow_rate": snap0["overflow_rate"],
                "boundary_flip_rate": 0.0,
                "p_eff_abs_delta": 0.0,
            }
        )

    nan_count = 0
    spike_count = 0
    ema_loss: float | None = None
    decay_start = round(total_steps * (1.0 - wsd_decay_fraction))
    decay_losses: list[float] = []
    last500_losses: list[float] = []
    train_step_wall = 0.0

    prefetcher = BatchPrefetcher(
        sampler,
        model,
        use_embedding_segments=use_emb_seg,
        total_steps=int(total_steps),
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

            need_probe = bool(cfg.is_hierarchical and probe_every > 0 and (step % probe_every == 0 or step == total_steps))
            need_eval = step in eval_set
            if need_probe or need_eval:
                cur_p = _extract_params_numpy(tr)
                eval_runner.load_params(cur_p)

            if need_probe:
                snap = _probe_router_snapshot(eval_runner, model, probe_batch_np)
                flip_rate = (
                    float(np.mean(snap["b_mask"] != prev_bmask)) if prev_bmask is not None else 0.0
                )
                p_delta = (
                    float(np.mean(np.abs(snap["p_eff"] - prev_peff))) if prev_peff is not None else 0.0
                )
                prev_bmask = snap["b_mask"]
                prev_peff = snap["p_eff"]
                router_flip_history.append(
                    {
                        "step": step,
                        "F": round(snap["F"], 5),
                        "G": round(snap["G"], 5),
                        "p_std": round(snap["p_std"], 5),
                        "overflow_rate": round(snap["overflow_rate"], 5),
                        "boundary_flip_rate": round(flip_rate, 6),
                        "p_eff_abs_delta": round(p_delta, 6),
                    }
                )

            if need_eval:
                ev = _eval_batches(eval_runner, model, eval_batches["mixed_val"], device=device)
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

    # Final full multi-domain eval
    final_p = _extract_params_numpy(tr)
    eval_runner.load_params(final_p)
    eval_domains: dict[str, Any] = {}
    for dk, b_list in eval_batches.items():
        eval_domains[dk] = _eval_batches(eval_runner, model, b_list, device=device)

    total_wall = time.perf_counter() - t_wall0
    ms_per_step = (train_step_wall * 1000.0) / max(1, int(total_steps))

    # Router flip summary (excluding step 0)
    flips_post = [r["boundary_flip_rate"] for r in router_flip_history if r["step"] > 0]
    flips_late = [r["boundary_flip_rate"] for r in router_flip_history if r["step"] >= int(total_steps * 0.5)]
    p_deltas_late = [r["p_eff_abs_delta"] for r in router_flip_history if r["step"] >= int(total_steps * 0.5)]

    vram_info: dict[str, Any] = {
        "optimizer_state_bytes": int(tr.optimizer.state_bytes),
        "optimizer_state_mib": round(int(tr.optimizer.state_bytes) / (1 << 20), 3),
        "optimizer_bytes_per_param": round(float(tr.optimizer.bytes_per_param), 4),
    }
    if device == "cuda" and tr.runner is not None:
        p_b = sum(int(t.numel()) * int(t.dtype.itemsize) for t in tr.params.values())
        slab_b = int(tr.runner.slab_plan.planned_transient_bytes)
        vram_info["slab_peak_mib"] = round(slab_b / (1 << 20), 3)
        vram_info["total_static_vram_mib"] = round((p_b * 2 + int(tr.optimizer.state_bytes) + slab_b) / (1 << 20), 2)

    rec: dict[str, Any] = {
        "run_id": run_id,
        "model": model_key,
        "arm": arm,
        "seed": int(seed),
        "params": int(tr.optimizer.total_params),
        "steps": int(total_steps),
        "ms_per_step": round(ms_per_step, 3),
        "train_wall_s": round(train_step_wall, 2),
        "total_wall_s": round(total_wall, 2),
        "nan_count": int(nan_count),
        "spike_count": int(spike_count),
        "final_train_ema_loss": round(float(ema_loss or 0.0), 5),
        "decay_window_train_mean": round(float(np.mean(decay_losses)), 5) if decay_losses else None,
        "decay_window_train_std": round(float(np.std(decay_losses)), 5) if decay_losses else None,
        "last500_train_mean": round(float(np.mean(last500_losses)), 5) if last500_losses else None,
        "last500_train_std": round(float(np.std(last500_losses)), 5) if last500_losses else None,
        "vram": vram_info,
        "eval": eval_domains,
        "learning_curve": learning_curve,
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

    mv = eval_domains["mixed_val"]
    flip_s = f" flip2h={rec['router_flip_summary']['mean_flip_rate_second_half']:.4f}" if rec["router_flip_summary"] else ""
    ovf_s = f" F={mv['F']:.3f} ovf={100*mv['overflow_rate']:.1f}%" if "F" in mv else ""
    print(
        f"[{run_id}] DONE bpb={mv['bpb']:.4f} (fw={eval_domains.get('fineweb_val', {}).get('bpb', 0.0):.4f} "
        f"code={eval_domains.get('nemotron_code_val', {}).get('bpb', 0.0):.4f} "
        f"wiki={eval_domains.get('enwik8_val', {}).get('bpb', 0.0):.4f}){ovf_s}{flip_s} "
        f"opt={vram_info['optimizer_bytes_per_param']:.2f}B/p {ms_per_step:.1f}ms/st wall={total_wall:.1f}s"
    )
    _cleanup_gpu(device, eval_runner, tr)
    return rec


# ---------------------------------------------------------------------------
# Exp A: H-Net Router Precision & Cautious-Masking Exemption (H1)
# ---------------------------------------------------------------------------


def run_exp_a(
    *,
    out_dir: Path,
    device: str,
    cpu_smoke: bool,
    steps_override: int | None,
    resume: bool,
    worker_id: int,
    num_workers: int,
    only_runs: set[str] | None,
) -> dict[str, Any]:
    receipt_path = out_dir / RECEIPT_FILES["a"]
    total_steps = 4 if cpu_smoke else (int(steps_override) if steps_override else 3000)
    eval_steps = (0, 2, 4) if cpu_smoke else (0, 500, 1000, 1500, 2000, 2500, total_steps)
    probe_every = 2 if cpu_smoke else 100
    data = _load_corpora_and_eval(corpora_dir=DEFAULT_CORPORA_DIR, cpu_smoke=cpu_smoke)

    models = ("looped_hnet1_smol_v2",) if cpu_smoke else ("hnet1_smol", "looped_hnet1_smol_v2")
    arms = ("adamw_fp32_master", "zipsr_all_bf16_sr", "zipsr_cautious_router_exempt") if cpu_smoke else EXP_A_ARMS
    jobs = [(f"expa_{m}_{a}", m, a) for m in models for a in arms]
    if only_runs:
        jobs = [j for j in jobs if j[0] in only_runs]

    existing = json.loads(receipt_path.read_text(encoding="utf-8")).get("runs", {}) if (resume and receipt_path.exists()) else {}
    for idx, (rid, m_key, arm) in enumerate(jobs):
        if idx % max(1, num_workers) != worker_id:
            continue
        if resume and rid in existing:
            print(f"[exp_a] SKIP {rid} (cached)")
            continue
        print(f"[exp_a] RUN {rid} (model={m_key}, arm={arm}, steps={total_steps}, worker={worker_id}/{num_workers})")
        rec = _run_training_arm(
            run_id=rid,
            model_key=m_key,
            arm=arm,
            total_steps=total_steps,
            eval_steps=eval_steps,
            probe_every=probe_every,
            data=data,
            device=device,
            seed=0,
            cpu_smoke=cpu_smoke,
        )

        def _mutate(doc: dict[str, Any], _rid: str = rid, _rec: dict[str, Any] = rec) -> dict[str, Any]:
            doc.setdefault("schema_version", 1)
            doc["updated_utc"] = _utc_now()
            doc["experiment"] = "exp_a_router_cautious"
            doc["device"] = device
            doc["steps"] = total_steps
            doc.setdefault("runs", {})[_rid] = _rec
            return doc

        locked_update_receipt(receipt_path, _mutate)

    return json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}


# ---------------------------------------------------------------------------
# Exp B: Looped Shared-Weight Late-Stage Diffusion Floor (H2)
# ---------------------------------------------------------------------------


def run_exp_b(
    *,
    out_dir: Path,
    device: str,
    cpu_smoke: bool,
    steps_override: int | None,
    resume: bool,
    worker_id: int,
    num_workers: int,
    only_runs: set[str] | None,
) -> dict[str, Any]:
    receipt_path = out_dir / RECEIPT_FILES["b"]
    total_steps = 4 if cpu_smoke else (int(steps_override) if steps_override else 5000)
    if cpu_smoke:
        eval_steps: tuple[int, ...] = (0, 2, 4)
    elif total_steps == 5000:
        eval_steps = (0, 500, 1000, 2000, 3000, 3500, 4000, 4250, 4500, 4750, 5000)
    else:
        d0 = round(total_steps * 0.8)
        eval_steps = tuple(sorted({0, d0 // 2, d0, d0 + (total_steps - d0) // 2, total_steps}))
    probe_every = 2 if cpu_smoke else 250
    data = _load_corpora_and_eval(corpora_dir=DEFAULT_CORPORA_DIR, cpu_smoke=cpu_smoke)

    models = ("looped_hnet1_smol_v2",) if cpu_smoke else EXP_B_MODELS
    jobs = [(f"expb_{m}_{a}", m, a) for m in models for a in EXP_B_ARMS]
    if not cpu_smoke:
        jobs.append(("expb_looped_hnet1_smol_v2_zipsr_cautious_router_exempt", "looped_hnet1_smol_v2", "zipsr_cautious_router_exempt"))
        jobs.append(("expb_looped_hnet1_smol_v2_zipsr_cautious_kahan_router_exempt", "looped_hnet1_smol_v2", "zipsr_cautious_kahan_router_exempt"))
    if only_runs:
        jobs = [j for j in jobs if j[0] in only_runs]

    existing = json.loads(receipt_path.read_text(encoding="utf-8")).get("runs", {}) if (resume and receipt_path.exists()) else {}
    for idx, (rid, m_key, arm) in enumerate(jobs):
        if idx % max(1, num_workers) != worker_id:
            continue
        if resume and rid in existing:
            print(f"[exp_b] SKIP {rid} (cached)")
            continue
        print(f"[exp_b] RUN {rid} (model={m_key}, arm={arm}, steps={total_steps}, worker={worker_id}/{num_workers})")
        rec = _run_training_arm(
            run_id=rid,
            model_key=m_key,
            arm=arm,
            total_steps=total_steps,
            eval_steps=eval_steps,
            probe_every=probe_every,
            data=data,
            device=device,
            seed=0,
            cpu_smoke=cpu_smoke,
            wsd_decay_fraction=0.20,
        )

        def _mutate(doc: dict[str, Any], _rid: str = rid, _rec: dict[str, Any] = rec) -> dict[str, Any]:
            doc.setdefault("schema_version", 1)
            doc["updated_utc"] = _utc_now()
            doc["experiment"] = "exp_b_diffusion_floor"
            doc["device"] = device
            doc["steps"] = total_steps
            doc["wsd_decay_fraction"] = 0.20
            doc.setdefault("runs", {})[_rid] = _rec
            return doc

        locked_update_receipt(receipt_path, _mutate)

    return json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}


# ---------------------------------------------------------------------------
# Exp C: $0.00 CPU 3B VRAM Matrix + Official ArchProfile Black-Box Interop
# ---------------------------------------------------------------------------


def _run_blackbox_archprofile_check() -> dict[str, Any]:
    """Run researcher's exact 2-line ArchProfile check in sleek-ref + zipsr-main-overlay subprocess."""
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
        self.W_q = nn.Linear(256, 256, bias=False)
        self.W_k = nn.Linear(256, 256, bias=False)

class MiniHNetBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.byte_embed = nn.Embedding(256, 256)
        self.s0_enc0_norm = nn.RMSNorm(256)
        self.s0_enc0_in_proj = nn.Linear(256, 512, bias=False)
        self.s0_enc0_A_log = nn.Parameter(torch.zeros(8, dtype=torch.float32))
        self.s0_enc0_D = nn.Parameter(torch.ones(8, dtype=torch.float32))
        self.s0_enc0_dt_bias = nn.Parameter(torch.zeros(8, dtype=torch.float32))
        self.s0_router = HNetRouter()
        self.core_l0_wq = nn.Linear(512, 512, bias=False)
        self.core_l0_wup = nn.Linear(512, 1024, bias=False)
        self.core_l0_norm1 = nn.RMSNorm(512)
        self.final_norm = nn.RMSNorm(256)
        self.lm_head = nn.Linear(256, 256, bias=False)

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
    model, lr=1e-3, profile=profile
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
core_groups = [g for g in groups_out if any("core_l0_w" in nm for nm in g["params"])]
build_sig = inspect.signature(zipsr_adamw.build_zipsr_adamw)
print(json.dumps({
    "available": True,
    "zipsr_version": getattr(zipsr_adamw, "__version__", "?"),
    "arch_profile_registered": "hnet_smol",
    "build_zipsr_adamw_accepts_profile_kwarg": ("profile" in build_sig.parameters),
    "num_groups": len(groups_out),
    "groups": groups_out,
    "router_fp32_protected": all(
        g["fp32_state"] and g["cautious_exempt"]
        for g in router_groups
    ) and len(router_groups) > 0,
    "core_4bit_cautious": any(
        (not g["fp32_state"]) and (not g["cautious_exempt"])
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


def run_exp_c(*, out_dir: Path, cpu_smoke: bool) -> dict[str, Any]:
    """Run $0.00 CPU 3B plan_memory matrix across 4 optimizers + official ArchProfile check."""
    variants = ("bpe_smol", "looped_hnet1_smol") if cpu_smoke else ("bpe_smol", "hnet1_smol", "looped_hnet1_smol", "looped_hnet2_smol")
    devices = ("b200",) if cpu_smoke else ("b200", "rtx5090")
    opt_modes = ("adamw_fp32_master", "adamw_bf16_sr", "zipsr_bf16_int8_kahan", "zipsr_bf16_sr_noeco")

    rows: list[dict[str, Any]] = []
    for var in variants:
        cfg = get_preset(var, "tiny_ci" if cpu_smoke else "smollm3_3b_plan")
        model = LoopedHNetSmolModel(cfg)
        p_specs = model.param_specs(dtype="bfloat16")
        b_specs = model.batch_specs(batch_size=1, use_embedding_segments=True)
        loss_fn = model.make_loss_fn(batch_size=1, dtype="bfloat16", use_embedding_segments=True, return_aux=False)
        pb = cfg.param_count_breakdown()
        # Trace once per variant via base adamw plan and compute exact optimizer state bytes for all 4 modes!
        for dev in devices:
            base_plan = ag.Trainer.plan_memory(
                loss_fn,
                param_specs=p_specs,
                batch_specs=b_specs,
                device=dev,
                optimizer="adamw",
                master_weights=True,
                stochastic_rounding=False,
                max_grad_norm=1.0,
                name=f"r108_3b_{var}_{dev}",
            )
            params_b = int(base_plan["params_bytes"])
            grads_b = int(base_plan["grads_bytes"])
            slab_b = int(base_plan["slab_peak_bytes"])
            non_opt_b = int(base_plan["total_accounted_bytes"]) - int(base_plan["optimizer_state_bytes"])
            dev_cap = int(sleek.memory_plan.device_preset(dev)["total_memory"])
            reserve_b = int(base_plan.get("reserve_bytes", 512 << 20))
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
                tot_b = non_opt_b + opt_b
                fits = (tot_b + reserve_b <= dev_cap) if dev_cap > 0 else True
                row = {
                    "variant": var,
                    "device": dev,
                    "optimizer": om,
                    "unique_params": int(pb["total"]),
                    "params_gb": round(params_b / 1e9, 3),
                    "grads_gb": round(grads_b / 1e9, 3),
                    "optimizer_gb": round(opt_b / 1e9, 3),
                    "optimizer_bytes_per_param": round(opt_b / max(1, int(pb["total"])), 3),
                    "slab_peak_gb": round(slab_b / 1e9, 3),
                    "total_vram_gb": round(tot_b / 1e9, 3),
                    "fits": bool(fits),
                }
                rows.append(row)
                print(
                    f"[exp_c] {var:18s} {dev:7s} {om:22s} | opt={row['optimizer_gb']:6.3f} GB "
                    f"({row['optimizer_bytes_per_param']:5.2f} B/p) | total={row['total_vram_gb']:6.3f} GB | fits={fits}"
                )

    arch_check = _run_blackbox_archprofile_check()
    print(
        f"[exp_c] Official ArchProfile check: available={arch_check.get('available')} "
        f"router_fp32_protected={arch_check.get('router_fp32_protected')} "
        f"core_4bit_cautious={arch_check.get('core_4bit_cautious')}"
    )
    receipt = {
        "schema_version": 1,
        "updated_utc": _utc_now(),
        "experiment": "exp_c_vram_and_archprofile",
        "cpu_smoke": cpu_smoke,
        "vram_3b_matrix": rows,
        "official_archprofile_check": arch_check,
    }
    atomic_write_json(out_dir / RECEIPT_FILES["c"], receipt)
    return receipt


# ---------------------------------------------------------------------------
# CLI Entrypoint + Multi-Worker Sharding
# ---------------------------------------------------------------------------


def _spawn_workers(argv_base: list[str], num_workers: int) -> int:
    procs: list[subprocess.Popen[Any]] = []
    for wid in range(num_workers):
        cmd = [sys.executable, str(Path(__file__).resolve()), *argv_base, "--workers", str(num_workers), "--worker-id", str(wid), "--no-spawn"]
        procs.append(subprocess.Popen(cmd))
    rc_max = 0
    for p in procs:
        rc = p.wait()
        if rc != 0:
            rc_max = rc
    return rc_max


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Round 108: ZipSR-AdamW x Looped / H-Net Smol study")
    ap.add_argument("--exp", default="all", help="Comma-separated: prof,a,b,c or all")
    ap.add_argument("--device", default=None, choices=("cpu", "cuda"))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--steps-override", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--no-spawn", action="store_true")
    ap.add_argument("--only-runs", default=None)
    ap.add_argument("--profile-arm", default=None, help="Run single arm for nsys/ncu capture")
    ap.add_argument("--profile-steps", type=int, default=12)
    args = ap.parse_args(argv)

    exps = ["prof", "a", "b", "c"] if args.exp == "all" else [e.strip() for e in args.exp.split(",") if e.strip()]
    device = ("cpu" if args.cpu_smoke else ("cuda" if sleek.cuda.is_available() else "cpu")) if args.device is None else args.device
    only_runs = {r.strip() for r in args.only_runs.split(",") if r.strip()} if args.only_runs else None

    if args.workers > 1 and not args.no_spawn:
        if any(e in ("prof", "c") for e in exps):
            raise ValueError("--workers > 1 is only allowed for training sweeps ('a', 'b'), not 'prof' or 'c'")
        fwd: list[str] = ["--exp", args.exp, "--device", device, "--out-dir", str(args.out_dir)]
        if args.cpu_smoke:
            fwd.append("--cpu-smoke")
        if args.steps_override is not None:
            fwd.extend(["--steps-override", str(args.steps_override)])
        if args.resume:
            fwd.append("--resume")
        if args.only_runs:
            fwd.extend(["--only-runs", args.only_runs])
        return _spawn_workers(fwd, int(args.workers))

    for e in exps:
        if e == "prof":
            run_exp_prof(
                out_dir=args.out_dir,
                device=device,
                cpu_smoke=args.cpu_smoke,
                profile_arm=args.profile_arm,
                profile_steps=args.profile_steps,
            )
        elif e == "a":
            run_exp_a(
                out_dir=args.out_dir,
                device=device,
                cpu_smoke=args.cpu_smoke,
                steps_override=args.steps_override,
                resume=args.resume,
                worker_id=args.worker_id,
                num_workers=args.workers,
                only_runs=only_runs,
            )
        elif e == "b":
            run_exp_b(
                out_dir=args.out_dir,
                device=device,
                cpu_smoke=args.cpu_smoke,
                steps_override=args.steps_override,
                resume=args.resume,
                worker_id=args.worker_id,
                num_workers=args.workers,
                only_runs=only_runs,
            )
        elif e == "c":
            run_exp_c(out_dir=args.out_dir, cpu_smoke=args.cpu_smoke)
        else:
            raise ValueError(f"Unknown experiment target: {e!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
