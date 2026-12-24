#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Round 104 Phase 3 Air-Gapped Portable ``sm_100f`` Modal B200 & B300 Verification Runner.

100% PyTorch-free, zero remote ``nvcc`` / ``ptxas`` compilation, zero network downloads on Modal:

  1. **Local Offline ``sm_100f`` Precompilation (``--precompile-only``, CPU-only, ``$0.00``)**:
     - Precompiles ALL pure-PTX helpers (``decode_2d`` 15 kernels + Mamba-2/EMA/Conv1d step
       kernels, ``hnet-repro`` 26+ helpers + BF16 backward variants + GPU Document BlockMask +
       ``prefix_chunk_indices``, and ``looped-hnet-smol/model.py`` ``r104_*`` helpers) enforcing
       strict ``allow_spill=False, lint=True`` (``0 B`` local-memory stack spills, clean
       ``sleek-ptx`` fence lint).
     - Precompiles ``dynamic_doc_attention`` (``AttentionVariant(head_dim=64, causal=True,
       block_mask=True, doc_mask=True, batched=True)`` fwd + 3-kernel bwd + GQA fold) plus ALL
       ``AutogradStep.precompile("sm_100f")`` and ``AdamW.precompile_kernels("sm_100f")`` kernels
       across all 5 ``b200_60m`` Iso-FLOP variants (``bpe_smol``, ``looped_bpe_smol``,
       ``hnet1_smol``, ``looped_hnet1_smol``, ``looped_hnet2_smol``).
     - Bundles clean ``.py`` experiment sources (``looped-hnet-smol/``, ``hnet-repro/``,
       ``looped-smol/``), dereferenced ``sleek`` + ``_native*.so`` + ``sleek_ptx``,
       ``libcute_dsl_runtime.so``, compact document-aligned REAL-byte slices from
       ``/data/agent/sleek/dl/r104_corpora/`` (~4 MB ``mixed_train``, ~512 KB ``mixed_val``,
       per-domain ``fineweb_val`` / ``nemotron_code_val`` / ``enwik8_val``, and
       ``bpe_mixed_v8192.json``), and a compressed ``sm_100f_kernel_cache.tar.gz`` tarball.

  2. **Container 1 — Modal B200 (``--run --gpus b200``, default ``--max-usd 1.25``)**:
     - Runs strictly air-gapped (``SLEEK_PTX_OFFLINE=1``, ``SLEEK_AOT_OFFLINE=1``,
       ``SLEEK_PRECOMPILED_ONLY=1``, ``SLEEK_DSL_BLOCK=torch``, ``torch_imported == False``,
       ``ptxas_invocations == 0``).
     - **Part A**: Scaled-up ``b200_60m`` (``D=768, 12Q/3KV, L_byte=2048, L_bpe=640, BS=4``)
       5-variant Iso-FLOP confirmation (``112.2-112.8 MFLOP/B``, ``<= 0.5%`` spread,
       ``steps=250`` = ``~2.05M`` real bytes/model) with ``verify_graph_parity(strict=True)``,
       ``ms/step``, ``eval_step`` ms, 100%-accounted VRAM, ``graph_nodes``, training curves, and
       exact Cartesia BPB on ``mixed_val`` + ``fineweb_val`` / ``nemotron_code_val`` / ``enwik8_val``.
     - **Part B**: B200 Flat Depth-1 ``IF`` + Gated ``WHILE`` 2-D Adaptive Decode & 126 MiB L2
       Pinning (``decode_2d.run_decode_2d_benchmark``) with 0-bit eager parity & SHA-256 receipts.

  3. **Container 2 — Modal B300 (``--run --gpus b300``, default ``--max-usd 0.25``)**:
     - Uses the **EXACT SAME** offline ``sm_100f`` kernel cache tarball with **ZERO recompilation**
       on ``sm_103``!
     - Runs ``decode_2d.run_decode_2d_benchmark(target_name="B300", ...)`` + a ``b200_60m``
       ``looped_hnet1_smol`` ``verify_graph_parity(strict=True)`` & 3-step smoke check on B300
       (192 MiB L2), then automatically enforces 2-way ``B200 == B300`` and 3-way
       ``RTX 5070 Ti == B200 == B300`` bit-exact SHA-256 parity!

  4. **Receipt & Ledger Automation**:
     - Saves ``results/modal_b200_r104.json`` and ``results/modal_b300_r104.json``.
     - Appends exact cost rows to ``/home/agent/src/sleek/results/modal/LEDGER_SM100.md`` under
       ``fcntl.flock`` when ``--record-ledger`` is enabled (default on live runs; NEVER on
       ``--dry-run`` or ``--precompile-only``).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import ctypes
import datetime as dt_mod
import fcntl
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import queue
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np

# Ensure local Sleek dev checkout takes precedence on host (ignored inside Modal container).
THIS_DIR = Path(__file__).resolve().parent
EXP_ROOT = THIS_DIR.parent
SLEEK_REPO = Path("/home/agent/src/sleek")
if (SLEEK_REPO / "python" / "sleek").is_dir() and str(SLEEK_REPO / "python") not in sys.path:
    sys.path.insert(0, str(SLEEK_REPO / "python"))
if (SLEEK_REPO / "packages" / "sleek-ptx" / "src").is_dir() and str(
    SLEEK_REPO / "packages" / "sleek-ptx" / "src"
) not in sys.path:
    sys.path.insert(0, str(SLEEK_REPO / "packages" / "sleek-ptx" / "src"))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

# ---------------------------------------------------------------------------
# Constants, Pricing & Bundle Manifest Specification
# ---------------------------------------------------------------------------

BASE_IMAGE = "nvidia/cuda:13.5.1-base-ubuntu24.04"
PRICES_USD_PER_S: dict[str, float] = {"B200": 0.0021, "B300": 0.0025}
DEFAULT_MAX_USD_BY_GPU: dict[str, float] = {"B200": 1.25, "B300": 0.25}
HARD_MAX_USD_CEILING: float = 2.00
DEFAULT_TARGET = "sm_100f"
DEFAULT_BUNDLE = Path(tempfile.gettempdir()) / "sleek_r104_looped_hnet_smol_bundle"
DEFAULT_CORPORA_DIR = Path("/data/agent/sleek/dl/r104_corpora")
DEFAULT_CORPORA_300M_DIR = Path("/data/agent/sleek/dl/r109_corpora_300m")
RESULTS_DIR = THIS_DIR / "results"
RTX_DECODE_2D_RECEIPT = RESULTS_DIR / "exp6_decode_2d.json"
LEDGER_PATH = SLEEK_REPO / "results" / "modal" / "LEDGER_SM100.md"
LEDGER_BUDGET_CAP_USD = 25.1142

MODAL_MODES: tuple[str, ...] = ("legacy", "gate1_opt", "crossover_v3")
DEFAULT_MAX_USD_BY_MODE: dict[str, float] = {
    "gate1_opt": 0.35,
    "crossover_v3": 1.95,
}
BPE_V16384_FILE = "bpe_v16384.json"
BPE_V16384_MIXED_BPT = 3.5168
B200_V3_BPE_SEQ_LEN = 576
B200_V3_TARGET_BYTES = 200_000_000
B200_V3_EVAL_BYTES = 1_048_576
B200_V3_R_TEST_VALUES: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12)
GATE1_OPT_BATCH_SIZES: tuple[int, ...] = (4, 16)
B200_V3_CROSSOVER_VARIANTS: tuple[str, ...] = (
    "bpe_smol",
    "hnet1_smol",
    "looped_hnet1_smol_v3",
)

DEFAULT_STEPS = 250
DEFAULT_BATCH_SIZE = 4
DEFAULT_TRAIN_SLICE_BYTES = 4 * 1024 * 1024  # ~4 MiB (~2x 2.05 MB train budget)
DEFAULT_VAL_SLICE_BYTES = 512 * 1024  # ~512 KiB held-out mixed_val
DEFAULT_DOMAIN_VAL_SLICE_BYTES = 256 * 1024  # ~256 KiB per-domain val slices
DEFAULT_ENWIK8_VAL_SLICE_BYTES = 128 * 1024  # ~128 KiB enwik8_val slice
DEFAULT_EVAL_MAX_BYTES = 131_072
DEFAULT_DOMAIN_EVAL_MAX_BYTES = 65_536

# Exact 6-variant b200_60m Iso-FLOP comparison (+ Exp 2 entropy_coupled breakthrough arm, <= 1% spread!)
B200_ISO_FLOP_VARIANTS: tuple[str, ...] = (
    "bpe_smol",
    "looped_bpe_smol",
    "hnet1_smol",
    "looped_hnet1_smol",
    "looped_hnet1_smol_ec",
    "looped_hnet2_smol",
)
# Round 107 Crossover-Scale 4-variant b200_60m Iso-FLOP comparison (past ~1,000-step H-Net warmup)
B200_V2_CROSSOVER_VARIANTS: tuple[str, ...] = (
    "bpe_smol",
    "hnet1_smol",
    "looped_hnet1_smol_v2",
    "looped_hnet2_smol_v2",
)

# Clean .py-only staged experiment files preserving exact sibling layout expected by model.py
_STAGED_EXP_FILES: dict[str, tuple[str, ...]] = {
    "looped-hnet-smol": (
        "config.py",
        "model.py",
        "data_pipeline.py",
        "diagnostics.py",
        "decode_2d.py",
        "run_modal.py",
    ),
    "hnet-repro": (
        "config.py",
        "ptx_helpers.py",
        "mamba2_block.py",
        "dc.py",
        "hnet_model.py",
    ),
    "looped-smol": (
        "protocols.py",
        "config.py",
    ),
}

_CORPORA_SLICES: tuple[tuple[str, str, int, bool], ...] = (
    # (corpus_name, split_name, target_bytes, has_domains)
    ("mixed", "train", DEFAULT_TRAIN_SLICE_BYTES, True),
    ("mixed", "val", DEFAULT_VAL_SLICE_BYTES, True),
    ("fineweb", "val", DEFAULT_DOMAIN_VAL_SLICE_BYTES, False),
    ("nemotron_code", "val", DEFAULT_DOMAIN_VAL_SLICE_BYTES, False),
    ("enwik8", "val", DEFAULT_ENWIK8_VAL_SLICE_BYTES, False),
)

_TOKENIZER_FILE = "bpe_mixed_v8192.json"

_DECODE_2D_STAGES: tuple[int, ...] = (1, 2)
_DECODE_2D_R_VALUES: tuple[int, ...] = (1, 2, 4, 7)
_DECODE_2D_SEQ_LEN = 64


# ---------------------------------------------------------------------------
# Small Utilities (Zero PyTorch, Zero Credential Access)
# ---------------------------------------------------------------------------


def _assert_zero_torch(where: str) -> None:
    if "torch" in sys.modules:
        raise RuntimeError(f"Zero-PyTorch invariant violated at {where}: 'torch' is in sys.modules!")


def _normalize_gpus(raw_gpus: Sequence[str]) -> list[str]:
    out: list[str] = []
    for item in raw_gpus:
        for tok in str(item).split(","):
            g = tok.strip().upper()
            if not g:
                continue
            if g not in PRICES_USD_PER_S:
                raise ValueError(
                    f"Unsupported Modal GPU {tok!r}; expected one of {sorted(PRICES_USD_PER_S)}"
                )
            if g not in out:
                out.append(g)
    if not out:
        raise ValueError("At least one GPU must be specified (e.g. --gpus b200 or --gpus b200 b300)")
    return out


def _default_max_usd_for_gpus(gpus: Sequence[str]) -> float:
    return round(sum(DEFAULT_MAX_USD_BY_GPU[g] for g in gpus), 2)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _dir_size_bytes(root: Path, *, ignore_names: tuple[str, ...] = ("__pycache__",)) -> int:
    if not root.exists():
        return 0
    total = 0
    for p in root.rglob("*"):
        if any(part in ignore_names for part in p.parts):
            continue
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


def _current_git_sha(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown00000"


def _find_cutlass_runtime_lib() -> Path:
    """Locate ``libcute_dsl_runtime.so`` (preferring ``cu13`` build in active venv or ``sleek-dev``)."""
    search_roots: list[Path] = []
    spec = importlib.util.find_spec("nvidia_cutlass_dsl")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            search_roots.append(Path(loc))
    # Fallback to sleek-dev venv if running from sleek-remote
    for cand_site in (
        Path("/data/agent/sleek/venvs/sleek-dev/lib64/python3.14/site-packages/nvidia_cutlass_dsl"),
        Path("/data/agent/sleek/venvs/sleek-dev/lib/python3.14/site-packages/nvidia_cutlass_dsl"),
    ):
        if cand_site.is_dir() and cand_site not in search_roots:
            search_roots.append(cand_site)

    cands: list[Path] = []
    for root in search_roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("libcute_dsl_runtime.so")):
            if "stubs" not in p.parts:
                cands.append(p)
    for p in cands:
        if "cu13" in p.parts:
            return p
    if cands:
        return cands[0]
    raise FileNotFoundError(
        "libcute_dsl_runtime.so not found in active venv or /data/agent/sleek/venvs/sleek-dev"
    )


def _find_sleek_native_so() -> Path:
    """Locate Sleek's compiled native extension without importing private modules."""
    import importlib.util

    spec = importlib.util.find_spec("sleek._native")
    if spec is None or not spec.origin:
        raise FileNotFoundError("Could not locate compiled sleek native extension via importlib.util.find_spec")
    return Path(spec.origin).resolve()


def _detect_cutlass_dsl_version() -> str:
    try:
        return str(importlib.metadata.version("nvidia-cutlass-dsl"))
    except importlib.metadata.PackageNotFoundError:
        return "4.9.0"


def _preload_cute_runtime(bundle_dir: Path) -> str | None:
    cute_so = bundle_dir / "lib" / "libcute_dsl_runtime.so"
    if cute_so.is_file():
        ctypes.CDLL(str(cute_so), mode=ctypes.RTLD_GLOBAL)
        return str(cute_so)
    return None


def _build_b200_variant_config(
    variant: str,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    steps: int = DEFAULT_STEPS,
    v2_recipe: Mapping[str, Any] | None = None,
) -> Any:
    import dataclasses

    import config as cfg_mod

    is_ec = variant == "looped_hnet1_smol_ec"
    is_v2_1 = variant == "looped_hnet1_smol_v2"
    is_v2_2 = variant == "looped_hnet2_smol_v2"
    if is_ec or is_v2_1:
        preset_variant = "looped_hnet1_smol"
    elif is_v2_2:
        preset_variant = "looped_hnet2_smol"
    else:
        preset_variant = variant
    base = cfg_mod.get_preset(preset_variant, "b200_60m", budget="iso_flop")
    eff_steps = max(1, int(steps))
    warmup = min(100, max(1, eff_steps // 10)) if eff_steps >= 500 else min(25, max(1, eff_steps // 10))
    overrides: dict[str, Any] = {
        "batch_size": int(batch_size),
        "micro_steps": 1,
        "total_steps": eff_steps,
        "warmup_steps": warmup,
        "z_loss_coeff": 0.0,
        "dtype": "bfloat16",
    }
    if is_ec:
        overrides["name"] = "looped_hnet1_smol_b200_60m_iso_flop_ec"
        overrides["depth_mode"] = "entropy_coupled"
        overrides["allow_noncausal_legacy"] = True
    elif is_v2_1 or is_v2_2:
        rec = dict(v2_recipe or {})
        dm = str(rec.get("depth_mode", "entropy_coupled_v2"))
        overrides["name"] = f"{preset_variant}_b200_60m_iso_flop_v2"
        overrides["depth_mode"] = dm
        if dm in cfg_mod.NONCAUSAL_LEGACY_DEPTH_MODES:
            overrides["allow_noncausal_legacy"] = True
        overrides["injection_mode"] = str(rec.get("injection_mode", "none"))
        overrides["core_lr_scale"] = float(rec.get("core_lr_scale", 2.0))
        overrides["bptt_steps"] = rec.get("bptt_steps", None)
        overrides["detach_prelude"] = bool(rec.get("detach_prelude", True))
        overrides["residual_bypass_scale"] = float(rec.get("residual_bypass_scale", 1.0))
        overrides["residual_proj_lr_scale"] = float(rec.get("residual_proj_lr_scale", 1.0))
    cfg = base.with_overrides(**overrides)
    if (is_v2_1 or is_v2_2) and v2_recipe and float(v2_recipe.get("ratio_loss_weight", 0.03)) != 0.03 and cfg.stages:
        st0 = dataclasses.replace(cfg.stages[0], ratio_loss_weight=float(v2_recipe["ratio_loss_weight"]))
        cfg = cfg.with_overrides(stages=(st0, *cfg.stages[1:]))
    return cfg


def _assert_v3_causal_modal_config(cfg: Any) -> None:
    """Fail-closed causality guard for Round 109 v3 Modal B200 runs."""
    import config as cfg_mod

    if cfg.depth_mode in cfg_mod.NONCAUSAL_LEGACY_DEPTH_MODES or bool(cfg.allow_noncausal_legacy):
        raise ValueError(
            f"Modal v3 causality guard refused non-causal legacy depth_mode={cfg.depth_mode!r} on {cfg.name!r}"
        )
    if cfg.depth_mode not in cfg_mod.CAUSAL_V3_DEPTH_MODES:
        raise ValueError(
            f"Modal v3 causality guard refused depth_mode={cfg.depth_mode!r}; "
            f"expected one of {cfg_mod.CAUSAL_V3_DEPTH_MODES}"
        )


def _build_b200_v3_config(
    variant: str,
    *,
    batch_size: int = 16,
    steps: int = 6104,
    v3_depth_mode: str = "causal_pchunk_depth",
    v3_overrides: Mapping[str, Any] | None = None,
    m_cap_ratio: float = 1.25,
    use_mxfp8_byte_proj: bool = False,
    bpe_bpt: float = BPE_V16384_MIXED_BPT,
) -> Any:
    """Build strictly causal LR-matched ``b200_60m`` Round 109 v3 configs.

    LR matching:
      - ``bpe_smol`` (V=16384, L=576): ``peak_lr=1e-3, min_lr=1e-4``
      - ``hnet1_smol`` & ``looped_hnet1_smol_v3`` (L=2048): ``peak_lr=5e-4, min_lr=5e-5`` with
        ``s0.lr_multiplier=2.0 -> 1e-3`` and ``core_lr_scale=2.0 -> 1e-3`` (exact effective LR match!).
    """
    import config as cfg_mod

    dm = str(v3_depth_mode).strip()
    if dm not in cfg_mod.CAUSAL_V3_DEPTH_MODES:
        raise ValueError(f"v3_depth_mode={dm!r} refused; must be one of {cfg_mod.CAUSAL_V3_DEPTH_MODES}")

    extra = dict(v3_overrides or {})
    if bool(extra.get("allow_noncausal_legacy", False)):
        raise ValueError("v3_overrides refuses allow_noncausal_legacy=True")
    if "depth_mode" in extra and str(extra["depth_mode"]) not in cfg_mod.CAUSAL_V3_DEPTH_MODES:
        raise ValueError(f"v3_overrides depth_mode={extra['depth_mode']!r} not in {cfg_mod.CAUSAL_V3_DEPTH_MODES}")

    eff_steps = max(1, int(steps))
    warmup = min(200, max(1, eff_steps // 20)) if eff_steps >= 500 else min(25, max(1, eff_steps // 10))

    if variant == "bpe_smol":
        base = cfg_mod.get_preset("bpe_smol", "b200_60m", budget="iso_flop")
        ov: dict[str, Any] = {
            "name": "bpe_smol_v16384_b200_60m_v3",
            "vocab_size": 16384,
            "seq_len": B200_V3_BPE_SEQ_LEN,
            "bpe_bytes_per_token": float(bpe_bpt),
            "batch_size": int(batch_size),
            "micro_steps": 1,
            "total_steps": eff_steps,
            "warmup_steps": warmup,
            "peak_lr": 1e-3,
            "min_lr": 1e-4,
            "z_loss_coeff": 0.0,
            "dtype": "bfloat16",
            "keep_residual_2d": True,
        }
        cfg = base.with_overrides(**ov)
    elif variant == "hnet1_smol":
        base = cfg_mod.get_preset("hnet1_smol", "b200_60m", budget="iso_flop")
        ov = {
            "name": "hnet1_smol_b200_60m_v3",
            "batch_size": int(batch_size),
            "micro_steps": 1,
            "total_steps": eff_steps,
            "warmup_steps": warmup,
            "peak_lr": 5e-4,
            "min_lr": 5e-5,
            "core_lr_scale": 2.0,
            "z_loss_coeff": 0.0,
            "dtype": "bfloat16",
            "split_dt_proj": True,
            "reset_ssd_on_doc": True,
            "keep_residual_2d": True,
            "use_mxfp8_byte_proj": bool(use_mxfp8_byte_proj),
            "stage_ratio_loss_weight": 0.50,
        }
        cfg = base.with_overrides(**ov)
        if m_cap_ratio is not None:
            cfg = cfg.with_m_cap_ratio(float(m_cap_ratio))
    elif variant in ("looped_hnet1_smol_v3", "looped_hnet1_smol"):
        base = cfg_mod.get_preset("looped_hnet1_smol", "b200_60m", budget="iso_flop")
        ov = {
            "name": f"looped_hnet1_smol_b200_60m_v3_{dm}",
            "batch_size": int(batch_size),
            "micro_steps": 1,
            "total_steps": eff_steps,
            "warmup_steps": warmup,
            "peak_lr": 5e-4,
            "min_lr": 5e-5,
            "loop_depth": int(extra.pop("loop_depth", base.loop_depth)),
            "depth_mode": dm,
            "ouro_deep_sup_mode": str(extra.pop("ouro_deep_sup_mode", "two_step")),
            "mor_loss_weight": float(extra.pop("mor_loss_weight", 0.05)),
            "injection_mode": "none",
            "core_lr_scale": 2.0,
            "bptt_steps": None,
            "detach_prelude": True,
            "residual_proj_lr_scale": float(extra.pop("residual_proj_lr_scale", 0.25)),
            "z_loss_coeff": 0.0,
            "dtype": "bfloat16",
            "split_dt_proj": True,
            "reset_ssd_on_doc": True,
            "keep_residual_2d": True,
            "use_mxfp8_byte_proj": bool(use_mxfp8_byte_proj),
            "stage_ratio_loss_weight": float(extra.pop("stage_ratio_loss_weight", 0.50)),
        }
        if dm == "random_depth":
            ov["random_depth_min"] = int(extra.pop("random_depth_min", 1))
            ov["random_depth_max"] = int(extra.pop("random_depth_max", ov["loop_depth"]))
        ov.update(extra)
        cfg = base.with_overrides(**ov)
        if m_cap_ratio is not None:
            cfg = cfg.with_m_cap_ratio(float(m_cap_ratio))
    else:
        raise ValueError(f"Unsupported b200 v3 variant {variant!r}")

    _assert_v3_causal_modal_config(cfg)
    ok_align, issues = cfg.check_blackwell_alignment()
    if not ok_align:
        raise ValueError(f"Unaligned b200 v3 config {cfg.name}: {issues}")
    return cfg


def _make_modal_trainer(
    mdl: Any,
    *,
    batch_size: int,
    seed: int,
    enable_pdl: bool = False,
    act_grad_dtype: str = "float32",
    pin_core_l2: bool = False,
    name: str | None = None,
) -> tuple[Any, Any | None, dict[str, Any]]:
    """Build a CUDA ``ag.Trainer`` wiring ``enable_pdl``, ``act_grad_dtype``, and L2 core arena pinning."""
    import decode_2d
    import model as mdl_mod
    import sleek.autograd as ag

    c = mdl.cfg
    eff_dt = "bfloat16"
    p_specs = mdl.param_specs(dtype=eff_dt)
    init_np = mdl.init_params(seed=int(seed))
    p_cuda = mdl_mod.params_to_cuda(init_np, p_specs, dtype=eff_dt)
    l2_arena: Any | None = None
    l2_meta: dict[str, Any] = {"enabled": bool(pin_core_l2), "pinned": False, "arena_bytes": 0}
    if pin_core_l2:
        l2_arena, p_cuda, l2_span = decode_2d.pack_training_core_weights_arena(
            p_cuda, dtype=eff_dt, device="cuda"
        )
        l2_meta = {
            "enabled": True,
            "pinned": bool(l2_span[1] > 0),
            "arena_ptr": int(l2_span[0]),
            "arena_bytes": int(l2_span[1]),
            "arena_mib": round(float(l2_span[1]) / float(1 << 20), 3),
        }
    auto_unused = bool(
        c.is_truncated_bptt or (c.train_loop_depth is not None and c.loop_depth != c.train_loop_depth)
    )
    loss_fn = mdl.make_loss_fn(
        batch_size=int(batch_size),
        dtype=eff_dt,
        ignore_index=-100,
        use_embedding_segments=True,
        return_aux=True,
    )
    b_specs = mdl.batch_specs(batch_size=int(batch_size), use_embedding_segments=True)
    trainer = ag.Trainer(
        loss_fn,
        params=p_cuda,
        batch_specs=b_specs,
        lr=float(c.peak_lr),
        betas=(float(c.adam_beta1), float(c.adam_beta2)),
        eps=float(c.adam_eps),
        weight_decay=float(c.weight_decay),
        param_lr_scales=mdl.param_lr_scales(),
        param_wd_scales=mdl.param_wd_scales(),
        max_grad_norm=float(c.max_grad_norm),
        master_weights=True,
        stochastic_rounding=False,
        optimizer="adamw",
        lr_schedule=mdl.make_lr_schedule(),
        micro_steps=1,
        device="cuda",
        allow_unused_params=auto_unused,
        act_grad_dtype=str(act_grad_dtype),
        enable_pdl=bool(enable_pdl),
        name=(f"modal_{c.name}" if name is None else str(name)),
    )
    return trainer, l2_arena, l2_meta


# ---------------------------------------------------------------------------
# Compact Real-Byte Corpora Slicing (Exact Document Boundaries, Zero Downloads)
# ---------------------------------------------------------------------------


def _inspect_slice_plan(
    corpora_dir: Path,
    *,
    train_slice_bytes: int = DEFAULT_TRAIN_SLICE_BYTES,
    val_slice_bytes: int = DEFAULT_VAL_SLICE_BYTES,
    domain_val_slice_bytes: int = DEFAULT_DOMAIN_VAL_SLICE_BYTES,
    enwik8_val_slice_bytes: int = DEFAULT_ENWIK8_VAL_SLICE_BYTES,
    tokenizer_file: str = _TOKENIZER_FILE,
) -> list[dict[str, Any]]:
    """Compute exact document-aligned slice statistics without copying any bytes."""
    plan: list[dict[str, Any]] = []
    for corpus, split, _default_cap, has_domains in _CORPORA_SLICES:
        if corpus == "mixed" and split == "train":
            cap = int(train_slice_bytes)
        elif corpus == "mixed" and split == "val":
            cap = int(val_slice_bytes)
        elif corpus == "enwik8" and split == "val":
            cap = int(enwik8_val_slice_bytes)
        else:
            cap = int(domain_val_slice_bytes)
        bin_p = corpora_dir / f"{corpus}_{split}.bin"
        docs_p = corpora_dir / f"{corpus}_{split}_docs.npy"
        doms_p = corpora_dir / f"{corpus}_{split}_domains.npy"
        if not bin_p.is_file() or not docs_p.is_file():
            raise FileNotFoundError(
                f"Missing real corpus file {bin_p} or {docs_p}. Run prepare_corpora.py first."
            )
        ends = np.load(docs_p).astype(np.int64, copy=False)
        k = int(np.searchsorted(ends, cap, side="right"))
        k = min(max(k, 1), len(ends))
        sub_ends = ends[:k]
        slice_bytes = int(sub_ends[-1])
        rec: dict[str, Any] = {
            "corpus": corpus,
            "split": split,
            "source_bin": str(bin_p),
            "source_bytes": int(bin_p.stat().st_size),
            "slice_bytes": slice_bytes,
            "slice_docs": k,
            "total_docs": len(ends),
            "has_domains": bool(has_domains and doms_p.is_file()),
        }
        if has_domains and doms_p.is_file():
            doms = np.load(doms_p)[:k]
            lens = np.diff(np.concatenate(([0], sub_ends)))
            names = {0: "fineweb", 1: "nemotron_code", 2: "enwik8"}
            rec["domain_shares"] = {
                names[d]: round(float(lens[doms == d].sum()) / max(1, slice_bytes), 4)
                for d in (0, 1, 2)
            }
        plan.append(rec)
    tok_p = corpora_dir / tokenizer_file
    if not tok_p.is_file() and tokenizer_file == BPE_V16384_FILE:
        alt_tok = corpora_dir / "bpe_mixed_v16384.json"
        if alt_tok.is_file():
            tok_p = alt_tok
    if not tok_p.is_file():
        raise FileNotFoundError(f"Missing BPE tokenizer {tok_p}. Run prepare_corpora.py first.")
    plan.append(
        {
            "corpus": "tokenizer",
            "split": tok_p.stem,
            "source_bin": str(tok_p),
            "dst_name": tokenizer_file,
            "source_bytes": int(tok_p.stat().st_size),
            "slice_bytes": int(tok_p.stat().st_size),
            "slice_docs": 0,
            "total_docs": 0,
            "has_domains": False,
        }
    )
    return plan


def _stage_corpora_slices(
    corpora_src: Path,
    corpora_dst: Path,
    *,
    train_slice_bytes: int = DEFAULT_TRAIN_SLICE_BYTES,
    val_slice_bytes: int = DEFAULT_VAL_SLICE_BYTES,
    domain_val_slice_bytes: int = DEFAULT_DOMAIN_VAL_SLICE_BYTES,
    enwik8_val_slice_bytes: int = DEFAULT_ENWIK8_VAL_SLICE_BYTES,
    tokenizer_file: str = _TOKENIZER_FILE,
) -> dict[str, Any]:
    """Slice compact real-byte corpora on exact document boundaries into ``corpora_dst``."""
    corpora_dst.mkdir(parents=True, exist_ok=True)
    plan = _inspect_slice_plan(
        corpora_src,
        train_slice_bytes=train_slice_bytes,
        val_slice_bytes=val_slice_bytes,
        domain_val_slice_bytes=domain_val_slice_bytes,
        enwik8_val_slice_bytes=enwik8_val_slice_bytes,
        tokenizer_file=tokenizer_file,
    )
    staged: list[dict[str, Any]] = []
    total_bytes = 0

    for item in plan:
        corpus = str(item["corpus"])
        split = str(item["split"])
        if corpus == "tokenizer":
            src_tok = Path(item["source_bin"])
            dst_name = str(item.get("dst_name", tokenizer_file))
            dst_tok = corpora_dst / dst_name
            shutil.copy2(src_tok, dst_tok)
            sz = dst_tok.stat().st_size
            total_bytes += sz
            staged.append(
                {
                    "file": dst_name,
                    "bytes": sz,
                    "sha256": _sha256_file(dst_tok),
                }
            )
            continue

        k = int(item["slice_docs"])
        n_bytes = int(item["slice_bytes"])
        src_bin = corpora_src / f"{corpus}_{split}.bin"
        src_docs = corpora_src / f"{corpus}_{split}_docs.npy"
        src_doms = corpora_src / f"{corpus}_{split}_domains.npy"

        dst_bin = corpora_dst / f"{corpus}_{split}.bin"
        dst_docs = corpora_dst / f"{corpus}_{split}_docs.npy"

        with src_bin.open("rb") as fin, dst_bin.open("wb") as fout:
            rem = n_bytes
            while rem > 0:
                buf = fin.read(min(rem, 1 << 20))
                if not buf:
                    break
                fout.write(buf)
                rem -= len(buf)
        assert dst_bin.stat().st_size == n_bytes, f"Short slice write for {dst_bin}"

        sub_ends = np.load(src_docs).astype(np.int64, copy=False)[:k].copy()
        assert int(sub_ends[-1]) == n_bytes
        np.save(dst_docs, sub_ends)

        total_bytes += dst_bin.stat().st_size + dst_docs.stat().st_size
        entry: dict[str, Any] = {
            "corpus": corpus,
            "split": split,
            "bytes": n_bytes,
            "docs": k,
            "bin_sha256": _sha256_file(dst_bin),
        }
        if item["has_domains"] and src_doms.is_file():
            dst_doms = corpora_dst / f"{corpus}_{split}_domains.npy"
            sub_doms = np.load(src_doms)[:k].copy()
            np.save(dst_doms, sub_doms)
            total_bytes += dst_doms.stat().st_size
            entry["domain_shares"] = item.get("domain_shares", {})
        staged.append(entry)

    return {
        "source_dir": str(corpora_src),
        "total_bytes": total_bytes,
        "entries": staged,
    }


# ---------------------------------------------------------------------------
# Stage 1: Local Offline CPU Precompilation & Bundle Builder ($0.00)
# ---------------------------------------------------------------------------


def _clear_sleek_compile_caches() -> None:
    """Clear in-memory caches via public APIs so every precompiled kernel is tracked for clean bundle staging."""
    import sleek.autograd as ag

    ag.clear_autograd_kernel_cache()


def _resolve_warm_cache_dirs() -> tuple[Path, Path]:
    """Return persistent host ``(sleek_home, ptx_cubin_cache)`` directories without wiping them."""
    raw_home = os.environ.get("SLEEK_HOME", "").strip()
    warm_home = Path(raw_home).expanduser().resolve() if raw_home else (Path.home() / ".cache" / "sleek").resolve()
    raw_ptx = os.environ.get("SLEEK_PTX_CUBIN_CACHE", "").strip()
    if raw_ptx and raw_ptx.lower() not in ("0", "off", "none", "false", "no"):
        warm_ptx = Path(raw_ptx).expanduser().resolve()
    else:
        base = os.environ.get("SLEEK_CACHE_DIR", "").strip() or str(warm_home)
        warm_ptx = (Path(base).expanduser().resolve() / "ptx_cubins").resolve()
    warm_home.mkdir(parents=True, exist_ok=True)
    warm_ptx.mkdir(parents=True, exist_ok=True)
    return warm_home, warm_ptx


def _bundle_max_workers() -> int:
    for key in ("GPU_GATE_CPUS", "SLEEK_CPU_LIMIT"):
        raw = os.environ.get(key, "").strip()
        if raw.isdigit() and int(raw) >= 1:
            return min(int(raw), max(1, int(os.cpu_count() or 4)))
    return min(7, max(1, int(os.cpu_count() or 4)))


def _stage_file_hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


class _WarmCacheTracker:
    """Track every PTX cubin key and AOT ``.so`` entry touched in persistent host caches during bundle build."""

    def __init__(self, warm_home: Path, warm_ptx: Path) -> None:
        self.warm_home = warm_home.resolve()
        self.warm_ptx = warm_ptx.resolve()
        self._lock = threading.Lock()
        self.ptx_keys: set[str] = set()
        self.aot_entry_dirs: set[Path] = set()
        self.aot_so_files: set[Path] = set()
        self._orig_ptx: Any = None
        self._orig_aot: Any = None
        self._orig_bwd: Any = None
        self._wrapped_ptx: Any = None
        self._wrapped_aot: Any = None
        self._wrapped_bwd: Any = None
        self._ptx_mod: Any = None
        self._aot_mod: Any = None
        self._bwd_mod: Any = None

    def _record_ptx(self, ckey: str) -> None:
        with self._lock:
            self.ptx_keys.add(ckey)

    def _record_aot_so(self, so_path: Path) -> None:
        resolved = Path(so_path).resolve()
        with self._lock:
            self.aot_entry_dirs.add(resolved.parent)
            self.aot_so_files.add(resolved)

    def __enter__(self) -> Self:
        import sleek.ptx as ptx_mod
        import sleek.remote.aot_cache as aot_mod
        import sleek.remote.attn_bwd as bwd_mod

        self._ptx_mod = ptx_mod
        self._aot_mod = aot_mod
        self._bwd_mod = bwd_mod
        orig_ptx = ptx_mod.compile_ptx_to_cubin
        orig_aot = aot_mod.compile_program_aot
        orig_bwd = bwd_mod.compile_attention_bwd_aot
        self._orig_ptx = orig_ptx
        self._orig_aot = orig_aot
        self._orig_bwd = orig_bwd
        tracker = self

        def _tracked_ptx(
            ptx_src: str,
            target: str,
            *,
            allow_spill: bool = False,
            acf_path: str | os.PathLike[str] | None = None,
            lint: bool = False,
            extra_flags: tuple[str, ...] = (),
        ) -> tuple[bytes, dict[str, int]]:
            eff_flags = tuple(str(f) for f in extra_flags)
            _, acf_sha = ptx_mod.resolve_acf_provenance(acf_path)
            parts: list[str] = [str(target)]
            if acf_sha:
                parts.append(acf_sha)
            if eff_flags:
                parts.append("\x1f".join(eff_flags))
            parts.append(ptx_src)
            ckey = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:24]
            res = orig_ptx(
                ptx_src,
                target,
                allow_spill=allow_spill,
                acf_path=acf_path,
                lint=lint,
                extra_flags=extra_flags,
            )
            tracker._record_ptx(ckey)
            return res

        def _tracked_aot(*args: Any, **kwargs: Any) -> Any:
            art = orig_aot(*args, **kwargs)
            so_p = getattr(art, "so_path", None)
            if so_p is not None:
                tracker._record_aot_so(Path(so_p))
            return art

        def _tracked_bwd(*args: Any, **kwargs: Any) -> Any:
            art = orig_bwd(*args, **kwargs)
            stages = getattr(art, "stages", None)
            if isinstance(stages, Mapping):
                for st in stages.values():
                    if isinstance(st, Mapping) and st.get("so_path"):
                        tracker._record_aot_so(Path(st["so_path"]))
            return art

        self._wrapped_ptx = _tracked_ptx
        self._wrapped_aot = _tracked_aot
        self._wrapped_bwd = _tracked_bwd

        ptx_mod.compile_ptx_to_cubin = _tracked_ptx  # type: ignore[assignment]
        aot_mod.compile_program_aot = _tracked_aot  # type: ignore[assignment]
        bwd_mod.compile_attention_bwd_aot = _tracked_bwd  # type: ignore[assignment]
        for mod in list(sys.modules.values()):
            md = getattr(mod, "__dict__", None)
            if not isinstance(md, dict):
                continue
            if md.get("compile_ptx_to_cubin") is orig_ptx:
                md["compile_ptx_to_cubin"] = _tracked_ptx
            if md.get("compile_program_aot") is orig_aot:
                md["compile_program_aot"] = _tracked_aot
            if md.get("compile_attention_bwd_aot") is orig_bwd:
                md["compile_attention_bwd_aot"] = _tracked_bwd
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._ptx_mod is not None and self._orig_ptx is not None:
            self._ptx_mod.compile_ptx_to_cubin = self._orig_ptx
        if self._aot_mod is not None and self._orig_aot is not None:
            self._aot_mod.compile_program_aot = self._orig_aot
        if self._bwd_mod is not None and self._orig_bwd is not None:
            self._bwd_mod.compile_attention_bwd_aot = self._orig_bwd
        for mod in list(sys.modules.values()):
            md = getattr(mod, "__dict__", None)
            if not isinstance(md, dict):
                continue
            if self._wrapped_ptx is not None and md.get("compile_ptx_to_cubin") is self._wrapped_ptx:
                md["compile_ptx_to_cubin"] = self._orig_ptx
            if self._wrapped_aot is not None and md.get("compile_program_aot") is self._wrapped_aot:
                md["compile_program_aot"] = self._orig_aot
            if self._wrapped_bwd is not None and md.get("compile_attention_bwd_aot") is self._wrapped_bwd:
                md["compile_attention_bwd_aot"] = self._orig_bwd

    def stage_into(self, ptx_dst: Path, sleek_home_dst: Path) -> tuple[int, int]:
        """Hardlink/copy ONLY the tracked cubins and AOT ``.so`` entries into clean bundle dirs."""
        ptx_dst.mkdir(parents=True, exist_ok=True)
        sleek_home_dst.mkdir(parents=True, exist_ok=True)
        n_cubins = 0
        for ckey in sorted(self.ptx_keys):
            src_bin = self.warm_ptx / f"{ckey}.cubin"
            src_meta = self.warm_ptx / f"{ckey}.json"
            if not (src_bin.is_file() and src_meta.is_file()):
                raise FileNotFoundError(
                    f"Tracked warm-cache PTX artifact missing: {src_bin} / {src_meta}"
                )
            _stage_file_hardlink_or_copy(src_bin, ptx_dst / src_bin.name)
            _stage_file_hardlink_or_copy(src_meta, ptx_dst / src_meta.name)
            n_cubins += 1

        n_sos = 0
        for edir in sorted(self.aot_entry_dirs):
            if not edir.is_dir():
                raise FileNotFoundError(f"Tracked warm-cache AOT entry missing: {edir}")
            try:
                rel = edir.relative_to(self.warm_home)
            except ValueError:
                rel = Path("cache") / "aot" / edir.parent.name / edir.name
            dst_edir = sleek_home_dst / rel
            dst_edir.mkdir(parents=True, exist_ok=True)
            for fp in sorted(edir.iterdir()):
                if not fp.is_file() or fp.name.endswith(".lock") or ".tmp." in fp.name:
                    continue
                _stage_file_hardlink_or_copy(fp, dst_edir / fp.name)
                if fp.suffix == ".so":
                    n_sos += 1
        return n_cubins, n_sos


def _make_gate1_bf16_gemm_program() -> Any:
    """Build the dynamic-shape BF16 GEMM program used for static vs ``tcgen05.tile_schedule=clc`` A/B."""
    from sleek.dsl import BF16, dims, dt, kernel, round_to

    M, N, K = dims(M=None, N=None, K=None)

    def fn(a, b):
        return {"c": BF16(round_to(a @ b.T, dt.bf16))}

    # Avoid PEP-563 stringified annotations under ``from __future__ import annotations``.
    fn.__annotations__ = {"a": BF16[M, K], "b": BF16[N, K]}
    return kernel(name="r109_gate1_bf16_gemm", target="sm_100f")(fn)


def _gate1_clc_gemm_shapes(batch_size: int) -> list[tuple[str, int, int, int]]:
    bs = int(batch_size)
    return [
        ("byte_in_proj_zxbc", bs * 2048, 1088, 256),
        ("byte_out_proj", bs * 2048, 256, 512),
        ("core_qkv", bs * 432, 768, 768),
        ("core_mlp_up", bs * 432, 2432, 768),
        ("core_mlp_down", bs * 432, 768, 2432),
        ("bpe_mlp_up", bs * B200_V3_BPE_SEQ_LEN, 2048, 768),
    ]


def _precompile_all_pure_ptx(target: str) -> list[dict[str, Any]]:
    """Precompile every pure-PTX kernel for ``decode_2d``, ``hnet-repro`` (+ v3), and ``model.py`` (+ v3) in parallel."""
    import decode_2d
    import model as mdl_mod
    from sleek.algorithms import gated_ema_step_ptx, prefix_chunk_indices_ptx
    from sleek.dsl.block_mask import (
        emit_doc_block_csr_bwd_pack_ptx,
        emit_doc_block_csr_bwd_rank_ptx,
        emit_doc_block_csr_fwd_ptx,
        emit_doc_block_state_ptx,
    )
    from sleek.ptx import CompilePtxSpec, compile_ptx_batch
    from sleek.ssm import causal_conv1d_step_ptx, ssd_step_ptx

    hr_mods = mdl_mod.load_hnet_repro_modules()
    hr_ptx = hr_mods["ptx_helpers"]
    hr_mb = hr_mods["mamba2_block"]

    # 1. Collect all direct pure-PTX emitters (single lint inside compile_ptx_batch, zero duplicate lint_text!)
    direct_items: list[tuple[str, str]] = [
        (
            "decode_2d/causal_conv1d_step_bf16_k4_silu",
            causal_conv1d_step_ptx(
                target,
                kernel_size=4,
                dtype="bfloat16",
                state_dtype="bfloat16",
                weight_dtype="bfloat16",
                has_bias=True,
                bias_dtype="bfloat16",
                silu=True,
                has_reset=False,
            ),
        )
    ]
    for p_dim in (32, 64):
        direct_items.append(
            (
                f"decode_2d/ssd_step_p{p_dim}_n16_bf16dt_sp_D_z",
                ssd_step_ptx(
                    target,
                    headdim=p_dim,
                    dstate=16,
                    dt_dtype="bfloat16",
                    has_dt_bias=True,
                    dt_bias_dtype="float32",
                    dt_softplus=True,
                    has_dt_limit=False,
                    has_D=True,
                    d_dtype="float32",
                    has_z=True,
                ),
            )
        )
    for odt in ("bfloat16", "float32"):
        direct_items.append(
            (
                f"decode_2d/gated_ema_step_bf16_f32_{odt}_sp",
                gated_ema_step_ptx(
                    target,
                    x_dtype="bfloat16",
                    p_dtype="float32",
                    out_dtype=odt,
                    scalar_p=True,
                ),
            )
        )

    # Cover every BF16/FP32 gradient combination that dynamic autograd lowering can pass
    kn_rb, ptx_rb = hr_ptx.router_prob_bwd_ptx(target, dcos_dtype="bfloat16")
    direct_items.append((f"hnet_repro/{kn_rb}", ptx_rb))
    for mc in (False, True):
        kn_sf, ptx_sf = hr_ptx.ste_modulate_fwd_ptx(target, z_dtype="float32", multiply_c=mc)
        direct_items.append((f"hnet_repro/{kn_sf}", ptx_sf))
    for zdt in ("bfloat16", "float32"):
        for dydt in ("bfloat16", "float32"):
            for dzdt in ("bfloat16", "float32"):
                for mc in (False, True):
                    kn_sb, ptx_sb = hr_ptx.ste_modulate_bwd_ptx(
                        target, z_dtype=zdt, dy_dtype=dydt, dz_dtype=dzdt, multiply_c=mc
                    )
                    direct_items.append((f"hnet_repro/{kn_sb}", ptx_sb))
    for a_dt, b_dt in (("bfloat16", "float32"), ("float32", "bfloat16")):
        kn_sp, ptx_sp = hr_ptx.split_channels_3_ptx(target, in_dtype=a_dt, out_dtype=b_dt)
        direct_items.append((f"hnet_repro/{kn_sp}", ptx_sp))
        kn_cc, ptx_cc = hr_ptx.concat_channels_3_ptx(target, in_dtype=a_dt, out_dtype=b_dt)
        direct_items.append((f"hnet_repro/{kn_cc}", ptx_cc))

    for ff in (True, False):
        direct_items.append(
            (
                f"hnet_repro/prefix_chunk_ff{int(ff)}",
                prefix_chunk_indices_ptx(target, force_first=ff),
            )
        )
    direct_items.extend(
        [
            ("block_mask/doc_block_state", emit_doc_block_state_ptx(target)),
            ("block_mask/doc_block_csr_fwd", emit_doc_block_csr_fwd_ptx(target)),
            ("block_mask/doc_block_csr_bwd_rank", emit_doc_block_csr_bwd_rank_ptx(target)),
            ("block_mask/doc_block_csr_bwd_pack", emit_doc_block_csr_bwd_pack_ptx(target)),
        ]
    )

    # looped-hnet-smol/model.py r104_* custom_vjp pure-PTX helpers (BF16 + FP32)
    r104_emitters: list[tuple[str, str]] = [
        mdl_mod._gather_rope_by_pos_ptx(target),
        mdl_mod._compose_byte_offsets_ptx(target),
        mdl_mod._row_dot_bias_bwd_b_ptx(target),
        mdl_mod._kl_term_fwd_ptx(target),
        mdl_mod._kl_term_bwd_ptx(target),
        mdl_mod._entropy_coupled_weights_ptx(target),
        mdl_mod._entropy_coupled_v2_weights_ptx(target),
        mdl_mod._step_delta_l2_reduce_ptx(target),
        mdl_mod._extract_col_f32_ptx(target),
        mdl_mod._write_col_k_f32_ptx(target),
        mdl_mod._fill_col_const_f32_ptx(target),
        mdl_mod._raw_boundary_sum_ptx(target),
    ]
    for dt in ("bfloat16", "float32"):
        r104_emitters.extend(
            [
                mdl_mod._loopformer_mix_fwd_ptx(target, dt=dt),
                mdl_mod._row_dot_bias_fwd_ptx(target, x_dt=dt),
                mdl_mod._row_dot_bias_bwd_x_ptx(target, dx_dt=dt),
                mdl_mod._row_dot_bias_bwd_w_ptx(target, x_dt=dt),
                mdl_mod._row_scale_fwd_ptx(target, dt=dt),
                mdl_mod._step_delta_l2_ptx(target, dt=dt),
            ]
        )
    for a_dt in ("bfloat16", "float32"):
        for b_dt in ("bfloat16", "float32"):
            r104_emitters.extend(
                [
                    mdl_mod._loopformer_mix_bwd_h_ptx(target, dy_dt=a_dt, dh_dt=b_dt),
                    mdl_mod._loopformer_mix_bwd_s_ptx(target, h_dt=a_dt, dy_dt=b_dt),
                ]
            )
            for c_dt in ("bfloat16", "float32"):
                r104_emitters.append(
                    mdl_mod._row_scale_bwd_ptx(target, h_dt=a_dt, dy_dt=b_dt, dh_dt=c_dt)
                )
    for kname, ptx_src in r104_emitters:
        direct_items.append((f"r104_model/{kname}", ptx_src))

    # 2. Dry-collect every emitter from the 4 module audit helpers so ALL 170+ PTX kernels compile in ONE batch!
    #    Thread-scoped stubs ensure concurrent threads calling these modules still hit their real compile_ptx_to_cubin.
    helper_mods = (decode_2d, hr_ptx, hr_mb, mdl_mod)
    owner_tid = threading.get_ident()
    saved_bindings: list[tuple[Any, Any]] = [(m, m.compile_ptx_to_cubin) for m in helper_mods]
    collected_mod_specs: list[CompilePtxSpec] = []
    _dummy_stats = {
        "regs": 0,
        "stack_bytes": 0,
        "spill_stores": 0,
        "spill_loads": 0,
        "smem_bytes": 0,
        "cmem_bytes": 0,
    }

    def _make_scoped_collect_stub(orig_fn: Any) -> Any:
        def _collect_stub(
            ptx_src: str,
            target: str,
            *,
            allow_spill: bool = False,
            acf_path: str | os.PathLike[str] | None = None,
            lint: bool = False,
            extra_flags: tuple[str, ...] = (),
        ) -> tuple[bytes, dict[str, int]]:
            if threading.get_ident() != owner_tid:
                return orig_fn(
                    ptx_src,
                    target,
                    allow_spill=allow_spill,
                    acf_path=acf_path,
                    lint=lint,
                    extra_flags=extra_flags,
                )
            collected_mod_specs.append(
                CompilePtxSpec(
                    ptx_src=ptx_src,
                    target=str(target),
                    allow_spill=bool(allow_spill),
                    acf_path=acf_path,
                    lint=bool(lint),
                    extra_flags=tuple(str(f) for f in extra_flags),
                )
            )
            return b"", dict(_dummy_stats)

        return _collect_stub

    try:
        for m, orig_fn in saved_bindings:
            m.compile_ptx_to_cubin = _make_scoped_collect_stub(orig_fn)
        decode_2d.compile_all_decode_2d_v3_ptx(targets=(target,))
        hr_ptx.compile_all_hnet_ptx_helpers(targets=(target,))
        hr_mb.compile_all_mamba2_v3_ptx(targets=(target,), include_fallbacks=True)
        mdl_mod.compile_all_model_v3_ptx(targets=(target,))
    finally:
        for m, orig_fn in saved_bindings:
            m.compile_ptx_to_cubin = orig_fn

    direct_specs = [
        CompilePtxSpec(ptx_src=ptx_src, target=target, allow_spill=False, lint=True) for _, ptx_src in direct_items
    ]
    all_specs = [*collected_mod_specs, *direct_specs]
    all_results = compile_ptx_batch(all_specs)

    n_mod = len(collected_mod_specs)
    compiled_mod_map: dict[tuple[str, str, tuple[str, ...]], tuple[bytes, dict[str, int]]] = {}
    for sp, (cubin, st) in zip(collected_mod_specs, all_results[:n_mod], strict=True):
        if int(st.get("stack_bytes", 0)) != 0 or int(st.get("spill_stores", 0)) != 0 or int(st.get("spill_loads", 0)) != 0:
            raise RuntimeError(f"PTX spill detected on {sp.target}: {st}")
        compiled_mod_map[(sp.ptx_src, sp.target, sp.extra_flags)] = (cubin, st)

    # 3. Replay module helpers against the in-memory compiled_mod_map (0 duplicate lint/compile/disk reads)
    def _make_scoped_replay_stub(orig_fn: Any) -> Any:
        def _replay_stub(
            ptx_src: str,
            target: str,
            *,
            allow_spill: bool = False,
            acf_path: str | os.PathLike[str] | None = None,
            lint: bool = False,
            extra_flags: tuple[str, ...] = (),
        ) -> tuple[bytes, dict[str, int]]:
            if threading.get_ident() != owner_tid:
                return orig_fn(
                    ptx_src,
                    target,
                    allow_spill=allow_spill,
                    acf_path=acf_path,
                    lint=lint,
                    extra_flags=extra_flags,
                )
            cubin, st = compiled_mod_map[(ptx_src, str(target), tuple(str(f) for f in extra_flags))]
            return cubin, dict(st)

        return _replay_stub

    try:
        for m, orig_fn in saved_bindings:
            m.compile_ptx_to_cubin = _make_scoped_replay_stub(orig_fn)
        d2_rep = decode_2d.compile_all_decode_2d_v3_ptx(targets=(target,))
        hr_rep = hr_ptx.compile_all_hnet_ptx_helpers(targets=(target,))
        m2v3_rep = hr_mb.compile_all_mamba2_v3_ptx(targets=(target,), include_fallbacks=True)
        mv3_rep = mdl_mod.compile_all_model_v3_ptx(targets=(target,))
    finally:
        for m, orig_fn in saved_bindings:
            m.compile_ptx_to_cubin = orig_fn

    compiled_log: list[dict[str, Any]] = []
    for kname, per_t in d2_rep.items():
        st = per_t[target]
        assert int(st["stack_bytes"]) == 0, (kname, st)
        compiled_log.append(
            {
                "name": f"decode_2d/{kname}",
                "target": target,
                "regs": int(st["regs"]),
                "stack_bytes": 0,
                "smem_bytes": int(st["smem_bytes"]),
                "cubin_bytes": int(st["cubin_bytes"]),
                "fence_lint": "pass",
            }
        )
    for kname, st in hr_rep[target].items():
        assert int(st["stack_bytes"]) == 0, (kname, st)
        compiled_log.append(
            {
                "name": f"hnet_repro/{kname}",
                "target": target,
                "regs": int(st["regs"]),
                "stack_bytes": 0,
                "smem_bytes": int(st["smem_bytes"]),
                "cubin_bytes": int(st.get("cubin_bytes", 0)),
                "fence_lint": "pass",
            }
        )
    for kname, per_t in m2v3_rep.items():
        st = per_t[target]
        assert int(st["stack_bytes"]) == 0, (kname, st)
        compiled_log.append(
            {
                "name": f"mamba2_v3/{kname}",
                "target": target,
                "regs": int(st["regs"]),
                "stack_bytes": 0,
                "smem_bytes": int(st["smem_bytes"]),
                "cubin_bytes": int(st["cubin_bytes"]),
                "fence_lint": "pass",
            }
        )
    for (label, _), (cubin, st) in zip(direct_items, all_results[n_mod:], strict=True):
        if int(st.get("stack_bytes", 0)) != 0:
            raise RuntimeError(f"PTX spill for {label}@{target}: {st}")
        if int(st.get("spill_stores", 0)) != 0 or int(st.get("spill_loads", 0)) != 0:
            raise RuntimeError(f"PTX spill load/store for {label}@{target}: {st}")
        compiled_log.append(
            {
                "name": label,
                "target": target,
                "regs": int(st.get("regs", 0)),
                "stack_bytes": 0,
                "smem_bytes": int(st.get("smem_bytes", 0)),
                "cubin_bytes": len(cubin),
                "fence_lint": "pass",
            }
        )
    for kname, per_t in mv3_rep.items():
        st = per_t[target]
        assert int(st["stack_bytes"]) == 0, (kname, st)
        compiled_log.append(
            {
                "name": f"r109_model_v3/{kname}",
                "target": target,
                "regs": int(st.get("registers", 0)),
                "stack_bytes": 0,
                "smem_bytes": 0,
                "cubin_bytes": 0,
                "fence_lint": "pass",
            }
        )

    return compiled_log


def _pack_kernel_cache_tarball(bundle_dir: Path, target: str) -> dict[str, Any]:
    """Archive ``ptx_cache/`` and ``sleek_home/cache/aot/`` into a single portable ``.tar.gz``."""
    tar_name = f"{target}_kernel_cache.tar.gz"
    tar_path = bundle_dir / tar_name
    ptx_dir = bundle_dir / "ptx_cache"
    aot_dir = bundle_dir / "sleek_home" / "cache" / "aot"

    cubin_count = 0
    so_count = 0
    member_count = 0
    uncompressed_bytes = 0

    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        for base_rel, src_root in (
            ("ptx_cache", ptx_dir),
            ("sleek_home/cache/aot", aot_dir),
        ):
            if not src_root.is_dir():
                continue
            for fp in sorted(src_root.rglob("*")):
                if not fp.is_file():
                    continue
                rel = fp.relative_to(src_root)
                arcname = f"{base_rel}/{rel.as_posix()}"
                tf.add(fp, arcname=arcname, recursive=False)
                member_count += 1
                uncompressed_bytes += fp.stat().st_size
                if fp.suffix == ".cubin":
                    cubin_count += 1
                elif fp.suffix == ".so":
                    so_count += 1

    gz_bytes = tar_path.stat().st_size
    return {
        "tarball_rel": tar_name,
        "member_count": member_count,
        "cubin_files": cubin_count,
        "aot_so_files": so_count,
        "uncompressed_bytes": uncompressed_bytes,
        "gzip_bytes": gz_bytes,
        "sha256": _sha256_file(tar_path),
    }


def _extract_kernel_cache_tarball(bundle_dir: Path, meta: Mapping[str, Any]) -> Path:
    """Extract the precompiled ``sm_100f`` kernel cache tarball into a local fast cache dir."""
    # If already unpacked alongside bundle_dir (e.g., local test), reuse directly.
    if (bundle_dir / "ptx_cache").is_dir() and (bundle_dir / "sleek_home" / "cache" / "aot").is_dir():
        return bundle_dir

    tar_rel = str(meta["kernel_cache"]["tarball_rel"])
    tar_path = bundle_dir / tar_rel
    if not tar_path.is_file():
        raise FileNotFoundError(f"Precompiled kernel cache tarball not found: {tar_path}")

    cache_root = Path(tempfile.gettempdir()) / f"r104_cache_{meta['kernel_cache']['sha256'][:12]}"
    sentinel = cache_root / ".extracted_ok"
    if not sentinel.is_file():
        if cache_root.exists():
            shutil.rmtree(cache_root)
        cache_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(cache_root, filter="data")
        sentinel.write_text("ok\n", encoding="utf-8")
    return cache_root


def build_bundle(
    bundle_dir: Path,
    *,
    target: str = DEFAULT_TARGET,
    batch_size: int = DEFAULT_BATCH_SIZE,
    steps: int = DEFAULT_STEPS,
    corpora_dir: Path = DEFAULT_CORPORA_DIR,
    train_slice_bytes: int = DEFAULT_TRAIN_SLICE_BYTES,
    val_slice_bytes: int = DEFAULT_VAL_SLICE_BYTES,
    v2_crossover: bool = False,
    v2_recipe: Mapping[str, Any] | None = None,
    mode: str = "legacy",
    v3_depth_mode: str = "causal_pchunk_depth",
    v3_overrides: Mapping[str, Any] | None = None,
    v3_mcap_ratio: float = 1.25,
    target_bytes: int = B200_V3_TARGET_BYTES,
    act_grad_dtype: str = "bfloat16",
    enable_pdl: bool = True,
    pin_core_l2: bool = True,
) -> dict[str, Any]:
    """Build the complete air-gapped ``sm_100f`` bundle locally on CPU (``$0.00`` Modal spend)."""
    _assert_zero_torch("build_bundle start")
    if mode not in MODAL_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {MODAL_MODES}")
    t0 = time.perf_counter()

    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    ptx_dir = bundle_dir / "ptx_cache"
    home_dir = bundle_dir / "sleek_home"
    lib_dir = bundle_dir / "lib"
    exps_dir = bundle_dir / "exps"
    pkg_dir = bundle_dir / "pkg"
    corpora_dst = bundle_dir / "corpora"
    for d in (ptx_dir, home_dir, lib_dir, exps_dir, pkg_dir, corpora_dst):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Stage libcute_dsl_runtime.so (zero nvidia-cutlass-dsl pip install on Modal!)
    rt_so = _find_cutlass_runtime_lib()
    shutil.copy2(rt_so, lib_dir / "libcute_dsl_runtime.so")
    dsl_version = _detect_cutlass_dsl_version()

    # 2. Stage clean .py-only experiment sources preserving exact sibling layout
    exps_files_logged: list[dict[str, Any]] = []
    exps_total_bytes = 0
    for dirname, filenames in _STAGED_EXP_FILES.items():
        src_d = EXP_ROOT / dirname
        dst_d = exps_dir / dirname
        dst_d.mkdir(parents=True, exist_ok=True)
        for fn in filenames:
            src_f = src_d / fn
            if not src_f.is_file():
                raise FileNotFoundError(f"Missing experiment source file to bundle: {src_f}")
            dst_f = dst_d / fn
            shutil.copy2(src_f, dst_f)
            sz = dst_f.stat().st_size
            exps_total_bytes += sz
            exps_files_logged.append({"rel": f"{dirname}/{fn}", "bytes": sz})

    # 3. Stage REAL-byte corpora slices + tokenizer (V=16384 for v3 modes, V=8192 for legacy/v2)
    if mode == "gate1_opt":
        eff_tok = BPE_V16384_FILE
        eff_train_b = min(int(train_slice_bytes), 4 * 1024 * 1024)
        eff_val_b = min(int(val_slice_bytes), 256 * 1024)
        eff_dom_b = 128 * 1024
        eff_enw_b = 128 * 1024
    elif mode == "crossover_v3":
        eff_tok = BPE_V16384_FILE
        eff_train_b = max(int(target_bytes) + 8_000_000, int(train_slice_bytes))
        eff_val_b = max(B200_V3_EVAL_BYTES, int(val_slice_bytes))
        eff_dom_b = B200_V3_EVAL_BYTES
        eff_enw_b = B200_V3_EVAL_BYTES
    else:
        eff_tok = _TOKENIZER_FILE
        eff_train_b = int(train_slice_bytes)
        eff_val_b = int(val_slice_bytes)
        eff_dom_b = DEFAULT_DOMAIN_VAL_SLICE_BYTES
        eff_enw_b = DEFAULT_ENWIK8_VAL_SLICE_BYTES

    corpora_meta = _stage_corpora_slices(
        corpora_dir,
        corpora_dst,
        train_slice_bytes=eff_train_b,
        val_slice_bytes=eff_val_b,
        domain_val_slice_bytes=eff_dom_b,
        enwik8_val_slice_bytes=eff_enw_b,
        tokenizer_file=eff_tok,
    )

    # 4. Precompile ALL sm_100f PTX cubins + dynamic_doc_attention + AutogradStep + AdamW on CPU
    #    using persistent warm host caches and staging ONLY exact manifest-referenced artifacts!
    warm_home, warm_ptx = _resolve_warm_cache_dirs()
    saved_env = {
        k: os.environ.get(k)
        for k in (
            "CUDA_VISIBLE_DEVICES",
            "SLEEK_HOME",
            "SLEEK_PTX_CUBIN_CACHE",
            "SLEEK_TARGET",
            "SLEEK_PTX_OFFLINE",
            "SLEEK_AOT_OFFLINE",
            "SLEEK_PRECOMPILED_ONLY",
            "SLEEK_PTXAS_ACF",
            "SLEEK_DSL_BLOCK",
        )
    }
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["SLEEK_HOME"] = str(warm_home)
    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(warm_ptx)
    os.environ["SLEEK_TARGET"] = str(target)
    os.environ["SLEEK_DSL_BLOCK"] = "torch"
    for unset_k in ("SLEEK_PTX_OFFLINE", "SLEEK_AOT_OFFLINE", "SLEEK_PRECOMPILED_ONLY", "SLEEK_PTXAS_ACF"):
        os.environ.pop(unset_k, None)

    variant_precompile_log: list[dict[str, Any]] = []
    attn_meta: dict[str, Any] = {}
    ptx_log: list[dict[str, Any]] = []
    clc_gemm_log: dict[str, Any] = {}
    mxfp8_log: list[str] = []

    def _precompile_step_and_opt(
        label: str,
        cfg: Any,
        *,
        bs: int,
        ag_dt: str,
        with_opt: bool = True,
    ) -> dict[str, Any]:
        tv0 = time.perf_counter()
        mdl = mdl_mod.LoopedHNetSmolModel(cfg)
        p_specs = mdl.param_specs(dtype="bfloat16")
        b_specs = mdl.batch_specs(batch_size=int(bs), use_embedding_segments=True)
        loss_fn = mdl.make_loss_fn(
            batch_size=int(bs),
            dtype="bfloat16",
            use_embedding_segments=True,
            return_aux=True,
        )
        all_specs = {**b_specs, **p_specs}
        arg_names = list(all_specs.keys())
        p_set = set(p_specs.keys())
        argnums = tuple(i for i, nm in enumerate(arg_names) if nm in p_set) if with_opt else ()

        def _pos_fn(*args: Any) -> Any:
            return loss_fn(**dict(zip(arg_names, args, strict=True)))

        step = ag.value_and_grad(
            _pos_fn,
            specs=all_specs,
            argnums=argnums,
            name=f"pre_{label}",
            optimize=True,
            act_grad_dtype=str(ag_dt),
        )
        grad_specs = step.precompile(target, micro_steps=1, allow_spill=False)
        n_opt = 0
        if with_opt:
            opt_cache = ag.AdamW.precompile_kernels(
                p_specs,
                grad_specs=grad_specs,
                target=target,
                max_grad_norm=float(cfg.max_grad_norm),
                master_weights=True,
                stochastic_rounding=False,
                allow_spill=False,
            )
            n_opt = len(opt_cache)
        dt_v = round(time.perf_counter() - tv0, 2)
        rec = {
            "variant": label,
            "name": cfg.name,
            "batch_size": int(bs),
            "act_grad_dtype": str(ag_dt),
            "with_opt": bool(with_opt),
            "unique_params": cfg.parameter_count(),
            "theoretical_mflops_per_byte": round(cfg.flops_per_byte()["mflops_per_byte"], 3),
            "actual_gpu_mflops_per_byte": round(cfg.actual_gpu_flops_per_byte()["mflops_per_byte"], 3),
            "adamw_kernels": n_opt,
            "elapsed_s": dt_v,
        }
        print(
            f"  -> {label:<28s} BS={bs:<2d} ag_dt={ag_dt:<8s} ({cfg.parameter_count() / 1e6:5.2f}M) "
            f"precompiled in {dt_v:.2f}s",
            flush=True,
        )
        return rec

    try:
        import model as mdl_mod
        import sleek
        import sleek.autograd as ag
        import sleek.ptx as ptx_rt
        import sleek_ptx as sleek_ptx_mod
        from sleek.dsl.attention import AttentionVariant

        _clear_sleek_compile_caches()
        workers = _bundle_max_workers()

        with _WarmCacheTracker(warm_home, warm_ptx) as tracker:
            print(
                f"[PRECOMPILE 1/3] Compiling pure-PTX kernels (base + R109-v3) & dynamic_doc_attention "
                f"in parallel for {target} (workers={workers})...",
                flush=True,
            )

            def _compile_dyn_attn() -> dict[str, Any]:
                attn_variant = AttentionVariant(
                    name="hnet_dyn_doc_d128_c",
                    head_dim=128,
                    causal=True,
                    block_mask=True,
                    doc_mask=True,
                    batched=True,
                )
                compiled_attn = sleek.compile(attn_variant, target=target, allow_spill=False)
                bwd_art, _ = compiled_attn._ensure_bwd(nondet_dq=False, cta_group=None, load_objects=False)
                return {
                    "name": compiled_attn.name,
                    "target": compiled_attn.target,
                    "q_block_size": int(compiled_attn.q_block_size),
                    "kv_block_size": int(compiled_attn.kv_block_size),
                    "fwd_regs": compiled_attn.artifact.regs,
                    "fwd_stack_bytes": int(compiled_attn.artifact.stack_bytes or 0),
                    "bwd_cta_group": int(bwd_art.cta_group),
                    "bwd_regs": bwd_art.regs,
                    "bwd_stack_bytes": int(bwd_art.stack_bytes or 0),
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, workers)) as pool:
                ptx_fut = pool.submit(_precompile_all_pure_ptx, target)
                attn_fut = pool.submit(_compile_dyn_attn)

                variant_specs: list[tuple[str, Any, int, str, bool]] = []
                if mode == "gate1_opt":
                    print(
                        f"[PRECOMPILE 3/3] Gate 1 Opt: static + CLC GEMMs, MXFP8 byte-proj, BS={GATE1_OPT_BATCH_SIZES} "
                        f"fp32/bf16 act_grad graphs for {target}...",
                        flush=True,
                    )
                    gemm_prog = _make_gate1_bf16_gemm_program()
                    k_static_fut = pool.submit(sleek.compile, gemm_prog, target=target, pins=None, allow_spill=False)
                    k_clc_fut = pool.submit(
                        sleek.compile,
                        gemm_prog,
                        target=target,
                        pins={"tcgen05.tile_schedule": "clc"},
                        allow_spill=False,
                    )
                    hr_mb = mdl_mod.load_hnet_repro_modules()["mamba2_block"]
                    mxfp8_progs = list(hr_mb.mxfp8_linear_programs().items())
                    mx_futs = [
                        (pname, pool.submit(sleek.compile, prog, target=target, allow_spill=False))
                        for pname, prog in mxfp8_progs
                    ]

                    for bs in GATE1_OPT_BATCH_SIZES:
                        bs_specs: list[tuple[str, Any, int, str, bool]] = []
                        c_base = _build_b200_v3_config(
                            "looped_hnet1_smol_v3",
                            batch_size=bs,
                            steps=20,
                            v3_depth_mode=v3_depth_mode,
                            v3_overrides=v3_overrides,
                            m_cap_ratio=1.5,
                        )
                        bs_specs.append((f"gate1_bs{bs}_base_fp32", c_base, bs, "float32", True))
                        bs_specs.append((f"gate1_bs{bs}_bf16", c_base, bs, "bfloat16", True))
                        c_m125 = _build_b200_v3_config(
                            "looped_hnet1_smol_v3",
                            batch_size=bs,
                            steps=20,
                            v3_depth_mode=v3_depth_mode,
                            v3_overrides=v3_overrides,
                            m_cap_ratio=1.25,
                        )
                        bs_specs.append((f"gate1_bs{bs}_mcap125", c_m125, bs, "bfloat16", True))
                        c_mx = _build_b200_v3_config(
                            "looped_hnet1_smol_v3",
                            batch_size=bs,
                            steps=20,
                            v3_depth_mode=v3_depth_mode,
                            v3_overrides=v3_overrides,
                            m_cap_ratio=1.25,
                            use_mxfp8_byte_proj=True,
                        )
                        bs_specs.append((f"gate1_bs{bs}_mxfp8", c_mx, bs, "bfloat16", True))
                        c_bpe = _build_b200_v3_config("bpe_smol", batch_size=bs, steps=20)
                        bs_specs.append((f"gate1_bs{bs}_bpe16k", c_bpe, bs, "bfloat16", True))
                        v_futs = [
                            pool.submit(_precompile_step_and_opt, lbl, c, bs=b, ag_dt=dt, with_opt=wo)
                            for lbl, c, b, dt, wo in bs_specs
                        ]
                        for vf in v_futs:
                            variant_precompile_log.append(vf.result())
                    k_static = k_static_fut.result()
                    k_clc = k_clc_fut.result()
                    clc_gemm_log = {
                        "static_name": k_static.name,
                        "clc_name": k_clc.name,
                        "clc_pins": {"tcgen05.tile_schedule": "clc"},
                        "shapes_per_bs": {str(bs): _gate1_clc_gemm_shapes(bs) for bs in GATE1_OPT_BATCH_SIZES},
                    }
                    for pname, mf in mx_futs:
                        mf.result()
                        mxfp8_log.append(pname)
                elif mode == "crossover_v3":
                    byte_steps = max(1, round(float(target_bytes) / float(int(batch_size) * 2048)))
                    print(
                        f"[PRECOMPILE 3/3] Crossover v3: 3 LR-matched models (BS={batch_size}, ag_dt={act_grad_dtype}, "
                        f"r_test={B200_V3_R_TEST_VALUES}) for {target}...",
                        flush=True,
                    )
                    for variant in B200_V3_CROSSOVER_VARIANTS:
                        cfg = _build_b200_v3_config(
                            variant,
                            batch_size=batch_size,
                            steps=byte_steps,
                            v3_depth_mode=v3_depth_mode,
                            v3_overrides=v3_overrides,
                            m_cap_ratio=v3_mcap_ratio,
                        )
                        variant_specs.append((f"v3_{variant}", cfg, batch_size, act_grad_dtype, True))
                        if variant == "looped_hnet1_smol_v3":
                            mdl_v3 = mdl_mod.LoopedHNetSmolModel(cfg)
                            for rv in B200_V3_R_TEST_VALUES:
                                em = mdl_v3.build_eval_model_with_depth(int(rv), include_z_loss=False)
                                variant_specs.append(
                                    (f"v3_looped_eval_r{rv}", em.cfg, batch_size, act_grad_dtype, False)
                                )
                    v_futs = [
                        pool.submit(_precompile_step_and_opt, lbl, c, bs=b, ag_dt=dt, with_opt=wo)
                        for lbl, c, b, dt, wo in variant_specs
                    ]
                    for vf in v_futs:
                        variant_precompile_log.append(vf.result())
                else:
                    active_variants = B200_V2_CROSSOVER_VARIANTS if v2_crossover else B200_ISO_FLOP_VARIANTS
                    print(
                        f"[PRECOMPILE 3/3] Precompiling AutogradStep + AdamW kernels for all {len(active_variants)} "
                        f"b200_60m Iso-FLOP variants (BS={batch_size}, target={target}, v2_crossover={v2_crossover})...",
                        flush=True,
                    )
                    for variant in active_variants:
                        cfg = _build_b200_variant_config(variant, batch_size=batch_size, steps=steps, v2_recipe=v2_recipe)
                        variant_specs.append((variant, cfg, batch_size, "float32", True))
                    v_futs = [
                        pool.submit(_precompile_step_and_opt, lbl, c, bs=b, ag_dt=dt, with_opt=wo)
                        for lbl, c, b, dt, wo in variant_specs
                    ]
                    for vf in v_futs:
                        variant_precompile_log.append(vf.result())

                ptx_log = ptx_fut.result()
                attn_meta = attn_fut.result()

            # Stage ONLY the exact manifest-referenced cubins + AOT .so entries into clean bundle_dir
            tracker.stage_into(ptx_dir, home_dir)

        # 5. Stage dereferenced sleek + _native*.so + sleek_ptx
        sleek_src = Path(ptx_rt.__file__).resolve().parent
        shutil.copytree(
            sleek_src,
            pkg_dir / "sleek",
            symlinks=False,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_dev"),
        )
        native_so = _find_sleek_native_so()
        shutil.copy2(native_so, pkg_dir / "sleek" / native_so.name)
        ptx_src = Path(sleek_ptx_mod.__file__).resolve().parent
        shutil.copytree(
            ptx_src,
            pkg_dir / "sleek_ptx",
            symlinks=False,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        native_so_name = native_so.name
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # 6. Pack ptx_cache/ + sleek_home/cache/aot/ into a single compressed kernel cache tarball
    kernel_cache_meta = _pack_kernel_cache_tarball(bundle_dir, target)
    pkg_bytes = _dir_size_bytes(pkg_dir)
    lib_bytes = (lib_dir / "libcute_dsl_runtime.so").stat().st_size
    upload_bytes = (
        pkg_bytes
        + lib_bytes
        + exps_total_bytes
        + int(corpora_meta["total_bytes"])
        + int(kernel_cache_meta["gzip_bytes"])
    )

    elapsed_s = round(time.perf_counter() - t0, 2)
    schema_by_mode = {
        "gate1_opt": "r109-modal-bundle-gate1-opt-v3",
        "crossover_v3": "r109-modal-bundle-crossover-v3",
        "legacy": ("r107-modal-bundle-v2" if v2_crossover else "r104-modal-bundle-v1"),
    }
    meta: dict[str, Any] = {
        "schema": schema_by_mode[mode],
        "mode": mode,
        "target": str(target),
        "v2_crossover": bool(v2_crossover),
        "v2_recipe": dict(v2_recipe or {}),
        "v3_config": {
            "depth_mode": str(v3_depth_mode),
            "overrides": dict(v3_overrides or {}),
            "m_cap_ratio": float(v3_mcap_ratio),
            "target_bytes": int(target_bytes),
            "act_grad_dtype": str(act_grad_dtype),
            "enable_pdl": bool(enable_pdl),
            "pin_core_l2": bool(pin_core_l2),
        },
        "batch_size": int(batch_size),
        "steps_default": int(steps),
        "tokenizer_file": eff_tok,
        "dsl_version": dsl_version,
        "git_sha_sleek": _current_git_sha(SLEEK_REPO),
        "git_sha_experiments": _current_git_sha(EXP_ROOT),
        "pkg_stage_rel": "pkg",
        "native_so": native_so_name,
        "exps_total_bytes": exps_total_bytes,
        "exps_files": exps_files_logged,
        "pkg_bytes": pkg_bytes,
        "libcute_runtime_bytes": lib_bytes,
        "corpora": corpora_meta,
        "kernel_cache": kernel_cache_meta,
        "pure_ptx_count": len(ptx_log),
        "pure_ptx_kernels": ptx_log,
        "clc_gemm_precompiled": clc_gemm_log,
        "mxfp8_programs_precompiled": mxfp8_log,
        "dynamic_doc_attention": attn_meta,
        "variants_precompiled": variant_precompile_log,
        "estimated_upload_bytes": upload_bytes,
        "build_elapsed_s": elapsed_s,
    }
    (bundle_dir / "bundle_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    _assert_zero_torch("build_bundle end")
    print(
        f"[PRECOMPILE DONE] mode={mode} Bundle -> {bundle_dir} in {elapsed_s:.1f}s | "
        f"{kernel_cache_meta['cubin_files']} cubins + {kernel_cache_meta['aot_so_files']} AOT .so "
        f"({kernel_cache_meta['gzip_bytes'] / (1 << 20):.2f} MiB gz) | "
        f"exps={exps_total_bytes / 1024:.1f} KiB | "
        f"corpora={corpora_meta['total_bytes'] / (1 << 20):.2f} MiB | "
        f"total upload={upload_bytes / (1 << 20):.2f} MiB | 0 B spills | target={target}",
        flush=True,
    )
    return meta


# ---------------------------------------------------------------------------
# Stage 2: Air-Gapped Modal GPU Workers (SLEEK_PTX_OFFLINE=1, Zero PyTorch)
# ---------------------------------------------------------------------------


def _configure_airgapped_worker(bundle_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract kernel tarball, enforce offline air-gap env vars, preload runtime lib, verify zero torch."""
    _assert_zero_torch("worker entry")
    meta = json.loads((bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))
    eff_target = str(meta["target"])
    cache_root = _extract_kernel_cache_tarball(bundle_dir, meta)

    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(cache_root / "ptx_cache")
    os.environ["SLEEK_HOME"] = str(cache_root / "sleek_home")
    os.environ["SLEEK_RUNTIME_LIBS"] = str(bundle_dir / "lib" / "libcute_dsl_runtime.so")
    os.environ["SLEEK_PTX_OFFLINE"] = "1"
    os.environ["SLEEK_AOT_OFFLINE"] = "1"
    os.environ["SLEEK_PRECOMPILED_ONLY"] = "1"
    os.environ["SLEEK_PRECOMPILED_DSL_VERSION"] = str(meta.get("dsl_version", "4.9.0"))
    os.environ["SLEEK_DSL_BLOCK"] = "torch"
    os.environ["SLEEK_TARGET"] = eff_target
    os.environ.pop("SLEEK_PTXAS_ACF", None)

    exps_lhns = str((bundle_dir / "exps" / "looped-hnet-smol").resolve())
    if exps_lhns not in sys.path:
        sys.path.insert(0, exps_lhns)

    rt_loaded = _preload_cute_runtime(bundle_dir)

    # Verify offline invariants before touching GPU
    assert os.environ.get("SLEEK_PTX_OFFLINE") == "1", "SLEEK_PTX_OFFLINE must be '1'"
    assert os.environ.get("SLEEK_AOT_OFFLINE") == "1", "SLEEK_AOT_OFFLINE must be '1'"
    assert os.environ.get("SLEEK_DSL_BLOCK") == "torch", "SLEEK_DSL_BLOCK must be 'torch'"
    _assert_zero_torch("worker post-env")

    airgap_info = {
        "target": eff_target,
        "sleek_ptx_offline": os.environ.get("SLEEK_PTX_OFFLINE"),
        "sleek_aot_offline": os.environ.get("SLEEK_AOT_OFFLINE"),
        "sleek_precompiled_only": os.environ.get("SLEEK_PRECOMPILED_ONLY"),
        "sleek_dsl_block": os.environ.get("SLEEK_DSL_BLOCK"),
        "torch_imported": "torch" in sys.modules,
        "ptxas_in_path": shutil.which("ptxas") is not None,
        "nvcc_in_path": shutil.which("nvcc") is not None,
        "ptxas_invocations": 0,
        "cute_runtime_preloaded": rt_loaded is not None,
        "kernel_cache_root": str(cache_root),
    }
    return meta, airgap_info


def _install_ptxas_guard(airgap_info: dict[str, Any]) -> None:
    """Guard against any live ``ptxas``/``nvcc`` subprocess execution inside the offline container.

    Note: ``SLEEK_PTX_OFFLINE=1`` already rejects any disk-cache miss inside ``compile_ptx_to_cubin``.
    Wrapping ``subprocess.Popen``/``run``/``check_output`` ensures zero live compiler invocations while
    allowing harmless metadata probes (e.g. ``parse_ptxas_version()`` returning ``found=False``).
    """
    _orig_run = subprocess.run
    _orig_check_output = subprocess.check_output
    _orig_popen = subprocess.Popen

    def _is_compiler_cmd(args: Any) -> bool:
        if isinstance(args, (list, tuple)) and args:
            exe = os.path.basename(str(args[0]))
        else:
            exe = os.path.basename(str(args).split()[0]) if str(args).strip() else ""
        return exe in ("ptxas", "nvcc")

    def _guarded_run(args: Any, *p: Any, **kw: Any) -> Any:
        if _is_compiler_cmd(args):
            airgap_info["ptxas_invocations"] = int(airgap_info.get("ptxas_invocations", 0)) + 1
            raise RuntimeError(f"AIR-GAP VIOLATION: compiler subprocess {args!r} attempted offline!")
        return _orig_run(args, *p, **kw)

    def _guarded_check_output(args: Any, *p: Any, **kw: Any) -> Any:
        if _is_compiler_cmd(args):
            airgap_info["ptxas_invocations"] = int(airgap_info.get("ptxas_invocations", 0)) + 1
            raise RuntimeError(f"AIR-GAP VIOLATION: compiler subprocess {args!r} attempted offline!")
        return _orig_check_output(args, *p, **kw)

    class _GuardedPopen(_orig_popen):  # type: ignore[misc,valid-type]
        def __init__(self, args: Any, *p: Any, **kw: Any) -> None:
            if _is_compiler_cmd(args):
                airgap_info["ptxas_invocations"] = int(airgap_info.get("ptxas_invocations", 0)) + 1
                raise RuntimeError(f"AIR-GAP VIOLATION: compiler subprocess {args!r} attempted offline!")
            super().__init__(args, *p, **kw)

    subprocess.run = _guarded_run  # type: ignore[assignment]
    subprocess.check_output = _guarded_check_output  # type: ignore[assignment]
    subprocess.Popen = _GuardedPopen  # type: ignore[misc]


def _evaluate_paired_split(
    trainer_or_fn: Any,
    model: Any,
    batches: Sequence[Any],
    *,
    is_byte: bool,
) -> dict[str, Any]:
    """Evaluate held-out Cartesia normalized BPB + all-batch masked ``RouterHealthAccumulator`` stats."""
    import diagnostics as diag
    import sleek
    from data_pipeline import compute_bpb

    if not batches:
        return {"bpb": None, "lm_loss": None, "eval_batches": 0, "eval_step_ms": None, "router_health": None}

    cfg = model.cfg
    target_ratios = [float(st.target_ratio) for st in cfg.stages] if cfg.stages else None
    acc = diag.RouterHealthAccumulator(target_ratios=target_ratios)

    eval_call = (
        (lambda b_np: trainer_or_fn.eval_step(b_np, return_aux=True))
        if hasattr(trainer_or_fn, "eval_step")
        else trainer_or_fn
    )
    prepared = [
        model.prepare_batch_numpy(pb, use_embedding_segments=True, training=False) for pb in batches
    ]
    total_nats = 0.0
    total_valid_tokens = 0
    total_raw_bytes = 0
    step_ms: list[float] = []

    for idx, (pb, b_np) in enumerate(zip(batches, prepared, strict=True)):
        if pb.n_valid_tokens <= 0 or pb.n_raw_bytes <= 0:
            continue
        sleek.cuda.synchronize()
        t0 = time.perf_counter()
        loss_val, aux = eval_call(b_np)
        sleek.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Exclude first eval_step (captures eval_graph) from steady-state eval_step_ms if > 1 batch
        if idx > 0 or len(prepared) == 1:
            step_ms.append(dt_ms)
        lm_key = "lm_loss_main" if "lm_loss_main" in aux else "lm_loss"
        lm_loss = float(np.asarray(aux[lm_key]).reshape(-1)[0]) if lm_key in aux else float(loss_val)
        assert math.isfinite(lm_loss), f"Non-finite eval lm_loss={lm_loss}"
        total_nats += lm_loss * float(pb.n_valid_tokens)
        total_valid_tokens += int(pb.n_valid_tokens)
        total_raw_bytes += int(pb.n_raw_bytes)
        # All-batch masked accumulation strictly passing doc_id (fixes padded-tail bug!)
        acc.update(
            aux,
            doc_id=b_np.get("doc_id", pb.doc_id),
            weight=float(pb.n_valid_tokens),
        )

    mean_nll = total_nats / float(max(1, total_valid_tokens))
    bpb = compute_bpb(mean_nll, n_valid_tokens=total_valid_tokens, n_raw_bytes=total_raw_bytes)
    router_health = acc.finalize()
    return {
        "bpb": round(float(bpb), 5),
        "lm_loss_nats": round(float(mean_nll), 5),
        "valid_tokens": total_valid_tokens,
        "raw_bytes": total_raw_bytes,
        "eval_batches": len(prepared),
        "eval_step_ms": round(float(statistics.median(step_ms)), 3) if step_ms else None,
        "mode": "byte" if is_byte else "bpe",
        "router_health": router_health,
    }


def _interpolate_modal_curve(points: Sequence[tuple[float, float]], target_x: float) -> float | None:
    pts = [(float(x), float(y)) for x, y in points if math.isfinite(x) and math.isfinite(y)]
    if not pts:
        return None
    pts.sort(key=lambda t: t[0])
    if target_x <= pts[0][0]:
        return pts[0][1]
    if target_x >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= target_x <= x1:
            if abs(x1 - x0) <= 1e-12:
                return y1
            alpha = (target_x - x0) / (x1 - x0)
            return y0 + alpha * (y1 - y0)
    return pts[-1][1]


def _compute_modal_iso_checkpoints(
    variant_results: Mapping[str, Any],
    *,
    x_key: str,
    x_scale: float = 1.0,
    unit: str = "",
) -> dict[str, Any]:
    curves: dict[str, list[tuple[float, float]]] = {}
    max_xs: list[float] = []
    for variant, rec in variant_results.items():
        pts: list[tuple[float, float]] = []
        for snap in rec.get("val_curve", ()):
            xv = snap.get(x_key)
            yv = snap.get("mixed_val_bpb")
            if xv is not None and yv is not None:
                pts.append((float(xv) / float(x_scale), float(yv)))
        if pts:
            curves[variant] = pts
            max_xs.append(pts[-1][0])
    if not max_xs:
        return {"x_key": x_key, "unit": unit, "common_max_x": None, "matched_grid": [], "by_variant": {}}
    x_common = min(max_xs)
    grid = [round(x_common * frac, 4) for frac in (0.25, 0.50, 0.75, 1.00)]
    return {
        "x_key": x_key,
        "unit": unit,
        "common_max_x": round(x_common, 4),
        "matched_grid": grid,
        "by_variant": {
            v: {f"{x:.4f}{unit}": _interpolate_modal_curve(pts, x) for x in grid}
            for v, pts in curves.items()
        },
    }


def _run_b200_part_a_iso_flop(
    bundle_dir: Path,
    *,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 104,
    v2_crossover: bool = False,
    v2_recipe: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Part A: Scaled-up ``b200_60m`` Iso-FLOP training & held-out multi-domain BPB."""
    import data_pipeline as dp
    import model as mdl_mod
    import sleek

    active_variants = B200_V2_CROSSOVER_VARIANTS if v2_crossover else B200_ISO_FLOP_VARIANTS

    corpora_dir = bundle_dir / "corpora"
    bpe = dp.load_bpe_tokenizer("mixed_v8192", corpora_dir=corpora_dir)
    mixed_train = dp.load_corpus_split("mixed", "train", corpora_dir=corpora_dir)
    mixed_val = dp.load_corpus_split("mixed", "val", corpora_dir=corpora_dir)

    domain_val_splits: dict[str, Any] = {}
    for dom_name in ("fineweb", "nemotron_code", "enwik8"):
        if (corpora_dir / f"{dom_name}_val.bin").is_file():
            domain_val_splits[dom_name] = dp.load_corpus_split(dom_name, "val", corpora_dir=corpora_dir)

    # Pre-sample exact paired train batches on CPU so all byte models see identical bytes and all
    # BPE models see identical BPE windows with zero Python regex overhead in the GPU timing loop.
    t_prep = time.perf_counter()
    byte_sampler = dp.PackedBatchSampler(
        mixed_train, batch_size=batch_size, seq_len=2048, bpe=None, seed=seed, shuffle_docs=True
    )
    bpe_sampler = dp.PackedBatchSampler(
        mixed_train, batch_size=batch_size, seq_len=640, bpe=bpe, seed=seed, shuffle_docs=True
    )
    train_byte_batches = [byte_sampler.next_batch() for _ in range(steps)]
    train_bpe_batches = [bpe_sampler.next_batch() for _ in range(steps)]

    # Build deterministic held-out paired eval splits (mixed_val + per-domain val splits)
    eval_splits: dict[str, dict[str, Any]] = {
        "mixed_val": dp.build_corpus_eval_batches(
            mixed_val,
            bpe=bpe,
            batch_size=batch_size,
            seq_len_byte=2048,
            seq_len_bpe=640,
            max_eval_bytes=DEFAULT_EVAL_MAX_BYTES,
        )
    }
    for dom_name, dom_split in domain_val_splits.items():
        eval_splits[f"{dom_name}_val"] = dp.build_corpus_eval_batches(
            dom_split,
            bpe=bpe,
            batch_size=batch_size,
            seq_len_byte=2048,
            seq_len_bpe=640,
            max_eval_bytes=DEFAULT_DOMAIN_EVAL_MAX_BYTES,
        )
    data_prep_s = round(time.perf_counter() - t_prep, 2)

    # Verify Iso-FLOP spread <= 2.5% before launching training (head_dim=128 canonical SmolLM3 GQA)
    cfgs = {
        v: _build_b200_variant_config(v, batch_size=batch_size, steps=steps, v2_recipe=v2_recipe)
        for v in active_variants
    }
    mflops_list = [cfgs[v].flops_per_byte()["mflops_per_byte"] for v in active_variants]
    iso_flop_spread_pct = round(
        100.0 * (max(mflops_list) - min(mflops_list)) / max(1e-9, min(mflops_list)), 3
    )
    assert iso_flop_spread_pct <= 2.5, f"Iso-FLOP spread {iso_flop_spread_pct}% exceeds 2.5%!"

    print(
        f"  [Part A Data] Prepared {steps} byte + {steps} BPE train batches & {len(eval_splits)} val splits "
        f"in {data_prep_s:.2f}s | Iso-FLOP spread={iso_flop_spread_pct:.2f}% "
        f"({min(mflops_list):.2f}-{max(mflops_list):.2f} MFLOP/B) | v2_crossover={v2_crossover}",
        flush=True,
    )

    if steps > 300:
        curve_checkpoints = sorted(set(range(100, steps + 1, 100)) | {1, 25, 50, steps})
        val_eval_steps = sorted(set(range(300, steps + 1, 300)) | {steps})
    else:
        curve_checkpoints = sorted(
            {1, 5, 10, 25, 50, 75, 100, 125, 150, 175, 200, 225, steps}
            & set(range(1, steps + 1))
        )
        val_eval_steps = []

    variant_results: dict[str, Any] = {}
    for variant in active_variants:
        cfg = cfgs[variant]
        mdl = mdl_mod.LoopedHNetSmolModel(cfg)
        raw_batches = train_byte_batches if cfg.is_byte_level else train_bpe_batches
        prepared_train = [mdl.prepare_batch_numpy(pb, use_embedding_segments=True) for pb in raw_batches]
        total_train_bytes = int(sum(pb.n_raw_bytes for pb in raw_batches))
        total_train_tokens = int(sum(pb.n_valid_tokens for pb in raw_batches))

        t_init = time.perf_counter()
        trainer = mdl.make_trainer(
            batch_size=int(batch_size),
            device="cuda",
            dtype="bfloat16",
            use_embedding_segments=True,
            return_aux=True,
            micro_steps=1,
            seed=seed,
        )
        init_s = round(time.perf_counter() - t_init, 2)

        # Strict 0-bit eager-vs-CUDAGraph parity check (zero param/optimizer mutation!)
        parity = trainer.verify_graph_parity(prepared_train[0], strict=True)
        assert parity.passed and parity.max_abs_diff == 0.0, f"{variant} graph parity failed: {parity}"

        # Training loop (warmup first 5 steps, time steady-state steps excluding periodic val evals)
        warmup_n = min(5, max(1, steps // 10))
        curve: list[dict[str, Any]] = []
        val_curve: list[dict[str, Any]] = []
        f_trajectory: list[dict[str, Any]] = []
        losses_all: list[float] = []
        steady_step_s = 0.0
        steady_steps_counted = 0
        mixed_ev_batches = (
            eval_splits["mixed_val"]["byte_batches"]
            if cfg.is_byte_level
            else eval_splits["mixed_val"]["bpe_batches"]
        )

        for step_i, b_np in enumerate(prepared_train, start=1):
            t_s0 = time.perf_counter()
            loss_val = float(trainer.step(b_np))
            if step_i > warmup_n:
                steady_step_s += time.perf_counter() - t_s0
                steady_steps_counted += 1
            assert math.isfinite(loss_val), f"{variant} step {step_i}: non-finite loss={loss_val}"
            losses_all.append(loss_val)
            if step_i in curve_checkpoints:
                curve.append(
                    {
                        "step": step_i,
                        "loss": round(loss_val, 5),
                        "lr": round(float(trainer.lr), 7),
                    }
                )
            if step_i in val_eval_steps and step_i < steps:
                ev_mid = _evaluate_paired_split(trainer, mdl, mixed_ev_batches, is_byte=cfg.is_byte_level)
                rh_mid = ev_mid.get("router_health")
                s0_mid = rh_mid["stages"].get("s0", {}) if isinstance(rh_mid, dict) else {}
                b_seen = int(sum(pb.n_raw_bytes for pb in raw_batches[:step_i]))
                if s0_mid:
                    f_trajectory.append(
                        {
                            "step": step_i,
                            "bytes_seen": b_seen,
                            "f_s0": s0_mid.get("boundary_rate_F"),
                            "overflow_frac_nonempty": s0_mid.get("overflow_frac_nonempty"),
                            "overflow_frac_full_rows": s0_mid.get("overflow_frac_full_rows"),
                        }
                    )
                val_curve.append(
                    {
                        "step": step_i,
                        "bytes_seen": b_seen,
                        "mixed_val_bpb": ev_mid["bpb"],
                        "f_s0": s0_mid.get("boundary_rate_F"),
                        "overflow_rate": s0_mid.get("overflow_frac_nonempty"),
                        "overflow_frac_full_rows": s0_mid.get("overflow_frac_full_rows"),
                        "lr": round(float(trainer.lr), 7),
                    }
                )
                print(
                    f"    [{variant} @ step {step_i:4d}] mixed_val BPB={ev_mid['bpb']:.4f} "
                    f"F={s0_mid.get('boundary_rate_F')} ovf_full={s0_mid.get('overflow_frac_full_rows')}",
                    flush=True,
                )

        sleek.cuda.synchronize()
        ms_per_step = (steady_step_s * 1000.0) / float(max(1, steady_steps_counted))

        # Held-out evaluation across mixed_val + per-domain splits via captured eval_step CUDAGraph
        val_metrics: dict[str, Any] = {}
        mixed_router_health: dict[str, Any] | None = None
        eval_step_ms_mixed: float | None = None
        for split_key, paired in eval_splits.items():
            ev_batches = paired["byte_batches"] if cfg.is_byte_level else paired["bpe_batches"]
            ev_res = _evaluate_paired_split(trainer, mdl, ev_batches, is_byte=cfg.is_byte_level)
            rh = ev_res.pop("router_health", None)
            val_metrics[split_key] = ev_res
            if split_key == "mixed_val":
                eval_step_ms_mixed = ev_res["eval_step_ms"]
                mixed_router_health = rh

        s0_fin = (
            mixed_router_health["stages"].get("s0", {})
            if isinstance(mixed_router_health, dict) and "stages" in mixed_router_health
            else {}
        )
        if s0_fin:
            f_trajectory.append(
                {
                    "step": int(steps),
                    "bytes_seen": int(total_train_bytes),
                    "f_s0": s0_fin.get("boundary_rate_F"),
                    "overflow_frac_nonempty": s0_fin.get("overflow_frac_nonempty"),
                    "overflow_frac_full_rows": s0_fin.get("overflow_frac_full_rows"),
                }
            )
        ovf_full_series = [
            float(pt["overflow_frac_full_rows"])
            for pt in f_trajectory
            if pt.get("overflow_frac_full_rows") is not None
        ]
        ovf_ne_series = [
            float(pt["overflow_frac_nonempty"])
            for pt in f_trajectory
            if pt.get("overflow_frac_nonempty") is not None
        ]
        peak_midrun_ovf = (
            max(ovf_full_series)
            if ovf_full_series
            else (max(ovf_ne_series) if ovf_ne_series else None)
        )

        summ = trainer.summary()
        pb = cfg.param_count_breakdown()
        fb = cfg.flops_per_byte()
        afb = cfg.actual_gpu_flops_per_byte()
        bytes_per_sec = (
            (float(total_train_bytes) / float(steps)) / (ms_per_step / 1000.0)
            if ms_per_step > 0.0
            else 0.0
        )

        rec: dict[str, Any] = {
            "variant": variant,
            "name": cfg.name,
            "unique_params": pb["total"],
            "unique_params_m": round(pb["total"] / 1e6, 3),
            "effective_transformer_depth": cfg.effective_transformer_depth,
            "loop_depth": cfg.loop_depth,
            "seq_len": cfg.seq_len,
            "main_seq_len": cfg.main_seq_len,
            "mflops_per_byte": round(fb["mflops_per_byte"], 3),
            "theoretical_mflops_per_byte": round(fb["mflops_per_byte"], 3),
            "actual_gpu_mflops_per_byte": round(afb["mflops_per_byte"], 3),
            "padding_overhead_ratio": round(afb["padding_overhead_ratio"], 3),
            "steps": steps,
            "batch_size": batch_size,
            "total_train_bytes": total_train_bytes,
            "total_train_tokens": total_train_tokens,
            "trainer_init_s": init_s,
            "ms_per_step": round(ms_per_step, 3),
            "train_bytes_per_sec": round(bytes_per_sec, 1),
            "eval_step_ms": eval_step_ms_mixed,
            "cuda_graph": bool(summ["cuda_graph"]),
            "graph_nodes": int(summ["graph_nodes"]) if summ["graph_nodes"] is not None else None,
            "pdl_edges": int(summ.get("pdl_edges", 0)),
            "total_accounted_bytes": int(summ["total_accounted_bytes"]),
            "total_accounted_mib": round(int(summ["total_accounted_bytes"]) / (1 << 20), 2),
            "params_bytes": int(summ["params_bytes"]),
            "grads_bytes": int(summ["grads_bytes"]),
            "slab_peak_bytes": int(summ["slab_peak_bytes"]),
            "slab_savings_pct": round(float(summ["slab_savings_pct"]), 2),
            "optimizer_state_bytes": int(summ["optimizer_state_bytes"]),
            "graph_parity": parity.to_dict(),
            "train_loss_start": round(losses_all[0], 5),
            "train_loss_end": round(losses_all[-1], 5),
            "training_curve": curve,
            "val_curve": val_curve,
            "f_trajectory": f_trajectory,
            "final_overflow_frac_full_rows": s0_fin.get("overflow_frac_full_rows"),
            "final_overflow_frac_nonempty": s0_fin.get("overflow_frac_nonempty"),
            "peak_midrun_overflow_frac": peak_midrun_ovf,
            "val_bpb": {k: v["bpb"] for k, v in val_metrics.items()},
            "val_details": val_metrics,
            "router_health": mixed_router_health,
            "pass": True,
        }
        variant_results[variant] = rec

        print(
            f"  [Part A {variant:<18s}] {rec['unique_params_m']:5.2f}M ({cfg.effective_transformer_depth:2d} eff L) | "
            f"{rec['ms_per_step']:6.2f} ms/step | eval={rec['eval_step_ms']} ms | "
            f"VRAM={rec['total_accounted_mib']:.1f} MiB | nodes={rec['graph_nodes']} | "
            f"parity=0-bit | mixed_val BPB={rec['val_bpb'].get('mixed_val')}",
            flush=True,
        )

        trainer.close()
        del trainer, mdl, prepared_train
        gc.collect()
        sleek.cuda.empty_cache()

    return {
        "scale": "b200_60m",
        "budget": "iso_flop",
        "v2_crossover": bool(v2_crossover),
        "v2_recipe": dict(v2_recipe or {}),
        "variants": list(active_variants),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "iso_flop_min_mflops_per_byte": round(min(mflops_list), 3),
        "iso_flop_max_mflops_per_byte": round(max(mflops_list), 3),
        "iso_flop_spread_pct": iso_flop_spread_pct,
        "data_prep_s": data_prep_s,
        "eval_split_stats": {k: v["stats"] for k, v in eval_splits.items()},
        "results": variant_results,
        "pass": True,
    }


def _run_decode_2d_suite(target_name: str) -> dict[str, Any]:
    """Run shared flat depth-1 ``IF`` + ``WHILE`` 2-D adaptive decode benchmark with L2 pinning."""
    import decode_2d

    res = decode_2d.run_decode_2d_benchmark(
        target_name=target_name,
        stages=_DECODE_2D_STAGES,
        r_values=_DECODE_2D_R_VALUES,
        seq_len=_DECODE_2D_SEQ_LEN,
        l2_pin=True,
    )
    assert int(res["max_conditional_depth"]) == 1, f"{target_name}: max_conditional_depth != 1"
    assert bool(res["all_zero_bit_parity"]), f"{target_name}: decode_2d async != eager 0-bit parity failed!"
    s1_r4 = next((r for r in res["runs"] if r["label"] == "s1_r4_fixed_l2on"), res["runs"][0])
    s2_r4 = next((r for r in res["runs"] if r["label"] == "s2_r4_fixed_l2on"), res["runs"][-1])
    print(
        f"  [Decode 2D {target_name}] PASS | depth={res['max_conditional_depth']} | 0-bit=True | "
        f"s1_r4={s1_r4['us_per_byte']:.2f} us/B ({s1_r4['speedup_vs_eager']:.2f}x) | "
        f"s2_r4={s2_r4['us_per_byte']:.2f} us/B ({s2_r4['speedup_vs_eager']:.2f}x) | "
        f"summary_sha256={res['summary_sha256'][:16]}...",
        flush=True,
    )
    return res


class _ModalBatchPrefetcher:
    """Single-thread background CPU prefetcher for long Modal B200 crossover runs."""

    def __init__(
        self,
        sampler: Any,
        model: Any,
        *,
        total_steps: int,
        depth_rng: np.random.Generator | None = None,
        byte_skip_rng: np.random.Generator | None = None,
        maxsize: int = 16,
    ) -> None:
        self._sampler = sampler
        self._model = model
        self._total = int(total_steps)
        self._depth_rng = depth_rng
        self._byte_skip_rng = byte_skip_rng
        self._q: queue.Queue[Any] = queue.Queue(maxsize=max(4, int(maxsize)))
        self._stop = threading.Event()
        self._err: BaseException | None = None
        self._thread = threading.Thread(target=self._worker, name="modal_v3_prefetch", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            for _ in range(self._total):
                if self._stop.is_set():
                    return
                pb = self._sampler.next_batch()
                b_np = self._model.prepare_batch_numpy(
                    pb,
                    use_embedding_segments=True,
                    depth_rng=self._depth_rng,
                    byte_skip_rng=self._byte_skip_rng,
                    training=True,
                )
                while not self._stop.is_set():
                    try:
                        self._q.put((pb, b_np), timeout=0.05)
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
            raise StopIteration("_ModalBatchPrefetcher exhausted unexpectedly")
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


def _modal_params_to_f32(params: Mapping[str, Any]) -> dict[str, np.ndarray]:
    from sleek.quant import bf16_u16_to_f32

    out: dict[str, np.ndarray] = {}
    for k, v in params.items():
        arr = np.ascontiguousarray(v.cpu().numpy())
        if str(v.dtype.name) == "bfloat16":
            out[k] = np.ascontiguousarray(bf16_u16_to_f32(arr), dtype=np.float32)
        else:
            out[k] = np.ascontiguousarray(arr, dtype=np.float32)
    return out


def _eval_b200_r_test_sweep(
    *,
    base_cfg: Any,
    params_f32: Mapping[str, np.ndarray],
    val_batches: Sequence[Any],
    r_values: Sequence[int],
    batch_size: int,
    act_grad_dtype: str = "bfloat16",
) -> dict[str, Any]:
    """Run zero-backward ``CUDAGraph`` ``r_test`` sweep on B200 with ``RouterHealthAccumulator``."""
    import model as mdl_mod
    import sleek
    import sleek.autograd as ag

    dt_map = {
        "float32": sleek.float32,
        "bfloat16": sleek.bfloat16,
        "float16": sleek.float16,
        "int32": sleek.int32,
        "int64": sleek.int64,
        "uint8": sleek.uint8,
        "uint16": sleek.uint16,
    }
    base_mdl = mdl_mod.LoopedHNetSmolModel(base_cfg)
    results: dict[str, Any] = {}
    for rv in r_values:
        em = base_mdl.build_eval_model_with_depth(int(rv), include_z_loss=False)
        p_specs = em.param_specs(dtype="bfloat16")
        b_specs = em.batch_specs(batch_size=int(batch_size), use_embedding_segments=True)
        loss_fn = em.make_loss_fn(
            batch_size=int(batch_size),
            dtype="bfloat16",
            use_embedding_segments=True,
            return_aux=True,
        )
        all_specs = {**b_specs, **p_specs}
        arg_names = list(all_specs.keys())

        def _pos_fn(*args: Any, _lf: Any = loss_fn, _an: list[str] = arg_names) -> Any:
            return _lf(**dict(zip(_an, args, strict=True)))

        step = ag.value_and_grad(
            _pos_fn,
            specs=all_specs,
            argnums=(),
            name=f"v3_eval_r{rv}",
            optimize=True,
            act_grad_dtype=str(act_grad_dtype),
        )
        gpu_params = mdl_mod.params_to_cuda(params_f32, p_specs, dtype="bfloat16")
        batch_slots = {
            bk: sleek.zeros(*sh, dtype=dt_map[dt_nm], device="cuda") for bk, (sh, dt_nm) in b_specs.items()
        }
        runner = step.compile_gpu({**gpu_params, **batch_slots}, device="cuda")
        captured = False

        def _eval_one(
            b_np: dict[str, np.ndarray],
            _runner: Any = runner,
            _slots: dict[str, Any] = batch_slots,
            _bkeys: Sequence[str] = tuple(b_specs.keys()),
        ) -> tuple[float, dict[str, np.ndarray]]:
            nonlocal captured
            for bk in _bkeys:
                _slots[bk].copy_(sleek.from_numpy(np.ascontiguousarray(b_np[bk])))
            if not captured:
                _runner.capture_eval_step(warmup=1)
                captured = True
            _runner.eval_step()
            return float(_runner.loss()), _runner.aux_numpy()

        t0 = time.perf_counter()
        try:
            ev = _evaluate_paired_split(_eval_one, em, val_batches, is_byte=True)
        finally:
            runner.close()
            del runner, gpu_params, batch_slots
            gc.collect()
            sleek.cuda.empty_cache()
        rh = ev.get("router_health") or {}
        results[f"r{int(rv)}"] = {
            "r_test": int(rv),
            "bpb": ev["bpb"],
            "eval_step_ms": ev["eval_step_ms"],
            "eval_wall_s": round(time.perf_counter() - t0, 3),
            "depth": rh.get("depth"),
            "s0_router": rh.get("stages", {}).get("s0"),
            "contraction": rh.get("contraction"),
        }
        print(
            f"    [crossover_v3 r_test={rv:2d}] mixed_val BPB={ev['bpb']} eval={ev['eval_step_ms']}ms",
            flush=True,
        )
    return results


def _benchmark_b200_clc_gemms(batch_size: int, target: str) -> dict[str, Any]:
    """Live B200 A/B benchmark of default ``static`` vs ``tcgen05.tile_schedule=clc`` GEMMs."""
    import sleek

    gemm_prog = _make_gate1_bf16_gemm_program()
    k_static = sleek.compile(gemm_prog, target=target, pins=None, allow_spill=False)
    k_clc = sleek.compile(gemm_prog, target=target, pins={"tcgen05.tile_schedule": "clc"}, allow_spill=False)

    shapes = _gate1_clc_gemm_shapes(batch_size)
    rows: list[dict[str, Any]] = []
    tot_static_us = 0.0
    tot_clc_us = 0.0
    n_warm = 5
    n_iters = 25

    for lbl, m, n, k in shapes:
        a = sleek.zeros(m, k, dtype=sleek.bfloat16, device="cuda")
        b = sleek.zeros(n, k, dtype=sleek.bfloat16, device="cuda")
        c_s = sleek.zeros(m, n, dtype=sleek.bfloat16, device="cuda")
        c_c = sleek.zeros(m, n, dtype=sleek.bfloat16, device="cuda")
        prep_s = k_static.prepare(a=a, b=b, c=c_s)
        prep_c = k_clc.prepare(a=a, b=b, c=c_c)

        timings: dict[str, float] = {}
        for mode_k, prep in (("static", prep_s), ("clc", prep_c)):
            for _ in range(n_warm):
                prep()
            sleek.cuda.synchronize()
            ev0 = sleek.cuda.Event(enable_timing=True)
            ev1 = sleek.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(n_iters):
                prep()
            ev1.record()
            sleek.cuda.synchronize()
            timings[mode_k] = (float(ev0.elapsed_time(ev1)) * 1000.0) / float(n_iters)

        flops = 2.0 * float(m) * float(n) * float(k)
        s_us = timings["static"]
        c_us = timings["clc"]
        tot_static_us += s_us
        tot_clc_us += c_us
        rows.append(
            {
                "shape": lbl,
                "M": m,
                "N": n,
                "K": k,
                "static_us": round(s_us, 2),
                "clc_us": round(c_us, 2),
                "speedup_x": round(s_us / max(c_us, 1e-9), 4),
                "delta_pct": round(100.0 * (c_us - s_us) / max(s_us, 1e-9), 2),
                "static_tflops": round(flops / max(s_us * 1e6, 1e-9), 2),
                "clc_tflops": round(flops / max(c_us * 1e6, 1e-9), 2),
            }
        )
        del a, b, c_s, c_c, prep_s, prep_c
    sleek.cuda.empty_cache()

    return {
        "batch_size": int(batch_size),
        "shapes": rows,
        "total_static_us": round(tot_static_us, 2),
        "total_clc_us": round(tot_clc_us, 2),
        "aggregate_speedup_x": round(tot_static_us / max(tot_clc_us, 1e-9), 4),
        "aggregate_delta_pct": round(100.0 * (tot_clc_us - tot_static_us) / max(tot_static_us, 1e-9), 2),
    }


def run_worker_b200_gate1_opt(
    bundle_dir: Path,
    *,
    seed: int = 109,
    v3_depth_mode: str | None = None,
    v3_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Modal Batch 1 (``--mode gate1_opt``): B200 optimization gate (BS=4 & BS=16, CLC A/B, MXFP8, profile_regions)."""
    meta, airgap = _configure_airgapped_worker(bundle_dir)
    _install_ptxas_guard(airgap)

    import data_pipeline as dp
    import decode_2d
    import model as mdl_mod
    import sleek
    from sleek import cuda

    t0_all = time.perf_counter()
    props = cuda.get_device_properties()
    drv = cuda.driver_version()
    sm_tag = f"sm_{props.major}{props.minor}"
    v3_meta = meta.get("v3_config", {})
    eff_dm = str(v3_depth_mode or v3_meta.get("depth_mode", "causal_pchunk_depth"))
    eff_ov = dict(v3_overrides if v3_overrides is not None else (v3_meta.get("overrides") or {}))
    print(
        f"[B200 GATE1_OPT] GPU: {props.name} ({sm_tag}, {props.total_memory / (1 << 30):.1f} GiB, "
        f"driver {drv[0]}.{drv[1]}) | target={airgap['target']} | depth={eff_dm} | zero-PyTorch",
        flush=True,
    )

    corpora_dir = bundle_dir / "corpora"
    bpe = dp.load_bpe_tokenizer(BPE_V16384_FILE, corpora_dir=corpora_dir)
    mixed_train = dp.load_corpus_split("mixed", "train", corpora_dir=corpora_dir)

    by_bs: dict[str, Any] = {}
    n_warm = 5
    n_timed = 20

    for bs in GATE1_OPT_BATCH_SIZES:
        bs_key = f"bs{bs}"
        byte_sampler = dp.PackedBatchSampler(
            mixed_train, batch_size=bs, seq_len=2048, bpe=None, seed=seed, shuffle_docs=True
        )
        bpe_sampler = dp.PackedBatchSampler(
            mixed_train, batch_size=bs, seq_len=B200_V3_BPE_SEQ_LEN, bpe=bpe, seed=seed, shuffle_docs=True
        )
        pb_byte = byte_sampler.next_batch()
        pb_bpe = bpe_sampler.next_batch()

        # Exact ablation ladder for Gate 1 Opt
        arm_defs: list[tuple[str, str, dict[str, Any]]] = [
            (
                "base",
                "looped_hnet1_smol_v3",
                {"m_cap_ratio": 1.5, "act_grad_dtype": "float32", "enable_pdl": False, "pin_core_l2": False, "use_mxfp8": False},
            ),
            (
                "+pdl",
                "looped_hnet1_smol_v3",
                {"m_cap_ratio": 1.5, "act_grad_dtype": "float32", "enable_pdl": True, "pin_core_l2": False, "use_mxfp8": False},
            ),
            (
                "+bf16_actgrad",
                "looped_hnet1_smol_v3",
                {"m_cap_ratio": 1.5, "act_grad_dtype": "bfloat16", "enable_pdl": True, "pin_core_l2": False, "use_mxfp8": False},
            ),
            (
                "+l2_persist",
                "looped_hnet1_smol_v3",
                {"m_cap_ratio": 1.5, "act_grad_dtype": "bfloat16", "enable_pdl": True, "pin_core_l2": True, "use_mxfp8": False},
            ),
            (
                "+mcap125",
                "looped_hnet1_smol_v3",
                {"m_cap_ratio": 1.25, "act_grad_dtype": "bfloat16", "enable_pdl": True, "pin_core_l2": True, "use_mxfp8": False},
            ),
            (
                "bpe_smol_v16384",
                "bpe_smol",
                {"m_cap_ratio": 1.25, "act_grad_dtype": "bfloat16", "enable_pdl": True, "pin_core_l2": False, "use_mxfp8": False},
            ),
            (
                "+mxfp8_byte_proj",
                "looped_hnet1_smol_v3",
                {"m_cap_ratio": 1.25, "act_grad_dtype": "bfloat16", "enable_pdl": True, "pin_core_l2": True, "use_mxfp8": True},
            ),
        ]

        arm_results: dict[str, Any] = {}
        region_prof_mcap125: dict[str, Any] | None = None
        stage_log: list[str] = []

        for label, var_name, spec in arm_defs:
            stage = "init_cfg"
            stage_log.append(f"{bs_key}/{label}: start")
            cfg = _build_b200_v3_config(
                var_name,
                batch_size=bs,
                steps=50,
                v3_depth_mode=eff_dm,
                v3_overrides=eff_ov,
                m_cap_ratio=float(spec["m_cap_ratio"]),
                use_mxfp8_byte_proj=bool(spec["use_mxfp8"]),
            )
            mdl = mdl_mod.LoopedHNetSmolModel(cfg)
            pb_cur = pb_byte if cfg.is_byte_level else pb_bpe
            b_np = mdl.prepare_batch_numpy(pb_cur, use_embedding_segments=True, training=True)

            trainer = None
            l2_arena = None
            primary_exc: BaseException | None = None
            try:
                stage = "make_trainer"
                trainer, l2_arena, l2_meta = _make_modal_trainer(
                    mdl,
                    batch_size=bs,
                    seed=seed,
                    enable_pdl=bool(spec["enable_pdl"]),
                    act_grad_dtype=str(spec["act_grad_dtype"]),
                    pin_core_l2=bool(spec["pin_core_l2"]),
                    name=f"gate1_{bs_key}_{label}",
                )
                sleek.cuda.synchronize()
                stage_log.append(f"{bs_key}/{label}: make_trainer ok (l2={l2_meta.get('arena_mib', 0)}MiB)")
                l2_ctx = (
                    decode_2d.pin_training_core_l2(l2_arena, enabled=True)
                    if (spec["pin_core_l2"] and l2_arena is not None)
                    else contextlib.nullcontext()
                )
                with l2_ctx:
                    stage = "verify_graph_parity"
                    parity = trainer.verify_graph_parity(b_np, strict=True)
                    sleek.cuda.synchronize()
                    assert parity.passed and parity.max_abs_diff == 0.0, f"{bs_key}/{label} parity failed: {parity}"
                    stage_log.append(f"{bs_key}/{label}: parity ok")

                    for wi in range(n_warm):
                        stage = f"warmup_{wi}"
                        lv = float(trainer.step(b_np))
                        assert math.isfinite(lv), f"{bs_key}/{label} non-finite loss={lv}"
                    sleek.cuda.synchronize()
                    stage = "timed_step"
                    t0 = time.perf_counter()
                    for _ in range(n_timed):
                        trainer.step(b_np)
                    sleek.cuda.synchronize()
                    step_ms = (time.perf_counter() - t0) * 1000.0 / float(n_timed)

                    stage = "eval_step"
                    trainer.eval_step(b_np, return_aux=True)
                    sleek.cuda.synchronize()
                    t_ev = time.perf_counter()
                    for _ in range(n_timed):
                        trainer.eval_step(b_np, return_aux=True)
                    sleek.cuda.synchronize()
                    eval_ms = (time.perf_counter() - t_ev) * 1000.0 / float(n_timed)

                    if label == "+mcap125" and trainer.runner is not None and hasattr(trainer.runner, "profile_regions"):
                        stage = "profile_regions"
                        region_prof_mcap125 = trainer.runner.profile_regions(warmup=3, iters=10)
                        sleek.cuda.synchronize()

                stage = "summary"
                summ = trainer.summary()
                fb = cfg.flops_per_byte()
                afb = cfg.actual_gpu_flops_per_byte()
                arm_results[label] = {
                    "variant": var_name,
                    "batch_size": int(bs),
                    "seq_len": int(cfg.seq_len),
                    "main_seq_len": int(cfg.main_seq_len),
                    "params_total": int(cfg.parameter_count()),
                    "theoretical_mflops_per_byte": round(float(fb["mflops_per_byte"]), 3),
                    "actual_gpu_mflops_per_byte": round(float(afb["mflops_per_byte"]), 3),
                    "padding_overhead_ratio": round(float(afb["padding_overhead_ratio"]), 3),
                    "enable_pdl": bool(summ.get("enable_pdl", spec["enable_pdl"])),
                    "act_grad_dtype": str(summ.get("act_grad_dtype", spec["act_grad_dtype"])),
                    "pdl_edges": int(summ.get("pdl_edges", 0)),
                    "l2_persist": l2_meta,
                    "use_mxfp8_byte_proj": bool(cfg.use_mxfp8_byte_proj),
                    "m_cap_ratio": float(cfg.m_cap_ratio),
                    "ms_per_step": round(step_ms, 3),
                    "eval_step_ms": round(eval_ms, 3),
                    "bytes_per_sec": round(float(pb_cur.n_raw_bytes) / max(step_ms / 1000.0, 1e-9), 1),
                    "graph_nodes": int(summ["graph_nodes"]) if summ["graph_nodes"] is not None else None,
                    "slab_peak_mib": round(int(summ["slab_peak_bytes"]) / float(1 << 20), 2),
                    "total_accounted_mib": round(int(summ["total_accounted_bytes"]) / float(1 << 20), 2),
                    "graph_parity": parity.to_dict(),
                }
                msg = (
                    f"  [Gate1 {bs_key} {label:<18s}] {step_ms:6.2f} ms/step | eval={eval_ms:5.2f} ms | "
                    f"nodes={arm_results[label]['graph_nodes']} | pdl_edges={arm_results[label]['pdl_edges']} | "
                    f"slab={arm_results[label]['slab_peak_mib']:.1f} MiB | parity=0-bit"
                )
                stage_log.append(msg)
                print(msg, flush=True)
            except BaseException as exc:
                primary_exc = exc
                tb_str = traceback.format_exc()
                stage_log.append(f"{bs_key}/{label} FAILED at stage={stage}: {type(exc).__name__}: {exc}")
                raise RuntimeError(
                    f"Gate1 FAILED at {bs_key}/{label} stage={stage}: {type(exc).__name__}: {exc}\n"
                    f"--- stage_log ---\n" + "\n".join(stage_log) + f"\n--- original_tb ---\n{tb_str}"
                ) from exc
            finally:
                try:
                    if trainer is not None:
                        trainer.close()
                except Exception as close_exc:
                    if primary_exc is None:
                        raise
                    stage_log.append(f"{bs_key}/{label} close() after error: {close_exc}")
                del trainer, mdl
                if l2_arena is not None:
                    del l2_arena
                gc.collect()
                try:
                    cuda.empty_cache()
                except Exception as ec_exc:
                    if primary_exc is None:
                        raise
                    stage_log.append(f"{bs_key}/{label} empty_cache() after error: {ec_exc}")

        clc_ab = _benchmark_b200_clc_gemms(bs, str(airgap["target"]))
        print(
            f"  [Gate1 {bs_key} +clc_gemm        ] static={clc_ab['total_static_us']:.1f}us "
            f"clc={clc_ab['total_clc_us']:.1f}us speedup={clc_ab['aggregate_speedup_x']:.3f}x "
            f"({clc_ab['aggregate_delta_pct']:+.2f}%)",
            flush=True,
        )

        by_bs[bs_key] = {
            "batch_size": int(bs),
            "arms": arm_results,
            "clc_gemm_ab": clc_ab,
            "profile_regions_mcap125": region_prof_mcap125,
        }

    profiler_tools = {
        "ncu_available": shutil.which("ncu") is not None,
        "nsys_available": shutil.which("nsys") is not None,
        "profile_regions_captured": True,
    }

    _assert_zero_torch("run_worker_b200_gate1_opt end")
    airgap["torch_imported"] = "torch" in sys.modules
    assert airgap["ptxas_invocations"] == 0, f"Unexpected ptxas invocations: {airgap['ptxas_invocations']}"

    return {
        "schema": "r109-modal-b200-gate1-opt-v3",
        "mode": "gate1_opt",
        "gpu": props.name,
        "sm": sm_tag,
        "vram_gib": round(props.total_memory / (1 << 30), 2),
        "driver": f"{drv[0]}.{drv[1]}",
        "bundle_target": str(meta["target"]),
        "bundle_kernel_cache_sha256": str(meta["kernel_cache"]["sha256"]),
        "airgap": airgap,
        "profiler_tools": profiler_tools,
        "worker_elapsed_s": round(time.perf_counter() - t0_all, 2),
        "benchmarks": by_bs,
        "pass": True,
    }


def run_worker_b200_crossover_v3(
    bundle_dir: Path,
    *,
    batch_size: int = 16,
    target_bytes: int = B200_V3_TARGET_BYTES,
    seed: int = 109,
    v3_depth_mode: str | None = None,
    v3_overrides: Mapping[str, Any] | None = None,
    v3_mcap_ratio: float | None = None,
    enable_pdl: bool | None = None,
    act_grad_dtype: str | None = None,
    pin_core_l2: bool | None = None,
) -> dict[str, Any]:
    """Modal Batch 2 (``--mode crossover_v3``): 200M-byte strictly causal LR-matched B200 crossover."""
    meta, airgap = _configure_airgapped_worker(bundle_dir)
    _install_ptxas_guard(airgap)

    import data_pipeline as dp
    import decode_2d
    import model as mdl_mod
    import sleek
    from sleek import cuda

    t0_all = time.perf_counter()
    props = cuda.get_device_properties()
    drv = cuda.driver_version()
    sm_tag = f"sm_{props.major}{props.minor}"
    v3_meta = meta.get("v3_config", {})
    eff_dm = str(v3_depth_mode or v3_meta.get("depth_mode", "causal_pchunk_depth"))
    eff_ov = dict(v3_overrides if v3_overrides is not None else (v3_meta.get("overrides") or {}))
    eff_mcap = float(v3_mcap_ratio if v3_mcap_ratio is not None else v3_meta.get("m_cap_ratio", 1.25))
    eff_pdl = bool(enable_pdl if enable_pdl is not None else v3_meta.get("enable_pdl", True))
    eff_ag_dt = str(act_grad_dtype or v3_meta.get("act_grad_dtype", "bfloat16"))
    eff_l2 = bool(pin_core_l2 if pin_core_l2 is not None else v3_meta.get("pin_core_l2", True))

    print(
        f"[B200 CROSSOVER_V3] GPU: {props.name} ({sm_tag}, {props.total_memory / (1 << 30):.1f} GiB) | "
        f"target_bytes={target_bytes:,} BS={batch_size} depth={eff_dm} mcap={eff_mcap} "
        f"pdl={eff_pdl} ag_dt={eff_ag_dt} l2={eff_l2} | zero-PyTorch",
        flush=True,
    )

    corpora_dir = bundle_dir / "corpora"
    bpe = dp.load_bpe_tokenizer(BPE_V16384_FILE, corpora_dir=corpora_dir)
    mixed_train = dp.load_corpus_split("mixed", "train", corpora_dir=corpora_dir)
    mixed_val = dp.load_corpus_split("mixed", "val", corpora_dir=corpora_dir)

    domain_val_splits: dict[str, Any] = {}
    for dom_name in ("fineweb", "nemotron_code", "enwik8"):
        if (corpora_dir / f"{dom_name}_val.bin").is_file():
            domain_val_splits[dom_name] = dp.load_corpus_split(dom_name, "val", corpora_dir=corpora_dir)

    t_prep = time.perf_counter()
    eval_splits: dict[str, dict[str, Any]] = {
        "mixed_val": dp.build_corpus_eval_batches(
            mixed_val,
            bpe=bpe,
            batch_size=batch_size,
            seq_len_byte=2048,
            seq_len_bpe=B200_V3_BPE_SEQ_LEN,
            max_eval_bytes=B200_V3_EVAL_BYTES,
        )
    }
    for dom_name, dom_split in domain_val_splits.items():
        eval_splits[f"{dom_name}_val"] = dp.build_corpus_eval_batches(
            dom_split,
            bpe=bpe,
            batch_size=batch_size,
            seq_len_byte=2048,
            seq_len_bpe=B200_V3_BPE_SEQ_LEN,
            max_eval_bytes=B200_V3_EVAL_BYTES,
        )
    emp_bpt = float(eval_splits["mixed_val"]["stats"]["bytes_per_token"])
    byte_steps = max(1, round(float(target_bytes) / float(int(batch_size) * 2048)))
    bpe_bps_est = float(int(batch_size) * B200_V3_BPE_SEQ_LEN) * emp_bpt
    bpe_steps = max(1, round(float(target_bytes) / max(bpe_bps_est, 1.0)))
    data_prep_s = round(time.perf_counter() - t_prep, 2)

    variant_results: dict[str, Any] = {}
    for variant in B200_V3_CROSSOVER_VARIANTS:
        n_steps = bpe_steps if variant == "bpe_smol" else byte_steps
        cfg = _build_b200_v3_config(
            variant,
            batch_size=batch_size,
            steps=n_steps,
            v3_depth_mode=eff_dm,
            v3_overrides=eff_ov,
            m_cap_ratio=eff_mcap,
            bpe_bpt=emp_bpt,
        )
        mdl = mdl_mod.LoopedHNetSmolModel(cfg)
        fb = cfg.flops_per_byte()
        afb = cfg.actual_gpu_flops_per_byte()

        sampler = dp.PackedBatchSampler(
            mixed_train,
            batch_size=batch_size,
            seq_len=int(cfg.seq_len),
            bpe=(None if cfg.is_byte_level else bpe),
            seed=seed,
            shuffle_docs=True,
        )
        need_depth_rng = (
            cfg.depth_mode == "random_depth"
            or (cfg.depth_mode == "ouro_deep_sup" and cfg.ouro_deep_sup_mode == "two_step")
        )
        depth_rng = np.random.default_rng(109_001 + int(seed) * 1013) if need_depth_rng else None
        byte_skip_rng = (
            np.random.default_rng(109_002 + int(seed) * 1019 + int(cfg.byte_skip_dropout_seed))
            if (cfg.is_hierarchical and float(cfg.byte_skip_dropout_prob) > 0.0)
            else None
        )

        use_l2 = bool(eff_l2 and cfg.is_hierarchical)
        t_init = time.perf_counter()
        trainer, l2_arena, l2_meta = _make_modal_trainer(
            mdl,
            batch_size=batch_size,
            seed=seed,
            enable_pdl=eff_pdl,
            act_grad_dtype=eff_ag_dt,
            pin_core_l2=use_l2,
            name=f"v3_xover_{variant}",
        )
        init_s = round(time.perf_counter() - t_init, 2)

        probe_pb = sampler.next_batch()
        probe_b = mdl.prepare_batch_numpy(probe_pb, use_embedding_segments=True, training=False)
        parity = trainer.verify_graph_parity(probe_b, strict=True)
        assert parity.passed and parity.max_abs_diff == 0.0, f"{variant} graph parity failed: {parity}"

        # Reset fresh sampler for deterministic full training pass
        sampler = dp.PackedBatchSampler(
            mixed_train,
            batch_size=batch_size,
            seq_len=int(cfg.seq_len),
            bpe=(None if cfg.is_byte_level else bpe),
            seed=seed,
            shuffle_docs=True,
        )
        eval_interval = max(1, n_steps // 10)
        val_eval_steps = set(range(eval_interval, n_steps, eval_interval))
        mixed_ev_batches = (
            eval_splits["mixed_val"]["byte_batches"]
            if cfg.is_byte_level
            else eval_splits["mixed_val"]["bpe_batches"]
        )

        val_curve: list[dict[str, Any]] = []
        f_trajectory: list[dict[str, Any]] = []
        warmup_n = min(10, max(1, n_steps // 20))
        steady_step_s = 0.0
        steady_steps_counted = 0
        train_wall_s = 0.0
        total_train_bytes = 0
        total_train_tokens = 0
        loss_start: float | None = None
        loss_end: float | None = None
        saved_params_f32: dict[str, np.ndarray] | None = None

        l2_ctx = (
            decode_2d.pin_training_core_l2(l2_arena, enabled=True)
            if (use_l2 and l2_arena is not None)
            else contextlib.nullcontext()
        )
        prefetcher = _ModalBatchPrefetcher(
            sampler,
            mdl,
            total_steps=n_steps,
            depth_rng=depth_rng,
            byte_skip_rng=byte_skip_rng,
            maxsize=16,
        )
        xover_exc: BaseException | None = None
        try:
            with l2_ctx:
                for step_i in range(1, n_steps + 1):
                    pb, b_np = prefetcher.next_item()
                    t_s0 = time.perf_counter()
                    loss_val = float(trainer.step(b_np))
                    dt_s = time.perf_counter() - t_s0
                    train_wall_s += dt_s
                    if step_i > warmup_n:
                        steady_step_s += dt_s
                        steady_steps_counted += 1
                    assert math.isfinite(loss_val), f"{variant} step {step_i}: non-finite loss={loss_val}"
                    if loss_start is None:
                        loss_start = loss_val
                    loss_end = loss_val
                    total_train_bytes += int(pb.n_raw_bytes)
                    total_train_tokens += int(pb.n_valid_tokens)

                    if step_i in val_eval_steps:
                        ev_mid = _evaluate_paired_split(
                            trainer, mdl, mixed_ev_batches, is_byte=cfg.is_byte_level
                        )
                        rh_mid = ev_mid.get("router_health") or {}
                        s0_mid = rh_mid.get("stages", {}).get("s0", {})
                        if s0_mid:
                            f_trajectory.append(
                                {
                                    "step": step_i,
                                    "bytes_seen": total_train_bytes,
                                    "f_s0": s0_mid.get("boundary_rate_F"),
                                    "overflow_frac_nonempty": s0_mid.get("overflow_frac_nonempty"),
                                    "overflow_frac_full_rows": s0_mid.get("overflow_frac_full_rows"),
                                }
                            )
                        val_curve.append(
                            {
                                "step": step_i,
                                "bytes_seen": total_train_bytes,
                                "theoretical_flops_seen": float(total_train_bytes) * float(fb["total"]),
                                "actual_gpu_flops_seen": float(total_train_bytes) * float(afb["total"]),
                                "wall_s": round(train_wall_s, 3),
                                "mixed_val_bpb": ev_mid["bpb"],
                                "f_s0": s0_mid.get("boundary_rate_F"),
                                "overflow_frac_nonempty": s0_mid.get("overflow_frac_nonempty"),
                                "overflow_frac_full_rows": s0_mid.get("overflow_frac_full_rows"),
                                "lr": round(float(trainer.lr), 7),
                            }
                        )
                        print(
                            f"    [{variant} @ step {step_i:4d}/{n_steps}] bytes={total_train_bytes / 1e6:5.1f}M "
                            f"mixed_val BPB={ev_mid['bpb']:.4f} F={s0_mid.get('boundary_rate_F')} "
                            f"ovf_full={s0_mid.get('overflow_frac_full_rows')}",
                            flush=True,
                        )

                sleek.cuda.synchronize()
                val_metrics: dict[str, Any] = {}
                mixed_router_health: dict[str, Any] | None = None
                eval_step_ms_mixed: float | None = None
                for split_key, paired in eval_splits.items():
                    ev_batches = paired["byte_batches"] if cfg.is_byte_level else paired["bpe_batches"]
                    ev_res = _evaluate_paired_split(trainer, mdl, ev_batches, is_byte=cfg.is_byte_level)
                    rh = ev_res.pop("router_health", None)
                    val_metrics[split_key] = ev_res
                    if split_key == "mixed_val":
                        eval_step_ms_mixed = ev_res["eval_step_ms"]
                        mixed_router_health = rh

                if variant == "looped_hnet1_smol_v3":
                    saved_params_f32 = _modal_params_to_f32(trainer.params)
                summ = trainer.summary()
        except BaseException as exc:
            xover_exc = exc
            raise
        finally:
            try:
                prefetcher.close()
                trainer.close()
            except Exception:
                if xover_exc is None:
                    raise
            del trainer, mdl
            if l2_arena is not None:
                del l2_arena
            gc.collect()
            try:
                cuda.empty_cache()
            except Exception:
                if xover_exc is None:
                    raise

        s0_fin = (
            mixed_router_health.get("stages", {}).get("s0", {})
            if isinstance(mixed_router_health, dict)
            else {}
        )
        if s0_fin:
            f_trajectory.append(
                {
                    "step": n_steps,
                    "bytes_seen": total_train_bytes,
                    "f_s0": s0_fin.get("boundary_rate_F"),
                    "overflow_frac_nonempty": s0_fin.get("overflow_frac_nonempty"),
                    "overflow_frac_full_rows": s0_fin.get("overflow_frac_full_rows"),
                }
            )
        val_curve.append(
            {
                "step": n_steps,
                "bytes_seen": total_train_bytes,
                "theoretical_flops_seen": float(total_train_bytes) * float(fb["total"]),
                "actual_gpu_flops_seen": float(total_train_bytes) * float(afb["total"]),
                "wall_s": round(train_wall_s, 3),
                "mixed_val_bpb": val_metrics["mixed_val"]["bpb"],
                "f_s0": s0_fin.get("boundary_rate_F"),
                "overflow_frac_nonempty": s0_fin.get("overflow_frac_nonempty"),
                "overflow_frac_full_rows": s0_fin.get("overflow_frac_full_rows"),
                "lr": round(float(cfg.min_lr), 7),
            }
        )

        ovf_full_vals = [
            float(pt["overflow_frac_full_rows"])
            for pt in f_trajectory
            if pt.get("overflow_frac_full_rows") is not None
        ]
        ovf_ne_vals = [
            float(pt["overflow_frac_nonempty"])
            for pt in f_trajectory
            if pt.get("overflow_frac_nonempty") is not None
        ]
        peak_midrun_ovf = (
            max(ovf_full_vals) if ovf_full_vals else (max(ovf_ne_vals) if ovf_ne_vals else None)
        )
        ms_per_step = (steady_step_s * 1000.0) / float(max(1, steady_steps_counted))
        bytes_per_sec = float(total_train_bytes) / max(train_wall_s, 1e-9)

        r_test_sweep: dict[str, Any] | None = None
        if variant == "looped_hnet1_smol_v3" and saved_params_f32 is not None:
            print(f"  [crossover_v3] Running r_test sweep {B200_V3_R_TEST_VALUES} on {variant}...", flush=True)
            r_test_sweep = _eval_b200_r_test_sweep(
                base_cfg=cfg,
                params_f32=saved_params_f32,
                val_batches=mixed_ev_batches,
                r_values=B200_V3_R_TEST_VALUES,
                batch_size=batch_size,
                act_grad_dtype=eff_ag_dt,
            )
            del saved_params_f32
            gc.collect()

        pb_cnt = cfg.param_count_breakdown()
        rec: dict[str, Any] = {
            "variant": variant,
            "name": cfg.name,
            "unique_params": pb_cnt["total"],
            "unique_params_m": round(pb_cnt["total"] / 1e6, 3),
            "effective_transformer_depth": cfg.effective_transformer_depth,
            "loop_depth": cfg.loop_depth,
            "depth_mode": cfg.depth_mode,
            "seq_len": cfg.seq_len,
            "main_seq_len": cfg.main_seq_len,
            "peak_lr": float(cfg.peak_lr),
            "theoretical_mflops_per_byte": round(float(fb["mflops_per_byte"]), 3),
            "actual_gpu_mflops_per_byte": round(float(afb["mflops_per_byte"]), 3),
            "padding_overhead_ratio": round(float(afb["padding_overhead_ratio"]), 3),
            "steps": n_steps,
            "batch_size": batch_size,
            "target_train_bytes": int(target_bytes),
            "total_train_bytes": total_train_bytes,
            "total_train_tokens": total_train_tokens,
            "trainer_init_s": init_s,
            "train_wall_s": round(train_wall_s, 3),
            "ms_per_step": round(ms_per_step, 3),
            "train_bytes_per_sec": round(bytes_per_sec, 1),
            "eval_step_ms": eval_step_ms_mixed,
            "enable_pdl": bool(summ.get("enable_pdl", eff_pdl)),
            "act_grad_dtype": str(summ.get("act_grad_dtype", eff_ag_dt)),
            "pdl_edges": int(summ.get("pdl_edges", 0)),
            "l2_persist": l2_meta,
            "cuda_graph": bool(summ["cuda_graph"]),
            "graph_nodes": int(summ["graph_nodes"]) if summ["graph_nodes"] is not None else None,
            "total_accounted_mib": round(int(summ["total_accounted_bytes"]) / float(1 << 20), 2),
            "slab_peak_mib": round(int(summ["slab_peak_bytes"]) / float(1 << 20), 2),
            "graph_parity": parity.to_dict(),
            "train_loss_start": round(float(loss_start or 0.0), 5),
            "train_loss_end": round(float(loss_end or 0.0), 5),
            "val_curve": val_curve,
            "f_trajectory": f_trajectory,
            "final_overflow_frac_full_rows": s0_fin.get("overflow_frac_full_rows"),
            "final_overflow_frac_nonempty": s0_fin.get("overflow_frac_nonempty"),
            "peak_midrun_overflow_frac": peak_midrun_ovf,
            "val_bpb": {k: v["bpb"] for k, v in val_metrics.items()},
            "val_details": val_metrics,
            "router_health": mixed_router_health,
            "r_test_sweep": r_test_sweep,
            "pass": True,
        }
        variant_results[variant] = rec
        print(
            f"  [Crossover v3 {variant:<20s}] {rec['unique_params_m']:5.2f}M | "
            f"{rec['ms_per_step']:6.2f} ms/step | bytes={total_train_bytes / 1e6:5.1f}M | "
            f"mixed_val BPB={rec['val_bpb'].get('mixed_val')} | ovf_full={rec['final_overflow_frac_full_rows']}",
            flush=True,
        )

    iso_checkpoints = {
        "iso_byte": _compute_modal_iso_checkpoints(variant_results, x_key="bytes_seen", x_scale=1e6, unit="MB"),
        "iso_actual_gpu_flop": _compute_modal_iso_checkpoints(
            variant_results, x_key="actual_gpu_flops_seen", x_scale=1e15, unit="PF"
        ),
        "iso_wall_clock": _compute_modal_iso_checkpoints(variant_results, x_key="wall_s", x_scale=1.0, unit="s"),
    }

    _assert_zero_torch("run_worker_b200_crossover_v3 end")
    airgap["torch_imported"] = "torch" in sys.modules
    assert airgap["ptxas_invocations"] == 0, f"Unexpected ptxas invocations: {airgap['ptxas_invocations']}"

    return {
        "schema": "r109-modal-b200-v3-crossover",
        "mode": "crossover_v3",
        "gpu": props.name,
        "sm": sm_tag,
        "vram_gib": round(props.total_memory / (1 << 30), 2),
        "driver": f"{drv[0]}.{drv[1]}",
        "bundle_target": str(meta["target"]),
        "bundle_kernel_cache_sha256": str(meta["kernel_cache"]["sha256"]),
        "airgap": airgap,
        "v3_config": {
            "depth_mode": eff_dm,
            "overrides": eff_ov,
            "m_cap_ratio": eff_mcap,
            "target_bytes": int(target_bytes),
            "batch_size": int(batch_size),
            "enable_pdl": eff_pdl,
            "act_grad_dtype": eff_ag_dt,
            "pin_core_l2": eff_l2,
        },
        "data_prep_s": data_prep_s,
        "eval_split_stats": {k: v["stats"] for k, v in eval_splits.items()},
        "results": variant_results,
        "iso_checkpoints": iso_checkpoints,
        "worker_elapsed_s": round(time.perf_counter() - t0_all, 2),
        "pass": True,
    }


def run_worker_b200(
    bundle_dir: Path,
    *,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 104,
    v2_crossover: bool = False,
    v2_recipe: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Container 1 — Air-gapped Modal B200 worker (Part A Iso-FLOP [+ Part B 2-D decode when not v2_crossover])."""
    meta, airgap = _configure_airgapped_worker(bundle_dir)
    _install_ptxas_guard(airgap)

    from sleek import cuda

    t0_all = time.perf_counter()
    props = cuda.get_device_properties()
    drv = cuda.driver_version()
    sm_tag = f"sm_{props.major}{props.minor}"
    print(
        f"[B200 WORKER] GPU: {props.name} ({sm_tag}, {props.total_memory / (1 << 30):.1f} GiB, "
        f"driver {drv[0]}.{drv[1]}) | target={airgap['target']} | v2_crossover={v2_crossover} | zero-PyTorch",
        flush=True,
    )

    eff_recipe = v2_recipe if v2_recipe is not None else meta.get("v2_recipe")
    part_a = _run_b200_part_a_iso_flop(
        bundle_dir,
        steps=steps,
        batch_size=batch_size,
        seed=seed,
        v2_crossover=v2_crossover,
        v2_recipe=eff_recipe,
    )
    part_b = None if v2_crossover else _run_decode_2d_suite("B200")

    _assert_zero_torch("run_worker_b200 end")
    airgap["torch_imported"] = "torch" in sys.modules
    assert airgap["ptxas_invocations"] == 0, f"Unexpected ptxas invocations: {airgap['ptxas_invocations']}"

    return {
        "schema": "r107-modal-b200-v2" if v2_crossover else "r104-modal-b200-v1",
        "gpu": props.name,
        "sm": sm_tag,
        "vram_gib": round(props.total_memory / (1 << 30), 2),
        "driver": f"{drv[0]}.{drv[1]}",
        "bundle_target": str(meta["target"]),
        "bundle_kernel_cache_sha256": str(meta["kernel_cache"]["sha256"]),
        "airgap": airgap,
        "worker_elapsed_s": round(time.perf_counter() - t0_all, 2),
        "part_a_b200_60m_iso_flop": part_a,
        "part_b_decode_2d": part_b,
        "pass": True,
    }


def run_worker_b300(
    bundle_dir: Path,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 104,
) -> dict[str, Any]:
    """Container 2 — Air-gapped Modal B300 worker (same ``sm_100f`` cubins, ZERO recompile on ``sm_103``)."""
    meta, airgap = _configure_airgapped_worker(bundle_dir)
    _install_ptxas_guard(airgap)

    import data_pipeline as dp
    import model as mdl_mod
    import sleek
    from sleek import cuda

    t0_all = time.perf_counter()
    props = cuda.get_device_properties()
    drv = cuda.driver_version()
    sm_tag = f"sm_{props.major}{props.minor}"
    print(
        f"[B300 WORKER] GPU: {props.name} ({sm_tag}, {props.total_memory / (1 << 30):.1f} GiB, "
        f"driver {drv[0]}.{drv[1]}) | portable target={airgap['target']} (ZERO recompile!) | zero-PyTorch",
        flush=True,
    )

    # 1. Full 2-D Adaptive Decode & 192 MiB L2 Pinning benchmark on B300
    decode_res = _run_decode_2d_suite("B300")

    # 2. Quick b200_60m looped_hnet1_smol verify_graph_parity(strict=True) + 3-step smoke check
    corpora_dir = bundle_dir / "corpora"
    mixed_train = dp.load_corpus_split("mixed", "train", corpora_dir=corpora_dir)
    sampler = dp.PackedBatchSampler(
        mixed_train, batch_size=batch_size, seq_len=2048, bpe=None, seed=seed, shuffle_docs=True
    )
    cfg = _build_b200_variant_config("looped_hnet1_smol", batch_size=batch_size, steps=DEFAULT_STEPS)
    mdl = mdl_mod.LoopedHNetSmolModel(cfg)
    smoke_batches = [
        mdl.prepare_batch_numpy(sampler.next_batch(), use_embedding_segments=True) for _ in range(3)
    ]

    trainer = mdl.make_trainer(
        batch_size=int(batch_size),
        device="cuda",
        dtype="bfloat16",
        use_embedding_segments=True,
        return_aux=True,
        micro_steps=1,
        seed=seed,
    )
    parity = trainer.verify_graph_parity(smoke_batches[0], strict=True)
    assert parity.passed and parity.max_abs_diff == 0.0, f"B300 smoke parity failed: {parity}"

    sleek.cuda.synchronize()
    t_s = time.perf_counter()
    smoke_losses = [float(trainer.step(b)) for b in smoke_batches]
    sleek.cuda.synchronize()
    smoke_ms_per_step = ((time.perf_counter() - t_s) * 1000.0) / float(len(smoke_batches))
    assert all(math.isfinite(v) for v in smoke_losses), f"B300 non-finite smoke losses: {smoke_losses}"

    eval_loss, _ = trainer.eval_step(smoke_batches[0], return_aux=True)
    assert math.isfinite(float(eval_loss)), f"B300 non-finite eval_loss={eval_loss}"
    summ = trainer.summary()

    smoke_res = {
        "variant": "looped_hnet1_smol",
        "name": cfg.name,
        "unique_params": cfg.parameter_count(),
        "batch_size": int(batch_size),
        "graph_parity": parity.to_dict(),
        "smoke_steps": len(smoke_batches),
        "smoke_losses": [round(v, 5) for v in smoke_losses],
        "smoke_eval_loss": round(float(eval_loss), 5),
        "smoke_ms_per_step": round(smoke_ms_per_step, 3),
        "cuda_graph": bool(summ["cuda_graph"]),
        "graph_nodes": int(summ["graph_nodes"]) if summ["graph_nodes"] is not None else None,
        "total_accounted_bytes": int(summ["total_accounted_bytes"]),
        "total_accounted_mib": round(int(summ["total_accounted_bytes"]) / (1 << 20), 2),
        "pass": True,
    }
    print(
        f"  [B300 Smoke looped_hnet1_smol] PASS | parity=0-bit | "
        f"{smoke_res['smoke_ms_per_step']:.2f} ms/step | "
        f"VRAM={smoke_res['total_accounted_mib']:.1f} MiB | nodes={smoke_res['graph_nodes']}",
        flush=True,
    )

    trainer.close()
    del trainer, mdl
    gc.collect()
    cuda.empty_cache()

    _assert_zero_torch("run_worker_b300 end")
    airgap["torch_imported"] = "torch" in sys.modules
    assert airgap["ptxas_invocations"] == 0, f"Unexpected ptxas invocations: {airgap['ptxas_invocations']}"

    return {
        "schema": "r104-modal-b300-v1",
        "gpu": props.name,
        "sm": sm_tag,
        "vram_gib": round(props.total_memory / (1 << 30), 2),
        "driver": f"{drv[0]}.{drv[1]}",
        "bundle_target": str(meta["target"]),
        "bundle_kernel_cache_sha256": str(meta["kernel_cache"]["sha256"]),
        "zero_recompilation_on_sm103": True,
        "airgap": airgap,
        "worker_elapsed_s": round(time.perf_counter() - t0_all, 2),
        "decode_2d": decode_res,
        "smoke_looped_hnet1_smol": smoke_res,
        "pass": True,
    }


# ---------------------------------------------------------------------------
# Stage 3: Ledger Tracking, 3-Way SHA-256 Parity & Single-Container Dispatch
# ---------------------------------------------------------------------------


def _parse_ledger_cumulative(text: str) -> float:
    total = 0.0
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|") or s.startswith("|---") or "Timestamp" in s:
            continue
        cols = [c.strip() for c in s.strip("|").split("|")]
        if len(cols) >= 8 and cols[7].startswith("$"):
            try:
                total = float(cols[7].lstrip("$"))
            except ValueError:
                pass
    return total


def _read_ledger_cumulative(ledger_path: Path) -> float:
    if not ledger_path.is_file():
        return 0.0
    return _parse_ledger_cumulative(ledger_path.read_text(encoding="utf-8"))


def _append_ledger(
    ledger_path: Path,
    *,
    tag: str,
    gpu: str,
    git_sha: str,
    wall_s: float,
    rate: float,
    status: str,
) -> tuple[float, float]:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a+", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.seek(0)
            raw = f.read()
            prev = _parse_ledger_cumulative(raw)
            cost = round(wall_s * rate, 4)
            cum = round(prev + cost, 4)
            ts = dt_mod.datetime.now(dt_mod.UTC).strftime("%Y-%m-%d %H:%M:%S")
            row = (
                f"| {ts} | {tag} | {gpu} | `{git_sha}` | {wall_s:.2f} | {rate:.4f} | "
                f"${cost:.4f} | ${cum:.4f} | {status} |\n"
            )
            prefix = "\n" if raw and not raw.endswith("\n") else ""
            f.seek(0, os.SEEK_END)
            f.write(prefix + row)
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    return cost, cum


def _extract_decode_2d_section(payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if "summary_sha256" in payload and "runs" in payload:
        return payload
    for key in ("part_b_decode_2d", "decode_2d", "benchmark"):
        sub = payload.get(key)
        if isinstance(sub, Mapping) and "summary_sha256" in sub and "runs" in sub:
            return sub
    return None


def verify_cross_card_decode_parity(
    *,
    b200_data: Mapping[str, Any] | None = None,
    b300_data: Mapping[str, Any] | None = None,
    rtx_path: Path = RTX_DECODE_2D_RECEIPT,
    strict: bool = True,
) -> dict[str, Any]:
    """Verify 2-way (``B200 == B300``) and 3-way (``RTX 5070 Ti == B200 == B300``) SHA-256 parity."""
    cards: dict[str, Mapping[str, Any]] = {}
    if rtx_path.is_file():
        rtx_sec = _extract_decode_2d_section(json.loads(rtx_path.read_text(encoding="utf-8")))
        if rtx_sec is not None:
            cards["RTX_5070_Ti"] = rtx_sec
    if b200_data is None and (RESULTS_DIR / "modal_b200_r104.json").is_file():
        b200_data = json.loads((RESULTS_DIR / "modal_b200_r104.json").read_text(encoding="utf-8"))
    if b300_data is None and (RESULTS_DIR / "modal_b300_r104.json").is_file():
        b300_data = json.loads((RESULTS_DIR / "modal_b300_r104.json").read_text(encoding="utf-8"))

    if b200_data is not None:
        sec = _extract_decode_2d_section(b200_data)
        if sec is not None:
            cards["B200"] = sec
    if b300_data is not None:
        sec = _extract_decode_2d_section(b300_data)
        if sec is not None:
            cards["B300"] = sec

    summaries = {k: str(v["summary_sha256"]) for k, v in cards.items()}
    per_card_cases: dict[str, dict[str, tuple[str, str]]] = {}
    for card, sec in cards.items():
        per_card_cases[card] = {
            str(r["label"]): (str(r["logits_sha256_async"]), str(r["trace_sha256"]))
            for r in sec.get("runs", [])
        }

    mismatches: dict[str, Any] = {}
    if len(cards) >= 2:
        unique_summaries = set(summaries.values())
        if len(unique_summaries) != 1:
            mismatches["summary_sha256"] = summaries
        common_labels = sorted(set.intersection(*(set(m.keys()) for m in per_card_cases.values())))
        for lbl in common_labels:
            vals = {c: per_card_cases[c][lbl] for c in cards}
            if len(set(vals.values())) != 1:
                mismatches[f"case:{lbl}"] = vals
    else:
        common_labels = []

    report = {
        "cards_present": sorted(cards.keys()),
        "way_count": len(cards),
        "summary_sha256_by_card": summaries,
        "common_cases_checked": len(common_labels),
        "all_match": len(cards) >= 2 and len(mismatches) == 0,
        "mismatches": mismatches,
    }
    if strict and len(cards) >= 2 and mismatches:
        raise AssertionError(
            f"Cross-card decode_2d SHA-256 parity mismatch across {sorted(cards.keys())}: {mismatches}"
        )
    return report


def dispatch_modal(
    gpus: list[str],
    bundle_dir: Path,
    *,
    max_usd: float,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 104,
    record_ledger: bool = True,
    v2_crossover: bool = False,
    v2_recipe: Mapping[str, Any] | None = None,
    mode: str = "legacy",
    v3_depth_mode: str = "causal_pchunk_depth",
    v3_overrides: Mapping[str, Any] | None = None,
    v3_mcap_ratio: float = 1.25,
    target_bytes: int = B200_V3_TARGET_BYTES,
    enable_pdl: bool = True,
    act_grad_dtype: str = "bfloat16",
    pin_core_l2: bool = True,
) -> dict[str, Any]:
    """Dispatch single-container air-gapped Modal B200 / B300 verification under a hard USD cap."""
    import modal  # Lazy import: keeps --dry-run and --precompile-only usable in sleek-dev!

    if mode not in MODAL_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {MODAL_MODES}")
    gpus = _normalize_gpus(gpus)
    if max_usd <= 0.0 or max_usd > HARD_MAX_USD_CEILING:
        raise ValueError(
            f"Refusing --max-usd ${max_usd:.2f}; must be in (0, ${HARD_MAX_USD_CEILING:.2f}]"
        )

    meta_path = bundle_dir / "bundle_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Missing precompiled bundle at {bundle_dir}; run `--precompile-only` first with sleek-dev!"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    eff_target = str(meta.get("target", "")).strip()
    if eff_target != "sm_100f":
        raise ValueError(
            f"Refusing non-portable bundle target={eff_target!r} for Modal {gpus}; "
            "rebuild with `--precompile-only --target sm_100f`"
        )
    if mode != "gate1_opt" and int(meta.get("batch_size", -1)) != int(batch_size):
        raise ValueError(
            f"Bundle was precompiled for batch_size={meta.get('batch_size')}, "
            f"but --batch-size={batch_size} was requested; rebuild with `--precompile-only --batch-size {batch_size}`"
        )
    if mode in ("gate1_opt", "crossover_v3") and str(meta.get("mode", "legacy")) != mode:
        raise ValueError(
            f"Bundle was precompiled for mode={meta.get('mode')!r}, but --mode={mode!r} was requested; "
            f"rebuild with `--precompile-only --mode {mode}`"
        )

    pkg_stage_rel = str(meta.get("pkg_stage_rel", "pkg"))
    pkg_stage_dir = (bundle_dir / pkg_stage_rel).resolve()
    if not pkg_stage_dir.is_relative_to(bundle_dir.resolve()) or not (pkg_stage_dir / "sleek").is_dir():
        raise FileNotFoundError(f"Staged sleek package dir not found: {pkg_stage_dir}")
    tar_path = bundle_dir / str(meta["kernel_cache"]["tarball_rel"])
    if not tar_path.is_file():
        raise FileNotFoundError(f"Precompiled kernel cache tarball missing: {tar_path}")

    git_sha = _current_git_sha(SLEEK_REPO)
    dsl_ver = str(meta.get("dsl_version", "4.9.0"))

    # One shared portable sm_100f Modal image reused verbatim by BOTH B200 and B300!
    img = (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.14")
        .pip_install("numpy>=2.0,<3")
        .add_local_dir(str(pkg_stage_dir), "/opt/sleek_pkg", copy=True)
        .add_local_dir(
            str(bundle_dir),
            "/opt/r104_bundle",
            copy=True,
            ignore=[
                pkg_stage_rel,
                f"{pkg_stage_rel}/**",
                "ptx_cache",
                "ptx_cache/**",
                "sleek_home",
                "sleek_home/**",
            ],
        )
        .env(
            {
                "PYTHONPATH": "/opt/sleek_pkg:/opt/r104_bundle/exps/looped-hnet-smol",
                "SLEEK_DSL_BLOCK": "torch",
                "SLEEK_PTX_OFFLINE": "1",
                "SLEEK_AOT_OFFLINE": "1",
                "SLEEK_PRECOMPILED_ONLY": "1",
                "SLEEK_PRECOMPILED_DSL_VERSION": dsl_ver,
                "SLEEK_TARGET": eff_target,
            }
        )
    )

    run_spent = 0.0
    results_by_gpu: dict[str, dict[str, Any]] = {}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for gpu in gpus:
        rate = PRICES_USD_PER_S[gpu]
        remaining_usd = max_usd - run_spent
        if mode == "gate1_opt":
            gpu_ceiling_s = 180
        elif mode == "crossover_v3":
            gpu_ceiling_s = 900
        else:
            gpu_ceiling_s = 540 if gpu == "B200" else 90
        eff_timeout = min(gpu_ceiling_s, int(remaining_usd / rate) - 10)
        if eff_timeout < 35:
            raise RuntimeError(
                f"Budget guard tripped before {gpu}: spent=${run_spent:.4f}, "
                f"remaining=${remaining_usd:.4f}, max=${max_usd:.2f} (eff_timeout={eff_timeout}s < 35s)"
            )

        app_tag = (
            f"r109-{mode.replace('_', '-')}"
            if mode in ("gate1_opt", "crossover_v3")
            else ("r107-v2" if v2_crossover else "r104")
        )
        app = modal.App(f"sleek-{app_tag}-looped-hnet-smol-{gpu.lower()}")

        if gpu == "B200" and mode == "gate1_opt":

            @app.function(
                gpu="B200",
                image=img,
                timeout=eff_timeout,
                scaledown_window=2,
                max_containers=1,
                serialized=True,
            )
            def _remote_run(
                _seed: int = seed,
                _dm: str = v3_depth_mode,
                _ov_json: str = json.dumps(dict(v3_overrides or {})),
            ) -> dict[str, Any]:
                import json as _json
                import sys as _sys
                from pathlib import Path as _P

                _sys.path.insert(0, "/opt/r104_bundle/exps/looped-hnet-smol")
                import run_modal as _drv

                return _drv.run_worker_b200_gate1_opt(
                    _P("/opt/r104_bundle"),
                    seed=_seed,
                    v3_depth_mode=_dm,
                    v3_overrides=_json.loads(_ov_json),
                )

        elif gpu == "B200" and mode == "crossover_v3":

            @app.function(
                gpu="B200",
                image=img,
                timeout=eff_timeout,
                scaledown_window=2,
                max_containers=1,
                serialized=True,
            )
            def _remote_run(
                _bs: int = batch_size,
                _tb: int = target_bytes,
                _seed: int = seed,
                _dm: str = v3_depth_mode,
                _ov_json: str = json.dumps(dict(v3_overrides or {})),
                _mc: float = v3_mcap_ratio,
                _pdl: bool = enable_pdl,
                _ag: str = act_grad_dtype,
                _l2: bool = pin_core_l2,
            ) -> dict[str, Any]:
                import json as _json
                import sys as _sys
                from pathlib import Path as _P

                _sys.path.insert(0, "/opt/r104_bundle/exps/looped-hnet-smol")
                import run_modal as _drv

                return _drv.run_worker_b200_crossover_v3(
                    _P("/opt/r104_bundle"),
                    batch_size=_bs,
                    target_bytes=_tb,
                    seed=_seed,
                    v3_depth_mode=_dm,
                    v3_overrides=_json.loads(_ov_json),
                    v3_mcap_ratio=_mc,
                    enable_pdl=_pdl,
                    act_grad_dtype=_ag,
                    pin_core_l2=_l2,
                )

        elif gpu == "B200":

            @app.function(
                gpu="B200",
                image=img,
                timeout=eff_timeout,
                scaledown_window=2,
                max_containers=1,
                serialized=True,
            )
            def _remote_run(
                _steps: int = steps,
                _bs: int = batch_size,
                _seed: int = seed,
                _v2: bool = v2_crossover,
                _rec: dict[str, Any] | None = dict(v2_recipe) if v2_recipe else None,
            ) -> dict[str, Any]:
                import sys as _sys
                from pathlib import Path as _P

                _sys.path.insert(0, "/opt/r104_bundle/exps/looped-hnet-smol")
                import run_modal as _drv

                return _drv.run_worker_b200(
                    _P("/opt/r104_bundle"),
                    steps=_steps,
                    batch_size=_bs,
                    seed=_seed,
                    v2_crossover=_v2,
                    v2_recipe=_rec,
                )

        else:

            @app.function(
                gpu="B300",
                image=img,
                timeout=eff_timeout,
                scaledown_window=2,
                max_containers=1,
                serialized=True,
            )
            def _remote_run(_bs: int = batch_size, _seed: int = seed) -> dict[str, Any]:
                import sys as _sys
                from pathlib import Path as _P

                _sys.path.insert(0, "/opt/r104_bundle/exps/looped-hnet-smol")
                import run_modal as _drv

                return _drv.run_worker_b300(_P("/opt/r104_bundle"), batch_size=_bs, seed=_seed)

        t0 = time.perf_counter()
        status = "failed"
        res: dict[str, Any] | None = None
        try:
            with app.run():
                res = _remote_run.remote()
            status = "ok"
        finally:
            wall_s = time.perf_counter() - t0
            worker_s = float(res.get("worker_elapsed_s", 0.0)) if res else 0.0
            cost = round(wall_s * rate, 4)
            cum: float | None = None
            if record_ledger:
                if mode == "gate1_opt":
                    ledger_tag = f"R109-{gpu.lower()}:looped-hnet-gate1-opt-{eff_target}"
                elif mode == "crossover_v3":
                    ledger_tag = f"R109-{gpu.lower()}:looped-hnet-v3-crossover-{eff_target}"
                elif v2_crossover:
                    ledger_tag = f"R107-{gpu.lower()}:looped-hnet-v2-crossover-{eff_target}"
                else:
                    ledger_tag = f"R104-{gpu.lower()}:looped-hnet-smol-{eff_target}"
                cost, cum = _append_ledger(
                    LEDGER_PATH,
                    tag=ledger_tag,
                    gpu=gpu,
                    git_sha=git_sha,
                    wall_s=wall_s,
                    rate=rate,
                    status=status,
                )
            run_spent += cost
            cum_s = f", ledger_cum=${cum:.4f}" if cum is not None else " (ledger skipped)"
            print(
                f"[MODAL {gpu}] modal_wall_s={wall_s:.2f}s worker_elapsed_s={worker_s:.2f}s "
                f"usd_per_s=${rate:.4f} modal_est_usd=${cost:.4f} "
                f"(run=${run_spent:.4f}/${max_usd:.2f}{cum_s})",
                flush=True,
            )

        if res is not None:
            res["git_sha_sleek"] = git_sha
            res["git_sha_experiments"] = _current_git_sha(EXP_ROOT)
            res["modal_wall_s"] = round(wall_s, 2)
            res["usd_per_s"] = rate
            res["modal_est_usd"] = cost
            results_by_gpu[gpu] = res
            if mode == "gate1_opt":
                out_name = f"modal_{gpu.lower()}_r109_gate1_opt.json"
            elif mode == "crossover_v3":
                out_name = f"modal_{gpu.lower()}_r109_v3_crossover.json"
            elif v2_crossover:
                out_name = f"modal_{gpu.lower()}_r107_v2.json"
            else:
                out_name = f"modal_{gpu.lower()}_r104.json"
            out_path = RESULTS_DIR / out_name
            out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {gpu} receipt -> {out_path}", flush=True)

    if mode in ("gate1_opt", "crossover_v3") or v2_crossover:
        return {"mode": mode, "results_by_gpu": results_by_gpu, "run_spent_usd": round(run_spent, 4)}

    # Automatic 2-way / 3-way SHA-256 parity check
    parity = verify_cross_card_decode_parity(
        b200_data=results_by_gpu.get("B200"),
        b300_data=results_by_gpu.get("B300"),
        rtx_path=RTX_DECODE_2D_RECEIPT,
        strict=True,
    )
    if parity["way_count"] >= 2:
        print(
            f"[{parity['way_count']}-WAY DECODE 2D SHA-256 PARITY] "
            f"cards={parity['cards_present']} | all_match={parity['all_match']} | "
            f"cases={parity['common_cases_checked']} | "
            f"summary_sha256={next(iter(parity['summary_sha256_by_card'].values()))}",
            flush=True,
        )
        # Attach cross-card parity receipt into saved JSON(s) from this run
        for gpu, res in results_by_gpu.items():
            res["cross_card_decode_parity"] = parity
            out_path = RESULTS_DIR / f"modal_{gpu.lower()}_r104.json"
            out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    return {"results_by_gpu": results_by_gpu, "cross_card_parity": parity, "run_spent_usd": round(run_spent, 4)}


# ---------------------------------------------------------------------------
# CPU-Only Dry-Run Validator ($0.00 Modal Spend)
# ---------------------------------------------------------------------------


def _run_dry_run_v3(
    *,
    mode: str,
    gpus: list[str],
    bundle_dir: Path,
    max_usd: float,
    batch_size: int,
    corpora_dir: Path,
    train_slice_bytes: int,
    val_slice_bytes: int,
    target: str,
    v3_depth_mode: str,
    v3_overrides: Mapping[str, Any] | None,
    v3_mcap_ratio: float,
    target_bytes: int,
    enable_pdl: bool,
    act_grad_dtype: str,
    pin_core_l2: bool,
) -> dict[str, Any]:
    """$0.00 CPU validator for Round 109 v3 ``--mode gate1_opt`` and ``--mode crossover_v3``."""
    _assert_zero_torch(f"run_dry_run_v3({mode}) start")
    import decode_2d
    import model as mdl_mod
    import sleek.ptx as ptx_rt
    import sleek_ptx as sleek_ptx_mod
    from sleek import dsl

    if target != "sm_100f":
        raise ValueError(f"Dry-run expected portable sm_100f target, got {target!r}")
    if max_usd <= 0.0 or max_usd > HARD_MAX_USD_CEILING:
        raise ValueError(f"--max-usd ${max_usd:.2f} outside allowed (0, ${HARD_MAX_USD_CEILING:.2f}]")

    # Validate v3 configs, strict causality, Blackwell alignment, param_specs, L2 plan & actual FLOPs
    variant_rows: list[dict[str, Any]] = []
    if mode == "gate1_opt":
        check_specs = [
            ("looped_hnet1_v3_base", "looped_hnet1_smol_v3", 4, 1.5, False),
            ("looped_hnet1_v3_mcap125_bs4", "looped_hnet1_smol_v3", 4, 1.25, False),
            ("looped_hnet1_v3_mcap125_bs16", "looped_hnet1_smol_v3", 16, 1.25, False),
            ("looped_hnet1_v3_mxfp8_bs16", "looped_hnet1_smol_v3", 16, 1.25, True),
            ("bpe_smol_v16384_bs16", "bpe_smol", 16, 1.25, False),
        ]
        # Verify CLC GEMM plan & MXFP8 plans on sm_100f (CPU-only, $0.00!)
        gemm_prog = _make_gate1_bf16_gemm_program()
        p_stat = dsl.make_plan(gemm_prog)
        p_clc = dsl.make_plan(gemm_prog, {"tcgen05.tile_schedule": "clc"})
        assert p_clc.get("tcgen05.tile_schedule") == "clc"
        hr_mb = mdl_mod.load_hnet_repro_modules()["mamba2_block"]
        mxfp8_progs = hr_mb.mxfp8_linear_programs()
        for prog in mxfp8_progs.values():
            assert dsl.make_plan(prog) is not None
        clc_check = {
            "static_tile_schedule": str(p_stat.get("tile_schedule")),
            "clc_tile_schedule": str(p_clc.get("tcgen05.tile_schedule")),
            "mxfp8_programs_planned": sorted(mxfp8_progs.keys()),
            "batch_sizes": list(GATE1_OPT_BATCH_SIZES),
        }
        eff_train_b = min(int(train_slice_bytes), 4 * 1024 * 1024)
        eff_val_b = min(int(val_slice_bytes), 256 * 1024)
        eff_dom_b = 128 * 1024
        eff_enw_b = 128 * 1024
        est_wall_range = [75.0, 115.0]
        receipt_target = str(RESULTS_DIR / "modal_b200_r109_gate1_opt.json")
        planned_steps_byte = 50
        planned_steps_bpe = 50
    else:
        planned_steps_byte = max(1, round(float(target_bytes) / float(int(batch_size) * 2048)))
        planned_steps_bpe = max(
            1,
            round(float(target_bytes) / float(int(batch_size) * B200_V3_BPE_SEQ_LEN * BPE_V16384_MIXED_BPT)),
        )
        check_specs = [
            ("bpe_smol", "bpe_smol", batch_size, v3_mcap_ratio, False),
            ("hnet1_smol", "hnet1_smol", batch_size, v3_mcap_ratio, False),
            ("looped_hnet1_smol_v3", "looped_hnet1_smol_v3", batch_size, v3_mcap_ratio, False),
        ]
        clc_check = None
        eff_train_b = max(int(target_bytes) + 8_000_000, int(train_slice_bytes))
        eff_val_b = max(B200_V3_EVAL_BYTES, int(val_slice_bytes))
        eff_dom_b = B200_V3_EVAL_BYTES
        eff_enw_b = B200_V3_EVAL_BYTES
        est_wall_range = [650.0, 860.0]
        receipt_target = str(RESULTS_DIR / "modal_b200_r109_v3_crossover.json")

    for lbl, var_name, bs_i, mc_r, use_mx in check_specs:
        st_n = planned_steps_bpe if var_name == "bpe_smol" else planned_steps_byte
        c = _build_b200_v3_config(
            var_name,
            batch_size=bs_i,
            steps=st_n,
            v3_depth_mode=v3_depth_mode,
            v3_overrides=v3_overrides,
            m_cap_ratio=mc_r,
            use_mxfp8_byte_proj=use_mx,
        )
        m = mdl_mod.LoopedHNetSmolModel(c)
        actual_p = sum(math.prod(sh) for sh, _ in m.param_specs(dtype="bfloat16").values())
        assert actual_p == c.parameter_count(), f"{lbl}: param_specs {actual_p} != {c.parameter_count()}"
        l2_plan = decode_2d.plan_training_core_l2_residency(c, dtype="bfloat16")
        fb = c.flops_per_byte()
        afb = c.actual_gpu_flops_per_byte()
        variant_rows.append(
            {
                "label": lbl,
                "variant": var_name,
                "batch_size": int(bs_i),
                "steps": int(st_n),
                "vocab_size": int(c.vocab_size),
                "seq_len": int(c.seq_len),
                "main_seq_len": int(c.main_seq_len),
                "depth_mode": c.depth_mode,
                "peak_lr": float(c.peak_lr),
                "unique_params": c.parameter_count(),
                "unique_params_m": round(c.parameter_count() / 1e6, 3),
                "theoretical_mflops_per_byte": round(float(fb["mflops_per_byte"]), 3),
                "actual_gpu_mflops_per_byte": round(float(afb["mflops_per_byte"]), 3),
                "padding_overhead_ratio": round(float(afb["padding_overhead_ratio"]), 3),
                "fits_b200_l2": bool(l2_plan["per_device"]["b200"]["fits_entire_core_in_l2"]),
                "core_l2_mib": float(l2_plan["arena_mib"]),
                "strictly_causal": True,
            }
        )

    # Validate corpora slice plan on r109_corpora_300m
    corpora_plan = _inspect_slice_plan(
        corpora_dir,
        train_slice_bytes=eff_train_b,
        val_slice_bytes=eff_val_b,
        domain_val_slice_bytes=eff_dom_b,
        enwik8_val_slice_bytes=eff_enw_b,
        tokenizer_file=BPE_V16384_FILE,
    )
    corpora_bytes = sum(int(x["slice_bytes"]) for x in corpora_plan)

    exps_bytes = 0
    exps_count = 0
    for dirname, filenames in _STAGED_EXP_FILES.items():
        for fn in filenames:
            fp = EXP_ROOT / dirname / fn
            if not fp.is_file():
                raise FileNotFoundError(f"Missing bundle source: {fp}")
            exps_bytes += fp.stat().st_size
            exps_count += 1

    sleek_pkg_bytes = _dir_size_bytes(Path(ptx_rt.__file__).resolve().parent, ignore_names=("__pycache__", "_dev"))
    sleek_ptx_bytes = _dir_size_bytes(Path(sleek_ptx_mod.__file__).resolve().parent)
    native_so_p = _find_sleek_native_so()
    rt_so_p = _find_cutlass_runtime_lib()
    ledger_cum = _read_ledger_cumulative(LEDGER_PATH)
    rate = PRICES_USD_PER_S["B200"]
    est_usd = [round(est_wall_range[0] * rate, 4), round(est_wall_range[1] * rate, 4)]

    _assert_zero_torch(f"run_dry_run_v3({mode}) end")
    report: dict[str, Any] = {
        "mode": mode,
        "dry_run": True,
        "modal_spend_usd": 0.0,
        "target": target,
        "gpus": gpus,
        "max_usd": round(float(max_usd), 2),
        "batch_size": int(batch_size),
        "target_bytes": int(target_bytes),
        "planned_byte_steps": int(planned_steps_byte),
        "planned_bpe_steps": int(planned_steps_bpe),
        "v3_config": {
            "depth_mode": v3_depth_mode,
            "overrides": dict(v3_overrides or {}),
            "m_cap_ratio": float(v3_mcap_ratio),
            "enable_pdl": bool(enable_pdl),
            "act_grad_dtype": str(act_grad_dtype),
            "pin_core_l2": bool(pin_core_l2),
            "r_test_values": list(B200_V3_R_TEST_VALUES),
        },
        "torch_imported": "torch" in sys.modules,
        "sleek_dsl_block": os.environ.get("SLEEK_DSL_BLOCK", ""),
        "variants": variant_rows,
        "clc_and_mxfp8_plan": clc_check,
        "receipt_target": receipt_target,
        "bundle_manifest": {
            "bundle_dir": str(bundle_dir),
            "corpora_dir": str(corpora_dir),
            "tokenizer_file": BPE_V16384_FILE,
            "exps_files_count": exps_count,
            "exps_kib": round(exps_bytes / 1024.0, 1),
            "sleek_pkg_mib": round((sleek_pkg_bytes + sleek_ptx_bytes) / float(1 << 20), 2),
            "native_so": native_so_p.name,
            "libcute_dsl_runtime_mib": round(rt_so_p.stat().st_size / float(1 << 20), 2),
            "corpora_slices": corpora_plan,
            "corpora_total_mib": round(corpora_bytes / float(1 << 20), 2),
        },
        "cost_estimate": {
            "gpu": "B200",
            "rate_usd_per_s": rate,
            "est_wall_s_range": est_wall_range,
            "est_usd_range": est_usd,
            "ledger_cumulative_usd": round(ledger_cum, 4),
            "ledger_budget_cap_usd": LEDGER_BUDGET_CAP_USD,
            "ledger_headroom_usd": round(LEDGER_BUDGET_CAP_USD - ledger_cum, 4),
        },
    }

    print("=" * 78)
    print(f"Round 109 v3 — Modal B200 Air-Gapped Runner (--mode {mode} --dry-run | $0.00)")
    print("=" * 78)
    print(
        f"Target       : {target} | GPUs={gpus} | --max-usd=${max_usd:.2f} | "
        f"depth={v3_depth_mode} | pdl={enable_pdl} | ag_dt={act_grad_dtype} | l2={pin_core_l2}\n"
        f"Corpora      : {corpora_dir} ({BPE_V16384_FILE}, {report['bundle_manifest']['corpora_total_mib']} MiB staged)\n"
        f"Receipt      : {receipt_target}\n"
        f"Zero-PyTorch : torch_imported={report['torch_imported']} | SLEEK_DSL_BLOCK={report['sleek_dsl_block']!r}"
    )
    print(f"\nVariants ({len(variant_rows)} strictly causal, Blackwell-aligned):")
    print(f"  {'Label':<30s} {'BS':>3s} {'Steps':>5s} {'Params':>7s} {'Theo':>7s} {'ActGPU':>7s} {'L2MiB':>6s}")
    for row in variant_rows:
        print(
            f"  {row['label']:<30s} {row['batch_size']:3d} {row['steps']:5d} {row['unique_params_m']:6.2f}M "
            f"{row['theoretical_mflops_per_byte']:7.2f} {row['actual_gpu_mflops_per_byte']:7.2f} {row['core_l2_mib']:6.2f}"
        )
    if clc_check is not None:
        print(
            f"\nCLC + MXFP8 Plan: static={clc_check['static_tile_schedule']} vs "
            f"clc={clc_check['clc_tile_schedule']} | MXFP8={clc_check['mxfp8_programs_planned']}"
        )
    print(
        f"\nEst. Cost    : ${est_usd[0]:.4f}-${est_usd[1]:.4f} (~{est_wall_range[0]:.0f}-{est_wall_range[1]:.0f}s @ ${rate:.4f}/s) | "
        f"Ledger cum=${ledger_cum:.4f}/${LEDGER_BUDGET_CAP_USD:.4f}"
    )
    print(f"DRY-RUN PASS ({mode}): $0.00 Modal spend.")
    return report


def run_dry_run(
    *,
    gpus: list[str],
    bundle_dir: Path,
    max_usd: float,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    corpora_dir: Path = DEFAULT_CORPORA_DIR,
    train_slice_bytes: int = DEFAULT_TRAIN_SLICE_BYTES,
    val_slice_bytes: int = DEFAULT_VAL_SLICE_BYTES,
    target: str = DEFAULT_TARGET,
    mode: str = "legacy",
    v3_depth_mode: str = "causal_pchunk_depth",
    v3_overrides: Mapping[str, Any] | None = None,
    v3_mcap_ratio: float = 1.25,
    target_bytes: int = B200_V3_TARGET_BYTES,
    enable_pdl: bool = True,
    act_grad_dtype: str = "bfloat16",
    pin_core_l2: bool = True,
) -> dict[str, Any]:
    """Validate CLI, Iso-FLOP configs, bundle manifest, precompile plan & cost estimate ($0.00 spend)."""
    if mode in ("gate1_opt", "crossover_v3"):
        return _run_dry_run_v3(
            mode=mode,
            gpus=gpus,
            bundle_dir=bundle_dir,
            max_usd=max_usd,
            batch_size=batch_size,
            corpora_dir=corpora_dir,
            train_slice_bytes=train_slice_bytes,
            val_slice_bytes=val_slice_bytes,
            target=target,
            v3_depth_mode=v3_depth_mode,
            v3_overrides=v3_overrides,
            v3_mcap_ratio=v3_mcap_ratio,
            target_bytes=target_bytes,
            enable_pdl=enable_pdl,
            act_grad_dtype=act_grad_dtype,
            pin_core_l2=pin_core_l2,
        )
    _assert_zero_torch("run_dry_run start")
    import config as cfg_mod
    import decode_2d
    import model as mdl_mod

    # 1. Verify air-gap / zero-PyTorch invariants & target portability
    if target != "sm_100f":
        raise ValueError(f"Dry-run expected portable sm_100f target for Modal B200/B300, got {target!r}")
    if max_usd <= 0.0 or max_usd > HARD_MAX_USD_CEILING:
        raise ValueError(f"--max-usd ${max_usd:.2f} outside allowed (0, ${HARD_MAX_USD_CEILING:.2f}]")

    # 2. Validate all b200_60m Iso-FLOP presets (+ entropy_coupled arm) & alignment
    iso_table = [
        row
        for row in cfg_mod.build_iso_budget_table("b200_60m", budget="iso_flop")
        if row["variant"] in B200_ISO_FLOP_VARIANTS
    ]
    assert len(iso_table) == len([v for v in B200_ISO_FLOP_VARIANTS if not v.endswith("_ec")])
    for row in iso_table:
        assert row["blackwell_aligned"], f"Unaligned preset: {row}"
    mflops_vals = [float(r["mflops_per_byte"]) for r in iso_table]
    max_delta_vs_bpe_pct = round(max(abs(float(r["flops_delta_pct"])) for r in iso_table), 2)
    spread_pct = round(100.0 * (max(mflops_vals) - min(mflops_vals)) / min(mflops_vals), 3)
    assert max_delta_vs_bpe_pct <= 2.0 and spread_pct <= 2.5, (
        f"Iso-FLOP spread too large: delta={max_delta_vs_bpe_pct}%, spread={spread_pct}%"
    )

    # Validate b200_60m variant overrides & parameter-spec exactness on CPU
    for variant in B200_ISO_FLOP_VARIANTS:
        c = _build_b200_variant_config(variant, batch_size=batch_size, steps=steps)
        m = mdl_mod.LoopedHNetSmolModel(c)
        actual_p = sum(math.prod(sh) for sh, _ in m.param_specs(dtype="bfloat16").values())
        assert actual_p == c.parameter_count(), f"{variant}: param_specs {actual_p} != {c.parameter_count()}"

    # Validate decode_2d flat depth-1 plan on CPU (zero GPU touched!)
    decode_plans: dict[str, dict[str, Any]] = {}
    for st_n, fn in ((1, decode_2d.decode2d_1stage_gpu), (2, decode_2d.decode2d_2stage_gpu)):
        d_cfg = fn(r_max=max(_DECODE_2D_R_VALUES), max_seq_len=_DECODE_2D_SEQ_LEN)
        d_plan = decode_2d.plan_decode_2d_graph(d_cfg)
        assert d_plan.max_conditional_depth == 1
        decode_plans[f"stage{st_n}"] = {
            "num_graph_stages": len(d_plan.stages),
            "max_conditional_depth": int(d_plan.max_conditional_depth),
        }

    # 3. Validate experiment sources, sleek package, and libcute_dsl_runtime.so
    exps_bytes = 0
    exps_count = 0
    for dirname, filenames in _STAGED_EXP_FILES.items():
        for fn in filenames:
            fp = EXP_ROOT / dirname / fn
            if not fp.is_file():
                raise FileNotFoundError(f"Missing bundle source: {fp}")
            exps_bytes += fp.stat().st_size
            exps_count += 1

    import sleek.ptx as ptx_rt
    import sleek_ptx as sleek_ptx_mod

    sleek_pkg_bytes = _dir_size_bytes(Path(ptx_rt.__file__).resolve().parent, ignore_names=("__pycache__", "_dev"))
    sleek_ptx_bytes = _dir_size_bytes(Path(sleek_ptx_mod.__file__).resolve().parent)
    native_so_p = _find_sleek_native_so()
    rt_so_p = _find_cutlass_runtime_lib()
    rt_so_bytes = rt_so_p.stat().st_size

    # 4. Validate compact real-byte corpora slice plan
    corpora_plan = _inspect_slice_plan(
        corpora_dir,
        train_slice_bytes=train_slice_bytes,
        val_slice_bytes=val_slice_bytes,
    )
    corpora_bytes = sum(int(x["slice_bytes"]) for x in corpora_plan)

    # 5. Inspect existing bundle if already precompiled, else summarize planned precompile count
    bundle_meta_p = bundle_dir / "bundle_meta.json"
    bundle_built = bundle_meta_p.is_file()
    existing_bundle_summary: dict[str, Any] | None = None
    if bundle_built:
        bm = json.loads(bundle_meta_p.read_text(encoding="utf-8"))
        existing_bundle_summary = {
            "target": bm.get("target"),
            "batch_size": bm.get("batch_size"),
            "cubin_files": bm.get("kernel_cache", {}).get("cubin_files"),
            "aot_so_files": bm.get("kernel_cache", {}).get("aot_so_files"),
            "kernel_cache_gzip_mib": round(bm.get("kernel_cache", {}).get("gzip_bytes", 0) / (1 << 20), 2),
            "estimated_upload_mib": round(bm.get("estimated_upload_bytes", 0) / (1 << 20), 2),
        }

    # 6. Read-only ledger check & per-container cost estimate
    ledger_cum = _read_ledger_cumulative(LEDGER_PATH)
    est_containers: dict[str, dict[str, Any]] = {}
    est_lo_total = 0.0
    est_hi_total = 0.0
    for gpu in gpus:
        rate = PRICES_USD_PER_S[gpu]
        if gpu == "B200":
            lo_s, hi_s = 240.0, 360.0  # ~4-6 min target for 5-variant b200_60m + decode_2d
            timeout_s = min(540, int(max_usd / rate) - 10)
        else:
            lo_s, hi_s = 20.0, 30.0  # ~20-30 s target for decode_2d + smoke on B300
            timeout_s = min(90, int(max_usd / rate) - 10)
        lo_usd = round(lo_s * rate, 4)
        hi_usd = round(hi_s * rate, 4)
        est_lo_total += lo_usd
        est_hi_total += hi_usd
        est_containers[gpu] = {
            "rate_usd_per_s": rate,
            "est_wall_s_range": [lo_s, hi_s],
            "est_usd_range": [lo_usd, hi_usd],
            "default_max_usd": DEFAULT_MAX_USD_BY_GPU[gpu],
            "timeout_s_at_max_usd": timeout_s,
        }

    # 7. Check existing RTX 5070 Ti receipt readiness for 3-way parity
    rtx_ready = RTX_DECODE_2D_RECEIPT.is_file()
    _assert_zero_torch("run_dry_run end")

    est_total_unpacked_mib = round(
        (exps_bytes + sleek_pkg_bytes + sleek_ptx_bytes + rt_so_bytes + corpora_bytes) / (1 << 20), 2
    )
    report: dict[str, Any] = {
        "mode": "dry_run",
        "modal_spend_usd": 0.0,
        "target": target,
        "gpus": gpus,
        "max_usd": round(float(max_usd), 2),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "bytes_per_model_byte_variants": int(steps) * int(batch_size) * 2048,
        "torch_imported": "torch" in sys.modules,
        "sleek_dsl_block": os.environ.get("SLEEK_DSL_BLOCK", ""),
        "iso_flop_spread_pct": spread_pct,
        "b200_60m_variants": iso_table,
        "decode_2d_plans": decode_plans,
        "bundle_manifest": {
            "bundle_dir": str(bundle_dir),
            "bundle_already_built": bundle_built,
            "existing_bundle": existing_bundle_summary,
            "exps_files_count": exps_count,
            "exps_bytes": exps_bytes,
            "exps_kib": round(exps_bytes / 1024.0, 1),
            "sleek_pkg_mib": round((sleek_pkg_bytes + sleek_ptx_bytes) / (1 << 20), 2),
            "native_so": native_so_p.name,
            "libcute_dsl_runtime_mib": round(rt_so_bytes / (1 << 20), 2),
            "corpora_slices": corpora_plan,
            "corpora_total_mib": round(corpora_bytes / (1 << 20), 2),
            "base_bundle_without_cache_mib": est_total_unpacked_mib,
        },
        "precompile_plan": {
            "target": target,
            "pure_ptx_groups": [
                "decode_2d (15 d2_* + causal_conv1d_step + ssd_step p32/p64 + gated_ema_step)",
                "hnet-repro (26 base + BF16/FP32 bwd matrix + prefix_chunk_indices + 4 GPU doc BlockMask + GQA fold)",
                "looped-hnet-smol/model.py (all r104_* custom_vjp helpers, BF16 + FP32)",
            ],
            "attention_variant": "hnet_dyn_doc_d128_c (head_dim=128, causal=True, block_mask=True, doc_mask=True, fwd + 3-kernel bwd)",
            "autograd_step_and_adamw_variants": list(B200_ISO_FLOP_VARIANTS),
            "spill_guard": "allow_spill=False, lint=True (0 B stack)",
        },
        "cost_estimate": {
            "containers": est_containers,
            "total_est_usd_range": [round(est_lo_total, 4), round(est_hi_total, 4)],
            "ledger_path": str(LEDGER_PATH),
            "ledger_cumulative_usd": round(ledger_cum, 4),
            "ledger_budget_cap_usd": LEDGER_BUDGET_CAP_USD,
            "ledger_headroom_usd": round(LEDGER_BUDGET_CAP_USD - ledger_cum, 4),
        },
        "rtx_5070ti_receipt_present": rtx_ready,
    }

    print("=" * 78)
    print("Round 104 Phase 3 — Modal B200 & B300 Air-Gapped Runner (--dry-run | $0.00)")
    print("=" * 78)
    print(
        f"Target         : {target} (portable across B200 sm_100 & B300 sm_103, ZERO remote recompile)\n"
        f"GPUs           : {gpus} | --max-usd=${max_usd:.2f} | steps={steps} | BS={batch_size} "
        f"({int(steps) * int(batch_size) * 2048 / 1e6:.2f}M real bytes/model)\n"
        f"Zero-PyTorch   : torch_imported={report['torch_imported']} | SLEEK_DSL_BLOCK={report['sleek_dsl_block']!r}\n"
        f"Bundle Plan    : exps={report['bundle_manifest']['exps_kib']} KiB ({exps_count} .py files) | "
        f"corpora={report['bundle_manifest']['corpora_total_mib']} MiB (real FineWeb+Code+enwik8) | "
        f"sleek={report['bundle_manifest']['sleek_pkg_mib']} MiB | "
        f"libcute_rt={report['bundle_manifest']['libcute_dsl_runtime_mib']} MiB | "
        f"prebuilt={bundle_built}"
    )
    print(
        f"\nPart A — b200_60m {len(B200_ISO_FLOP_VARIANTS)}-Variant Iso-FLOP Matrix "
        f"(max |delta vs bpe_smol| = {max_delta_vs_bpe_pct:.2f}% <= 0.50%, "
        f"range {min(mflops_vals):.2f}-{max(mflops_vals):.2f} MFLOP/B):"
    )
    print(f"  {'Variant':<20s} {'Params':>8s} {'Delta':>7s} {'Eff L':>5s} {'Seq':>5s} {'MFLOP/B':>8s}")
    for row in iso_table:
        print(
            f"  {row['variant']:<20s} {row['unique_params_m']:7.2f}M {row['param_delta_pct']:+6.1f}% "
            f"{row['effective_transformer_depth']:5d} {row['seq_len']:5d} {row['mflops_per_byte']:8.3f}"
        )
    print("\nPart B — Flat Depth-1 IF + Gated WHILE 2-D Decode Plans:")
    for k, v in decode_plans.items():
        print(f"  {k}: {v['num_graph_stages']} flat stages, max_conditional_depth={v['max_conditional_depth']}")
    print("\nReal Corpora Slice Plan (Exact Document Boundaries):")
    for item in corpora_plan:
        dom_s = f" | domains={item['domain_shares']}" if item.get("domain_shares") else ""
        print(
            f"  {item['corpus']:<14s} {item['split']:<6s}: {item['slice_bytes'] / 1024:7.1f} KiB "
            f"({item['slice_docs']} docs){dom_s}"
        )
    print("\nModal Cost Estimate & Ledger Headroom:")
    for gpu, est in est_containers.items():
        print(
            f"  {gpu:<4s}: ~{est['est_wall_s_range'][0]:.0f}-{est['est_wall_s_range'][1]:.0f}s @ "
            f"${est['rate_usd_per_s']:.4f}/s => ${est['est_usd_range'][0]:.4f}-${est['est_usd_range'][1]:.4f} "
            f"(default cap ${est['default_max_usd']:.2f}, timeout={est['timeout_s_at_max_usd']}s)"
        )
    print(
        f"  Total est.   : ${est_lo_total:.4f}-${est_hi_total:.4f} | "
        f"Ledger cum=${ledger_cum:.4f} / ${LEDGER_BUDGET_CAP_USD:.4f} "
        f"(headroom=${LEDGER_BUDGET_CAP_USD - ledger_cum:.4f})"
    )
    print(f"  3-Way Parity : RTX 5070 Ti receipt ({RTX_DECODE_2D_RECEIPT.name}) present={rtx_ready}")
    print("DRY-RUN PASS: $0.00 Modal spend.")
    return report


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Round 104 Phase 3: Air-gapped offline-precompiled sm_100f Modal B200 & B300 "
            "verification runner for Looped H-Net Smol."
        )
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate CLI, Iso-FLOP matrix, bundle manifest, precompile plan & cost estimate ($0.00 spend).",
    )
    mode.add_argument(
        "--precompile-only",
        action="store_true",
        help="Precompile ALL sm_100f cubins + AOT .so + real corpora slices locally on CPU ($0.00 spend).",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="Dispatch air-gapped paid Modal job(s) for --gpus using the precompiled sm_100f bundle.",
    )
    mode.add_argument(
        "--verify-parity",
        action="store_true",
        help="Verify 2-way / 3-way decode_2d SHA-256 parity across saved RTX 5070 Ti / B200 / B300 receipts.",
    )
    ap.add_argument(
        "--mode",
        type=str,
        choices=MODAL_MODES,
        default="legacy",
        help="Execution mode: legacy (R104/R107), gate1_opt (R109 B200 opt gate), or crossover_v3 (R109 200M-byte).",
    )
    ap.add_argument(
        "--gpus",
        nargs="+",
        default=None,
        help="Modal GPU(s) to target: b200, b300, or both (defaults to b200 for v3 modes, else b200 b300).",
    )
    ap.add_argument(
        "--target",
        type=str,
        default=DEFAULT_TARGET,
        help="Portable SM compile target (default: sm_100f).",
    )
    ap.add_argument(
        "--bundle",
        type=Path,
        default=DEFAULT_BUNDLE,
        help=f"Local precompiled bundle directory (default: {DEFAULT_BUNDLE}).",
    )
    ap.add_argument(
        "--corpora-dir",
        type=Path,
        default=None,
        help="Local corpora directory (defaults to r109_corpora_300m for v3 modes, else r104_corpora).",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help=f"Part A training steps per b200_60m variant on B200 (default: {DEFAULT_STEPS}).",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (defaults to 16 for crossover_v3, else 4).",
    )
    ap.add_argument(
        "--target-bytes",
        type=int,
        default=B200_V3_TARGET_BYTES,
        help=f"Exact training bytes per model for --mode crossover_v3 (default: {B200_V3_TARGET_BYTES}).",
    )
    ap.add_argument(
        "--v3-depth-mode",
        type=str,
        default="causal_pchunk_depth",
        help="Strictly causal v3 depth_mode for gate1_opt/crossover_v3 (default: causal_pchunk_depth).",
    )
    ap.add_argument(
        "--v3-overrides",
        type=str,
        default=None,
        help="Optional JSON dict of extra strictly causal v3 config overrides.",
    )
    ap.add_argument(
        "--v3-mcap-ratio",
        type=float,
        default=1.25,
        help="H-Net M_cap headroom multiplier for v3 modes (default: 1.25).",
    )
    ap.add_argument(
        "--enable-pdl",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Blackwell PDL graph edge upgrades in v3 modes (default: True).",
    )
    ap.add_argument(
        "--act-grad-dtype",
        type=str,
        choices=("float32", "bfloat16"),
        default="bfloat16",
        help="Activation gradient dtype in v3 modes (default: bfloat16).",
    )
    ap.add_argument(
        "--pin-core-l2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Blackwell L2 persistent window on looped core weights in v3 modes (default: True).",
    )
    ap.add_argument(
        "--train-slice-bytes",
        type=int,
        default=DEFAULT_TRAIN_SLICE_BYTES,
        help=f"Real-byte mixed_train slice size in bytes (default: {DEFAULT_TRAIN_SLICE_BYTES}).",
    )
    ap.add_argument(
        "--val-slice-bytes",
        type=int,
        default=DEFAULT_VAL_SLICE_BYTES,
        help=f"Real-byte mixed_val slice size in bytes (default: {DEFAULT_VAL_SLICE_BYTES}).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=104,
        help="Deterministic RNG seed for training & evaluation (default: 104).",
    )
    ap.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help=(
            "Hard USD budget cap (defaults to $1.25 for --gpus b200, $0.25 for --gpus b300, "
            "$1.50 for --gpus b200 b300; hard ceiling $2.00)."
        ),
    )
    ap.add_argument(
        "--record-ledger",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append exact spend row(s) to LEDGER_SM100.md on live --run (never on --dry-run).",
    )
    ap.add_argument(
        "--v2-crossover",
        action="store_true",
        help="Round 107 crossover-scale 4-variant b200_60m mode (saves modal_b200_r107_v2.json).",
    )
    ap.add_argument("--v2-depth-mode", type=str, default="entropy_coupled_v2")
    ap.add_argument("--v2-bptt-steps", type=int, default=0, help="0 = full BPTT, >0 = TBPTT k.")
    ap.add_argument("--v2-bypass-scale", type=float, default=1.0)
    ap.add_argument("--v2-reslr-scale", type=float, default=1.0)
    ap.add_argument("--v2-ratio-weight", type=float, default=0.03)
    ap.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write --dry-run or --verify-parity JSON report.",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    eff_mode = str(args.mode)
    raw_gpus = args.gpus if args.gpus is not None else (["b200"] if eff_mode in ("gate1_opt", "crossover_v3") else ["b200", "b300"])
    gpus = _normalize_gpus(raw_gpus)
    if args.max_usd is not None:
        eff_max_usd = float(args.max_usd)
    elif eff_mode in DEFAULT_MAX_USD_BY_MODE:
        eff_max_usd = float(DEFAULT_MAX_USD_BY_MODE[eff_mode])
    else:
        eff_max_usd = _default_max_usd_for_gpus(gpus)

    if args.corpora_dir is not None:
        eff_corpora_dir = Path(args.corpora_dir)
    elif eff_mode in ("gate1_opt", "crossover_v3"):
        eff_corpora_dir = DEFAULT_CORPORA_300M_DIR
    else:
        eff_corpora_dir = DEFAULT_CORPORA_DIR

    eff_batch_size = (
        int(args.batch_size)
        if args.batch_size is not None
        else (16 if eff_mode == "crossover_v3" else DEFAULT_BATCH_SIZE)
    )
    v3_ov: dict[str, Any] = {}
    if args.v3_overrides:
        parsed_ov = json.loads(str(args.v3_overrides))
        if not isinstance(parsed_ov, dict):
            raise ValueError("--v3-overrides must decode to a JSON object")
        v3_ov = parsed_ov

    v2_recipe = {
        "depth_mode": str(args.v2_depth_mode),
        "injection_mode": "none",
        "core_lr_scale": 2.0,
        "bptt_steps": None if int(args.v2_bptt_steps) <= 0 else int(args.v2_bptt_steps),
        "detach_prelude": True,
        "residual_bypass_scale": float(args.v2_bypass_scale),
        "residual_proj_lr_scale": float(args.v2_reslr_scale),
        "ratio_loss_weight": float(args.v2_ratio_weight),
    }

    if args.dry_run:
        rep = run_dry_run(
            gpus=gpus,
            bundle_dir=args.bundle,
            max_usd=eff_max_usd,
            steps=int(args.steps),
            batch_size=eff_batch_size,
            corpora_dir=eff_corpora_dir,
            train_slice_bytes=int(args.train_slice_bytes),
            val_slice_bytes=int(args.val_slice_bytes),
            target=str(args.target),
            mode=eff_mode,
            v3_depth_mode=str(args.v3_depth_mode),
            v3_overrides=v3_ov,
            v3_mcap_ratio=float(args.v3_mcap_ratio),
            target_bytes=int(args.target_bytes),
            enable_pdl=bool(args.enable_pdl),
            act_grad_dtype=str(args.act_grad_dtype),
            pin_core_l2=bool(args.pin_core_l2),
        )
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.precompile_only:
        build_bundle(
            args.bundle,
            target=str(args.target),
            batch_size=eff_batch_size,
            steps=int(args.steps),
            corpora_dir=eff_corpora_dir,
            train_slice_bytes=int(args.train_slice_bytes),
            val_slice_bytes=int(args.val_slice_bytes),
            v2_crossover=bool(args.v2_crossover),
            v2_recipe=v2_recipe,
            mode=eff_mode,
            v3_depth_mode=str(args.v3_depth_mode),
            v3_overrides=v3_ov,
            v3_mcap_ratio=float(args.v3_mcap_ratio),
            target_bytes=int(args.target_bytes),
            act_grad_dtype=str(args.act_grad_dtype),
            enable_pdl=bool(args.enable_pdl),
            pin_core_l2=bool(args.pin_core_l2),
        )
        return 0

    if args.verify_parity:
        rep = verify_cross_card_decode_parity(rtx_path=RTX_DECODE_2D_RECEIPT, strict=True)
        print(json.dumps(rep, indent=2))
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.run:
        dispatch_modal(
            gpus,
            args.bundle,
            max_usd=eff_max_usd,
            steps=int(args.steps),
            batch_size=eff_batch_size,
            seed=int(args.seed),
            record_ledger=bool(args.record_ledger),
            v2_crossover=bool(args.v2_crossover),
            v2_recipe=v2_recipe,
            mode=eff_mode,
            v3_depth_mode=str(args.v3_depth_mode),
            v3_overrides=v3_ov,
            v3_mcap_ratio=float(args.v3_mcap_ratio),
            target_bytes=int(args.target_bytes),
            enable_pdl=bool(args.enable_pdl),
            act_grad_dtype=str(args.act_grad_dtype),
            pin_core_l2=bool(args.pin_core_l2),
        )
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
