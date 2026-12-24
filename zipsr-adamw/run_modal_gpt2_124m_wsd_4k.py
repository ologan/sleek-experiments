#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Air-gapped Modal B200 & Local Dry-Run Runner for Matched GPT-2 124M 4,000-Step WSD Parity vs. ZipSR-AdamW.

Matches ``a2o-labs/zipsr-adamw/benchmarks/bench_gpt2_124m_wsd_4k.py`` protocol with 100% zero-PyTorch
Sleek execution (``SLEEK_DSL_BLOCK=torch``, ``SLEEK_PTX_OFFLINE=1``, ``SLEEK_AOT_OFFLINE=1``):
  - Vanilla GPT-2 124M (``12L/12H/768D``, ``vocab=50257`` padded to ``50304`` with ``valid_vocab=50257``,
    ``seq=1024``, fat ``c_attn [2304, 768]`` matching exact 148-tensor layout, pre-LN ``LayerNorm``,
    ``gelu_tanh``, learned ``wpe``, tied ``wte/lm_head``, ``seed=42``, ``0.02 / sqrt(24)`` on ``c_proj``),
  - WSD ``1-sqrt -> 0.0`` schedule: warmup ``1..200``, stable ``201..3400`` at ``6e-4``,
    decay ``3401..4000`` (``lr = 6e-4 * (1 - sqrt((s - 3400) / 600))``),
    ``524,288 tok/step``, ``betas=(0.9, 0.95)``, ``eps=1e-8``, ``wd=0.1`` (``ndim >= 2``), ``clip=1.0``,
  - ``ZipSRAdamW`` v4 (hardware ``cvt.rs.bf16x2.f32`` on ``sm_100a``, ``emb_state_fp32=True``,
    ``cautious_2d_only=True``, ``cautious_mode="per_tensor"``, ``allow_tail_kahan=True``),
  - Shared trunk (steps ``1..3400``, ``bf16_sr_noeco``) -> zero-pickle ``.npz`` checkpoint at step 3400 ->
    forks into two 600-step cooldown branches (0 seed confounding, saving 600 redundant steps vs separate C0/C1
    because ``HostPolyakEMA`` is a strictly read-only async DtoH observer):
      * ``C0_C1`` (steps ``3401..4000``, ``bf16_sr_noeco`` + ``HostPolyakEMA`` ``polyak_window`` & ``edm2_power``,
        ``update_every=2``, ``restore_row_rms=True``) -> evaluates ``C0_raw``, ``C1_polyak_{fp32,bf16_2d}``,
        ``C1_edm2_{fp32,bf16_2d}``,
      * ``C2_C3`` (steps ``3401..4000``, reloads step-3400 checkpoint, activates ULP-relative
        ``bf16_int8_kahan`` + recaptures single ``CUDAGraph`` with ``_kh1`` in ~50 ms + ``HostPolyakEMA``
        ``polyak_window`` & ``edm2_power``) -> evaluates ``C2_kahan_raw``, ``C3_kahan_polyak_{fp32,bf16_2d}``,
        ``C3_kahan_edm2_{fp32,bf16_2d}``,
  - Exact zero-PyTorch evaluation suite (``eval_gpt2_124m_exact.py``):
      * FineWeb-10B val (CUDA-Graphed Sleek BF16 forward, ``640 x 16 x 1024 = 10.49M`` tokens at 3400/4000;
        ``128 x 16 x 1024`` at intermediate annealing eval steps),
      * ``EleutherAI/lambada_openai`` (5,153 items) & ``wikitext-103-raw-v1`` val in exact IEEE-754 FP32
        (zero-TF32 pure-PTX MATH SDPA),
  - Optional separate Blackwell throughput arm ``--arms mxfp8_hybrid`` (middle 8 blocks ``2..9`` in MXFP8,
    keeping ``wte``/``wpe``/``ln_*``/blocks ``0..1`` & ``10..11``/FA4/LM head in BF16/FP32).

Three-stage clean-room workflow:
  1. ``--build-only`` (local CPU, ``$0.00``): precompiles ``sm_100f`` model/eval + ``sm_100a`` ZipSR v4
     cubins & AOT ``.so`` into ``.modal_bundle_gpt2_124m/`` with strict ``0 B`` spill check.
  2. ``--local-dry-run`` (local RTX 5070 Ti, ``$0.00``): builds ``sm_120a`` bundle, runs isolated air-gapped
     subprocess (``SLEEK_PTX_OFFLINE=1``, ``SLEEK_AOT_OFFLINE=1``, ``SLEEK_PRECOMPILED_ONLY=1``,
     ``ptxas_calls == 0``, zero PyTorch) covering trunk -> checkpoint -> C0/C1 + C2/C3 Kahan hot-swap ->
     exact FP32/BF16 evals -> MXFP8-Hybrid smoke.
  3. ``--gpu B200 --max-usd 2.00`` (paid, mounts persistent Modal Volume ``sleek-fineweb10b-gpt2`` at ``/data``):
     executes the full 4,000-step shared-trunk run in ONE bare container with hard USD cap & budget ledger.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import ctypes
import datetime as dt_mod
import hashlib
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
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

BASE_IMAGE = "nvidia/cuda:13.5.1-base-ubuntu24.04"
B200_MODAL_USD_PER_S = 0.002081
PRICES_USD_PER_S: dict[str, float] = {"B200": B200_MODAL_USD_PER_S, "B300": 0.0025}
DEFAULT_BUNDLE = HERE / ".modal_bundle_gpt2_124m"
DEFAULT_DRYRUN_BUNDLE = HERE / ".modal_bundle_gpt2_124m_sm120a_dryrun"
DEFAULT_CALIBRATE_OUT_JSON = HERE / "results_b200_calibration_r110.json"
BUDGET_LEDGER = HERE / ".modal_budget.jsonl"
DATA_VOLUME_NAME = "sleek-fineweb10b-gpt2"
OUT_VOLUME_NAME = "sleek-gpt2-124m-wsd-out"

FULL_VAL_BATCHES = 640
FAST_VAL_BATCHES = 128
VAL_BATCH_SIZE = 16
DEFAULT_B200_VAL_BATCH_SIZE = 64
DEFAULT_B200_VAL_CHUNK_SIZE = 32768
DEFAULT_B200_LAMBADA_BS = 128
DEFAULT_B200_WT103_BS = 32
DEFAULT_ANNEAL_EVAL_STEPS: tuple[int, ...] = (3400, 3500, 3600, 3700, 3800, 3900, 4000)
DEFAULT_B200_CALIBRATE_SHAPES: tuple[tuple[int, int], ...] = ((64, 8), (128, 4), (256, 2))
DEFAULT_DRYRUN_CALIBRATE_SHAPES: tuple[tuple[int, int], ...] = ((4, 8), (8, 4), (16, 2))
MODAL_RUNTIME_LIB_DIR = Path("/opt/zipsr_lib")


def _now_utc_iso() -> str:
    return dt_mod.datetime.now(dt_mod.UTC).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, default=str) + "\n")


def _find_cutlass_runtime_lib() -> Path:
    spec = importlib.util.find_spec("nvidia_cutlass_dsl")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            hits = sorted(Path(loc).rglob("libcute_dsl_runtime.so"))
            if hits:
                return hits[0]
    raise FileNotFoundError(
        "libcute_dsl_runtime.so not found in active venv (run --build-only under sleek-dev)"
    )


def _detect_dsl_version() -> str:
    try:
        import importlib.metadata as _im

        return str(_im.version("nvidia-cutlass-dsl"))
    except (ImportError, OSError, ValueError):
        return "4.9.0"


def _clear_all_compile_caches() -> None:
    """Clear process-local caches via public APIs so every cubin and AOT .so is tracked for staging."""
    import eval_gpt2_124m_exact as _ev_mod
    import sleek.autograd as ag
    import zipsr_adamw as _z_mod
    import zipsr_v4_ext_ptx as _zext_mod

    ag.clear_autograd_kernel_cache()
    for mod in (_z_mod, _zext_mod, _ev_mod):
        for attr in dir(mod):
            fn = getattr(mod, attr, None)
            cc = getattr(fn, "cache_clear", None)
            if callable(cc):
                cc()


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


def _find_sleek_native_so_path() -> Path:
    spec = importlib.util.find_spec("sleek._native")
    if spec is None or not spec.origin:
        raise FileNotFoundError("Could not locate compiled sleek native extension via importlib.util.find_spec")
    return Path(spec.origin).resolve()


class _WarmCacheTracker:
    """Track every PTX cubin key and AOT ``.so`` entry touched in persistent host caches during bundle build."""

    def __init__(self, warm_home: Path, warm_ptx: Path) -> None:
        self.warm_home = warm_home.resolve()
        self.warm_ptx = warm_ptx.resolve()
        self._lock = threading.Lock()
        self._tls = threading.local()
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

    @contextlib.contextmanager
    def scope(self):
        """Capture per-thread artifact touches inside a nested task (thread-safe under concurrent builds)."""
        rec: dict[str, set[Any]] = {"ptx": set(), "so": set()}
        prev = getattr(self._tls, "scope", None)
        self._tls.scope = rec
        try:
            yield rec
        finally:
            self._tls.scope = prev
            if prev is not None:
                prev["ptx"].update(rec["ptx"])
                prev["so"].update(rec["so"])

    def _record_ptx(self, ckey: str) -> None:
        with self._lock:
            self.ptx_keys.add(ckey)
        sc = getattr(self._tls, "scope", None)
        if sc is not None:
            sc["ptx"].add(ckey)

    def _record_aot_so(self, so_path: Path) -> None:
        resolved = Path(so_path).resolve()
        edir = resolved.parent
        with self._lock:
            self.aot_entry_dirs.add(edir)
            self.aot_so_files.add(resolved)
        sc = getattr(self._tls, "scope", None)
        if sc is not None:
            sc["so"].add(resolved)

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
        """Hardlink/copy ONLY the tracked cubin + AOT entries from warm host caches into clean bundle dirs."""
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


def _round_2d_trunk_to_bf16_sd(sd_f32: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return FP32-container state dict whose 2D non-embedding weights are BF16-rounded."""
    from sleek.quant import bf16_u16_to_f32, f32_to_bf16_u16

    emb_names = {"wte.weight", "wpe.weight", "lm_head.weight"}
    out: dict[str, np.ndarray] = {}
    for k, v in sd_f32.items():
        arr = np.ascontiguousarray(v, dtype=np.float32)
        if k in emb_names or "ln_" in k or arr.ndim < 2:
            out[k] = arr.copy()
        else:
            out[k] = bf16_u16_to_f32(f32_to_bf16_u16(arr)).astype(np.float32, copy=False)
    if "wte.weight" in out:
        out["lm_head.weight"] = out["wte.weight"]
    return out


def _make_fp32_emb_params_view(trainer: Any) -> dict[str, Any]:
    """Build a shallow params dict replacing BF16-with-FP32-master embeddings with FP32 master views (0 B VRAM).

    For ``ZipSRAdamW`` with ``emb_state_fp32=True``, ``wte.weight`` and ``wpe.weight`` are live BF16
    tensors backed by FP32 master weights in ``trainer.optimizer.fp32_master_arena`` (or ``_np_fp32_master``
    on CPU). Passing this view to ``HostPolyakEMA`` and ``to_gpt2_ref_numpy_dict`` ensures ``raw``,
    ``polyak_window_{fp32,bf16_2d}``, and ``edm2_power_{fp32,bf16_2d}`` evaluate full FP32 embeddings,
    matching ``ref_bench_gpt2_124m_wsd_4k.py`` identically with 0 B extra GPU VRAM.
    """
    out: dict[str, Any] = dict(trainer.params)
    opt = getattr(trainer, "optimizer", None)
    if opt is None:
        return out
    fp32_bf16_names = tuple(getattr(opt, "_fp32_bf16_names", ()))
    if not fp32_bf16_names:
        return out
    master_arena = getattr(opt, "fp32_master_arena", None)
    np_masters = getattr(opt, "_np_fp32_master", None)
    for nm in fp32_bf16_names:
        if nm not in out:
            continue
        if master_arena is not None:
            out[nm] = master_arena.view("master", nm)
        elif isinstance(np_masters, Mapping) and nm in np_masters:
            out[nm] = np_masters[nm]
    return out


def _tensor_or_np_to_f32(val: Any) -> np.ndarray:
    from sleek.quant import bf16_u16_to_f32

    if isinstance(val, np.ndarray):
        if val.dtype == np.uint16:
            return bf16_u16_to_f32(val)
        return val.astype(np.float32, copy=False)
    arr = val.cpu().numpy()
    if str(val.dtype.name) == "bfloat16":
        return bf16_u16_to_f32(arr.view(np.uint16))
    return arr.astype(np.float32, copy=False)


def _assert_wte_pad_zero(
    trainer: Any,
    fp32_emb_params: Mapping[str, Any],
    *,
    vocab_size: int,
    stage: str,
) -> dict[str, float]:
    """Assert padded vocab rows [vocab_size:] are identically 0.0 in BOTH live BF16 params and FP32 master."""
    live_wte = _tensor_or_np_to_f32(trainer.params["wte.weight"])
    live_pad_max = float(np.max(np.abs(live_wte[vocab_size:]))) if live_wte.shape[0] > vocab_size else 0.0
    assert live_pad_max == 0.0, f"live trainer.params['wte.weight'][{vocab_size}:] drifted at {stage}: {live_pad_max}"

    master_wte = _tensor_or_np_to_f32(fp32_emb_params["wte.weight"])
    master_pad_max = float(np.max(np.abs(master_wte[vocab_size:]))) if master_wte.shape[0] > vocab_size else 0.0
    assert master_pad_max == 0.0, (
        f"fp32_master['wte.weight'][{vocab_size}:] drifted at {stage}: {master_pad_max}"
    )
    return {
        "wte_live_bf16_pad_max_abs": live_pad_max,
        "wte_fp32_master_pad_max_abs": master_pad_max,
    }


def _snapshot_trainer_checkpoint_payload(
    trainer: Any,
    *,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Snapshot GPU/CPU ``Trainer`` parameters + optimizer state to contiguous host arrays (schema v1)."""
    has_gpu = any(not isinstance(v, np.ndarray) for v in trainer.params.values())
    if has_gpu:
        import sleek

        sleek.cuda.synchronize()

    payload: dict[str, np.ndarray] = {}
    param_dtypes: dict[str, str] = {}
    for nm, val in trainer.params.items():
        if isinstance(val, np.ndarray):
            arr = np.ascontiguousarray(val).copy()
            dt_name = str(val.dtype.name)
        else:
            dt_name = str(val.dtype.name)
            arr = np.ascontiguousarray(val.cpu().numpy()).copy()
        payload[f"param.{nm}"] = arr
        param_dtypes[nm] = dt_name

    opt = getattr(trainer, "optimizer", None)
    if opt is not None:
        for k, v in opt.state_dict().items():
            payload[f"opt.{k}"] = np.ascontiguousarray(v)

    meta_doc = {
        "schema": 1,
        "param_dtypes": param_dtypes,
        "has_optimizer": opt is not None,
        "meta": dict(meta or {}),
    }
    payload["__meta_json__"] = np.frombuffer(
        json.dumps(meta_doc, sort_keys=True).encode("utf-8"), dtype=np.uint8
    ).copy()
    return payload


def _atomic_write_npz_payload(path: Path, payload: Mapping[str, np.ndarray]) -> Path:
    """Atomically serialize a host-resident ``.npz`` payload with ``fsync`` + ``os.replace``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with tmp.open("wb") as fh:
            np.savez(fh, **payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return out_path


class _AsyncCheckpointWriter:
    """Single-slot non-blocking background writer for periodic ``.npz`` checkpoints + Modal Volume commits.

    Snapshots tensors synchronously to host RAM on the GPU thread (preserving exact step state),
    then offloads ``np.savez`` + ``fsync`` + ``os.replace`` + ``vol_commit_fn()`` to a dedicated
    worker thread so GPU training resumes immediately. Bounded to at most one in-flight snapshot and
    cleanly joins + propagates any error on ``wait()`` / ``close()``.
    """

    def __init__(self, *, enabled: bool = True) -> None:
        self._enabled = bool(enabled)
        self._pool: concurrent.futures.ThreadPoolExecutor | None = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="GPT2-AsyncCkpt")
            if self._enabled
            else None
        )
        self._pending: concurrent.futures.Future[Path] | None = None

    def wait(self) -> Path | None:
        if self._pending is None:
            return None
        fut = self._pending
        self._pending = None
        return fut.result()

    def submit_trainer(
        self,
        trainer: Any,
        path: Path,
        *,
        meta: Mapping[str, Any] | None = None,
        vol_commit_fn: Any | None = None,
    ) -> None:
        self.wait()
        out_path = Path(path)
        if not self._enabled or self._pool is None:
            _atomic_save_trainer(trainer, out_path, meta=dict(meta or {}))
            print(
                f"  [CKPT SAVED] {out_path.name} ({out_path.stat().st_size / (1 << 20):.1f} MiB)",
                flush=True,
            )
            if callable(vol_commit_fn):
                vol_commit_fn()
            return

        payload = _snapshot_trainer_checkpoint_payload(trainer, meta=meta)

        def _bg_write() -> Path:
            t_w = time.perf_counter()
            saved = _atomic_write_npz_payload(out_path, payload)
            sz_mib = saved.stat().st_size / float(1 << 20)
            if callable(vol_commit_fn):
                vol_commit_fn()
            print(
                f"  [CKPT SAVED] {saved.name} ({sz_mib:.1f} MiB, async {time.perf_counter() - t_w:.2f}s)",
                flush=True,
            )
            return saved

        self._pending = self._pool.submit(_bg_write)

    def close(self) -> None:
        try:
            self.wait()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None


def _atomic_save_trainer(
    trainer: Any,
    path: Path,
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Atomically save a ``Trainer`` zero-pickle ``.npz`` checkpoint via ``.tmp -> os.replace``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"
    try:
        trainer.save(tmp, meta=meta)
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return out_path


def _atomic_save_weights_npz(
    path: Path,
    sd_f32: Mapping[str, np.ndarray],
    *,
    meta: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save FP32 weights-only zero-pickle ``.npz`` (e.g. final EMA shadow checkpoints)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        f"param.{k}": np.ascontiguousarray(v, dtype=np.float32) for k, v in sd_f32.items()
    }
    meta_doc = {"schema": 1, "weights_only": True, "meta": dict(meta or {})}
    payload["__meta_json__"] = np.frombuffer(
        json.dumps(meta_doc, sort_keys=True).encode("utf-8"), dtype=np.uint8
    ).copy()
    tmp = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"
    try:
        with tmp.open("wb") as fh:
            np.savez(fh, **payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return out_path


def _read_npz_checkpoint_meta(path: Path) -> dict[str, Any] | None:
    """Verify a zero-pickle ``.npz`` checkpoint is intact and return its saved ``meta`` dict (or ``None``)."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with np.load(p, allow_pickle=False) as npz:
            keys = set(npz.files)
            if "__meta_json__" not in keys:
                return None
            raw = bytes(np.asarray(npz["__meta_json__"], dtype=np.uint8).tobytes())
            doc = json.loads(raw.decode("utf-8"))
            if int(doc.get("schema", 0)) != 1:
                return None
            return dict(doc.get("meta") or {})
    except Exception:  # noqa: BLE001
        return None


def _find_checkpoint_file(out_dir: Path, arm: str, filename: str) -> Path | None:
    """Check canonical ``out_dir/<filename>`` first, then legacy ``out_dir/arm_<arm>/ckpts/<filename>``."""
    for cand in (out_dir / filename, out_dir / f"arm_{arm}" / "ckpts" / filename):
        if cand.is_file():
            return cand
    return None


def _plan_arm_resume(
    out_dir: Path,
    arm: str,
    *,
    stable_end_step: int,
    max_steps: int,
    run_kahan_branch: bool,
) -> dict[str, Any]:
    """Inspect ``out_dir`` and return an idempotent resume plan for ``arm`` without repeating paid work."""
    out_root = Path(out_dir)
    arm_dir = out_root / f"arm_{arm}"

    # 1. Check if the entire arm already completed cleanly
    arm_result_path = arm_dir / f"result_{arm}.json"
    if arm_result_path.is_file():
        try:
            saved_arm = json.loads(arm_result_path.read_text(encoding="utf-8"))
            has_kahan = (not run_kahan_branch) or (max_steps <= stable_end_step) or (
                "C2_C3_kahan" in saved_arm.get("branches", {})
            )
            if (
                int(saved_arm.get("stable_end_step", -1)) == int(stable_end_step)
                and int(saved_arm.get("max_steps", -1)) == int(max_steps)
                and has_kahan
            ):
                return {
                    "arm_done": True,
                    "arm_result_path": arm_result_path,
                    "trunk_done": True,
                    "trunk_ckpt_path": _find_checkpoint_file(out_root, arm, f"ckpt_{arm}_trunk_s{stable_end_step:04d}.npz"),
                    "trunk_resume_step": int(stable_end_step),
                    "c0_c1_done": max_steps > stable_end_step,
                    "c2_c3_done": bool(run_kahan_branch and max_steps > stable_end_step),
                }
        except Exception:  # noqa: BLE001, S110
            pass

    # 2. Check final trunk checkpoint at stable_end_step
    final_trunk_name = f"ckpt_{arm}_trunk_s{stable_end_step:04d}.npz"
    final_trunk_path = _find_checkpoint_file(out_root, arm, final_trunk_name)
    final_trunk_meta = _read_npz_checkpoint_meta(final_trunk_path) if final_trunk_path is not None else None
    trunk_done = (
        final_trunk_path is not None
        and final_trunk_meta is not None
        and int(final_trunk_meta.get("step", -1)) == int(stable_end_step)
    )

    trunk_ckpt_path: Path | None = final_trunk_path if trunk_done else None
    trunk_resume_step = int(stable_end_step) if trunk_done else 0

    if not trunk_done:
        # Scan periodic trunk checkpoints ckpt_<arm>_trunk_sNNNN.npz with 0 < NNNN < stable_end_step
        search_dirs = [out_root, arm_dir / "ckpts"]
        prefix = f"ckpt_{arm}_trunk_s"
        best_step = 0
        best_path: Path | None = None
        for sdir in search_dirs:
            if not sdir.is_dir():
                continue
            for cand in sorted(sdir.glob(f"{prefix}*.npz")):
                stem = cand.stem
                if not stem.startswith(prefix):
                    continue
                step_str = stem[len(prefix) :]
                if not step_str.isdigit():
                    continue
                step_i = int(step_str)
                if 0 < step_i < int(stable_end_step) and step_i > best_step:
                    c_meta = _read_npz_checkpoint_meta(cand)
                    if c_meta is not None and int(c_meta.get("step", -1)) == step_i:
                        best_step = step_i
                        best_path = cand
        trunk_ckpt_path = best_path
        trunk_resume_step = best_step

    # 3. Check C0_C1_sr completion
    c0_ckpt_path = _find_checkpoint_file(out_root, arm, f"ckpt_{arm}_c0_raw_s{max_steps:04d}.npz")
    c0_meta = _read_npz_checkpoint_meta(c0_ckpt_path) if c0_ckpt_path is not None else None
    c0_c1_done = (
        trunk_done
        and int(max_steps) > int(stable_end_step)
        and c0_ckpt_path is not None
        and c0_meta is not None
        and int(c0_meta.get("step", -1)) == int(max_steps)
    )

    # 4. Check C2_C3_kahan completion
    c2_ckpt_path = _find_checkpoint_file(out_root, arm, f"ckpt_{arm}_c2_kahan_s{max_steps:04d}.npz")
    c2_meta = _read_npz_checkpoint_meta(c2_ckpt_path) if c2_ckpt_path is not None else None
    c2_c3_done = (
        trunk_done
        and bool(run_kahan_branch)
        and int(max_steps) > int(stable_end_step)
        and c2_ckpt_path is not None
        and c2_meta is not None
        and int(c2_meta.get("step", -1)) == int(max_steps)
    )

    return {
        "arm_done": False,
        "arm_result_path": arm_result_path,
        "trunk_done": trunk_done,
        "trunk_ckpt_path": trunk_ckpt_path,
        "trunk_resume_step": int(trunk_resume_step),
        "c0_c1_done": c0_c1_done,
        "c0_ckpt_path": c0_ckpt_path,
        "c2_c3_done": c2_c3_done,
        "c2_ckpt_path": c2_ckpt_path,
    }


def _reconstruct_branch_result(
    arm_dir: Path,
    arm: str,
    branch_name: str,
    *,
    start_step: int,
    end_step: int,
    ckpt_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load saved branch JSON if present, or reconstruct minimal branch record from ``annealing_eval.jsonl``."""
    branch_json = arm_dir / f"branch_{arm}_{branch_name}.json"
    if branch_json.is_file():
        try:
            return json.loads(branch_json.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001, S110
            pass
    evals: list[dict[str, Any]] = []
    ev_jsonl = arm_dir / "annealing_eval.jsonl"
    if ev_jsonl.is_file():
        for line in ev_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("arm") == arm and rec.get("branch") == branch_name:
                    evals.append(rec)
            except json.JSONDecodeError:
                continue
    return {
        "branch": branch_name,
        "start_step": int(start_step),
        "end_step": int(end_step),
        "resumed_skipped": True,
        "reader_state_end": dict(ckpt_meta["reader_state"]) if (ckpt_meta and "reader_state" in ckpt_meta) else None,
        "evals": evals,
    }


def _parse_calibrate_shapes(raw: Sequence[str] | None, *, default_shapes: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    if not raw:
        return tuple((int(b), int(m)) for b, m in default_shapes)
    out: list[tuple[int, int]] = []
    for item in raw:
        parts = str(item).lower().replace("×", "x").split("x")
        if len(parts) != 2:
            raise ValueError(f"Invalid --calibrate-shapes entry {item!r}; expected 'BSxMICRO' e.g. '128x4'")
        out.append((int(parts[0]), int(parts[1])))
    return tuple(out)


def _project_full_arm_cost(
    *,
    step_ms: float,
    eval_wall_s: float,
    fineweb_eval_wall_s: float | None = None,
    lambada_eval_wall_s: float | None = None,
    wt103_eval_wall_s: float | None = None,
    total_steps: int = 4600,
    full_fw_evals: int = 9,
    fast_fw_evals: int = 21,
    wt103_evals: int = 8,
    full_val_batches: int = FULL_VAL_BATCHES,
    fast_val_batches: int = FAST_VAL_BATCHES,
    startup_and_ckpt_overhead_s: float = 45.0,
    usd_per_s: float = B200_MODAL_USD_PER_S,
) -> dict[str, Any]:
    """Project full 4,600-step arm (3,400 Trunk + 600 C0/C1 + 600 C2/C3) + eval wall time and USD."""
    train_s = float(total_steps) * (float(step_ms) / 1000.0)
    total_eval_calls = int(full_fw_evals) + int(fast_fw_evals)
    if (
        fineweb_eval_wall_s is not None
        and lambada_eval_wall_s is not None
        and wt103_eval_wall_s is not None
        and (fineweb_eval_wall_s + lambada_eval_wall_s + wt103_eval_wall_s) > 0.0
    ):
        fw_ratio = float(fast_val_batches) / float(max(1, full_val_batches))
        eval_s = (
            float(full_fw_evals) * float(fineweb_eval_wall_s)
            + float(fast_fw_evals) * float(fineweb_eval_wall_s) * fw_ratio
            + float(total_eval_calls) * float(lambada_eval_wall_s)
            + float(wt103_evals) * float(wt103_eval_wall_s)
        )
    else:
        eval_s = float(total_eval_calls) * float(eval_wall_s)
    conservative_eval_s = float(total_eval_calls) * float(eval_wall_s)
    total_s = train_s + eval_s + float(startup_and_ckpt_overhead_s)
    conservative_total_s = train_s + conservative_eval_s + float(startup_and_ckpt_overhead_s)
    return {
        "total_steps": int(total_steps),
        "total_eval_calls": total_eval_calls,
        "usd_per_s": float(usd_per_s),
        "proj_train_s": round(train_s, 1),
        "proj_eval_s": round(eval_s, 1),
        "proj_eval_conservative_s": round(conservative_eval_s, 1),
        "proj_overhead_s": round(float(startup_and_ckpt_overhead_s), 1),
        "proj_total_s": round(total_s, 1),
        "proj_total_min": round(total_s / 60.0, 2),
        "proj_usd": round(total_s * float(usd_per_s), 4),
        "proj_usd_conservative": round(conservative_total_s * float(usd_per_s), 4),
    }


def _resolve_cute_runtime_lib(bundle_dir: Path) -> Path | None:
    """Locate ``libcute_dsl_runtime.so`` in local bundle, separated Modal layer, or env."""
    env_lib = os.environ.get("SLEEK_RUNTIME_LIBS", "").strip()
    cands: list[Path] = [
        Path(bundle_dir) / "lib" / "libcute_dsl_runtime.so",
        MODAL_RUNTIME_LIB_DIR / "libcute_dsl_runtime.so",
    ]
    if env_lib:
        cands.append(Path(env_lib))
    for p in cands:
        if p.is_file():
            return p
    return None


# --------------------------------------------------------------------------- Background Multi-Threaded Prefetcher


class _StepBatchPrefetcher:
    """Deterministic ordered background producer hiding BinShardReader + CSR prep behind GPU compute."""

    def __init__(
        self,
        reader: Any,
        *,
        start_step: int,
        end_step: int,
        micro_steps: int,
        vocab_padded: int,
        queue_size: int = 4,
        csr_workers: int | None = None,
    ) -> None:
        self._reader = reader
        self._start_step = int(start_step)
        self._end_step = int(end_step)
        self._micro_steps = int(micro_steps)
        self._vocab_padded = int(vocab_padded)
        self._csr_workers = int(csr_workers) if csr_workers is not None else min(4, max(1, int(micro_steps)))
        self._q: queue.Queue[tuple[int, list[dict[str, np.ndarray]], dict[str, int]] | BaseException | None] = (
            queue.Queue(maxsize=max(1, int(queue_size)))
        )
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="GPT2-CSR-Prefetcher", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        from gpt2_124m_sleek import prepare_gpt2_microbatch

        pool: concurrent.futures.ThreadPoolExecutor | None = (
            concurrent.futures.ThreadPoolExecutor(max_workers=self._csr_workers)
            if self._csr_workers > 1
            else None
        )
        try:
            for step_num in range(self._start_step, self._end_step + 1):
                if self._stop.is_set():
                    break
                raw_pairs = [self._reader.next_microbatch() for _ in range(self._micro_steps)]
                reader_state = self._reader.state_dict()
                if pool is not None:
                    futs = [
                        pool.submit(prepare_gpt2_microbatch, x, y, vocab_padded=self._vocab_padded)
                        for x, y in raw_pairs
                    ]
                    batches = [f.result() for f in futs]
                else:
                    batches = [
                        prepare_gpt2_microbatch(x, y, vocab_padded=self._vocab_padded) for x, y in raw_pairs
                    ]
                while not self._stop.is_set():
                    try:
                        self._q.put((step_num, batches, reader_state), timeout=0.5)
                        break
                    except queue.Full:
                        continue
            self._q.put(None)
        except BaseException as exc:  # noqa: BLE001
            self._q.put(exc)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    def next_step(self) -> tuple[int, list[dict[str, np.ndarray]], dict[str, int]]:
        item = self._q.get()
        if item is None:
            raise StopIteration
        if isinstance(item, BaseException):
            raise RuntimeError(f"Prefetcher failed: {item}") from item  # noqa: TRY004
        return item

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=10.0)


# --------------------------------------------------------------------------- Stage 1: CPU Precompile Bundle ($0.00)


def build_bundle(
    bundle_dir: Path,
    *,
    arms: Sequence[str] = ("bf16",),
    model_target: str = "sm_100f",
    zipsr_target: str = "sm_100a",
    batch_size: int = 128,
    micro_steps: int = 4,
    chunk_size: int = 32768,
    recompute_logits: bool = False,
    val_batch_size: int = DEFAULT_B200_VAL_BATCH_SIZE,
    val_chunk_size: int = DEFAULT_B200_VAL_CHUNK_SIZE,
    enable_pdl: bool = True,
    attn_nondet_dq: bool = False,
    attn_fwd_cta_group: int | None = None,
    attn_bwd_persistent: bool | None = None,
    extra_attn_matrix: Sequence[tuple[int | None, bool | None, bool]] = (),
    calibrate_shapes: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Offline CPU-only warm-cache parallel precompilation ($0.00) for GPT-2 124M + ZipSR-AdamW v4 + Eval.

    Compiles into persistent locked host caches (``~/.cache/sleek`` & ``~/.cache/sleek/ptx_cubins``)
    in parallel across CPU workers, then hardlinks/copies ONLY the exact manifest-referenced cubins
    and AOT ``.so`` entries into a clean air-gapped ``bundle_dir``.
    """
    t0 = time.perf_counter()
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    ptx_cache = bundle_dir / "ptx_cache"
    sleek_home = bundle_dir / "sleek_home"
    ptx_cache.mkdir(parents=True, exist_ok=True)
    sleek_home.mkdir(parents=True, exist_ok=True)

    warm_home, warm_ptx = _resolve_warm_cache_dirs()
    saved_env = {
        k: os.environ.get(k)
        for k in (
            "CUDA_VISIBLE_DEVICES",
            "SLEEK_PTX_CUBIN_CACHE",
            "SLEEK_HOME",
            "SLEEK_TARGET",
            "SLEEK_DSL_BLOCK",
            "SLEEK_PTX_OFFLINE",
            "SLEEK_AOT_OFFLINE",
            "SLEEK_PRECOMPILED_ONLY",
            "SLEEK_PTXAS_ACF",
        )
    }
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(warm_ptx)
    os.environ["SLEEK_HOME"] = str(warm_home)
    os.environ["SLEEK_TARGET"] = str(model_target)
    os.environ["SLEEK_DSL_BLOCK"] = "torch"
    for unset_k in ("SLEEK_PTX_OFFLINE", "SLEEK_AOT_OFFLINE", "SLEEK_PRECOMPILED_ONLY", "SLEEK_PTXAS_ACF"):
        os.environ.pop(unset_k, None)

    try:
        import eval_gpt2_124m_exact as ev_mod
        import sleek.autograd as ag
        import sleek.ptx as _ptx_rt
        import sleek_ptx as _sleek_ptx_mod
        from gpt2_124m_sleek import (
            GRAD_CLIP,
            GPT2Config,
            build_gpt2_124m_loss_fn,
            gpt2_124m_batch_specs,
            gpt2_124m_param_groups,
            init_gpt2_124m_params,
            make_gpt2_124m_static_inputs,
        )
        from zipsr_adamw import ZipSRAdamW

        _clear_all_compile_caches()

        arms_tuple = tuple(dict.fromkeys(str(a) for a in arms))
        for a in arms_tuple:
            if a not in ("bf16", "mxfp8_hybrid"):
                raise ValueError(f"Unsupported arm {a!r}; expected 'bf16' or 'mxfp8_hybrid'")

        if calibrate_shapes is None:
            eff_cal_shapes: tuple[tuple[int, int], ...] = (
                DEFAULT_B200_CALIBRATE_SHAPES if int(batch_size) * int(micro_steps) == 512 else ()
            )
        else:
            eff_cal_shapes = tuple((int(b), int(m)) for b, m in calibrate_shapes)
        precompile_shapes = tuple(dict.fromkeys([(int(batch_size), int(micro_steps)), *eff_cal_shapes]))
        has_multi_micro = any(ms > 1 for _, ms in precompile_shapes)

        # Trace AutogradSteps on CPU up front (fast pure-Python) so compilation can run concurrently!
        arm_plans: dict[str, dict[str, Any]] = {}
        for arm in arms_tuple:
            cfg = GPT2Config(
                precision_mode=arm,
                chunk_size=int(chunk_size),
                recompute_logits=bool(recompute_logits),
            )
            cpu_params = init_gpt2_124m_params(cfg, seed=42, device="cpu")
            p_specs: dict[str, tuple[tuple[int, ...], str]] = {
                nm: (tuple(int(d) for d in arr.shape), "bfloat16" if arr.dtype == np.uint16 else str(arr.dtype.name))
                for nm, arr in cpu_params.items()
            }
            p_set = set(p_specs.keys())
            pg = gpt2_124m_param_groups(cpu_params, emb_state_fp32=True, cautious_2d_only=True)
            traced_shapes: list[tuple[int, int, Any]] = []
            for sh_bs, sh_ms in precompile_shapes:
                static_in = make_gpt2_124m_static_inputs(cfg, int(sh_bs), device="cpu")
                s_specs = {
                    nm: (tuple(int(d) for d in arr.shape), str(arr.dtype.name)) for nm, arr in static_in.items()
                }
                b_specs = gpt2_124m_batch_specs(cfg, int(sh_bs))
                loss_fn = build_gpt2_124m_loss_fn(cfg, int(sh_bs))

                # Match Trainer._bind_loss_fn argument ordering identically!
                kw_names = [*b_specs.keys(), *s_specs.keys(), *p_specs.keys()]
                all_specs = {**b_specs, **s_specs, **p_specs}
                argnums = tuple(i for i, nm in enumerate(kw_names) if nm in p_set)

                def _traced_loss(*args: Any, _fn=loss_fn, _names=kw_names) -> Any:
                    return _fn(**dict(zip(_names, args, strict=True)))

                train_step = ag.value_and_grad(
                    _traced_loss,
                    specs=all_specs,
                    argnums=argnums,
                    name=f"gpt2_124m_{arm}_bs{sh_bs}_train",
                    optimize=True,
                    act_grad_dtype="bfloat16",
                )
                traced_shapes.append((int(sh_bs), int(sh_ms), train_step))
            arm_plans[arm] = {
                "p_specs": p_specs,
                "pg": pg,
                "traced_shapes": traced_shapes,
            }

        eval_cfg = GPT2Config(
            precision_mode="bf16",
            chunk_size=int(val_chunk_size),
            recompute_logits=True,
        )
        ev_params = init_gpt2_124m_params(eval_cfg, seed=0, device="cpu")
        ev_p_specs = {
            nm: (tuple(int(d) for d in arr.shape), "bfloat16" if arr.dtype == np.uint16 else str(arr.dtype.name))
            for nm, arr in ev_params.items()
        }
        ev_static = make_gpt2_124m_static_inputs(eval_cfg, int(val_batch_size), device="cpu")
        ev_s_specs = {nm: (tuple(int(d) for d in arr.shape), str(arr.dtype.name)) for nm, arr in ev_static.items()}
        ev_b_specs = gpt2_124m_batch_specs(eval_cfg, int(val_batch_size))
        ev_all_specs = {**ev_p_specs, **ev_s_specs, **ev_b_specs}
        ev_loss_fn = build_gpt2_124m_loss_fn(eval_cfg, int(val_batch_size))
        ev_step = ag.value_and_grad(
            lambda *vs: ev_loss_fn(**{v.name: v for v in vs}),
            specs=ev_all_specs,
            argnums=(),
            optimize=True,
            act_grad_dtype="bfloat16",
        )

        arm_reports: dict[str, Any] = {}
        fp32_eval_rep: dict[str, dict[str, dict[str, int]]] = {}
        workers = _bundle_max_workers()

        with _WarmCacheTracker(warm_home, warm_ptx) as tracker:

            def _precompile_one_shape(
                train_step: Any,
                sh_bs: int,
                sh_ms: int,
                *,
                include_extra_matrix: bool,
            ) -> tuple[dict[str, tuple[tuple[int, ...], str]], dict[str, Any]]:
                with tracker.scope() as sc:
                    cur_grad_specs = train_step.precompile(
                        target=str(model_target),
                        micro_steps=int(sh_ms),
                        allow_spill=False,
                        enable_pdl=bool(enable_pdl),
                        attn_nondet_dq=bool(attn_nondet_dq),
                        attn_fwd_cta_group=attn_fwd_cta_group,
                        attn_bwd_persistent=attn_bwd_persistent,
                    )
                    if include_extra_matrix:
                        for ex_cg, ex_pers, ex_nd in extra_attn_matrix:
                            if (ex_cg, ex_pers, bool(ex_nd)) == (
                                attn_fwd_cta_group,
                                attn_bwd_persistent,
                                bool(attn_nondet_dq),
                            ):
                                continue
                            train_step.precompile(
                                target=str(model_target),
                                micro_steps=int(sh_ms),
                                allow_spill=False,
                                enable_pdl=bool(enable_pdl),
                                attn_nondet_dq=bool(ex_nd),
                                attn_fwd_cta_group=ex_cg,
                                attn_bwd_persistent=ex_pers,
                            )
                return cur_grad_specs, {
                    "batch_size": int(sh_bs),
                    "micro_steps": int(sh_ms),
                    "so_set": set(sc["so"]),
                    "ptx_set": set(sc["ptx"]),
                }

            def _precompile_zipsr_for_arm(
                arm: str,
                p_specs: dict[str, tuple[tuple[int, ...], str]],
                opt_grad_specs: dict[str, tuple[tuple[int, ...], str]],
                pg: Mapping[str, Any],
            ) -> tuple[int, bool, int]:
                zc = ZipSRAdamW.precompile_kernels(
                    p_specs,
                    opt_grad_specs,
                    target=str(zipsr_target),
                    max_grad_norm=GRAD_CLIP,
                    mode="zipsr",
                    weight_mode="bf16_sr_noeco",
                    allow_tail_kahan=True,
                    stochastic_rounding=True,
                    use_cautious=bool(pg["use_cautious"]),
                    cautious_mode=str(pg["cautious_mode"]),
                    cautious_2d_only=bool(pg["cautious_2d_only"]),
                    cautious_exempt_tokens=tuple(pg["cautious_exempt_tokens"]),
                    fp32_param_names=pg["fp32_param_names"],
                    promote_native_fp32=bool(pg["promote_native_fp32"]),
                    param_wd_scales=pg["param_wd_scales"],
                    use_hw_cvt_rs=None,
                    allow_spill=False,
                    kernel_version="v4",
                    use_pdl=bool(enable_pdl),
                )
                max_stack = 0
                has_hw_cvt_rs = False
                for val in zc.values():
                    if isinstance(val, tuple) and len(val) == 4 and isinstance(val[2], dict):
                        st_dict = val[2]
                        max_stack = max(max_stack, int(st_dict.get("stack_bytes", 0)))
                        if int(st_dict.get("spill_stores", 0)) != 0 or int(st_dict.get("spill_loads", 0)) != 0:
                            raise RuntimeError(f"Spill detected in ZipSR {arm}@{zipsr_target}: {st_dict}")
                        if isinstance(val[3], str) and "cvt.rs.bf16x2.f32" in val[3]:
                            has_hw_cvt_rs = True
                if max_stack != 0:
                    raise RuntimeError(f"Stack bytes > 0 in ZipSR {arm}@{zipsr_target}: {max_stack}")
                expect_hw = str(zipsr_target) in ("sm_100a", "sm_103a")
                if expect_hw and not has_hw_cvt_rs:
                    raise RuntimeError(f"Expected native cvt.rs.bf16x2.f32 in ZipSR {arm}@{zipsr_target}")
                return len(zc), has_hw_cvt_rs, max_stack

            def _precompile_fw_val() -> float:
                t_fw = time.perf_counter()
                ev_step.precompile(
                    target=str(model_target),
                    micro_steps=1,
                    allow_spill=False,
                    enable_pdl=bool(enable_pdl),
                )
                return time.perf_counter() - t_fw

            def _precompile_fp32_eval() -> tuple[dict[str, dict[str, dict[str, int]]], float]:
                t_fp32 = time.perf_counter()
                rep = ev_mod.verify_all_kernels_compile((str(model_target),))
                for kname, st_dict in rep[str(model_target)].items():
                    if int(st_dict.get("stack_bytes", 0)) != 0:
                        raise RuntimeError(f"Spill detected in exact FP32 eval kernel {kname}@{model_target}: {st_dict}")
                return rep, time.perf_counter() - t_fp32

            with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, workers)) as pool:
                fp32_fut = pool.submit(_precompile_fp32_eval)

                arm_t0: dict[str, float] = {}
                primary_shape_futs: dict[str, concurrent.futures.Future[Any]] = {}
                zipsr_futs: dict[str, concurrent.futures.Future[tuple[int, bool, int]]] = {}

                # Launch primary shape (shape_idx == 0) per arm concurrently with ZipSR + FP32 eval.
                # Secondary calibrate shapes & forward-only eval (different BS) run right after primary
                # shape populates _GLOBAL_AUTOGRAD_KERNEL_CACHE so dynamic-shape AOT .so hashes stay
                # 100% deduplicated (zero duplicate M-baked .so entries!).
                for arm in arms_tuple:
                    arm_t0[arm] = time.perf_counter()
                    ap = arm_plans[arm]
                    sh_bs0, sh_ms0, train_step0 = ap["traced_shapes"][0]
                    primary_shape_futs[arm] = pool.submit(
                        _precompile_one_shape,
                        train_step0,
                        sh_bs0,
                        sh_ms0,
                        include_extra_matrix=True,
                    )
                    if has_multi_micro:
                        # Trainer accumulates gradients in FP32 accum_views when micro_steps > 1
                        opt_grad_specs = {nm: (sh, "float32") for nm, (sh, _dt) in ap["p_specs"].items()}
                        zipsr_futs[arm] = pool.submit(
                            _precompile_zipsr_for_arm,
                            arm,
                            ap["p_specs"],
                            opt_grad_specs,
                            ap["pg"],
                        )

                seen_so: set[Path] = set()
                seen_ptx: set[str] = set()
                for arm in arms_tuple:
                    ap = arm_plans[arm]
                    grad_specs, sh0_raw = primary_shape_futs[arm].result()
                    shape_reports: list[dict[str, Any]] = []
                    new_so0 = sh0_raw["so_set"] - seen_so
                    new_ptx0 = sh0_raw["ptx_set"] - seen_ptx
                    seen_so.update(sh0_raw["so_set"])
                    seen_ptx.update(sh0_raw["ptx_set"])
                    shape_reports.append(
                        {
                            "batch_size": sh0_raw["batch_size"],
                            "micro_steps": sh0_raw["micro_steps"],
                            "new_aot_so": len(new_so0),
                            "new_cubins": len(new_ptx0),
                        }
                    )
                    for sh_bs, sh_ms, train_step in ap["traced_shapes"][1:]:
                        _, sh_raw = _precompile_one_shape(
                            train_step,
                            sh_bs,
                            sh_ms,
                            include_extra_matrix=False,
                        )
                        new_so = sh_raw["so_set"] - seen_so
                        new_ptx = sh_raw["ptx_set"] - seen_ptx
                        seen_so.update(sh_raw["so_set"])
                        seen_ptx.update(sh_raw["ptx_set"])
                        shape_reports.append(
                            {
                                "batch_size": sh_raw["batch_size"],
                                "micro_steps": sh_raw["micro_steps"],
                                "new_aot_so": len(new_so),
                                "new_cubins": len(new_ptx),
                            }
                        )
                    if arm in zipsr_futs:
                        n_zc, has_hw_cvt_rs, max_stack = zipsr_futs[arm].result()
                    else:
                        n_zc, has_hw_cvt_rs, max_stack = _precompile_zipsr_for_arm(
                            arm, ap["p_specs"], grad_specs, ap["pg"]
                        )

                    arm_elapsed = round(time.perf_counter() - arm_t0[arm], 2)
                    arm_reports[arm] = {
                        "model_target": str(model_target),
                        "zipsr_target": str(zipsr_target),
                        "zipsr_kernels": n_zc,
                        "hw_cvt_rs_active": has_hw_cvt_rs,
                        "max_stack_bytes": max_stack,
                        "precompiled_shapes": shape_reports,
                        "elapsed_s": arm_elapsed,
                    }
                    sh_summary = ", ".join(
                        f"{r['batch_size']}x{r['micro_steps']}(+{r['new_aot_so']}so)" for r in shape_reports
                    )
                    print(
                        f"  [PRECOMPILE {arm:12s}] model={model_target} zipsr={zipsr_target} "
                        f"cvt.rs={has_hw_cvt_rs} stack=0B shapes=[{sh_summary}] ({arm_elapsed}s)",
                        flush=True,
                    )

                fw_dt = _precompile_fw_val()
                print(
                    f"  [PRECOMPILE fw_val_bf16 ] bs={val_batch_size} cs={val_chunk_size} ({fw_dt:.2f}s)",
                    flush=True,
                )
                fp32_eval_rep, fp32_dt = fp32_fut.result()
                print(
                    f"  [PRECOMPILE exact_fp32  ] 7 PTX kernels @ {model_target} stack=0B ({fp32_dt:.2f}s)",
                    flush=True,
                )

            # Stage ONLY the exact manifest-referenced cubins and AOT .so entries into clean bundle_dir
            n_cubins, n_sos = tracker.stage_into(ptx_cache, sleek_home)

        # Pack kernel caches into a single tarball for fast Modal image layering
        cache_tar = bundle_dir / "kernel_cache.tar.gz"
        with tarfile.open(cache_tar, "w:gz") as tf:
            tf.add(ptx_cache, arcname="ptx_cache")
            tf.add(sleek_home, arcname="sleek_home")

        # Stage dereferenced sleek + compiled _native*.so + sleek_ptx + libcute_dsl_runtime.so + experiment modules
        pkg_dir = bundle_dir / "pkg"
        sleek_src = Path(_ptx_rt.__file__).resolve().parent
        shutil.copytree(
            sleek_src,
            pkg_dir / "sleek",
            symlinks=False,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_dev"),
        )
        native_so = _find_sleek_native_so_path()
        shutil.copy2(native_so, pkg_dir / "sleek" / native_so.name)
        ptx_src = Path(_sleek_ptx_mod.__file__).resolve().parent
        shutil.copytree(
            ptx_src,
            pkg_dir / "sleek_ptx",
            symlinks=False,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

        lib_dir = bundle_dir / "lib"
        lib_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_find_cutlass_runtime_lib(), lib_dir / "libcute_dsl_runtime.so")

        exp_dir = bundle_dir / "exp"
        exp_dir.mkdir(parents=True, exist_ok=True)
        for fn in (
            "zipsr_adamw.py",
            "zipsr_v4_ext_ptx.py",
            "host_polyak_ema.py",
            "gpt2_124m_sleek.py",
            "eval_gpt2_124m_exact.py",
            "run_modal_gpt2_124m_wsd_4k.py",
        ):
            shutil.copy2(HERE / fn, exp_dir / fn)

        meta: dict[str, Any] = {
            "schema_version": "sleek_gpt2_124m_wsd_bundle.v1",
            "built_utc": _now_utc_iso(),
            "arms": list(arms_tuple),
            "model_target": str(model_target),
            "zipsr_target": str(zipsr_target),
            "dsl_version": _detect_dsl_version(),
            "batch_size": int(batch_size),
            "micro_steps": int(micro_steps),
            "calibrate_shapes": [[int(b), int(m)] for b, m in precompile_shapes],
            "chunk_size": int(chunk_size),
            "recompute_logits": bool(recompute_logits),
            "val_batch_size": int(val_batch_size),
            "val_chunk_size": int(val_chunk_size),
            "enable_pdl": bool(enable_pdl),
            "attn_nondet_dq": bool(attn_nondet_dq),
            "attn_fwd_cta_group": (None if attn_fwd_cta_group is None else int(attn_fwd_cta_group)),
            "attn_bwd_persistent": (None if attn_bwd_persistent is None else bool(attn_bwd_persistent)),
            "attn_matrix": [
                [
                    (None if cg is None else int(cg)),
                    (None if ps is None else bool(ps)),
                    bool(nd),
                ]
                for cg, ps, nd in dict.fromkeys(
                    [
                        (attn_fwd_cta_group, attn_bwd_persistent, bool(attn_nondet_dq)),
                        *[(cg, ps, bool(nd)) for cg, ps, nd in extra_attn_matrix],
                    ]
                )
            ],
            "cubin_files": n_cubins,
            "aot_so_files": n_sos,
            "cache_tar_mib": round(cache_tar.stat().st_size / float(1 << 20), 2),
            "arm_reports": arm_reports,
            "fp32_eval_kernels": fp32_eval_rep[str(model_target)],
            "build_wall_s": round(time.perf_counter() - t0, 2),
        }
        _atomic_write_json(bundle_dir / "bundle_meta.json", meta)
        # Remove unpacked cache dirs after tarring to keep bundle compact
        shutil.rmtree(ptx_cache)
        shutil.rmtree(sleek_home)
        print(
            f"Built GPT-2 124M bundle -> {bundle_dir} "
            f"({n_cubins} cubins, {n_sos} AOT .so, cache={meta['cache_tar_mib']} MiB, wall={meta['build_wall_s']}s)",
            flush=True,
        )
        return meta
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --------------------------------------------------------------------------- Stage 2: Air-Gapped GPU Worker


def _install_ptxas_guard() -> dict[str, Any]:
    """Patch subprocess entry points to reject any ptxas/nvcc compilation in air-gapped mode."""
    counter: dict[str, Any] = {"ptxas_calls": 0, "version_probes": 0, "compile_cmds": []}
    orig_run = subprocess.run
    orig_popen = subprocess.Popen
    orig_check_output = subprocess.check_output

    def _classify_cmd(args: Any) -> str | None:
        toks: list[str]
        if isinstance(args, (list, tuple)) and args:
            toks = [str(x) for x in args]
        elif isinstance(args, str):
            toks = args.split()
        else:
            return None
        if not toks:
            return None
        cmd0 = os.path.basename(toks[0]).lower()
        if cmd0 not in ("ptxas", "nvcc"):
            return None
        if len(toks) == 2 and toks[1] in ("--version", "-V"):
            return "version"
        return "compile"

    def _record(args: Any) -> None:
        kind = _classify_cmd(args)
        if kind == "version":
            counter["version_probes"] += 1
        elif kind == "compile":
            counter["ptxas_calls"] += 1
            counter["compile_cmds"].append(str(args)[:200])

    def _guarded_run(args: Any, *a: Any, **kw: Any) -> Any:
        _record(args)
        return orig_run(args, *a, **kw)

    def _guarded_check_output(args: Any, *a: Any, **kw: Any) -> Any:
        _record(args)
        return orig_check_output(args, *a, **kw)

    class _GuardedPopen(orig_popen):  # type: ignore[misc,valid-type]
        def __init__(self, args: Any, *a: Any, **kw: Any) -> None:
            _record(args)
            super().__init__(args, *a, **kw)

    subprocess.run = _guarded_run  # type: ignore[assignment]
    subprocess.check_output = _guarded_check_output  # type: ignore[assignment]
    subprocess.Popen = _GuardedPopen  # type: ignore[misc,assignment]
    return counter


def _discover_data_paths(data_dir: Path) -> tuple[list[Path], Path, Path, Path]:
    """Locate FineWeb shards, LAMBADA JSON, and exact ``ref_bench`` WikiText-103 .npy (with legacy fallback)."""
    fw_dir = data_dir / "fineweb10b_gpt2"
    if not fw_dir.is_dir():
        fw_dir = data_dir
    train_shards = sorted(fw_dir.glob("fineweb_train_*.bin"))
    if not train_shards:
        raise FileNotFoundError(f"No fineweb_train_*.bin shards found under {fw_dir}")
    val_shard = fw_dir / "fineweb_val_000000.bin"
    if not val_shard.is_file():
        raise FileNotFoundError(f"Missing {val_shard}")

    eval_dir = data_dir / "eval"
    if not eval_dir.is_dir():
        eval_dir = data_dir
    lam_json = eval_dir / "lambada_openai_gpt2.json"
    if not lam_json.is_file():
        raise FileNotFoundError(f"Missing {lam_json}")

    wt_ref_npy = eval_dir / "wikitext103_raw_val_ref_gpt2.npy"
    wt_legacy_npy = eval_dir / "wikitext103_raw_val_gpt2.npy"
    if wt_ref_npy.is_file():
        wt_npy = wt_ref_npy
    elif wt_legacy_npy.is_file():
        print(
            f"  [WARN] {wt_ref_npy.name} not found under {eval_dir}; "
            f"falling back to legacy {wt_legacy_npy.name} (run cache_fineweb10b_modal.py to update Volume)",
            flush=True,
        )
        wt_npy = wt_legacy_npy
    else:
        raise FileNotFoundError(f"Missing {wt_ref_npy} (and fallback {wt_legacy_npy})")
    return train_shards, val_shard, lam_json, wt_npy


def _train_arm_wsd(
    *,
    arm: str,
    meta: Mapping[str, Any],
    train_shards: list[Path],
    val_shard: Path,
    lambada_items: list[dict[str, Any]],
    wt103_tokens: np.ndarray,
    out_dir: Path,
    warmup_steps: int,
    stable_end_step: int,
    max_steps: int,
    eval_steps: set[int],
    full_val_batches: int,
    fast_val_batches: int,
    ema_update_every: int,
    polyak_window_size: int,
    seed: int,
    consume_lookahead: bool,
    log_every: int,
    run_kahan_branch: bool,
    enable_kahan_edm2: bool,
    trunk_ckpt_every: int,
    lambada_bs: int,
    wt103_bs: int,
    lm_head_chunk_tokens: int | None = None,
    vol_commit_fn: Any | None = None,
    async_ckpt: bool = True,
) -> dict[str, Any]:
    """Execute shared-trunk WSD + forked C0/C1 (SR ± EMA) & C2/C3 (Tail-Kahan ± EMA) for one precision arm."""
    import sleek
    from eval_gpt2_124m_exact import (
        FineWebValEvaluator,
        GPT2ExactFP32Engine,
        eval_state_dict,
    )
    from gpt2_124m_sleek import (
        MAX_LR,
        SEQ_LEN,
        VOCAB_PADDED,
        VOCAB_SIZE,
        BinShardReader,
        GPT2Config,
        build_gpt2_124m_trainer,
        to_gpt2_ref_numpy_dict,
        wsd_1_sqrt_lr,
    )
    from host_polyak_ema import HostPolyakEMA

    t_arm0 = time.perf_counter()
    out_root = Path(out_dir)
    arm_dir = out_root / f"arm_{arm}"
    out_root.mkdir(parents=True, exist_ok=True)
    arm_dir.mkdir(parents=True, exist_ok=True)

    resume_plan = _plan_arm_resume(
        out_root,
        arm,
        stable_end_step=stable_end_step,
        max_steps=max_steps,
        run_kahan_branch=run_kahan_branch,
    )
    if resume_plan["arm_done"]:
        print(
            f"  [RESUME SKIP {arm}] Arm already complete -> {resume_plan['arm_result_path']}",
            flush=True,
        )
        return json.loads(Path(resume_plan["arm_result_path"]).read_text(encoding="utf-8"))

    batch_size = int(meta["batch_size"])
    micro_steps = int(meta["micro_steps"])
    chunk_size = int(meta["chunk_size"])
    recompute_logits = bool(meta["recompute_logits"])
    val_batch_size = int(meta["val_batch_size"])
    val_chunk_size = int(meta["val_chunk_size"])
    enable_pdl = bool(meta["enable_pdl"])
    attn_nondet_dq = bool(meta.get("attn_nondet_dq", False))
    attn_fwd_cta_group = meta.get("attn_fwd_cta_group", None)
    attn_bwd_persistent = meta.get("attn_bwd_persistent", None)
    model_target = str(meta["model_target"])
    zipsr_target = str(meta["zipsr_target"])
    decay_steps = max(1, int(max_steps) - int(stable_end_step))
    tokens_per_step = batch_size * SEQ_LEN * micro_steps

    cfg = GPT2Config(
        precision_mode=arm,
        chunk_size=chunk_size,
        recompute_logits=recompute_logits,
    )
    eval_cfg = GPT2Config(
        precision_mode="bf16",
        chunk_size=val_chunk_size,
        recompute_logits=True,
    )

    trainer = build_gpt2_124m_trainer(
        cfg,
        batch_size=batch_size,
        micro_steps=micro_steps,
        single_graph_micro_steps=True,
        emb_state_fp32=True,
        cautious_2d_only=True,
        allow_tail_kahan=True,
        weight_mode="bf16_sr_noeco",
        act_grad_dtype="bfloat16",
        enable_pdl=enable_pdl,
        attn_nondet_dq=attn_nondet_dq,
        attn_fwd_cta_group=attn_fwd_cta_group,
        attn_bwd_persistent=attn_bwd_persistent,
        use_wsd_schedule=False,  # Driven explicitly with configurable warmup/stable/decay
        seed=seed,
        device="cuda",
        target=model_target,
        zipsr_target=zipsr_target,
        name=f"gpt2_124m_{arm}_wsd",
    )
    trainer.lr_schedule = lambda s0: wsd_1_sqrt_lr(
        s0 + 1,
        max_lr=MAX_LR,
        warmup_steps=warmup_steps,
        stable_end_step=stable_end_step,
        decay_steps=decay_steps,
    )

    # Parity Fix #2: 0-VRAM shallow view replacing wte.weight & wpe.weight with FP32 masters
    fp32_emb_params = _make_fp32_emb_params_view(trainer)
    for emb_nm in ("wte.weight", "wpe.weight"):
        assert str(fp32_emb_params[emb_nm].dtype.name) == "float32", (
            f"Expected FP32 master view for {emb_nm}, got {fp32_emb_params[emb_nm].dtype.name}"
        )

    fw_eval = FineWebValEvaluator(
        batch_size=val_batch_size,
        cfg=eval_cfg,
        device="cuda",
        enable_pdl=enable_pdl,
    )
    fp32_eng = GPT2ExactFP32Engine(
        cfg=eval_cfg,
        device="cuda",
        target=model_target,
        lm_head_chunk_tokens=lm_head_chunk_tokens,
    )
    # Match ref_bench's exact BS=16 consume_lookahead=True token stream (FineWebValEvaluator packs 4x -> BS=64)
    val_reader_bs = (
        VAL_BATCH_SIZE
        if (val_batch_size >= VAL_BATCH_SIZE and (val_batch_size % VAL_BATCH_SIZE) == 0)
        else val_batch_size
    )
    val_reader = BinShardReader([val_shard], val_reader_bs, SEQ_LEN, consume_lookahead=True)

    train_summary = trainer.summary()
    graph_info = trainer.graph_info()
    print(f"\n=== [{arm}] TRAINER READY ===", flush=True)
    print(trainer.explain(), flush=True)
    print(
        f"  targets: model={model_target} zipsr={zipsr_target} hw_cvt_rs={trainer.optimizer.uses_hw_bf16_sr} "
        f"| tokens/step={tokens_per_step:,} | graph_nodes={graph_info['graph_nodes']} "
        f"pdl_edges={graph_info['pdl_edges']} | val_bs={val_batch_size}(reader={val_reader_bs}) "
        f"lam_bs={lambada_bs} wt_bs={wt103_bs} lm_chunk={fp32_eng.lm_head_chunk_tokens}",
        flush=True,
    )

    def _eval_and_log(
        branch_name: str,
        variant: str,
        sd_f32: Mapping[str, np.ndarray],
        step_num: int,
        *,
        is_final: bool,
        records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        v_batches = full_val_batches if (step_num in (stable_end_step, max_steps) or is_final) else fast_val_batches
        wt_in = wt103_tokens if (step_num == max_steps or is_final) else None
        ev = eval_state_dict(
            sd_f32,
            val_reader=val_reader,
            val_batches=v_batches,
            lambada_items=lambada_items,
            wt103_tokens=wt_in,
            device="cuda",
            lambada_bs=lambada_bs,
            wt103_bs=wt103_bs,
            cfg=eval_cfg,
            fp32_engine=fp32_eng,
            fw_evaluator=fw_eval,
        )
        rec = {
            "arm": arm,
            "branch": branch_name,
            "variant": variant,
            "step": int(step_num),
            "timestamp_utc": _now_utc_iso(),
            **ev,
        }
        records.append(rec)
        _append_jsonl(arm_dir / "annealing_eval.jsonl", rec)
        print(
            f"  [EVAL {arm}/{branch_name}:{variant} s={step_num}] "
            f"fw_val={ev.get('fineweb_val_loss', 0.0):.5f} "
            f"lam_ppl={ev.get('lambada_ppl', 0.0):.4f} "
            f"lam_hits={ev.get('lambada_exact_hits', 0)}/{ev.get('lambada_examples', 0)} "
            f"wt103={ev.get('wikitext103_val_ppl')} wall={ev.get('eval_wall_s', 0.0)}s",
            flush=True,
        )
        return rec

    def _run_segment(
        *,
        branch_name: str,
        reader: BinShardReader,
        start_step: int,
        end_step: int,
        seg_eval_steps: set[int],
        enable_polyak: bool,
        enable_edm2: bool,
        check_kahan_nonzero_at: int | None = None,
        periodic_ckpt_every: int = 0,
        periodic_ckpt_prefix: str | None = None,
        ema_save_prefix: str | None = None,
    ) -> dict[str, Any]:
        seg_t0 = time.perf_counter()
        ema_pw: HostPolyakEMA | None = None
        ema_ed: HostPolyakEMA | None = None
        if enable_polyak or enable_edm2:
            seg_len = max(1, end_step - start_step + 1)
            eff_every = min(int(ema_update_every), seg_len)
            # Align start so step `end_step` (e.g. 4000) is always captured when seg_len is a multiple of eff_every
            ema_start = start_step + (eff_every - 1) if (eff_every > 1 and (seg_len % eff_every) == 0) else start_step
            n_snaps = (end_step - ema_start) // eff_every + 1
            # When n_snaps <= polyak_window_size (e.g. 300 <= 300), online mode="polyak" is algebraically
            # identical to mode="polyak_window" while using ~1.1 GiB host RAM instead of ~95 GiB!
            pw_mode = "polyak" if n_snaps <= int(polyak_window_size) else "polyak_window"
            if enable_polyak:
                ema_pw = HostPolyakEMA(
                    fp32_emb_params,
                    mode=pw_mode,
                    window_size=int(polyak_window_size),
                    restore_row_rms=True,
                    emb_param_names=("wte.weight", "wpe.weight"),
                    start_step=ema_start,
                    update_every=eff_every,
                    use_background_thread=True,
                    pin_memory=True,
                )
            if enable_edm2:
                ema_ed = HostPolyakEMA(
                    fp32_emb_params,
                    mode="edm2_power",
                    sigma_rel=0.10,
                    restore_row_rms=True,
                    emb_param_names=("wte.weight", "wpe.weight"),
                    start_step=ema_start,
                    update_every=eff_every,
                    use_background_thread=True,
                    pin_memory=True,
                )

        prefetch = _StepBatchPrefetcher(
            reader,
            start_step=start_step,
            end_step=end_step,
            micro_steps=micro_steps,
            vocab_padded=VOCAB_PADDED,
            queue_size=4,
        )
        step_ms_list: list[float] = []
        eval_records: list[dict[str, Any]] = []
        last_reader_state = reader.state_dict()
        last_loss = float("nan")
        hotswap_audit: dict[str, Any] | None = None
        saved_ema_ckpts: dict[str, str] = {}
        ema_midpoint = (start_step + end_step) // 2

        ckpt_writer = _AsyncCheckpointWriter(enabled=bool(async_ckpt))

        try:
            for expected_step in range(start_step, end_step + 1):
                step_num, batches, r_state = prefetch.next_step()
                assert step_num == expected_step, f"Prefetch step mismatch {step_num} != {expected_step}"
                last_reader_state = r_state

                if ema_pw is not None:
                    ema_pw.wait_dtoh_on_stream()
                if ema_ed is not None:
                    ema_ed.wait_dtoh_on_stream()

                need_log = (
                    (step_num % log_every == 0)
                    or step_num in (start_step, end_step)
                    or step_num in seg_eval_steps
                )
                t_s = time.perf_counter()
                loss_val = trainer.step(batches, return_loss=need_log)
                if ema_pw is not None:
                    ema_pw.update(step=step_num)
                if ema_ed is not None:
                    ema_ed.update(step=step_num)

                if need_log:
                    sleek.cuda.synchronize()
                    assert loss_val is not None and math.isfinite(loss_val), (
                        f"Non-finite loss in {arm}/{branch_name} at step {step_num}: {loss_val}"
                    )
                    last_loss = float(loss_val)
                step_ms = (time.perf_counter() - t_s) * 1000.0
                step_ms_list.append(step_ms)

                if check_kahan_nonzero_at is not None and step_num == check_kahan_nonzero_at:
                    sleek.cuda.synchronize()
                    cq_arr = trainer.optimizer.kahan_q_arena.storage("c_q").cpu().numpy()
                    nz = int(np.count_nonzero(cq_arr))
                    assert nz > 0, f"Tail-Kahan c_q remained all-zero at step {step_num}!"
                    hotswap_audit = {
                        "verified_step": int(step_num),
                        "kahan_active": bool(trainer.optimizer.kahan_active),
                        "nonzero_c_q_elements": nz,
                        "total_c_q_elements": int(cq_arr.size),
                    }
                    print(f"  [HOTSWAP VERIFIED {arm}/{branch_name}] {json.dumps(hotswap_audit)}", flush=True)

                if need_log:
                    gn = float(trainer.optimizer.grad_norm())
                    med_ms = statistics.median(step_ms_list[-min(50, len(step_ms_list)) :])
                    tok_s = tokens_per_step / max(1e-6, med_ms / 1000.0)
                    tel = {
                        "timestamp_utc": _now_utc_iso(),
                        "arm": arm,
                        "branch": branch_name,
                        "step": int(step_num),
                        "train_loss": round(last_loss, 6),
                        "lr": round(float(trainer.lr), 8),
                        "grad_norm": round(gn, 6),
                        "kahan_active": bool(trainer.optimizer.kahan_active),
                        "step_ms": round(med_ms, 2),
                        "tok_per_s": round(tok_s, 1),
                    }
                    _append_jsonl(arm_dir / "telemetry.jsonl", tel)
                    print(
                        f"  [{arm}/{branch_name} s={step_num:04d}/{end_step}] loss={last_loss:.5f} "
                        f"lr={trainer.lr:.6f} gn={gn:.4f} kh={int(trainer.optimizer.kahan_active)} "
                        f"ms={med_ms:.1f} tok/s={tok_s:,.0f}",
                        flush=True,
                    )

                # Periodic atomic trunk checkpointing + volume commit (offloaded asynchronously to background thread)
                if (
                    periodic_ckpt_every > 0
                    and periodic_ckpt_prefix is not None
                    and step_num % periodic_ckpt_every == 0
                    and step_num < end_step
                ):
                    p_ckpt = out_root / f"{periodic_ckpt_prefix}_s{step_num:04d}.npz"
                    ckpt_writer.submit_trainer(
                        trainer,
                        p_ckpt,
                        meta={
                            "arm": arm,
                            "branch": branch_name,
                            "step": int(step_num),
                            "reader_state": last_reader_state,
                            "seed": int(seed),
                        },
                        vol_commit_fn=vol_commit_fn,
                    )

                if step_num in seg_eval_steps:
                    sleek.cuda.synchronize()
                    is_fin = step_num == end_step
                    # Parity Fix #2: evaluate full FP32 wte/wpe master weights for raw as well as EMA!
                    raw_sd = to_gpt2_ref_numpy_dict(fp32_emb_params, cfg)
                    _eval_and_log(branch_name, "raw", raw_sd, step_num, is_final=is_fin, records=eval_records)

                    if ema_pw is not None and ema_pw.sample_count > 0:
                        pw_sd = to_gpt2_ref_numpy_dict(ema_pw.get_ema_params_f32(), cfg)
                        _eval_and_log(
                            branch_name,
                            "polyak_window_fp32",
                            pw_sd,
                            step_num,
                            is_final=is_fin,
                            records=eval_records,
                        )
                        if is_fin:
                            _eval_and_log(
                                branch_name,
                                "polyak_window_bf16_2d",
                                _round_2d_trunk_to_bf16_sd(pw_sd),
                                step_num,
                                is_final=True,
                                records=eval_records,
                            )
                            if ema_save_prefix is not None:
                                pw_path = out_root / f"{ema_save_prefix}_polyak_window_fp32_s{step_num:04d}.npz"
                                _atomic_save_weights_npz(
                                    pw_path,
                                    pw_sd,
                                    meta={"arm": arm, "branch": branch_name, "variant": "polyak_window_fp32", "step": int(step_num)},
                                )
                                saved_ema_ckpts["polyak_window_fp32"] = str(pw_path.name)
                                print(
                                    f"  [EMA CKPT SAVED] {pw_path.name} ({pw_path.stat().st_size / (1 << 20):.1f} MiB)",
                                    flush=True,
                                )

                    if ema_ed is not None and ema_ed.sample_count > 0 and (
                        is_fin or step_num == ema_midpoint
                    ):
                        ed_sd = to_gpt2_ref_numpy_dict(ema_ed.get_ema_params_f32(), cfg)
                        _eval_and_log(
                            branch_name,
                            "edm2_power_fp32",
                            ed_sd,
                            step_num,
                            is_final=is_fin,
                            records=eval_records,
                        )
                        if is_fin:
                            _eval_and_log(
                                branch_name,
                                "edm2_power_bf16_2d",
                                _round_2d_trunk_to_bf16_sd(ed_sd),
                                step_num,
                                is_final=True,
                                records=eval_records,
                            )
                            if ema_save_prefix is not None:
                                ed_path = out_root / f"{ema_save_prefix}_edm2_power_fp32_s{step_num:04d}.npz"
                                _atomic_save_weights_npz(
                                    ed_path,
                                    ed_sd,
                                    meta={"arm": arm, "branch": branch_name, "variant": "edm2_power_fp32", "step": int(step_num)},
                                )
                                saved_ema_ckpts["edm2_power_fp32"] = str(ed_path.name)
                                print(
                                    f"  [EMA CKPT SAVED] {ed_path.name} ({ed_path.stat().st_size / (1 << 20):.1f} MiB)",
                                    flush=True,
                                )
        finally:
            prefetch.close()
            if ema_pw is not None:
                ema_pw.close()
            if ema_ed is not None:
                ema_ed.close()
            ckpt_writer.close()

        sleek.cuda.synchronize()
        reader.load_state_dict(last_reader_state)
        med_ms = (
            statistics.median(step_ms_list[3:])
            if len(step_ms_list) > 6
            else (statistics.median(step_ms_list) if step_ms_list else 0.0)
        )
        return {
            "branch": branch_name,
            "start_step": int(start_step),
            "end_step": int(end_step),
            "last_train_loss": round(last_loss, 6),
            "median_step_ms": round(med_ms, 2),
            "median_tok_per_s": round(tokens_per_step / max(1e-6, med_ms / 1000.0), 1),
            "wall_s": round(time.perf_counter() - seg_t0, 2),
            "reader_state_end": last_reader_state,
            "hotswap_audit": hotswap_audit,
            "saved_ema_ckpts": saved_ema_ckpts,
            "evals": eval_records,
        }

    # 1. Shared Trunk: steps 1..stable_end_step (bf16_sr_noeco), with idempotent resume!
    ckpt_trunk_path = out_root / f"ckpt_{arm}_trunk_s{stable_end_step:04d}.npz"
    trunk_reader = BinShardReader(train_shards, batch_size, SEQ_LEN, consume_lookahead=consume_lookahead)
    trunk_evals = {s for s in eval_steps if 1 <= s <= stable_end_step}
    wte_pad_checks: dict[str, dict[str, float]] = {}

    if resume_plan["trunk_done"]:
        existing_trunk_ckpt = Path(resume_plan["trunk_ckpt_path"])
        ckpt_trunk_path = existing_trunk_ckpt
        loaded_trunk_meta = trainer.load(existing_trunk_ckpt)
        assert int(trainer.step_count) == int(stable_end_step), (
            f"Expected step_count={stable_end_step} after trunk resume, got {trainer.step_count}"
        )
        trunk_res = _reconstruct_branch_result(
            arm_dir,
            arm,
            "Trunk",
            start_step=1,
            end_step=stable_end_step,
            ckpt_meta=loaded_trunk_meta,
        )
        if trunk_res.get("reader_state_end") is None and "reader_state" in loaded_trunk_meta:
            trunk_res["reader_state_end"] = loaded_trunk_meta["reader_state"]
        wte_pad_checks[f"s{stable_end_step}"] = _assert_wte_pad_zero(
            trainer, fp32_emb_params, vocab_size=VOCAB_SIZE, stage=f"{arm}/Trunk(resumed s={stable_end_step})"
        )
        print(
            f"  [RESUME SKIP {arm}/Trunk] Loaded completed {existing_trunk_ckpt.name} (step={stable_end_step})",
            flush=True,
        )
    else:
        trunk_start = 1
        if resume_plan["trunk_ckpt_path"] is not None and int(resume_plan["trunk_resume_step"]) > 0:
            partial_ckpt = Path(resume_plan["trunk_ckpt_path"])
            partial_meta = trainer.load(partial_ckpt)
            resumed_step = int(resume_plan["trunk_resume_step"])
            assert int(trainer.step_count) == resumed_step, (
                f"Expected step_count={resumed_step} after partial trunk resume, got {trainer.step_count}"
            )
            trunk_reader.load_state_dict(partial_meta["reader_state"])
            trunk_start = resumed_step + 1
            print(
                f"  [RESUME {arm}/Trunk] Loaded {partial_ckpt.name}; resuming steps {trunk_start}..{stable_end_step}",
                flush=True,
            )

        trunk_res = _run_segment(
            branch_name="Trunk",
            reader=trunk_reader,
            start_step=trunk_start,
            end_step=stable_end_step,
            seg_eval_steps={s for s in trunk_evals if s >= trunk_start},
            enable_polyak=False,
            enable_edm2=False,
            periodic_ckpt_every=int(trunk_ckpt_every),
            periodic_ckpt_prefix=f"ckpt_{arm}_trunk",
        )
        # Verify padded vocab rows stayed identically 0.0 in BOTH BF16 live and FP32 master!
        wte_pad_checks[f"s{stable_end_step}"] = _assert_wte_pad_zero(
            trainer, fp32_emb_params, vocab_size=VOCAB_SIZE, stage=f"{arm}/Trunk(s={stable_end_step})"
        )

        # Save step-3400 trunk checkpoint atomically (zero-pickle .npz) + commit immediately
        _atomic_save_trainer(
            trainer,
            ckpt_trunk_path,
            meta={
                "arm": arm,
                "branch": "Trunk",
                "step": int(stable_end_step),
                "reader_state": trunk_res["reader_state_end"],
                "seed": int(seed),
            },
        )
        _atomic_write_json(arm_dir / f"branch_{arm}_Trunk.json", trunk_res)
        print(
            f"  [CKPT SAVED] {ckpt_trunk_path.name} ({ckpt_trunk_path.stat().st_size / (1 << 20):.1f} MiB)",
            flush=True,
        )
        if callable(vol_commit_fn):
            vol_commit_fn()

    branches: dict[str, Any] = {"Trunk": trunk_res}

    # 2. Branch C0_C1 (steps stable_end_step+1 .. max_steps, bf16_sr_noeco + HostPolyakEMA polyak_window & edm2_power)
    if max_steps > stable_end_step:
        decay_evals = {s for s in eval_steps if stable_end_step < s <= max_steps}
        decay_evals.add(max_steps)

        if resume_plan["c0_c1_done"]:
            c0_ckpt = Path(resume_plan["c0_ckpt_path"])
            c0_meta = _read_npz_checkpoint_meta(c0_ckpt)
            branches["C0_C1_sr"] = _reconstruct_branch_result(
                arm_dir,
                arm,
                "C0_C1_sr",
                start_step=stable_end_step + 1,
                end_step=max_steps,
                ckpt_meta=c0_meta,
            )
            print(
                f"  [RESUME SKIP {arm}/C0_C1_sr] Found completed {c0_ckpt.name} (step={max_steps})",
                flush=True,
            )
        else:
            c01_reader = BinShardReader(train_shards, batch_size, SEQ_LEN, consume_lookahead=consume_lookahead)
            c01_reader.load_state_dict(trunk_res["reader_state_end"])
            branches["C0_C1_sr"] = _run_segment(
                branch_name="C0_C1_sr",
                reader=c01_reader,
                start_step=stable_end_step + 1,
                end_step=max_steps,
                seg_eval_steps=decay_evals,
                enable_polyak=True,
                enable_edm2=True,
                ema_save_prefix=f"ckpt_{arm}_c1",
            )
            wte_pad_checks[f"c0_c1_s{max_steps}"] = _assert_wte_pad_zero(
                trainer, fp32_emb_params, vocab_size=VOCAB_SIZE, stage=f"{arm}/C0_C1_sr(s={max_steps})"
            )
            c0_path = out_root / f"ckpt_{arm}_c0_raw_s{max_steps:04d}.npz"
            _atomic_save_trainer(
                trainer,
                c0_path,
                meta={"arm": arm, "branch": "C0_C1_sr", "step": int(max_steps)},
            )
            _atomic_write_json(arm_dir / f"branch_{arm}_C0_C1_sr.json", branches["C0_C1_sr"])
            print(
                f"  [CKPT SAVED] {c0_path.name} ({c0_path.stat().st_size / (1 << 20):.1f} MiB)",
                flush=True,
            )
            # Commit immediately after C0_C1_sr (raw ckpt + final EMA weights-only .npz + branch json)
            if callable(vol_commit_fn):
                vol_commit_fn()

        # 3. Branch C2_C3 (reload step-3400 checkpoint -> activate Tail-Kahan _kh1 -> recapture single CUDAGraph)
        if run_kahan_branch:
            if resume_plan["c2_c3_done"]:
                c2_ckpt = Path(resume_plan["c2_ckpt_path"])
                c2_meta = _read_npz_checkpoint_meta(c2_ckpt)
                branches["C2_C3_kahan"] = _reconstruct_branch_result(
                    arm_dir,
                    arm,
                    "C2_C3_kahan",
                    start_step=stable_end_step + 1,
                    end_step=max_steps,
                    ckpt_meta=c2_meta,
                )
                print(
                    f"  [RESUME SKIP {arm}/C2_C3_kahan] Found completed {c2_ckpt.name} (step={max_steps})",
                    flush=True,
                )
            else:
                t_hs = time.perf_counter()
                loaded_meta = trainer.load(ckpt_trunk_path)
                assert int(trainer.step_count) == int(stable_end_step), (
                    f"Expected step_count={stable_end_step} after load, got {trainer.step_count}"
                )
                swapped = trainer.optimizer.activate_tail_kahan()
                assert swapped and trainer.optimizer.kahan_active, "Tail-Kahan activation failed!"
                # Recapture single CUDAGraph with _kh1 kernel node (warmup=0 -> 0 extra steps, 0 weight mutation!)
                trainer.runner.capture_single_accum_step(
                    trainer.optimizer,
                    micro_batch_slots=trainer.micro_batch_slots,
                    warmup=0,
                )
                if enable_pdl and trainer.runner.full_accum_graph is not None:
                    trainer._upgrade_graph_pdl(trainer.runner.full_accum_graph)
                hs_ms = (time.perf_counter() - t_hs) * 1000.0
                print(
                    f"  [HOTSWAP {arm}] Reloaded s={stable_end_step} + activated _kh1 + recaptured single CUDAGraph "
                    f"in {hs_ms:.1f} ms (pdl_edges={trainer.graph_info()['pdl_edges']})",
                    flush=True,
                )

                c23_reader = BinShardReader(train_shards, batch_size, SEQ_LEN, consume_lookahead=consume_lookahead)
                c23_reader.load_state_dict(loaded_meta["reader_state"])
                check_step = min(max_steps, stable_end_step + 2)
                branches["C2_C3_kahan"] = _run_segment(
                    branch_name="C2_C3_kahan",
                    reader=c23_reader,
                    start_step=stable_end_step + 1,
                    end_step=max_steps,
                    seg_eval_steps=decay_evals,
                    enable_polyak=True,
                    enable_edm2=bool(enable_kahan_edm2),
                    check_kahan_nonzero_at=check_step,
                    ema_save_prefix=f"ckpt_{arm}_c3",
                )
                wte_pad_checks[f"c2_c3_s{max_steps}"] = _assert_wte_pad_zero(
                    trainer, fp32_emb_params, vocab_size=VOCAB_SIZE, stage=f"{arm}/C2_C3_kahan(s={max_steps})"
                )
                c2_path = out_root / f"ckpt_{arm}_c2_kahan_s{max_steps:04d}.npz"
                _atomic_save_trainer(
                    trainer,
                    c2_path,
                    meta={"arm": arm, "branch": "C2_C3_kahan", "step": int(max_steps)},
                )
                _atomic_write_json(arm_dir / f"branch_{arm}_C2_C3_kahan.json", branches["C2_C3_kahan"])
                print(
                    f"  [CKPT SAVED] {c2_path.name} ({c2_path.stat().st_size / (1 << 20):.1f} MiB)",
                    flush=True,
                )
                if callable(vol_commit_fn):
                    vol_commit_fn()

    final_pad = _assert_wte_pad_zero(
        trainer, fp32_emb_params, vocab_size=VOCAB_SIZE, stage=f"{arm}/final(s={max_steps})"
    )
    wte_pad_checks["final"] = final_pad

    # Extract final-step endpoints summary
    endpoints: dict[str, Any] = {}
    for b_key, b_rec in branches.items():
        for ev in b_rec.get("evals", []):
            if int(ev["step"]) == int(max_steps):
                endpoints[f"{b_key}:{ev['variant']}"] = ev

    fw_eval.close()
    fp32_eng.close()
    trainer.close()
    sleek.cuda.empty_cache()

    arm_result = {
        "arm": arm,
        "precision_mode": arm,
        "model_target": model_target,
        "zipsr_target": zipsr_target,
        "batch_size": batch_size,
        "micro_steps": micro_steps,
        "tokens_per_step": tokens_per_step,
        "chunk_size": chunk_size,
        "recompute_logits": recompute_logits,
        "warmup_steps": int(warmup_steps),
        "stable_end_step": int(stable_end_step),
        "max_steps": int(max_steps),
        "wte_pad_max_abs": final_pad["wte_live_bf16_pad_max_abs"],
        "wte_fp32_master_pad_max_abs": final_pad["wte_fp32_master_pad_max_abs"],
        "wte_pad_checks": wte_pad_checks,
        "graph_info": graph_info,
        "trainer_summary": train_summary,
        "branches": branches,
        "final_endpoints": endpoints,
        "arm_wall_s": round(time.perf_counter() - t_arm0, 2),
    }
    _atomic_write_json(arm_dir / f"result_{arm}.json", arm_result)
    if callable(vol_commit_fn):
        vol_commit_fn()
    return arm_result


def _setup_airgapped_worker_env(bundle_dir: Path) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    """Extract bundle kernel caches into a temp dir, load libcute_dsl_runtime.so, and arm offline guards."""
    broot = Path(bundle_dir)
    meta = json.loads((broot / "bundle_meta.json").read_text(encoding="utf-8"))
    cute_so = _resolve_cute_runtime_lib(broot)
    if cute_so is not None:
        ctypes.CDLL(str(cute_so), mode=ctypes.RTLD_GLOBAL)

    work_cache = Path(tempfile.mkdtemp(prefix="sleek_gpt2_cache_"))
    try:
        with tarfile.open(broot / "kernel_cache.tar.gz", "r:gz") as tf:
            tf.extractall(work_cache, filter="data")

        os.environ["SLEEK_PTX_CUBIN_CACHE"] = str(work_cache / "ptx_cache")
        os.environ["SLEEK_HOME"] = str(work_cache / "sleek_home")
        if cute_so is not None:
            os.environ["SLEEK_RUNTIME_LIBS"] = str(cute_so)
        os.environ["SLEEK_TARGET"] = str(meta["model_target"])
        os.environ["SLEEK_PTX_OFFLINE"] = "1"
        os.environ["SLEEK_AOT_OFFLINE"] = "1"
        os.environ["SLEEK_PRECOMPILED_ONLY"] = "1"
        os.environ["SLEEK_PRECOMPILED_DSL_VERSION"] = str(meta.get("dsl_version", "4.9.0"))
        os.environ["SLEEK_DSL_BLOCK"] = "torch"

        guard = _install_ptxas_guard()
        if "torch" in sys.modules:
            raise RuntimeError("Zero-PyTorch invariant violated at worker start!")

        from sleek import _hosted_launch

        if cute_so is not None and not _hosted_launch._LIBS:
            _hosted_launch._LIBS.append(ctypes.CDLL(str(cute_so), mode=ctypes.RTLD_GLOBAL))
        return meta, work_cache, guard
    except Exception:
        shutil.rmtree(work_cache, ignore_errors=True)
        raise


def run_worker(
    bundle_dir: Path,
    *,
    data_dir: Path,
    out_dir: Path,
    arms: Sequence[str] | None = None,
    warmup_steps: int = 200,
    stable_end_step: int = 3400,
    max_steps: int = 4000,
    eval_steps: Sequence[int] = DEFAULT_ANNEAL_EVAL_STEPS,
    full_val_batches: int = FULL_VAL_BATCHES,
    fast_val_batches: int = FAST_VAL_BATCHES,
    ema_update_every: int = 2,
    polyak_window_size: int = 300,
    seed: int = 42,
    consume_lookahead: bool = False,
    log_every: int = 50,
    run_kahan_branch: bool = True,
    enable_kahan_edm2: bool = False,
    trunk_ckpt_every: int = 1000,
    lambada_bs: int = DEFAULT_B200_LAMBADA_BS,
    wt103_bs: int = DEFAULT_B200_WT103_BS,
    lm_head_chunk_tokens: int | None = None,
    vol_commit_fn: Any | None = None,
    vol_reload_fn: Any | None = None,
) -> dict[str, Any]:
    """Execute air-gapped zero-PyTorch GPT-2 124M WSD parity run from precompiled bundle."""
    t0_all = time.perf_counter()
    if callable(vol_reload_fn):
        vol_reload_fn()
    meta, work_cache, guard = _setup_airgapped_worker_env(Path(bundle_dir))
    try:
        import eval_gpt2_124m_exact as ev_mod
        import sleek
        from sleek import cuda

        props = cuda.get_device_properties()
        drv = cuda.driver_version()
        print(
            f"=== GPT-2 124M WSD WORKER (AIR-GAPPED) ===\n"
            f"  GPU: {props.name} (sm_{props.major}{props.minor}, {props.total_memory / (1 << 30):.1f} GiB, "
            f"driver {drv[0]}.{drv[1]})\n"
            f"  Bundle: model={meta['model_target']} zipsr={meta['zipsr_target']} "
            f"BS={meta['batch_size']}x{meta['micro_steps']} cs={meta['chunk_size']} "
            f"recompute_logits={meta['recompute_logits']} val_bs={meta['val_batch_size']} "
            f"lam_bs={lambada_bs} wt_bs={wt103_bs} trunk_ckpt_every={trunk_ckpt_every} "
            f"kahan_edm2={enable_kahan_edm2}",
            flush=True,
        )

        train_shards, val_shard, lam_json, wt_npy = _discover_data_paths(Path(data_dir))
        lambada_items = ev_mod.load_lambada_openai_json(lam_json)
        wt103_tokens = ev_mod.load_wikitext103_tokens_npy(wt_npy)
        print(
            f"  Data: {len(train_shards)} train shards, val={val_shard.name}, "
            f"lambada={len(lambada_items)} items, wt103={wt_npy.name} ({int(wt103_tokens.size):,} tokens)",
            flush=True,
        )

        run_arms = tuple(arms) if arms else tuple(meta["arms"])
        arm_results: dict[str, Any] = {}
        for arm in run_arms:
            if arm not in meta["arms"]:
                raise ValueError(f"Arm {arm!r} was not precompiled in bundle (available: {meta['arms']})")
            arm_results[arm] = _train_arm_wsd(
                arm=arm,
                meta=meta,
                train_shards=train_shards,
                val_shard=val_shard,
                lambada_items=lambada_items,
                wt103_tokens=wt103_tokens,
                out_dir=Path(out_dir),
                warmup_steps=warmup_steps,
                stable_end_step=stable_end_step,
                max_steps=max_steps,
                eval_steps={int(s) for s in eval_steps},
                full_val_batches=full_val_batches,
                fast_val_batches=fast_val_batches,
                ema_update_every=ema_update_every,
                polyak_window_size=polyak_window_size,
                seed=seed,
                consume_lookahead=consume_lookahead,
                log_every=log_every,
                run_kahan_branch=run_kahan_branch,
                enable_kahan_edm2=enable_kahan_edm2,
                trunk_ckpt_every=trunk_ckpt_every,
                lambada_bs=lambada_bs,
                wt103_bs=wt103_bs,
                lm_head_chunk_tokens=lm_head_chunk_tokens,
                vol_commit_fn=vol_commit_fn,
            )

        if "torch" in sys.modules:
            raise RuntimeError("Zero-PyTorch invariant violated during worker run!")
        if guard["ptxas_calls"] != 0:
            raise RuntimeError(
                f"Air-gapped invariant violated: ptxas/nvcc compiled {guard['ptxas_calls']} time(s): {guard['compile_cmds']}"
            )

        elapsed_s = round(time.perf_counter() - t0_all, 2)
        summary = {
            "schema_version": "sleek_gpt2_124m_wsd_run.v2",
            "finished_utc": _now_utc_iso(),
            "gpu": props.name,
            "sm": f"sm_{props.major}{props.minor}",
            "vram_gib": round(props.total_memory / float(1 << 30), 2),
            "driver": f"{drv[0]}.{drv[1]}",
            "sleek_version": getattr(sleek, "__version__", "unknown"),
            "air_gapped_ptxas_calls": int(guard["ptxas_calls"]),
            "air_gapped_version_probes": int(guard["version_probes"]),
            "torch_loaded": "torch" in sys.modules,
            "wikitext103_file": wt_npy.name,
            "wikitext103_tokens": int(wt103_tokens.size),
            "bundle_meta": meta,
            "arms": arm_results,
            "worker_elapsed_s": elapsed_s,
        }
        _atomic_write_json(Path(out_dir) / "summary.json", summary)
        if callable(vol_commit_fn):
            vol_commit_fn()
        return summary
    finally:
        shutil.rmtree(work_cache, ignore_errors=True)


# --------------------------------------------------------------------------- Stage 2c: B200 Calibration Gate Worker


def run_calibrate_worker(
    bundle_dir: Path,
    *,
    data_dir: Path,
    out_dir: Path,
    arms: Sequence[str] | None = None,
    calibrate_shapes: Sequence[tuple[int, int]] = DEFAULT_B200_CALIBRATE_SHAPES,
    full_val_batches: int = FULL_VAL_BATCHES,
    fast_val_batches: int = FAST_VAL_BATCHES,
    lambada_bs: int = DEFAULT_B200_LAMBADA_BS,
    wt103_bs: int = DEFAULT_B200_WT103_BS,
    lm_head_chunk_tokens: int | None = None,
    seed: int = 42,
    warmup_steps: int = 2,
    timed_steps: int = 5,
    region_iters: int = 3,
    usd_per_s: float = B200_MODAL_USD_PER_S,
) -> dict[str, Any]:
    """Run B200 Calibration Gate in ONE warm air-gapped container: sweep shapes + 1 full eval + USD projection."""
    t0_all = time.perf_counter()
    meta, work_cache, guard = _setup_airgapped_worker_env(Path(bundle_dir))
    try:
        import eval_gpt2_124m_exact as ev_mod
        import sleek
        from gpt2_124m_sleek import (
            SEQ_LEN,
            VOCAB_PADDED,
            VOCAB_SIZE,
            BinShardReader,
            GPT2Config,
            build_gpt2_124m_trainer,
            prepare_gpt2_microbatch,
            to_gpt2_ref_numpy_dict,
        )
        from sleek import cuda

        props = cuda.get_device_properties()
        drv = cuda.driver_version()
        vram_gib = props.total_memory / float(1 << 30)
        l2_flush_mib = 128 if vram_gib >= 32.0 else 64

        chunk_size = int(meta["chunk_size"])
        recompute_logits = bool(meta["recompute_logits"])
        val_batch_size = int(meta["val_batch_size"])
        val_chunk_size = int(meta["val_chunk_size"])
        enable_pdl = bool(meta["enable_pdl"])
        model_target = str(meta["model_target"])
        zipsr_target = str(meta["zipsr_target"])

        primary_shape = (int(meta["batch_size"]), int(meta["micro_steps"]))
        ordered_shapes = [
            s for s in calibrate_shapes if (int(s[0]), int(s[1])) == primary_shape
        ] + [
            s for s in calibrate_shapes if (int(s[0]), int(s[1])) != primary_shape
        ]

        print(
            f"=== GPT-2 124M B200 CALIBRATION GATE (AIR-GAPPED) ===\n"
            f"  GPU: {props.name} (sm_{props.major}{props.minor}, {vram_gib:.1f} GiB, driver {drv[0]}.{drv[1]})\n"
            f"  Targets: model={model_target} zipsr={zipsr_target} | cs={chunk_size} rec={recompute_logits}\n"
            f"  Shapes: {[f'{b}x{m}' for b, m in ordered_shapes]} | warmup={warmup_steps} timed={timed_steps} "
            f"| val_bs={val_batch_size} lam_bs={lambada_bs} wt_bs={wt103_bs}",
            flush=True,
        )

        train_shards, val_shard, lam_json, wt_npy = _discover_data_paths(Path(data_dir))
        lambada_items = ev_mod.load_lambada_openai_json(lam_json)
        wt103_tokens = ev_mod.load_wikitext103_tokens_npy(wt_npy)
        print(
            f"  Data: {len(train_shards)} train shards, val={val_shard.name}, "
            f"lambada={len(lambada_items)} items, wt103={wt_npy.name} ({int(wt103_tokens.size):,} tokens)",
            flush=True,
        )

        eval_cfg = GPT2Config(
            precision_mode="bf16",
            chunk_size=val_chunk_size,
            recompute_logits=True,
        )
        val_reader_bs = (
            VAL_BATCH_SIZE
            if (val_batch_size >= VAL_BATCH_SIZE and (val_batch_size % VAL_BATCH_SIZE) == 0)
            else val_batch_size
        )
        val_reader = BinShardReader([val_shard], val_reader_bs, SEQ_LEN, consume_lookahead=True)

        run_arms = tuple(arms) if arms else tuple(meta["arms"])
        arm_calibrations: dict[str, Any] = {}
        shared_eval_res: dict[str, Any] | None = None
        mib = float(1 << 20)

        for arm in run_arms:
            if arm not in meta["arms"]:
                raise ValueError(f"Arm {arm!r} was not precompiled in bundle (available: {meta['arms']})")
            cfg = GPT2Config(
                precision_mode=arm,
                chunk_size=chunk_size,
                recompute_logits=recompute_logits,
            )
            shape_results: list[dict[str, Any]] = []
            eval_snapshot_sd: dict[str, np.ndarray] | None = None

            for bs, ms in ordered_shapes:
                tag = f"{bs}x{ms}"
                tokens_per_step = int(bs) * SEQ_LEN * int(ms)
                print(f"\n--- [CALIBRATE {arm} BS={tag} ({tokens_per_step:,} tok/step, cs={chunk_size}, rec={recompute_logits})] ---", flush=True)
                trainer = None
                try:
                    t_bld = time.perf_counter()
                    trainer = build_gpt2_124m_trainer(
                        cfg,
                        batch_size=int(bs),
                        micro_steps=int(ms),
                        single_graph_micro_steps=True,
                        emb_state_fp32=True,
                        cautious_2d_only=True,
                        allow_tail_kahan=True,
                        weight_mode="bf16_sr_noeco",
                        act_grad_dtype="bfloat16",
                        enable_pdl=enable_pdl,
                        use_wsd_schedule=True,
                        seed=seed,
                        device="cuda",
                        target=model_target,
                        zipsr_target=zipsr_target,
                        name=f"gpt2_124m_{arm}_cal_{tag}",
                    )
                    build_s = round(time.perf_counter() - t_bld, 2)
                    fp32_emb_params = _make_fp32_emb_params_view(trainer)

                    reader = BinShardReader(train_shards, int(bs), SEQ_LEN, consume_lookahead=False)
                    # Pre-prepare real microbatches for warmup + timed steps
                    total_train_steps = max(10, int(warmup_steps) + int(timed_steps))
                    step_batches_list: list[list[dict[str, np.ndarray]]] = []
                    for _ in range(total_train_steps):
                        s_mbs = []
                        for _ in range(int(ms)):
                            bx, by = reader.next_microbatch()
                            s_mbs.append(prepare_gpt2_microbatch(bx, by, vocab_padded=VOCAB_PADDED))
                        step_batches_list.append(s_mbs)

                    # 3 warmup steps + 10 timed full steps (log step1_loss & step10_loss!)
                    ev_s = sleek.cuda.Event(enable_timing=True)
                    ev_e = sleek.cuda.Event(enable_timing=True)
                    step1_loss = float("nan")
                    step10_loss = float("nan")
                    step_last_loss = float("nan")
                    full_step_ms_list: list[float] = []

                    for step_idx in range(1, total_train_steps + 1):
                        want_loss = step_idx in (1, 10, total_train_steps)
                        is_timed = step_idx > int(warmup_steps) and len(full_step_ms_list) < int(timed_steps)
                        if is_timed:
                            ev_s.record()
                        lv = trainer.step(step_batches_list[step_idx - 1], return_loss=want_loss)
                        if is_timed:
                            ev_e.record()
                            ev_e.synchronize()
                            full_step_ms_list.append(float(ev_s.elapsed_time(ev_e)))
                        if want_loss:
                            sleek.cuda.synchronize()
                            assert lv is not None and math.isfinite(lv), (
                                f"Non-finite loss in calibrate {arm} {tag} step {step_idx}: {lv}"
                            )
                            if step_idx == 1:
                                step1_loss = float(lv)
                            if step_idx == 10:
                                step10_loss = float(lv)
                            if step_idx == total_train_steps:
                                step_last_loss = float(lv)

                    sleek.cuda.synchronize()
                    pad_chk = _assert_wte_pad_zero(
                        trainer, fp32_emb_params, vocab_size=VOCAB_SIZE, stage=f"calibrate:{arm}:{tag}"
                    )

                    # Warm pure-graph replay timing (3 warmup + timed_steps CUDA-event reps)
                    for _ in range(3):
                        trainer.runner.full_accum_step()
                    sleek.cuda.synchronize()
                    warm_ms_list: list[float] = []
                    for _ in range(int(timed_steps)):
                        ev_s.record()
                        trainer.runner.full_accum_step()
                        ev_e.record()
                        ev_e.synchronize()
                        warm_ms_list.append(float(ev_s.elapsed_time(ev_e)))

                    # Cold-L2 pure-graph replay timing (evict L2 before each replay)
                    l2_buf = sleek.empty((l2_flush_mib * 1024 * 1024 // 4,), dtype=sleek.uint32, device="cuda")
                    cold_ms_list: list[float] = []
                    for rep_i in range(int(timed_steps)):
                        l2_buf.fill_(rep_i + 1)
                        sleek.cuda.synchronize()
                        ev_s.record()
                        trainer.runner.full_accum_step()
                        ev_e.record()
                        ev_e.synchronize()
                        cold_ms_list.append(float(ev_s.elapsed_time(ev_e)))
                    del l2_buf

                    # Capture snapshot for arm's full eval before profile_regions/close
                    if eval_snapshot_sd is None:
                        eval_snapshot_sd = to_gpt2_ref_numpy_dict(fp32_emb_params, cfg)

                    # Per-region breakdown via GpuAutogradRunner.profile_regions()
                    region_prof = trainer.runner.profile_regions(
                        warmup=min(3, int(warmup_steps)),
                        iters=max(1, int(region_iters)),
                    )

                    summ = trainer.summary()
                    gi = trainer.graph_info()
                    full_ms = float(statistics.median(full_step_ms_list))
                    warm_ms = float(statistics.median(warm_ms_list))
                    cold_ms = float(statistics.median(cold_ms_list))
                    slab_peak_mib = round(float(summ.get("slab_peak_bytes", 0)) / mib, 2)
                    total_accounted_mib = round(float(summ.get("total_accounted_bytes", 0)) / mib, 2)

                    rec = {
                        "status": "ok",
                        "arm": arm,
                        "shape": tag,
                        "batch_size": int(bs),
                        "micro_steps": int(ms),
                        "tokens_per_step": tokens_per_step,
                        "chunk_size": chunk_size,
                        "recompute_logits": recompute_logits,
                        "build_wall_s": build_s,
                        "hw_cvt_rs": bool(trainer.optimizer.uses_hw_bf16_sr),
                        "full_step_ms_per_step": round(full_ms, 3),
                        "full_step_tok_per_s": round(tokens_per_step / (full_ms / 1e3), 1),
                        "warm_ms_per_step": round(warm_ms, 3),
                        "warm_tok_per_s": round(tokens_per_step / (warm_ms / 1e3), 1),
                        "cold_l2_ms_per_step": round(cold_ms, 3),
                        "cold_l2_tok_per_s": round(tokens_per_step / (cold_ms / 1e3), 1),
                        "slab_peak_mib": slab_peak_mib,
                        "total_accounted_mib": total_accounted_mib,
                        "graph_nodes": int(gi.get("graph_nodes", 0)),
                        "pdl_edges": int(gi.get("pdl_edges", 0)),
                        "step1_loss": round(step1_loss, 6),
                        "step10_loss": round(step10_loss, 6),
                        "step_last_loss": round(step_last_loss, 6),
                        "wte_pad_check": pad_chk,
                        "profile_regions": region_prof,
                    }
                    shape_results.append(rec)
                    print(
                        f"  [CAL {arm} {tag}] full={rec['full_step_ms_per_step']:.2f}ms ({rec['full_step_tok_per_s']:,.0f} tok/s) "
                        f"| warm={rec['warm_ms_per_step']:.2f}ms | cold_l2={rec['cold_l2_ms_per_step']:.2f}ms ({rec['cold_l2_tok_per_s']:,.0f} tok/s) "
                        f"| slab={slab_peak_mib:.1f}MiB total={total_accounted_mib:.1f}MiB "
                        f"| nodes={rec['graph_nodes']} pdl={rec['pdl_edges']} "
                        f"| loss s1={rec['step1_loss']:.4f} -> s10={rec['step10_loss']:.4f}",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"  [CAL {arm} {tag}] ERROR: {type(exc).__name__}: {exc}", flush=True)
                    shape_results.append(
                        {
                            "status": "error",
                            "arm": arm,
                            "shape": tag,
                            "batch_size": int(bs),
                            "micro_steps": int(ms),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                finally:
                    if trainer is not None:
                        trainer.close()
                    sleek.cuda.empty_cache()

            # 1 full eval_state_dict call (eval engine is identical across bf16 and mxfp8_hybrid)
            assert eval_snapshot_sd is not None, f"All calibration shapes failed for arm {arm}"
            if shared_eval_res is None:
                fw_eval = ev_mod.FineWebValEvaluator(
                    batch_size=val_batch_size,
                    cfg=eval_cfg,
                    device="cuda",
                    enable_pdl=enable_pdl,
                )
                fp32_eng = ev_mod.GPT2ExactFP32Engine(
                    cfg=eval_cfg,
                    device="cuda",
                    target=model_target,
                    lm_head_chunk_tokens=lm_head_chunk_tokens,
                )
                try:
                    shared_eval_res = ev_mod.eval_state_dict(
                        eval_snapshot_sd,
                        val_reader=val_reader,
                        val_batches=full_val_batches,
                        lambada_items=lambada_items,
                        wt103_tokens=wt103_tokens,
                        device="cuda",
                        lambada_bs=lambada_bs,
                        wt103_bs=wt103_bs,
                        cfg=eval_cfg,
                        fp32_engine=fp32_eng,
                        fw_evaluator=fw_eval,
                    )
                finally:
                    fw_eval.close()
                    fp32_eng.close()
                    sleek.cuda.empty_cache()
            eval_res = shared_eval_res

            print(
                f"\n  [CAL EVAL {arm}] total={eval_res['eval_wall_s']}s "
                f"(fw={eval_res.get('fineweb_eval_wall_s')}s/{eval_res.get('fineweb_val_graph_launches')} launches, "
                f"lam={eval_res.get('lambada_eval_wall_s')}s bs={lambada_bs}, "
                f"wt103={eval_res.get('wikitext103_eval_wall_s')}s bs={wt103_bs}) "
                f"| fw_loss={eval_res.get('fineweb_val_loss')} lam_ppl={eval_res.get('lambada_ppl')} "
                f"wt103_ppl={eval_res.get('wikitext103_val_ppl')}",
                flush=True,
            )

            # Compute projected 4,600-step wall time & USD for each valid shape
            ok_shapes = [r for r in shape_results if r.get("status") == "ok"]
            err_shapes = [r for r in shape_results if r.get("status") != "ok"]
            if err_shapes:
                raise RuntimeError(
                    f"Calibration shape(s) failed for arm {arm}: "
                    + "; ".join(f"{r['shape']}: {r.get('error')}" for r in err_shapes)
                )
            for r in ok_shapes:
                # Project using full_step_ms (includes HtoD) and cold_l2_ms (worst-case L2)
                r["projection_4600_full_step"] = _project_full_arm_cost(
                    step_ms=float(r["full_step_ms_per_step"]),
                    eval_wall_s=float(eval_res["eval_wall_s"]),
                    fineweb_eval_wall_s=eval_res.get("fineweb_eval_wall_s"),
                    lambada_eval_wall_s=eval_res.get("lambada_eval_wall_s"),
                    wt103_eval_wall_s=eval_res.get("wikitext103_eval_wall_s"),
                    full_val_batches=full_val_batches,
                    fast_val_batches=fast_val_batches,
                    usd_per_s=usd_per_s,
                )
                r["projection_4600_cold_l2"] = _project_full_arm_cost(
                    step_ms=float(r["cold_l2_ms_per_step"]),
                    eval_wall_s=float(eval_res["eval_wall_s"]),
                    fineweb_eval_wall_s=eval_res.get("fineweb_eval_wall_s"),
                    lambada_eval_wall_s=eval_res.get("lambada_eval_wall_s"),
                    wt103_eval_wall_s=eval_res.get("wikitext103_eval_wall_s"),
                    full_val_batches=full_val_batches,
                    fast_val_batches=fast_val_batches,
                    usd_per_s=usd_per_s,
                )
                pf = r["projection_4600_full_step"]
                print(
                    f"  [PROJECTION 4600 {arm} {r['shape']}] train={pf['proj_train_s']:.1f}s + "
                    f"eval={pf['proj_eval_s']:.1f}s + ovhd={pf['proj_overhead_s']:.0f}s = "
                    f"{pf['proj_total_s']:.1f}s ({pf['proj_total_min']:.2f} min) -> "
                    f"${pf['proj_usd']:.4f} (conservative=${pf['proj_usd_conservative']:.4f} @ ${usd_per_s:.6f}/s)",
                    flush=True,
                )

            best_shape = (
                min(ok_shapes, key=lambda r: float(r["full_step_ms_per_step"]))["shape"] if ok_shapes else None
            )
            arm_calibrations[arm] = {
                "arm": arm,
                "recommended_shape": best_shape,
                "shapes": shape_results,
                "full_eval": eval_res,
            }

        if "torch" in sys.modules:
            raise RuntimeError("Zero-PyTorch invariant violated during calibrate run!")
        if guard["ptxas_calls"] != 0:
            raise RuntimeError(
                f"Air-gapped invariant violated: ptxas/nvcc compiled {guard['ptxas_calls']} time(s): {guard['compile_cmds']}"
            )

        elapsed_s = round(time.perf_counter() - t0_all, 2)
        report = {
            "schema_version": "sleek_gpt2_124m_b200_calibration.v1",
            "finished_utc": _now_utc_iso(),
            "gpu": props.name,
            "sm": f"sm_{props.major}{props.minor}",
            "vram_gib": round(vram_gib, 2),
            "driver": f"{drv[0]}.{drv[1]}",
            "sleek_version": getattr(sleek, "__version__", "unknown"),
            "air_gapped_ptxas_calls": int(guard["ptxas_calls"]),
            "air_gapped_version_probes": int(guard["version_probes"]),
            "torch_loaded": "torch" in sys.modules,
            "wikitext103_file": wt_npy.name,
            "wikitext103_tokens": int(wt103_tokens.size),
            "usd_per_s": float(usd_per_s),
            "calibrate_shapes": [f"{b}x{m}" for b, m in calibrate_shapes],
            "eval_config": {
                "val_batch_size": val_batch_size,
                "val_reader_bs": val_reader_bs,
                "val_chunk_size": val_chunk_size,
                "full_val_batches": full_val_batches,
                "lambada_bs": lambada_bs,
                "wt103_bs": wt103_bs,
                "lm_head_chunk_tokens": lm_head_chunk_tokens,
            },
            "bundle_meta": meta,
            "arms": arm_calibrations,
            "worker_elapsed_s": elapsed_s,
        }
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        _atomic_write_json(Path(out_dir) / "calibration.json", report)
        return report
    finally:
        shutil.rmtree(work_cache, ignore_errors=True)


# --------------------------------------------------------------------------- Stage 2b: Local Air-Gapped Dry-Run ($0.00)


def _create_synthetic_dryrun_dataset(data_dir: Path, *, seed: int = 1234) -> None:
    """Create tiny valid modded-nanogpt uint16 shards + LAMBADA JSON + WikiText-103 .npy for $0.00 dry-run."""
    from gpt2_124m_sleek import EXPECTED_MAGIC, VOCAB_SIZE

    rng = np.random.default_rng(int(seed))
    fw_dir = data_dir / "fineweb10b_gpt2"
    ev_dir = data_dir / "eval"
    fw_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    def _write_shard(path: Path, n_toks: int) -> None:
        hdr = np.zeros((256,), dtype=np.int32)
        hdr[0] = EXPECTED_MAGIC
        hdr[1] = 1
        hdr[2] = int(n_toks)
        toks = rng.integers(0, VOCAB_SIZE, size=(n_toks,), dtype=np.uint16)
        with path.open("wb") as fh:
            fh.write(hdr.tobytes())
            fh.write(toks.tobytes())

    _write_shard(fw_dir / "fineweb_train_000001.bin", 524_288)
    _write_shard(fw_dir / "fineweb_val_000000.bin", 65_536)

    items = []
    for _ in range(8):
        ctx_len = int(rng.integers(12, 28))
        tgt_len = int(rng.integers(1, 3))
        ct = [int(x) for x in rng.integers(10, VOCAB_SIZE, size=ctx_len)]
        tt = [int(x) for x in rng.integers(10, VOCAB_SIZE, size=tgt_len)]
        items.append({"context_tokens": ct, "target_tokens": tt, "full_tokens": ct + tt})
    (ev_dir / "lambada_openai_gpt2.json").write_text(json.dumps({"items": items}), encoding="utf-8")

    wt_toks = rng.integers(10, VOCAB_SIZE, size=(2500,), dtype=np.uint16)
    np.save(ev_dir / "wikitext103_raw_val_ref_gpt2.npy", wt_toks)
    np.save(ev_dir / "wikitext103_raw_val_gpt2.npy", wt_toks)


def run_local_dry_run(bundle_dir: Path, *, include_mxfp8: bool = True) -> dict[str, Any]:
    """Build sm_120a bundle on CPU and execute full air-gapped offline worker in a clean subprocess ($0.00)."""
    arms = ("bf16", "mxfp8_hybrid") if include_mxfp8 else ("bf16",)
    # Step 1: Build sm_120a bundle in a CPU-only subprocess so CUDA is untouched during build
    build_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--build-only",
        "--bundle",
        str(bundle_dir),
        "--model-target",
        "sm_120a",
        "--zipsr-target",
        "sm_120a",
        "--arms",
        *arms,
        "--batch-size",
        "4",
        "--micro-steps",
        "2",
        "--chunk-size",
        "4096",
        "--val-batch-size",
        "4",
        "--val-chunk-size",
        "4096",
    ]
    print(f"[DRY-RUN 1/2] CPU precompile sm_120a bundle -> {bundle_dir}", flush=True)
    subprocess.run(build_cmd, check=True)

    # Step 2: Run isolated air-gapped worker subprocess using ONLY the staged pkg/ + bundle caches
    tmp_root = Path(tempfile.mkdtemp(prefix="sleek_gpt2_dryrun_"))
    try:
        data_dir = tmp_root / "data"
        out_dir = tmp_root / "out"
        _create_synthetic_dryrun_dataset(data_dir)

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{bundle_dir / 'pkg'}:{bundle_dir / 'exp'}"
        env["SLEEK_DSL_BLOCK"] = "torch"
        env["SLEEK_PTX_OFFLINE"] = "1"
        env["SLEEK_AOT_OFFLINE"] = "1"
        env["SLEEK_PRECOMPILED_ONLY"] = "1"
        env.pop("CUDA_VISIBLE_DEVICES", None)

        worker_cmd = [
            sys.executable,
            str(bundle_dir / "exp" / "run_modal_gpt2_124m_wsd_4k.py"),
            "--run-worker",
            "--bundle",
            str(bundle_dir),
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(out_dir),
            "--arms",
            *arms,
            "--warmup-steps",
            "2",
            "--stable-end-step",
            "4",
            "--max-steps",
            "6",
            "--eval-steps",
            "4",
            "5",
            "6",
            "--full-val-batches",
            "2",
            "--fast-val-batches",
            "1",
            "--ema-update-every",
            "1",
            "--polyak-window-size",
            "2",
            "--trunk-ckpt-every",
            "2",
            "--log-every",
            "2",
            "--lambada-bs",
            "4",
            "--wt103-bs",
            "2",
        ]
        print("[DRY-RUN 2/2] Running isolated air-gapped worker subprocess (SLEEK_PTX_OFFLINE=1, SLEEK_AOT_OFFLINE=1)...", flush=True)
        subprocess.run(worker_cmd, check=True, env=env)
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert int(summary["air_gapped_ptxas_calls"]) == 0
        assert summary["torch_loaded"] is False
        print(
            f"\n[LOCAL DRY-RUN PASS] gpu={summary['gpu']} arms={list(summary['arms'].keys())} "
            f"ptxas_calls=0 torch_loaded=False worker_wall={summary['worker_elapsed_s']}s",
            flush=True,
        )
        return summary
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def run_local_calibrate_dry_run(
    bundle_dir: Path,
    *,
    arms: Sequence[str] = ("bf16", "mxfp8_hybrid"),
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Build sm_120a calibrate bundle (BS=4x8, 8x4, 16x2 @ cs=8192) and run offline calibration locally ($0.00)."""
    dry_shapes = DEFAULT_DRYRUN_CALIBRATE_SHAPES
    shape_args = [f"{b}x{m}" for b, m in dry_shapes]
    build_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--build-only",
        "--bundle",
        str(bundle_dir),
        "--model-target",
        "sm_120a",
        "--zipsr-target",
        "sm_120a",
        "--arms",
        *arms,
        "--batch-size",
        "8",
        "--micro-steps",
        "4",
        "--chunk-size",
        "8192",
        "--val-batch-size",
        "4",
        "--val-chunk-size",
        "4096",
        "--calibrate-shapes",
        *shape_args,
    ]
    print(f"[CALIBRATE DRY-RUN 1/2] CPU precompile sm_120a bundle -> {bundle_dir}", flush=True)
    subprocess.run(build_cmd, check=True)

    tmp_root = Path(tempfile.mkdtemp(prefix="sleek_gpt2_cal_dryrun_"))
    try:
        data_dir = tmp_root / "data"
        out_dir = tmp_root / "out"
        _create_synthetic_dryrun_dataset(data_dir)

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{bundle_dir / 'pkg'}:{bundle_dir / 'exp'}"
        env["SLEEK_DSL_BLOCK"] = "torch"
        env["SLEEK_PTX_OFFLINE"] = "1"
        env["SLEEK_AOT_OFFLINE"] = "1"
        env["SLEEK_PRECOMPILED_ONLY"] = "1"
        env.pop("CUDA_VISIBLE_DEVICES", None)

        worker_cmd = [
            sys.executable,
            str(bundle_dir / "exp" / "run_modal_gpt2_124m_wsd_4k.py"),
            "--run-calibrate-worker",
            "--bundle",
            str(bundle_dir),
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(out_dir),
            "--arms",
            *arms,
            "--calibrate-shapes",
            *shape_args,
            "--full-val-batches",
            "2",
            "--fast-val-batches",
            "1",
            "--lambada-bs",
            "4",
            "--wt103-bs",
            "2",
        ]
        print("[CALIBRATE DRY-RUN 2/2] Running isolated air-gapped calibration subprocess...", flush=True)
        subprocess.run(worker_cmd, check=True, env=env)
        report = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
        assert int(report["air_gapped_ptxas_calls"]) == 0
        assert report["torch_loaded"] is False
        if out_json is not None:
            _atomic_write_json(out_json, report)
            print(f"Saved local calibration dry-run -> {out_json}", flush=True)
        print(
            f"\n[LOCAL CALIBRATE DRY-RUN PASS] gpu={report['gpu']} arms={list(report['arms'].keys())} "
            f"ptxas_calls=0 torch_loaded=False worker_wall={report['worker_elapsed_s']}s",
            flush=True,
        )
        return report
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


# --------------------------------------------------------------------------- Stage 3: Modal B200/B300 Dispatch


def _ledger_spent_usd(ledger_path: Path) -> float:
    if not ledger_path.is_file():
        return 0.0
    total = 0.0
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            total += float(json.loads(line).get("modal_est_usd", 0.0))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return total


def _append_ledger(
    ledger_path: Path,
    *,
    gpu: str,
    wall_s: float,
    worker_s: float,
    usd_per_s: float,
    status: str,
    arms: Sequence[str],
    max_steps: int,
    run_kind: str = "gpt2_124m_wsd_4k",
) -> float:
    cost = round(wall_s * usd_per_s, 4)
    rec = {
        "ts": _now_utc_iso(),
        "run": run_kind,
        "gpu": gpu,
        "arms": list(arms),
        "max_steps": int(max_steps),
        "modal_wall_s": round(wall_s, 2),
        "worker_elapsed_s": round(worker_s, 2),
        "usd_per_s": usd_per_s,
        "modal_est_usd": cost,
        "status": status,
    }
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return cost


def _build_modal_image(bundle_dir: Path) -> Any:
    """Build air-gapped Modal image with 42 MiB libcute_dsl_runtime.so isolated in an earlier cached layer."""
    import modal

    return (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.14")
        .pip_install("numpy>=2.0,<3")
        .add_local_dir(str(bundle_dir / "lib"), str(MODAL_RUNTIME_LIB_DIR), copy=True)
        .add_local_dir(str(bundle_dir / "pkg"), "/opt/sleek_pkg", copy=True)
        .add_local_dir(str(bundle_dir / "exp"), "/opt/zipsr_exp", copy=True)
        .add_local_dir(
            str(bundle_dir),
            "/opt/zipsr_bundle",
            copy=True,
            ignore=["pkg", "pkg/**", "exp", "exp/**", "lib", "lib/**"],
        )
        .env(
            {
                "PYTHONPATH": "/opt/sleek_pkg:/opt/zipsr_exp",
                "SLEEK_RUNTIME_LIBS": str(MODAL_RUNTIME_LIB_DIR / "libcute_dsl_runtime.so"),
                "SLEEK_DSL_BLOCK": "torch",
                "SLEEK_PTX_OFFLINE": "1",
                "SLEEK_AOT_OFFLINE": "1",
                "SLEEK_PRECOMPILED_ONLY": "1",
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2",
            }
        )
    )


def dispatch_modal(
    *,
    gpu: str,
    bundle_dir: Path,
    max_usd: float,
    arms: Sequence[str] | None,
    warmup_steps: int,
    stable_end_step: int,
    max_steps: int,
    eval_steps: Sequence[int],
    full_val_batches: int,
    fast_val_batches: int,
    ema_update_every: int,
    polyak_window_size: int,
    seed: int,
    consume_lookahead: bool,
    log_every: int,
    run_kahan_branch: bool,
    enable_kahan_edm2: bool,
    trunk_ckpt_every: int,
    lambada_bs: int,
    wt103_bs: int,
    lm_head_chunk_tokens: int | None,
    run_tag: str | None,
    data_volume_name: str,
    out_volume_name: str,
    out_json: Path,
) -> dict[str, Any]:
    import modal

    meta_path = bundle_dir / "bundle_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing bundle at {bundle_dir}; run --build-only first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rate = PRICES_USD_PER_S[gpu]
    # Hard container timeout strictly capped to max_usd / rate (with 20s startup buffer)
    timeout_s = max(120, int(max_usd / rate) - 20)
    run_arms = list(arms) if arms else list(meta["arms"])
    eff_run_tag = str(run_tag).strip() if run_tag else dt_mod.datetime.now(dt_mod.UTC).strftime("%Y%m%dT%H%M%SZ")

    print(
        f"[MODAL DISPATCH] gpu={gpu} (${rate:.6f}/s) max_usd=${max_usd:.2f} timeout={timeout_s}s "
        f"arms={run_arms} steps={max_steps} run_tag={eff_run_tag} lam_bs={lambada_bs} wt_bs={wt103_bs} "
        f"trunk_ckpt_every={trunk_ckpt_every} kahan_edm2={enable_kahan_edm2} "
        f"data_vol={data_volume_name} out_vol={out_volume_name}",
        flush=True,
    )

    data_vol = modal.Volume.from_name(data_volume_name)
    out_vol = modal.Volume.from_name(out_volume_name, create_if_missing=True)
    img = _build_modal_image(bundle_dir)
    app = modal.App(f"sleek-gpt2-124m-wsd-{gpu.lower()}")

    @app.function(
        gpu=gpu,
        cpu=8.0,
        memory=32768,
        image=img,
        volumes={"/data": data_vol, "/out": out_vol},
        timeout=timeout_s,
        scaledown_window=2,
        max_containers=1,
        serialized=True,
    )
    def _remote_run() -> dict[str, Any]:
        import sys as _sys
        from pathlib import Path as _P

        _sys.path.insert(0, "/opt/zipsr_exp")
        import run_modal_gpt2_124m_wsd_4k as _drv

        return _drv.run_worker(
            _P("/opt/zipsr_bundle"),
            data_dir=_P("/data"),
            out_dir=_P(f"/out/{eff_run_tag}"),
            arms=run_arms,
            warmup_steps=warmup_steps,
            stable_end_step=stable_end_step,
            max_steps=max_steps,
            eval_steps=eval_steps,
            full_val_batches=full_val_batches,
            fast_val_batches=fast_val_batches,
            ema_update_every=ema_update_every,
            polyak_window_size=polyak_window_size,
            seed=seed,
            consume_lookahead=consume_lookahead,
            log_every=log_every,
            run_kahan_branch=run_kahan_branch,
            enable_kahan_edm2=enable_kahan_edm2,
            trunk_ckpt_every=trunk_ckpt_every,
            lambada_bs=lambada_bs,
            wt103_bs=wt103_bs,
            lm_head_chunk_tokens=lm_head_chunk_tokens,
            vol_commit_fn=out_vol.commit,
            vol_reload_fn=out_vol.reload,
        )

    t0 = time.perf_counter()
    status = "ok"
    res: dict[str, Any] | None = None
    try:
        with app.run():
            res = _remote_run.remote()
    except Exception:
        status = "failed"
        raise
    finally:
        wall_s = time.perf_counter() - t0
        worker_s = float(res.get("worker_elapsed_s", 0.0)) if res else 0.0
        cost = _append_ledger(
            BUDGET_LEDGER,
            gpu=gpu,
            wall_s=wall_s,
            worker_s=worker_s,
            usd_per_s=rate,
            status=status,
            arms=run_arms,
            max_steps=max_steps,
        )
        cum = _ledger_spent_usd(BUDGET_LEDGER)
        print(
            f"[MODAL {gpu}] modal_wall_s={wall_s:.2f}s worker_elapsed_s={worker_s:.2f}s "
            f"usd_per_s=${rate:.6f} modal_est_usd=${cost:.4f} (cap=${max_usd:.2f}, ledger=${cum:.4f})",
            flush=True,
        )

    assert res is not None
    res["modal_wall_s"] = round(wall_s, 2)
    res["usd_per_s"] = rate
    res["modal_est_usd"] = cost
    res["run_tag"] = eff_run_tag
    res["modal_out_volume_subdir"] = f"{out_volume_name}:/{eff_run_tag}"
    _atomic_write_json(out_json, res)
    print(f"Saved Modal results -> {out_json}", flush=True)
    return res


def dispatch_modal_calibrate(
    *,
    gpu: str,
    bundle_dir: Path,
    max_usd: float,
    arms: Sequence[str] | None,
    calibrate_shapes: Sequence[tuple[int, int]],
    full_val_batches: int,
    fast_val_batches: int,
    lambada_bs: int,
    wt103_bs: int,
    lm_head_chunk_tokens: int | None,
    seed: int,
    data_volume_name: str,
    out_json: Path,
) -> dict[str, Any]:
    """Dispatch paid B200/B300 Calibration Gate inside ONE warm container with hard USD cap."""
    import modal

    meta_path = bundle_dir / "bundle_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing bundle at {bundle_dir}; run --build-only first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rate = PRICES_USD_PER_S[gpu]
    timeout_s = max(90, int(max_usd / rate) - 15)
    run_arms = list(arms) if arms else list(meta["arms"])
    shapes_list = [(int(b), int(m)) for b, m in calibrate_shapes]

    print(
        f"[MODAL CALIBRATE] gpu={gpu} (${rate:.6f}/s) max_usd=${max_usd:.2f} timeout={timeout_s}s "
        f"arms={run_arms} shapes={[f'{b}x{m}' for b, m in shapes_list]} "
        f"lam_bs={lambada_bs} wt_bs={wt103_bs} data_vol={data_volume_name}",
        flush=True,
    )

    data_vol = modal.Volume.from_name(data_volume_name)
    img = _build_modal_image(bundle_dir)
    app = modal.App(f"sleek-gpt2-124m-cal-{gpu.lower()}")

    @app.function(
        gpu=gpu,
        cpu=8.0,
        memory=32768,
        image=img,
        volumes={"/data": data_vol},
        timeout=timeout_s,
        scaledown_window=2,
        max_containers=1,
        serialized=True,
    )
    def _remote_cal() -> dict[str, Any]:
        import sys as _sys
        from pathlib import Path as _P

        _sys.path.insert(0, "/opt/zipsr_exp")
        import run_modal_gpt2_124m_wsd_4k as _drv

        return _drv.run_calibrate_worker(
            _P("/opt/zipsr_bundle"),
            data_dir=_P("/data"),
            out_dir=_P("/tmp/gpt2_124m_cal_out"),
            arms=run_arms,
            calibrate_shapes=shapes_list,
            full_val_batches=full_val_batches,
            fast_val_batches=fast_val_batches,
            lambada_bs=lambada_bs,
            wt103_bs=wt103_bs,
            lm_head_chunk_tokens=lm_head_chunk_tokens,
            seed=seed,
            usd_per_s=rate,
        )

    t0 = time.perf_counter()
    status = "ok"
    res: dict[str, Any] | None = None
    try:
        with app.run():
            res = _remote_cal.remote()
    except Exception:
        status = "failed"
        raise
    finally:
        wall_s = time.perf_counter() - t0
        worker_s = float(res.get("worker_elapsed_s", 0.0)) if res else 0.0
        cost = _append_ledger(
            BUDGET_LEDGER,
            gpu=gpu,
            wall_s=wall_s,
            worker_s=worker_s,
            usd_per_s=rate,
            status=status,
            arms=run_arms,
            max_steps=13,
            run_kind="gpt2_124m_b200_calibrate",
        )
        cum = _ledger_spent_usd(BUDGET_LEDGER)
        print(
            f"[MODAL CALIBRATE {gpu}] modal_wall_s={wall_s:.2f}s worker_elapsed_s={worker_s:.2f}s "
            f"usd_per_s=${rate:.6f} modal_est_usd=${cost:.4f} (cap=${max_usd:.2f}, ledger=${cum:.4f})",
            flush=True,
        )

    assert res is not None
    res["modal_wall_s"] = round(wall_s, 2)
    res["usd_per_s"] = rate
    res["modal_est_usd"] = cost
    _atomic_write_json(out_json, res)
    print(f"Saved B200 calibration results -> {out_json}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Air-gapped GPT-2 124M 4,000-Step WSD Parity Runner (Zero PyTorch, ZipSR-AdamW v4)"
    )
    ap.add_argument("--build-only", action="store_true", help="Precompile bundle on CPU ($0.00)")
    ap.add_argument("--local-dry-run", action="store_true", help="Build sm_120a bundle & run offline locally ($0.00)")
    ap.add_argument("--calibrate", action="store_true", help="Run B200 Calibration Gate (shape sweep + 1 full eval + USD projection)")
    ap.add_argument("--run-worker", action="store_true", help="Internal: execute air-gapped GPU worker directly")
    ap.add_argument("--run-calibrate-worker", action="store_true", help="Internal: execute air-gapped calibration worker directly")
    ap.add_argument("--gpu", choices=("B200", "B300"), default=None, help="Dispatch paid Modal run on B200 or B300")
    ap.add_argument("--max-usd", type=float, default=None, help="Hard USD budget cap (default 0.35 for --calibrate, 2.00 otherwise)")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Bundle directory")
    ap.add_argument("--arms", nargs="+", choices=("bf16", "mxfp8_hybrid"), default=("bf16",), help="Arms to build/run")
    ap.add_argument("--model-target", type=str, default="sm_100f", help="Portable model/eval SM target")
    ap.add_argument("--zipsr-target", type=str, default="sm_100a", help="Arch-specific ZipSR SM target (HW cvt.rs)")
    ap.add_argument("--batch-size", type=int, default=128, help="Micro-batch size (default 128 -> 128x4x1024=524,288)")
    ap.add_argument("--micro-steps", type=int, default=4, help="Micro-steps per global step (default 4)")
    ap.add_argument("--chunk-size", type=int, default=32768, help="LCE chunk size in tokens (default 32768)")
    ap.add_argument("--recompute-logits", action="store_true", default=False, help="Recompute LCE logits in bwd")
    ap.add_argument("--attn-nondet-dq", action="store_true", default=False, help="Use lock-free TMA atomic dQ in FA4 backward")
    ap.add_argument("--attn-fwd-cta-group", type=int, choices=(1, 2), default=None, help="Pin FA4 forward CTA group (1 or 2 on sm_100f)")
    ap.add_argument("--attn-bwd-persistent", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable persistent FA4 backward on sm_100f")
    ap.add_argument("--precompile-attn-matrix", action="store_true", default=False, help="Also precompile 4 FA4 A/B variants (1/2-CTA x persistent x nondet) for profile gate")
    ap.add_argument("--val-batch-size", type=int, default=DEFAULT_B200_VAL_BATCH_SIZE, help="FineWeb val batch size (default 64, 4x BS=16)")
    ap.add_argument("--val-chunk-size", type=int, default=DEFAULT_B200_VAL_CHUNK_SIZE, help="FineWeb val LCE chunk size (default 32768)")
    ap.add_argument("--calibrate-shapes", nargs="+", type=str, default=None, help="BSxMICRO shapes for --calibrate (e.g. 64x8 128x4 256x2)")
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--stable-end-step", type=int, default=3400)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--eval-steps", nargs="+", type=int, default=list(DEFAULT_ANNEAL_EVAL_STEPS))
    ap.add_argument("--full-val-batches", type=int, default=FULL_VAL_BATCHES)
    ap.add_argument("--fast-val-batches", type=int, default=FAST_VAL_BATCHES)
    ap.add_argument("--ema-update-every", type=int, default=2)
    ap.add_argument("--polyak-window-size", type=int, default=300)
    ap.add_argument("--trunk-ckpt-every", type=int, default=1000, help="Atomic periodic trunk checkpoint cadence in steps (0 disables)")
    ap.add_argument("--run-tag", type=str, default=None, help="Output Volume subdir for idempotent resume (/out/<run_tag>)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--consume-lookahead", action="store_true", default=False)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--no-kahan-branch", action="store_true", default=False)
    ap.add_argument("--kahan-edm2", action="store_true", default=False, help="Opt-in EDM2 shadow on C2/C3 Kahan branch (off by default to match ref_bench)")
    ap.add_argument("--lambada-bs", type=int, default=DEFAULT_B200_LAMBADA_BS, help="Exact FP32 LAMBADA batch size (default 128 on B200)")
    ap.add_argument("--wt103-bs", type=int, default=DEFAULT_B200_WT103_BS, help="Exact FP32 WikiText-103 batch size (default 32 on B200)")
    ap.add_argument("--lm-head-chunk-tokens", type=int, default=None, help="Exact FP32 LM-head chunk tokens (default: auto 8192 on >=32GiB / 2048 on 16GiB)")
    ap.add_argument("--data-dir", type=Path, default=Path("/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/gpt2_124m_wsd_out"))
    ap.add_argument("--data-volume", type=str, default=DATA_VOLUME_NAME)
    ap.add_argument("--out-volume", type=str, default=OUT_VOLUME_NAME)
    ap.add_argument("--out-json", type=Path, default=None, help="Local output JSON path")
    args = ap.parse_args()

    if args.build_only:
        cal_shapes = (
            _parse_calibrate_shapes(args.calibrate_shapes, default_shapes=())
            if args.calibrate_shapes
            else None
        )
        ex_matrix: tuple[tuple[int | None, bool | None, bool], ...] = (
            (
                (None, False, False),
                (None, True, False),
                (None, True, True),
                (2, True, True),
            )
            if args.precompile_attn_matrix
            else ()
        )
        build_bundle(
            args.bundle,
            arms=args.arms,
            model_target=args.model_target,
            zipsr_target=args.zipsr_target,
            batch_size=args.batch_size,
            micro_steps=args.micro_steps,
            chunk_size=args.chunk_size,
            recompute_logits=args.recompute_logits,
            val_batch_size=args.val_batch_size,
            val_chunk_size=args.val_chunk_size,
            attn_nondet_dq=bool(args.attn_nondet_dq),
            attn_fwd_cta_group=args.attn_fwd_cta_group,
            attn_bwd_persistent=args.attn_bwd_persistent,
            extra_attn_matrix=ex_matrix,
            calibrate_shapes=cal_shapes,
        )
        return 0

    if args.local_dry_run and args.calibrate:
        dry_bundle = (
            DEFAULT_DRYRUN_BUNDLE if args.bundle == DEFAULT_BUNDLE else args.bundle
        )
        cal_arms = tuple(args.arms) if args.arms != ("bf16",) else ("bf16", "mxfp8_hybrid")
        run_local_calibrate_dry_run(dry_bundle, arms=cal_arms, out_json=args.out_json)
        return 0

    if args.local_dry_run:
        dry_bundle = (
            DEFAULT_DRYRUN_BUNDLE if args.bundle == DEFAULT_BUNDLE else args.bundle
        )
        run_local_dry_run(dry_bundle, include_mxfp8=("mxfp8_hybrid" in args.arms or args.arms == ("bf16",)))
        return 0

    if args.run_calibrate_worker:
        cal_shapes = _parse_calibrate_shapes(
            args.calibrate_shapes,
            default_shapes=DEFAULT_B200_CALIBRATE_SHAPES,
        )
        run_calibrate_worker(
            args.bundle,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            arms=args.arms,
            calibrate_shapes=cal_shapes,
            full_val_batches=args.full_val_batches,
            fast_val_batches=args.fast_val_batches,
            lambada_bs=args.lambada_bs,
            wt103_bs=args.wt103_bs,
            lm_head_chunk_tokens=args.lm_head_chunk_tokens,
            seed=args.seed,
        )
        return 0

    if args.run_worker:
        run_worker(
            args.bundle,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            arms=args.arms,
            warmup_steps=args.warmup_steps,
            stable_end_step=args.stable_end_step,
            max_steps=args.max_steps,
            eval_steps=args.eval_steps,
            full_val_batches=args.full_val_batches,
            fast_val_batches=args.fast_val_batches,
            ema_update_every=args.ema_update_every,
            polyak_window_size=args.polyak_window_size,
            seed=args.seed,
            consume_lookahead=args.consume_lookahead,
            log_every=args.log_every,
            run_kahan_branch=not args.no_kahan_branch,
            enable_kahan_edm2=bool(args.kahan_edm2),
            trunk_ckpt_every=args.trunk_ckpt_every,
            lambada_bs=args.lambada_bs,
            wt103_bs=args.wt103_bs,
            lm_head_chunk_tokens=args.lm_head_chunk_tokens,
        )
        return 0

    if args.gpu and args.calibrate:
        cal_shapes = _parse_calibrate_shapes(
            args.calibrate_shapes,
            default_shapes=DEFAULT_B200_CALIBRATE_SHAPES,
        )
        eff_max_usd = float(args.max_usd) if args.max_usd is not None else 0.35
        eff_out_json = args.out_json if args.out_json is not None else DEFAULT_CALIBRATE_OUT_JSON
        # When --arms was not explicitly passed, calibrate all arms precompiled in the bundle
        cal_arms_arg = None if args.arms == ("bf16",) else args.arms
        dispatch_modal_calibrate(
            gpu=args.gpu,
            bundle_dir=args.bundle,
            max_usd=eff_max_usd,
            arms=cal_arms_arg,
            calibrate_shapes=cal_shapes,
            full_val_batches=args.full_val_batches,
            fast_val_batches=args.fast_val_batches,
            lambada_bs=args.lambada_bs,
            wt103_bs=args.wt103_bs,
            lm_head_chunk_tokens=args.lm_head_chunk_tokens,
            seed=args.seed,
            data_volume_name=args.data_volume,
            out_json=eff_out_json,
        )
        return 0

    if args.gpu:
        eff_max_usd = float(args.max_usd) if args.max_usd is not None else 2.00
        eff_out_json = (
            args.out_json if args.out_json is not None else HERE / "results_modal_gpt2_124m_wsd_4k_b200.json"
        )
        dispatch_modal(
            gpu=args.gpu,
            bundle_dir=args.bundle,
            max_usd=eff_max_usd,
            arms=args.arms,
            warmup_steps=args.warmup_steps,
            stable_end_step=args.stable_end_step,
            max_steps=args.max_steps,
            eval_steps=args.eval_steps,
            full_val_batches=args.full_val_batches,
            fast_val_batches=args.fast_val_batches,
            ema_update_every=args.ema_update_every,
            polyak_window_size=args.polyak_window_size,
            seed=args.seed,
            consume_lookahead=args.consume_lookahead,
            log_every=args.log_every,
            run_kahan_branch=not args.no_kahan_branch,
            enable_kahan_edm2=bool(args.kahan_edm2),
            trunk_ckpt_every=args.trunk_ckpt_every,
            lambada_bs=args.lambada_bs,
            wt103_bs=args.wt103_bs,
            lm_head_chunk_tokens=args.lm_head_chunk_tokens,
            run_tag=args.run_tag,
            data_volume_name=args.data_volume,
            out_volume_name=args.out_volume,
            out_json=eff_out_json,
        )
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
